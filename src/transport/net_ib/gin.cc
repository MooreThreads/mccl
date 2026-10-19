/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 ************************************************************************/

#include "common.h"
#include "../net_ib_gin.h"
#include "net.h"
#include "rma_plugin.h"
#include "rma/rma_properties.h"

struct mcclRmaIbProxyMrHandle {
  struct mcclIbMrHandle* mrHandle;
  uintptr_t* baseVas;
  uint32_t* rkeys;
};

struct mcclRmaIbProxyCtx {
  void** fullRecvComm;
  void** fullSendComm;
  int rank;
  int nranks;
  int nContexts;
};

static mcclResult_t mcclRmaIbProxyInit(void** ctx, uint64_t commId,
                                        mcclDebugLogger_t logFunction) {
  (void)commId;
  mcclNetCommConfig_t* config = nullptr;
  MCCLCHECK(mcclIbInitDevices(logFunction, nullptr));
  MCCLCHECK(mcclCalloc(&config, 1));
  config->trafficClass = MCCL_NET_TRAFFIC_CLASS_UNDEF;
  *ctx = config;
  return mcclSuccess;
}

static mcclResult_t mcclRmaIbProxyGetRmaProperties(
    void* collComm, mcclRmaProperties_t* props) {
  (void)collComm;
  props->flushesAllPutsOnAnySignal = false;
  return mcclSuccess;
}

static mcclResult_t mcclRmaIbProxyGetProperties(
    int dev, mcclNetProperties_v12_t* props) {
  mcclNetProperties_t netProps = {};
  MCCLCHECK(mcclNetIb.getProperties(dev, &netProps));
  MCCLCHECK(mcclNetCopyProperties(netProps, props));
  props->netDeviceType = MCCL_NET_DEVICE_GIN_PROXY;
  props->railId = props->planeId = MCCL_NET_ID_UNDEF;
  return mcclSuccess;
}

static mcclResult_t mcclRmaIbProxyConnect(void* ctx, void* handles[], int nranks,
                                           int rank, void* listenComm,
                                           void** collComm) {
  mcclResult_t ret = mcclSuccess;
  struct mcclIbListenComm* lComm = (struct mcclIbListenComm*)listenComm;
  struct mcclGinIbCollComm* cComm = nullptr;
  const int next = (rank + 1) % nranks;
  *collComm = nullptr;
  INFO(MCCL_NET,
       "RMA/IB: connect begin provider=RMA_IB_PROXY ctx=%p rank=%d nranks=%d listen=%p",
       ctx, rank, nranks, listenComm);
  MCCLCHECK(mcclIbLogDevice(lComm->dev, "RMA_PROXY_CONNECT"));

  MCCLCHECK(mcclIbGdrSupport());
  MCCLCHECKGOTO(mcclIbMalloc((void**)&cComm, sizeof(*cComm)), ret, fail);
  cComm->ctx = ctx;
  cComm->nranks = nranks;
  cComm->rank = rank;
  cComm->dev = lComm->dev;
  cComm->getProperties =
    (mcclResult_t(*)(int dev, void* props))mcclIbGetProperties;
  cComm->allGather = mcclGinIbAllGather;
  cComm->allToAll = mcclGinIbAllToAll;
  cComm->getGidIndex = mcclIbGetGidIndex;

  // The collective connection is control-plane only. Context-specific
  // full-mesh connections are created and owned by createContext().
  do {
    if (cComm->sendComm == nullptr) {
      MCCLCHECKGOTO(mcclNetIb.connect(ctx, lComm->dev, handles[next],
                                      &cComm->sendComm, nullptr), ret, fail);
    }
    if (cComm->recvComm == nullptr) {
      MCCLCHECKGOTO(mcclNetIb.accept(lComm, &cComm->recvComm, nullptr), ret, fail);
    }
  } while (cComm->sendComm == nullptr || cComm->recvComm == nullptr);

  *collComm = cComm;
  INFO(MCCL_NET,
       "RMA/IB: connect done collComm=%p controlSend=%p controlRecv=%p rank=%d",
       cComm, cComm->sendComm, cComm->recvComm, rank);
  return mcclSuccess;

fail:
  if (cComm != nullptr) {
    mcclResult_t closeResult = mcclGinIbCloseColl(cComm);
    if (ret == mcclSuccess) ret = closeResult;
  }
  return ret;
}

static mcclResult_t mcclRmaIbProxyDestroyContextInternal(
    struct mcclRmaIbProxyCtx* contexts) {
  if (contexts == nullptr) return mcclSuccess;
  const int nContexts = contexts[0].nContexts;
  const int nranks = contexts[0].nranks;
  mcclResult_t firstError = mcclSuccess;
  INFO(MCCL_NET,
       "RMA/IB: destroyContext begin rmaCtx=%p nContexts=%d nranks=%d",
       contexts, nContexts, nranks);

  for (int c = 0; c < nContexts; c++) {
    if (contexts[c].fullRecvComm != nullptr) {
      for (int rank = 0; rank < nranks; rank++) {
        mcclResult_t result = mcclNetIb.closeRecv(contexts[c].fullRecvComm[rank]);
        if (firstError == mcclSuccess && result != mcclSuccess) firstError = result;
      }
      free(contexts[c].fullRecvComm);
    }
    if (contexts[c].fullSendComm != nullptr) {
      for (int rank = 0; rank < nranks; rank++) {
        mcclResult_t result = mcclNetIb.closeSend(contexts[c].fullSendComm[rank]);
        if (firstError == mcclSuccess && result != mcclSuccess) firstError = result;
      }
      free(contexts[c].fullSendComm);
    }
  }
  free(contexts);
  INFO(MCCL_NET, "RMA/IB: destroyContext done firstError=%d", firstError);
  return firstError;
}

static mcclResult_t mcclRmaIbProxyCreateContext(void* collComm,
                                                 mcclRmaConfig_t* config,
                                                 void** rmaCtx) {
  if (collComm == nullptr || config == nullptr || rmaCtx == nullptr ||
      config->nContexts <= 0 || config->rankStride <= 0) {
    return mcclInvalidArgument;
  }

  mcclResult_t ret = mcclSuccess;
  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;
  INFO(MCCL_NET,
       "RMA/IB: createContext begin collComm=%p nContexts=%d rankStride=%d rank=%d nranks=%d",
       collComm, config->nContexts, config->rankStride, cComm->rank, cComm->nranks);
  if ((cComm->nranks % config->rankStride) != 0) {
    WARN("RMA/IB: rank stride %d must divide nranks %d", config->rankStride,
         cComm->nranks);
    return mcclInvalidArgument;
  }

  ((mcclNetCommConfig_t*)cComm->ctx)->trafficClass = config->trafficClass;
  *rmaCtx = nullptr;

  struct mcclRmaIbProxyCtx* contexts = nullptr;
  MCCLCHECK(mcclCalloc(&contexts, config->nContexts));
  contexts[0].nContexts = config->nContexts;
  contexts[0].nranks = cComm->nranks;

  void* listenComm = nullptr;
  char* handles = nullptr;
  char* localHandle = nullptr;
  MCCLCHECKGOTO(mcclIbMalloc((void**)&handles,
                              MCCL_NET_HANDLE_MAXSIZE * cComm->nranks), ret, fail);
  localHandle = handles + MCCL_NET_HANDLE_MAXSIZE * cComm->rank;
  MCCLCHECKGOTO(mcclNetIb.listen(cComm->ctx, cComm->dev, localHandle, &listenComm),
                ret, fail);
  MCCLCHECKGOTO(cComm->allGather(cComm, localHandle, handles,
                                 MCCL_NET_HANDLE_MAXSIZE), ret, fail);

  for (int c = 0; c < config->nContexts; c++) {
    struct mcclRmaIbProxyCtx* context = contexts + c;
    context->rank = cComm->rank;
    context->nranks = cComm->nranks;
    MCCLCHECKGOTO(mcclIbMalloc((void**)&context->fullSendComm,
                                sizeof(void*) * cComm->nranks), ret, fail);
    MCCLCHECKGOTO(mcclIbMalloc((void**)&context->fullRecvComm,
                                sizeof(void*) * cComm->nranks), ret, fail);

    for (int i = 0; i < cComm->nranks; i += config->rankStride) {
      int connectPeer = (cComm->rank + i) % cComm->nranks;
      int acceptPeer = (cComm->rank - i + cComm->nranks) % cComm->nranks;
      do {
        if (context->fullSendComm[connectPeer] == nullptr) {
          MCCLCHECKGOTO(mcclNetIb.connect(
                          cComm->ctx, cComm->dev,
                          handles + MCCL_NET_HANDLE_MAXSIZE * connectPeer,
                          &context->fullSendComm[connectPeer], nullptr), ret, fail);
        }
        if (context->fullRecvComm[acceptPeer] == nullptr) {
          MCCLCHECKGOTO(mcclNetIb.accept(listenComm,
                                         &context->fullRecvComm[acceptPeer],
                                         nullptr), ret, fail);
        }
      } while (context->fullSendComm[connectPeer] == nullptr ||
               context->fullRecvComm[acceptPeer] == nullptr);
      MCCLCHECKGOTO(mcclGinIbP2PBarrier(cComm), ret, fail);
    }
  }

  free(handles);
  MCCLCHECKGOTO(mcclNetIb.closeListen(listenComm), ret, fail_context);
  *rmaCtx = contexts;
  INFO(MCCL_NET, "RMA/IB: createContext done collComm=%p rmaCtx=%p",
       collComm, contexts);
  return mcclSuccess;

fail:
  free(handles);
  if (listenComm != nullptr) {
    mcclResult_t closeResult = mcclNetIb.closeListen(listenComm);
    if (ret == mcclSuccess) ret = closeResult;
  }
fail_context:
  {
    mcclResult_t destroyResult = mcclRmaIbProxyDestroyContextInternal(contexts);
    if (ret == mcclSuccess) ret = destroyResult;
  }
  return ret;
}

static mcclResult_t mcclRmaIbProxyDestroyContext(void* rmaCtx) {
  return mcclRmaIbProxyDestroyContextInternal(
    (struct mcclRmaIbProxyCtx*)rmaCtx);
}

static mcclResult_t mcclRmaIbProxyRegMrSymDmaBuf(
    void* collComm, void* data, size_t size, int type, uint64_t offset, int fd,
    uint64_t mrFlags, void** mhandle) {
  if (collComm == nullptr || mhandle == nullptr) return mcclInvalidArgument;
  mcclResult_t ret = mcclSuccess;
  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;
  struct mcclRmaIbProxyMrHandle* handle = nullptr;
  *mhandle = nullptr;

  MCCLCHECKGOTO(mcclCalloc(&handle, 1), ret, fail);
  MCCLCHECKGOTONOWARN(
    mcclIbRegMrDmaBufInternal(cComm->recvComm, data, size, type, offset, fd,
                              mrFlags, (void**)&handle->mrHandle),
    ret, fail, MCCL_NET);
  MCCLCHECKGOTO(mcclCalloc(&handle->baseVas, cComm->nranks), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&handle->rkeys, cComm->nranks), ret, fail);
  MCCLCHECKGOTO(cComm->allGather(cComm, &data, handle->baseVas,
                                 sizeof(uintptr_t)), ret, fail);
  MCCLCHECKGOTO(cComm->allGather(cComm, &handle->mrHandle->mrs[0]->rkey,
                                 handle->rkeys, sizeof(uint32_t)), ret, fail);
  *mhandle = handle;
  INFO(MCCL_NET,
       "RMA/IB: regMrSym collComm=%p handle=%p ibMrHandle=%p mr0=%p data=%p size=%zu flags=0x%lx",
       collComm, handle, handle->mrHandle, handle->mrHandle->mrs[0], data, size,
       (unsigned long)mrFlags);
  return mcclSuccess;

fail:
  if (handle != nullptr) {
    if (handle->mrHandle != nullptr)
      mcclNetIb.deregMr(cComm->recvComm, handle->mrHandle);
    free(handle->baseVas);
    free(handle->rkeys);
    free(handle);
  }
  return ret;
}

static mcclResult_t mcclRmaIbProxyRegMrSym(void* collComm, void* data,
                                            size_t size, int type,
                                            uint64_t mrFlags, void** mhandle) {
  return mcclRmaIbProxyRegMrSymDmaBuf(collComm, data, size, type, 0, -1,
                                      mrFlags, mhandle);
}

static mcclResult_t mcclRmaIbProxyDeregMrSym(void* collComm, void* mhandle) {
  if (mhandle == nullptr) return mcclSuccess;
  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;
  struct mcclRmaIbProxyMrHandle* handle =
    (struct mcclRmaIbProxyMrHandle*)mhandle;
  INFO(MCCL_NET,
       "RMA/IB: deregMrSym begin collComm=%p handle=%p ibMrHandle=%p mr0=%p",
       collComm, handle, handle->mrHandle,
       handle->mrHandle == nullptr ? nullptr : handle->mrHandle->mrs[0]);
  mcclResult_t ret = mcclNetIb.deregMr(cComm->recvComm, handle->mrHandle);
  free(handle->baseVas);
  free(handle->rkeys);
  free(handle);
  INFO(MCCL_NET, "RMA/IB: deregMrSym done collComm=%p result=%d", collComm, ret);
  return ret;
}

static mcclResult_t mcclRmaIbProxyGetSendComm(
    struct mcclRmaIbProxyCtx* context, uint32_t rank,
    struct mcclIbSendComm** comm) {
  if (context == nullptr || rank >= (uint32_t)context->nranks ||
      context->fullSendComm[rank] == nullptr) {
    WARN("RMA/IB: rank %u is not connected for send", rank);
    return mcclInvalidUsage;
  }
  *comm = (struct mcclIbSendComm*)context->fullSendComm[rank];
  return mcclSuccess;
}

static mcclResult_t mcclRmaIbProxyGetRecvComm(
    struct mcclRmaIbProxyCtx* context, uint32_t rank,
    struct mcclIbRecvComm** comm) {
  if (context == nullptr || rank >= (uint32_t)context->nranks ||
      context->fullRecvComm[rank] == nullptr) {
    WARN("RMA/IB: rank %u is not connected for receive", rank);
    return mcclInvalidUsage;
  }
  *comm = (struct mcclIbRecvComm*)context->fullRecvComm[rank];
  return mcclSuccess;
}

static mcclResult_t mcclRmaIbProxyIPut(
    void* rmaCtx, int contextIndex, uint64_t srcOff, void* srcMhandle,
    size_t size, uint64_t dstOff, void* dstMhandle, uint32_t rank,
    uint32_t optFlags, void** request) {
  (void)optFlags;
  struct mcclRmaIbProxyCtx* context =
    &((struct mcclRmaIbProxyCtx*)rmaCtx)[contextIndex];
  struct mcclRmaIbProxyMrHandle* src =
    (struct mcclRmaIbProxyMrHandle*)srcMhandle;
  struct mcclRmaIbProxyMrHandle* dst =
    (struct mcclRmaIbProxyMrHandle*)dstMhandle;
  struct mcclIbSendComm* comm = nullptr;
  MCCLCHECK(mcclRmaIbProxyGetSendComm(context, rank, &comm));
  struct mcclIbQp* qp = &comm->base.qps[0];

  struct mcclIbRequest* req = nullptr;
  MCCLCHECK(mcclIbGetRequest(&comm->base, &req));
  req->rmaProxyCtx = context;
  req->type = MCCL_NET_IB_REQ_GIN_IPUT;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;

  struct ibv_sge sge = {};
  sge.addr = src->baseVas[context->rank] + srcOff;
  sge.length = size;
  sge.lkey = src->mrHandle->mrs[0]->lkey;
  struct ibv_send_wr wr = {};
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.wr_id = req - comm->base.reqs;
  wr.wr.rdma.remote_addr = dst->baseVas[rank] + dstOff;
  wr.wr.rdma.rkey = dst->rkeys[rank];
  wr.sg_list = &sge;
  wr.num_sge = 1;
  struct ibv_send_wr* badWr = nullptr;
  MCCLCHECK(wrap_ibv_post_send(qp->qp, &wr, &badWr));
  mcclIbAddEvent(req, qp->devIndex, &comm->devs[qp->devIndex].base);
  *request = req;
  return mcclSuccess;
}

static mcclResult_t mcclRmaIbProxyIGet(
    void* rmaCtx, int contextIndex, uint64_t remoteOff, void* remoteMhandle,
    size_t size, uint64_t localOff, void* localMhandle, uint32_t rank,
    uint32_t optFlags, void** request) {
  (void)optFlags;
  struct mcclRmaIbProxyCtx* context =
    &((struct mcclRmaIbProxyCtx*)rmaCtx)[contextIndex];
  struct mcclRmaIbProxyMrHandle* remote =
    (struct mcclRmaIbProxyMrHandle*)remoteMhandle;
  struct mcclRmaIbProxyMrHandle* local =
    (struct mcclRmaIbProxyMrHandle*)localMhandle;
  struct mcclIbSendComm* comm = nullptr;
  MCCLCHECK(mcclRmaIbProxyGetSendComm(context, rank, &comm));
  struct mcclIbQp* qp = &comm->base.qps[0];

  struct mcclIbRequest* req = nullptr;
  MCCLCHECK(mcclIbGetRequest(&comm->base, &req));
  req->rmaProxyCtx = context;
  req->type = MCCL_NET_IB_REQ_GIN_IGET;
  req->sock = &comm->base.sock;
  req->iget.rank = rank;

  struct ibv_sge sge = {};
  sge.addr = local->baseVas[context->rank] + localOff;
  sge.length = size;
  sge.lkey = local->mrHandle->mrs[0]->lkey;
  struct ibv_send_wr wr = {};
  wr.opcode = IBV_WR_RDMA_READ;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.wr_id = req - comm->base.reqs;
  wr.wr.rdma.remote_addr = remote->baseVas[rank] + remoteOff;
  wr.wr.rdma.rkey = remote->rkeys[rank];
  wr.sg_list = &sge;
  wr.num_sge = 1;
  struct ibv_send_wr* badWr = nullptr;
  MCCLCHECK(wrap_ibv_post_send(qp->qp, &wr, &badWr));
  mcclIbAddEvent(req, qp->devIndex, &comm->devs[qp->devIndex].base);
  *request = req;
  return mcclSuccess;
}

static mcclResult_t mcclRmaIbProxyIPutSignal(
    void* rmaCtx, int contextIndex, uint64_t srcOff, void* srcMhandle,
    size_t size, uint64_t dstOff, void* dstMhandle, uint32_t rank,
    uint64_t signalOff, void* signalMhandle, uint64_t signalValue,
    uint32_t signalOp, bool isStrongSignal, uint32_t optFlags,
    void** request) {
  // TODO: implement a distinct weak-signal submission path if the proxy/RMA
  // backend gains one. The current ordered QP path provides strong semantics
  // for both requests, matching NCCL's current IB backend behavior.
  (void)isStrongSignal;
  (void)optFlags;
  if (signalOp != MCCL_NET_SIGNAL_OP_INC && signalOp != MCCL_NET_SIGNAL_OP_ADD)
    return mcclInvalidArgument;

  struct mcclRmaIbProxyCtx* context =
    &((struct mcclRmaIbProxyCtx*)rmaCtx)[contextIndex];
  struct mcclRmaIbProxyMrHandle* src =
    (struct mcclRmaIbProxyMrHandle*)srcMhandle;
  struct mcclRmaIbProxyMrHandle* dst =
    (struct mcclRmaIbProxyMrHandle*)dstMhandle;
  struct mcclRmaIbProxyMrHandle* signal =
    (struct mcclRmaIbProxyMrHandle*)signalMhandle;
  struct mcclIbSendComm* comm = nullptr;
  MCCLCHECK(mcclRmaIbProxyGetSendComm(context, rank, &comm));
  struct mcclIbQp* qp = &comm->base.qps[0];
  int devIndex = qp->devIndex;

  struct mcclIbRequest* req = nullptr;
  MCCLCHECK(mcclIbGetRequest(&comm->base, &req));
  req->rmaProxyCtx = context;
  req->type = MCCL_NET_IB_REQ_GIN_IPUT;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;

  const bool hasPut = size > 0 && dst != nullptr;
  struct ibv_send_wr wr[2] = {};
  struct ibv_sge sge[2] = {};
  struct ibv_send_wr* signalWr = hasPut ? &wr[1] : &wr[0];
  struct ibv_sge* signalSge = hasPut ? &sge[1] : &sge[0];
  if (hasPut) {
    wr[0].opcode = IBV_WR_RDMA_WRITE;
    wr[0].wr_id = req - comm->base.reqs;
    wr[0].next = signalWr;
    wr[0].wr.rdma.remote_addr = dst->baseVas[rank] + dstOff;
    wr[0].wr.rdma.rkey = dst->rkeys[rank];
    wr[0].sg_list = &sge[0];
    wr[0].num_sge = 1;
    sge[0].addr = src->baseVas[context->rank] + srcOff;
    sge[0].length = size;
    sge[0].lkey = src->mrHandle->mrs[0]->lkey;
  }

  signalWr->opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
  signalWr->send_flags = IBV_SEND_SIGNALED;
  signalWr->wr_id = req - comm->base.reqs;
  signalWr->wr.atomic.remote_addr = signal->baseVas[rank] + signalOff;
  signalWr->wr.atomic.compare_add =
    signalOp == MCCL_NET_SIGNAL_OP_INC ? 1 : signalValue;
  signalWr->wr.atomic.rkey = signal->rkeys[rank];
  signalWr->sg_list = signalSge;
  signalWr->num_sge = 1;
  signalSge->addr = (uintptr_t)&comm->putSignalScratchpad;
  signalSge->length = sizeof(comm->putSignalScratchpad);
  signalSge->lkey = comm->devs[devIndex].putSignalScratchpadMr->lkey;

  struct ibv_send_wr* badWr = nullptr;
  MCCLCHECK(wrap_ibv_post_send(qp->qp, hasPut ? &wr[0] : signalWr, &badWr));
  mcclIbAddEvent(req, devIndex, &comm->devs[devIndex].base);
  *request = req;
  return mcclSuccess;
}

static mcclResult_t mcclRmaIbProxyIFlush(void* rmaCtx, int contextIndex,
                                          void* mhandle, uint32_t rank,
                                          void** request) {
  struct mcclRmaIbProxyCtx* context =
    &((struct mcclRmaIbProxyCtx*)rmaCtx)[contextIndex];
  struct mcclIbRecvComm* comm = nullptr;
  MCCLCHECK(mcclRmaIbProxyGetRecvComm(context, rank, &comm));
  if (comm->flushEnabled == 0) {
    *request = nullptr;
    return mcclSuccess;
  }
  struct mcclRmaIbProxyMrHandle* handle =
    (struct mcclRmaIbProxyMrHandle*)mhandle;
  struct mcclIbQp* qp = &comm->devs[0].gpuFlush.qp;
  struct mcclIbRequest* req = nullptr;
  MCCLCHECK(mcclIbGetRequest(&comm->base, &req));
  req->rmaProxyCtx = context;
  req->type = MCCL_NET_IB_REQ_FLUSH;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;

  struct ibv_send_wr wr = {};
  wr.wr_id = req - comm->base.reqs;
  wr.wr.rdma.remote_addr = handle->baseVas[rank];
  wr.wr.rdma.rkey = handle->rkeys[rank];
  wr.sg_list = &comm->devs[qp->devIndex].gpuFlush.sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_READ;
  wr.send_flags = IBV_SEND_SIGNALED;
  struct ibv_send_wr* badWr = nullptr;
  MCCLCHECK(wrap_ibv_post_send(qp->qp, &wr, &badWr));
  mcclIbAddEvent(req, qp->devIndex, &comm->devs[qp->devIndex].base);
  *request = req;
  return mcclSuccess;
}

static mcclResult_t mcclRmaIbProxyTest(void* collComm, void* request,
                                        int* done) {
  (void)collComm;
  if (done == nullptr) return mcclInvalidArgument;
  if (request == nullptr) {
    *done = 1;
    return mcclSuccess;
  }
  struct mcclIbRequest* req = (struct mcclIbRequest*)request;
  struct mcclRmaIbProxyCtx* context =
    (struct mcclRmaIbProxyCtx*)req->rmaProxyCtx;
  const int rank = req->iput.rank;
  *done = 0;
  if (req->events[0] == 0) {
    *done = 1;
    return mcclIbFreeRequest(req);
  }

  struct mcclIbNetCommBase* commBase = nullptr;
  struct mcclIbNetCommDevBase* devBase = nullptr;
  if (req->type == MCCL_NET_IB_REQ_FLUSH) {
    struct mcclIbRecvComm* comm =
      (struct mcclIbRecvComm*)context->fullRecvComm[rank];
    commBase = &comm->base;
    devBase = &comm->devs[0].base;
  } else {
    struct mcclIbSendComm* comm =
      (struct mcclIbSendComm*)context->fullSendComm[rank];
    commBase = &comm->base;
    devBase = &comm->devs[0].base;
  }

  int count = 0;
  struct ibv_wc completions[4];
  MCCLCHECK(wrap_ibv_poll_cq(devBase->cq, 4, completions, &count));
  for (int i = 0; i < count; i++) {
    if (completions[i].status != IBV_WC_SUCCESS) {
      WARN("NET/IB/RMA: completion failed with status=%d opcode=%d vendor_err=%u",
           completions[i].status, completions[i].opcode,
           completions[i].vendor_err);
      return mcclRemoteError;
    }
    struct mcclIbRequest* completed = commBase->reqs + completions[i].wr_id;
    completed->events[0]--;
    if (completed == req && completed->events[0] == 0) {
      *done = 1;
      MCCLCHECK(mcclIbFreeRequest(completed));
    }
  }
  return mcclSuccess;
}

mcclRma_t mcclRmaIbProxy = {
  "RMA_IB_PROXY",
  mcclRmaIbProxyInit,
  mcclIbDevices,
  mcclRmaIbProxyGetRmaProperties,
  mcclRmaIbProxyGetProperties,
  mcclIbListen,
  mcclRmaIbProxyConnect,
  mcclRmaIbProxyCreateContext,
  mcclRmaIbProxyRegMrSym,
  mcclRmaIbProxyRegMrSymDmaBuf,
  mcclRmaIbProxyDeregMrSym,
  mcclRmaIbProxyDestroyContext,
  mcclGinIbCloseColl,
  mcclIbCloseListen,
  mcclRmaIbProxyIPut,
  mcclRmaIbProxyIPutSignal,
  mcclRmaIbProxyIGet,
  mcclRmaIbProxyIFlush,
  mcclRmaIbProxyTest,
  nullptr,
  nullptr,
  mcclGinIbFinalize,
};
