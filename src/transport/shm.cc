/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "shmutils.h"
#include "shm.h"
#include "transport.h"

#define SHM_PATH_MAX 128
#define SHM_HANDLE_TYPE mcclMuMemHandleType

struct shmBuffInfo {
  void *hptr;
  void *dptr;
};

struct shmConnectInfo {
  int rank;
  mcclShmIpcDesc_t desc;
  struct shmBuffInfo buf;
};

struct shmSendResources {
  struct mcclRecvMem* remHostMem;
  struct mcclRecvMem* devRemHostMem;
  mcclShmIpcDesc_t remDesc;
  struct mcclSendMem* hostMem;
  struct mcclSendMem* devHostMem;
};

struct shmRecvResources {
  struct mcclSendMem* remHostMem;
  struct mcclSendMem* devRemHostMem;
  mcclShmIpcDesc_t remDesc;
  struct mcclRecvMem* hostMem;
  struct mcclRecvMem* devHostMem;
};

struct shmProxyInfo {
  struct mcclRecvMem* ceRecvMem;
  char* devFifo;
  char* shmFifo;
  struct mcclSendMem* sendMem;
  struct mcclRecvMem* recvMem;

  // used by progress only
  uint64_t step;
  musaStream_t stream;
  musaEvent_t events[MCCL_STEPS];

  // ipc desc
  mcclShmIpcDesc_t desc;
};

struct shmRequest {
  size_t size;
  bool legacy;
};

#define SHM_SEND_SIDE 1
#define SHM_RECV_SIDE 2
MCCL_PARAM(ShmDisable, "SHM_DISABLE", 0);
MCCL_PARAM(ShmUseMusaMemcpy, "SHM_USE_MUSA_MEMCPY", 0);
MCCL_PARAM(ShmMemcpyMode, "SHM_MEMCPY_MODE", SHM_SEND_SIDE); // 1 is sender-side, 2 is receiver-side, 3 is both
static int useMemcpySend = 0;
static int useMemcpyRecv = 0;
MCCL_PARAM(ShmLocality, "SHM_LOCALITY", SHM_RECV_SIDE); // 1 is sender-size, 2 is receiver-size
static int shmLocality = 0;
static void initCeOperation();

/* Determine two peers can communicate with SHM */
static mcclResult_t shmCanConnect(int* ret, struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo* info1, struct mcclPeerInfo* info2) {
  *ret = 0;
  initCeOperation();

  if (mcclParamShmDisable() == 1) return mcclSuccess;

  int useNet = 0;
  MCCLCHECK(mcclTopoCheckNet(comm->topo, info1->rank, info2->rank, &useNet));
  if (useNet) return mcclSuccess;

  // Same host?
  TRACE(MCCL_INIT|MCCL_SHM, "peer1 hostHash %lx peer2 hostHash %lx", info1->hostHash, info2->hostHash);
  if (info1->hostHash != info2->hostHash) return mcclSuccess;

  // Common /dev/shm (between containers) ?
  TRACE(MCCL_INIT|MCCL_SHM, "peer1 shmDev %lx peer2 shmDev %lx", info1->shmDev, info2->shmDev);
  if (info1->shmDev != info2->shmDev) return mcclSuccess;

  *ret = 1;

  return mcclSuccess;
}

#define MAX_SHM_NAME_LEN 1024

/* Create and return connect structures for this peer to connect to me */
static mcclResult_t shmSendSetup(struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo* myInfo, struct mcclPeerInfo* peerInfo, struct mcclConnect* connectInfo, struct mcclConnector* send, int channelId, int connIndex) {
  struct shmSendResources* resources;
  struct shmConnectInfo* info = (struct shmConnectInfo*)connectInfo;
  size_t shmSize = sizeof(struct mcclSendMem);
  struct shmRequest req;

  static_assert(sizeof(struct shmConnectInfo) <= sizeof(struct mcclConnect), "shm Connect Info is too big");

  MCCLCHECK(mcclCalloc(&resources, 1));
  send->transportResources = resources;

  if (shmLocality == SHM_SEND_SIDE) {
    for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) shmSize += comm->buffSizes[p];
  }
  req.size = shmSize;
  if (myInfo->hostHash == peerInfo->hostHash && myInfo->pidHash == peerInfo->pidHash)
    req.legacy = true;
  else
    req.legacy = false;

  MCCLCHECK(mcclProxyConnect(comm, TRANSPORT_SHM, 1, myInfo->rank, &send->proxyConn));
  MCCLCHECK(mcclProxyCallBlocking(comm, &send->proxyConn, mcclProxyMsgSetup, (void*)&req, sizeof(struct shmRequest), (void*)info, sizeof(struct shmConnectInfo)));

  info->rank = comm->rank;
  resources->hostMem = (struct mcclSendMem*)info->buf.hptr;
  resources->devHostMem = (struct mcclSendMem*)info->buf.dptr;

  INFO(MCCL_INIT|MCCL_SHM,"Channel %02d : %d[%d] -> %d[%d] via SHM/%s/%s", channelId, myInfo->rank, myInfo->mtmlDev, peerInfo->rank, peerInfo->mtmlDev, useMemcpySend?"CE":"direct", useMemcpyRecv?"CE":"direct");
  return mcclSuccess;
}

static mcclResult_t shmRecvSetup(struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo* myInfo, struct mcclPeerInfo* peerInfo, struct mcclConnect* connectInfo, struct mcclConnector* recv, int channelId, int connIndex) {
  struct shmRecvResources* resources;
  struct shmConnectInfo* info = (struct shmConnectInfo*)connectInfo;
  size_t shmSize = sizeof(struct mcclRecvMem);
  struct shmRequest req;

  MCCLCHECK(mcclCalloc(&resources, 1));
  recv->transportResources = resources;

  static_assert(sizeof(struct shmConnectInfo) <= sizeof(struct mcclConnect), "shm Connect Info is too big");

  if (shmLocality == SHM_RECV_SIDE) {
    for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) shmSize += comm->buffSizes[p];
  }
  req.size = shmSize;
  if (myInfo->hostHash == peerInfo->hostHash && myInfo->pidHash == peerInfo->pidHash)
    req.legacy = true;
  else
    req.legacy = false;

  MCCLCHECK(mcclProxyConnect(comm, TRANSPORT_SHM, 0, myInfo->rank, &recv->proxyConn));
  MCCLCHECK(mcclProxyCallBlocking(comm, &recv->proxyConn, mcclProxyMsgSetup, (void*)&req, sizeof(struct shmRequest), (void*)info, sizeof(struct shmConnectInfo)));

  info->rank = comm->rank;
  resources->hostMem = (struct mcclRecvMem*)info->buf.hptr;
  resources->devHostMem = (struct mcclRecvMem*)info->buf.dptr;

  return mcclSuccess;
}

/* Connect to this peer */
static mcclResult_t shmSendConnect(struct mcclComm* comm, struct mcclConnect* connectInfo, int nranks, int rank, struct mcclConnector* send) {
  // Setup device pointers
  struct shmConnectInfo* info = (struct shmConnectInfo*)connectInfo;
  struct shmSendResources* resources = (struct shmSendResources*)send->transportResources;
  char* buff;

  MCCLCHECK(mcclShmImportShareableBuffer(comm, info->rank, &info->desc, (void**)&resources->remHostMem, (void**)&resources->devRemHostMem, &resources->remDesc));

  buff = shmLocality == SHM_SEND_SIDE ? (char*)(resources->devHostMem + 1) : (char*)(resources->devRemHostMem + 1);
  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
    send->conn.buffs[p] = buff;
    buff += comm->buffSizes[p];
  }
  send->conn.tail = &resources->devRemHostMem->tail;
  send->conn.head = &resources->devHostMem->head;
  send->conn.stepSize = comm->buffSizes[MCCL_PROTO_SIMPLE]/MCCL_STEPS;

  if (useMemcpyRecv) {
    send->conn.connFifo = resources->devRemHostMem->connFifo;
  }
  if (useMemcpySend) {
    struct shmProxyInfo proxyInfo = { NULL, NULL, send->conn.buffs[MCCL_PROTO_SIMPLE], resources->hostMem, resources->remHostMem };
    MCCLCHECK(mcclProxyCallBlocking(comm, &send->proxyConn, mcclProxyMsgConnect, &proxyInfo, sizeof(struct shmProxyInfo), &proxyInfo, sizeof(struct shmProxyInfo)));
    send->conn.buffs[MCCL_PROTO_SIMPLE] = proxyInfo.devFifo;
    send->conn.tail = &proxyInfo.ceRecvMem->tail;
    send->conn.connFifo = proxyInfo.ceRecvMem->connFifo;
  }

  // We must assign the proxyConn's proxyProgress property for proper checking at enqueue-time
  send->proxyConn.proxyProgress = shmTransport.send.proxyProgress;

  return mcclSuccess;
}

static mcclResult_t shmRecvConnect(struct mcclComm* comm, struct mcclConnect* connectInfo, int nranks, int rank, struct mcclConnector* recv) {
  // Setup device pointers
  struct shmRecvResources* resources = (struct shmRecvResources*)recv->transportResources;
  struct shmConnectInfo* info = (struct shmConnectInfo*)connectInfo;
  char* buff;

  MCCLCHECK(mcclShmImportShareableBuffer(comm, info->rank, &info->desc, (void**)&resources->remHostMem, (void**)&resources->devRemHostMem, &resources->remDesc));

  buff = shmLocality == SHM_RECV_SIDE ? (char*)(resources->devHostMem + 1) : (char*)(resources->devRemHostMem + 1);
  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
    recv->conn.buffs[p] = buff;
    buff += comm->buffSizes[p];
  }
  recv->conn.head = &resources->devRemHostMem->head;
  recv->conn.tail = &resources->devHostMem->tail;
  recv->conn.stepSize = comm->buffSizes[MCCL_PROTO_SIMPLE]/MCCL_STEPS;

  if (useMemcpyRecv) {
    struct shmProxyInfo proxyInfo = { NULL, NULL, recv->conn.buffs[MCCL_PROTO_SIMPLE], resources->remHostMem, resources->hostMem };
    MCCLCHECK(mcclProxyCallBlocking(comm, &recv->proxyConn, mcclProxyMsgConnect, &proxyInfo, sizeof(struct shmProxyInfo), &proxyInfo, sizeof(struct shmProxyInfo)));
    recv->conn.buffs[MCCL_PROTO_SIMPLE] = proxyInfo.devFifo;
    recv->conn.tail = &proxyInfo.ceRecvMem->tail;
  }

  // We must assign the proxyConn's proxyProgress property for proper checking at enqueue-time
  recv->proxyConn.proxyProgress = shmTransport.recv.proxyProgress;

  return mcclSuccess;
}

static mcclResult_t shmSendFree(struct mcclConnector* send) {
  struct shmRecvResources* resources = (struct shmRecvResources*)send->transportResources;
  if (resources) {
    MCCLCHECK(mcclShmIpcClose(&resources->remDesc));
    free(resources);
    send->transportResources = NULL;
  }
  return mcclSuccess;
}

static mcclResult_t shmRecvFree(struct mcclConnector* recv) {
  struct shmRecvResources* resources = (struct shmRecvResources*)recv->transportResources;
  if (resources) {
    MCCLCHECK(mcclShmIpcClose(&resources->remDesc));
    free(resources);
    recv->transportResources = NULL;
  }
  return mcclSuccess;
}

static mcclResult_t shmSendProxyConnect(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  mcclResult_t ret = mcclSuccess;
  if (reqSize != sizeof(struct shmProxyInfo) || respSize != sizeof(struct shmProxyInfo)) return mcclInternalError;
  struct shmProxyInfo* proxyInfo;
  struct shmProxyInfo* reqInfo = (struct shmProxyInfo*)reqBuff;

  proxyInfo = (struct shmProxyInfo*)connection->transportResources;
  proxyInfo->shmFifo = reqInfo->shmFifo;
  proxyInfo->sendMem = reqInfo->sendMem;
  proxyInfo->recvMem = reqInfo->recvMem;
  MCCLCHECKGOTO(mcclMusaCalloc(&proxyInfo->devFifo, proxyState->buffSizes[MCCL_PROTO_SIMPLE]), ret, fail);
  MCCLCHECKGOTO(mcclMusaHostCalloc(&proxyInfo->ceRecvMem, 1), ret, fail);
  MUSACHECKGOTO(musaStreamCreateWithFlags(&proxyInfo->stream, musaStreamNonBlocking), ret, fail);
  for (int i=0; i<MCCL_STEPS; i++) {
    MUSACHECKGOTO(musaEventCreate(proxyInfo->events+i), ret, fail);
  }
  connection->proxyAppendPtr = &connection->proxyAppend;
  connection->transportResources = proxyInfo;
  if (respSize != sizeof(struct shmProxyInfo)) return mcclInternalError;
  memcpy(respBuff, proxyInfo, respSize);
  *done = 1;
exit:
  return ret;
fail:
  if (proxyInfo->ceRecvMem) mcclMusaHostFree(proxyInfo->ceRecvMem);
  if (proxyInfo->devFifo) (void)mcclMusaFree(proxyInfo->devFifo);
  free(proxyInfo);
  goto exit;
}

static mcclResult_t shmRecvProxyConnect(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  mcclResult_t ret = mcclSuccess;
  if (reqSize != sizeof(struct shmProxyInfo) || respSize != sizeof(struct shmProxyInfo)) return mcclInternalError;
  struct shmProxyInfo* proxyInfo;
  struct shmProxyInfo* reqInfo = (struct shmProxyInfo*)reqBuff;

  proxyInfo = (struct shmProxyInfo*)connection->transportResources;
  proxyInfo->shmFifo = reqInfo->shmFifo;
  proxyInfo->sendMem = reqInfo->sendMem;
  proxyInfo->recvMem = reqInfo->recvMem;
  MCCLCHECKGOTO(mcclMusaCalloc(&proxyInfo->devFifo, proxyState->buffSizes[MCCL_PROTO_SIMPLE]), ret, fail);
  MCCLCHECKGOTO(mcclMusaHostCalloc(&proxyInfo->ceRecvMem, 1), ret, fail);
  MUSACHECKGOTO(musaStreamCreateWithFlags(&proxyInfo->stream, musaStreamNonBlocking), ret, fail);
  for (int i=0; i<MCCL_STEPS; i++) {
    MUSACHECKGOTO(musaEventCreate(proxyInfo->events+i), ret, fail);
  }
  connection->proxyAppendPtr = &connection->proxyAppend;
  memcpy(respBuff, proxyInfo, respSize);
  *done = 1;
exit:
  return ret;
fail:
  if (proxyInfo->ceRecvMem) mcclMusaHostFree(proxyInfo->ceRecvMem);
  if (proxyInfo->devFifo) (void)mcclMusaFree(proxyInfo->devFifo);
  free(proxyInfo);
  goto exit;
}

static mcclResult_t shmSendProxyFree(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState) {
  struct shmProxyInfo* resources = (struct shmProxyInfo*)connection->transportResources;

  if (resources) {
    if (useMemcpySend) {
      MUSACHECK(musaStreamDestroy(resources->stream));
      MCCLCHECK(mcclMusaFree(resources->devFifo));
      MCCLCHECK(mcclMusaHostFree(resources->ceRecvMem));
      for (int i=0; i<MCCL_STEPS; i++) {
        MUSACHECK(musaEventDestroy(resources->events[i]));
      }
    }
    MCCLCHECK(mcclShmIpcClose(&resources->desc));
    free(connection->transportResources);
    connection->transportResources = NULL;
  }
  return mcclSuccess;
}

static mcclResult_t shmRecvProxyFree(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState) {
  struct shmProxyInfo* resources = (struct shmProxyInfo*)connection->transportResources;

  if (resources) {
    if (useMemcpyRecv) {
      MUSACHECK(musaStreamDestroy(resources->stream));
      MCCLCHECK(mcclMusaFree(resources->devFifo));
      MCCLCHECK(mcclMusaHostFree(resources->ceRecvMem));
      for (int i=0; i<MCCL_STEPS; i++) {
        MUSACHECK(musaEventDestroy(resources->events[i]));
      }
    }
    MCCLCHECK(mcclShmIpcClose(&resources->desc));
    free(connection->transportResources);
    connection->transportResources = NULL;
  }
  return mcclSuccess;
}

static mcclResult_t shmSendProxyProgress(struct mcclProxyState* proxyState, struct mcclProxyArgs* args) {
  if (args->state == mcclProxyOpReady) {
    for (int s=0; s<args->nsubs; s++) {
      struct mcclProxySubArgs* sub = args->subs+s;
      struct shmProxyInfo* resources = (struct shmProxyInfo*) (sub->connection->transportResources);
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      sub->posted = sub->transmitted = sub->done = 0;
    }
    args->state = mcclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == mcclProxyOpProgress) {
    int p = args->protocol;
    int stepSize = proxyState->buffSizes[p] / MCCL_STEPS;
    for (int s=0; s<args->nsubs; s++) {
      struct mcclProxySubArgs* sub = args->subs+s;
      struct shmProxyInfo* resources = (struct shmProxyInfo*) (sub->connection->transportResources);
      if (p != MCCL_PROTO_SIMPLE) { // Only Simple uses musaMemcpy
          resources->step = sub->base + sub->nsteps;
          args->done++;
          continue;
      }
      if (sub->transmitted < sub->done + MCCL_STEPS && sub->transmitted < sub->nsteps) {
        int buffSlot = (sub->base+sub->transmitted)%MCCL_STEPS;
        volatile struct mcclConnFifo* connFifo = resources->ceRecvMem->connFifo;
        volatile uint64_t* recvTail = &resources->ceRecvMem->tail;
        // Check GPU has sent everything
        if ((*recvTail > sub->base+sub->transmitted)) {
          int size = connFifo[buffSlot].size;
          MUSACHECK(musaMemcpyAsync(resources->shmFifo+buffSlot*stepSize, resources->devFifo+buffSlot*stepSize, size, musaMemcpyDeviceToHost, resources->stream));
          MUSACHECK(musaEventRecord(resources->events[buffSlot], resources->stream));
          resources->recvMem->connFifo[buffSlot].size = size;
          __sync_synchronize(); // make sure connFifo[].size is visible
          sub->transmitted += args->sliceSteps;
        }
      }
      if (sub->done < sub->transmitted) {
        int buffSlot = (sub->base+sub->done)%MCCL_STEPS;
        musaError_t res = musaEventQuery(resources->events[buffSlot]);
        if (res != musaErrorNotReady) MUSACHECK(res);
        if (res == musaSuccess) {
          sub->done += args->sliceSteps;
          // Notify SHM
          resources->recvMem->tail = sub->base + sub->done;
        }
        if (sub->done == sub->nsteps) {
          resources->step = sub->base + sub->nsteps;
          args->done++;
        }
      }
    }
    if (args->done == args->nsubs) {
      args->state = mcclProxyOpNone;
    }
  }
  return mcclSuccess;
}

static mcclResult_t shmRecvProxyProgress(struct mcclProxyState* proxyState, struct mcclProxyArgs* args) {
  if (args->state == mcclProxyOpReady) {
    for (int s=0; s<args->nsubs; s++) {
      struct mcclProxySubArgs* sub = args->subs+s;
      struct shmProxyInfo* resources = (struct shmProxyInfo*) (sub->connection->transportResources);
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      sub->posted = sub->transmitted = sub->done = 0;
    }
    args->state = mcclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == mcclProxyOpProgress) {
    int p = args->protocol;
    int stepSize = proxyState->buffSizes[p] / MCCL_STEPS;
    for (int s=0; s<args->nsubs; s++) {
      struct mcclProxySubArgs* sub = args->subs+s;
      struct shmProxyInfo* resources = (struct shmProxyInfo*) (sub->connection->transportResources);
      if (p != MCCL_PROTO_SIMPLE) { // Only Simple uses musaMemcpy
          resources->step = sub->base + sub->nsteps;
          args->done++;
          continue;
      }
      if (sub->transmitted < sub->done + MCCL_STEPS && sub->transmitted < sub->nsteps) {
        int buffSlot = (sub->base+sub->transmitted)%MCCL_STEPS;
        volatile struct mcclConnFifo* connFifo = resources->recvMem->connFifo;
        volatile uint64_t* recvTail = &resources->recvMem->tail;
        // Check data is ready in SHM
        if ((*recvTail > sub->base+sub->transmitted)) {
          int size = connFifo[buffSlot].size;
          MUSACHECK(musaMemcpyAsync(resources->devFifo+buffSlot*stepSize, resources->shmFifo+buffSlot*stepSize, size, musaMemcpyHostToDevice, resources->stream));
          MUSACHECK(musaEventRecord(resources->events[buffSlot], resources->stream));
          sub->transmitted += args->sliceSteps;
        }
      }
      if (sub->done < sub->transmitted) {
        int buffSlot = (sub->base+sub->done)%MCCL_STEPS;
        musaError_t res = musaEventQuery(resources->events[buffSlot]);
        if (res != musaErrorNotReady) MUSACHECK(res);
        if (res == musaSuccess) {
          sub->done += args->sliceSteps;
          // Notify GPU
          resources->ceRecvMem->tail = sub->base + sub->done;
        }
        if (sub->done == sub->nsteps) {
          resources->step = sub->base + sub->nsteps;
          args->done++;
        }
      }
    }
    if (args->done == args->nsubs) {
      args->state = mcclProxyOpNone;
    }
  }
  return mcclSuccess;
}

static mcclResult_t shmSendProxySetup(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  mcclResult_t result = mcclSuccess;
  struct shmRequest* req = (struct shmRequest*)reqBuff;
  /* check message size */
  if (reqSize != sizeof(struct shmRequest)) return mcclInternalError;
  if (respSize != sizeof(struct shmConnectInfo)) return mcclInternalError;

  struct shmConnectInfo* info = (struct shmConnectInfo*)respBuff;
  struct shmProxyInfo* proxyInfo;

  MCCLCHECK(mcclCalloc(&proxyInfo, 1));
  MCCLCHECKGOTO(mcclShmAllocateShareableBuffer(req->size, req->legacy, &proxyInfo->desc, &info->buf.hptr, &info->buf.dptr), result, fail);
  memcpy(&info->desc, &proxyInfo->desc, sizeof(mcclShmIpcDesc_t));
  connection->transportResources = proxyInfo;
exit:
  return result;
fail:
  free(proxyInfo);
  goto exit;
}

static mcclResult_t shmRecvProxySetup(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  mcclResult_t result = mcclSuccess;
  struct shmRequest* req = (struct shmRequest*)reqBuff;
  /* check message size */
  if (reqSize != sizeof(struct shmRequest)) return mcclInternalError;
  if (respSize != sizeof(struct shmConnectInfo)) return mcclInternalError;

  struct shmConnectInfo* info = (struct shmConnectInfo*)respBuff;
  struct shmProxyInfo* proxyInfo;

  MCCLCHECK(mcclCalloc(&proxyInfo, 1));
  MCCLCHECKGOTO(mcclShmAllocateShareableBuffer(req->size, req->legacy, &proxyInfo->desc, &info->buf.hptr, &info->buf.dptr), result, fail);
  memcpy(&info->desc, &proxyInfo->desc, sizeof(mcclShmIpcDesc_t));
  connection->transportResources = proxyInfo;
exit:
  return result;
fail:
  free(proxyInfo);
  goto exit;
}

static void initCeOperation() {
  static int init = 0;
  if (!init) {
    useMemcpySend = mcclParamShmUseMusaMemcpy() && (mcclParamShmMemcpyMode() & 1);
    useMemcpyRecv = mcclParamShmUseMusaMemcpy() && (mcclParamShmMemcpyMode() & 2);
    if (useMemcpySend) {
      shmTransport.send.proxyConnect = shmSendProxyConnect;
      shmTransport.send.proxyProgress = shmSendProxyProgress;
    }
    if (useMemcpyRecv) {
      shmTransport.recv.proxyConnect = shmRecvProxyConnect;
      shmTransport.recv.proxyProgress = shmRecvProxyProgress;
    }
    shmLocality = mcclParamShmLocality();
    if (shmLocality != SHM_SEND_SIDE && shmLocality != SHM_RECV_SIDE) {
      WARN("Ignoring SHM locality, must be 1 (sender side) or 2 (receiver side, default)");
      shmLocality = SHM_RECV_SIDE;
    }
    init = 1;
  }
}

mcclResult_t mcclShmAllocateShareableBuffer(size_t size, bool legacy, mcclShmIpcDesc_t *desc, void **hptr, void **dptr) {
  if (desc == NULL || hptr == NULL) {
    WARN("Invalid argument desc %p, hptr %p", desc, hptr);
    return mcclInvalidArgument;
  }
#if MUSART_VERSION >= 40320
  if (mcclMuMemEnable() && mcclMuMemHostEnable() && !legacy) {
    // muMem API support
    MUmemAllocationHandleType type = SHM_HANDLE_TYPE;
    MUmemGenericAllocationHandle handle;

    MCCLCHECK(mcclMuMemHostAlloc(hptr, &handle, size));
    if (type == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      // Return the native muMem handle for later Export/Import via UDS
      memcpy(&desc->shmci.data, &handle, sizeof(handle));
    } else {
      MUCHECK(muMemExportToShareableHandle(&desc->shmci.handle, handle, type, 0));
    }
    desc->shmci.size = size;
    desc->shmci.ptr = *hptr;
    if (dptr) *dptr = *hptr;
    desc->legacy = false;
    INFO(MCCL_SHM, "MUMEM allocated shareable buffer %p size %zi", desc->shmci.ptr, desc->shmci.size);
  } else {
    char shmPath[SHM_PATH_MAX] = { '\0' };
    desc->shmli.shmSize = size;
    MCCLCHECK(mcclShmOpen(shmPath, sizeof(shmPath), size, hptr, dptr, 1, &desc->shmli.handle));
    memcpy(desc->shmli.shmSuffix, shmPath + sizeof("/dev/shm/mccl-") - 1, sizeof(desc->shmli.shmSuffix));
    desc->legacy = true;
    INFO(MCCL_SHM, "MMAP allocated shareable host buffer %s size %zi ptr %p", shmPath, desc->shmli.shmSize, *hptr);
  }
#else /* MUSART_VERSION >= 40320 */
  char shmPath[SHM_PATH_MAX] = { '\0' };
  desc->shmli.shmSize = size;
  MCCLCHECK(mcclShmOpen(shmPath, sizeof(shmPath), size, hptr, dptr, 1, &desc->shmli.handle));
  memcpy(desc->shmli.shmSuffix, shmPath + sizeof("/dev/shm/mccl-") - 1, sizeof(desc->shmli.shmSuffix));
  desc->legacy = true;
  INFO(MCCL_SHM, "MMAP allocated shareable host buffer %s size %zi ptr %p", shmPath, size, *hptr);
#endif /* MUSART_VERSION >= 40320 */
  return mcclSuccess;
}

mcclResult_t mcclShmImportShareableBuffer(struct mcclComm *comm, int proxyRank, mcclShmIpcDesc_t *desc, void **hptr, void **dptr, mcclShmIpcDesc_t *descOut) {
  if (comm == NULL || desc == NULL || hptr == NULL || descOut == NULL) {
    WARN("Invalid argument comm %p, desc %p, hptr %p, descOut %p", comm, desc, hptr, descOut);
    return mcclInvalidArgument;
  }
#if MUSART_VERSION >= 40320
  if (mcclMuMemEnable() && mcclMuMemHostEnable() && !desc->legacy) {
    // muMem API support
    MUdeviceptr hostptr = 0;
    MUmemAllocationHandleType type = SHM_HANDLE_TYPE;
    MUmemGenericAllocationHandle handle;
    int musaDev;
    MUdevice currentDev;
    MUmemAccessDesc accessDesc = {};
    int cpuNumaNodeId;
    size_t granularity;
    size_t size = desc->shmci.size;
    MUmemAllocationProp prop = {};

    // Import and map the remote memory descriptor to the local GPU
    if (type == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      // UDS fd support
      int fd = -1;
      // Send muMem handle to remote for conversion to an fd
      MCCLCHECK(mcclProxyClientGetFdBlocking(comm, proxyRank, &desc->shmci.data, &fd));
      MUCHECK(muMemImportFromShareableHandle(&handle, (void *)(uintptr_t)fd, type));
      (void) close(fd);
    } else {
      MUCHECK(muMemImportFromShareableHandle(&handle, &desc->shmci.handle, type));
    }

    // Get cpu numa id
    MUSACHECK(musaGetDevice(&musaDev));
    MUCHECK(muDeviceGet(&currentDev, musaDev));
    MUCHECK(muDeviceGetAttribute(&cpuNumaNodeId, MU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, currentDev));
    if (cpuNumaNodeId < 0) cpuNumaNodeId = 0;

    // Get granularity
    prop.location.type = MU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = type;
    prop.location.id = cpuNumaNodeId;
    MUCHECK(muMemGetAllocationGranularity(&granularity, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM));

    ALIGN_SIZE(size, granularity);

    // Reserve and map address
    MUCHECK(muMemAddressReserve(&hostptr, size, /* alignment */ 0, /* addr */ 0, /* flags */ 0));
    MUCHECK(muMemMap(hostptr, size, /* offset */ 0, handle, /* flags */ 0));

    // Allow access by the local GPU
    accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = musaDev;
    accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    MUCHECK(muMemSetAccess(hostptr, size, &accessDesc, 1));

    // Allow access by the local numa
    accessDesc.location.type = MU_MEM_LOCATION_TYPE_HOST_NUMA;
    accessDesc.location.id = cpuNumaNodeId;
    accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    MUCHECK(muMemSetAccess(hostptr, size, &accessDesc, 1));

    descOut->shmci.ptr = *hptr = (void *)hostptr;
    descOut->legacy = false;
    if (dptr) *dptr = (void *)hostptr;
    INFO(MCCL_SHM, "MUMEM imported shareable host buffer from proxyRank %d size %zi ptr %p, granularity %ld", proxyRank, desc->shmci.size, descOut->shmci.ptr, granularity);
  } else {
    char shmPath[SHM_PATH_MAX];
    snprintf(shmPath, sizeof(shmPath), "/dev/shm/mccl-%s", desc->shmli.shmSuffix);
    MCCLCHECK(mcclShmOpen(shmPath, sizeof(shmPath), desc->shmli.shmSize, hptr, dptr, -1, &descOut->shmli.handle));
    descOut->legacy = true;
    INFO(MCCL_SHM, "MMAP imported shareable host buffer %s size %zi ptr %p", shmPath, desc->shmli.shmSize, *hptr);
  }
#else /* MUSART_VERSION >= 40320 */
  char shmPath[SHM_PATH_MAX];
  snprintf(shmPath, sizeof(shmPath), "/dev/shm/mccl-%s", desc->shmli.shmSuffix);
  MCCLCHECK(mcclShmOpen(shmPath, sizeof(shmPath), desc->shmli.shmSize, hptr, dptr, -1, &descOut->shmli.handle));
  descOut->legacy = true;
  INFO(MCCL_SHM, "MMAP imported shareable host buffer %s size %zi ptr %p", shmPath, desc->shmli.shmSize, *hptr);
#endif
  return mcclSuccess;
}

mcclResult_t mcclShmIpcClose(mcclShmIpcDesc_t *desc) {
  if (desc) {
#if MUSART_VERSION >= 40320
    if (mcclMuMemEnable() && mcclMuMemHostEnable() && !desc->legacy) {
      MCCLCHECK(mcclMuMemHostFree(desc->shmci.ptr));
    } else {
      MCCLCHECK(mcclShmClose(desc->shmli.handle));
    }
#else
    MCCLCHECK(mcclShmClose(desc->shmli.handle));
#endif
  }

  return mcclSuccess;
}

struct mcclTransport shmTransport = {
  "SHM",
  shmCanConnect,
  { shmSendSetup, shmSendConnect, shmSendFree, NULL, shmSendProxySetup, NULL, shmSendProxyFree, NULL },
  { shmRecvSetup, shmRecvConnect, shmRecvFree, NULL, shmRecvProxySetup, NULL, shmRecvProxyFree, NULL }
};
