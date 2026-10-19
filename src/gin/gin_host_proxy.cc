/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <assert.h>
#include <unistd.h>
#include "mccl.h"
#include "comm.h"
#include "gin/gin_host.h"
#include "alloc.h"
#include "checks.h"
#include "gdrwrap.h"
#include "musawrap.h"
#include "plugin/mccl_net.h"
#include "mccl_device/gin/proxy/gin_proxy_device_host_common.h"

MCCL_PARAM(GinProxyQueueSize, "GIN_PROXY_QUEUE_SIZE", -1);
extern int64_t mcclParamIbDataDirect();
extern int64_t mcclParamDmaBufEnable();

struct ginProxyGfdState {
  mcclGinProxyOp_t op;
  uint16_t counterId;
  int done;
  void *request;
};

// a member might be on the GPU, if it has a *GdrHandle counterpart
struct ginProxyHostGpuCtx {
  size_t queueSize;

  // size = nRanks * queueSize
  mcclGinProxyGfd_t *queues;
  void *cisGdrHandle;
  // Consumed Indices, one per rank
  uint32_t *cis;
  // to decrease the number of reads/writes to cis which might be on the GPU
  uint32_t *cisShadow;
  // Seen Indices one per rank
  uint32_t *sis;

  // same size as queues
  struct ginProxyGfdState *states;
  // same size as queues
  uint64_t *inlines;
  // inlines is registered as a memory region with the GIN plugin
  void *inlinesMhandle;
  void *inlinesGinHandle;
};

struct ginProxyCtx {
  struct mcclComm *comm;
  void *collComm;
  mcclNetDeviceHandle_v11_t *devHandle;
  mcclNetProperties_t props;

  // GPU queues, if GDR on the GPU, else on the CPU
  // Queue size, must be a power of 2
  struct ginProxyHostGpuCtx *hostGpuCtx;

  void *countersGdrHandle;
  uint64_t *counters;
  uint64_t *countersDev;
  MUmemGenericAllocationHandle signalsCumemhandle;
  void *signalsMhandle;
  void *signalsGinHandle;
  uint64_t *signalsDev;
  int nSignals;
  int nCounters;
  int hasError;
};

// Depending on GDR, allocate memory on the CPU or GPU.
// host_flags is not used for now, but it is here for future use.
template <typename T>
static mcclResult_t allocMemCPUAccessible(T **ptr, T **devPtr, size_t nelem, int host_flags,
                                          void **gdrHandle, bool forceHost = false) {
  (void)host_flags;
  if (mcclGdrCopy && !forceHost) {
    MCCLCHECK(mcclGdrMusaCalloc(ptr, devPtr, nelem, gdrHandle));
  } else {
    MCCLCHECK(mcclCpuAccessibleHostCalloc(ptr, devPtr, nelem));
    if (gdrHandle) *gdrHandle = NULL;
  }
  return mcclSuccess;
}

// Depending on GDR, free memory on the CPU or GPU.
template <typename T>
static mcclResult_t freeMemCPUAccessible(T *ptr, void *gdrHandle) {
  if (gdrHandle != NULL) {  // If a GDR handle exists, it was GDR memory
    MCCLCHECK(mcclGdrMusaFree(gdrHandle));
  } else {  // Otherwise, it was host memory (or GDR was off)
    MCCLCHECK(mcclCpuAccessibleHostFree(ptr));
  }
  return mcclSuccess;
}

static mcclResult_t getDmaBufFd(void *addr, size_t length, int *fd,
                                bool forceNonDataDirect = false) {
  if (mcclParamDmaBufEnable() == 0) return mcclInvalidUsage;

#if MUSA_VERSION >= 39370
  static size_t hostPageSize = sysconf(_SC_PAGESIZE);
  size_t alignedSize = length;
  ALIGN_SIZE(alignedSize, hostPageSize);

#if MUSA_VERSION >= 40380
  if (mcclParamIbDataDirect() && !forceNonDataDirect) {
    MUresult status = pfn_muMemGetHandleForAddressRange(
      (void *)fd, (MUdeviceptr)addr, alignedSize, MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
      MU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE);
    if (status == MUSA_SUCCESS) return mcclSuccess;
  }
#endif
  MUresult status = pfn_muMemGetHandleForAddressRange((void *)fd, (MUdeviceptr)addr, alignedSize,
                                                      MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
  if (status == MUSA_SUCCESS) return mcclSuccess;
#endif

  return mcclInvalidUsage;
}

static mcclResult_t proxyGinPollCompletions(mcclGin_t *ginComm, void *collComm,
                                            struct ginProxyCtx *ctx,
                                            struct ginProxyHostGpuCtx *hostGpuCtx) {
  for (int targetRank = 0; targetRank < ctx->comm->nRanks; targetRank++) {
    // loop on all seen but unconsumed GFDs
    for (uint32_t i = hostGpuCtx->cisShadow[targetRank]; i < hostGpuCtx->sis[targetRank]; i++) {
      uint32_t idx = i & (hostGpuCtx->queueSize - 1);
      struct ginProxyGfdState *state =
        &hostGpuCtx->states[targetRank * hostGpuCtx->queueSize + idx];
      // no need to poll if already done
      if (!state->done) {
        ginComm->test(collComm, state->request, &state->done);
        if (state->done) {
          TRACE(MCCL_NET, "GFD completed - stateIdx: %lu, request: %p", state - hostGpuCtx->states,
                state->request);
          // update the counter specified in the GFD
          if (state->op & mcclGinProxyOpWithCounter) {
            __atomic_store_n(&ctx->counters[state->counterId], ctx->counters[state->counterId] + 1,
                             __ATOMIC_RELAXED);
            TRACE(MCCL_NET, "Updated counter %d to %ld", state->counterId,
                  ctx->counters[state->counterId]);
          }
        }
      }
      // allow holes in the CI space to get resolved
      if (state->done && i == hostGpuCtx->cisShadow[targetRank]) {
        // tell the GPU that we have consumed the GFD
        __atomic_store_n(&hostGpuCtx->cis[targetRank], ++hostGpuCtx->cisShadow[targetRank],
                         __ATOMIC_RELAXED);
        TRACE(MCCL_NET, "Updated cis[%u] to %u", targetRank, hostGpuCtx->cisShadow[targetRank]);
      }
    }
  }

  return mcclSuccess;
}

#pragma clang diagnostic ignored "-Watomic-alignment"
static int proxyGinPollGfd(struct ginProxyCtx *ctx, ginProxyHostGpuCtx *hostGpuCtx, int targetRank,
                           mcclGinProxyGfd_t *gfd, struct ginProxyGfdState **state) {
  mcclGinProxyGfd_t *q = hostGpuCtx->queues + targetRank * hostGpuCtx->queueSize;
  uint32_t idx = hostGpuCtx->sis[targetRank] & (hostGpuCtx->queueSize - 1);
  mcclGinProxyQword_t qword;
  __atomic_load(&q[idx].qword[mcclGinProxyGfdHeader].raw, &qword.raw, __ATOMIC_RELAXED);
  if (qword.flag.v == 0) {
    return 0;
  }

  // We know for sure that the first qword is there, copy it.
  gfd->qword[mcclGinProxyGfdHeader] = q[idx].qword[mcclGinProxyGfdHeader];
  // Wait for and copy the other qwords.
  for (int k = 1; k < mcclGinProxyGfdQwords; k++) {
    do {
      __atomic_load(&q[idx].qword[k].raw, &qword.raw, __ATOMIC_RELAXED);
    } while (qword.flag.v == 0);
    gfd->qword[k] = qword;
  }
  // Now we have the full GFD in the local struct.

  // Reset the GFD in the queue. This lets the producer know that the GFD is consumed.
  for (int k = 0; k < mcclGinProxyGfdQwords; k++) {
    __atomic_store_n(&q[idx].qword[k].raw, 0, __ATOMIC_RELAXED);
  }

  // set the counter_id into the state
  uint32_t stateIdx = targetRank * hostGpuCtx->queueSize + idx;
  *state = &hostGpuCtx->states[stateIdx];
  (*state)->op = (mcclGinProxyOp_t)(gfd->qword[mcclGinProxyGfdHeader].header.op);
  (*state)->counterId = gfd->qword[mcclGinProxyGfdCompletion].completion.counterId;
  (*state)->done = 0;
  (*state)->request = NULL;

  TRACE(MCCL_NET,
        "GFD to target PE %d raw idx: %u, idx: %u - op: %#lx, size: %lu, srcOff: %lu, dstOff: %lu, "
        "srcHandle: %lu, dstHandle: %lu, counterId: %u, signalId: %u, stateIdx: %u",
        targetRank, hostGpuCtx->sis[targetRank], idx, gfd->qword[mcclGinProxyGfdHeader].header.op,
        gfd->qword[mcclGinProxyGfdHeader].header.size,
        gfd->qword[mcclGinProxyGfdSrcOff].srcOff.srcOff,
        gfd->qword[mcclGinProxyGfdDstOff].dstOff.dstOff,
        gfd->qword[mcclGinProxyGfdSrcHandle].srcHandle.srcHandle,
        gfd->qword[mcclGinProxyGfdDstHandle].dstHandle.dstHandle,
        gfd->qword[mcclGinProxyGfdCompletion].completion.counterId,
        gfd->qword[mcclGinProxyGfdCompletion].completion.signalId, stateIdx);

  hostGpuCtx->sis[targetRank]++;

  return 1;
}

static int mapGfdOpToCollNetOp(mcclGinProxyGfd_t *gfd) {
  switch (gfd->qword[mcclGinProxyGfdHeader].header.op &
          (mcclGinProxyOpComplMask & ~mcclGinProxyOpWithCounter)) {
    case mcclGinProxyOpWithSignalInc:
      return MCCL_NET_SIGNAL_OP_INC;
    case mcclGinProxyOpWithSignalAdd:
      return MCCL_NET_SIGNAL_OP_ADD;
    default:
      return -1;
  }
}

static mcclResult_t proxyGinProcessGfd(mcclGin_t *ginComm, void *collComm, struct ginProxyCtx *ctx,
                                       struct ginProxyHostGpuCtx *hostGpuCtx, int targetRank,
                                       mcclGinProxyGfd_t *gfd, struct ginProxyGfdState *state) {
  int signalOp;
  uint64_t signalVal;

  uint64_t size = gfd->qword[mcclGinProxyGfdHeader].header.size;
  uint64_t srcOff;
  void *srcHandle;
  if (gfd->qword[mcclGinProxyGfdHeader].header.op & mcclGinProxyOpWithInline) {
    uint64_t *inlineVal = &hostGpuCtx->inlines[gfd - hostGpuCtx->queues];
    srcOff = (uint64_t)&inlineVal[0] - (uint64_t)hostGpuCtx->inlines;
    // reconstruct the inline value from the two qwords
    *inlineVal = gfd->qword[mcclGinProxyGfdInlineLow].inlineLow.inlineValLow;
    if (size == 8) {
      *inlineVal |= (uint64_t)gfd->qword[mcclGinProxyGfdInlineLow].inlineLow.inlineValLow2 << 32;
      *inlineVal |= (uint64_t)gfd->qword[mcclGinProxyGfdInlineHigh].inlineHigh.inlineValHigh << 48;
    }
    srcHandle = hostGpuCtx->inlinesMhandle;
  } else {
    srcOff = gfd->qword[mcclGinProxyGfdSrcOff].srcOff.srcOff;
    srcHandle = (void *)(uint64_t)gfd->qword[mcclGinProxyGfdSrcHandle].srcHandle.srcHandle;
  }
  uint64_t dstOff = gfd->qword[mcclGinProxyGfdDstOff].dstOff.dstOff;
  void *dstHandle = (void *)(uint64_t)gfd->qword[mcclGinProxyGfdDstHandle].dstHandle.dstHandle;

  switch (gfd->qword[mcclGinProxyGfdHeader].header.op & mcclGinProxyOpBaseMask) {
    case mcclGinProxyOpPut:
      signalOp = mapGfdOpToCollNetOp(gfd);
      if (signalOp == -1) {
        // First cast from 63 bits to 64 bits and then to void * to avoid warnings
        MCCLCHECK(ginComm->iput(collComm, srcOff, srcHandle, size, dstOff, dstHandle,
                                targetRank, &state->request));
      } else {
        // reconstruct the signal value from the two qwords
        signalVal = gfd->qword[mcclGinProxyGfdCompletion].completion.signalValLow;
        signalVal |= (uint64_t)gfd->qword[mcclGinProxyGfdSignalVal].signalVal.signalValLow2 << 16;
        signalVal |= (uint64_t)gfd->qword[mcclGinProxyGfdSignalVal].signalVal.signalValHigh << 32;
        uint64_t signalOff =
          gfd->qword[mcclGinProxyGfdCompletion].completion.signalId * sizeof(uint64_t);
        MCCLCHECK(ginComm->iputSignal(collComm, srcOff, srcHandle, size, dstOff, dstHandle,
                                      targetRank, signalOff, ctx->signalsGinHandle, signalVal,
                                      signalOp, &state->request));
      }
      break;
    case mcclGinProxyOpGet:
      if (ginComm->iget == NULL) {
        WARN("GIN plugin does not support GET");
        return mcclInvalidUsage;
      }
      MCCLCHECK(ginComm->iget(collComm, srcOff, srcHandle, size, dstOff, dstHandle,
                              targetRank, &state->request));
      break;
    default:
      WARN("GIN proxy GFD has unsupported op %#lx",
           (uint64_t)gfd->qword[mcclGinProxyGfdHeader].header.op);
      return mcclInternalError;
  }
  TRACE(MCCL_NET, "GFD submitted into GIN plugin - stateIdx: %lu, request: %p",
        state - hostGpuCtx->states, state->request);
  return mcclSuccess;
}

static uint64_t isPowerOfTwo(uint64_t n) { return (n > 0) && ((n & (n - 1)) == 0); }

// Check if the GIN plugin supports DMA-BUF, if so we can try to get the DMA-BUF handle from MUSA,
// if that fails we fallback to non-DMA-BUF
static mcclResult_t mcclGinProxyRegMrSym(mcclGin_t *ginComm, struct ginProxyCtx *ctx, void *addr,
                                         size_t size, int type, int mr_flags, void **mhandle,
                                         void **ginHandle) {
  if (type == MCCL_PTR_HOST) {
    MCCLCHECK(ginComm->regMrSym(ctx->collComm, addr, size, type, mr_flags, mhandle, ginHandle));
  } else if (type == MCCL_PTR_MUSA) {
    mcclResult_t dmabufResult = mcclInvalidUsage;
    if (mcclParamDmaBufEnable() && (ctx->props.ptrSupport & MCCL_PTR_DMABUF)) {
      mcclResult_t registrationResult = mcclSuccess;
      int dmabufFd = -1;
      dmabufResult = getDmaBufFd(addr, size, &dmabufFd);
      if (dmabufResult == mcclSuccess) {
        registrationResult = ginComm->regMrSymDmaBuf(ctx->collComm, addr, size, type, 0, dmabufFd,
                                                     mr_flags, mhandle, ginHandle);
        close(dmabufFd);
      }
      if (registrationResult != mcclSuccess) {
        dmabufFd = -1;
        dmabufResult = getDmaBufFd(addr, size, &dmabufFd, true);
        if (dmabufResult == mcclSuccess) {
          MCCLCHECK(ginComm->regMrSymDmaBuf(ctx->collComm, addr, size, type, 0, dmabufFd,
                                            mr_flags, mhandle, ginHandle));
          close(dmabufFd);
        }
      }
    }
    // Fallback to non-DMA-BUF if the DMA-BUF handle is not supported
    if (dmabufResult != mcclSuccess) {
      MCCLCHECK(ginComm->regMrSym(ctx->collComm, addr, size, type, mr_flags, mhandle, ginHandle));
    }
  } else {
    return mcclInvalidUsage;
  }

  return mcclSuccess;
}

mcclResult_t mcclGinProxyCreateContext(struct mcclComm *comm, void *collComm, int devId,
                                       int nSignals, int nCounters, void **outGinCtx,
                                       mcclNetDeviceHandle_v11_t **outDevHandle) {
  mcclGin_t *ginComm = (mcclGin_t *)comm->sharedRes->ginState.mcclGin;

  if (!mcclGdrCopy)
    INFO(MCCL_NET, "GIN Proxy will not be using GDRCopy");

  struct ginProxyCtx *proxyCtx = NULL;
  MCCLCHECK(mcclCalloc(&proxyCtx, 1));

  proxyCtx->comm = comm;
  proxyCtx->collComm = collComm;
  proxyCtx->nSignals = nSignals;
  proxyCtx->nCounters = nCounters;

  // Sanitize the queue size
  MCCLCHECK(ginComm->getProperties(devId, &proxyCtx->props));
  uint64_t queueSize = mcclParamGinProxyQueueSize();
  uint32_t maxRequests = MCCL_NET_MAX_REQUESTS * proxyCtx->props.maxRecvs;
  if (queueSize == -1) {
    queueSize = maxRequests;
  }
  if (queueSize > maxRequests) {
    INFO(MCCL_NET,
         "MCCL_GIN_PROXY_QUEUE_SIZE is greater than the maximum outstanding requests in the GIN "
         "plugin (%d), using the default/maximum value instead",
         maxRequests);
    queueSize = maxRequests;
  }
  if (queueSize < 1) {
    INFO(MCCL_NET,
         "MCCL_GIN_PROXY_QUEUE_SIZE is less than 1, using the default/maximum value instead");
    queueSize = maxRequests;
  }
  if (!isPowerOfTwo(queueSize)) {
    INFO(
      MCCL_NET,
      "MCCL_GIN_PROXY_QUEUE_SIZE is not a power of two, using the default/maximum value instead");
    queueSize = maxRequests;
  }

  // Allocate the counters on the GPU or CPU depending on GDR
  MCCLCHECK(allocMemCPUAccessible(&proxyCtx->counters, &proxyCtx->countersDev, nCounters,
                                  MU_MEMHOSTALLOC_WRITECOMBINED,
                                  &proxyCtx->countersGdrHandle));

  // Allocate the signals on the GPU and then register the memory region with the GIN plugin.
  // Enforcing strong ordering on the signals mr is vital to ensure ordering between puts and
  // signals.
  size_t signalsBufSize = nSignals * sizeof(uint64_t);
  size_t signalsAllocSize = signalsBufSize;
  ALIGN_SIZE(signalsAllocSize, (size_t)sysconf(_SC_PAGESIZE));
  MCCLCHECK(mcclMuMemAlloc((void **)&proxyCtx->signalsDev, &proxyCtx->signalsCumemhandle,
                           MU_MEM_HANDLE_TYPE_NONE, signalsAllocSize));
  MUSACHECK(musaMemset(proxyCtx->signalsDev, 0, signalsAllocSize));
  MCCLCHECK(mcclGinProxyRegMrSym(ginComm, proxyCtx, proxyCtx->signalsDev, signalsAllocSize,
                                 MCCL_PTR_MUSA, MCCL_NET_MR_FLAG_FORCE_SO,
                                 &proxyCtx->signalsMhandle, &proxyCtx->signalsGinHandle));

  MCCLCHECK(mcclCalloc(&proxyCtx->hostGpuCtx, 1));
  struct ginProxyHostGpuCtx *hostGpuCtx = proxyCtx->hostGpuCtx;
  hostGpuCtx->queueSize = queueSize;
  size_t queuesLength = hostGpuCtx->queueSize * comm->nRanks;
  MCCLCHECK(mcclCalloc(&hostGpuCtx->states, queuesLength));
  MCCLCHECK(mcclCalloc(&hostGpuCtx->cisShadow, comm->nRanks));
  MCCLCHECK(mcclCalloc(&hostGpuCtx->sis, comm->nRanks));
  MCCLCHECK(mcclCalloc(&hostGpuCtx->inlines, queuesLength));
  MCCLCHECK(mcclGinProxyRegMrSym(ginComm, proxyCtx, hostGpuCtx->inlines,
                                       queuesLength * sizeof(uint64_t), MCCL_PTR_HOST, 0,
                                       &hostGpuCtx->inlinesMhandle, &hostGpuCtx->inlinesGinHandle));

  mcclGinProxyGpuCtx_t devGpuCtx_h;
  devGpuCtx_h.nranks = comm->nRanks;
  devGpuCtx_h.queueSize = hostGpuCtx->queueSize;
  devGpuCtx_h.counters = proxyCtx->countersDev;
  devGpuCtx_h.signals = proxyCtx->signalsDev;
  MCCLCHECK(mcclMusaCalloc(&devGpuCtx_h.pis, comm->nRanks));

  // Allocate the GFD queues, CIs, counters, signals and test/wait variables on the either the CPU
  // or GPU.
  MCCLCHECK(allocMemCPUAccessible(&hostGpuCtx->queues, &devGpuCtx_h.queues, queuesLength, 0,
                                        NULL, true /*forceHost*/));
  MCCLCHECK(allocMemCPUAccessible(&hostGpuCtx->cis, &devGpuCtx_h.cis, comm->nRanks,
                                        MU_MEMHOSTALLOC_WRITECOMBINED, &hostGpuCtx->cisGdrHandle));

  mcclGinProxyGpuCtx_t *devGpuCtx_d = NULL;
  MCCLCHECK(mcclMusaCalloc(&devGpuCtx_d, 1));
  // Copy the proxy's devGpuCtx to the GPU
  MCCLCHECK(mcclMusaMemcpy(devGpuCtx_d, &devGpuCtx_h, 1));

  mcclNetDeviceHandle_v11_t *devHandle = NULL;
  MCCLCHECK(mcclCalloc(&devHandle, 1));
  devHandle->netDeviceType = MCCL_NET_DEVICE_GIN_PROXY;
  devHandle->netDeviceVersion = MCCL_GIN_PROXY_VERSION;
  devHandle->handle = (void *)devGpuCtx_d;
  devHandle->size = 0;
  devHandle->needsProxyProgress = 1;

  proxyCtx->devHandle = devHandle;

  *outDevHandle = devHandle;
  *outGinCtx = proxyCtx;

  return mcclSuccess;
}

mcclResult_t mcclGinProxyResetSignalsCounters(void *ginCtx, uint32_t signal0, int nSignals,
                                              uint32_t counter0, int nCounters) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  if (ctx == nullptr || nSignals < 0 || nCounters < 0 ||
      signal0 > (uint32_t)ctx->nSignals ||
      nSignals > ctx->nSignals - (int)signal0 ||
      counter0 > (uint32_t)ctx->nCounters ||
      nCounters > ctx->nCounters - (int)counter0) {
    return mcclInvalidArgument;
  }

  if (nSignals != 0) {
    MUSACHECK(musaMemset(ctx->signalsDev + signal0, 0,
                         (size_t)nSignals * sizeof(*ctx->signalsDev)));
  }
  if (nCounters != 0) {
    // The proxy thread updates the CPU mapping while device code reads the
    // device mapping. Clear both views when GDRCopy is enabled.
    memset(ctx->counters + counter0, 0,
           (size_t)nCounters * sizeof(*ctx->counters));
    if (ctx->countersGdrHandle != nullptr) {
      MUSACHECK(musaMemset(ctx->countersDev + counter0, 0,
                           (size_t)nCounters * sizeof(*ctx->countersDev)));
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclGinProxyRegister(mcclGin_t *ginComm, void *ginCtx, void *addr, size_t size,
                                  int type, int mr_flags, void **mhandle, void **ginHandle) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  // Register the memory region with the GIN plugin
  MCCLCHECK(mcclGinProxyRegMrSym(ginComm, ctx, addr, size, type, mr_flags, mhandle, ginHandle));
  return mcclSuccess;
}

mcclResult_t mcclGinProxyDeregister(mcclGin_t *ginComm, void *ginCtx, void *mhandle) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  // Deregister the memory region with the GIN plugin
  MCCLCHECK(ginComm->deregMrSym(ctx->collComm, mhandle));
  return mcclSuccess;
}

mcclResult_t mcclGinProxyDestroyContext(mcclGin_t *ginComm, void *ginCtx) {
  if (!ginCtx) return mcclSuccess;
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;

  // Free counters
  if (ctx) {
    if (ctx->counters || ctx->countersGdrHandle)
      freeMemCPUAccessible(ctx->counters, ctx->countersGdrHandle);

    // Free signals
    if (ginComm && ctx->collComm && ctx->signalsMhandle)
      ginComm->deregMrSym(ctx->collComm, ctx->signalsMhandle);
    if (ctx->signalsDev) mcclMuMemFree(ctx->signalsDev);

    // Free hostGpuCtx and its allocations
    struct ginProxyHostGpuCtx *hostGpuCtx = ctx->hostGpuCtx;
    if (hostGpuCtx) {
      if (hostGpuCtx->cisShadow) free(hostGpuCtx->cisShadow);
      if (hostGpuCtx->sis) free(hostGpuCtx->sis);
      if (hostGpuCtx->states) free(hostGpuCtx->states);
      if (hostGpuCtx->inlines) free(hostGpuCtx->inlines);
      if (ginComm && ctx->collComm && hostGpuCtx->inlinesMhandle)
        ginComm->deregMrSym(ctx->collComm, hostGpuCtx->inlinesMhandle);
      if (hostGpuCtx->queues) freeMemCPUAccessible(hostGpuCtx->queues, NULL);
      if (hostGpuCtx->cis || hostGpuCtx->cisGdrHandle)
        freeMemCPUAccessible(hostGpuCtx->cis, hostGpuCtx->cisGdrHandle);
      free(hostGpuCtx);
    }

    mcclNetDeviceHandle_v11_t *devHandle = (mcclNetDeviceHandle_v11_t *)ctx->devHandle;
    if (devHandle) {
      if (devHandle->handle) mcclMusaFree((void *)devHandle->handle);
      free(devHandle);
    }

    free(ctx);
  }

  return mcclSuccess;
}

mcclResult_t mcclGinProxyProgress(mcclGin_t *ginComm, void *ginCtx) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;

  MCCLCHECK(proxyGinPollCompletions(ginComm, ctx->collComm, ctx, ctx->hostGpuCtx));
  for (int targetRank = 0; targetRank < ctx->comm->nRanks; targetRank++) {
    // Poll on the GFD queue
    mcclGinProxyGfd_t gfd;
    struct ginProxyGfdState *state = NULL;
    if (proxyGinPollGfd(ctx, ctx->hostGpuCtx, targetRank, &gfd, &state)) {
      mcclResult_t ret =
        proxyGinProcessGfd(ginComm, ctx->collComm, ctx, ctx->hostGpuCtx, targetRank, &gfd, state);
      if (ret) ctx->hasError = ret;
      MCCLCHECK(ret);
    }
    if (ginComm->ginProgress) ginComm->ginProgress(ctx->collComm);
  }

  return mcclSuccess;
}

mcclResult_t mcclGinProxyQueryLastError(mcclGin_t *ginComm, void *ginCtx, bool *hasError) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  *hasError = ctx->hasError;
  return mcclSuccess;
}
