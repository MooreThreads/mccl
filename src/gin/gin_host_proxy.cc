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
#include <mutex>
#include <strings.h>
#include <unistd.h>
#include "mccl.h"
#include "comm.h"
#include "gin/gin_host.h"
#include "alloc.h"
#include "checks.h"
#include "param.h"
#include "gdrwrap.h"
#include "musawrap.h"
#include "plugin/mccl_net.h"
#include "plugin/mccl_rma.h"
#include "rma/rma_properties.h"
#include "mccl_device/gin/proxy/gin_proxy_device_host_common.h"

// GIN Proxy is an adapter over the process-selected RMA provider. The table is
// published once because communicator initialization may run concurrently.
// GIN and Direct RMA still own distinct provider contexts.
static std::once_flag rmaBackendOnce;
static mcclRma_t *rmaBackend;
extern int64_t mcclParamGinType();

mcclGin_t mcclGinProxy = {
  NULL, NULL, NULL, NULL, NULL, NULL,
  NULL, // createContext: use mcclGinProxyCreateRmaContext
  NULL, NULL, NULL, NULL,
  NULL, NULL,
  NULL, NULL, NULL,
  NULL, // progress: use mcclGinProxyProgressRma
  NULL, // queryLastError: use mcclGinProxyQueryLastErrorRma
  NULL,
  NULL, NULL
};

static mcclResult_t mcclGinProxyGetProperties(
    int dev, mcclNetProperties_t* props) {
  if (rmaBackend == nullptr || rmaBackend->getProperties == nullptr)
    return mcclInvalidUsage;
  mcclNetProperties_v12_t rmaProps = {};
  MCCLCHECK(rmaBackend->getProperties(dev, &rmaProps));
  return mcclNetCopyProperties(rmaProps, props);
}

mcclResult_t mcclGinProxyInit(struct mcclComm *comm) {
  if (comm == nullptr || comm->rmaState.rmaBackend == nullptr) {
    WARN("GIN Proxy: RMA backend not found");
    return mcclInvalidArgument;
  }
  mcclRma_t *selected = comm->rmaState.rmaBackend;
  std::call_once(rmaBackendOnce, [selected]() {
    rmaBackend = selected;
    mcclGinProxy.name = selected->name;
    mcclGinProxy.init = selected->init;
    mcclGinProxy.devices = selected->devices;
    mcclGinProxy.getProperties = mcclGinProxyGetProperties;
    mcclGinProxy.listen = selected->listen;
    mcclGinProxy.connect = selected->connect;
    mcclGinProxy.closeColl = selected->closeColl;
    mcclGinProxy.closeListen = selected->closeListen;
    mcclGinProxy.finalize = selected->finalize;
  });
  if (rmaBackend != selected) {
    WARN("GIN Proxy: RMA backend changed from %s to %s",
         rmaBackend ? rmaBackend->name : "none", selected->name);
    return mcclInvalidUsage;
  }

  // Preserve GDAKI. Proxy selection is finalized here, after the independent
  // RMA plugin has been acquired; the NET plugin no longer exposes a second IB
  // implementation solely to bootstrap GIN Proxy.
  struct mcclGinState *ginState = &comm->sharedRes->ginState;
  if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI ||
      mcclParamGinType() == MCCL_NET_DEVICE_GIN_GDAKI) return mcclSuccess;
  ginState->ginType = MCCL_NET_DEVICE_GIN_PROXY;
  ginState->mcclGin = &mcclGinProxy;
  return mcclSuccess;
}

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
  int contextId;
  size_t queueSize;
  uint8_t flushesAllPutsOnAnySignal;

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

struct ginProxyCtx;

struct ginProxyBackendOps {
  mcclResult_t (*test)(struct ginProxyCtx *ctx, void *request, int *done);
  mcclResult_t (*put)(struct ginProxyCtx *ctx, int contextId,
                      uint64_t srcOff, void *srcMhandle,
                      size_t size, uint64_t dstOff, void *dstMhandle,
                      uint32_t rank, void **request);
  mcclResult_t (*putSignal)(struct ginProxyCtx *ctx, int contextId, uint64_t srcOff,
                            void *srcMhandle, size_t size, uint64_t dstOff,
                            void *dstMhandle, uint32_t rank, uint64_t signalOff,
                            void *signalMhandle, uint64_t signalValue,
                            uint32_t signalOp, bool isStrongSignal,
                            void **request);
  mcclResult_t (*get)(struct ginProxyCtx *ctx, int contextId,
                      uint64_t srcOff, void *srcMhandle,
                      size_t size, uint64_t dstOff, void *dstMhandle,
                      uint32_t rank, void **request);
  mcclResult_t (*progress)(struct ginProxyCtx *ctx);
};

struct ginProxyCtx {
  struct mcclComm *comm;
  void *collComm;
  mcclRma_t *rmaBackend;
  const struct ginProxyBackendOps *backendOps;
  void *rmaCtx;
  mcclNetDeviceHandle_v11_t *devHandle;
  uint32_t *pisDev;
  mcclNetProperties_v12_t props;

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
  int nContexts;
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
  INFO(MCCL_ALLOC,
       "getDmaBufFd: export rejected by MUSA addr=%p size=%zu alignedSize=%zu status=%d "
       "(pageAlignedAddr=%d)", addr, length, alignedSize, (int)status,
       ((uintptr_t)addr % hostPageSize) == 0);
  return mcclInvalidUsage;
#endif

  return mcclInvalidUsage;
}

static mcclResult_t proxyRmaTest(struct ginProxyCtx *ctx, void *request, int *done) {
  return ctx->rmaBackend->test(ctx->collComm, request, done);
}

static mcclResult_t proxyRmaPut(struct ginProxyCtx *ctx, int contextId,
                                uint64_t srcOff, void *srcMhandle,
                                size_t size, uint64_t dstOff, void *dstMhandle,
                                uint32_t rank, void **request) {
  return ctx->rmaBackend->iput(ctx->rmaCtx, contextId, srcOff, srcMhandle, size, dstOff,
                              dstMhandle, rank, mcclRmaOptFlagsDefault, request);
}

static mcclResult_t proxyRmaPutSignal(struct ginProxyCtx *ctx, int contextId, uint64_t srcOff,
                                      void *srcMhandle, size_t size, uint64_t dstOff,
                                      void *dstMhandle, uint32_t rank, uint64_t signalOff,
                                      void *signalMhandle, uint64_t signalValue,
                                      uint32_t signalOp, bool isStrongSignal,
                                      void **request) {
  return ctx->rmaBackend->iputSignal(ctx->rmaCtx, contextId, srcOff, srcMhandle, size, dstOff,
                                    dstMhandle, rank, signalOff, signalMhandle,
                                    signalValue, signalOp, isStrongSignal,
                                    mcclRmaOptFlagsDefault, request);
}

static mcclResult_t proxyRmaGet(struct ginProxyCtx *ctx, int contextId,
                                uint64_t srcOff, void *srcMhandle,
                                size_t size, uint64_t dstOff, void *dstMhandle,
                                uint32_t rank, void **request) {
  if (ctx->rmaBackend->iget == nullptr) return mcclInvalidUsage;
  return ctx->rmaBackend->iget(ctx->rmaCtx, contextId, srcOff, srcMhandle, size, dstOff,
                              dstMhandle, rank, mcclRmaOptFlagsDefault, request);
}

static mcclResult_t proxyRmaProgress(struct ginProxyCtx *ctx) {
  return ctx->rmaBackend->rmaProgress == nullptr ? mcclSuccess :
    ctx->rmaBackend->rmaProgress(ctx->rmaCtx);
}

static const struct ginProxyBackendOps rmaBackendOps = {
  proxyRmaTest, proxyRmaPut, proxyRmaPutSignal, proxyRmaGet, proxyRmaProgress
};

static mcclResult_t proxyGinPollCompletions(struct ginProxyCtx *ctx,
                                            struct ginProxyHostGpuCtx *hostGpuCtx) {
  for (int targetRank = 0; targetRank < ctx->comm->nRanks; targetRank++) {
    // loop on all seen but unconsumed GFDs
    for (uint32_t i = hostGpuCtx->cisShadow[targetRank]; i < hostGpuCtx->sis[targetRank]; i++) {
      uint32_t idx = i & (hostGpuCtx->queueSize - 1);
      struct ginProxyGfdState *state =
        &hostGpuCtx->states[targetRank * hostGpuCtx->queueSize + idx];
      // no need to poll if already done
      if (!state->done) {
        MCCLCHECK(ctx->backendOps->test(ctx, state->request, &state->done));
        if (state->done) {
          TRACE(MCCL_NET, "GFD completed - stateIdx: %lu, request: %p", state - hostGpuCtx->states,
                state->request);
          // update the counter specified in the GFD
          if (state->op & mcclGinProxyOpWithCounter) {
            const int counterIndex =
                hostGpuCtx->contextId * ctx->nCounters + state->counterId;
            __atomic_store_n(&ctx->counters[counterIndex], ctx->counters[counterIndex] + 1,
                             __ATOMIC_RELAXED);
            TRACE(MCCL_NET, "Updated counter %d to %ld", state->counterId,
                  ctx->counters[counterIndex]);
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
  __atomic_load(&q[idx].qword[mcclGinProxyGfdHeader].raw, &qword.raw, __ATOMIC_ACQUIRE);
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
  (*state)->op = (mcclGinProxyOp_t)(gfd->qword[mcclGinProxyGfdHeaderExt].headerExt.op);
  (*state)->counterId = gfd->qword[mcclGinProxyGfdCompletion].completion.counterId;
  (*state)->done = 0;
  (*state)->request = NULL;

  TRACE(MCCL_NET,
        "GFD to target PE %d raw idx: %u, idx: %u - op: %#lx, size: %lu, srcOff: %lu, dstOff: %lu, "
        "srcHandle: %lu, dstHandle: %lu, counterId: %u, signalId: %u, stateIdx: %u",
        targetRank, hostGpuCtx->sis[targetRank], idx, gfd->qword[mcclGinProxyGfdHeaderExt].headerExt.op,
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

static inline uint64_t extractGfdSignalVal(mcclGinProxyGfd_t *gfd) {
  uint64_t signalVal = gfd->qword[mcclGinProxyGfdCompletion].completion.signalValLow;
  signalVal |= (uint64_t)gfd->qword[mcclGinProxyGfdSignalVal].signalVal.signalValLow2 << 16;
  signalVal |= (uint64_t)gfd->qword[mcclGinProxyGfdSignalVal].signalVal.signalValHigh << 32;
  return signalVal;
}

static inline bool extractGfdRequestedStrong(mcclGinProxyGfd_t *gfd) {
  return (gfd->qword[mcclGinProxyGfdHeaderExt].headerExt.op &
          mcclGinProxyOpWeakSignal) == 0;
}

static int mapGfdOpToCollNetOp(mcclGinProxyGfd_t *gfd) {
  switch (gfd->qword[mcclGinProxyGfdHeaderExt].headerExt.op & mcclGinProxyOpSignalMask) {
    case mcclGinProxyOpWithSignalInc:
      return MCCL_NET_SIGNAL_OP_INC;
    case mcclGinProxyOpWithSignalAdd:
      return MCCL_NET_SIGNAL_OP_ADD;
    default:
      return -1;
  }
}

static mcclResult_t proxyGinProcessGfd(struct ginProxyCtx *ctx,
                                       struct ginProxyHostGpuCtx *hostGpuCtx, int targetRank,
                                       mcclGinProxyGfd_t *gfd, struct ginProxyGfdState *state) {
  int signalOp;
  uint64_t signalVal;

  // A VA signal is a signal-only GFD: it carries the signal window handle and
  // GIN-relative offset instead of a put, so it is dispatched before the
  // put/get switch and never reads the source fields.
  if (gfd->qword[mcclGinProxyGfdHeaderExt].headerExt.op & mcclGinProxyOpVASignal) {
    uint64_t vaSignalOff = gfd->qword[mcclGinProxyGfdVASignalOff].vaSignalOff.vaSignalOff;
    void *vaSignalHandle =
      (void *)(uint64_t)gfd->qword[mcclGinProxyGfdVASignalHandle].vaSignalHandle.vaSignalHandle;
    signalVal = extractGfdSignalVal(gfd);
    signalOp = mapGfdOpToCollNetOp(gfd);
    MCCLCHECK(ctx->backendOps->putSignal(ctx, hostGpuCtx->contextId,
                                         0, nullptr, 0, 0, nullptr, targetRank,
                                         vaSignalOff, vaSignalHandle, signalVal, signalOp,
                                         extractGfdRequestedStrong(gfd),
                                         &state->request));
    return mcclSuccess;
  }

  uint64_t size = gfd->qword[mcclGinProxyGfdHeader].header.size;
  uint64_t srcOff;
  void *srcHandle;
  if (gfd->qword[mcclGinProxyGfdHeaderExt].headerExt.op & mcclGinProxyOpWithInline) {
    uint64_t *inlineVal = &hostGpuCtx->inlines[state - hostGpuCtx->states];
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

  switch (gfd->qword[mcclGinProxyGfdHeaderExt].headerExt.op & mcclGinProxyOpBaseMask) {
    case mcclGinProxyOpPut:
      signalOp = mapGfdOpToCollNetOp(gfd);
      if (signalOp == -1) {
        // First cast from 63 bits to 64 bits and then to void * to avoid warnings
        MCCLCHECK(ctx->backendOps->put(ctx, hostGpuCtx->contextId,
                                       srcOff, srcHandle, size, dstOff, dstHandle,
                                       targetRank, &state->request));
      } else {
        // reconstruct the signal value from the two qwords
        signalVal = extractGfdSignalVal(gfd);
        uint64_t signalOff =
          (hostGpuCtx->contextId * ctx->nSignals +
           gfd->qword[mcclGinProxyGfdCompletion].completion.signalId) * sizeof(uint64_t);
        MCCLCHECK(ctx->backendOps->putSignal(ctx, hostGpuCtx->contextId,
                                             srcOff, srcHandle, size, dstOff,
                                             dstHandle, targetRank, signalOff,
                                             ctx->signalsGinHandle, signalVal, signalOp,
                                             extractGfdRequestedStrong(gfd),
                                             &state->request));
      }
      break;
    case mcclGinProxyOpGet:
      {
        mcclResult_t result = ctx->backendOps->get(ctx, hostGpuCtx->contextId,
                                                   srcOff, srcHandle, size, dstOff,
                                                   dstHandle, targetRank, &state->request);
        if (result == mcclInvalidUsage) WARN("GIN proxy backend does not support GET");
        MCCLCHECK(result);
      }
      break;
    default:
      WARN("GIN proxy GFD has unsupported op %#lx",
           (uint64_t)gfd->qword[mcclGinProxyGfdHeaderExt].headerExt.op);
      return mcclInternalError;
  }
  TRACE(MCCL_NET, "GFD submitted into GIN plugin - stateIdx: %lu, request: %p",
        state - hostGpuCtx->states, state->request);
  return mcclSuccess;
}

static uint64_t isPowerOfTwo(uint64_t n) { return (n > 0) && ((n & (n - 1)) == 0); }

static mcclResult_t mcclGinProxyDestroyContextInternal(struct ginProxyCtx *ctx);

static mcclResult_t proxyBackendDeregister(struct ginProxyCtx *ctx, void *mhandle) {
  return ctx->rmaBackend->deregMrSym(ctx->collComm, mhandle);
}

// Device memory registered through the legacy IOVA/VA path is mapped by
// mt-peermem, which cannot back a buffer larger than 2 GiB when the device page
// size is 4 KiB. The same buffer registered through DMA-BUF reaches KMD
// directly and is not affected, so DMA-BUF is the default and IOVA/VA is the
// fallback. The mechanism is a property of each buffer (pointer type, alignment,
// allocation shape), so a single setting cannot force it globally:
// MCCL_DEFAULT_RMA_MR_TYPE only picks which mechanism is tried first for device
// memory. If the preferred one fails, the other one is tried and the downgrade
// is logged explicitly.
enum {
  MCCL_RMA_MR_TYPE_AUTO = 0,
  MCCL_RMA_MR_TYPE_DMABUF = 1,
  MCCL_RMA_MR_TYPE_IOVA = 2,
};

static const char* mcclRmaMrTypeName(int mrType) {
  switch (mrType) {
    case MCCL_RMA_MR_TYPE_DMABUF: return "dmabuf";
    case MCCL_RMA_MR_TYPE_IOVA: return "iova";
    default: return "auto";
  }
}

static int mcclRmaMrTypeInit() {
  const char* env = mcclGetEnv("MCCL_DEFAULT_RMA_MR_TYPE");
  if (env == nullptr || env[0] == '\0' || strcasecmp(env, "auto") == 0) return MCCL_RMA_MR_TYPE_AUTO;
  if (strcasecmp(env, "dmabuf") == 0) return MCCL_RMA_MR_TYPE_DMABUF;
  if (strcasecmp(env, "iova") == 0) return MCCL_RMA_MR_TYPE_IOVA;
  MCCL_WARN_EVENT(MCCL_DOMAIN_CONFIGURATION, MCCL_ALL,
                  "MCCL_DEFAULT_RMA_MR_TYPE='%s' is not one of auto|dmabuf|iova, using auto", env);
  return MCCL_RMA_MR_TYPE_AUTO;
}

// Registration is not a hot path, so the hint is read per call. That keeps the
// setting observable and testable instead of frozen on first use.
static int mcclRmaMrType() {
  return mcclRmaMrTypeInit();
}

struct mcclRmaMrDmaBufAttempt {
  mcclResult_t result = mcclInvalidUsage;
  mcclResult_t exportResult = mcclInvalidUsage;
  mcclResult_t registrationResult = mcclInvalidUsage;
};

// Registers device memory through DMA-BUF. A DataDirect mapping can be rejected
// for ordinary allocations, so the same range is retried as a plain DMA-BUF
// mapping before giving up on the mechanism.
static mcclRmaMrDmaBufAttempt mcclRmaTryDmaBufMr(mcclRma_t *rmaBackend, void *collComm,
                                                 void *addr, size_t size, int type,
                                                 uint64_t mrFlags, void **mhandle) {
  mcclRmaMrDmaBufAttempt attempt;
  int dmabufFd = -1;
  attempt.exportResult = getDmaBufFd(addr, size, &dmabufFd);
  if (attempt.exportResult == mcclSuccess) {
    attempt.registrationResult =
        rmaBackend->regMrSymDmaBuf(collComm, addr, size, type, 0, dmabufFd, mrFlags, mhandle);
    if (dmabufFd >= 0) close(dmabufFd);
    if (attempt.registrationResult == mcclSuccess && *mhandle != nullptr) {
      attempt.result = mcclSuccess;
      return attempt;
    }
  }

  dmabufFd = -1;
  mcclResult_t plainExport = getDmaBufFd(addr, size, &dmabufFd, true);
  if (plainExport == mcclSuccess) {
    attempt.exportResult = mcclSuccess;
    attempt.registrationResult =
        rmaBackend->regMrSymDmaBuf(collComm, addr, size, type, 0, dmabufFd, mrFlags, mhandle);
    if (dmabufFd >= 0) close(dmabufFd);
    if (attempt.registrationResult == mcclSuccess && *mhandle != nullptr) {
      attempt.result = mcclSuccess;
      return attempt;
    }
  }

  attempt.result = attempt.registrationResult == mcclSuccess ? mcclSystemError
                                                             : attempt.registrationResult;
  return attempt;
}

mcclResult_t mcclRmaRegMrSym(mcclRma_t *rmaBackend, void *collComm,
                             const mcclNetProperties_v12_t *props, void *addr,
                             size_t size, int type, uint64_t mrFlags, void **mhandle) {
  if (rmaBackend == nullptr || mhandle == nullptr) return mcclInvalidArgument;
  *mhandle = nullptr;

  const int mrType = mcclRmaMrType();
  const char* preferred = mcclRmaMrTypeName(mrType);
  const char* other = mcclRmaMrTypeName(mrType == MCCL_RMA_MR_TYPE_IOVA ? MCCL_RMA_MR_TYPE_DMABUF
                                                                        : MCCL_RMA_MR_TYPE_IOVA);
  const unsigned ptrSupport = props == nullptr ? 0u : (unsigned)props->ptrSupport;
  const long dmaBufEnable = (long)mcclParamDmaBufEnable();
  const bool dmaBufAvailable = dmaBufEnable != 0 && (ptrSupport & MCCL_PTR_DMABUF) != 0 &&
                               rmaBackend->regMrSymDmaBuf != nullptr;

  if (type != MCCL_PTR_HOST && type != MCCL_PTR_MUSA) return mcclInvalidUsage;

  if (type != MCCL_PTR_MUSA) {
    // Host memory cannot be exported as DMA-BUF in this shape (MUSA only
    // exports a whole, page-aligned allocation), so the hint applies to device
    // memory only. The host path is the normal mechanism here.
    if (mrType == MCCL_RMA_MR_TYPE_DMABUF) {
      MCCL_FALLBACK_EVENT(MCCL_DOMAIN_MEMORY, MCCL_ALL,
                          "MCCL_DEFAULT_RMA_MR_TYPE=%s applies to device memory only; "
                          "registering pointer type %d through the host path: addr=%p size=%zu",
                          preferred, type, addr, size);
    }
    return rmaBackend->regMrSym(collComm, addr, size, type, mrFlags, mhandle);
  }

  auto tryIova = [&]() -> mcclResult_t {
    mcclResult_t ret = rmaBackend->regMrSym(collComm, addr, size, type, mrFlags, mhandle);
    if (ret == mcclSuccess && *mhandle != nullptr) return mcclSuccess;
    return ret == mcclSuccess ? mcclSystemError : ret;
  };

  if (mrType == MCCL_RMA_MR_TYPE_IOVA) {
    mcclResult_t iovaResult = tryIova();
    if (iovaResult == mcclSuccess) return mcclSuccess;
    if (!dmaBufAvailable) {
      MCCL_ERROR_EVENT(MCCL_DOMAIN_MEMORY,
                       "RMA MR registration failed through the preferred %s and DMA-BUF is "
                       "unavailable: addr=%p size=%zu result=%d MCCL_DMABUF_ENABLE=%ld "
                       "ptrSupport=%#x", preferred, addr, size, iovaResult, dmaBufEnable,
                       ptrSupport);
      return iovaResult;
    }
    MCCL_FALLBACK_EVENT(MCCL_DOMAIN_MEMORY, MCCL_ALL,
                        "MCCL_DEFAULT_RMA_MR_TYPE=%s failed; retrying with %s: addr=%p "
                        "size=%zu iovaResult=%d", preferred, other, addr, size, iovaResult);
    mcclRmaMrDmaBufAttempt dmabufAttempt =
        mcclRmaTryDmaBufMr(rmaBackend, collComm, addr, size, type, mrFlags, mhandle);
    if (dmabufAttempt.result == mcclSuccess) return mcclSuccess;
    MCCL_ERROR_EVENT(MCCL_DOMAIN_MEMORY,
                     "RMA MR registration failed through both %s and %s: addr=%p size=%zu "
                     "iovaResult=%d exportResult=%d registrationResult=%d", preferred, other,
                     addr, size, iovaResult, dmabufAttempt.exportResult,
                     dmabufAttempt.registrationResult);
    return dmabufAttempt.result;
  }

  // auto and explicit dmabuf both try DMA-BUF first, then downgrade to IOVA.
  if (!dmaBufAvailable) {
    MCCL_FALLBACK_EVENT(MCCL_DOMAIN_MEMORY, MCCL_ALL,
                        "RMA MR falling back to %s because DMA-BUF is unavailable: addr=%p "
                        "size=%zu preferred=%s MCCL_DMABUF_ENABLE=%ld ptrSupport=%#x "
                        "backendSupportsDmaBuf=%d", other, addr, size, preferred, dmaBufEnable,
                        ptrSupport, rmaBackend->regMrSymDmaBuf != nullptr);
    mcclResult_t iovaResult = tryIova();
    if (iovaResult != mcclSuccess) {
      MCCL_ERROR_EVENT(MCCL_DOMAIN_MEMORY,
                       "RMA MR registration through %s failed: addr=%p size=%zu result=%d",
                       other, addr, size, iovaResult);
    }
    return iovaResult;
  }

  mcclRmaMrDmaBufAttempt dmabufAttempt =
      mcclRmaTryDmaBufMr(rmaBackend, collComm, addr, size, type, mrFlags, mhandle);
  if (dmabufAttempt.result == mcclSuccess) return mcclSuccess;

  MCCL_FALLBACK_EVENT(MCCL_DOMAIN_MEMORY, MCCL_ALL,
                      "RMA MR falling back to %s because %s registration failed: addr=%p "
                      "size=%zu preferred=%s exportResult=%d registrationResult=%d", other,
                      preferred, addr, size, preferred, dmabufAttempt.exportResult,
                      dmabufAttempt.registrationResult);
  mcclResult_t iovaResult = tryIova();
  if (iovaResult != mcclSuccess) {
    MCCL_ERROR_EVENT(MCCL_DOMAIN_MEMORY,
                     "RMA MR registration failed through both %s and %s: addr=%p size=%zu "
                     "exportResult=%d registrationResult=%d iovaResult=%d", preferred, other,
                     addr, size, dmabufAttempt.exportResult,
                     dmabufAttempt.registrationResult, iovaResult);
  }
  return iovaResult;
}

static mcclResult_t mcclGinProxyRegMrSym(struct ginProxyCtx *ctx, void *addr, size_t size,
                                         int type, int mr_flags, void **mhandle,
                                         void **ginHandle) {
  MCCLCHECK(mcclRmaRegMrSym(ctx->rmaBackend, ctx->collComm, &ctx->props, addr, size, type,
                            (uint64_t)mr_flags, mhandle));
  *ginHandle = *mhandle;
  return mcclSuccess;
}

static mcclResult_t mcclGinProxyCreateContextInternal(
    struct mcclComm *comm, mcclRma_t *rmaBackend,
    void *collComm, int devId, int nSignals, int nCounters,
    int nContexts, const mcclGinRuntimeProperties *properties, int trafficClass,
    void **outGinCtx, mcclNetDeviceHandle_v11_t **outDevHandle) {
  if (comm == nullptr || rmaBackend == nullptr || collComm == nullptr ||
      nSignals < 0 || nCounters < 0 ||
      nSignals > MCCL_GIN_PROXY_MAX_COMPLETION_INDICES ||
      nCounters > MCCL_GIN_PROXY_MAX_COMPLETION_INDICES ||
      nContexts <= 0 || outGinCtx == nullptr || outDevHandle == nullptr) {
    WARN("GIN Proxy context configuration is invalid: signals=%d counters=%d contexts=%d "
         "maxCompletionIndices=%d",
         nSignals, nCounters, nContexts,
         MCCL_GIN_PROXY_MAX_COMPLETION_INDICES);
    return mcclInvalidArgument;
  }
  *outGinCtx = nullptr;
  *outDevHandle = nullptr;
  if (properties == nullptr || properties->backendVersion < 0 ||
      properties->rankStride <= 0 ||
      (!properties->supportsCustomStride && properties->rankStride != 1)) {
    return mcclInvalidArgument;
  }
  if (!mcclGdrCopy)
    INFO(MCCL_NET, "GIN Proxy will not be using GDRCopy");

  mcclResult_t ret = mcclSuccess;
  struct ginProxyCtx *proxyCtx = NULL;
  struct ginProxyHostGpuCtx *hostGpuCtx = NULL;
  mcclGinProxyGpuCtx_t *devGpuCtx_h = NULL;
  mcclGinProxyGpuCtx_t *devGpuCtx_d = NULL;
  mcclNetDeviceHandle_v11_t *devHandle = NULL;
  uint64_t queueSize = 0;
  uint32_t maxRequests = 0;
  size_t signalsBufSize = 0;
  size_t signalsAllocSize = 0;
  size_t queuesLength = 0;
  mcclRmaConfig_t config = {nContexts, trafficClass, properties->rankStride};
  MCCLCHECKGOTO(mcclCalloc(&proxyCtx, 1), ret, fail);

  proxyCtx->comm = comm;
  proxyCtx->collComm = collComm;
  proxyCtx->rmaBackend = rmaBackend;
  proxyCtx->backendOps = &rmaBackendOps;
  proxyCtx->nContexts = nContexts;
  proxyCtx->nSignals = nSignals;
  proxyCtx->nCounters = nCounters;

  MCCLCHECKGOTO(proxyCtx->rmaBackend->createContext(collComm, &config, &proxyCtx->rmaCtx),
                ret, fail);

  // Sanitize the queue size
  MCCLCHECKGOTO(proxyCtx->rmaBackend->getProperties(devId, &proxyCtx->props), ret, fail);
  queueSize = mcclParamGinProxyQueueSize();
  maxRequests = MCCL_NET_MAX_REQUESTS * proxyCtx->props.maxRecvs;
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
  MCCLCHECKGOTO(allocMemCPUAccessible(&proxyCtx->counters, &proxyCtx->countersDev,
                                      (size_t)nCounters * nContexts,
                                      MU_MEMHOSTALLOC_WRITECOMBINED,
                                      &proxyCtx->countersGdrHandle), ret, fail);

  // Allocate the signals on the GPU and then register the memory region with the GIN plugin.
  // Enforcing strong ordering on the signals mr is vital to ensure ordering between puts and
  // signals.
  signalsBufSize = (size_t)nSignals * nContexts * sizeof(uint64_t);
  signalsAllocSize = signalsBufSize;
  ALIGN_SIZE(signalsAllocSize, (size_t)sysconf(_SC_PAGESIZE));
  MCCLCHECKGOTO(mcclMuMemAlloc((void **)&proxyCtx->signalsDev, &proxyCtx->signalsCumemhandle,
                               MU_MEM_HANDLE_TYPE_NONE, signalsAllocSize), ret, fail);
  MUSACHECKGOTO(musaMemset(proxyCtx->signalsDev, 0, signalsAllocSize), ret, fail);
  MCCLCHECKGOTO(mcclGinProxyRegMrSym(proxyCtx, proxyCtx->signalsDev, signalsAllocSize,
                                     MCCL_PTR_MUSA, MCCL_NET_MR_FLAG_FORCE_SO,
                                     &proxyCtx->signalsMhandle, &proxyCtx->signalsGinHandle),
                  ret, fail);

  MCCLCHECKGOTO(mcclCalloc(&proxyCtx->hostGpuCtx, nContexts), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&devGpuCtx_h, nContexts), ret, fail);
  MCCLCHECKGOTO(mcclMusaCalloc(&proxyCtx->pisDev,
                               (size_t)nContexts * comm->nRanks), ret, fail);
  for (int contextId = 0; contextId < nContexts; contextId++) {
    hostGpuCtx = proxyCtx->hostGpuCtx + contextId;
    mcclGinProxyGpuCtx_t *devGpuCtx = devGpuCtx_h + contextId;
    hostGpuCtx->contextId = contextId;
    hostGpuCtx->queueSize = queueSize;
    hostGpuCtx->flushesAllPutsOnAnySignal =
        properties->flushesAllPutsOnAnySignal ? 1 : 0;
    queuesLength = hostGpuCtx->queueSize * comm->nRanks;
    MCCLCHECKGOTO(mcclCalloc(&hostGpuCtx->states, queuesLength), ret, fail);
    MCCLCHECKGOTO(mcclCalloc(&hostGpuCtx->cisShadow, comm->nRanks), ret, fail);
    MCCLCHECKGOTO(mcclCalloc(&hostGpuCtx->sis, comm->nRanks), ret, fail);
    MCCLCHECKGOTO(mcclCalloc(&hostGpuCtx->inlines, queuesLength), ret, fail);
    MCCLCHECKGOTO(mcclGinProxyRegMrSym(proxyCtx, hostGpuCtx->inlines,
                                       queuesLength * sizeof(uint64_t), MCCL_PTR_HOST, 0,
                                       &hostGpuCtx->inlinesMhandle,
                                       &hostGpuCtx->inlinesGinHandle), ret, fail);

    devGpuCtx->nranks = comm->nRanks;
    devGpuCtx->queueSize = hostGpuCtx->queueSize;
    devGpuCtx->counters = proxyCtx->countersDev + (size_t)contextId * nCounters;
    devGpuCtx->signals = proxyCtx->signalsDev + (size_t)contextId * nSignals;
    devGpuCtx->flushesAllPutsOnAnySignal =
        properties->flushesAllPutsOnAnySignal ? 1 : 0;
    devGpuCtx->pis = proxyCtx->pisDev + (size_t)contextId * comm->nRanks;

    MCCLCHECKGOTO(allocMemCPUAccessible(&hostGpuCtx->queues, &devGpuCtx->queues,
                                        queuesLength, 0, NULL, true /*forceHost*/),
                  ret, fail);
    MCCLCHECKGOTO(allocMemCPUAccessible(&hostGpuCtx->cis, &devGpuCtx->cis,
                                        comm->nRanks, MU_MEMHOSTALLOC_WRITECOMBINED,
                                        &hostGpuCtx->cisGdrHandle), ret, fail);
  }

  MCCLCHECKGOTO(mcclMusaCalloc(&devGpuCtx_d, nContexts), ret, fail);
  MCCLCHECKGOTO(mcclMusaMemcpy(devGpuCtx_d, devGpuCtx_h, nContexts), ret, fail);
  free(devGpuCtx_h);
  devGpuCtx_h = NULL;

  MCCLCHECKGOTO(mcclCalloc(&devHandle, 1), ret, fail);
  devHandle->netDeviceType = MCCL_NET_DEVICE_GIN_PROXY;
  devHandle->netDeviceVersion = MCCL_GIN_PROXY_VERSION;
  devHandle->handle = (void *)devGpuCtx_d;
  devHandle->size = 0;
  devHandle->needsProxyProgress = 1;

  proxyCtx->devHandle = devHandle;

  *outDevHandle = devHandle;
  *outGinCtx = proxyCtx;

  return mcclSuccess;

fail:
  free(devGpuCtx_h);
  // Transfer allocations made before devHandle publication into ctx so the
  // normal inverse path can unwind every partial create state.
  if (proxyCtx != NULL && proxyCtx->devHandle == NULL && devGpuCtx_d != NULL) {
    mcclNetDeviceHandle_v11_t *partialHandle = NULL;
    if (mcclCalloc(&partialHandle, 1) == mcclSuccess) {
      partialHandle->handle = devGpuCtx_d;
      proxyCtx->devHandle = partialHandle;
      devGpuCtx_d = NULL;
    }
  }
  if (devGpuCtx_d != NULL) mcclMusaFree(devGpuCtx_d);
  if (proxyCtx != NULL) mcclGinProxyDestroyContextInternal(proxyCtx);
  if (outGinCtx != NULL) *outGinCtx = NULL;
  if (outDevHandle != NULL) *outDevHandle = NULL;
  return ret;
}

mcclResult_t mcclGinProxyCreateRmaContext(
    struct mcclComm *comm, mcclRma_t *rmaBackend, void *collComm, int devId,
    int nSignals, int nCounters, int nContexts,
    const mcclGinRuntimeProperties *properties,
    int trafficClass, void **outGinCtx,
    mcclNetDeviceHandle_v11_t **outDevHandle) {
  return mcclGinProxyCreateContextInternal(comm, rmaBackend, collComm, devId,
                                            nSignals, nCounters, nContexts, properties,
                                            trafficClass, outGinCtx, outDevHandle);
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

  for (int contextId = 0; contextId < ctx->nContexts; contextId++) {
    if (nSignals != 0) {
      MUSACHECK(musaMemset(
          ctx->signalsDev + (size_t)contextId * ctx->nSignals + signal0, 0,
          (size_t)nSignals * sizeof(*ctx->signalsDev)));
    }
    if (nCounters != 0) {
      // The proxy thread updates the CPU mapping while device code reads the
      // device mapping. Clear both views when GDRCopy is enabled.
      uint64_t *counters =
          ctx->counters + (size_t)contextId * ctx->nCounters + counter0;
      memset(counters, 0, (size_t)nCounters * sizeof(*ctx->counters));
      if (ctx->countersGdrHandle != nullptr) {
        MUSACHECK(musaMemset(
            ctx->countersDev + (size_t)contextId * ctx->nCounters + counter0, 0,
            (size_t)nCounters * sizeof(*ctx->countersDev)));
      }
    }
  }
  return mcclSuccess;
}

static mcclResult_t mcclGinProxyDestroyContextInternal(struct ginProxyCtx *ctx) {
  if (!ctx) return mcclSuccess;

  if (ctx->rmaCtx != nullptr) {
    MCCLCHECK(ctx->rmaBackend->destroyContext(ctx->rmaCtx));
    ctx->rmaCtx = nullptr;
  }

  // Free counters
  if (ctx) {
    if (ctx->counters || ctx->countersGdrHandle)
      freeMemCPUAccessible(ctx->counters, ctx->countersGdrHandle);

    // Free signals
    if (ctx->collComm && ctx->signalsMhandle)
      proxyBackendDeregister(ctx, ctx->signalsMhandle);
    if (ctx->signalsDev) mcclMuMemFree(ctx->signalsDev);

    // Free hostGpuCtx and its allocations
    if (ctx->hostGpuCtx) {
      for (int contextId = 0; contextId < ctx->nContexts; contextId++) {
        struct ginProxyHostGpuCtx *hostGpuCtx = ctx->hostGpuCtx + contextId;
        if (hostGpuCtx->cisShadow) free(hostGpuCtx->cisShadow);
        if (hostGpuCtx->sis) free(hostGpuCtx->sis);
        if (hostGpuCtx->states) free(hostGpuCtx->states);
        if (hostGpuCtx->inlines) free(hostGpuCtx->inlines);
        if (ctx->collComm && hostGpuCtx->inlinesMhandle)
          proxyBackendDeregister(ctx, hostGpuCtx->inlinesMhandle);
        if (hostGpuCtx->queues) freeMemCPUAccessible(hostGpuCtx->queues, NULL);
        if (hostGpuCtx->cis || hostGpuCtx->cisGdrHandle)
          freeMemCPUAccessible(hostGpuCtx->cis, hostGpuCtx->cisGdrHandle);
      }
      free(ctx->hostGpuCtx);
    }

    mcclNetDeviceHandle_v11_t *devHandle = (mcclNetDeviceHandle_v11_t *)ctx->devHandle;
    if (devHandle) {
      if (devHandle->handle) mcclMusaFree((void *)devHandle->handle);
      free(devHandle);
    }
    if (ctx->pisDev) mcclMusaFree(ctx->pisDev);

    free(ctx);
  }

  return mcclSuccess;
}

mcclResult_t mcclGinProxyRegisterRma(void *ginCtx, void *addr, size_t size, int type,
                                     int mrFlags, void **mhandle, void **ginHandle) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  if (ctx == nullptr || ctx->rmaBackend == nullptr) return mcclInvalidArgument;
  return mcclGinProxyRegMrSym(ctx, addr, size, type, mrFlags, mhandle, ginHandle);
}

mcclResult_t mcclGinProxyDeregisterRma(void *ginCtx, void *mhandle) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  if (ctx == nullptr || ctx->rmaBackend == nullptr) return mcclInvalidArgument;
  return proxyBackendDeregister(ctx, mhandle);
}

mcclResult_t mcclGinProxyDestroyRmaContext(void *ginCtx) {
  if (ginCtx == nullptr) return mcclSuccess;
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  if (ctx->rmaBackend == nullptr) return mcclInvalidArgument;
  return mcclGinProxyDestroyContextInternal(ctx);
}

mcclResult_t mcclGinProxyProgressRma(void *ginCtx) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  if (ctx == nullptr || ctx->rmaBackend == nullptr) return mcclInvalidArgument;
  for (int contextId = 0; contextId < ctx->nContexts; contextId++) {
    struct ginProxyHostGpuCtx *hostGpuCtx = ctx->hostGpuCtx + contextId;
    MCCLCHECK(proxyGinPollCompletions(ctx, hostGpuCtx));
    for (int targetRank = 0; targetRank < ctx->comm->nRanks; targetRank++) {
      mcclGinProxyGfd_t gfd;
      struct ginProxyGfdState *state = NULL;
      if (proxyGinPollGfd(ctx, hostGpuCtx, targetRank, &gfd, &state)) {
        mcclResult_t ret = proxyGinProcessGfd(ctx, hostGpuCtx, targetRank, &gfd, state);
        if (ret) ctx->hasError = ret;
        MCCLCHECK(ret);
      }
    }
  }
  return ctx->backendOps->progress(ctx);
}

mcclResult_t mcclGinProxyQueryLastErrorRma(void *ginCtx, bool *hasError) {
  struct ginProxyCtx *ctx = (struct ginProxyCtx *)ginCtx;
  if (ctx == nullptr || ctx->rmaBackend == nullptr) return mcclInvalidArgument;
  *hasError = ctx->hasError;
  if (ctx->hasError == mcclSuccess && ctx->rmaBackend->queryLastError != nullptr)
    MCCLCHECK(ctx->rmaBackend->queryLastError(ctx->rmaCtx, hasError));
  return mcclSuccess;
}
