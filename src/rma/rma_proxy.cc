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

#include <algorithm>
#include <thread>
#include <unistd.h>
#include "rma/rma.h"
#include "alloc.h"
#include "bootstrap.h"
#include "checks.h"
#include "comm.h"
#include "core.h"
#include "gdrwrap.h"
#include "musawrap.h"
#include "net.h"

static mcclGin_t* mcclRmaProxyGin(struct mcclComm* comm) {
  mcclGin_t* gin = comm->sharedRes->ginState.mcclGin;
  if (gin != nullptr && gin->iput != nullptr && gin->iputSignal != nullptr && gin->test != nullptr) {
    return gin;
  }
  return gin == &mcclGinIbGdaki ? &mcclGinIbProxy : nullptr;
}

static mcclResult_t mcclRmaProxyRegisterMemory(struct mcclComm* comm, void* address, size_t size,
                                               void** hostWins, mcclGinWindow_t* devWins) {
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  mcclGin_t* rmaGin = state->mcclGin;
  if (rmaGin == nullptr) {
    WARN("GIN backend %s does not support host RMA", state->mcclGin ? state->mcclGin->name : "none");
    return mcclInvalidUsage;
  }
  if (state->ginCommCount <= 0) return mcclInvalidUsage;
  for (int i = 0; i < state->ginCommCount; i++) {
    mcclGinWindow_t unusedDevWin = {};
    MCCLCHECK(rmaGin->regMrSym(state->ginComms[i], address, size, MCCL_PTR_MUSA, 0,
                               &hostWins[i], devWins ? &devWins[i] : &unusedDevWin));
  }
  return mcclSuccess;
}

static mcclResult_t mcclRmaProxyDeregisterMemory(struct mcclComm* comm, void** hostWins) {
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  mcclGin_t* rmaGin = state->mcclGin;
  if (rmaGin == nullptr) return mcclInvalidUsage;
  for (int i = 0; i < state->ginCommCount; i++) {
    if (hostWins[i] != nullptr) {
      MCCLCHECK(rmaGin->deregMrSym(state->ginComms[i], hostWins[i]));
      hostWins[i] = nullptr;
    }
  }
  return mcclSuccess;
}

static uint64_t isPowerOfTwo(uint64_t n) {
  return n > 0 && ((n & (n - 1)) == 0);
}

template <typename T>
static mcclResult_t allocMemCPUAccessible(T** ptr, T** devPtr, size_t nelem, int hostFlags,
                                          void** gdrHandle, bool forceHost = false) {
  (void)hostFlags;
  if (mcclGdrCopy && !forceHost) {
    MCCLCHECK(mcclGdrMusaCalloc(ptr, devPtr, nelem, gdrHandle));
  } else {
    MCCLCHECK(mcclCpuAccessibleHostCalloc(ptr, devPtr, nelem));
    if (gdrHandle) *gdrHandle = NULL;
  }
  return mcclSuccess;
}

template <typename T>
static mcclResult_t freeMemCPUAccessible(T* ptr, void* gdrHandle) {
  if (ptr == nullptr) return mcclSuccess;
  if (gdrHandle != NULL) {
    MCCLCHECK(mcclGdrMusaFree(gdrHandle));
  } else {
    MCCLCHECK(mcclCpuAccessibleHostFree(ptr));
  }
  return mcclSuccess;
}

static mcclResult_t mcclRmaProxyCtxAlloc(struct mcclComm* comm,
    struct mcclRmaProxyCtx* ctx, int ginCommIdx) {
  mcclResult_t ret = mcclSuccess;
  void* signalHostWins[MCCL_GIN_MAX_CONTEXTS] = {};
  mcclGinWindow_t signalDevWins[MCCL_GIN_MAX_CONTEXTS] = {};
  void* cpuAccessSignalHostWins[MCCL_GIN_MAX_CONTEXTS] = {};
  mcclGinWindow_t cpuAccessSignalDevWins[MCCL_GIN_MAX_CONTEXTS] = {};
  void* flushBufHostWins[MCCL_GIN_MAX_CONTEXTS] = {};
  mcclGinWindow_t flushBufDevWins[MCCL_GIN_MAX_CONTEXTS] = {};
  uint64_t queueSize = 64;
  size_t flushBufSize = (size_t)comm->nRanks * sizeof(uint64_t);
  size_t flushBufAllocSize = flushBufSize;
  ALIGN_SIZE(flushBufAllocSize, (size_t)sysconf(_SC_PAGESIZE));

  size_t signalsBufSize = ((size_t)comm->nRanks + 1) * sizeof(uint64_t);
  size_t signalsAllocSize = signalsBufSize;
  ALIGN_SIZE(signalsAllocSize, (size_t)sysconf(_SC_PAGESIZE));
  size_t cpuAccessSignalsNelements = signalsAllocSize / sizeof(uint64_t);
  MCCLCHECKGOTO(mcclMemAlloc((void**)&ctx->signalsDev, signalsAllocSize), ret, fail);
  MUSACHECKGOTO(musaMemset(ctx->signalsDev, 0, signalsAllocSize), ret, fail);
  MCCLCHECKGOTO(mcclRmaProxyRegisterMemory(comm, ctx->signalsDev, signalsAllocSize,
                                           signalHostWins, signalDevWins), ret, fail);
  for (int i = 0; i < MCCL_GIN_MAX_CONTEXTS; i++) ctx->signalHostWins[i] = signalHostWins[i];
  ctx->signalsMhandle = signalHostWins[ginCommIdx];
  ctx->signalsGinHandle = signalDevWins[ginCommIdx];
  MCCLCHECKGOTO(mcclCalloc(&ctx->signalsHost, comm->nRanks + 1), ret, fail);

  MCCLCHECKGOTO(mcclCalloc(&ctx->opSeqs, comm->nRanks), ret, fail);
  MCCLCHECKGOTO(allocMemCPUAccessible(&ctx->readySeqs, &ctx->readySeqsDev,
                                      comm->nRanks, 0, &ctx->readySeqsGdrHandle), ret, fail);
  MCCLCHECKGOTO(allocMemCPUAccessible(&ctx->doneSeqs, &ctx->doneSeqsDev,
                                      comm->nRanks, 0, &ctx->doneSeqsGdrHandle), ret, fail);

  if (!isPowerOfTwo(queueSize)) queueSize = 64;
  ctx->queueSize = queueSize;
  MCCLCHECKGOTO(mcclCalloc(&ctx->circularBuffers, (size_t)comm->nRanks * ctx->queueSize), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&ctx->pis, comm->nRanks), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&ctx->cis, comm->nRanks), ret, fail);
  ctx->inProgressQueues =
      mcclMemoryStackAlloc<struct mcclIntruQueue<struct mcclRmaProxyDesc, &mcclRmaProxyDesc::next>>(
          &comm->memPermanent, comm->nRanks);
  for (int i = 0; i < comm->nRanks; i++) {
    mcclIntruQueueConstruct(&ctx->inProgressQueues[i]);
  }

  MCCLCHECKGOTO(allocMemCPUAccessible(&ctx->cpuAccessSignals, &ctx->cpuAccessSignalsDev,
                                      cpuAccessSignalsNelements, 0, &ctx->cpuAccessSignalsGdrHandle), ret, fail);
  MCCLCHECKGOTO(mcclRmaProxyRegisterMemory(comm, ctx->cpuAccessSignalsDev, signalsAllocSize,
                                           cpuAccessSignalHostWins, cpuAccessSignalDevWins), ret, fail);
  for (int i = 0; i < MCCL_GIN_MAX_CONTEXTS; i++) {
    ctx->cpuAccessSignalHostWins[i] = cpuAccessSignalHostWins[i];
  }
  ctx->cpuAccessSignalsMhandle = cpuAccessSignalHostWins[ginCommIdx];
  ctx->cpuAccessSignalsGinHandle = cpuAccessSignalDevWins[ginCommIdx];
  MCCLCHECKGOTO(mcclCalloc(&ctx->cpuAccessSignalsHost, comm->nRanks + 1), ret, fail);

  MCCLCHECKGOTO(mcclMemAlloc((void**)&ctx->flushBufDev, flushBufAllocSize), ret, fail);
  MUSACHECKGOTO(musaMemset(ctx->flushBufDev, 0, flushBufAllocSize), ret, fail);
  MCCLCHECKGOTO(mcclRmaProxyRegisterMemory(comm, ctx->flushBufDev, flushBufAllocSize,
                                           flushBufHostWins, flushBufDevWins), ret, fail);
  for (int i = 0; i < MCCL_GIN_MAX_CONTEXTS; i++) ctx->flushBufHostWins[i] = flushBufHostWins[i];
  ctx->flushBufMhandle = flushBufHostWins[ginCommIdx];
  ctx->flushBufGinHandle = flushBufDevWins[ginCommIdx];

  ctx->persistentQueues =
      mcclMemoryStackAlloc<struct mcclIntruQueue<struct mcclRmaProxyDesc, &mcclRmaProxyDesc::next>>(
          &comm->memPermanent, comm->nRanks);
  for (int i = 0; i < comm->nRanks; i++) {
    mcclIntruQueueConstruct(&ctx->persistentQueues[i]);
  }
exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclRmaProxyDestroyContext(struct mcclComm* comm, void* rmaProxyCtx);

static mcclResult_t mcclRmaProxyCreateContext(struct mcclComm* comm, int ctxId,
    void** outRmaProxyCtx) {
  mcclResult_t ret = mcclSuccess;
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  struct mcclRmaProxyCtx* ctx = nullptr;
  if (state->ginCommCount <= 0 || state->mcclGin == nullptr) return mcclInvalidUsage;
  int ginCommIdx = ctxId % state->ginCommCount;

  MCCLCHECKGOTO(mcclCalloc(&ctx, 1), ret, fail);
  ctx->comm = comm;
  ctx->ginCollComm = state->ginComms[ginCommIdx];
  ctx->props = state->props[ginCommIdx];
  // RMA proxy progress uses ginCollComm directly. Keep ginCtx null instead of
  // accidentally associating the RMA context with a normal rail GIN context.
  ctx->ginCtx = nullptr;
  ctx->ginCommIdx = ginCommIdx;

  MCCLCHECKGOTO(mcclRmaProxyCtxAlloc(comm, ctx, ginCommIdx), ret, fail);
  *outRmaProxyCtx = ctx;
exit:
  return ret;
fail:
  if (ctx) (void)mcclRmaProxyDestroyContext(comm, ctx);
  goto exit;
}

static mcclResult_t mcclRmaProxyDestroyContext(struct mcclComm* comm, void* rmaProxyCtx) {
  if (rmaProxyCtx == nullptr) return mcclSuccess;
  struct mcclRmaProxyCtx* ctx = (struct mcclRmaProxyCtx*)rmaProxyCtx;

  if (ctx->circularBuffers) {
    for (int i = 0; i < ctx->comm->nRanks; i++) {
      uint32_t ci = __atomic_load_n(&ctx->cis[i], __ATOMIC_RELAXED);
      uint32_t pi = __atomic_load_n(&ctx->pis[i], __ATOMIC_RELAXED);
      for (uint32_t j = ci; j < pi; j++) {
        uint32_t idx = j & (ctx->queueSize - 1);
        struct mcclRmaProxyDesc* desc = ctx->circularBuffers[i * ctx->queueSize + idx];
        if (desc) MCCLCHECK(mcclRmaProxyDestroyDescNonPersistent(desc));
      }
    }
    free(ctx->circularBuffers);
  }

  if (ctx->inProgressQueues) {
    for (int i = 0; i < ctx->comm->nRanks; i++) {
      while (!mcclIntruQueueEmpty(&ctx->inProgressQueues[i])) {
        struct mcclRmaProxyDesc* desc = mcclIntruQueueDequeue(&ctx->inProgressQueues[i]);
        MCCLCHECK(mcclRmaProxyDestroyDescNonPersistent(desc));
      }
    }
  }

  if (ctx->persistentQueues) {
    for (int i = 0; i < ctx->comm->nRanks; i++) {
      while (!mcclIntruQueueEmpty(&ctx->persistentQueues[i])) {
        struct mcclRmaProxyDesc* desc = mcclIntruQueueDequeue(&ctx->persistentQueues[i]);
        MCCLCHECK(mcclRmaProxyDestroyDescPersistent(comm, desc));
      }
    }
  }

  free(ctx->pis);
  free(ctx->cis);
  free(ctx->opSeqs);
  if (ctx->readySeqs) MCCLCHECK(freeMemCPUAccessible(ctx->readySeqs, ctx->readySeqsGdrHandle));
  if (ctx->doneSeqs) MCCLCHECK(freeMemCPUAccessible(ctx->doneSeqs, ctx->doneSeqsGdrHandle));
  if (ctx->signalsMhandle) {
    MCCLCHECK(mcclRmaProxyDeregisterMemory(comm, ctx->signalHostWins));
  }
  if (ctx->signalsDev) MCCLCHECK(mcclMemFree(ctx->signalsDev));
  free(ctx->signalsHost);
  if (ctx->cpuAccessSignalsMhandle) {
    MCCLCHECK(mcclRmaProxyDeregisterMemory(comm, ctx->cpuAccessSignalHostWins));
  }
  if (ctx->cpuAccessSignals) {
    MCCLCHECK(freeMemCPUAccessible(ctx->cpuAccessSignals, ctx->cpuAccessSignalsGdrHandle));
  }
  free(ctx->cpuAccessSignalsHost);
  if (ctx->flushBufMhandle) {
    MCCLCHECK(mcclRmaProxyDeregisterMemory(comm, ctx->flushBufHostWins));
  }
  if (ctx->flushBufDev) MCCLCHECK(mcclMemFree(ctx->flushBufDev));
  free(ctx);
  return mcclSuccess;
}

static mcclResult_t mcclRmaProxyCloseComms(struct mcclRmaProxyState* state) {
  mcclResult_t ret = mcclSuccess;
  if (state->mcclGin != nullptr) {
    for (int n = 0; n < state->ginCommCount; n++) {
      if (state->ginComms[n] != nullptr) {
        mcclResult_t closeRet = state->mcclGin->closeColl(state->ginComms[n]);
        if (ret == mcclSuccess && closeRet != mcclSuccess) ret = closeRet;
        state->ginComms[n] = nullptr;
      }
    }
  }
  state->ginCommCount = 0;
  return ret;
}

void* mcclRmaProxyProgressThread(void* rmaProxyState_) {
  struct mcclRmaProxyState* rmaProxyState = (struct mcclRmaProxyState*)rmaProxyState_;
  mcclGin_t* mcclGin = rmaProxyState->mcclGin;
  if (mcclGin == nullptr) return nullptr;
  while (true) {
    pthread_mutex_lock(&rmaProxyState->mutex);
    if (rmaProxyState->ginProgress == 1) {
      pthread_mutex_unlock(&rmaProxyState->mutex);
      for (int n = 0; n < rmaProxyState->rmaProxyCtxCount; n++) {
        mcclResult_t ret = mcclRmaProxyProgress(mcclGin, rmaProxyState->rmaProxyCtxs[n]);
        if (ret != mcclSuccess) {
          __atomic_store_n(&rmaProxyState->asyncResult, ret, __ATOMIC_RELEASE);
          rmaProxyState->ginProgress = -2;
          return nullptr;
        }
      }
      std::this_thread::yield();
    } else if (rmaProxyState->ginProgress == -1) {
      pthread_mutex_unlock(&rmaProxyState->mutex);
      return nullptr;
    } else if (rmaProxyState->ginProgress == 2) {
      rmaProxyState->ginProgress = 0;
      pthread_cond_signal(&rmaProxyState->cond);
      pthread_cond_wait(&rmaProxyState->cond, &rmaProxyState->mutex);
      pthread_mutex_unlock(&rmaProxyState->mutex);
    } else {
      pthread_cond_wait(&rmaProxyState->cond, &rmaProxyState->mutex);
      pthread_mutex_unlock(&rmaProxyState->mutex);
    }
  }
}

static mcclResult_t mcclRmaProxyConnectComms(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  void* listenComm = nullptr;
  void** handles = nullptr;
  char* allHandles = nullptr;
  int* allCommCounts = nullptr;
  int64_t localNets[MCCL_TOPO_MAX_NODES];
  int nLocalNets = 0;

  state->mcclGin = mcclRmaProxyGin(comm);
  state->ginInstance = ginState->ginInstance;
  if (state->mcclGin == nullptr || state->ginInstance == nullptr) {
    WARN("RMA GIN backend or instance is unavailable.");
    return mcclInvalidUsage;
  }

  MCCLCHECKGOTO(mcclTopoGetLocalNets(comm->topo, comm->rank, localNets, &nLocalNets), ret, fail);
  if (nLocalNets <= 0 || ginState->ginCommCount <= 0) {
    WARN("RMA GIN has no usable local connections: localNets=%d ginCommCount=%d",
         nLocalNets, ginState->ginCommCount);
    ret = mcclInvalidUsage;
    goto fail;
  }

  state->ginCommCount = std::min(ginState->ginCommCount, nLocalNets);
  state->ginCommCount = std::min(state->ginCommCount, MCCL_GIN_MAX_CONTEXTS);
  MCCLCHECKGOTO(mcclCalloc(&allCommCounts, comm->nRanks), ret, fail);
  allCommCounts[comm->rank] = state->ginCommCount;
  MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allCommCounts, sizeof(int)), ret, fail);
  for (int r = 0; r < comm->nRanks; r++) {
    state->ginCommCount = std::min(state->ginCommCount, allCommCounts[r]);
  }
  free(allCommCounts);
  allCommCounts = nullptr;
  if (state->ginCommCount <= 0) {
    WARN("RMA GIN connect has no common local connection across ranks.");
    ret = mcclSystemError;
    goto fail;
  }

  MCCLCHECKGOTO(mcclCalloc(&allHandles,
                           (size_t)comm->nRanks * MCCL_NET_HANDLE_MAXSIZE), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&handles, comm->nRanks), ret, fail);
  for (int r = 0; r < comm->nRanks; r++) {
    handles[r] = allHandles + (size_t)r * MCCL_NET_HANDLE_MAXSIZE;
  }

  for (int n = 0; n < state->ginCommCount; n++) {
    MCCLCHECKGOTO(
        state->mcclGin->listen(state->ginInstance, localNets[n],
                               allHandles + (size_t)comm->rank * MCCL_NET_HANDLE_MAXSIZE,
                               &listenComm),
        ret, fail);
    MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allHandles, MCCL_NET_HANDLE_MAXSIZE),
                  ret, fail);
    MCCLCHECKGOTO(state->mcclGin->connect(comm->ginContext, handles, comm->nRanks, comm->rank,
                                          listenComm, state->ginComms + n),
                  ret, fail);
    MCCLCHECKGOTO(state->mcclGin->getProperties(localNets[n], &state->props[n]), ret, fail);
    MCCLCHECKGOTO(state->mcclGin->closeListen(listenComm), ret, fail);
    listenComm = nullptr;
    INFO(MCCL_NET,
         "RMA full GIN connected: rank=%d commIndex=%d nranks=%d collComm=%p net=%ld",
         comm->rank, n, comm->nRanks, state->ginComms[n], localNets[n]);
  }

exit:
  free(allCommCounts);
  free(allHandles);
  free(handles);
  return ret;
fail:
  if (listenComm != nullptr) (void)state->mcclGin->closeListen(listenComm);
  (void)mcclRmaProxyCloseComms(state);
  goto exit;
}

mcclResult_t mcclRmaProxyConnectOnce(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  bool threadStarted = false;
  if (state->connected) return mcclSuccess;

  MCCLCHECKGOTO(mcclDevrEnableGin(comm), ret, fail);
  if (comm->sharedRes->ginState.ginCommCount <= 0 ||
      comm->sharedRes->ginState.mcclGin == nullptr) {
    WARN("GIN not supported.");
    ret = mcclInvalidUsage;
    goto fail;
  }

  state->comm = comm;
  MCCLCHECKGOTO(mcclRmaProxyConnectComms(comm), ret, fail);
  state->rmaProxyCtxCount = comm->config.numRmaCtx;
  MCCLCHECKGOTO(mcclCalloc(&state->rmaProxyCtxs, state->rmaProxyCtxCount), ret, fail);
  for (int n = 0; n < state->rmaProxyCtxCount; n++) {
    MCCLCHECKGOTO(mcclRmaProxyCreateContext(comm, n, &state->rmaProxyCtxs[n]), ret, fail);
  }

  state->needsProxyProgress = 1;
  state->ginProgress = 1;
  state->asyncResult = mcclSuccess;
  pthread_mutex_init(&state->mutex, nullptr);
  pthread_cond_init(&state->cond, nullptr);
  PTHREADCHECKGOTO(pthread_create(&state->thread, nullptr, mcclRmaProxyProgressThread, state),
                   "pthread_create", ret, fail);
  threadStarted = true;
  state->initialized = true;
  state->connected = true;
  comm->rmaState.initialized = true;
exit:
  return ret;
fail:
  if (threadStarted) {
    pthread_mutex_lock(&state->mutex);
    state->ginProgress = -1;
    pthread_cond_signal(&state->cond);
    pthread_mutex_unlock(&state->mutex);
    (void)pthread_join(state->thread, nullptr);
    pthread_cond_destroy(&state->cond);
    pthread_mutex_destroy(&state->mutex);
  }
  if (state->rmaProxyCtxs != nullptr) {
    for (int n = 0; n < state->rmaProxyCtxCount; n++) {
      if (state->rmaProxyCtxs[n] != nullptr) {
        (void)mcclRmaProxyDestroyContext(comm, state->rmaProxyCtxs[n]);
        state->rmaProxyCtxs[n] = nullptr;
      }
    }
    free(state->rmaProxyCtxs);
    state->rmaProxyCtxs = nullptr;
  }
  state->rmaProxyCtxCount = 0;
  (void)mcclRmaProxyCloseComms(state);
  state->initialized = false;
  state->connected = false;
  goto exit;
}

mcclResult_t mcclRmaProxyRegister(struct mcclComm* comm, void* address, size_t size,
                                  void* rmaHostWins[MCCL_GIN_MAX_CONTEXTS]) {
  mcclResult_t ret = mcclSuccess;
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  int failedIdx = -1;

  failedIdx = -2;
  MCCLCHECKGOTO(mcclRmaProxyConnectOnce(comm), ret, fail);
  if (state->ginCommCount <= 0 || state->mcclGin == nullptr) {
    WARN("GIN not supported.");
    ret = mcclInvalidUsage;
    goto fail;
  }

  for (int i = 0; i < state->ginCommCount; i++) {
    failedIdx = i;
    mcclGinWindow_t ginHandle = {};
    mcclGin_t* rmaGin = state->mcclGin;
    if (rmaGin == nullptr) {
      ret = mcclInvalidUsage;
      goto fail;
    }
    MCCLCHECKGOTO(rmaGin->regMrSym(state->ginComms[i], address, size, MCCL_PTR_MUSA, 0,
                                   &rmaHostWins[i], &ginHandle), ret, fail);
    if (rmaHostWins[i] == nullptr) {
      ret = mcclSystemError;
      goto fail;
    }
    INFO(MCCL_NET, "RMA proxy register success: rank=%d addr=%p size=%zu ctx=%d ginComm=%p hostWin=%p ginHandle=%p",
         comm->rank, address, size, i, state->ginComms[i], rmaHostWins[i], ginHandle);
  }
exit:
  return ret;
fail:
  if (failedIdx >= 0) {
    WARN("RMA proxy register failed: rank=%d addr=%p size=%zu ctx=%d ginComm=%p hostWin=%p ret=%d",
         comm->rank, address, size, failedIdx, state->ginComms[failedIdx], rmaHostWins[failedIdx], ret);
  } else {
    WARN("RMA proxy register failed before per-context registration: rank=%d addr=%p size=%zu ret=%d",
         comm->rank, address, size, ret);
  }
  mcclRmaProxyDeregister(comm, rmaHostWins);
  goto exit;
}

mcclResult_t mcclRmaProxyDeregister(struct mcclComm* comm, void* rmaHostWins[MCCL_GIN_MAX_CONTEXTS]) {
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  if (state->mcclGin == nullptr) return mcclSuccess;

  for (int i = 0; i < state->ginCommCount; i++) {
    if (rmaHostWins[i] != nullptr) {
      void* hostWin = rmaHostWins[i];
      mcclResult_t ret = state->mcclGin->deregMrSym(state->ginComms[i], hostWin);
      if (ret != mcclSuccess) {
        WARN("RMA proxy deregister failed: rank=%d ctx=%d ginComm=%p hostWin=%p ret=%d",
             comm->rank, i, state->ginComms[i], hostWin, ret);
        return ret;
      }
      INFO(MCCL_NET, "RMA proxy deregister success: rank=%d ctx=%d ginComm=%p hostWin=%p",
           comm->rank, i, state->ginComms[i], hostWin);
      rmaHostWins[i] = nullptr;
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclRmaProxyFinalize(struct mcclComm* comm) {
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  if (!state->connected) return mcclSuccess;

  if (state->needsProxyProgress) {
    pthread_mutex_lock(&state->mutex);
    state->ginProgress = -1;
    pthread_cond_signal(&state->cond);
    pthread_mutex_unlock(&state->mutex);
    pthread_join(state->thread, nullptr);
    pthread_cond_destroy(&state->cond);
    pthread_mutex_destroy(&state->mutex);
  }

  if (state->rmaProxyCtxs) {
    for (int n = 0; n < state->rmaProxyCtxCount; n++) {
      MCCLCHECK(mcclRmaProxyDestroyContext(comm, state->rmaProxyCtxs[n]));
      state->rmaProxyCtxs[n] = nullptr;
    }
    free(state->rmaProxyCtxs);
    state->rmaProxyCtxs = nullptr;
  }

  // RMA contexts must be gone before their physical full communicators close.
  MCCLCHECK(mcclRmaProxyCloseComms(state));
  state->connected = false;
  state->initialized = false;
  state->rmaProxyCtxCount = 0;
  state->mcclGin = nullptr;
  state->ginInstance = nullptr;
  return mcclSuccess;
}
