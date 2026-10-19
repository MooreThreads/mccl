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
#include "gin/gin_host_proxy.h"
#include "musawrap.h"
#include "net.h"

static mcclResult_t mcclRmaProxyRegisterContextMemory(
    struct mcclComm* comm, struct mcclRmaProxyCtx* ctx, void* address, size_t size,
    int type, void** mhandle) {
  (void)comm;
  return mcclRmaRegMrSym(ctx->rmaBackend, ctx->rmaCollComm, &ctx->props, address, size,
                         type, 0, mhandle);
}

static mcclResult_t mcclRmaProxyDeregisterContextMemory(
    struct mcclComm* comm, struct mcclRmaProxyCtx* ctx, void* mhandle) {
  (void)comm;
  return ctx->rmaBackend->deregMrSym(ctx->rmaCollComm, mhandle);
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
    struct mcclRmaProxyCtx* ctx) {
  mcclResult_t ret = mcclSuccess;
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
  MCCLCHECKGOTO(mcclRmaProxyRegisterContextMemory(
      comm, ctx, ctx->signalsDev, signalsAllocSize, MCCL_PTR_MUSA, &ctx->signalsMhandle), ret, fail);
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
  // Same rule as upstream: GDR-mapped buffers are device memory, everything
  // else is pinned host memory reached through its device alias.
  MCCLCHECKGOTO(mcclRmaProxyRegisterContextMemory(
      comm, ctx, ctx->cpuAccessSignalsDev, signalsAllocSize,
      ctx->cpuAccessSignalsGdrHandle != NULL ? MCCL_PTR_MUSA : MCCL_PTR_HOST,
      &ctx->cpuAccessSignalsMhandle), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&ctx->cpuAccessSignalsHost, comm->nRanks + 1), ret, fail);

  MCCLCHECKGOTO(mcclMemAlloc((void**)&ctx->flushBufDev, flushBufAllocSize), ret, fail);
  MUSACHECKGOTO(musaMemset(ctx->flushBufDev, 0, flushBufAllocSize), ret, fail);
  MCCLCHECKGOTO(mcclRmaProxyRegisterContextMemory(
      comm, ctx, ctx->flushBufDev, flushBufAllocSize, MCCL_PTR_MUSA, &ctx->flushBufMhandle), ret, fail);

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

mcclResult_t mcclRmaProxyCreateRmaContext(struct mcclComm* comm,
    mcclRma_t* rmaBackend, void* collComm, mcclNetProperties_v12_t props,
    int collCommIdx, void** outRmaProxyCtx) {
  if (comm == nullptr || rmaBackend == nullptr || collComm == nullptr ||
      outRmaProxyCtx == nullptr || rmaBackend->createContext == nullptr) {
    return mcclInvalidArgument;
  }
  *outRmaProxyCtx = nullptr;
  mcclResult_t ret = mcclSuccess;
  struct mcclRmaProxyCtx* ctx = nullptr;
  mcclRmaConfig_t config = {1, comm->config.trafficClass, 1};

  MCCLCHECKGOTO(mcclCalloc(&ctx, 1), ret, fail);
  ctx->comm = comm;
  ctx->rmaBackend = rmaBackend;
  ctx->rmaCollComm = collComm;
  ctx->rmaCtx = nullptr;
  ctx->collCommIdx = collCommIdx;
  // Window lookup still uses the historical index until S6 switches the
  // communicator-owned RMA window table.
  ctx->ginCommIdx = collCommIdx;
  ctx->props = props;
  MCCLCHECKGOTO(rmaBackend->createContext(collComm, &config, &ctx->rmaCtx), ret, fail);
  MCCLCHECKGOTO(mcclRmaProxyCtxAlloc(comm, ctx), ret, fail);
  *outRmaProxyCtx = ctx;
  return mcclSuccess;

fail:
  if (ctx != nullptr) (void)mcclRmaProxyDestroyRmaContext(rmaBackend, ctx);
  return ret;
}

static mcclResult_t mcclRmaProxyDestroyContext(struct mcclComm* comm, void* rmaProxyCtx) {
  if (rmaProxyCtx == nullptr) return mcclSuccess;
  struct mcclRmaProxyCtx* ctx = (struct mcclRmaProxyCtx*)rmaProxyCtx;

  if (ctx->rmaBackend != nullptr && ctx->rmaCtx != nullptr) {
    MCCLCHECK(ctx->rmaBackend->destroyContext(ctx->rmaCtx));
    ctx->rmaCtx = nullptr;
  }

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
    MCCLCHECK(mcclRmaProxyDeregisterContextMemory(
        comm, ctx, ctx->signalsMhandle));
    ctx->signalsMhandle = nullptr;
  }
  if (ctx->signalsDev) MCCLCHECK(mcclMemFree(ctx->signalsDev));
  free(ctx->signalsHost);
  if (ctx->cpuAccessSignalsMhandle) {
    MCCLCHECK(mcclRmaProxyDeregisterContextMemory(
        comm, ctx, ctx->cpuAccessSignalsMhandle));
    ctx->cpuAccessSignalsMhandle = nullptr;
  }
  if (ctx->cpuAccessSignals) {
    MCCLCHECK(freeMemCPUAccessible(ctx->cpuAccessSignals, ctx->cpuAccessSignalsGdrHandle));
  }
  free(ctx->cpuAccessSignalsHost);
  if (ctx->flushBufMhandle) {
    MCCLCHECK(mcclRmaProxyDeregisterContextMemory(
        comm, ctx, ctx->flushBufMhandle));
    ctx->flushBufMhandle = nullptr;
  }
  if (ctx->flushBufDev) MCCLCHECK(mcclMemFree(ctx->flushBufDev));
  free(ctx);
  return mcclSuccess;
}

mcclResult_t mcclRmaProxyDestroyRmaContext(mcclRma_t* rmaBackend,
                                            void* rmaProxyCtx) {
  if (rmaProxyCtx == nullptr) return mcclSuccess;
  struct mcclRmaProxyCtx* ctx = (struct mcclRmaProxyCtx*)rmaProxyCtx;
  if (rmaBackend == nullptr || ctx->rmaBackend != rmaBackend) {
    return mcclInvalidArgument;
  }
  return mcclRmaProxyDestroyContext(ctx->comm, ctx);
}

static mcclResult_t mcclRmaProxyCloseComms(struct mcclRmaProxyState* state) {
  mcclResult_t ret = mcclSuccess;
  if (state->mcclRma != nullptr) {
    for (int n = 0; n < state->ginCommCount; n++) {
      if (state->ginComms[n] != nullptr) {
        mcclResult_t closeRet = state->mcclRma->closeColl(state->ginComms[n]);
        if (ret == mcclSuccess && closeRet != mcclSuccess) ret = closeRet;
        state->ginComms[n] = nullptr;
      }
    }
  }
  state->ginCommCount = 0;
  return ret;
}

mcclResult_t mcclRmaProxyDestroyContexts(struct mcclComm* comm) {
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  mcclResult_t ret = mcclSuccess;
  if (state->rmaProxyCtxs != nullptr) {
    for (int n = 0; n < state->rmaProxyCtxCount; n++) {
      if (state->rmaProxyCtxs[n] != nullptr) {
        mcclResult_t destroyRet = mcclRmaProxyDestroyContext(comm, state->rmaProxyCtxs[n]);
        if (ret == mcclSuccess && destroyRet != mcclSuccess) ret = destroyRet;
        state->rmaProxyCtxs[n] = nullptr;
      }
    }
    free(state->rmaProxyCtxs);
    state->rmaProxyCtxs = nullptr;
  }
  state->rmaProxyCtxCount = 0;
  return ret;
}

mcclResult_t mcclRmaProxyCreateContexts(struct mcclComm* comm) {
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  if (state->mcclRma == nullptr || state->ginCommCount <= 0) return mcclInvalidUsage;

  state->rmaProxyCtxCount = comm->config.numRmaCtx;
  if (state->rmaProxyCtxCount <= 0) return mcclInvalidUsage;
  mcclResult_t ret = mcclCalloc(&state->rmaProxyCtxs, state->rmaProxyCtxCount);
  if (ret != mcclSuccess) {
    state->rmaProxyCtxCount = 0;
    return ret;
  }
  for (int n = 0; n < state->rmaProxyCtxCount; n++) {
    int collCommIdx = n % state->ginCommCount;
    ret = mcclRmaProxyCreateRmaContext(
        comm, state->mcclRma, state->ginComms[collCommIdx],
        state->props[collCommIdx], collCommIdx, &state->rmaProxyCtxs[n]);
    if (ret != mcclSuccess) {
      (void)mcclRmaProxyDestroyContexts(comm);
      return ret;
    }
  }
  return mcclSuccess;
}

void* mcclRmaProxyProgressThread(void* rmaProxyState_) {
  struct mcclRmaProxyState* rmaProxyState = (struct mcclRmaProxyState*)rmaProxyState_;
  mcclRma_t* mcclRma = rmaProxyState->mcclRma;
  if (mcclRma == nullptr) return nullptr;
  while (true) {
    pthread_mutex_lock(&rmaProxyState->mutex);
    if (rmaProxyState->ginProgress == 1) {
      pthread_mutex_unlock(&rmaProxyState->mutex);
      for (int n = 0; n < rmaProxyState->rmaProxyCtxCount; n++) {
        mcclResult_t ret = mcclRmaProxyProgressRma(mcclRma, rmaProxyState->rmaProxyCtxs[n]);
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
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  void* listenComm = nullptr;
  void** handles = nullptr;
  char* allHandles = nullptr;
  int* allCommCounts = nullptr;
  int64_t localNets[MCCL_TOPO_MAX_NODES];
  int nLocalNets = 0;
  int nRmaDevs = 0;

  state->mcclRma = comm->rmaState.rmaBackend;
  state->rmaInstance = comm->rmaState.rmaContext;
  if (state->mcclRma == nullptr || state->rmaInstance == nullptr) {
    WARN("RMA backend or instance is unavailable.");
    return mcclInvalidUsage;
  }

  MCCLCHECKGOTO(mcclTopoGetLocalNets(comm->topo, comm->rank, localNets, &nLocalNets), ret, fail);
  MCCLCHECKGOTO(state->mcclRma->devices(&nRmaDevs), ret, fail);
  if (nLocalNets <= 0 || nRmaDevs <= 0) {
    WARN("RMA has no usable local connections: localNets=%d rmaDevs=%d",
         nLocalNets, nRmaDevs);
    ret = mcclInvalidUsage;
    goto fail;
  }

  state->ginCommCount = std::min(nRmaDevs, nLocalNets);
  state->ginCommCount = std::min(state->ginCommCount, MCCL_GIN_MAX_CONNECTIONS);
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
        state->mcclRma->listen(state->rmaInstance, localNets[n],
                               allHandles + (size_t)comm->rank * MCCL_NET_HANDLE_MAXSIZE,
                               &listenComm),
        ret, fail);
    MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allHandles, MCCL_NET_HANDLE_MAXSIZE),
                  ret, fail);
    MCCLCHECKGOTO(state->mcclRma->connect(state->rmaInstance, handles, comm->nRanks, comm->rank,
                                          listenComm, state->ginComms + n),
                  ret, fail);
    MCCLCHECKGOTO(state->mcclRma->getProperties(localNets[n], &state->props[n]), ret, fail);
    MCCLCHECKGOTO(state->mcclRma->closeListen(listenComm), ret, fail);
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
  if (listenComm != nullptr) (void)state->mcclRma->closeListen(listenComm);
  (void)mcclRmaProxyCloseComms(state);
  goto exit;
}

mcclResult_t mcclRmaProxyConnectOnce(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  bool threadStarted = false;
  if (state->connected) return mcclSuccess;

  if (comm->rmaState.rmaBackend == nullptr || comm->rmaState.rmaContext == nullptr) {
    WARN("RMA not supported.");
    ret = mcclInvalidUsage;
    goto fail;
  }

  state->comm = comm;
  MCCLCHECKGOTO(mcclRmaProxyConnectComms(comm), ret, fail);
  MCCLCHECKGOTO(mcclRmaProxyCreateContexts(comm), ret, fail);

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
  (void)mcclRmaProxyDestroyContexts(comm);
  (void)mcclRmaProxyCloseComms(state);
  state->initialized = false;
  state->connected = false;
  goto exit;
}

mcclResult_t mcclRmaProxyRegister(struct mcclComm* comm, void* address, size_t size,
                                  void* rmaHostWins[MCCL_GIN_MAX_CONNECTIONS]) {
  mcclResult_t ret = mcclSuccess;
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  int failedIdx = -1;

  failedIdx = -2;
  MCCLCHECKGOTO(mcclRmaProxyConnectOnce(comm), ret, fail);
  if (state->ginCommCount <= 0 || state->mcclRma == nullptr) {
    WARN("RMA not supported.");
    ret = mcclInvalidUsage;
    goto fail;
  }

  for (int i = 0; i < state->ginCommCount; i++) {
    failedIdx = i;
    mcclRma_t* rmaBackend = state->mcclRma;
    if (rmaBackend == nullptr) {
      ret = mcclInvalidUsage;
      goto fail;
    }
    MCCLCHECKGOTO(mcclRmaRegMrSym(rmaBackend, state->ginComms[i], &state->props[i], address,
                                  size, MCCL_PTR_MUSA, 0, &rmaHostWins[i]), ret, fail);
    if (rmaHostWins[i] == nullptr) {
      ret = mcclSystemError;
      goto fail;
    }
    INFO(MCCL_NET, "RMA proxy register success: rank=%d addr=%p size=%zu ctx=%d rmaComm=%p hostWin=%p",
         comm->rank, address, size, i, state->ginComms[i], rmaHostWins[i]);
  }
exit:
  return ret;
fail:
  if (failedIdx >= 0) {
    MCCL_ERROR_EVENT(MCCL_DOMAIN_MEMORY,
                     "RMA proxy register failed: rank=%d addr=%p size=%zu ctx=%d ginComm=%p "
                     "hostWin=%p ret=%d", comm->rank, address, size, failedIdx,
                     state->ginComms[failedIdx], rmaHostWins[failedIdx], ret);
  } else {
    MCCL_ERROR_EVENT(MCCL_DOMAIN_MEMORY,
                     "RMA proxy register failed before per-context registration: rank=%d "
                     "addr=%p size=%zu ret=%d", comm->rank, address, size, ret);
  }
  mcclRmaProxyDeregister(comm, rmaHostWins);
  goto exit;
}

mcclResult_t mcclRmaProxyDeregister(
    struct mcclComm* comm, void* rmaHostWins[MCCL_GIN_MAX_CONNECTIONS]) {
  struct mcclRmaProxyState* state = &comm->rmaState.rmaProxyState;
  if (state->mcclRma == nullptr) return mcclSuccess;

  for (int i = 0; i < state->ginCommCount; i++) {
    if (rmaHostWins[i] != nullptr) {
      void* hostWin = rmaHostWins[i];
      mcclResult_t ret = state->mcclRma->deregMrSym(state->ginComms[i], hostWin);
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

  MCCLCHECK(mcclRmaProxyDestroyContexts(comm));

  // RMA contexts must be gone before their physical full communicators close.
  MCCLCHECK(mcclRmaProxyCloseComms(state));
  state->connected = false;
  state->initialized = false;
  state->mcclRma = nullptr;
  state->rmaInstance = nullptr;
  return mcclSuccess;
}
