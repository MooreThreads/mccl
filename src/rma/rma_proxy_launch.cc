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
#include <thread>
#include "rma/rma.h"
#include "alloc.h"
#include "checks.h"
#include "comm.h"
#include "dev_runtime.h"
#include "gdrwrap.h"
#include "musawrap.h"
#include "plugin/mccl_net.h"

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

static mcclResult_t mcclRmaProxyPutDescFromTask(struct mcclComm* comm,
    struct mcclRmaProxyCtx* rmaProxyCtx, struct mcclKernelPlan* plan,
    struct mcclTaskRma* task, struct mcclRmaProxyDesc* desc) {
  mcclResult_t ret = mcclSuccess;
  bool persistent = plan->persistent;

  desc->rmaDescType = mcclRmaDescTypePutSignal;
  desc->rmaDescState = mcclRmaDescStateReady;
  desc->putSignal.srcOff = task->srcWinHost ? task->srcWinHost->ginOffset + task->srcWinOffset : 0;
  desc->putSignal.srcHandle = task->srcWinHost ?
      mcclDevrWindowGetRmaHostWin(task->srcWinHost, rmaProxyCtx->ginCommIdx) : nullptr;
  desc->putSignal.dstOff = task->peerWinHost ? task->peerWinHost->ginOffset + task->peerWinOffset : 0;
  desc->putSignal.dstHandle = task->peerWinHost ?
      mcclDevrWindowGetRmaHostWin(task->peerWinHost, rmaProxyCtx->ginCommIdx) : nullptr;
  desc->putSignal.size = task->count * mcclTypeSize(task->datatype);
  desc->putSignal.targetRank = task->peer;
  desc->putSignal.request = nullptr;

  if (!persistent) {
    desc->opSeq = ++rmaProxyCtx->opSeqs[task->peer];
    desc->readySeq = &rmaProxyCtx->readySeqs[task->peer];
    desc->readySeqDev = &rmaProxyCtx->readySeqsDev[task->peer];
    desc->doneSeq = &rmaProxyCtx->doneSeqs[task->peer];
    desc->doneSeqDev = &rmaProxyCtx->doneSeqsDev[task->peer];
  } else {
    desc->opSeq = 1;
    MCCLCHECKGOTO(allocMemCPUAccessible(&desc->readySeq, &desc->readySeqDev, 1, 0,
                                        &desc->readySeqGdrHandle), ret, fail);
    MCCLCHECKGOTO(allocMemCPUAccessible(&desc->doneSeq, &desc->doneSeqDev, 1, 0,
                                        &desc->doneSeqGdrHandle), ret, fail);
    desc->persistPlan = plan;
  }

  if (task->signalMode == MCCL_SIGNAL_NONE) {
    desc->putSignal.signal.op = 0;
  } else if (task->signalMode == MCCL_SIGNAL) {
    desc->putSignal.signal.op = MCCL_NET_SIGNAL_OP_ADD;
    desc->putSignal.signal.offset = (uint64_t)comm->rank * sizeof(uint64_t);
    desc->putSignal.signal.signalMhandle =
        persistent ? rmaProxyCtx->cpuAccessSignalsMhandle : rmaProxyCtx->signalsMhandle;
    desc->putSignal.signal.val = 1;
  }
exit:
  return ret;
fail:
  if (desc->readySeq) freeMemCPUAccessible(desc->readySeq, desc->readySeqGdrHandle);
  goto exit;
}

static mcclResult_t mcclRmaProxyWaitDescFromTask(struct mcclComm* comm,
    struct mcclRmaProxyCtx* rmaProxyCtx, struct mcclKernelPlan* plan,
    struct mcclTaskRma* task, struct mcclRmaProxyDesc* desc) {
  mcclResult_t ret = mcclSuccess;
  bool persistent = plan->persistent;

  desc->rmaDescType = mcclRmaDescTypeWaitSignal;
  desc->rmaDescState = mcclRmaDescStateReady;
  desc->waitSignal.npeers = task->npeers;
  if (!persistent) {
    desc->waitSignal.waitPeers = task->peers;
    desc->waitSignal.waitSignals = task->nsignals;
  } else {
    desc->opSeq = 1;
    // Task arrays belong to memScoped and are recycled after GroupEnd.
    // A captured descriptor must own its arrays for the graph's lifetime.
    MCCLCHECKGOTO(mcclCalloc(&desc->waitSignal.waitPeers, task->npeers), ret, fail);
    MCCLCHECKGOTO(mcclCalloc(&desc->waitSignal.waitSignals, task->npeers), ret, fail);
    memcpy(desc->waitSignal.waitPeers, task->peers, task->npeers * sizeof(int));
    memcpy(desc->waitSignal.waitSignals, task->nsignals, task->npeers * sizeof(int));
    desc->waitSignal.needFlush = (rmaProxyCtx->cpuAccessSignalsGdrHandle == NULL);
    MCCLCHECKGOTO(allocMemCPUAccessible(&desc->readySeq, &desc->readySeqDev, 1, 0,
                                        &desc->readySeqGdrHandle), ret, fail);
    MCCLCHECKGOTO(allocMemCPUAccessible(&desc->doneSeq, &desc->doneSeqDev, 1, 0,
                                        &desc->doneSeqGdrHandle), ret, fail);
    desc->persistPlan = plan;
  }
exit:
  return ret;
fail:
  free(desc->waitSignal.waitPeers);
  free(desc->waitSignal.waitSignals);
  desc->waitSignal.waitPeers = nullptr;
  desc->waitSignal.waitSignals = nullptr;
  if (desc->readySeq) freeMemCPUAccessible(desc->readySeq, desc->readySeqGdrHandle);
  goto exit;
}

mcclResult_t mcclRmaProxyDestroyDescNonPersistent(struct mcclRmaProxyDesc* desc) {
  free(desc);
  return mcclSuccess;
}

mcclResult_t mcclRmaProxyDestroyDescPersistent(struct mcclComm* comm, struct mcclRmaProxyDesc* desc) {
  (void)comm;
  if (desc->readySeqGdrHandle || desc->readySeq) {
    MCCLCHECK(freeMemCPUAccessible(desc->readySeq, desc->readySeqGdrHandle));
  }
  if (desc->doneSeqGdrHandle || desc->doneSeq) {
    MCCLCHECK(freeMemCPUAccessible(desc->doneSeq, desc->doneSeqGdrHandle));
  }
  if (desc->rmaDescType == mcclRmaDescTypeWaitSignal) {
    free(desc->waitSignal.waitPeers);
    free(desc->waitSignal.waitSignals);
  }
  free(desc);
  return mcclSuccess;
}

bool mcclRmaProxyCircularBufFull(struct mcclRmaProxyCtx* ctx, int peer) {
  uint32_t pi = __atomic_load_n(&ctx->pis[peer], __ATOMIC_RELAXED);
  uint32_t ci = __atomic_load_n(&ctx->cis[peer], __ATOMIC_ACQUIRE);
  return (pi - ci) >= ctx->queueSize;
}

bool mcclRmaProxyCircularBufEmpty(struct mcclRmaProxyCtx* ctx, int peer) {
  uint32_t ci = __atomic_load_n(&ctx->cis[peer], __ATOMIC_RELAXED);
  uint32_t pi = __atomic_load_n(&ctx->pis[peer], __ATOMIC_ACQUIRE);
  return ci >= pi;
}

static mcclResult_t mcclRmaProxyEnqueueNonPersistentDesc(
    struct mcclRmaProxyCtx* ctx, int peer, struct mcclRmaProxyDesc* desc) {
  uint32_t pi = __atomic_load_n(&ctx->pis[peer], __ATOMIC_RELAXED);
  uint32_t idx = pi & (ctx->queueSize - 1);
  ctx->circularBuffers[peer * ctx->queueSize + idx] = desc;
  __atomic_store_n(&ctx->pis[peer], pi + 1, __ATOMIC_RELEASE);
  return mcclSuccess;
}

static mcclResult_t mcclRmaProxyEnqueuePersistentDesc(
    struct mcclRmaProxyCtx* ctx, int peer, struct mcclRmaProxyDesc* desc) {
  mcclIntruQueueEnqueue(&ctx->persistentQueues[peer], desc);
  __atomic_store_n(&desc->persistDescValid, true, __ATOMIC_RELEASE);
  return mcclSuccess;
}

mcclResult_t mcclRmaProxyPutLaunch(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  MUstreamBatchMemOpParams* batchParams = nullptr;
  struct mcclRmaProxyDesc* desc = nullptr;
  int batchIdx = 0;

  if (!comm->rmaState.rmaProxyState.connected) {
    WARN("RMA proxy is not connected");
    return mcclInternalError;
  }

  bool persistent = plan->persistent;
  int ctx = plan->rmaArgs->ctx;
  int nRmaTasksProxy = plan->rmaArgs->nRmaTasksProxy;
  int opsPerTask = persistent ? 3 : 2;
  struct mcclRmaProxyCtx* rmaProxyCtx =
      (struct mcclRmaProxyCtx*)comm->rmaState.rmaProxyState.rmaProxyCtxs[ctx];

  MCCLCHECKGOTO(mcclCalloc(&batchParams, opsPerTask * nRmaTasksProxy), ret, fail);

  for (int i = 0; i < nRmaTasksProxy; i++) {
    struct mcclTaskRma* task = mcclIntruQueueHead(&plan->rmaTaskQueueProxy);
    int peer = task->peer;

    if (!persistent) {
      while (mcclRmaProxyCircularBufFull(rmaProxyCtx, peer)) {
        if (batchIdx > 0) {
          MCCLCHECKGOTO(mcclMusaStreamBatchMemOp(stream, batchIdx, batchParams), ret, fail);
          MCCLCHECKGOTO(mcclMusaStreamBatchMemOp(stream, batchIdx, batchParams + nRmaTasksProxy), ret, fail);
          batchIdx = 0;
        }
        std::this_thread::yield();
      }
    }

    mcclIntruQueueDequeue(&plan->rmaTaskQueueProxy);
    assert(task->ctx == ctx);

    MCCLCHECKGOTO(mcclCalloc(&desc, 1), ret, fail);
    MCCLCHECKGOTO(mcclRmaProxyPutDescFromTask(comm, rmaProxyCtx, plan, task, desc), ret, fail);

    batchParams[batchIdx].writeValue.operation = MU_STREAM_MEM_OP_WRITE_VALUE_64;
    batchParams[batchIdx].writeValue.address = (MUdeviceptr)desc->readySeqDev;
    batchParams[batchIdx].writeValue.value64 = desc->opSeq;
    batchParams[batchIdx].writeValue.flags = MU_STREAM_WRITE_VALUE_DEFAULT;

    batchParams[batchIdx + nRmaTasksProxy].waitValue.operation = MU_STREAM_MEM_OP_WAIT_VALUE_64;
    batchParams[batchIdx + nRmaTasksProxy].waitValue.address = (MUdeviceptr)desc->doneSeqDev;
    batchParams[batchIdx + nRmaTasksProxy].waitValue.value64 = desc->opSeq;
    batchParams[batchIdx + nRmaTasksProxy].waitValue.flags = MU_STREAM_WAIT_VALUE_GEQ;

    if (persistent) {
      batchParams[batchIdx + 2 * nRmaTasksProxy].writeValue.operation = MU_STREAM_MEM_OP_WRITE_VALUE_64;
      batchParams[batchIdx + 2 * nRmaTasksProxy].writeValue.address = (MUdeviceptr)desc->doneSeqDev;
      batchParams[batchIdx + 2 * nRmaTasksProxy].writeValue.value64 = 0;
      batchParams[batchIdx + 2 * nRmaTasksProxy].writeValue.flags = MU_STREAM_WRITE_VALUE_DEFAULT;
    }

    if (!persistent) {
      MCCLCHECKGOTO(mcclRmaProxyEnqueueNonPersistentDesc(rmaProxyCtx, peer, desc), ret, fail);
    } else {
      MCCLCHECKGOTO(mcclRmaProxyEnqueuePersistentDesc(rmaProxyCtx, peer, desc), ret, fail);
    }
    desc = nullptr;
    batchIdx++;

    mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, task);
  }

  if (batchIdx == nRmaTasksProxy) {
    MCCLCHECKGOTO(mcclMusaStreamBatchMemOp(stream, opsPerTask * nRmaTasksProxy, batchParams), ret, fail);
  } else if (batchIdx > 0) {
    MCCLCHECKGOTO(mcclMusaStreamBatchMemOp(stream, batchIdx, batchParams), ret, fail);
    MCCLCHECKGOTO(mcclMusaStreamBatchMemOp(stream, batchIdx, batchParams + nRmaTasksProxy), ret, fail);
  }
exit:
  free(batchParams);
  return ret;
fail:
  free(desc);
  goto exit;
}

mcclResult_t mcclRmaProxyWaitLaunch(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  MUstreamBatchMemOpParams* batchParams = nullptr;
  struct mcclRmaProxyDesc* desc = nullptr;
  size_t opIdx = 0;

  if (!comm->rmaState.rmaProxyState.connected) {
    WARN("RMA proxy is not connected");
    return mcclInternalError;
  }

  bool persistent = plan->persistent;
  int ctx = plan->rmaArgs->ctx;
  struct mcclRmaProxyCtx* rmaProxyCtx =
      (struct mcclRmaProxyCtx*)comm->rmaState.rmaProxyState.rmaProxyCtxs[ctx];
  struct mcclTaskRma* task = mcclIntruQueueDequeue(&plan->rmaTaskQueueProxy);

  assert(task->func == mcclFuncWaitSignal);
  assert(task->ctx == ctx);
  assert(plan->rmaArgs->nRmaTasksProxy == 1);

  if (task->signalMode == MCCL_SIGNAL && task->npeers > 0) {
    if (!persistent) {
      MCCLCHECKGOTO(mcclCalloc(&batchParams, task->npeers), ret, fail);
      for (int i = 0; i < task->npeers; i++) {
        int peerRank = task->peers[i];
        uint64_t waitValue = rmaProxyCtx->signalsHost[peerRank] + task->nsignals[i];
        rmaProxyCtx->signalsHost[peerRank] = waitValue;

        batchParams[opIdx].waitValue.operation = MU_STREAM_MEM_OP_WAIT_VALUE_64;
        batchParams[opIdx].waitValue.address = (MUdeviceptr)&rmaProxyCtx->signalsDev[peerRank];
        batchParams[opIdx].waitValue.value64 = waitValue;
        batchParams[opIdx].waitValue.flags = MU_STREAM_WAIT_VALUE_GEQ;
        opIdx++;
      }
      MCCLCHECKGOTO(mcclMusaStreamBatchMemOp(stream, opIdx, batchParams), ret, fail);
    } else {
      MCCLCHECKGOTO(mcclCalloc(&batchParams, 3), ret, fail);
      MCCLCHECKGOTO(mcclCalloc(&desc, 1), ret, fail);
      MCCLCHECKGOTO(mcclRmaProxyWaitDescFromTask(comm, rmaProxyCtx, plan, task, desc), ret, fail);

      batchParams[opIdx].writeValue.operation = MU_STREAM_MEM_OP_WRITE_VALUE_64;
      batchParams[opIdx].writeValue.address = (MUdeviceptr)desc->readySeqDev;
      batchParams[opIdx].writeValue.value64 = 1;
      batchParams[opIdx].writeValue.flags = MU_STREAM_WRITE_VALUE_DEFAULT;
      opIdx++;

      batchParams[opIdx].waitValue.operation = MU_STREAM_MEM_OP_WAIT_VALUE_64;
      batchParams[opIdx].waitValue.address = (MUdeviceptr)desc->doneSeqDev;
      batchParams[opIdx].waitValue.value64 = 1;
      batchParams[opIdx].waitValue.flags = MU_STREAM_WAIT_VALUE_GEQ;
      opIdx++;

      batchParams[opIdx].writeValue.operation = MU_STREAM_MEM_OP_WRITE_VALUE_64;
      batchParams[opIdx].writeValue.address = (MUdeviceptr)desc->doneSeqDev;
      batchParams[opIdx].writeValue.value64 = 0;
      batchParams[opIdx].writeValue.flags = MU_STREAM_WRITE_VALUE_DEFAULT;
      opIdx++;

      MCCLCHECKGOTO(mcclRmaProxyEnqueuePersistentDesc(rmaProxyCtx, comm->rank, desc), ret, fail);
      desc = nullptr;
      MCCLCHECKGOTO(mcclMusaStreamBatchMemOp(stream, opIdx, batchParams), ret, fail);
    }
  }

exit:
  free(batchParams);
  mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, task);
  return ret;
fail:
  free(desc);
  goto exit;
}

static mcclResult_t mcclRmaProxyReclaimPersistDescs(struct mcclRmaProxyState* proxyState,
                                                    struct mcclKernelPlan* plan) {
  struct mcclComm* comm = proxyState->comm;
  for (int c = 0; c < proxyState->rmaProxyCtxCount; c++) {
    struct mcclRmaProxyCtx* proxyCtx = (struct mcclRmaProxyCtx*)proxyState->rmaProxyCtxs[c];
    if (proxyCtx == nullptr) continue;

    for (int peer = 0; peer < proxyCtx->comm->nRanks; peer++) {
      struct mcclRmaProxyDesc* prev = nullptr;
      struct mcclRmaProxyDesc* desc = mcclIntruQueueHead(&proxyCtx->persistentQueues[peer]);
      while (desc != nullptr) {
        struct mcclRmaProxyDesc* next = desc->next;
        if (desc->persistPlan == plan) {
          if (prev == nullptr) {
            proxyCtx->persistentQueues[peer].head = next;
            if (next == nullptr) proxyCtx->persistentQueues[peer].tail = nullptr;
          } else {
            prev->next = next;
            if (next == nullptr) proxyCtx->persistentQueues[peer].tail = prev;
          }
          MCCLCHECK(mcclRmaProxyDestroyDescPersistent(comm, desc));
        } else {
          prev = desc;
        }
        desc = next;
      }
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclRmaProxyReclaimPlan(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  struct mcclRmaProxyState* proxyState = &comm->rmaState.rmaProxyState;
  if (!proxyState->connected || !proxyState->needsProxyProgress) return mcclSuccess;

  pthread_mutex_lock(&proxyState->mutex);
  proxyState->ginProgress = 2;
  pthread_cond_signal(&proxyState->cond);
  while (proxyState->ginProgress != 0) {
    pthread_cond_wait(&proxyState->cond, &proxyState->mutex);
  }
  pthread_mutex_unlock(&proxyState->mutex);

  MCCLCHECK(mcclRmaProxyReclaimPersistDescs(proxyState, plan));

  pthread_mutex_lock(&proxyState->mutex);
  proxyState->ginProgress = 1;
  pthread_cond_signal(&proxyState->cond);
  pthread_mutex_unlock(&proxyState->mutex);

  return mcclSuccess;
}
