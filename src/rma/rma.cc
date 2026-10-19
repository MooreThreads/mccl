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

#include "rma/rma.h"
#include "alloc.h"
#include "checks.h"
#include "comm.h"
#include "core.h"
#include "rma_plugin.h"
#include "gin/gin_host_proxy.h"
#include "ce_coll.h"
#include "dev_runtime.h"
#include "sym_kernels.h"

mcclResult_t mcclRmaBackendInit(struct mcclComm* comm) {
  struct mcclRmaState* state = &comm->rmaState;
  state->rmaPluginIndex = -1;
  MCCLCHECK(mcclRmaPluginAcquire(comm->commHash, &state->rmaContext,
                                 &state->rmaBackend, &state->rmaVersion,
                                 &state->rmaPluginIndex));
  if (state->rmaBackend != nullptr) MCCLCHECK(mcclGinProxyInit(comm));
  return mcclSuccess;
}

mcclResult_t mcclRmaBackendInitFromParent(struct mcclComm* comm,
                                           struct mcclComm* parent) {
  comm->rmaState.rmaContext = parent->rmaState.rmaContext;
  comm->rmaState.rmaBackend = parent->rmaState.rmaBackend;
  comm->rmaState.rmaVersion = parent->rmaState.rmaVersion;
  comm->rmaState.rmaPluginIndex = parent->rmaState.rmaPluginIndex;
  return mcclSuccess;
}

mcclResult_t mcclRmaBackendFinalize(struct mcclComm* comm) {
  struct mcclRmaState* state = &comm->rmaState;
  MCCLCHECK(mcclRmaPluginRelease(state->rmaPluginIndex, state->rmaContext));
  state->rmaContext = nullptr;
  state->rmaBackend = nullptr;
  state->rmaVersion = 0;
  state->rmaPluginIndex = -1;
  return mcclSuccess;
}

mcclResult_t mcclRmaCommFreeResources(struct mcclComm* comm) {
  MCCLCHECK(mcclCeFinalize(comm));
  if (!comm->symmetricSupport) return mcclSuccess;

  // Resource windows may still own RMA registrations. Release every window
  // consumer before destroying the proxy contexts/comms that own the MR/PD.
  MCCLCHECK(mcclRmaCeFinalize(comm));
  MCCLCHECK(mcclSymkFinalize(comm));
  MCCLCHECK(mcclDevrFinalize(comm));
  if (comm->rmaState.initialized) {
    comm->rmaState.initialized = false;
    MCCLCHECK(mcclRmaProxyFinalize(comm));
  }
  return mcclSuccess;
}

bool mcclRmaPeerToLsaRank(struct mcclComm* comm, int peer, int* lsaRank) {
  // An explicitly selected RMA plugin owns Host RMA operations, including local peers.
  if (mcclRmaPluginRequested()) return false;
  struct mcclDevrState* devr = &comm->devrState;
  for (int i = 0; i < devr->lsaSize; ++i) {
    if (devr->lsaRankList[i] == peer) {
      if (lsaRank != nullptr) *lsaRank = i;
      return true;
    }
  }
  return false;
}

mcclResult_t mcclRmaInitOnce(struct mcclComm* comm) {
  if (comm->rmaState.initialized) return mcclSuccess;
  MCCLCHECK(mcclRmaCeInit(comm));
  if (comm->nNodes > 1 || mcclRmaPluginRequested()) MCCLCHECK(mcclRmaProxyConnectOnce(comm));
  comm->rmaState.initialized = true;
  return mcclSuccess;
}

mcclResult_t mcclRmaFinalize(struct mcclComm* comm) {
  if (comm != nullptr && comm->rmaState.initialized) {
    comm->rmaState.initialized = false;
    // CE signal windows can also be registered with the RMA plugin.
    // Deregister them before closing the plugin's communicators and instance.
    MCCLCHECK(mcclRmaCeFinalize(comm));
    MCCLCHECK(mcclRmaProxyFinalize(comm));
  }
  return mcclSuccess;
}

mcclResult_t mcclRmaWaitSignal(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream) {
  if (plan->rmaArgs->nRmaTasksProxy > 0 && plan->rmaArgs->nRmaTasksCe > 0) {
    musaStream_t ceStream = comm->rmaState.rmaCeState.ceStream;
    musaEvent_t ceEvent = comm->rmaState.rmaCeState.ceEvent;
    MUSACHECK(musaEventRecord(ceEvent, stream));
    MUSACHECK(musaStreamWaitEvent(ceStream, ceEvent, 0));
    MCCLCHECK(mcclRmaProxyWaitLaunch(comm, plan, stream));
    MCCLCHECK(mcclRmaCeWaitLaunch(comm, plan, ceStream));
    MUSACHECK(musaEventRecord(ceEvent, ceStream));
    MUSACHECK(musaStreamWaitEvent(stream, ceEvent, 0));
  } else if (plan->rmaArgs->nRmaTasksProxy > 0) {
    MCCLCHECK(mcclRmaProxyWaitLaunch(comm, plan, stream));
  } else if (plan->rmaArgs->nRmaTasksCe > 0) {
    MCCLCHECK(mcclRmaCeWaitLaunch(comm, plan, stream));
  }
  return mcclSuccess;
}

mcclResult_t mcclRmaPut(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream) {
  if (plan->rmaArgs->nRmaTasksProxy > 0 && plan->rmaArgs->nRmaTasksCe > 0) {
    musaStream_t ceStream = comm->rmaState.rmaCeState.ceStream;
    musaEvent_t ceEvent = comm->rmaState.rmaCeState.ceEvent;
    MUSACHECK(musaEventRecord(ceEvent, stream));
    MUSACHECK(musaStreamWaitEvent(ceStream, ceEvent, 0));
    MCCLCHECK(mcclRmaProxyPutLaunch(comm, plan, stream));
    MCCLCHECK(mcclRmaCePutLaunch(comm, plan, ceStream));
    MUSACHECK(musaEventRecord(ceEvent, ceStream));
    MUSACHECK(musaStreamWaitEvent(stream, ceEvent, 0));
  } else if (plan->rmaArgs->nRmaTasksProxy > 0) {
    MCCLCHECK(mcclRmaProxyPutLaunch(comm, plan, stream));
  } else if (plan->rmaArgs->nRmaTasksCe > 0) {
    MCCLCHECK(mcclRmaCePutLaunch(comm, plan, stream));
  }
  return mcclSuccess;
}

mcclResult_t mcclLaunchRma(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  musaStream_t stream = comm->planner.streams->stream;
  switch (plan->rmaArgs->func) {
  case mcclFuncPutSignal:
  case mcclFuncSignal:
    return mcclRmaPut(comm, plan, stream);
  case mcclFuncWaitSignal:
    return mcclRmaWaitSignal(comm, plan, stream);
  default:
    return mcclInvalidUsage;
  }
}

static inline bool isRmaPutOrSignal(mcclFunc_t func) {
  return func == mcclFuncPutSignal || func == mcclFuncSignal;
}

static inline bool canBatchRmaTasks(struct mcclTaskRma* task1, struct mcclTaskRma* task2) {
  if (task1->ctx != task2->ctx) return false;
  if (task1->func == task2->func) return true;
  return isRmaPutOrSignal(task1->func) && isRmaPutOrSignal(task2->func);
}

mcclResult_t scheduleRmaTasksToPlan(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  struct mcclKernelPlanner* planner = &comm->planner;

  int ctx = -1;
  for (int i = 0; i < comm->config.numRmaCtx; i++) {
    if (!mcclIntruQueueEmpty(&planner->rmaTaskQueues[i])) {
      ctx = i;
      break;
    }
  }
  if (ctx == -1) return mcclSuccess;

  struct mcclIntruQueue<struct mcclTaskRma, &mcclTaskRma::next>* rmaQueue = &planner->rmaTaskQueues[ctx];
  struct mcclTaskRma* firstTask = mcclIntruQueueDequeue(rmaQueue);

  plan->isRma = true;
  plan->rmaArgs = mcclMemoryStackAlloc<struct mcclRmaArgs>(&comm->memScoped);
  plan->rmaArgs->ctx = ctx;
  plan->rmaArgs->func = firstTask->func;
  plan->rmaArgs->nRmaTasks = 0;
  plan->rmaArgs->nRmaTasksProxy = 0;
  plan->rmaArgs->nRmaTasksCe = 0;

  if (firstTask->func == mcclFuncWaitSignal) {
    int* peersCe = mcclMemoryStackAlloc<int>(&comm->memScoped, firstTask->npeers);
    int* nsignalsCe = mcclMemoryStackAlloc<int>(&comm->memScoped, firstTask->npeers);
    int* signalIdxsCe = mcclMemoryStackAlloc<int>(&comm->memScoped, firstTask->npeers);
    int* peersProxy = mcclMemoryStackAlloc<int>(&comm->memScoped, firstTask->npeers);
    int* nsignalsProxy = mcclMemoryStackAlloc<int>(&comm->memScoped, firstTask->npeers);
    int* signalIdxsProxy = mcclMemoryStackAlloc<int>(&comm->memScoped, firstTask->npeers);
    int npeersCe = 0;
    int npeersProxy = 0;

    for (int i = 0; i < firstTask->npeers; ++i) {
      if (mcclRmaPeerToLsaRank(comm, firstTask->peers[i], nullptr)) {
        peersCe[npeersCe] = firstTask->peers[i];
        nsignalsCe[npeersCe] = firstTask->nsignals[i];
        signalIdxsCe[npeersCe] = firstTask->signalIdxs[i];
        npeersCe++;
      } else {
        peersProxy[npeersProxy] = firstTask->peers[i];
        nsignalsProxy[npeersProxy] = firstTask->nsignals[i];
        signalIdxsProxy[npeersProxy] = firstTask->signalIdxs[i];
        npeersProxy++;
      }
    }

    if (npeersCe > 0) {
      struct mcclTaskRma* taskCe = mcclMemoryPoolAlloc<struct mcclTaskRma>(&comm->memPool_mcclTaskRma, &comm->memPermanent);
      taskCe->func = mcclFuncWaitSignal;
      taskCe->ctx = firstTask->ctx;
      taskCe->signalMode = firstTask->signalMode;
      taskCe->peers = peersCe;
      taskCe->nsignals = nsignalsCe;
      taskCe->signalIdxs = signalIdxsCe;
      taskCe->npeers = npeersCe;
      mcclIntruQueueEnqueue(&plan->rmaTaskQueueCe, taskCe);
      plan->rmaArgs->nRmaTasksCe = 1;
    }

    if (npeersProxy > 0) {
      struct mcclTaskRma* taskProxy = mcclMemoryPoolAlloc<struct mcclTaskRma>(&comm->memPool_mcclTaskRma, &comm->memPermanent);
      taskProxy->func = mcclFuncWaitSignal;
      taskProxy->ctx = firstTask->ctx;
      taskProxy->signalMode = firstTask->signalMode;
      taskProxy->peers = peersProxy;
      taskProxy->nsignals = nsignalsProxy;
      taskProxy->signalIdxs = signalIdxsProxy;
      taskProxy->npeers = npeersProxy;
      mcclIntruQueueEnqueue(&plan->rmaTaskQueueProxy, taskProxy);
      plan->rmaArgs->nRmaTasksProxy = 1;
    }

    plan->rmaArgs->nRmaTasks = (npeersCe > 0 ? 1 : 0) + (npeersProxy > 0 ? 1 : 0);
    planner->nTasksRma -= 1;
    mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, firstTask);
  } else {
    bool lsaAccessible = mcclRmaPeerToLsaRank(comm, firstTask->peer, nullptr);
    if (lsaAccessible) {
      mcclIntruQueueEnqueue(&plan->rmaTaskQueueCe, firstTask);
      plan->rmaArgs->nRmaTasksCe = 1;
    } else {
      mcclIntruQueueEnqueue(&plan->rmaTaskQueueProxy, firstTask);
      plan->rmaArgs->nRmaTasksProxy = 1;
    }
    plan->rmaArgs->nRmaTasks = 1;
    planner->nTasksRma -= 1;

    while (!mcclIntruQueueEmpty(rmaQueue)) {
      struct mcclTaskRma* task = mcclIntruQueueHead(rmaQueue);
      if (!canBatchRmaTasks(firstTask, task)) break;

      mcclIntruQueueDequeue(rmaQueue);
      if (mcclRmaPeerToLsaRank(comm, task->peer, nullptr)) {
        mcclIntruQueueEnqueue(&plan->rmaTaskQueueCe, task);
        plan->rmaArgs->nRmaTasksCe++;
      } else {
        mcclIntruQueueEnqueue(&plan->rmaTaskQueueProxy, task);
        plan->rmaArgs->nRmaTasksProxy++;
      }
      plan->rmaArgs->nRmaTasks++;
      planner->nTasksRma -= 1;
    }
  }

  INFO(MCCL_COLL, "scheduleRmaTasksToPlan: rank=%d ctx=%d func=%d nRmaTasks=%d nRmaTasksProxy=%d nRmaTasksCe=%d",
      comm->rank, plan->rmaArgs->ctx, plan->rmaArgs->func, plan->rmaArgs->nRmaTasks,
      plan->rmaArgs->nRmaTasksProxy, plan->rmaArgs->nRmaTasksCe);
  return mcclSuccess;
}
