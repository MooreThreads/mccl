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

#include "rma/rma_proxy.h"
#include "checks.h"
#include "comm.h"

static mcclResult_t mcclRmaProxyPollNonPersistCompletion(mcclGin_t* mcclGin,
    struct mcclRmaProxyCtx* ctx, int peer) {
  while (true) {
    struct mcclRmaProxyDesc* desc = mcclIntruQueueHead(&ctx->inProgressQueues[peer]);
    if (desc == nullptr) break;

    int done = 0;
    MCCLCHECK(mcclGin->test(ctx->ginCollComm, desc->putSignal.request, &done));
    if (!done) break;

    __atomic_store_n(desc->doneSeq, desc->opSeq, __ATOMIC_RELEASE);
    mcclIntruQueueDequeue(&ctx->inProgressQueues[peer]);
    MCCLCHECK(mcclRmaProxyDestroyDescNonPersistent(desc));
  }
  return mcclSuccess;
}

static mcclResult_t mcclRmaProxyPollNonPersistDesc(mcclGin_t* mcclGin,
    struct mcclRmaProxyCtx* ctx, int peer) {
  while (true) {
    if (mcclRmaProxyCircularBufEmpty(ctx, peer)) break;

    uint32_t ci = __atomic_load_n(&ctx->cis[peer], __ATOMIC_RELAXED);
    uint32_t idx = ci & (ctx->queueSize - 1);
    struct mcclRmaProxyDesc* desc = ctx->circularBuffers[peer * ctx->queueSize + idx];
    uint64_t readySeq = __atomic_load_n(desc->readySeq, __ATOMIC_ACQUIRE);
    if (readySeq < desc->opSeq) break;

    __atomic_store_n(&ctx->cis[peer], ci + 1, __ATOMIC_RELEASE);

    if (desc->putSignal.signal.op == 0) {
      MCCLCHECK(mcclGin->iput(ctx->ginCollComm,
          desc->putSignal.srcOff, desc->putSignal.srcHandle, desc->putSignal.size,
          desc->putSignal.dstOff, desc->putSignal.dstHandle,
          desc->putSignal.targetRank, &desc->putSignal.request));
    } else {
      MCCLCHECK(mcclGin->iputSignal(ctx->ginCollComm,
          desc->putSignal.srcOff, desc->putSignal.srcHandle, desc->putSignal.size,
          desc->putSignal.dstOff, desc->putSignal.dstHandle,
          desc->putSignal.targetRank, desc->putSignal.signal.offset,
          desc->putSignal.signal.signalMhandle, desc->putSignal.signal.val,
          desc->putSignal.signal.op, &desc->putSignal.request));
    }

    mcclIntruQueueEnqueue(&ctx->inProgressQueues[peer], desc);
  }
  return mcclSuccess;
}

static mcclResult_t mcclRmaProxyFlushNicGpuPath(mcclGin_t* mcclGin, struct mcclRmaProxyCtx* ctx) {
  void* request = nullptr;
  size_t flushOff = (size_t)ctx->comm->rank * sizeof(uint64_t);
  MCCLCHECK(mcclGin->iput(ctx->ginCollComm, flushOff, ctx->flushBufMhandle, sizeof(uint64_t),
                          flushOff, ctx->flushBufMhandle, ctx->comm->rank, &request));
  int done = 0;
  while (!done) MCCLCHECK(mcclGin->test(ctx->ginCollComm, request, &done));
  return mcclSuccess;
}

static mcclResult_t mcclRmaProxyPollPersistDesc(mcclGin_t* mcclGin,
    struct mcclRmaProxyCtx* ctx, int peer) {
  struct mcclRmaProxyDesc* desc = mcclIntruQueueHead(&ctx->persistentQueues[peer]);
  while (desc != nullptr) {
    if (!__atomic_load_n(&desc->persistDescValid, __ATOMIC_ACQUIRE)) {
      desc = desc->next;
      continue;
    }

    if (desc->rmaDescType == mcclRmaDescTypePutSignal) {
      if (desc->rmaDescState == mcclRmaDescStateReady) {
        uint64_t readyVal = __atomic_load_n(desc->readySeq, __ATOMIC_ACQUIRE);
        if (readyVal == 1) {
          __atomic_store_n(desc->readySeq, (uint64_t)0, __ATOMIC_RELAXED);

          if (desc->putSignal.signal.op == 0) {
            MCCLCHECK(mcclGin->iput(ctx->ginCollComm,
                desc->putSignal.srcOff, desc->putSignal.srcHandle, desc->putSignal.size,
                desc->putSignal.dstOff, desc->putSignal.dstHandle,
                desc->putSignal.targetRank, &desc->putSignal.request));
          } else {
            MCCLCHECK(mcclGin->iputSignal(ctx->ginCollComm,
                desc->putSignal.srcOff, desc->putSignal.srcHandle, desc->putSignal.size,
                desc->putSignal.dstOff, desc->putSignal.dstHandle,
                desc->putSignal.targetRank, desc->putSignal.signal.offset,
                desc->putSignal.signal.signalMhandle, desc->putSignal.signal.val,
                desc->putSignal.signal.op, &desc->putSignal.request));
          }
          desc->rmaDescState = mcclRmaDescStateInProgress;
        }
      } else if (desc->rmaDescState == mcclRmaDescStateInProgress) {
        int done = 0;
        MCCLCHECK(mcclGin->test(ctx->ginCollComm, desc->putSignal.request, &done));
        if (done) {
          desc->putSignal.request = nullptr;
          __atomic_store_n(desc->doneSeq, (uint64_t)1, __ATOMIC_RELEASE);
          desc->rmaDescState = mcclRmaDescStateReady;
        }
      }
    } else if (desc->rmaDescType == mcclRmaDescTypeWaitSignal) {
      if (desc->rmaDescState == mcclRmaDescStateReady) {
        uint64_t readyVal = __atomic_load_n(desc->readySeq, __ATOMIC_ACQUIRE);
        if (readyVal == 1) {
          __atomic_store_n(desc->readySeq, (uint64_t)0, __ATOMIC_RELAXED);
          desc->rmaDescState = mcclRmaDescStateInProgress;
        }
      } else if (desc->rmaDescState == mcclRmaDescStateInProgress) {
        bool signalsAllArrived = true;
        for (int i = 0; i < desc->waitSignal.npeers; i++) {
          int peerRank = desc->waitSignal.waitPeers[i];
          uint64_t signalVal = __atomic_load_n(&ctx->cpuAccessSignals[peerRank], __ATOMIC_ACQUIRE);
          if (signalVal < ctx->cpuAccessSignalsHost[peerRank] + desc->waitSignal.waitSignals[i]) {
            signalsAllArrived = false;
            break;
          }
        }

        if (signalsAllArrived) {
          if (desc->waitSignal.needFlush) {
            MCCLCHECK(mcclRmaProxyFlushNicGpuPath(mcclGin, ctx));
          }
          for (int i = 0; i < desc->waitSignal.npeers; i++) {
            int peerRank = desc->waitSignal.waitPeers[i];
            ctx->cpuAccessSignalsHost[peerRank] += desc->waitSignal.waitSignals[i];
          }
          __atomic_store_n(desc->doneSeq, (uint64_t)1, __ATOMIC_RELEASE);
          desc->rmaDescState = mcclRmaDescStateReady;
        }
      }
    }
    desc = desc->next;
  }
  return mcclSuccess;
}

mcclResult_t mcclRmaProxyProgress(mcclGin_t* mcclGin, void* rmaProxyCtx) {
  struct mcclRmaProxyCtx* ctx = (struct mcclRmaProxyCtx*)rmaProxyCtx;
  for (int i = 0; i < ctx->comm->nRanks; i++) {
    MCCLCHECK(mcclRmaProxyPollNonPersistCompletion(mcclGin, ctx, i));
    MCCLCHECK(mcclRmaProxyPollNonPersistDesc(mcclGin, ctx, i));
    MCCLCHECK(mcclRmaProxyPollPersistDesc(mcclGin, ctx, i));
  }
  return mcclSuccess;
}
