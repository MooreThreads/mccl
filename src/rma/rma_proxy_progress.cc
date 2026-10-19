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

static mcclResult_t mcclRmaProxyIssuePutSignal(
    struct mcclRmaProxyCtx* ctx, struct mcclRmaPutSignalDesc* op) {
  if (op->signal.op == 0) {
    return ctx->rmaBackend->iput(ctx->rmaCtx, 0, op->srcOff, op->srcHandle,
        op->size, op->dstOff, op->dstHandle, op->targetRank,
        mcclRmaOptFlagsDefault, &op->request);
  }
  return ctx->rmaBackend->iputSignal(ctx->rmaCtx, 0, op->srcOff, op->srcHandle,
      op->size, op->dstOff, op->dstHandle, op->targetRank,
      op->signal.offset, op->signal.signalMhandle, op->signal.val,
      op->signal.op, true, mcclRmaOptFlagsDefault, &op->request);
}

static mcclResult_t mcclRmaProxyTestRequest(
    struct mcclRmaProxyCtx* ctx, void* request, int* done) {
  return ctx->rmaBackend->test(ctx->rmaCollComm, request, done);
}

static mcclResult_t mcclRmaProxyPollNonPersistCompletion(
    struct mcclRmaProxyCtx* ctx, int peer) {
  while (true) {
    struct mcclRmaProxyDesc* desc = mcclIntruQueueHead(&ctx->inProgressQueues[peer]);
    if (desc == nullptr) break;

    int done = 0;
    MCCLCHECK(mcclRmaProxyTestRequest(ctx, desc->putSignal.request, &done));
    if (!done) break;

    __atomic_store_n(desc->doneSeq, desc->opSeq, __ATOMIC_RELEASE);
    mcclIntruQueueDequeue(&ctx->inProgressQueues[peer]);
    MCCLCHECK(mcclRmaProxyDestroyDescNonPersistent(desc));
  }
  return mcclSuccess;
}

static mcclResult_t mcclRmaProxyPollNonPersistDesc(
    struct mcclRmaProxyCtx* ctx, int peer) {
  while (true) {
    if (mcclRmaProxyCircularBufEmpty(ctx, peer)) break;

    uint32_t ci = __atomic_load_n(&ctx->cis[peer], __ATOMIC_RELAXED);
    uint32_t idx = ci & (ctx->queueSize - 1);
    struct mcclRmaProxyDesc* desc = ctx->circularBuffers[peer * ctx->queueSize + idx];
    uint64_t readySeq = __atomic_load_n(desc->readySeq, __ATOMIC_ACQUIRE);
    if (readySeq < desc->opSeq) break;

    __atomic_store_n(&ctx->cis[peer], ci + 1, __ATOMIC_RELEASE);

    MCCLCHECK(mcclRmaProxyIssuePutSignal(ctx, &desc->putSignal));

    mcclIntruQueueEnqueue(&ctx->inProgressQueues[peer], desc);
  }
  return mcclSuccess;
}

static mcclResult_t mcclRmaProxyFlushNicGpuPath(struct mcclRmaProxyCtx* ctx) {
  void* request = nullptr;
  size_t flushOff = (size_t)ctx->comm->rank * sizeof(uint64_t);
  MCCLCHECK(ctx->rmaBackend->iput(ctx->rmaCtx, 0, flushOff,
      ctx->flushBufMhandle, sizeof(uint64_t), flushOff, ctx->flushBufMhandle,
      ctx->comm->rank, mcclRmaOptFlagsDefault, &request));
  int done = 0;
  while (!done) MCCLCHECK(mcclRmaProxyTestRequest(ctx, request, &done));
  return mcclSuccess;
}

static mcclResult_t mcclRmaProxyPollPersistDesc(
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

          MCCLCHECK(mcclRmaProxyIssuePutSignal(ctx, &desc->putSignal));
          desc->rmaDescState = mcclRmaDescStateInProgress;
        }
      } else if (desc->rmaDescState == mcclRmaDescStateInProgress) {
        int done = 0;
        MCCLCHECK(mcclRmaProxyTestRequest(ctx, desc->putSignal.request, &done));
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
            MCCLCHECK(mcclRmaProxyFlushNicGpuPath(ctx));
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

static mcclResult_t mcclRmaProxyProgressInternal(void* rmaProxyCtx) {
  struct mcclRmaProxyCtx* ctx = (struct mcclRmaProxyCtx*)rmaProxyCtx;
  if (ctx == nullptr || ctx->rmaBackend == nullptr) {
    return mcclInvalidArgument;
  }
  if (ctx->rmaBackend->rmaProgress != nullptr) {
    MCCLCHECK(ctx->rmaBackend->rmaProgress(ctx->rmaCtx));
  }
  for (int i = 0; i < ctx->comm->nRanks; i++) {
    MCCLCHECK(mcclRmaProxyPollNonPersistCompletion(ctx, i));
    MCCLCHECK(mcclRmaProxyPollNonPersistDesc(ctx, i));
    MCCLCHECK(mcclRmaProxyPollPersistDesc(ctx, i));
  }
  return mcclSuccess;
}

mcclResult_t mcclRmaProxyProgressRma(mcclRma_t* rmaBackend, void* rmaProxyCtx) {
  struct mcclRmaProxyCtx* ctx = (struct mcclRmaProxyCtx*)rmaProxyCtx;
  if (ctx == nullptr || ctx->rmaBackend != rmaBackend) {
    return mcclInvalidArgument;
  }
  return mcclRmaProxyProgressInternal(ctx);
}
