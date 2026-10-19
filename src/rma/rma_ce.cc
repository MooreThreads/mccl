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
#include "rma/rma.h"
#include "alloc.h"
#include "checks.h"
#include "ce_coll.h"
#include "comm.h"
#include "core.h"
#include "transport.h"
#include "musawrap.h"

static mcclResult_t mcclRmaCePeerCopyAsync(void* dst, const void* src, size_t bytes,
                                           musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  MUdeviceptr dstAddr = (MUdeviceptr)dst;
  MUdeviceptr srcAddr = (MUdeviceptr)src;
  MUmemcpyAttributes attrs = {};
  attrs.srcAccessOrder = MU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
  size_t attrIdx = 0;
  size_t failIdx = 0;
  MUCHECKGOTO(muMemoryTransferBatchAsync(&dstAddr, &srcAddr, &bytes, 1,
                                         &attrs, &attrIdx, 1, &failIdx, stream), ret, fail);
exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclRmaCeInit(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  uint64_t* signalsDevBase = nullptr;
  uint64_t* ackInitHost = nullptr;

  if (comm->rmaState.rmaCeState.initialized) return mcclSuccess;

  MCCLCHECKGOTO(mcclDevrInitOnce(comm), ret, fail);
  {
    MUdevice device;
    int canFlushRemoteWrites = 0;
    MUCHECKGOTO(muCtxGetDevice(&device), ret, fail);
    MUCHECKGOTO(muDeviceGetAttribute(&canFlushRemoteWrites,
                                     MU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES,
                                     device), ret, fail);
    comm->rmaState.rmaCeState.canFlushRemoteWrites = canFlushRemoteWrites != 0;
    INFO(MCCL_INIT, "RMA CE remote-write flush support: %d", canFlushRemoteWrites);
  }


  comm->rmaState.rmaCeState.rmaCeCtxCount = comm->config.numRmaCtx;
  MCCLCHECKGOTO(mcclCalloc(&ackInitHost, comm->nRanks), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&comm->rmaState.rmaCeState.rmaCeCtxs,
                           comm->rmaState.rmaCeState.rmaCeCtxCount), ret, fail);

  for (int i = 0; i < comm->rmaState.rmaCeState.rmaCeCtxCount; i++) {
    struct mcclRmaCeCtx* ceCtx = nullptr;
    MCCLCHECKGOTO(mcclCalloc(&ceCtx, 1), ret, fail);
    comm->rmaState.rmaCeState.rmaCeCtxs[i] = ceCtx;
    ceCtx->comm = comm;

    const int lsaSize = comm->devrState.lsaSize;
    const size_t signalSlots = (size_t)lsaSize;
    size_t signalsBufSize = 3 * signalSlots * sizeof(uint64_t);
    mcclWindow_t signalsWinDev;
    struct mcclWindow_vidmem* signalsWinDevHost = nullptr;

    MCCLCHECKGOTO(mcclMemAlloc((void**)&signalsDevBase, signalsBufSize), ret, fail);
    MUSACHECKGOTO(musaMemset(signalsDevBase, 0, signalsBufSize), ret, fail);
    MCCLCHECKGOTO(mcclDevrWindowRegisterInGroup(comm, signalsDevBase, signalsBufSize,
                                                MCCL_WIN_COLL_SYMMETRIC, &signalsWinDev), ret, fail);
    MCCLCHECKGOTO(mcclShadowPoolToHost(&comm->devrState.shadows, signalsWinDev,
                                       &signalsWinDevHost), ret, fail);

    ceCtx->signalsWin = (struct mcclDevrWindow*)signalsWinDevHost->winHost;
    ceCtx->signalsDev = signalsDevBase;
    ceCtx->graphSignalsDev = signalsDevBase + signalSlots;
    ceCtx->graphAckDev = signalsDevBase + 2 * signalSlots;
    ceCtx->signalOffset = 0;
    ceCtx->graphSignalOffset = signalSlots * sizeof(uint64_t);
    ceCtx->graphAckOffset = 2 * signalSlots * sizeof(uint64_t);
    signalsDevBase = nullptr;

    for (size_t r = 0; r < signalSlots; r++) ackInitHost[r] = 1;
    MUSACHECKGOTO(musaMemcpy(ceCtx->graphAckDev, ackInitHost,
                             signalSlots * sizeof(uint64_t), musaMemcpyHostToDevice), ret, fail);

    MUSACHECKGOTO(musaMalloc((void**)&ceCtx->signalConstDev, 2 * sizeof(uint64_t)), ret, fail);
    ceCtx->signalConstZeroDev = &ceCtx->signalConstDev[0];
    ceCtx->signalConstOneDev = &ceCtx->signalConstDev[1];
    {
      uint64_t zeroOne[] = {0, 1};
      MUSACHECKGOTO(musaMemcpy(ceCtx->signalConstDev, zeroOne,
                               2 * sizeof(uint64_t), musaMemcpyHostToDevice), ret, fail);
    }

    MCCLCHECKGOTO(mcclCalloc(&ceCtx->signalsHost, signalSlots), ret, fail);
    MCCLCHECKGOTO(mcclCalloc(&ceCtx->signalOpSeqs, signalSlots), ret, fail);
    MUSACHECKGOTO(musaMalloc((void**)&ceCtx->signalOpSeqsDev,
                             comm->nRanks * sizeof(uint64_t)), ret, fail);
    MUSACHECKGOTO(musaMemset(ceCtx->signalOpSeqsDev, 0,
                             comm->nRanks * sizeof(uint64_t)), ret, fail);
  }

  MUSACHECKGOTO(musaStreamCreateWithFlags(&comm->rmaState.rmaCeState.ceStream,
                                          musaStreamNonBlocking), ret, fail);
  MUSACHECKGOTO(musaEventCreateWithFlags(&comm->rmaState.rmaCeState.ceEvent,
                                         musaEventDisableTiming), ret, fail);

  comm->rmaState.rmaCeState.initialized = true;
exit:
  free(ackInitHost);
  return ret;
fail:
  if (signalsDevBase) mcclMemFree(signalsDevBase);
  goto exit;
}

mcclResult_t mcclRmaCeFinalize(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  struct mcclRmaCeState* state = &comm->rmaState.rmaCeState;

  while (!mcclIntruQueueEmpty(&comm->rmaCeInitTaskQueue)) {
    struct mcclRmaCeInitTask* task = mcclIntruQueueDequeue(&comm->rmaCeInitTaskQueue);
    free(task);
  }

  if (state->ceStream != nullptr) {
    MUSACHECKGOTO(musaStreamDestroy(state->ceStream), ret, fail);
    state->ceStream = nullptr;
  }
  if (state->ceEvent != nullptr) {
    MUSACHECKGOTO(musaEventDestroy(state->ceEvent), ret, fail);
    state->ceEvent = nullptr;
  }

  for (int i = 0; i < state->rmaCeCtxCount; i++) {
    struct mcclRmaCeCtx* ceCtx = (struct mcclRmaCeCtx*)state->rmaCeCtxs[i];
    if (ceCtx == nullptr) continue;
    free(ceCtx->signalOpSeqs);
    if (ceCtx->signalOpSeqsDev) MUSACHECKGOTO(musaFree(ceCtx->signalOpSeqsDev), ret, fail);
    free(ceCtx->signalsHost);
    if (ceCtx->signalConstDev) MUSACHECKGOTO(musaFree(ceCtx->signalConstDev), ret, fail);
    if (ceCtx->signalsWin) MCCLCHECKGOTO(mcclCommWindowDeregister(comm, ceCtx->signalsWin->vidmem), ret, fail);
    if (ceCtx->signalsDev) MCCLCHECKGOTO(mcclMemFree(ceCtx->signalsDev), ret, fail);
    free(ceCtx);
    state->rmaCeCtxs[i] = nullptr;
  }
  free(state->rmaCeCtxs);
  memset(state, 0, sizeof(*state));
exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclRmaCePutLaunchNonPersist(struct mcclComm* comm,
                                                  struct mcclKernelPlan* plan,
                                                  musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  const int nRmaTasksCe = plan->rmaArgs->nRmaTasksCe;
  const int lsaSize = comm->devrState.lsaSize;
  const int lsaSelf = comm->devrState.lsaSelf;
  struct mcclIntruQueue<struct mcclTaskRma, &mcclTaskRma::next>* peerTaskQueues = nullptr;
  int* activePeers = nullptr;
  MUstreamBatchMemOpParams* seqStageOps = nullptr;
  struct mcclCeBatchOpsParams dataParams = {};
  struct mcclCeBatchOpsParams signalParams = {};
  struct mcclTaskRma* currentTask = nullptr;
  int nActivePeers = 0;

  if (nRmaTasksCe == 0) goto exit;
  MCCLCHECKGOTO(mcclCalloc(&peerTaskQueues, comm->nRanks), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&activePeers, comm->nRanks), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&seqStageOps, comm->nRanks), ret, fail);
  MCCLCHECKGOTO(mcclCeInitBatchOpsParams(&dataParams, comm->nRanks), ret, fail);
  MCCLCHECKGOTO(mcclCeInitBatchOpsParams(&signalParams, comm->nRanks), ret, fail);

  for (int i = 0; i < nRmaTasksCe; i++) {
    struct mcclTaskRma* task = mcclIntruQueueDequeue(&plan->rmaTaskQueueCe);
    if (mcclIntruQueueEmpty(&peerTaskQueues[task->peer])) activePeers[nActivePeers++] = task->peer;
    mcclIntruQueueEnqueue(&peerTaskQueues[task->peer], task);
  }

  while (nActivePeers > 0) {
    int nNextActivePeers = 0;
    int nSeqStageOps = 0;
    dataParams.numOps = 0;
    signalParams.numOps = 0;
    for (int i = 0; i < nActivePeers; i++) {
      const int peer = activePeers[i];
      currentTask = mcclIntruQueueDequeue(&peerTaskQueues[peer]);
      struct mcclRmaCeCtx* ceCtx = (struct mcclRmaCeCtx*)comm->rmaState.rmaCeState.rmaCeCtxs[currentTask->ctx];
      int peerLsaRank = -1;
      if (!mcclRmaPeerToLsaRank(comm, peer, &peerLsaRank)) { ret = mcclInternalError; goto fail; }
      const size_t bytes = currentTask->count * mcclTypeSize(currentTask->datatype);

      if (bytes > 0) {
        void* peerBuff = nullptr;
        MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, currentTask->peerWinHost,
                                            currentTask->peerWinOffset, peerLsaRank,
                                            &peerBuff), ret, fail);
        if (peerBuff == nullptr) { ret = mcclInvalidArgument; goto fail; }
        dataParams.srcs[dataParams.numOps] = const_cast<void*>(currentTask->srcBuff);
        dataParams.dsts[dataParams.numOps] = peerBuff;
        dataParams.sizes[dataParams.numOps++] = bytes;
      }

      if (currentTask->signalMode != MCCL_SIGNAL_NONE) {
        if (nSeqStageOps >= comm->nRanks) { ret = mcclInternalError; goto fail; }
        const size_t signalOffset = mcclRmaSignalOffset(lsaSize, currentTask->signalIdx, lsaSelf);
        const size_t signalSlot = mcclRmaSignalSlot(lsaSize, currentTask->signalIdx, peerLsaRank);
        void* peerSignal = nullptr;
        MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceCtx->signalsWin,
                                            ceCtx->signalOffset + signalOffset,
                                            peerLsaRank, &peerSignal), ret, fail);
        ceCtx->signalOpSeqs[signalSlot]++;
        seqStageOps[nSeqStageOps].writeValue.operation = MU_STREAM_MEM_OP_WRITE_VALUE_64;
        seqStageOps[nSeqStageOps].writeValue.address = (MUdeviceptr)&ceCtx->signalOpSeqsDev[nSeqStageOps];
        seqStageOps[nSeqStageOps].writeValue.value64 = ceCtx->signalOpSeqs[signalSlot];
        seqStageOps[nSeqStageOps].writeValue.flags = MU_STREAM_WRITE_VALUE_DEFAULT;
        signalParams.srcs[signalParams.numOps] = &ceCtx->signalOpSeqsDev[nSeqStageOps];
        signalParams.dsts[signalParams.numOps] = peerSignal;
        signalParams.sizes[signalParams.numOps++] = sizeof(uint64_t);
        nSeqStageOps++;
      }

      mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, currentTask);
      currentTask = nullptr;
      if (!mcclIntruQueueEmpty(&peerTaskQueues[peer])) activePeers[nNextActivePeers++] = peer;
    }

    if (nSeqStageOps > 0) MUCHECKGOTO(muStreamBatchMemOp(stream, nSeqStageOps, seqStageOps, 0), ret, fail);
    MCCLCHECKGOTO(mcclCeLaunchBatchOps(comm, &dataParams, stream), ret, fail);
    MCCLCHECKGOTO(mcclCeLaunchBatchOps(comm, &signalParams, stream), ret, fail);
    nActivePeers = nNextActivePeers;
  }
exit:
  if (currentTask) mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, currentTask);
  if (peerTaskQueues) {
    for (int peer = 0; peer < comm->nRanks; peer++)
      while (!mcclIntruQueueEmpty(&peerTaskQueues[peer]))
        mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, mcclIntruQueueDequeue(&peerTaskQueues[peer]));
  }
  mcclCeFreeBatchOpsParams(&dataParams);
  mcclCeFreeBatchOpsParams(&signalParams);
  free(peerTaskQueues);
  free(activePeers);
  free(seqStageOps);
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclRmaCePutLaunch(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  if (!comm->rmaState.rmaCeState.initialized) {
    WARN("RMA CE is not initialized");
    return mcclInternalError;
  }

  int ctx = plan->rmaArgs->ctx;
  bool persistent = plan->persistent;
  if (!persistent) return mcclRmaCePutLaunchNonPersist(comm, plan, stream);
  const int lsaSize = comm->devrState.lsaSize;
  const int lsaSelf = comm->devrState.lsaSelf;
  struct mcclRmaCeCtx* ceCtx = (struct mcclRmaCeCtx*)comm->rmaState.rmaCeState.rmaCeCtxs[ctx];

  for (int i = 0; i < plan->rmaArgs->nRmaTasksCe; i++) {
    struct mcclTaskRma* task = mcclIntruQueueDequeue(&plan->rmaTaskQueueCe);
    int peerLsaRank = -1;
    if (!mcclRmaPeerToLsaRank(comm, task->peer, &peerLsaRank)) {
      ret = mcclInternalError;
      goto fail;
    }

    size_t bytes = task->count * mcclTypeSize(task->datatype);
    if (persistent) {
      MUdeviceptr ackAddr = (MUdeviceptr)&ceCtx->graphAckDev[task->peer];
      MUstreamBatchMemOpParams ackOps[2] = {};
      ackOps[0].waitValue.operation = MU_STREAM_MEM_OP_WAIT_VALUE_64;
      ackOps[0].waitValue.address = ackAddr;
      ackOps[0].waitValue.value64 = 1;
      ackOps[0].waitValue.flags = MU_STREAM_WAIT_VALUE_GEQ;
      ackOps[1].writeValue.operation = MU_STREAM_MEM_OP_WRITE_VALUE_64;
      ackOps[1].writeValue.address = ackAddr;
      ackOps[1].writeValue.value64 = 0;
      ackOps[1].writeValue.flags = MU_STREAM_WRITE_VALUE_DEFAULT;
      MUCHECKGOTO(muStreamBatchMemOp(stream, 2, ackOps, 0), ret, fail);
    }

    void* peerBuff = nullptr;
    if (bytes > 0) {
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, task->peerWinHost, task->peerWinOffset,
                                          peerLsaRank, &peerBuff), ret, fail);
      if (peerBuff == nullptr) { ret = mcclInvalidArgument; goto fail; }
      MUSACHECKGOTO(musaMemcpyPeer(peerBuff, comm->peerInfo[task->peer].musaDev,
                                   task->srcBuff, comm->peerInfo[comm->rank].musaDev,
                                   bytes), ret, fail);
    }

    if (task->signalMode != MCCL_SIGNAL_NONE) {
      const size_t signalOffset = mcclRmaSignalOffset(lsaSize, task->signalIdx, lsaSelf);
      void* peerGraphSignal = nullptr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceCtx->signalsWin,
                                          ceCtx->graphSignalOffset + signalOffset,
                                          peerLsaRank, &peerGraphSignal), ret, fail);
      MUSACHECKGOTO(musaMemcpyAsync(peerGraphSignal, ceCtx->signalConstOneDev,
                                    sizeof(uint64_t), musaMemcpyDeviceToDevice, stream), ret, fail);
    }

    mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, task);
  }
exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclRmaCeWaitLaunch(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  MUstreamBatchMemOpParams* batchParams = nullptr;
  if (!comm->rmaState.rmaCeState.initialized) return mcclInternalError;

  const bool persistent = plan->persistent;
  const int lsaSize = comm->devrState.lsaSize;
  const int lsaSelf = comm->devrState.lsaSelf;
  struct mcclTaskRma* task = mcclIntruQueueDequeue(&plan->rmaTaskQueueCe);
  struct mcclRmaCeCtx* ceCtx =
      (struct mcclRmaCeCtx*)comm->rmaState.rmaCeState.rmaCeCtxs[task->ctx];
  if (task->func != mcclFuncWaitSignal || plan->rmaArgs->nRmaTasksCe != 1) {
    ret = mcclInternalError;
    goto fail;
  }

  if (task->signalMode == MCCL_SIGNAL && task->npeers > 0) {
    if (!persistent) {
      MCCLCHECKGOTO(mcclCalloc(&batchParams, task->npeers), ret, fail);
      size_t opIdx = 0;
      for (int i = 0; i < task->npeers; i++) {
        int peerLsaRank = -1;
        const int peerRank = task->peers[i];
        if (!mcclRmaPeerToLsaRank(comm, peerRank, &peerLsaRank)) { ret = mcclInternalError; goto fail; }
        const size_t signalSlot = mcclRmaSignalSlot(lsaSize, task->signalIdxs[i], peerLsaRank);
        const uint64_t waitValue = ceCtx->signalsHost[signalSlot] + task->nsignals[i];
        ceCtx->signalsHost[signalSlot] = waitValue;
        if (peerRank == comm->rank) continue;
        batchParams[opIdx].waitValue.operation = MU_STREAM_MEM_OP_WAIT_VALUE_64;
        batchParams[opIdx].waitValue.address = (MUdeviceptr)&ceCtx->signalsDev[signalSlot];
        batchParams[opIdx].waitValue.value64 = waitValue;
        batchParams[opIdx].waitValue.flags = MU_STREAM_WAIT_VALUE_GEQ;
        opIdx++;
      }
      if (opIdx > 0) MUCHECKGOTO(muStreamBatchMemOp(stream, opIdx, batchParams, 0), ret, fail);
    } else {
      for (int i = 0; i < task->npeers; i++) {
        int peerLsaRank = -1;
        const int peerRank = task->peers[i];
        if (!mcclRmaPeerToLsaRank(comm, peerRank, &peerLsaRank)) { ret = mcclInternalError; goto fail; }
        const size_t signalSlot = mcclRmaSignalSlot(lsaSize, task->signalIdxs[i], peerLsaRank);
        for (int n = 0; n < task->nsignals[i]; n++) {
          MUstreamBatchMemOpParams signalOps[2] = {};
          signalOps[0].waitValue.operation = MU_STREAM_MEM_OP_WAIT_VALUE_64;
          signalOps[0].waitValue.address = (MUdeviceptr)&ceCtx->graphSignalsDev[signalSlot];
          signalOps[0].waitValue.value64 = 1;
          signalOps[0].waitValue.flags = MU_STREAM_WAIT_VALUE_GEQ;
          signalOps[1].writeValue.operation = MU_STREAM_MEM_OP_WRITE_VALUE_64;
          signalOps[1].writeValue.address = (MUdeviceptr)&ceCtx->graphSignalsDev[signalSlot];
          signalOps[1].writeValue.value64 = 0;
          signalOps[1].writeValue.flags = MU_STREAM_WRITE_VALUE_DEFAULT;
          MUCHECKGOTO(muStreamBatchMemOp(stream, 2, signalOps, 0), ret, fail);
          void* peerAck = nullptr;
          const size_t ackOffset = mcclRmaSignalOffset(lsaSize, task->signalIdxs[i], lsaSelf);
          MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceCtx->signalsWin,
                                              ceCtx->graphAckOffset + ackOffset,
                                              peerLsaRank, &peerAck), ret, fail);
          MUSACHECKGOTO(musaMemcpyAsync(peerAck, ceCtx->signalConstOneDev,
                                        sizeof(uint64_t), musaMemcpyDeviceToDevice, stream), ret, fail);
        }
      }
    }
  }
  mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, task);
exit:
  free(batchParams);
  return ret;
fail:
  if (task) mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, task);
  goto exit;
}
