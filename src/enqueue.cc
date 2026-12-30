/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "enqueue.h"
#include "argcheck.h"
#include "coll_net.h"
#include "collconfig.h"
#include "gdrwrap.h"
#include "bootstrap.h"
#include "channel.h"
#include "musawrap.h"
#include "profiler.h"
#include "transport.h"
#include "register_inline.h"
#include "ce_coll.h"
#include "mttx.h"
#include "scheduler.h"
#include "rma/rma.h"
#include "usdt.h"
#include "auto_tuning.h"

#include <cstring> // std::memcpy
#include <cinttypes> // PRIx64
#include <cassert>

MCCL_PARAM(L1SharedMemoryCarveout, "L1_SHARED_MEMORY_CARVEOUT", 0);
int64_t mcclParamMinCTAs();
int64_t mcclParamMaxCTAs();
int64_t mcclParamMtlsChannels();
int64_t mcclParamCGAClusterSize();
int64_t mcclParamCtaPolicy();

// Returns maximum kernel stack size of all MUSA kernels
mcclResult_t mcclInitKernelsForDevice(int musaArch, int maxSharedMem, size_t* maxStackSize) {
  mcclResult_t result = mcclSuccess;

  if (maxStackSize) *maxStackSize = 0;
  int carveout = mcclParamL1SharedMemoryCarveout();
  int mcclMaxSharedMem = mcclShmemDynamicSize(musaArch);

  int driverVersion;
  MCCLCHECK(mcclMusaDriverVersion(&driverVersion));

  for (int sym=0; sym <= 1; sym++) {
    int kcount = sym==0 ? mcclDevKernelCount : mcclSymkKernelCount;
    void** kptrs = sym==0 ? mcclDevKernelList : mcclSymkKernelList;
    int* krequires = sym==0 ? mcclDevKernelRequirements : mcclSymkKernelRequirements;
    for (int k=0; k < kcount; k++) {
      if (kptrs[k] != nullptr && driverVersion < krequires[k]) {
        INFO(MCCL_INIT, "Skipping %skernel %d which requires driver %d",
             sym ? "symmetric " : "", k, krequires[k]);
        kptrs[k] = nullptr;
      }
      void* fn = kptrs[k];
      musaFuncAttributes attr = {0};
      if (fn == nullptr) continue;

      musaError_t errcode = musaFuncGetAttributes(&attr, fn);
      if (errcode != musaSuccess) {
		  musaGetLastError(); // Drain error code
		  continue; // Silently ignore failures
	  }
      if (maxStackSize) {
        if (attr.localSizeBytes > *maxStackSize) *maxStackSize = attr.localSizeBytes;
      }
      if (carveout) {
        MUSACHECKGOTO(musaFuncSetAttribute(fn,
          musaFuncAttributePreferredSharedMemoryCarveout, carveout),
          result, ignore1);
      ignore1:;
      }
      if (mcclMaxSharedMem != 0) {
        int sharedMemSize = mcclMaxSharedMem;
        if (sharedMemSize > (maxSharedMem-attr.sharedSizeBytes)) {
          MCCL_ERROR_EVENT(MCCL_DOMAIN_MUSA_RUNTIME,
                           "kernel shared memory limit exceeded arch=%d kernel=%d symmetric=%d requested=%d available=%zu",
                           musaArch, k, sym, sharedMemSize, maxSharedMem-attr.sharedSizeBytes);
          return mcclSystemError;
        }
        MUSACHECKGOTO(musaFuncSetAttribute(fn,
          musaFuncAttributeMaxDynamicSharedMemorySize, sharedMemSize),
          result, next_kernel);
      }
    next_kernel:;
    }
  }
  return result;
}

////////////////////////////////////////////////////////////////////////////////
// Data movement metrics.

static inline int mcclFuncTrafficPerByte(mcclFunc_t func, int nRanks) {
  switch (func) {
  case mcclFuncAllReduce: return 2;
  case mcclFuncAllGather: return nRanks;
  case mcclFuncReduceScatter: return nRanks;
  default: return 1;
  }
}

/*****************************************************************************/
/*       Launch system : synchronization and MUSA kernel launch              */
/*****************************************************************************/

static mcclResult_t addProxyOpIfNeeded(struct mcclComm* comm, struct mcclKernelPlan* plan, struct mcclProxyOp* op) {
  bool needed = true;
  MCCLCHECK(mcclProxySaveOp(comm, op, &needed));
  if (needed) {
    struct mcclProxyOp* q = mcclMemoryPoolAlloc<struct mcclProxyOp>(&comm->memPool_mcclProxyOp, &comm->memPermanent);
    *q = *op; // C++ struct assignment
    mcclIntruQueueEnqueue(&comm->planner.wipPlan.channels[op->channelId].proxyOpQueue, q);
  }
  return mcclSuccess;
}

static void addWorkBatchToPlan(
    struct mcclComm* comm, struct mcclKernelPlan* plan, int channelId,
    enum mcclDevWorkType workType, int devFuncId, uint32_t workOffset,
    int p2pRound = -1
  ) {
  mcclKernelPlanner::WipPlan::Channel* chan = &comm->planner.wipPlan.channels[channelId];
  size_t workSize = mcclDevWorkSize(workType);
  // Conditions causing us to create a new blank batch.
  bool newBatch = (chan->workBatchQueue.tail == nullptr);
  struct mcclDevWorkBatch* batch = nullptr;
  if (!newBatch) {
    batch = &chan->workBatchQueue.tail->batch;
    // All of the conditions that prevent us from appending to current batch.
    newBatch |= batch->workType != (uint8_t)workType;
    newBatch |= batch->funcId != devFuncId;
    // The following ensure the device can handle a batch this large. They have to
    // account for all extension batches being fused together which is why
    // wipBatch.workBytes and wipBatch.nP2ps aren't reset to 0 for a new extension
    // batch further down.
    newBatch |= MCCL_MAX_DEV_WORK_BATCH_BYTES < chan->wipBatch.workBytes + workSize;
    if (workType == mcclDevWorkTypeP2p) {
      // We only allow MCCL_MAX_DEV_WORK_P2P_PER_BATCH ops per batch.
      newBatch |= chan->wipBatch.nP2ps == MCCL_MAX_DEV_WORK_P2P_PER_BATCH;
      for (int i = 0; i < chan->wipBatch.nP2ps; i++) {
        // Do not allow the same round twice in the same batch.
        newBatch |= p2pRound == chan->wipBatch.p2pRounds[i];
        // Make sure we only aggregate p2p operations within the same p2p round epoch (one epoch is MCCL_MAX_DEV_WORK_P2P_PER_BATCH ops).
        // This enforces uniform batching accross ranks in the communicator and prevents hangs.
        newBatch |= (p2pRound / MCCL_MAX_DEV_WORK_P2P_PER_BATCH) != (chan->wipBatch.p2pRounds[i] / MCCL_MAX_DEV_WORK_P2P_PER_BATCH);
      }
    }
  }
  // Conditions causing us to create an extension batch (prev->nextExtends=1)
  uint32_t offset = newBatch ? 0 : (workOffset - batch->offsetBase);
  bool extendBatch = 63*workSize < offset;
  extendBatch |= 0 != offset%workSize;
  if (newBatch || extendBatch) {
    if (!newBatch) batch->nextExtends = extendBatch; // Extending the previous batch.
    struct mcclWorkBatchList* batchNode = mcclMemoryStackAlloc<mcclWorkBatchList>(&comm->memScoped);
    // Coverity thinks that mcclIntruQueueEnqueue will access chan->workBatchQueue->tail, which might
    // be NULL.  But that code is guarded by chan->workBatchQueue->head not being NULL, in which
    // case tail won't be NULL either.
    // coverity[var_deref_model:FALSE]
    mcclIntruQueueEnqueue(&chan->workBatchQueue, batchNode);
    batch = &batchNode->batch;
    batch->nextExtends = 0;
    batch->workType = (uint32_t)workType;
    batch->funcId = devFuncId;
    batch->offsetBase = workOffset;
    batch->offsetBitset = 0;
    offset = 0;
    if (newBatch) {
      // Since extension batches are fused together on the device, and these values
      // account for constraints on the fused batch, we only reset the values on
      // a new batch
      chan->wipBatch.workBytes = 0;
      chan->wipBatch.nP2ps = 0;
      // We don't count extension batches since this is used to derive a proxyOpCount,
      // and we wan't all ops which are fused together to have the same value.
      chan->nWorkBatchesP2p += (workType == mcclDevWorkTypeP2p ? 1 : 0);
    }
    plan->nWorkBatches += 1;
  }
  batch->offsetBitset |= 1ull<<(offset/workSize);
  chan->wipBatch.workBytes += workSize;
  if (workType == mcclDevWorkTypeP2p) {
    // We need to ensure that a single batch doesn't have multiple p2p's
    // of the same round since they would use the same connections.
    chan->wipBatch.p2pRounds[chan->wipBatch.nP2ps++] = p2pRound;
  }
}

static void finishPlan(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  mcclKernelPlanner::WipPlan::Channel* wipChannels = comm->planner.wipPlan.channels;
  size_t workBytes = plan->workBytes;
  size_t batchBytes = plan->nWorkBatches*sizeof(struct mcclDevWorkBatch);

  if (plan->isSymColl) return;
  plan->threadPerBlock = std::max(plan->threadPerBlock, MCCL_MIN_NTHREADS);

  // If we can fit everything into the kernel args we do so.
  if (sizeof(mcclDevKernelArgs) + batchBytes + workBytes <= comm->workArgsBytes) {
    plan->workStorageType = mcclDevWorkStorageTypeArgs;
  }
  plan->kernelArgsSize = sizeof(struct mcclDevKernelArgs) + batchBytes;
  plan->kernelArgsSize += (plan->workStorageType == mcclDevWorkStorageTypeArgs) ? workBytes : 0;
  plan->kernelArgsSize = alignUp(plan->kernelArgsSize, 16);
  plan->kernelArgs = (struct mcclDevKernelArgs*)mcclMemoryStackAlloc(&comm->memScoped, plan->kernelArgsSize, /*align=*/16);
  plan->kernelArgs->comm = comm->devComm;
  plan->kernelArgs->channelMask = plan->channelMask;
  plan->kernelArgs->workStorageType = plan->workStorageType;

  // Put batches into the kernel arguments. The first batch for each channel
  // must be located at batchZero[blockIdx.x]. To achieve this we round robin
  // over the channels in ascending order until they're exhausted.
  uint64_t hasBatchMask = plan->channelMask;
  struct mcclDevWorkBatch* batchPrev[MAXCHANNELS] = {}; // {0...}
  struct mcclDevWorkBatch* batchZero = (struct mcclDevWorkBatch*)(plan->kernelArgs+1);
  int batchIx = 0;
  while (hasBatchMask != 0) {
    uint64_t tmpMask = hasBatchMask; // channels with a batch for this round.
    do {
      int c = popFirstOneBit(&tmpMask);
      if (!mcclIntruQueueEmpty(&wipChannels[c].workBatchQueue)) {
        struct mcclWorkBatchList* batchNode = mcclIntruQueueDequeue(&wipChannels[c].workBatchQueue);
        if (batchPrev[c] != nullptr) {
          batchPrev[c]->nextJump = int(&batchZero[batchIx] - batchPrev[c]);
        }
        batchPrev[c] = &batchZero[batchIx];
        batchZero[batchIx++] = batchNode->batch;
      }
      if (mcclIntruQueueEmpty(&wipChannels[c].workBatchQueue)) {
        hasBatchMask ^= 1ull<<c;
      }
    } while (tmpMask != 0);
  }

  // Merge-sort per-channel proxy-op lists by opCount when merging them into plan->proxyOpQueue
  // Phase 1: scan first op of each channel, store opCount in headIds[c].
  uint64_t headIds[MAXCHANNELS];
  int nHeads = 0;
  int channelUbound = 0;
  for (int c=0; c < MAXCHANNELS; c++) {
    struct mcclProxyOp* op = mcclIntruQueueHead(&wipChannels[c].proxyOpQueue);
    headIds[c] = op ? op->opCount : uint64_t(-1);
    if (op) nHeads += 1;
    if (op) plan->hasProxyOps = true;
    if (op) channelUbound = c+1;
  }
  // Phase 2: Dequeue from planner->channels[c], enqueue in merged order to plan
  while (nHeads != 0) {
    int c = -1;
    uint64_t minId = uint64_t(-1);
    // Find channel with least proxy-op id. We store the heads[c]->opCount in
    // headIds[c] to remove indirect loads from this loop.
    for (int c1=0; c1 < channelUbound; c1++) {
      uint64_t id = headIds[c1];
      id = (id>>1 | id<<63); // Move tag bit to order collectives before p2p's
      if (id < minId) { c = c1; minId = id; }
    }
    struct mcclProxyOp* op = mcclIntruQueueDequeue(&wipChannels[c].proxyOpQueue);
    struct mcclProxyOp* opNext = mcclIntruQueueHead(&wipChannels[c].proxyOpQueue);
    headIds[c] = opNext ? opNext->opCount : uint64_t(-1);
    nHeads -= opNext ? 0 : 1;
    mcclIntruQueueEnqueue(&plan->proxyOpQueue, op);
  }
}

// FIX-ME (SW-76864): Due to buffer register is not supported during graph capture. We should disable `GRAPH_REGISTER` now.
MCCL_PARAM(GraphRegister, "GRAPH_REGISTER", 0);

static mcclResult_t getCollNetSupport(struct mcclComm* comm, struct mcclTaskColl* task, int* collNetSupport);
static mcclResult_t getAlgoInfo(
  struct mcclComm* comm, struct mcclTaskColl* task,
  int collNetSupport, int mtlsSupport, int numPipeOps, mcclSimInfo_t* simInfo = NULL
);
static mcclResult_t calcCollChunking(
  struct mcclComm* comm, struct mcclTaskColl* task, int nChannels, size_t nBytes,
  /*outputs*/uint32_t* outChunkSize, uint32_t* outDirectFlags, struct mcclProxyOp* proxyOp
);

struct mcclKernelPlanBudget {
  ssize_t inArgsBytes; // Space available within kernel args struct
  ssize_t outArgsBytes; // Space available outside of args struct (fifo or persistent buf)
};

static bool testBudget(
    struct mcclKernelPlanBudget* budget, int nWorkBatches, ssize_t workBytes
  ) {
  ssize_t batchBytes = nWorkBatches*sizeof(struct mcclDevWorkBatch);
  bool ok = false;
  ok |= (batchBytes + workBytes <= budget->inArgsBytes);
  ok |= (batchBytes <= budget->inArgsBytes) && (workBytes <= budget->outArgsBytes);
  return ok;
}

mcclResult_t mcclTasksRegAndEnqueue(struct mcclComm* comm) {
  struct mcclKernelPlanner* planner = &comm->planner;
  struct mcclTaskColl *task;
  task = mcclIntruQueueHead(&planner->collTaskQueue);
  while (task != nullptr) {
    // Build a mcclDevWorkColl[Reg?] struct for each task.
    void* regBufSend[MCCL_MAX_LOCAL_RANKS];
    void* regBufRecv[MCCL_MAX_LOCAL_RANKS];
    bool regNeedConnect = true;
    struct mcclWorkList* workNode = NULL;
    struct mcclDevWorkColl devWork = {};

    if (task->algorithm == MCCL_ALGO_MTLS_TREE || task->algorithm == MCCL_ALGO_MTLS) {
      workNode = mcclIntruQueueDequeue(&planner->tmpCollWorkQueue);
      goto next;
    }
    mcclRegisterCollBuffers(comm, task, regBufSend, regBufRecv, &planner->collCleanupQueue, &regNeedConnect);

    devWork.sendbuff = (void*)task->sendbuff;
    devWork.recvbuff = (void*)task->recvbuff;
    devWork.sendbuffOffset = task->sendbuffOffset;
    devWork.recvbuffOffset = task->recvbuffOffset;
    devWork.sendbuffRmtAddrs = task->sendbuffRmtAddrs;
    devWork.recvbuffRmtAddrs = task->recvbuffRmtAddrs;
    devWork.root = task->root;
    devWork.nWarps = task->nWarps;
    devWork.redOpArg = task->opDev.scalarArg;
    devWork.redOpArgIsPtr = task->opDev.scalarArgIsPtr;
    devWork.oneNode = (comm->nNodes == 1);
    devWork.isOneRPN = comm->isOneRPN;
    devWork.netRegUsed = devWork.regUsed = 0;
    devWork.profilerEnabled = mcclProfilerPluginLoaded() && (task->eActivationMask & mcclProfileKernelCh);
    if (task->regBufType & MCCL_NET_REG_BUFFER)
      devWork.netRegUsed = 1;
    if (task->regBufType & (MCCL_IPC_REG_BUFFER | MCCL_MTLS_REG_BUFFER))
      devWork.regUsed = 1;

    if (task->regBufType & MCCL_MTLS_REG_BUFFER) {
      struct mcclDevWorkCollReg workReg = {};
      workReg.coll = devWork; // C++ struct assignment
      /* MTLS only has one send and recv buffer registered */
      workReg.dnInputs[0] = regBufSend[0];
      workReg.dnOutputs[0] = regBufRecv[0];
      workNode = mcclMemoryStackAllocInlineArray<mcclWorkList, mcclDevWorkCollReg>(&comm->memScoped, 1);
      workNode->workType = mcclDevWorkTypeCollReg;
      workNode->size = sizeof(struct mcclDevWorkCollReg);
      memcpy((void*)(workNode+1), (void*)&workReg, workNode->size);
    } else {
      workNode = mcclMemoryStackAllocInlineArray<mcclWorkList, mcclDevWorkColl>(&comm->memScoped, 1);
      workNode->workType = mcclDevWorkTypeColl;
      workNode->size = sizeof(struct mcclDevWorkColl);
      memcpy((void*)(workNode+1), (void*)&devWork, workNode->size);
    }
next:
    mcclIntruQueueEnqueue(&planner->collWorkQueue, workNode);
    task = task->next;
  }
  assert(mcclIntruQueueEmpty(&planner->tmpCollWorkQueue));
  return mcclSuccess;
}

// Called once per mcclGroup to organize the user submitted tasks in
// comm->planner so that they can be peeled off into plans.
mcclResult_t mcclPrepareTasks(struct mcclComm* comm, bool* algoNeedConnect, bool* needConnect, mcclSimInfo_t* simInfo) {
  struct mcclKernelPlanner* planner = &comm->planner;
  planner->persistent = mcclMusaGraphValid(planner->capturingGraph);

  // Tasks from the sorter come out ordered size descending.
  struct mcclTaskColl* task = mcclTaskCollSorterDequeueAll(&planner->collSorter);
  // Tasks are assembled by (fn,op,ty) size ascending.
  struct mcclTaskColl* tasksByFnOpTy[mcclNumFuncs*mcclNumDevRedOps*mcclNumTypes];
  memset(tasksByFnOpTy, 0, sizeof(tasksByFnOpTy));
  int fnOpTyIndices[mcclNumFuncs*mcclNumDevRedOps*mcclNumTypes];
  int fnOpTyCount = 0;

  // The classifier also rejects required paths on unsupported communicators.
  MCCLCHECK(mcclMakeSymmetricTaskList(comm, task, &planner->collSymTaskQueue, &task));

  // Walk the size sorted tasks, binning them by (fn,op,ty).
  while (task != nullptr) {
    struct mcclTaskColl* next = task->next;
    int index = ((int)task->func*mcclNumDevRedOps + (int)task->opDev.op)*mcclNumTypes + (int)task->datatype;
    // Add to set of (fn,op,ty) indices on first occurrence
    if (tasksByFnOpTy[index] == nullptr) fnOpTyIndices[fnOpTyCount++] = index;
    // Add to LIFO for this (fn,op,ty)
    task->next = tasksByFnOpTy[index];
    tasksByFnOpTy[index] = task;
    // Next task
    task = next;
  }

  // Walk (fn,op,ty) bins, compute algo and proto etc. Then bin them by their
  // scheduling constraints (collnet x mtls).
  struct mcclIntruQueue<struct mcclTaskColl, &mcclTaskColl::next> collBins[2][2] = {};
  for (int cursor=0; cursor < fnOpTyCount; cursor++) {
    struct mcclTaskColl* aggBeg = tasksByFnOpTy[fnOpTyIndices[cursor]];
    int collNetSupport = 0;
    MCCLCHECK(getCollNetSupport(comm, aggBeg, &collNetSupport));
    int mtlsSupport = comm->mtlsSupport && (mcclMtlsSupported(aggBeg->opDev.op, aggBeg->datatype) || aggBeg->func == mcclFuncAllGather);
    // Crudely estimate number of tasks per channel. This is using the wrong number
    // of channels for MTLS algos, but knowing the algo requires having this value,
    // so either be crude our iterate until fixed point, we chose the former.
    const int baseChannels = comm->autoCollChannelTarget > 0 ? comm->collChannels : comm->nChannels;
    int nTasksPerChannel = divUp(comm->planner.nTasksColl, baseChannels);
    do {
      struct mcclTaskColl* aggEnd = aggBeg->next;
      struct mcclTaskColl agg = *aggBeg;
      // We aggregate operations that are within 4X size of each other.
      while (!aggBeg->aggIsolate && aggEnd != nullptr && !aggEnd->aggIsolate &&
             aggEnd->trafficBytes < 4*aggBeg->trafficBytes) {
        agg.count += aggEnd->count;
        agg.trafficBytes += aggEnd->trafficBytes;
        aggEnd = aggEnd->next;
      }

      MCCLCHECK(getAlgoInfo(comm, &agg, collNetSupport, mtlsSupport, nTasksPerChannel, simInfo));
      agg.devFuncId = mcclDevFuncId(agg.func, agg.opDev.op, agg.datatype, agg.algorithm, agg.protocol);

      int isCollnet=0, isMtls=0;
      switch (agg.algorithm) {
      case MCCL_ALGO_MTLS:
      case MCCL_ALGO_MTLS_TREE:
        isMtls = 1;
        isCollnet = agg.algorithm == MCCL_ALGO_MTLS && comm->nNodes > 1;
        break;
      case MCCL_ALGO_COLLNET_CHAIN:
      case MCCL_ALGO_COLLNET_DIRECT:
        isCollnet = 1;
        break;
      }
      // Update the aggregated tasks with the computed values.
      do {
        struct mcclTaskColl* next = aggBeg->next;
        aggBeg->algorithm = agg.algorithm;
        aggBeg->protocol = agg.protocol;
        if (aggBeg->protocol == MCCL_PROTO_LL) aggBeg->trafficBytes *= 4;
        aggBeg->nMaxChannels = agg.nMaxChannels;
        aggBeg->nWarps = agg.nWarps;
        aggBeg->devFuncId = agg.devFuncId;
        aggBeg->isCollnet = isCollnet;
        aggBeg->isMtls = isMtls;
        mcclIntruQueueEnqueue(&collBins[isCollnet][isMtls], aggBeg);
        aggBeg = next;
      } while (aggBeg != aggEnd);
    } while (aggBeg != nullptr);
  }

  // Concatenate `collBins[*][*]` together into final list `planner->collTaskQueue`.
  // Collnet is the outer dimension since that affects how we divide over the
  // channels.
  for (int isCollnet=0; isCollnet <= 1; isCollnet++) {
    for (int isMtls=0; isMtls <= 1; isMtls++) {
      mcclIntruQueueTransfer(&planner->collTaskQueue, &collBins[isCollnet][isMtls]);
    }
  }

  // Walk tasks again to:
  // 1. Possibly register buffers.
  // 2. Build mcclDevWorkColl structs.
  // 3. Bin the work structs according to the number of valid channels they
  //    may be assigned to {collnet, mtls, standard}
  task = mcclIntruQueueHead(&planner->collTaskQueue);
  while (task != nullptr) {
    // Build a mcclDevWorkColl[Reg?] struct for each task.
    void* regBufSend[MCCL_MAX_LOCAL_RANKS];
    void* regBufRecv[MCCL_MAX_LOCAL_RANKS];
    bool regNeedConnect = true;
    mcclRegisterCollMtlsBuffers(comm, task, regBufSend, regBufRecv, &planner->collCleanupQueue, &regNeedConnect);

    if (comm->runtimeConn && comm->initAlgoChannels[task->algorithm] == false) {
      if (task->algorithm == MCCL_ALGO_MTLS_TREE && comm->initAlgoChannels[MCCL_ALGO_MTLS] == false && regNeedConnect == true) {
        comm->initAlgoChannels[MCCL_ALGO_MTLS] = true;
        algoNeedConnect[MCCL_ALGO_MTLS] = true;
      }
      if (task->algorithm != MCCL_ALGO_MTLS || regNeedConnect == true) {
        comm->initAlgoChannels[task->algorithm] = true;
        algoNeedConnect[task->algorithm] = true;
        *needConnect = true;
      }
    }

    if (task->algorithm == MCCL_ALGO_MTLS_TREE || task->algorithm == MCCL_ALGO_MTLS) {
      struct mcclDevWorkColl devWork = {};
      devWork.sendbuff = (void*)task->sendbuff;
      devWork.recvbuff = (void*)task->recvbuff;
      devWork.sendbuffOffset = task->sendbuffOffset;
      devWork.recvbuffOffset = task->recvbuffOffset;
      devWork.sendbuffRmtAddrs = task->sendbuffRmtAddrs;
      devWork.recvbuffRmtAddrs = task->recvbuffRmtAddrs;
      devWork.root = task->root;
      devWork.nWarps = task->nWarps;
      devWork.redOpArg = task->opDev.scalarArg;
      devWork.redOpArgIsPtr = task->opDev.scalarArgIsPtr;
      devWork.oneNode = (comm->nNodes == 1);
      devWork.netRegUsed = devWork.regUsed = 0;
      devWork.profilerEnabled = mcclProfilerPluginLoaded() && (task->eActivationMask & mcclProfileKernelCh);
      if (task->regBufType & MCCL_NET_REG_BUFFER)
        devWork.netRegUsed = 1;
      if (task->regBufType & (MCCL_IPC_REG_BUFFER | MCCL_MTLS_REG_BUFFER))
        devWork.regUsed = 1;

      struct mcclWorkList* workNode;
      if (task->regBufType & MCCL_MTLS_REG_BUFFER) {
        struct mcclDevWorkCollReg workReg = {};
        workReg.coll = devWork; // C++ struct assignment
        /* MTLS only has one send and recv buffer registered */
        workReg.dnInputs[0] = regBufSend[0];
        workReg.dnOutputs[0] = regBufRecv[0];
        workNode = mcclMemoryStackAllocInlineArray<mcclWorkList, mcclDevWorkCollReg>(&comm->memScoped, 1);
        workNode->workType = mcclDevWorkTypeCollReg;
        workNode->size = sizeof(struct mcclDevWorkCollReg);
        memcpy((void*)(workNode + 1), (void*)&workReg, workNode->size);
      } else {
        workNode = mcclMemoryStackAllocInlineArray<mcclWorkList, mcclDevWorkColl>(&comm->memScoped, 1);
        workNode->workType = mcclDevWorkTypeColl;
        workNode->size = sizeof(struct mcclDevWorkColl);
        memcpy((void*)(workNode + 1), (void*)&devWork, workNode->size);
      }

      mcclIntruQueueEnqueue(&planner->tmpCollWorkQueue, workNode);
    }
    task = task->next;
  }

  return mcclSuccess;
}

static mcclResult_t addProfilerProxyOpIfNeeded(struct mcclComm* comm, struct mcclKernelPlan* plan, struct mcclProxyOp* op) {
  int tmp = op->pattern;
  op->pattern = mcclPatternProfiler;
  mcclResult_t ret = addProxyOpIfNeeded(comm, plan, op);
  op->pattern = tmp;
  return ret;
}

static mcclResult_t scheduleCollTasksToPlan(
    struct mcclComm* comm, struct mcclKernelPlan* plan, struct mcclKernelPlanBudget* budget
  ) {
  struct mcclKernelPlanner* planner = &comm->planner;
  // Estimate number of tasks that will fit in this plan.
  int nPlanColls = 0;
  size_t trafficBytes[2*2] = {0, 0, 0, 0}; // [collnet][mtls]
  int nChannels[2*2] = {0, 0, 0, 0}; // [collnet][mtls]
  const int baseChannels = comm->autoCollChannelTarget > 0 ? comm->collChannels : comm->nChannels;
  int nMaxChannels[2*2] = {baseChannels, comm->mtlsChannels, // [collnet][mtls]
                                 baseChannels, std::min(baseChannels, comm->mtlsChannels)};
  auto* firstTask = mcclIntruQueueHead(&planner->collTaskQueue);
  // A configured collective gets its own plan, so its channel cap cannot spill
  // into another call in this group (or be exceeded by aggregate scheduling).
  if (firstTask && firstTask->aggIsolate) {
    for (int k = 0; k < 4; ++k) {
      if (comm->autoCollChannelTarget > 0 && k % 2 == 0) nMaxChannels[k] = comm->nChannels;
      nMaxChannels[k] = std::min(nMaxChannels[k], int(firstTask->nMaxChannels));
    }
  }
  constexpr size_t MinTrafficPerChannel = 16 << 10; // 16K traffic as minimal
  do {
    size_t workBytes = 0;
    struct mcclTaskColl* task = mcclIntruQueueHead(&planner->collTaskQueue);
    struct mcclWorkList* workNode = mcclIntruQueueHead(&planner->collWorkQueue);
    while (task != nullptr) {
      if (nPlanColls && (firstTask->aggIsolate || task->aggIsolate)) break;
      if (planner->funcId == -1) planner->funcId = task->devFuncId;
      int nBatches = divUp(nPlanColls, 4); // Rough guess: 4 colls per batch.
      if (task->devFuncId != planner->funcId) goto plan_full;
      if (!testBudget(budget, nBatches, workBytes + workNode->size)) goto plan_full;

      nPlanColls += 1;
      workBytes += workNode->size;
      int kind = 2*task->isCollnet + task->isMtls;
      if (comm->autoCollChannelTarget > 0 && !task->isMtls && !firstTask->aggIsolate)
        nMaxChannels[kind] = std::min(comm->nChannels, std::max(nMaxChannels[kind], int(task->nMaxChannels)));
      trafficBytes[kind] += std::max(MinTrafficPerChannel, task->trafficBytes);
      nChannels[kind] += task->nMaxChannels;
      nChannels[kind] = std::min(nChannels[kind], nMaxChannels[kind]);
      task = task->next;
      workNode = workNode->next;
    }
  plan_full:;
  } while (0);

  int kindPrev = -1;
  size_t trafficPerChannel = 0;
  int channelId = 0;
  size_t currentTraffic = 0;
  while (nPlanColls!=0 && !mcclIntruQueueEmpty(&planner->collTaskQueue)) {
    struct mcclTaskColl* task = mcclIntruQueueHead(&planner->collTaskQueue);
    struct mcclWorkList* workNode = mcclIntruQueueHead(&planner->collWorkQueue);
    struct mcclDevWorkColl* devWork = (struct mcclDevWorkColl*)(workNode+1);
    plan->cgaClusterSize = task->collConfig.cgaClusterSize;
    if (task->collConfig.launchCompletionEvent)
      plan->launchCompletionEvent = task->collConfig.launchCompletionEvent;
    size_t elementSize = mcclTypeSize(task->datatype);

    int kind = 2*task->isCollnet + task->isMtls;
    if (kind != kindPrev) {
      trafficPerChannel = std::max<size_t>(MinTrafficPerChannel, trafficBytes[kind]/nChannels[kind]);
      kindPrev = kind;
      channelId = 0;
      currentTraffic = 0;
    }

    // A plan programs work batches under a single planner->funcId. If we mix
    // tasks with a different devFuncId here, the CollNet and non-CollNet paths
    // can diverge on when they stop planning. Check before branching so both
    // paths handle the mismatch consistently and defer the task to a later plan.
    // TODO: support mixed devFuncId tasks in one plan instead of bailing out.
    if (task->devFuncId != planner->funcId) {
      return mcclSuccess;
    }

    if (task->isCollnet) {
      int nChannels = task->nMaxChannels;
      // Ensure room for worst case of one new batch per channel
      if (!testBudget(budget, plan->nWorkBatches + nChannels, plan->workBytes + workNode->size)) {
        return mcclSuccess;
      }

      size_t globalBytesPerElement = elementSize*mcclFuncMaxSendRecvCount(task->func, comm->nRanks, 1);
      struct mcclProxyOp proxyOp;
      uint32_t chunkSize, directFlags=0;
      MCCLCHECK(calcCollChunking(comm, task, nChannels, globalBytesPerElement*task->count, &chunkSize, &directFlags, &proxyOp));
      devWork->channelLo = 0;
      devWork->channelHi = nChannels-1;
      devWork->collnet.count = task->count;
      devWork->collnet.chunkCount = chunkSize/mcclTypeSize(task->datatype);
      devWork->direct = directFlags;

      uint64_t proxyOpId = uint64_t(plan->collOpCount++)<<1 | 0;
      for (int c=devWork->channelLo; c <= (int)devWork->channelHi; c++) {
        proxyOp.channelId = c;
        proxyOp.opCount = proxyOpId;
        proxyOp.task.coll = task;
        proxyOp.rank = comm->rank;
        proxyOp.eActivationMask = task->eActivationMask;
        proxyOp.incWorkCounter = true;
        addWorkBatchToPlan(comm, plan, c, workNode->workType, task->devFuncId, plan->workBytes);
        // Set pattern to profiler to add a proxy profiler for kernel events
        MCCLCHECK(addProxyOpIfNeeded(comm, plan, &proxyOp));
        MCCLCHECK(addProfilerProxyOpIfNeeded(comm, plan, &proxyOp));
      }
    } else { // not task->isCollnet
      int trafficPerByte = mcclFuncTrafficPerByte(task->func, comm->nRanks);
      if (task->protocol == MCCL_PROTO_LL) trafficPerByte *= 4;
      size_t cellSize = divUp(divUp(MinTrafficPerChannel, (size_t)trafficPerByte), 16) * 16;
      int elementsPerCell = cellSize/elementSize;
      size_t cells = divUp(task->count*elementSize, cellSize);
      size_t trafficPerElement = elementSize*trafficPerByte;
      size_t trafficPerCell = cellSize*trafficPerByte;
      size_t cellsPerChannel = std::min(cells, divUp(trafficPerChannel, trafficPerCell));
      size_t cellsLo;
      if (channelId+1 == nMaxChannels[kind]) { // On last channel everything goes to "lo"
        cellsLo = cells;
      } else {
        cellsLo = std::min(cells, divUp((trafficPerChannel-currentTraffic),trafficPerCell));
      }
      int nMidChannels = (cells-cellsLo)/cellsPerChannel;
      size_t cellsHi = (cells-cellsLo)%cellsPerChannel;
      int nChannels = (cellsLo!=0 ? 1 : 0) + nMidChannels + (cellsHi!=0 ? 1 : 0);
      if (nMaxChannels[kind] < channelId + nChannels) { // Overflowed available channels
        nMidChannels = nMaxChannels[kind] - channelId - 2;
        cellsPerChannel = (cells-cellsLo)/(nMidChannels+1);
        cellsHi = cellsPerChannel + (cells-cellsLo)%(nMidChannels+1);
      }
      if (cellsHi == 0 && nMidChannels != 0) {
        cellsHi = cellsPerChannel;
        nMidChannels -= 1;
      }
      if (cellsLo == 0) { // Least channel skipped. Make the next channel the new least.
        channelId += 1;
        if (nMidChannels == 0) { cellsLo = cellsHi; cellsHi = 0; }
        else { cellsLo = cellsPerChannel; nMidChannels -= 1; }
      }
      size_t countMid = nMidChannels!=0 ? cellsPerChannel*elementsPerCell : 0;
      size_t countLo = cellsLo*elementsPerCell;
      size_t countHi = cellsHi*elementsPerCell;
      (countHi != 0 ? countHi : countLo) -= cells*elementsPerCell - task->count;

      nChannels = (countLo!=0 ? 1 : 0) + nMidChannels + (cellsHi!=0 ? 1 : 0);

      // Update number of channels propagated to the profiler
      task->nChannels = (uint8_t)nChannels;

      // Ensure room for worst case of one new batch per channel
      if (!testBudget(budget, plan->nWorkBatches + nChannels, plan->workBytes + workNode->size)) {
        return mcclSuccess;
      }

      devWork->channelLo = channelId;
      devWork->channelHi = channelId + nChannels-1;
      devWork->cbd.countLo = countLo;
      devWork->cbd.countMid = countMid;
      devWork->cbd.countHi = countHi;

      // calcCollChunking() uses global bytes instead of traffic which differs
      // in that allreduce isn't multiplied by 2.
      size_t globalBytesPerElement = elementSize*mcclFuncMaxSendRecvCount(task->func, comm->nRanks, 1);
      struct mcclProxyOp proxyOpLo, proxyOpMid, proxyOpHi;

      uint32_t chunkSize, directFlags=0;
      size_t grainSize = mcclProtoGrainSize(task->protocol);
      if (countLo != 0) {
        MCCLCHECK(calcCollChunking(comm, task, /*nChannels=*/1, globalBytesPerElement*countLo, &chunkSize, &directFlags, &proxyOpLo));
        devWork->cbd.chunkGrainsLo = chunkSize/grainSize;
      }
      if (countHi != 0) {
        MCCLCHECK(calcCollChunking(comm, task, /*nChannels=*/1, globalBytesPerElement*countHi, &chunkSize, &directFlags, &proxyOpHi));
        devWork->cbd.chunkGrainsHi = chunkSize/grainSize;
      }
      if (nMidChannels != 0) {
        MCCLCHECK(calcCollChunking(comm, task, /*nChannels=*/1, globalBytesPerElement*countMid, &chunkSize, &directFlags, &proxyOpMid));
        devWork->cbd.chunkGrainsMid = chunkSize/grainSize;
      }
      devWork->direct = directFlags;

      // Update the current channel and vacant traffic budget.
      if (countHi != 0) {
        channelId += nChannels-1;
        currentTraffic = cellsHi*elementsPerCell*trafficPerElement;
      } else if (nMidChannels != 0) {
        channelId += nChannels;
        currentTraffic = 0;
      } else {
        currentTraffic += cellsLo*elementsPerCell*trafficPerElement;
      }

      if (currentTraffic >= trafficPerChannel && channelId+1 != nMaxChannels[kind]) {
        channelId += 1;
        currentTraffic = 0;
      }

      uint64_t proxyOpId = uint64_t(plan->collOpCount++)<<1 | 0;
      for (int c=devWork->channelLo; c <= (int)devWork->channelHi; c++) {
        struct mcclProxyOp* proxyOp;
        if (c == (int)devWork->channelLo) {
          proxyOp = &proxyOpLo;
          proxyOp->loopOffset = 0;
          proxyOp->channelSize = countLo * elementSize;
        } else if (c == (int)devWork->channelHi) {
          proxyOp = &proxyOpHi;
          proxyOp->loopOffset = (countLo + nMidChannels * countMid) * elementSize;
          proxyOp->channelSize = countHi * elementSize;
        } else {
          proxyOp = &proxyOpMid;
          proxyOp->loopOffset = (countLo + (c - devWork->channelLo - 1) * countMid) * elementSize;
          proxyOp->channelSize = countMid * elementSize;
        }
        proxyOp->channelId = c;
        proxyOp->opCount = proxyOpId;
        proxyOp->task.coll = task;
        proxyOp->rank = comm->rank;
        proxyOp->ringAlgo = NULL;
        if (proxyOp->reg && task->algorithm == MCCL_ALGO_RING && (task->recvNetHandles[c] || task->sendNetHandles[c])) {
          if (task->func == mcclFuncAllGather) {
            proxyOp->ringAlgo = new RingAGAlgorithm(task->sendbuff, task->recvbuff, comm->nRanks, comm->channels[c].ring.userRanks, proxyOp->chunkSteps, proxyOp->sliceSteps, proxyOp->chunkSize, proxyOp->sliceSize, proxyOp->loopOffset, proxyOp->channelSize, elementSize, task->count * elementSize, task->sendNetHandles[c], task->recvNetHandles[c], task->srecvNetHandles[c]);
          } else if (task->func == mcclFuncAllReduce) {
            proxyOp->ringAlgo = new RingARAlgorithm(task->sendbuff, task->recvbuff, comm->nRanks, comm->channels[c].ring.index, proxyOp->chunkSteps, proxyOp->sliceSteps, proxyOp->chunkSize, proxyOp->sliceSize, proxyOp->loopOffset, proxyOp->channelSize, elementSize, task->sendNetHandles[c], task->recvNetHandles[c], task->srecvNetHandles[c]);
          } else if (task->func == mcclFuncBroadcast) {
            proxyOp->ringAlgo = new RingBCAlgorithm(task->sendbuff, task->recvbuff, comm->rank, task->root, comm->nRanks, comm->channels[c].ring.userRanks, proxyOp->chunkSteps, proxyOp->sliceSteps, proxyOp->chunkSize, proxyOp->sliceSize, proxyOp->loopOffset, proxyOp->channelSize, task->sendNetHandles[c], task->recvNetHandles[c], task->srecvNetHandles[c]);
          }
          if (proxyOp->ringAlgo == nullptr) {
            WARN("Registered collective proxy op has no ring address algorithm (func %d)", task->func);
            return mcclInternalError;
          }
          proxyOp->ringAlgo->incRefCount();
          proxyOp->regAddrMode = mcclProxyRegAddrRing;
        }
        proxyOp->eActivationMask = task->eActivationMask;
        proxyOp->incWorkCounter = true;
        proxyOp->nChannels = nChannels;
        addWorkBatchToPlan(comm, plan, c, workNode->workType, task->devFuncId, plan->workBytes);
        // Coverity reports "proxyOp->connection" as being possibly uninitialized.  It's hard to
        // determine if that's actually true but it's also not clear if that would be an issue.
        // coverity[uninit_use_in_call:FALSE]
        MCCLCHECK(addProxyOpIfNeeded(comm, plan, proxyOp));
        MCCLCHECK(addProfilerProxyOpIfNeeded(comm, plan, proxyOp));
      }
    }

    plan->channelMask |= (2ull<<devWork->channelHi) - (1ull<<devWork->channelLo);
    if (task->collConfig.size)
      INFO(MCCL_TUNING, "CollConfig scheduled %s channels=%u range=%u..%u cga=%d",
           mcclFuncToString(task->func), unsigned(devWork->channelHi-devWork->channelLo+1),
           unsigned(devWork->channelLo), unsigned(devWork->channelHi), plan->cgaClusterSize);
    plan->threadPerBlock = std::max(plan->threadPerBlock, task->nWarps*WARP_SIZE);
    if (!plan->kernelSpecialized) {
      plan->kernelFn = mcclDevKernelForFunc[task->devFuncId];
      plan->kernelSpecialized = mcclDevKernelForFuncIsSpecialized[task->devFuncId];
    }
    // Profiler
    plan->groupApiEventHandle = task->groupApiEventHandle;

    if (comm->rank == 0) {
      INFO(MCCL_TUNING, "%s: %ld Bytes -> Algo %s proto %s channel{Lo..Hi}={%d..%d}",
        mcclFuncToString(task->func), task->count * mcclTypeSize(task->datatype), mcclAlgoToString(task->algorithm),
        mcclProtoToString(task->protocol), devWork->channelLo, devWork->channelHi);

      if (task->isCollnet) {
        TRACE(MCCL_COLL, "Collective %s(%s, %s, %s, %s) count=%ld devFuncId=%d channel{Lo..Hi}={%d..%d} count=%ld chunkCount=%d",
          mcclFuncToString(task->func), mcclDevRedOpToString(task->opDev.op),
          mcclDatatypeToString(task->datatype), mcclAlgoToString(task->algorithm),
          mcclProtoToString(task->protocol),
          (long)task->count, task->devFuncId, devWork->channelLo, devWork->channelHi,
          (long)devWork->collnet.count, devWork->collnet.chunkCount);
      } else {
        TRACE(MCCL_COLL, "Collective %s(%s, %s, %s, %s) count=%ld devFuncId=%d channel{Lo..Hi}={%d..%d} count{Lo,Mid,Hi}={%ld,%ld,%ld} chunkBytes{Lo,Mid,Hi}={%d,%d,%d}",
          mcclFuncToString(task->func), mcclDevRedOpToString(task->opDev.op),
          mcclDatatypeToString(task->datatype), mcclAlgoToString(task->algorithm),
          mcclProtoToString(task->protocol),
          (long)task->count, task->devFuncId, devWork->channelLo, devWork->channelHi,
          (long)devWork->cbd.countLo, (long)devWork->cbd.countMid, (long)devWork->cbd.countHi,
          int(devWork->cbd.chunkGrainsLo*mcclProtoGrainSize(task->protocol)),
          int(devWork->cbd.chunkGrainsMid*mcclProtoGrainSize(task->protocol)),
          int(devWork->cbd.chunkGrainsHi*mcclProtoGrainSize(task->protocol)));
      }
    }

    for (int i=0; i < task->nCleanupQueueElts; i++) {
      mcclIntruQueueEnqueue(&plan->cleanupQueue, mcclIntruQueueDequeue(&planner->collCleanupQueue));
    }
    mcclIntruQueueDequeue(&planner->collTaskQueue);
    mcclIntruQueueDequeue(&planner->collWorkQueue);
    nPlanColls -= 1;
    planner->nTasksColl -= 1;
    mcclIntruQueueEnqueue(&plan->collTaskQueue, task);
    mcclIntruQueueEnqueue(&plan->workQueue, workNode);
    plan->workBytes += workNode->size;
  }
  return mcclSuccess;
}

MCCL_PARAM(P2pLLThreshold, "P2P_LL_THRESHOLD", 2048);
MCCL_PARAM(ChunkSize, "CHUNK_SIZE", 0);

static bool isMp31LocalP2p20MiB(const mcclComm* comm) {
  return comm->nNodes == 1 && comm->nRanks == 8 &&
      (comm->intraRanks == comm->nRanks || (!comm->directMode && comm->isAllDirectP2p)) &&
      comm->sharedRes->owner == comm && comm->minCompCap == 31 && comm->maxCompCap == 31 &&
      comm->isAllMtlink && comm->buffSizes[MCCL_PROTO_SIMPLE] == (20 << 20) &&
      comm->p2pChunkSize == (20 << 20) / MCCL_STEPS;
}

// Dense mcclAlltoAll workloads choose a per-peer split count from the
// communicator topology by default. Do not apply this to grouped mcclSend/
// mcclRecv: those queues are rank-local and can diverge across ranks, so
// changing the split count independently can leave peers waiting on slices the
// other side never posts.

// Tuned dense-AllToAll policy. Defaults are validated on mp32 8-rank MTLink;
// the environment overrides remain available for A/B and platform bring-up.
MCCL_PARAM(P2pAlltoallPeerThreshold, "P2P_ALLTOALL_PEER_THRESHOLD", 2 << 20);
MCCL_PARAM(P2pAlltoallMidPeerThreshold, "P2P_ALLTOALL_MID_PEER_THRESHOLD", 4 << 20);
MCCL_PARAM(P2pAlltoallSmallChannels, "P2P_ALLTOALL_SMALL_CHANNELS", 4);
MCCL_PARAM(P2pAlltoallLargeChannels, "P2P_ALLTOALL_LARGE_CHANNELS", 4);
MCCL_PARAM(P2pAlltoallSendPercent, "P2P_ALLTOALL_SEND_PERCENT", 45);
MCCL_PARAM(P2pAlltoallSendPercentSmall, "P2P_ALLTOALL_SEND_PERCENT_SMALL", 55);
MCCL_PARAM(P2pAlltoallSendPercentMid, "P2P_ALLTOALL_SEND_PERCENT_MID", 50);
MCCL_PARAM(P2pAlltoallSendPercentSmallMaxPeer, "P2P_ALLTOALL_SEND_PERCENT_SMALL_MAX_PEER", 8 << 20);
MCCL_PARAM(P2pAlltoallSendPercentMidMaxPeer, "P2P_ALLTOALL_SEND_PERCENT_MID_MAX_PEER", 32 << 20);
MCCL_PARAM(P2pAlltoallAdaptiveChunk, "P2P_ALLTOALL_ADAPTIVE_CHUNK", 1);

// Defined below with the other dense-P2P helpers; addP2pToPlan uses the same
// guard so tuned work fields are only emitted for the validated platform.
static bool isMp32LocalP2p(struct mcclComm* comm);

// Put p2p op in plan assuming there is sizeof(mcclDevWorkBatch) in batch budget
// and sizeof(mcclDevWorkP2p) in work budget. "sendRank" and "recvRank" must
// match the corresponding values for this round of the p2p schedule (no -1's).
// No-op's are encoded with a -1 size.
static mcclResult_t addP2pToPlan(
    struct mcclComm* comm, struct mcclKernelPlan* plan,
    int nChannelsMin, int nChannelsMax, int p2pRound,
    int sendRank, void* sendAddr, ssize_t sendBytes,
    int recvRank, void* recvAddr, ssize_t recvBytes,
    const int planTotalTasks[], struct mcclTaskP2p** p2pTasks,
    bool scatterFanout
  ) {
  mcclResult_t ret = mcclSuccess;
  constexpr int connIndex = 1;
  bool selfSend = (sendRank == comm->rank);
  // recv: dir=0, send: dir=1
  void* addrs[2] = {recvAddr, sendAddr};
  ssize_t bytes[2] = {recvBytes, sendBytes};
  bool protoLL[2] = {!selfSend, !selfSend};
  bool network[2] = {false, false};
  bool netShared[2] = {false, false};
  bool proxySameProcess[2] = {true, true};
  void** handles[2] = {NULL, NULL};
  uint8_t base = mcclP2pChannelBaseForRound(comm, p2pRound);
  struct mcclProxyOp proxyOps[2] = {};
  int nProxyOps = selfSend ? 0 : 2;
  // A P2P round carries one peer direction, so use that peer's byte count for
  // step/warp selection rather than the whole collective size.
  size_t p2pPeerBytes = sendBytes > recvBytes ? sendBytes : recvBytes;
  bool p2pAlltoall = (p2pTasks[0] != nullptr && p2pTasks[0]->collAPI == mcclFuncAlltoAll) ||
                     (p2pTasks[1] != nullptr && p2pTasks[1]->collAPI == mcclFuncAlltoAll);
  if (!selfSend) {
    for (int part=0; part < nChannelsMax; part++) {
      int channelId = mcclP2pChannelForPart(comm->p2pnChannels, base, part);
      struct mcclChannelPeer** channelPeers = comm->channels[channelId].peers;
      for (int dir=0; dir <= 1; dir++) {
        int peerRank = dir ? sendRank : recvRank;
        struct mcclConnector* conn = dir ? &channelPeers[peerRank]->send[connIndex]
                                         : &channelPeers[peerRank]->recv[connIndex];
        protoLL[dir] &= conn->conn.buffs[MCCL_PROTO_LL] != nullptr;
        network[dir] |= conn->transportComm == (dir ? &netTransport.send : &netTransport.recv);
        // Use the state cached on the selected connector. The environment
        // variable may change after this connection was created.
        netShared[dir] |= network[dir] && conn->conn.shared;
        proxySameProcess[dir] &= conn->proxyConn.sameProcess;
      }
    }
  }

  ssize_t thresholdLL = nChannelsMax*mcclParamP2pLLThreshold();
  ssize_t paramChunkSize = mcclParamChunkSize();
  // Arrays indexed by dir where recv=0, send=1:
  int nChannels[2];
  int protocol[2];
  int stepSize[2];
  int chunkSize[2];
  int chunkDataSize[2];
  int chunkDataSize_u32fp8[2];
  bool netRegistered[2] = {false, false};
  bool ipcRegistered[2] = {false, false};
  int sliceSteps[2] = {1, 1};
  int chunkSteps[2] = {1, 1};
  static_assert(mcclTuning::SendRecvCoalescedSteps == mcclP2pCoalescedSteps,
                "Host and device P2P coalescing must agree");

  for (int dir=0; dir < 2; dir++) { // 0=recv, 1=send
    if (bytes[dir] != -1) protoLL[dir] &= bytes[dir] <= thresholdLL;
    protocol[dir] = protoLL[dir] ? MCCL_PROTO_LL : MCCL_PROTO_SIMPLE;

    const bool simple = protocol[dir] == MCCL_PROTO_SIMPLE;
    mcclTuning::Api api = mcclTuning::Api::Generic;
    if (p2pTasks[dir] != nullptr) {
      if (p2pTasks[dir]->collAPI == mcclFuncGather) api = mcclTuning::Api::Gather;
      else if (p2pTasks[dir]->collAPI == mcclFuncScatter) api = mcclTuning::Api::Scatter;
      else if (p2pTasks[dir]->collAPI == mcclFuncAlltoAll) api = mcclTuning::Api::AllToAll;
    }

    // The dedicated AllToAll chunk is valid only for SIMPLE, dense (<=4
    // parts/peer) plans that fit the communicator's 32 P2P channels.
    bool largeAlltoall = protocol[dir] == MCCL_PROTO_SIMPLE &&
        comm->p2pAlltoallChunkSize > 0 && nChannelsMax <= 4 &&
        bytes[dir] >= mcclParamP2pAlltoallPeerThreshold() && p2pTasks[dir] != nullptr &&
        p2pTasks[dir]->collAPI == mcclFuncAlltoAll;
    int physicalStep = simple ? comm->p2pChunkSize : comm->buffSizes[protocol[dir]]/MCCL_STEPS;
    int64_t requestedChunk = paramChunkSize;
    if (largeAlltoall) {
      physicalStep = comm->p2pAlltoallBufferSize / MCCL_STEPS;
      int alltoallStep = comm->p2pAlltoallChunkSize;
      // Smaller peers do not have enough bytes to amortize an 8 MiB step;
      // shrink the pipeline depth while keeping one-step messages aligned.
      if (mcclParamP2pAlltoallAdaptiveChunk() && p2pPeerBytes > (8 << 20)) {
        if (p2pPeerBytes <= (16 << 20)) alltoallStep = std::min(alltoallStep, 2 << 20);
        else if (p2pPeerBytes <= (64 << 20)) alltoallStep = std::min(alltoallStep, 4 << 20);
      }
      if (bytes[dir] < mcclParamP2pAlltoallMidPeerThreshold()) {
        alltoallStep = std::min(alltoallStep, 4 << 20);
      }
      requestedChunk = alltoallStep;
    }
    const mcclTuning::Chunk policy = mcclTuning::p2pChunk(
        {comm->nNodes, comm->nRanks, comm->maxNetBw}, api, simple, network[dir],
        comm->autoTuningP2p, bytes[dir], physicalStep, requestedChunk, MCCL_STEPS,
        p2pTasks[dir] ? p2pTasks[dir]->tuningBytes : 0);
    stepSize[dir] = policy.step;
    chunkSize[dir] = policy.bytes;
    if (chunkSize[dir] <= 0 || stepSize[dir] < 8) {
      WARN("Invalid P2P tuning chunk %d step %d", chunkSize[dir], stepSize[dir]);
      ret = mcclInvalidArgument;
      goto cleanup;
    }
    TRACE(MCCL_TUNING, "P2P %s dir %d bytes %ld step %d chunk %d physical %d",
          policy.rule, dir, (long)bytes[dir], stepSize[dir], chunkSize[dir], physicalStep);

    // A ring slot is one step; never let the outer chunk exceed it.
    if (largeAlltoall) {
      chunkSize[dir] = std::min(chunkSize[dir], stepSize[dir]);
    }
    chunkDataSize[dir] = chunkSize[dir];
    if (protocol[dir] == MCCL_PROTO_LL) chunkDataSize[dir] /= 2;
    chunkDataSize_u32fp8[dir] = u32fp8Encode(chunkDataSize[dir]);
    chunkDataSize[dir] = u32fp8Decode(chunkDataSize_u32fp8[dir]);
    chunkSize[dir] = chunkDataSize[dir];
    if (protocol[dir] == MCCL_PROTO_LL) chunkSize[dir] *= 2;

    if (network[dir]) {
      bool pxnUsed = !mcclPxnDisable(comm) && comm->isAllMtlink && comm->maxLocalRanks > 1;
      if (bytes[dir] > 0 && proxySameProcess[dir] && protocol[dir] == MCCL_PROTO_SIMPLE && (!pxnUsed)) {
        int regFlag = 0;
        MCCLCHECKGOTO(mcclCalloc(&handles[dir], nChannelsMax), ret, cleanup);
        for (int part = 0; part < nChannelsMax; part++) {
          int channelId = mcclP2pChannelForPart(comm->p2pnChannels, base, part);
          struct mcclChannelPeer** channelPeers = comm->channels[channelId].peers;
          int peerRank = dir ? sendRank : recvRank;
          struct mcclConnector* conn = dir ? &channelPeers[peerRank]->send[connIndex]
            : &channelPeers[peerRank]->recv[connIndex];
          if (conn->conn.flags & MCCL_DIRECT_NIC)
            mcclRegisterP2pNetBuffer(comm, addrs[dir], bytes[dir], conn, &regFlag, &handles[dir][part], &plan->cleanupQueue);
          if (!regFlag) break;
        }
        netRegistered[dir] = regFlag ? true : false;
      }
    } else if (bytes[dir] > 0 && addrs[dir] && protocol[dir] == MCCL_PROTO_SIMPLE && !selfSend) {
      int peerRank = dir ? sendRank : recvRank;
      int regFlag = 0;
      int channelId = mcclP2pChannelForPart(comm->p2pnChannels, base, 0);
      struct mcclChannelPeer** channelPeers = comm->channels[channelId].peers;
      struct mcclConnector* conn = dir ? &channelPeers[peerRank]->send[connIndex]
        : &channelPeers[peerRank]->recv[connIndex];
      void* regAddr = NULL;
      if (conn->conn.flags & (MCCL_P2P_WRITE | MCCL_P2P_READ)) {
        // We require users registering buffers on both sides
        MCCLCHECKGOTO(mcclRegisterP2pIpcBuffer(comm, addrs[dir], bytes[dir], peerRank, &regFlag, &regAddr, &plan->cleanupQueue), ret, cleanup);
        if (regFlag) {
          if (dir == 0 && (conn->conn.flags & MCCL_P2P_WRITE)) recvAddr = regAddr;
          else if (dir == 1 && (conn->conn.flags & MCCL_P2P_READ)) sendAddr = regAddr;
        }
      }
      ipcRegistered[dir] = regFlag ? true : false;
    }

    // Registration and transport capabilities belong here; size/topology
    // selection belongs to the host-only policy. Shared allocators do not
    // provide the adjacent dedicated slots required by the coalesced kernel.
    const bool pureSendRecv = p2pTasks[dir] &&
        (p2pTasks[dir]->collAPI == mcclFuncSend || p2pTasks[dir]->collAPI == mcclFuncRecv);
    const bool eligible = simple && pureSendRecv && !netRegistered[dir] && !ipcRegistered[dir] &&
        !netShared[dir];
    const mcclTuning::P2pGeometry geometry = mcclTuning::p2pSendRecvGeometry(
        {comm->nNodes, comm->nRanks, comm->maxNetBw}, comm->musaArch,
        comm->minCompCap, comm->maxCompCap, comm->p2pChunkSizeExplicit, eligible,
        bytes[dir], comm->buffSizes[MCCL_PROTO_SIMPLE], MCCL_STEPS, stepSize[dir], chunkSize[dir]);
    sliceSteps[dir] = geometry.sliceSteps;
    chunkSteps[dir] = geometry.chunkSteps;
    if (geometry.sliceSteps > 1) {
      chunkSize[dir] = geometry.bytes;
      chunkDataSize_u32fp8[dir] = u32fp8Encode(chunkSize[dir]);
      chunkDataSize[dir] = u32fp8Decode(chunkDataSize_u32fp8[dir]);
      TRACE(MCCL_TUNING, "P2P %s dir %d physical %d chunk %d sliceSteps %d chunkSteps %d bytes %ld",
            geometry.rule, dir, stepSize[dir], chunkDataSize[dir],
            geometry.sliceSteps, geometry.chunkSteps, (long)bytes[dir]);
    }

    if (bytes[dir] == -1) nChannels[dir] = 0;
    else if (bytes[dir] == 0) nChannels[dir] = 1;
    else {
      ssize_t minPartSize = comm->nNodes > 1 ? stepSize[dir]/2 : stepSize[dir]/8;
      ssize_t maxPartSize = comm->nNodes > 1 ? stepSize[dir]   : stepSize[dir]*32;
      nChannels[dir] = std::min<int>(nChannelsMin, divUp(bytes[dir], minPartSize));
      size_t partSize = std::max(minPartSize, divUp(bytes[dir], nChannels[dir]));
      while (partSize > maxPartSize && nChannels[dir] <= nChannelsMax/2) {
        nChannels[dir] *= 2;
        partSize = divUp(bytes[dir], nChannels[dir]);
      }
      if (p2pTasks[dir] && (p2pTasks[dir]->collAPI == mcclFuncSend ||
                            p2pTasks[dir]->collAPI == mcclFuncRecv) &&
          protocol[dir] == MCCL_PROTO_SIMPLE && !network[dir] && paramChunkSize == 0 &&
          isMp31LocalP2p20MiB(comm)) {
        nChannels[dir] = mcclTuning::sendRecvWorkChannels(nChannels[dir], nChannelsMax, bytes[dir]);
      }
    }
    // Large unregistered Gather receives share the whole channel pool.
    // Small messages and registered plans retain the original geometry.
    if (p2pTasks[dir] != nullptr && p2pTasks[dir]->collAPI == mcclFuncGather &&
        bytes[dir] >= (128LL << 20) && protocol[dir] == MCCL_PROTO_SIMPLE &&
        !ipcRegistered[dir] && !netRegistered[dir] && isMp32LocalP2p(comm) &&
        comm->buffSizes[MCCL_PROTO_SIMPLE] == (20 << 20) &&
        comm->p2pnChannels == 32 && comm->p2pnChannelsPerPeer == 32 &&
        comm->regCache.population == 0) {
      nChannels[dir] = comm->p2pnChannels;
    }

    // Update number of channels propagated to the profiler
    if (p2pTasks[dir]) p2pTasks[dir]->nChannels = nChannels[dir];
  }

  struct mcclWorkList* workNode;
  workNode = mcclMemoryStackAllocInlineArray<mcclWorkList, mcclDevWorkP2p>(&comm->memScoped, 1);
  workNode->workType = mcclDevWorkTypeP2p;
  workNode->size = sizeof(struct mcclDevWorkP2p);
  mcclIntruQueueEnqueue(&plan->workQueue, workNode);
  uint32_t workOffset;
  workOffset = plan->workBytes;
  plan->workBytes += sizeof(struct mcclDevWorkP2p);

  struct mcclDevWorkP2p* work;
  work = (struct mcclDevWorkP2p*)(workNode+1);
  work->nP2pChannels = comm->p2pnChannels;
  work->channelBase = base | (sliceSteps[1] > 1 ? mcclP2pSendCoalesced : 0) |
      (sliceSteps[0] > 1 ? mcclP2pRecvCoalesced : 0);
  work->nSendChannels = nChannels[1];
  work->sendProtoLL = protoLL[1];
  work->sendNetReg = netRegistered[1];
  work->sendIpcReg = ipcRegistered[1];
  // AllToAll send/recv work is balanced overall, but the optimal warp split
  // shifts with message size: small transfers need more send-side issue
  // parallelism, large transfers need more receive-side drain bandwidth.
  work->p2pSendPercent = 0;
  if (isMp32LocalP2p(comm) && p2pAlltoall &&
      p2pPeerBytes >= mcclParamP2pAlltoallPeerThreshold()) {
    int p2pSendPercent = mcclParamP2pAlltoallSendPercent();
    if (p2pPeerBytes <= mcclParamP2pAlltoallSendPercentSmallMaxPeer()) {
      p2pSendPercent = mcclParamP2pAlltoallSendPercentSmall();
    } else if (p2pPeerBytes <= mcclParamP2pAlltoallSendPercentMidMaxPeer()) {
      p2pSendPercent = mcclParamP2pAlltoallSendPercentMid();
    }
    work->p2pSendPercent = p2pSendPercent;
  }
  if (p2pAlltoall) {
    INFO(MCCL_P2P, "AllToAll work peerBytes %zu step %d/%d chunk %d/%d channels %d/%d base %d sendPct %d", p2pPeerBytes,
         stepSize[0], stepSize[1], chunkSize[0], chunkSize[1], nChannels[0], nChannels[1], base,
         work->p2pSendPercent);
  }
  work->sendChunkSize_u32fp8 = chunkDataSize_u32fp8[1];
  work->sendRank = sendRank;
  work->sendAddr = sendAddr;
  work->sendBytes = sendBytes==-1 ? 0 : sendBytes;
  work->nRecvChannels = nChannels[0];
  work->recvProtoLL = protoLL[0];
  work->recvNetReg = netRegistered[0];
  work->recvIpcReg = ipcRegistered[0];
  work->recvChunkSize_u32fp8 = chunkDataSize_u32fp8[0];
  work->recvRank = recvRank;
  work->recvAddr = recvAddr;
  work->recvBytes = recvBytes==-1 ? 0 : recvBytes;
  // The legacy half-block segment execution is safe for the single-node
  // MTLink/IPC path.  Multi-node NET work uses proxy-wide synchronization and
  // remains on the generic full-block path until it gets a NET-specific form.
  work->scatterFanout = scatterFanout && comm->nNodes == 1;
  work->profilerEnabled = mcclProfilerPluginLoaded() && ((p2pTasks[0] ? p2pTasks[0] : p2pTasks[1])->eActivationMask & mcclProfileKernelCh);

  for (int dir=0; dir < nProxyOps; dir++) {
    struct mcclProxyOp* op = &proxyOps[dir];
    op->root = dir ? sendRank : recvRank;
    op->sliceSteps = sliceSteps[dir];
    op->chunkSteps = chunkSteps[dir];
    op->dtype = mcclInt8;
    op->redOp = mcclSum;
    op->protocol = protocol[dir];
    op->pattern = dir ? mcclPatternSend : mcclPatternRecv;
    op->chunkSize = chunkSize[dir];
    op->reg = netRegistered[dir];
    op->regAddrMode = op->reg ? mcclProxyRegAddrLinearP2p : mcclProxyRegAddrNone;
    op->coll = p2pTasks[dir] ? p2pTasks[dir]->func : 0;
    op->collAPI = p2pTasks[dir] ? p2pTasks[dir]->collAPI : 0;
    op->task.p2p = p2pTasks[dir];
    op->rank = comm->rank;
    op->eActivationMask = p2pTasks[dir] ? p2pTasks[dir]->eActivationMask : 0;
    // The following are modified per channel part in addWorkToChannels():
    // op->buffer, op->nbytes, op->nsteps = ...;
  }

  nChannelsMax = std::max(nChannels[0], nChannels[1]);
  // Determine how many peers this plan will target concurrently. Make a
  // simplifying assumption that each task targets a different peer.
  // Each task is striped across 'nChannelsMax' of 'p2pnChannels' channels.
  // Each channel runs up to MCCL_MAX_DEV_WORK_P2P_PER_BATCH tasks concurrently.
  int maxConcurrent;
  int concurrentTasks[2];
  maxConcurrent = comm->p2pnChannels / nChannelsMax * MCCL_MAX_DEV_WORK_P2P_PER_BATCH;
  concurrentTasks[0] = std::min(planTotalTasks[0], maxConcurrent);
  concurrentTasks[1] = std::min(planTotalTasks[1], maxConcurrent);
  for (int part=0; part < nChannelsMax; part++) {
    int incWorkCounter = -1;
    int channelId = mcclP2pChannelForPart(comm->p2pnChannels, base, part);
    plan->channelMask |= uint64_t(1)<<channelId;
    // Add batch first.
    addWorkBatchToPlan(comm, plan, channelId, mcclDevWorkTypeP2p, mcclDevFuncId_P2p(), workOffset, p2pRound);
    for (int dir=0; dir < nProxyOps; dir++) {
      // Partition steps across channels.
      int nParts = dir ? work->nSendChannels : work->nRecvChannels;
      void* addr = dir ? work->sendAddr : work->recvAddr;
      size_t bytes = dir ? work->sendBytes : work->recvBytes;

      proxyOps[dir].recvbuff = nullptr;
      if (nParts <= part) {
        proxyOps[dir].nsteps = 0;
      } else if (bytes == 0) {
        proxyOps[dir].nsteps = 1;
        proxyOps[dir].nbytes = 0;
      } else {
        size_t chunkDataSize = u32fp8Decode(dir ? work->sendChunkSize_u32fp8 : work->recvChunkSize_u32fp8);
        size_t partBeg, partEnd;
        mcclP2pPartBounds(nParts, part, bytes, &partBeg, &partEnd);
        if (proxyOps[dir].reg) {
          (dir ? proxyOps[dir].sendbuff : proxyOps[dir].recvbuff) = (uint8_t*)addr + partBeg;
          (dir ? proxyOps[dir].sendMhandle : proxyOps[dir].recvMhandle) = handles[dir][part];
          proxyOps[dir].nbytes = partEnd - partBeg;
          proxyOps[dir].nsteps = DIVUP(proxyOps[dir].nbytes, MCCL_MAX_NET_SIZE);
        } else {
          proxyOps[dir].nsteps = divUp(partEnd-partBeg, chunkDataSize) * sliceSteps[dir];
          proxyOps[dir].nbytes = std::min(partEnd-partBeg, chunkDataSize);
        }
        if (proxyOps[dir].protocol == MCCL_PROTO_LL) {
          proxyOps[dir].nbytes *= 2;
          proxyOps[dir].nbytes = roundUp(proxyOps[dir].nbytes, sizeof(union mcclLLFifoLine));
        }
      }

      // Increment work counter for <send, recv> pair rather than individual p2p
      if (proxyOps[dir].nsteps && incWorkCounter < 0) {
        proxyOps[dir].incWorkCounter = true;
        incWorkCounter = dir;
      }

      if (proxyOps[dir].nsteps != 0) {
        // Calculate the opCount after adding batch since then the batch count will
        // equal one plus the batch index this p2p settled in.
        proxyOps[dir].channelId = channelId;
        proxyOps[dir].opCount = uint64_t(comm->planner.wipPlan.channels[channelId].nWorkBatchesP2p)<<1 | 1;
        proxyOps[dir].nChannels = nChannels[dir];
        proxyOps[dir].nPeers = concurrentTasks[dir];
        MCCLCHECKGOTO(addProxyOpIfNeeded(comm, plan, &proxyOps[dir]), ret, cleanup);
        MCCLCHECKGOTO(addProfilerProxyOpIfNeeded(comm, plan, &proxyOps[dir]), ret, cleanup);
      }
    }
  }
cleanup:
  free(handles[0]);
  free(handles[1]);
  return ret;
}

static int calcP2pChannelCount(size_t totalSize, int minChannels, int maxChannels, size_t minSize, size_t maxSize) {
  size_t size = std::max(minSize, divUp(totalSize, minChannels));
  int nChannels = minChannels;
  while (size > maxSize && nChannels <= maxChannels/2) {
    nChannels *= 2;
    size = divUp(totalSize, nChannels);
  }
  return nChannels;
}

static constexpr size_t kDenseAlltoallP2p1ChMinBytes = 0;

// Also return the largest per-peer payload so the caller can select the
// small/large dense-AllToAll tuning without walking the queues twice.
static bool isDenseAlltoallP2p(struct mcclComm* comm, struct mcclKernelPlanner::Peer* peers, int nRanks,
                               size_t minPeerBytes, size_t* maxPeerBytes = nullptr) {
  bool symmetricSendRecv = true;
  bool alltoallApi = true;
  int sendPeerCount = 0;
  int sendNetCount = 0;
  size_t maxSendBytes = 0;
  for (int peer=0; peer<nRanks; peer++) {
    int sendCount = 0, recvCount = 0;
    bool remotePeer = comm->peerInfo[peer].hostHash != comm->peerInfo[comm->rank].hostHash;
    for (struct mcclTaskP2p* p = mcclIntruQueueHead(&peers[peer].sendQueue); p != nullptr; p = p->next) {
      sendCount++;
      if (p->collAPI != mcclFuncAlltoAll) alltoallApi = false;
      maxSendBytes = std::max(maxSendBytes, p->bytes);
    }
    for (struct mcclTaskP2p* p = mcclIntruQueueHead(&peers[peer].recvQueue); p != nullptr; p = p->next) {
      recvCount++;
      if (p->collAPI != mcclFuncAlltoAll) alltoallApi = false;
    }
    if (sendCount != recvCount) {
      symmetricSendRecv = false;
      break;
    }
    if (sendCount > 0) sendPeerCount++;
    if (sendCount > 0 && remotePeer) sendNetCount += sendCount;
  }
  if (maxPeerBytes != nullptr) *maxPeerBytes = maxSendBytes;
  return alltoallApi && symmetricSendRecv && sendPeerCount > 1 && (comm->nNodes == 1 || sendNetCount > 1) && maxSendBytes >= minPeerBytes;
}

// Gather is lowered to P2P Send/Recv tasks, but each task keeps collAPI set to
// mcclFuncGather. Use that API identity instead of inferring from queue shape:
// dense SendRecv can also look like a multi-peer P2P group and must retain its
// existing channel plan.
static bool isGatherP2p(struct mcclComm* comm, struct mcclKernelPlanner::Peer* peers, int nRanks) {
  bool gatherApi = false;
  for (int peer = 0; peer < nRanks; peer++) {
    for (struct mcclTaskP2p* p = mcclIntruQueueHead(&peers[peer].sendQueue); p != nullptr; p = p->next) {
      if (p->collAPI != mcclFuncGather) return false;
      gatherApi = true;
    }
    for (struct mcclTaskP2p* p = mcclIntruQueueHead(&peers[peer].recvQueue); p != nullptr; p = p->next) {
      if (p->collAPI != mcclFuncGather) return false;
      gatherApi = true;
    }
  }
  return comm->nNodes > 1 && gatherApi;
}

// Scatter is lowered to P2P Send/Recv tasks, but each task keeps collAPI set to
// mcclFuncScatter. Use that API identity instead of inferring from queue shape:
// grouped Send/Recv fan-out can look similar and must retain its existing plan.
static bool isScatterP2p(struct mcclKernelPlanner::Peer* peers, int nRanks) {
  bool scatterApi = false;
  for (int peer = 0; peer < nRanks; peer++) {
    for (struct mcclTaskP2p* p = mcclIntruQueueHead(&peers[peer].sendQueue); p != nullptr; p = p->next) {
      if (p->collAPI != mcclFuncScatter) return false;
      scatterApi = true;
    }
    for (struct mcclTaskP2p* p = mcclIntruQueueHead(&peers[peer].recvQueue); p != nullptr; p = p->next) {
      if (p->collAPI != mcclFuncScatter) return false;
      scatterApi = true;
    }
  }
  return scatterApi;
}

static bool isMp32LocalP2p(struct mcclComm* comm) {
  return mcclP2pAlltoallShape(comm);
}

static bool isSingleScatterP2p(struct mcclKernelPlanner::Peer* peers, int nRanks) {
  int recvCount = 0;
  for (int peer = 0; peer < nRanks; peer++) {
    struct mcclTaskP2p* send = mcclIntruQueueHead(&peers[peer].sendQueue);
    struct mcclTaskP2p* recv = mcclIntruQueueHead(&peers[peer].recvQueue);
    if ((send != nullptr && send->next != nullptr) ||
        (recv != nullptr && recv->next != nullptr)) return false;
    recvCount += recv != nullptr;
  }
  return recvCount == 1;
}

// Keep the existing AllToAll/Send/Recv copy8 policy. Pure unregistered Gather
// plans can use copy6 in the measured MP32, 20 MiB buffer configuration.
static void selectMp32P2pCopyKernel(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  if (!isMp32LocalP2p(comm) || mcclIntruQueueEmpty(&plan->workQueue)) return;
  struct mcclTaskP2p* firstTask = mcclIntruQueueHead(&plan->p2pTaskQueue);
  const bool gatherOnly = firstTask != nullptr && firstTask->collAPI == mcclFuncGather;
  if (gatherOnly && (comm->buffSizes[MCCL_PROTO_SIMPLE] != (20 << 20) ||
                     comm->p2pnChannelsPerPeer != 32)) return;
  uint64_t gatherSends = 0, gatherRecvs = 0;
  for (struct mcclTaskP2p* task = mcclIntruQueueHead(&plan->p2pTaskQueue);
       task != nullptr; task = task->next) {
    if (gatherOnly) {
      if (task->collAPI != mcclFuncGather) return;
      // Do not combine multiple Gather calls to the same root under this policy.
      uint64_t& peers = task->func == mcclFuncSend ? gatherSends : gatherRecvs;
      uint64_t peerBit = 1ULL << task->root;
      if (peers & peerBit) return;
      peers |= peerBit;
    } else if (task->collAPI != mcclFuncAlltoAll && task->collAPI != mcclFuncSend &&
               task->collAPI != mcclFuncRecv) return;
  }
  bool gatherReceive = false, gatherLocalCopy = false, gatherRootCopy4 = false;
  for (struct mcclWorkList* node = mcclIntruQueueHead(&plan->workQueue);
       node != nullptr; node = node->next) {
    if (node->workType != mcclDevWorkTypeP2p) return;
    struct mcclDevWorkP2p* work = (struct mcclDevWorkP2p*)(node+1);
    if (work->sendIpcReg || work->recvIpcReg || work->sendNetReg || work->recvNetReg ||
        work->scatterFanout) return;
    size_t bytes = work->sendBytes > work->recvBytes ? work->sendBytes : work->recvBytes;
    if (gatherOnly) {
      if (bytes < (4ULL << 20) || work->sendProtoLL || work->recvProtoLL) return;
      gatherReceive |= work->recvBytes > 0 && work->recvRank != comm->rank;
      gatherLocalCopy |= work->sendRank == comm->rank && work->recvRank == comm->rank &&
          work->sendAddr != work->recvAddr;
      gatherRootCopy4 |= bytes >= (512ULL << 20) && bytes < (768ULL << 20);
    }
    if ((gatherOnly ? mcclDevKernelP2pGather6 : mcclDevKernelP2pCopy8) == nullptr ||
        bytes < mcclParamP2pAlltoallPeerThreshold()) return;
  }
  // Keep grouped Gather calls with different roots on the original kernel too.
  if (gatherOnly && ((gatherSends & (gatherSends-1)) ||
      (gatherReceive && (gatherSends & ~(1ULL << comm->rank))))) return;
  // In the 4--5 GiB window only OOP roots benefit from copy6.
  // Senders and in-place roots retain copy4 throughout that window.
  if (gatherOnly && gatherRootCopy4 && (!gatherReceive || !gatherLocalCopy)) return;
  plan->kernelFn = gatherOnly ? mcclDevKernelP2pGather6 : mcclDevKernelP2pCopy8;
  plan->kernelSpecialized = true;
  INFO(MCCL_P2P, "P2P copy%d kernel selected (%s)", gatherOnly ? 6 : 8, gatherOnly ? "Gather" : "AllToAll/SendRecv");
}

static mcclResult_t scheduleP2pTasksToPlan(
    struct mcclComm* comm, struct mcclKernelPlan* plan, struct mcclKernelPlanBudget* budget
  ) {
  int nRanks = comm->nRanks;
  struct mcclKernelPlanner::Peer* peers = comm->planner.peers;
  bool scatterFanout = isScatterP2p(peers, nRanks);
  size_t denseAlltoallMaxPeerBytes = 0;
  bool denseAlltoallP2p = isDenseAlltoallP2p(comm, peers, nRanks, kDenseAlltoallP2p1ChMinBytes,
                                             &denseAlltoallMaxPeerBytes);
  bool mp32LocalP2p = isMp32LocalP2p(comm);
  bool parallelScatter = scatterFanout && mp32LocalP2p && isSingleScatterP2p(peers, nRanks);

  // Queue classification stays here; all policy values live in auto_tuning.
  const bool gatherP2p = isGatherP2p(comm, peers, nRanks);
  const mcclTuning::Channels policyChannels = mcclTuning::p2pChannels(
      {comm->nNodes, nRanks, comm->maxNetBw}, comm->p2pnChannels,
      comm->p2pnChannelsPerPeer, gatherP2p, scatterFanout, denseAlltoallP2p,
      MCCL_MAX_NTHREADS, mp32LocalP2p, comm->p2pMaxPeers);
  int nChannelsMin = policyChannels.minimum;
  int nChannelsMax = policyChannels.maximum;
  plan->threadPerBlock = std::max(plan->threadPerBlock, policyChannels.threads);
  if (!plan->kernelSpecialized) {
    plan->kernelFn = mcclDevKernelForFunc[mcclDevFuncId_P2p()];
    plan->kernelSpecialized = mcclDevKernelForFuncIsSpecialized[mcclDevFuncId_P2p()];
  }
  TRACE(MCCL_TUNING, "P2P policy %s channels %d..%d threads %d",
        policyChannels.rule, nChannelsMin, nChannelsMax, policyChannels.threads);
  if (denseAlltoallP2p) {
    INFO(MCCL_P2P, "Dense AllToAll peerBytes %zu threshold %ld channels %d",
         denseAlltoallMaxPeerBytes, (long)mcclParamP2pAlltoallPeerThreshold(), nChannelsMax);
  }

  // Save the total count of send/recv tasks in the plan
  int planTotalTasks[2] = {comm->planner.nTasksP2pRecv, comm->planner.nTasksP2pSend};
  while (comm->planner.nTasksP2p != 0) {
    for (int round=0; round < nRanks; round++) {
      int sendRank = comm->p2pSchedule[round].sendRank;
      int recvRank = comm->p2pSchedule[round].recvRank;
      struct mcclTaskP2p* send = mcclIntruQueueHead(&peers[sendRank].sendQueue);
      struct mcclTaskP2p* recv = mcclIntruQueueHead(&peers[recvRank].recvQueue);
      if (send == nullptr && recv == nullptr) continue;

      if (sendRank == comm->rank) {
        if (send != nullptr && recv == nullptr) {
          WARN("Trying to send to self without a matching recv");
          return mcclInvalidUsage;
        }
        if (send == nullptr && recv != nullptr) {
          WARN("Trying to recv to self without a matching send");
          return mcclInvalidUsage;
        }
      }
      ssize_t sendBytes = send ? send->bytes : -1;
      ssize_t recvBytes = recv ? recv->bytes : -1;
      void* sendBuff = send ? send->buff : nullptr;
      void* recvBuff = recv ? recv->buff : nullptr;

      if (sendRank == comm->rank && send->buff == recv->buff) {
        // Skip send to self in-place (we don't need to support this).
        mcclIntruQueueDequeue(&peers[sendRank].sendQueue);
        mcclIntruQueueDequeue(&peers[recvRank].recvQueue);
        mcclMemoryPoolFree(&comm->memPool_mcclTaskP2p, send);
        mcclMemoryPoolFree(&comm->memPool_mcclTaskP2p, recv);
        comm->planner.nTasksP2p -= 2;
        comm->planner.nTasksP2pSend -= 1;
        comm->planner.nTasksP2pRecv -= 1;
      } else {
        // Ensure room for worst case of one new batch per channel.
        if (!testBudget(budget, plan->nWorkBatches+nChannelsMax, plan->workBytes + sizeof(struct mcclDevWorkP2p))) {
          // The plan can be finalized from this early exit as well.
          selectMp32P2pCopyKernel(comm, plan);
          return mcclSuccess;
        }
        struct mcclTaskP2p* p2pTasks[2] = { recv, send };
        MCCLCHECK(addP2pToPlan(comm, plan, nChannelsMin, nChannelsMax, round, sendRank, sendBuff, sendBytes, recvRank, recvBuff, recvBytes, planTotalTasks, p2pTasks, scatterFanout && !parallelScatter));
        if (send != nullptr) {
          mcclIntruQueueDequeue(&peers[sendRank].sendQueue);
          if (send->launchCompletionEvent) plan->launchCompletionEvent = send->launchCompletionEvent;
          // Profiler - We can overwrite groupAPI event handles here since all operations here belong to the same group
          plan->groupApiEventHandle = send->groupApiEventHandle;
          mcclIntruQueueEnqueue(&plan->p2pTaskQueue, send);
          comm->planner.nTasksP2p -= 1;
          comm->planner.nTasksP2pSend -= 1;
        }
        if (recv != nullptr) {
          mcclIntruQueueDequeue(&peers[recvRank].recvQueue);
          if (recv->launchCompletionEvent) plan->launchCompletionEvent = recv->launchCompletionEvent;
          // Profiler - We can overwrite groupAPI event handles here since all operations here belong to the same group
          plan->groupApiEventHandle = recv->groupApiEventHandle;
          mcclIntruQueueEnqueue(&plan->p2pTaskQueue, recv);
          comm->planner.nTasksP2p -= 1;
          comm->planner.nTasksP2pRecv -= 1;
        }
      }
    }
  }
  selectMp32P2pCopyKernel(comm, plan);
  return mcclSuccess;
}

// Spin until its safe to increase comm->workFifoProduced to desiredProduced.
static mcclResult_t waitWorkFifoAvailable(struct mcclComm* comm, uint32_t desiredProduced) {
  bool hasRoom = (desiredProduced - comm->workFifoConsumed) <= comm->workFifoBytes;
  if (!hasRoom) {
    while (true) {
      MCCLCHECK(mcclCommPollEventCallbacks(comm, /*waitSome=*/true));
      hasRoom = (desiredProduced - comm->workFifoConsumed) <= comm->workFifoBytes;
      if (hasRoom) break;
      sched_yield();
    }
  }
  return mcclSuccess;
}

namespace {
  struct uploadWork_cleanup_t {
    struct mcclCommEventCallback base;
    void *hostBuf;
  };
  mcclResult_t uploadWork_cleanup_fn(
      struct mcclComm* comm, struct mcclCommEventCallback* cb
    ) {
    struct uploadWork_cleanup_t* me = (struct uploadWork_cleanup_t*)cb;
    free(me->hostBuf);
    MUSACHECK(musaEventDestroy(me->base.event));
    free(me);
    return mcclSuccess;
  }
}

static mcclResult_t uploadWork(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  if (plan->isSymColl || plan->isCeColl || plan->isRma) return mcclSuccess;

  size_t workBytes = plan->workBytes;
  size_t batchBytes = plan->nWorkBatches*sizeof(struct mcclDevWorkBatch);
  void* fifoBufHost;
  uint32_t fifoCursor, fifoMask;

  switch (plan->workStorageType) {
  case mcclDevWorkStorageTypeArgs:
    plan->kernelArgs->workBuf = nullptr;
    fifoBufHost = (void*)plan->kernelArgs;
    fifoCursor = sizeof(mcclDevKernelArgs) + batchBytes;
    fifoMask = ~0u;
    break;
  case mcclDevWorkStorageTypeFifo:
    fifoBufHost = comm->workFifoBuf;
    fifoCursor = comm->workFifoProduced;
    fifoMask = comm->workFifoBytes-1;
    MCCLCHECK(waitWorkFifoAvailable(comm, fifoCursor + workBytes));
    plan->kernelArgs->workBuf = comm->workFifoBufDev;
    break;
  case mcclDevWorkStorageTypePersistent:
    // We rely on 16-byte alignment
    #if __cplusplus >= 201103L
    fifoBufHost = aligned_alloc(16, ROUNDUP(workBytes, 16));
    #else
    static_assert(16 <= alignof(max_align_t), "We rely on 16-byte alignment.");
    fifoBufHost = malloc(workBytes);
    #endif
    fifoCursor = 0;
    fifoMask = ~0u;
    break;
  default:
    return mcclInternalError;
  }
  plan->kernelArgs->workMask = fifoMask;

  // Batches were placed after kernelArgs by finishPlan(). Only thing left to
  // do is translate the work offset from zero based (in plan) to:
  //  mcclDevWorkStorageTypeArgs: offset from beginning of kernel args
  //  mcclDevWorkStorageTypeFifo: offset from base of fifo
  //  mcclDevWorkStorageTypePersistent: no translation since our dedicated buffer will also begin at zero.
  struct mcclDevWorkBatch* batchZero = (struct mcclDevWorkBatch*)(plan->kernelArgs+1);
  for (int b=0; b < plan->nWorkBatches; b++) {
    batchZero[b].offsetBase += fifoCursor;
  }

  // Write the channel-shared work structs.
  struct mcclWorkList* workNode = mcclIntruQueueHead(&plan->workQueue);
  while (workNode != nullptr) {
    char* dst = (char*)fifoBufHost;
    char* src = (char*)(workNode+1);
    for (int n = workNode->size; n != 0; n -= 16) {
      memcpy(
        __builtin_assume_aligned(dst + (fifoCursor & fifoMask), 16),
        __builtin_assume_aligned(src, 16),
        16
      );
      fifoCursor += 16;
      src += 16;
    }
    workNode = workNode->next;
  }

  switch (plan->workStorageType) {
  case mcclDevWorkStorageTypeFifo:
    comm->workFifoProduced = fifoCursor;
    if (comm->workFifoBufGdrHandle != nullptr) wc_store_fence();
    break;
  case mcclDevWorkStorageTypePersistent:
    { mcclResult_t result = mcclSuccess;
      struct uploadWork_cleanup_t* cleanup = nullptr;
      musaStreamCaptureMode mode = musaStreamCaptureModeRelaxed;
      void* fifoBufDev = nullptr;
      musaStream_t deviceStream;

      MUSACHECKGOTO(musaThreadExchangeStreamCaptureMode(&mode), result, fail);

      // Acquire deviceStream. Since the user's graph will be launched later and it also
      // acquires the deviceStream, it will observe this upload.
      MCCLCHECKGOTO(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream), result, fail);

      MUSACHECKGOTO(musaMallocAsync(&fifoBufDev, workBytes, comm->memPool, deviceStream), result, fail);
      plan->workBufPersistent = fifoBufDev;
      plan->kernelArgs->workBuf = fifoBufDev;

      // coverity[uninit_use_in_call:FALSE] => fifoBufHost is never NULL
      MUSACHECKGOTO(musaMemcpyAsync(fifoBufDev, fifoBufHost, workBytes, musaMemcpyDefault, deviceStream), result, fail);
      musaEvent_t memcpyDone;
      MUSACHECKGOTO(musaEventCreateWithFlags(&memcpyDone, musaEventDisableTiming), result, fail);
      MUSACHECKGOTO(musaEventRecord(memcpyDone, deviceStream), result, fail);

      MCCLCHECKGOTO(mcclCalloc(&cleanup, 1), result, fail);
      cleanup->base.fn = uploadWork_cleanup_fn;
      cleanup->base.event = memcpyDone;
      cleanup->hostBuf = fifoBufHost;
      mcclIntruQueueEnqueue(&comm->eventCallbackQueue, (struct mcclCommEventCallback *)cleanup);

      MCCLCHECKGOTO(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false), result, fail);
      MCCLCHECKGOTO(mcclCommPollEventCallbacks(comm, /*waitSome=*/false), result, fail);

    finish_scope:
      if (mode != musaStreamCaptureModeRelaxed) (void)musaThreadExchangeStreamCaptureMode(&mode);
      return result;
    fail:
      if (!cleanup) free(fifoBufHost);
      goto finish_scope;
    } break;
  default: break;
  }
  return mcclSuccess;
}

static mcclResult_t uploadProxyOps(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  uint64_t collOpCount = comm->sharedRes->collOpCount;
  uint64_t p2pOpBump[MAXCHANNELS] = {/*0...*/};
  // Advance comm's collOpCount by number of colls in this plan.
  int hasp2p = 0;
  comm->sharedRes->collOpCount += plan->collOpCount;
  comm->collOpCount += plan->collOpCount;

  struct mcclProxyOp* op = mcclIntruQueueHead(&plan->proxyOpQueue);
  while (op != nullptr) {
    op->profilerContext = comm->profilerContext;
    op->eActivationMask = op->coll <= mcclFuncAllReduce ? op->task.coll->eActivationMask : op->task.p2p->eActivationMask;
    op->taskEventHandle = op->coll <= mcclFuncAllReduce ? op->task.coll->eventHandle : op->task.p2p->eventHandle;
    mcclProfilerAddPidToProxyOp(op);

    uint64_t oldId = op->opCount;
    // Ignoring the bottom tag bit, opCount's are zero-based within plan so
    // translate them to the tip of the comm's history.
    if (oldId & 1) { // p2p
      // opCount is monotonic increasing within a plan's channel so just
      // remember last value to compute max.
      p2pOpBump[op->channelId] = (oldId>>1) + 1; // +1 to ensure next plan doesn't collide
      op->opCount = (comm->sharedRes->p2pOpCount[op->channelId]<<1) + oldId;
      hasp2p = 1;
    } else { // coll
      op->opCount = (collOpCount<<1) + oldId;
    }

    MCCLCHECK(mcclProxySaveOp(comm, op, nullptr));
    op->opCount = oldId; // Restore for next uploadProxyOps()
    op = op->enqNext;
  }

  if (hasp2p) {
    for (int c=0; c < MAXCHANNELS; c++) {
      // Advance channel's p2pOpCount by number of p2p's in this plan channel.
      comm->sharedRes->p2pOpCount[c] += p2pOpBump[c];
    }
  }
  return mcclSuccess;
}

static mcclResult_t hostStreamPlanTask(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  MCCLCHECK(mcclProfilerStartGroupEvent(plan));
  MCCLCHECK(mcclProfilerStartTaskEvents(plan));
  MCCL_EBPF_USDT_PROBE7(plan_ready, comm->commHash, comm->rank, comm->opCount,
                        plan->collOpCount, plan->nWorkBatches,
                        countOneBits(plan->channelMask), plan->persistent);
  if (mcclIntruQueueHead(&plan->proxyOpQueue)) {
    MCCLCHECK(uploadProxyOps(comm, plan));
    MCCLCHECK(mcclProxyStart(comm));
  }
  MCCLCHECK(mcclProfilerStopTaskEvents(plan));
  MCCLCHECK(mcclProfilerStopGroupEvent(plan));
  if (!plan->persistent) {
    // Notify main thread of our reclaiming. This will reclaim plan concurrently.
    mcclIntruQueueMpscEnqueue(&comm->callbackQueue, &plan->reclaimer);
  }
  return mcclSuccess;
}

static void MUSART_CB hostStreamPlanCallback(void *plan_) {
  MCCL_MTTX3_FUNC_RANGE;
  struct mcclKernelPlan* plan = (struct mcclKernelPlan*)plan_;
  mcclResult_t result = hostStreamPlanTask(plan->comm, plan);
  if (result != mcclSuccess) {
    WARN("hostStreamPlanCallback() failed : %s", mcclGetErrorString(result));
  }
  return;
}

static mcclResult_t reclaimPlan(struct mcclComm* comm, struct mcclCommCallback* me) {
  struct mcclKernelPlan* plan = (struct mcclKernelPlan*)me; // cast from first member `reclaim`
  if (plan->persistent) {
    comm->sharedRes->persistentRefs -= 1;
    comm->localPersistentRefs -= 1;
    if (plan->workStorageType == mcclDevWorkStorageTypePersistent) {
      musaStreamCaptureMode mode = musaStreamCaptureModeRelaxed;
      MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
      MUSACHECK(musaFree(plan->workBufPersistent));
      MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
    }
  }
  if (plan->isSymColl) {
    free(plan->kernelSymArgs);
  }
  // Free coll tasks
  struct mcclTaskColl* ct = mcclIntruQueueHead(&plan->collTaskQueue);
  while (ct != nullptr) {
    struct mcclTaskColl* ct1 = ct->next;
    free(ct->sendNetHandles);
    free(ct->recvNetHandles);
    free(ct->srecvNetHandles);
    mcclMemoryPoolFree(&comm->memPool_mcclTaskColl, ct);
    ct = ct1;
  }
  // Free p2p tasks
  struct mcclTaskP2p* pt = mcclIntruQueueHead(&plan->p2pTaskQueue);
  while (pt != nullptr) {
    struct mcclTaskP2p* pt1 = pt->next;
    mcclMemoryPoolFree(&comm->memPool_mcclTaskP2p, pt);
    pt = pt1;
  }
  // Free RMA tasks
  struct mcclTaskRma* rt = mcclIntruQueueHead(&plan->rmaTaskQueueCe);
  while (rt != nullptr) {
    struct mcclTaskRma* rt1 = rt->next;
    mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, rt);
    rt = rt1;
  }
  rt = mcclIntruQueueHead(&plan->rmaTaskQueueProxy);
  while (rt != nullptr) {
    struct mcclTaskRma* rt1 = rt->next;
    mcclMemoryPoolFree(&comm->memPool_mcclTaskRma, rt);
    rt = rt1;
  }
  // Free proxy ops
  struct mcclProxyOp* q = mcclIntruQueueHead(&plan->proxyOpQueue);
  while (q != nullptr) {
    struct mcclProxyOp* q1 = q->enqNext;
    if (q->ringAlgo && q->ringAlgo->decRefCount() == 0) delete q->ringAlgo;
    mcclMemoryPoolFree(&comm->memPool_mcclProxyOp, q);
    q = q1;
  }
  // Free RMA persistent descriptors captured by graph plans.
  if (plan->isRma && plan->persistent) {
    MCCLCHECK(mcclRmaProxyReclaimPlan(comm, plan));
  }
  // Run other free callbacks
  mcclResult_t result = mcclSuccess;
  while (!mcclIntruQueueEmpty(&plan->cleanupQueue)) {
    struct mcclCommCallback* cb = mcclIntruQueueDequeue(&plan->cleanupQueue);
    mcclResult_t res1 = cb->fn(comm, cb); // Expect to reclaim memory of cb
    if (res1 != mcclSuccess) result = res1;
  }
  MCCLCHECK(result);
  // Free plan struct
  mcclMemoryPoolFree(&comm->memPool_mcclKernelPlan, plan);
  return mcclSuccess;
}

static void persistentDestructor(void* plans_) {
  struct mcclKernelPlan* plan = (struct mcclKernelPlan*)plans_;
  struct mcclComm* comm = plan->comm;
  while (plan != nullptr) {
    struct mcclKernelPlan* next = plan->next;
    mcclIntruQueueMpscEnqueue(&comm->callbackQueue, &plan->reclaimer);
    plan = next;
  }
}

MCCL_PARAM(LaunchOrderImplicit, "LAUNCH_ORDER_IMPLICIT", 0);

namespace {
  enum mcclImplicitOrder {
    mcclImplicitOrderNone,
    mcclImplicitOrderSerial,
    mcclImplicitOrderLaunch
  };
}

static mcclResult_t getImplicitOrder(enum mcclImplicitOrder *mode, bool capturing, int driver=-1) {
  if (mcclParamLaunchOrderImplicit()) {
    if (driver < 0) { MCCLCHECK(mcclMusaDriverVersion(&driver)); }
    if (capturing && driver < 12090) { *mode = mcclImplicitOrderSerial; return mcclSuccess; }
    *mode = 12030 <= std::min<int>(MUSART_VERSION, driver) ? mcclImplicitOrderLaunch : mcclImplicitOrderSerial;
    return mcclSuccess;
  }
  *mode = mcclImplicitOrderNone;
  return mcclSuccess;
}

mcclResult_t mcclLaunchPrepare(struct mcclComm* comm) {
  mcclResult_t result = mcclSuccess;
  struct mcclKernelPlanner* planner = &comm->planner;
  bool persistent = mcclMusaGraphValid(planner->capturingGraph);
  planner->persistent = persistent;
  int nPlans = 0;

  if (planner->nTasksColl + planner->nTasksP2p + planner->nTasksRma != 0 ||
      !mcclIntruQueueEmpty(&planner->collSymTaskQueue) ||
      !mcclIntruQueueEmpty(&planner->collCeTaskQueue)) {
    do {
      memset(&planner->wipPlan, 0, sizeof(planner->wipPlan));
      planner->funcId = -1;
      struct mcclKernelPlan* plan = mcclMemoryPoolAlloc<struct mcclKernelPlan>(&comm->memPool_mcclKernelPlan, &comm->memPermanent);
      plan->comm = comm;
      plan->reclaimer.fn = reclaimPlan;
      plan->persistent = persistent;
      plan->cgaClusterSize = comm->config.cgaClusterSize;
      // finishPlan() promotes mcclDevWorkStorageType[Fifo|Persistent]->Args if the work can fit.
      plan->workStorageType = persistent ? mcclDevWorkStorageTypePersistent
                                         : mcclDevWorkStorageTypeFifo;

      if (!mcclIntruQueueEmpty(&planner->collCeTaskQueue)) {
        struct mcclTaskColl* task = mcclIntruQueueHead(&planner->collCeTaskQueue);
        plan->isCeColl = true;
        plan->ceCollArgs = mcclMemoryStackAlloc<struct mcclCeCollArgs>(&comm->memScoped);
        plan->ceCollArgs->rootRank = task->root;
        plan->ceCollArgs->nElts = task->count;
        plan->ceCollArgs->eltSize = mcclTypeSize(task->datatype);
        plan->ceCollArgs->sendBuff = (uint8_t*)task->sendbuff;
        plan->ceCollArgs->recvBuff = (uint8_t*)task->recvbuff;
        plan->ceCollArgs->func = task->func;
        plan->ceCollArgs->sendWin = task->sendWin;
        plan->ceCollArgs->recvWin = task->recvWin;
        plan->ceCollArgs->datatype = task->datatype;
        plan->ceCollArgs->op = task->opDev.proxyOp;
        plan->ceCollArgs->sendcounts = task->sendcounts;
        plan->ceCollArgs->recvcounts = task->recvcounts;
        plan->ceCollArgs->global_sdispls = task->global_sdispls;
        plan->ceCollArgs->rdispls = task->rdispls;

        mcclIntruQueueEnqueue(&planner->planQueue, plan);
        mcclIntruQueueDequeue(&planner->collCeTaskQueue);
        mcclMemoryPoolFree(&comm->memPool_mcclTaskColl, task);
        nPlans += 1;
      } else if (planner->nTasksRma != 0) {
        MCCLCHECKGOTO(scheduleRmaTasksToPlan(comm, plan), result, failure);
        if (plan->isRma && plan->rmaArgs != NULL && plan->rmaArgs->nRmaTasks > 0) {
          mcclIntruQueueEnqueue(&planner->planQueue, plan);
          nPlans += 1;
        }
      } else {
        if (!mcclIntruQueueEmpty(&planner->collSymTaskQueue)) {
          MCCLCHECKGOTO(mcclSymmetricTaskScheduler(comm, &planner->collSymTaskQueue, plan), result, failure);
        } else {
          struct mcclKernelPlanBudget budget;
          budget.inArgsBytes = comm->workArgsBytes - sizeof(struct mcclDevKernelArgs);
          // Non-persistent kernels fill up at most half of our fifo per kernel.
          budget.outArgsBytes = plan->persistent ? (1<<30) : comm->workFifoBytes/2;

          // Drain coll tasks first. This is essential since we partition tasks based
          // on the work budget and p2p work isn't collective. If we were to drain p2p
          // first, the place where we cut the kernel could vary by rank which would
          // cause the "shortest channel first" channel picker to have divergent results.
          if (planner->nTasksColl != 0) {
            MCCLCHECKGOTO(scheduleCollTasksToPlan(comm, plan, &budget), result, failure);
          }
          // And only drain p2p tasks once colls are depleted.
          if (planner->nTasksColl == 0 && planner->nTasksP2p != 0) {
            MCCLCHECKGOTO(scheduleP2pTasksToPlan(comm, plan, &budget), result, failure);
          }
        }

        finishPlan(comm, plan);
        if (plan->workBytes != 0) {
          mcclIntruQueueEnqueue(&planner->planQueue, plan);
          nPlans += 1;
        }
      }
    } while (planner->nTasksColl + planner->nTasksP2p + planner->nTasksRma != 0 ||
             !mcclIntruQueueEmpty(&planner->collSymTaskQueue) ||
             !mcclIntruQueueEmpty(&planner->collCeTaskQueue));

    struct mcclKernelPlan* planHead = mcclIntruQueueHead(&planner->planQueue);
    planner->unlaunchedPlansHead = planHead;

    if (nPlans == 0) return mcclSuccess;

    musaStream_t launchStream = planner->streams->stream;
    musaStream_t deviceStream, launchOrder;
    MCCLCHECKGOTO(mcclStrongStreamAcquire(planner->capturingGraph, &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream), result, failure);

    // userStream[0] waits on each userStream[i]...
    for (struct mcclMusaStreamList* l=planner->streams->next; l != nullptr; l = l->next) {
      MUSACHECKGOTO(musaEventRecord(comm->sharedRes->scratchEvent, l->stream), result, failure);
      MUSACHECKGOTO(musaStreamWaitEvent(launchStream, comm->sharedRes->scratchEvent, 0), result, failure);
    }
    bool capturing = mcclMusaGraphValid(planner->capturingGraph);
    // userStream[0] waits on deviceStream
    if (capturing) {
      /*using deviceStream for upLoadWork in graph mode,so we need to wait on deviceStream*/
      MCCLCHECKGOTO(mcclStreamWaitStream(launchStream, deviceStream, comm->sharedRes->scratchEvent), result, failure);
    }

    enum mcclImplicitOrder implicitOrder;
    musaError_t status = musaSuccess;
    MCCLCHECKGOTO(getImplicitOrder(&implicitOrder, capturing), result, failure);

    if (implicitOrder != mcclImplicitOrderNone) {
      // userStream[0] waits on per-device (context) launchOrder. Concurrent strong stream access is
      // required if this is a graph capture, non-captured cannot be concurrent because that would violate
      // deterministic program order of launches.
      bool concurrent = capturing;
      MCCLCHECKGOTO(mcclStrongStreamAcquire(planner->capturingGraph, &comm->context->launchOrder, concurrent, &launchOrder), result, failure);
      MCCLCHECKGOTO(mcclStreamWaitStream(launchStream, launchOrder, comm->sharedRes->scratchEvent), result, failure);
    }

    if (!persistent && comm->sharedRes->persistentRefs) status = musaEventQuery(comm->sharedRes->hostStream.serialEvent);
    if (persistent || mcclMusaLaunchBlocking || status == musaErrorNotReady) {
      // We have to launch host tasks to push proxy args. We are careful to only
      // do this if necessary since host tasks impose a high performance cost in MUSA.
      bool acquired = false;
      musaStream_t hostStream;
      for (struct mcclKernelPlan* plan=planHead; plan != nullptr; plan = plan->next) {
        if (plan->hasProxyOps) {
          if (!acquired) {
            acquired = true;
            MCCLCHECKGOTO(mcclStrongStreamAcquire(planner->capturingGraph, &comm->sharedRes->hostStream, /*concurrent=*/false, &hostStream), result, failure);
          }
          plan->isHostCbEnq = true;
          MUSACHECKGOTO(musaLaunchHostFunc(hostStream, hostStreamPlanCallback, plan), result, failure);
        }
      }
      if (acquired) {
        // Make to-be-launched kernels dependent on just-launched host stream tasks.
        MCCLCHECKGOTO(mcclStreamWaitStream(launchStream, hostStream, comm->sharedRes->scratchEvent), result, failure);
        MCCLCHECKGOTO(mcclStrongStreamRelease(planner->capturingGraph, &comm->sharedRes->hostStream, /*concurrent=*/false), result, failure);
      }
    }

    if (persistent) {
      // comm->sharedRes->persistentRefs += nPlans;
      // comm->localPersistentRefs += nPlans;
      // MCCLCHECKGOTO(mcclMusaGraphAddDestructor(planner->capturingGraph, persistentDestructor, (void*)planHead), result, failure);
    }
  }
failure:
  return result;
}

mcclResult_t mcclLaunchKernelBefore_NoUncapturedMusa(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  // This code is called after we've checked in to the intra-process barrier
  // but before launching the kernel. We are not allowed to call MUSA unless the
  // kernel launch is captured.
  MCCLCHECK(uploadWork(comm, plan));
  return mcclSuccess;
}

#if MUSART_VERSION >= 40300
// MCCL uses the "Remote" Mem Sync domain by default
MCCL_PARAM(MemSyncDomain, "MEM_SYNC_DOMAIN", musaLaunchMemSyncDomainRemote);
#endif

mcclResult_t mcclLaunchKernel(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  mcclResult_t ret = mcclSuccess;
  struct mcclKernelPlanner* planner = &comm->planner;
  int nChannels = countOneBits(plan->channelMask);
  void* sym = plan->kernelFn;
  dim3 grid = {(unsigned)nChannels, 1, 1};
  dim3 block = {(unsigned)plan->threadPerBlock, 1, 1};
  int smem = mcclShmemDynamicSize(comm->musaArch);
  musaStream_t launchStream = planner->streams->stream;

  MCCLCHECK(mcclProfilerStartKernelLaunchEvent(plan, launchStream));
  MCCL_EBPF_USDT_PROBE6(kernel_launch, comm->commHash, comm->rank, comm->opCount,
                        nChannels, block.x, plan->persistent);

  void* extra[] = {
    MU_LAUNCH_PARAM_BUFFER_POINTER, plan->kernelArgs,
    MU_LAUNCH_PARAM_BUFFER_SIZE, &plan->kernelArgsSize,
    MU_LAUNCH_PARAM_END
  };

  int driverVersion;
  MCCLCHECKGOTO(mcclMusaDriverVersion(&driverVersion), ret, do_return);

  MUfunction fn;
  MUSACHECKGOTO(musaGetFuncBySymbol(&fn, sym), ret, do_return);

  if (MUSART_VERSION >= 39380 && driverVersion >= 39380) {
  #if MUSART_VERSION >= 39380
    int compCap = comm->compCap;
    unsigned int clusterSize = (compCap >= 61) ? plan->cgaClusterSize : 0;

    MUlaunchConfig launchConfig = {0};
    MUlaunchAttribute launchAttrs[6] = {};
    int userEventAttr = -1;
    int attrs = 0;
    /* Cooperative Group Array (CGA)
     * On sm90 and later we have an extra level of hierarchy where we
     * can group together several blocks within the Grid, called
     * Thread Block Clusters.
     * Clusters enable multiple thread blocks running concurrently
     * across multiple SMs to synchronize and collaboratively fetch
     * and exchange data. A cluster of blocks are guaranteed to be
     * concurrently scheduled onto a group of SMs.
     * The maximum value is 8 and it must be divisible into the grid dimensions
     */
    if (clusterSize) {
      // Grid dimension must be divisible by clusterSize
      if (grid.x % clusterSize) clusterSize = 1;
      launchAttrs[attrs].id = MU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
      launchAttrs[attrs++].value.clusterDim = {clusterSize, 1, 1};
      launchAttrs[attrs].id = MU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE;
      launchAttrs[attrs++].value.clusterSchedulingPolicyPreference = MU_CLUSTER_SCHEDULING_POLICY_SPREAD;
    }
    #if MUSART_VERSION >= 40300
    if (compCap >= 61 && driverVersion >= 40300) {
      // Set the MCCL Mem Sync domain on MUSA 12.0 and later (sm90)
      launchAttrs[attrs].id = MU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN;
      launchAttrs[attrs++].value.memSyncDomain = (MUlaunchMemSyncDomain) mcclParamMemSyncDomain();
    }
    #endif
    #if MUSART_VERSION >= 40330
    enum mcclImplicitOrder implicitOrder;
    MCCLCHECKGOTO(getImplicitOrder(&implicitOrder, plan->persistent, driverVersion), ret, do_return);
    if (implicitOrder == mcclImplicitOrderLaunch || (plan->launchCompletionEvent != nullptr && driverVersion >= 40330)) {
      if (implicitOrder != mcclImplicitOrderLaunch) userEventAttr = attrs;
      launchAttrs[attrs].id = MU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT;
      // One launch attribute serves both the user and implicit launch ordering.
      planner->lastKernelLaunchEvent = plan->launchCompletionEvent
          ? plan->launchCompletionEvent : comm->sharedRes->launchEvent;
      launchAttrs[attrs].value.launchCompletionEvent.event = planner->lastKernelLaunchEvent;
      launchAttrs[attrs].value.launchCompletionEvent.flags = 0;
      attrs++;
    }
    if (plan->isSymColl && compCap >= 61 && driverVersion >= 40330) {
      launchAttrs[attrs].id = MU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
      launchAttrs[attrs].value.programmaticStreamSerializationAllowed = 1;
      attrs++;
    }
    #endif
    #if MUSART_VERSION >= 41300 && MUSART_VERSION < 50100
    if (compCap >= 71 && driverVersion >= 41300) {
      launchAttrs[attrs].id = MU_LAUNCH_ATTRIBUTE_MTLINK_UTIL_CENTRIC_SCHEDULING;
      launchAttrs[attrs].value.mtlinkUtilCentricScheduling = comm->config.mtlinkCentricSched;
      attrs++;
    }
    #endif
    launchConfig.gridDimX = grid.x;
    launchConfig.gridDimY = grid.y;
    launchConfig.gridDimZ = grid.z;
    launchConfig.blockDimX = block.x;
    launchConfig.blockDimY = block.y;
    launchConfig.blockDimZ = block.z;
    launchConfig.sharedMemBytes = smem;
    launchConfig.attrs = launchAttrs;
    launchConfig.numAttrs = attrs;
    launchConfig.hStream = launchStream;
    if (plan->launchCompletionEvent && (MUSART_VERSION < 40330 || driverVersion < 40330)) {
      WARN("MUSA launch-completion events unavailable; recording the user event before launch");
      MUSACHECKGOTO(musaEventRecord(plan->launchCompletionEvent, launchStream), ret, do_return);
    }
    {
      MUresult launchResult = pfn_muLaunchKernelEx(&launchConfig, fn, nullptr, extra);
      // Some MUSA drivers expose this attribute in headers but reject it at
      // runtime. A rejected launch has not executed. Retry only without the
      // user-event attribute, using NCCL's pre-launch event fallback. Never
      // remove an attribute required by implicit launch ordering.
      if (userEventAttr >= 0 && (launchResult == MUSA_ERROR_INVALID_VALUE ||
                                launchResult == MUSA_ERROR_NOT_SUPPORTED)) {
        WARN("MUSA driver rejected launch-completion events; recording the user event before launch");
        for (int i = userEventAttr; i + 1 < attrs; ++i) launchAttrs[i] = launchAttrs[i + 1];
        launchConfig.numAttrs = attrs - 1;
        MUSACHECKGOTO(musaEventRecord(plan->launchCompletionEvent, launchStream), ret, do_return);
        launchResult = pfn_muLaunchKernelEx(&launchConfig, fn, nullptr, extra);
      }
      if (launchResult != MUSA_SUCCESS) {
        WARN("muLaunchKernelEx failed with MUSA error %d", int(launchResult));
        ret = mcclUnhandledMusaError;
        goto do_return;
      }
    }
  #endif
  } else {
    // Standard kernel launch
    if (plan->launchCompletionEvent)
      MUSACHECKGOTO(musaEventRecord(plan->launchCompletionEvent, launchStream), ret, do_return);
    MUCHECKGOTO(muLaunchKernel(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, smem, launchStream, nullptr, extra), ret, do_return);
  }

do_return:
  MCCLCHECK(mcclProfilerStopKernelLaunchEvent(plan));
  MCCL_EBPF_USDT_PROBE4(kernel_launch_done, comm->commHash, comm->rank,
                        comm->opCount, ret);
  return ret;
}

mcclResult_t mcclLaunchKernelAfter_NoMusa(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  if (!plan->isHostCbEnq) {
    // we are not using the host stream for proxy ops and reclaimation submission, call
    // hostStreamPlanTask directly
    MCCLCHECK(hostStreamPlanTask(comm, plan));
  }
  return mcclSuccess;
}

namespace {
  struct KernelFinishCallback {
    struct mcclCommEventCallback base;
    uint32_t workFifoConsumed;
  };
  mcclResult_t KernelFinishCallback_fn(
      struct mcclComm* comm, struct mcclCommEventCallback* cb
    ) {
    struct KernelFinishCallback* me = (struct KernelFinishCallback*)cb;
    comm->workFifoConsumed = me->workFifoConsumed;
    MUSACHECK(musaEventDestroy(me->base.event));
    free(me);
    return mcclSuccess;
  }
}

mcclResult_t mcclLaunchFinish(struct mcclComm* comm) {
  struct mcclKernelPlanner* planner = &comm->planner;
  if (!mcclIntruQueueEmpty(&planner->planQueue)) {
    // Reset queue to empty without destroying plans since those will be sent
    // back to us for reclaiming via callbackQueue.
    mcclIntruQueueConstruct(&planner->planQueue);

    musaStream_t launchStream = planner->streams->stream; // First user stream gets launch
    musaStream_t deviceStream, launchOrder;
    musaEvent_t finishedEvent = comm->sharedRes->scratchEvent;
    MUSACHECK(musaEventRecord(finishedEvent, launchStream));

    if (comm->workFifoProduced - comm->workFifoProducedLastRecorded > comm->workFifoBytes/8) {
      comm->workFifoProducedLastRecorded = comm->workFifoProduced;
      struct KernelFinishCallback* cb;
      MCCLCHECK(mcclCalloc(&cb, 1));
      cb->base.event = finishedEvent;
      cb->base.fn = KernelFinishCallback_fn;
      cb->workFifoConsumed = comm->workFifoProduced;
      mcclIntruQueueEnqueue(&comm->eventCallbackQueue, &cb->base);
      // We just stole scratchEvent so must create a new one.
      MUSACHECK(musaEventCreateWithFlags(&comm->sharedRes->scratchEvent, musaEventDisableTiming));
    }

    // deviceStream waits on userStream[0]
    MCCLCHECK(mcclStrongStreamAcquiredWorkStream(planner->capturingGraph, &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream));

    // We know that deviceStream is strictly behind the launchStream because launchStream
    // synced with it before kernel launch. This allows us to to see deviceStream waiting
    // on launchStream as a fast-forward. When building MUSA graphs fast forwards should
    // be handled specially so as not to create graphs with a blowup in the number of edges.
    // So we could do this:
    //   MUSACHECK(musaStreamWaitEvent(deviceStream, finishedEvent, 0));
    // But instead we do:
    MCCLCHECK(mcclStreamAdvanceToEvent(planner->capturingGraph, deviceStream, finishedEvent));

    // Each userStream[i] waits on userStream[0]
    for (struct mcclMusaStreamList* l=planner->streams->next; l != nullptr; l = l->next) {
      MUSACHECK(musaStreamWaitEvent(l->stream, finishedEvent, 0));
    }
    bool capturing = mcclMusaGraphValid(planner->capturingGraph);
    if (capturing) {
      INFO(MCCL_GRAPH, "launch finish: graphId=%llu usageMode=%d deviceStream=%p",
           (unsigned long long)planner->capturingGraph.graphId,
           planner->capturingGraph.graphUsageMode, deviceStream);
    }
    enum mcclImplicitOrder implicitOrder;
    MCCLCHECK(getImplicitOrder(&implicitOrder, capturing));
    if (implicitOrder != mcclImplicitOrderNone) {
      // As in mcclLaunchPrepare, strong stream can be non-concurrent when non-captured.
      bool concurrent = capturing;
      // Incorporate launch event into per-device (context) launch order.
      MCCLCHECK(mcclStrongStreamAcquiredWorkStream(planner->capturingGraph, &comm->context->launchOrder, concurrent, &launchOrder));
      // If we don't have launch events (requires MUSA 12.3) then just use completion event (serialize execution).
      MUSACHECK(musaStreamWaitEvent(launchOrder, implicitOrder == mcclImplicitOrderLaunch
          ? (planner->lastKernelLaunchEvent ? planner->lastKernelLaunchEvent : comm->sharedRes->launchEvent)
          : finishedEvent));
      // Release launchOrder as acquired in mcclLaunchPrepare()
      MCCLCHECK(mcclStrongStreamRelease(planner->capturingGraph, &comm->context->launchOrder, concurrent));
    }
    // Release deviceStream as acquired in mcclLaunchPrepare()
    MCCLCHECK(mcclStrongStreamRelease(planner->capturingGraph, &comm->sharedRes->deviceStream, /*concurrent=*/false));
  }
  return mcclSuccess;
}

/*****************************************************************************/
/* Enqueueing system : computation of kernel and proxy operations parameters */
/*****************************************************************************/

static inline mcclResult_t getCollNetSupport(
    struct mcclComm* comm, struct mcclTaskColl* info, int* collNetSupport
  ) {
  // Translate mcclAvg and PreMulSum
  mcclRedOp_t netOp = info->opHost;
  if (info->opDev.op == mcclDevPreMulSum || info->opDev.op == mcclDevSumPostDiv) {
    netOp = mcclSum;
  }
  *collNetSupport = comm->config.collnetEnable;
  switch (info->func) {
  case mcclFuncAllReduce:
  case mcclFuncReduce:
  case mcclFuncReduceScatter:
    *collNetSupport &= comm->collNetSupportMatrix[netOp][info->datatype];
    break;
  default:
    break;
  }
  return mcclSuccess;
}

static void initCollCostTable(float** collCostTable) {
  float (*table)[MCCL_NUM_PROTOCOLS] = (float (*)[MCCL_NUM_PROTOCOLS])collCostTable;
  for (int a = 0; a < MCCL_NUM_ALGORITHMS; a++) {
    for (int p = 0; p < MCCL_NUM_PROTOCOLS; p++) {
      table[a][p] = MCCL_ALGO_PROTO_IGNORE;
    }
  }
}

// numPipeOps: number of pipelined ops. Can be greater than 1 in aggregation mode. Used to adjust latency.
static mcclResult_t updateCollCostTable(
    struct mcclComm* comm, struct mcclTaskColl* info, size_t nBytes,
    int collNetSupport, int mtlsSupport, int numPipeOps,
    float** collCostTable) {
  float (*table)[MCCL_NUM_PROTOCOLS] = (float (*)[MCCL_NUM_PROTOCOLS])collCostTable;

  if (comm->nRanks == 1) {
    table[MCCL_ALGO_RING][MCCL_PROTO_SIMPLE] = 0.0;
    return mcclSuccess;
  }

  for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) {
    if ((a == MCCL_ALGO_COLLNET_DIRECT || a == MCCL_ALGO_COLLNET_CHAIN) && collNetSupport != 1) continue;
    // CollNetDirect is only supported for up to 8 local GPUs
    if (a == MCCL_ALGO_COLLNET_DIRECT && comm->maxLocalRanks > MCCL_MAX_DIRECT_ARITY+1) continue;
    // Disable CollNet Chain for more than 8 local GPUs
    if (a == MCCL_ALGO_COLLNET_CHAIN && comm->maxLocalRanks > MCCL_MAX_DIRECT_ARITY+1) continue;
    if ((a == MCCL_ALGO_MTLS || a == MCCL_ALGO_MTLS_TREE) && (!mtlsSupport || (info->func != mcclFuncAllReduce && comm->localRanks > MCCL_MAX_MTLS_ARITY))) continue;
    if (a == MCCL_ALGO_MTLS && collNetSupport != 1 && comm->nNodes > 1) continue;
    /* Tree reduceScatter doesn't support scaling yet */
    if (a == MCCL_ALGO_PAT && info->func == mcclFuncReduceScatter
        && (info->opDev.op == mcclDevPreMulSum || info->opDev.op == mcclDevSumPostDiv)) continue;
    for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
      MCCLCHECK(mcclTopoGetAlgoTime(comm, info->func, a, p, nBytes, numPipeOps, &table[a][p]));
      // Relegate fp8 reduction trees of sufficient depth that they incur precision loss
      // to be least preferred.
      if (info->datatype == mcclFloat8e4m3 || info->datatype == mcclFloat8e5m2) {
        if (a == MCCL_ALGO_RING && comm->nRanks > 8) {
          table[a][p] *= 1024.0; // Any factor large enough to act as a partition between lossy and non-lossy algos.
        }
      }
    }
  }

  return mcclSuccess;
}

static mcclResult_t topoGetAlgoInfo(
    struct mcclComm* comm, struct mcclTaskColl* info, size_t nBytes,
    float** collCostTable, mcclSimInfo_t* simInfo
  ) {
  float (*table)[MCCL_NUM_PROTOCOLS] = (float (*)[MCCL_NUM_PROTOCOLS])collCostTable;

  // Filter after plugin tuning. Optional unavailable selections retain the
  // original table; mandatory ones must not silently choose a different algo.
  if (info->algMask) {
    bool available = false;
    for (int a = 0; a < MCCL_NUM_ALGORITHMS; ++a)
      for (int p = 0; p < MCCL_NUM_PROTOCOLS; ++p)
        if ((info->algMask & (1ull << (a*MCCL_NUM_PROTOCOLS+p))) && table[a][p] >= 0)
          available = true;
    if (!available && info->collConfig.forceAlgSelection) {
      WARN("%s: no available algorithm/protocol matches the per-call selection", mcclFuncToString(info->func));
      return mcclInvalidArgument;
    }
    if (available) {
      for (int a = 0; a < MCCL_NUM_ALGORITHMS; ++a)
        for (int p = 0; p < MCCL_NUM_PROTOCOLS; ++p)
          if (!(info->algMask & (1ull << (a*MCCL_NUM_PROTOCOLS+p)))) table[a][p] = MCCL_ALGO_PROTO_IGNORE;
    }
  }

  float minTime = 3600000000.0;
  int algorithm = info->algorithm = MCCL_ALGO_UNDEF;
  int protocol = info->protocol = MCCL_PROTO_UNDEF;
  for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) {
    for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
      if (table[a][p] == MCCL_ALGO_PROTO_IGNORE) continue;
      if (table[a][p] >= 0.0 && table[a][p] < minTime) {
        algorithm = a;
        protocol = p;
        minTime = table[a][p];
      }
    }
  }

  info->algorithm = algorithm;
  info->protocol = protocol;
  float time = minTime;

  // Yes, we are first assigning and then testing if protocol is sane, but that's OK in this case.
  // coverity[check_after_sink]
  if (info->algorithm == MCCL_ALGO_UNDEF || info->protocol == MCCL_PROTO_UNDEF) {
    char mcclAlgoEnvStr[1024] = "";
    char mcclProtoEnvStr[1024] = "";
    const char* algoEnv = mcclGetEnv("MCCL_ALGO");
    if (algoEnv) {
      snprintf(mcclAlgoEnvStr, 1023, " MCCL_ALGO was set to %s.", algoEnv);
    }
    const char* protoEnv = mcclGetEnv("MCCL_PROTO");
    if (protoEnv) {
      snprintf(mcclProtoEnvStr, 1023, " MCCL_PROTO was set to %s.", protoEnv);
    }
    WARN("Error : no algorithm/protocol available for function %s with datatype %s.%s%s", mcclFuncToString(info->func), mcclDatatypeToString(info->datatype), mcclAlgoEnvStr, mcclProtoEnvStr);
    return (algoEnv || protoEnv) ? mcclInvalidUsage : mcclInternalError;
  }
  if (simInfo) simInfo->estimatedTime = time;
  TRACE(MCCL_COLL, "%ld Bytes -> Algo %d proto %d time %f", nBytes, info->algorithm, info->protocol, time);

  const bool nativeChannelOp = info->func == mcclFuncAllReduce ||
      info->func == mcclFuncAllGather || info->func == mcclFuncReduceScatter ||
      info->func == mcclFuncBroadcast || info->func == mcclFuncReduce;
  // AllGather/Broadcast are byte-copy tasks after collTaskAppend. Reductions
  // are calibrated for FP32 sum. Tuner/per-call settings take precedence.
  // Multi-task groups retain the original policy; aggregated bytes must not
  // promote individually small collectives into the bandwidth profile.
  const bool calibratedType = (info->datatype == mcclFloat32 && info->opDev.op == mcclDevSum) ||
      info->func == mcclFuncAllGather || info->func == mcclFuncBroadcast;
  const bool useChannelPolicy = comm->autoCollChannelTarget > 0 && !comm->tuner &&
      !info->aggIsolate && comm->planner.nTasksColl == 1 && nativeChannelOp && calibratedType &&
      info->algorithm == MCCL_ALGO_RING && info->protocol == MCCL_PROTO_SIMPLE;
  const int baselineChannels = comm->autoCollChannelTarget > 0 ? comm->collChannels : comm->nChannels;
  // All calibrated native collectives use the common minimum-rank-MP bound.
  // Keep the physical pool at its calibrated width; this only limits the
  // work grid for a Ring/SIMPLE collective on a heterogeneous communicator.
  const bool limitChannelsToMPs = nativeChannelOp;
  int nc = mcclTuning::collectiveWorkChannels(baselineChannels, comm->nChannels,
      comm->autoCollChannelTarget, useChannelPolicy, nBytes, limitChannelsToMPs);
  if (useChannelPolicy && nBytes >= (size_t(4) << 20))
    TRACE(MCCL_TUNING, "Auto collective channels: %s bytes=%zu baseline=%d pool=%d MP-bound=%d selected=%d",
          mcclFuncToString(info->func), nBytes, baselineChannels, comm->nChannels,
          comm->autoCollChannelTarget, nc);
  int nt = comm->maxThreads[info->algorithm][info->protocol];
  int threadThreshold = comm->threadThresholds[info->algorithm][info->protocol];
  if (info->algorithm == MCCL_ALGO_COLLNET_DIRECT) {
    // CollNet channel tuning
    int ncSwitch = 16;
    bool flag = true;
    while (ncSwitch >= 1 && flag) {
      while ((flag = nBytes < nc*nt*comm->channels[0].collnetDirect.nHeads*threadThreshold) && nc > ncSwitch) {
        if (nc == ncSwitch+ncSwitch/2) threadThreshold /= 2;
        nc--;
      }
      ncSwitch /= 2;
    }
  } else if (info->algorithm == MCCL_ALGO_MTLS || info->algorithm == MCCL_ALGO_MTLS_TREE) {
    // MTLS should not need more than 16 channels to get peak BW.
    if (comm->nNodes > 1 && info->algorithm == MCCL_ALGO_MTLS) {
      nc = std::min(comm->mtlsChannels, comm->nChannels);
    } else {
      nc = comm->mtlsChannels;
    }
  } else {
    // Ring/Tree channel tuning
    while (nBytes < nc * nt * threadThreshold) {
      if (nc >= 2) nc--;
      else break;
    }
  }

  if (info->algorithm != MCCL_ALGO_MTLS && info->algorithm != MCCL_ALGO_MTLS_TREE &&
    info->algorithm != MCCL_ALGO_COLLNET_DIRECT) {
    while (nBytes < nc * nt * threadThreshold) {
      if (nt % 128 == 0) nt /= 2;
      else break;
    }
  }
  // TODO - Since we don't support nthreads ISA now, we do not use split barrier.
  // if (info->protocol == MCCL_PROTO_SIMPLE) {
  //   if (info->algorithm == MCCL_ALGO_RING) nt += WARP_SIZE; // Extra warp for sync
  //   // More threads or sync warps needed due to split thread model
  //   if (info->algorithm == MCCL_ALGO_TREE) nt += 4*WARP_SIZE;
  // }
  // TODO - End

  // TODO - Due to finish plan will increase the nThreadsPerBlock to MCCL_MIN_NTHREADS(which is defined as 128),
  // we need WA the AllBarrier issue here to increase the minimum threads to 128 also.
  // nt = nt/WARP_SIZE < 3 ? 3*WARP_SIZE : nt;
  nt = nt/WARP_SIZE < 4 ? 4*WARP_SIZE : nt;
  // TODO - End
  if (info->algorithm == MCCL_ALGO_TREE) nt = MCCL_MAX_NTHREADS; // Tree now uses all threads always.
  if (info->algorithm == MCCL_ALGO_PAT) nt = MCCL_MAX_NTHREADS;
  info->nMaxChannels = nc;
  info->nWarps = nt/WARP_SIZE;
  return mcclSuccess;
}

// Use the default topo-based tuner if tuner plugin is not successful.
// Call the plugin first. Let it set algo+proto, and/or nChannels.
// Then, topoGetAlgoInfo will set algo/proto if not set, then nChannels and nThreads based on algo/proto.
// Finally, nChannels will be overriden by the plugin setting.
static mcclResult_t getAlgoInfo(
    struct mcclComm* comm, struct mcclTaskColl* info,
    int collNetSupport, int mtlsSupport, int numPipeOps, mcclSimInfo_t* simInfo/* = NULL*/
  ) {
  size_t elementSize = mcclTypeSize(info->datatype);
  size_t nBytes = elementSize * mcclFuncMaxSendRecvCount(info->func, comm->nRanks, info->count);
  struct mcclReg* regSendBuf = NULL;
  struct mcclReg* regRecvBuf = NULL;
  int regBuff;
  bool isSendValid, isRecvValid;
  size_t sendbuffSize = elementSize * mcclFuncSendCount(info->func, comm->nRanks, info->count);
  size_t recvbuffSize = elementSize * mcclFuncRecvCount(info->func, comm->nRanks, info->count);
  info->algorithm = MCCL_ALGO_UNDEF;
  info->protocol = MCCL_PROTO_UNDEF;
  int nMaxChannels = 0;
  float collCostTable[MCCL_NUM_ALGORITHMS][MCCL_NUM_PROTOCOLS];
  initCollCostTable((float **)collCostTable);
  MCCLCHECK(updateCollCostTable(comm, info, nBytes, collNetSupport, mtlsSupport, numPipeOps, (float **)collCostTable));
  if (comm->tuner != NULL) {
    MCCLCHECK(mcclRegFind(comm, info->sendbuff, sendbuffSize, &regSendBuf));
    MCCLCHECK(mcclRegFind(comm, info->recvbuff, recvbuffSize, &regRecvBuf));
    MCCLCHECK(mcclRegLocalIsValid(regSendBuf, &isSendValid));
    MCCLCHECK(mcclRegLocalIsValid(regRecvBuf, &isRecvValid));
    regBuff = (regSendBuf && regRecvBuf && isSendValid && isRecvValid) || (mcclMusaGraphValid(comm->planner.capturingGraph) && mcclParamGraphRegister());
    MCCLCHECK(comm->tuner->getCollInfo(
          comm->tunerContext, info->func, nBytes,
          numPipeOps, (float **)collCostTable, MCCL_NUM_ALGORITHMS, MCCL_NUM_PROTOCOLS,
          regBuff, &nMaxChannels));
    MCCLCHECK(topoGetAlgoInfo(comm, info, nBytes, (float **)collCostTable, simInfo));
  } else {
    MCCLCHECK(topoGetAlgoInfo(comm, info, nBytes, (float **)collCostTable, simInfo));
    // MCCL_CTA_POLICY_EFFICIENCY requires user (non-symmetric) buffer registration (currently unsupported with MNMTL)
    if ((info->collConfig.CTAPolicy & MCCL_CTA_POLICY_EFFICIENCY) && !info->algMask && mcclGetEnv("MCCL_ALGO") == NULL && mcclGetEnv("MCCL_PROTO") == NULL && !comm->MNMTL) {
      // make algorithm selection based on buffer registration
      // there can be other specialized policies for algorithms and protocols pickup in the future
      MCCLCHECK(mcclRegFind(comm, info->sendbuff, sendbuffSize, &regSendBuf));
      MCCLCHECK(mcclRegFind(comm, info->recvbuff, recvbuffSize, &regRecvBuf));
      MCCLCHECK(mcclRegLocalIsValid(regSendBuf, &isSendValid));
      MCCLCHECK(mcclRegLocalIsValid(regRecvBuf, &isRecvValid));
      regBuff = (regSendBuf && regRecvBuf && isSendValid && isRecvValid) || (mcclMusaGraphValid(comm->planner.capturingGraph) && mcclParamGraphRegister());
      if (regBuff && (info->func == mcclFuncAllGather || info->func == mcclFuncReduceScatter)) {
        if ((comm->nNodes > 1 && collNetSupport && mtlsSupport) || (comm->nNodes == 1 && mtlsSupport)) {
          int recChannels;
          MCCLCHECK(mcclMtlsRegResourcesQuery(comm, info, &recChannels));
          if (recChannels <= info->nMaxChannels) {
            info->algorithm = MCCL_ALGO_MTLS;
            info->protocol = MCCL_PROTO_SIMPLE;
            info->nMaxChannels = recChannels;
            info->nWarps = comm->maxThreads[info->algorithm][info->protocol] / WARP_SIZE;
          }
        }
      }
    }
  }

  info->nMaxChannels = nMaxChannels == 0 ? info->nMaxChannels : nMaxChannels;
  if (info->collConfig.size) {
    int cap = std::min(comm->nChannels, info->collConfig.maxCTAs);
    if (info->algorithm == MCCL_ALGO_MTLS || info->algorithm == MCCL_ALGO_MTLS_TREE)
      cap = std::min(cap, std::min(comm->mtlsChannels, info->collConfig.mtlsCTAs));
    info->nMaxChannels = std::max(1, std::min(cap, std::max(int(info->nMaxChannels), info->collConfig.minCTAs)));
    INFO(MCCL_TUNING, "CollConfig %s algo=%s proto=%s channels=%d minCTAs=%d maxCTAs=%d CTAPolicy=%d tag=%llu",
         mcclFuncToString(info->func), mcclAlgoToString(info->algorithm), mcclProtoToString(info->protocol),
         int(info->nMaxChannels), info->collConfig.minCTAs, info->collConfig.maxCTAs, info->collConfig.CTAPolicy,
         (unsigned long long)info->collConfig.userProfilerTag);
  }
  return mcclSuccess;
}

MCCL_PARAM(MtlsTreeMaxChunkSize, "MTLSTREE_MAX_CHUNKSIZE", -2);

static mcclResult_t calcCollChunking(
    struct mcclComm* comm, struct mcclTaskColl* info, int nChannels, size_t nBytes,
    /*outputs*/uint32_t* outChunkSize, uint32_t* outDirectFlags, struct mcclProxyOp* proxyOp
  ) {
  mcclPattern_t pattern;
  size_t grainSize = mcclProtoGrainSize(info->protocol);

  switch (info->func) {
  case mcclFuncBroadcast:
    pattern = info->algorithm == MCCL_ALGO_TREE ? mcclPatternTreeDown : mcclPatternPipelineFrom;
    break;
  case mcclFuncReduce:
    pattern = info->algorithm == MCCL_ALGO_TREE ? mcclPatternTreeUp : mcclPatternPipelineTo;
    break;
  case mcclFuncReduceScatter:
    pattern =
      info->algorithm == MCCL_ALGO_PAT ? mcclPatternPatUp :
      info->algorithm == MCCL_ALGO_MTLS ? mcclPatternMtls :
      info->algorithm == MCCL_ALGO_COLLNET_DIRECT ? mcclPatternCollnetDirect :
      mcclPatternRing;
    break;
  case mcclFuncAllGather:
    pattern =
      info->algorithm == MCCL_ALGO_PAT ? mcclPatternPatDown :
      info->algorithm == MCCL_ALGO_MTLS ? mcclPatternMtls :
      info->algorithm == MCCL_ALGO_COLLNET_DIRECT ? mcclPatternCollnetDirect :
      mcclPatternRing;
    break;
  case mcclFuncAllReduce:
    pattern =
      info->algorithm == MCCL_ALGO_MTLS ? mcclPatternMtls :
      info->algorithm == MCCL_ALGO_MTLS_TREE ? mcclPatternMtlsTree :
      info->algorithm == MCCL_ALGO_COLLNET_DIRECT ? mcclPatternCollnetDirect :
      info->algorithm == MCCL_ALGO_COLLNET_CHAIN ? mcclPatternCollnetChain :
      info->algorithm == MCCL_ALGO_TREE ? mcclPatternTreeUpDown :
      mcclPatternRingTwice;
    break;
  default:
    WARN("Unknown pattern for collective %d algorithm %d", info->func, info->algorithm);
    return mcclInternalError;
  }

  int nstepsPerLoop, nchunksPerLoop;
  size_t loopOffset = 0;
  int stepSize   = comm->buffSizes[info->protocol]/MCCL_STEPS;
  if (info->protocol == MCCL_PROTO_SIMPLE && info->algorithm == MCCL_ALGO_RING) {
    // Root collectives keep the small step until each channel has enough work
    // to amortize the physical step. Multi-node chunk caps are applied below.
    const bool rootCollective = info->func == mcclFuncBroadcast ||
        info->func == mcclFuncReduce;
    const bool bandwidthOperation = info->func == mcclFuncAllReduce ||
        info->func == mcclFuncAllGather || info->func == mcclFuncReduceScatter ||
        rootCollective;
    stepSize = mcclTuning::simpleWorkStep(comm->autoTuning, bandwidthOperation,
        nBytes, nChannels, stepSize, MCCL_STEPS,
        rootCollective ? mcclTuning::RootSmallChunkThresholdMultiplier :
            mcclTuning::AutoSimpleThresholdMultiplier);
    TRACE(MCCL_TUNING, "Native tuning %d func %d bytes %zu channels %d effective step %d",
          comm->autoTuning, info->func, nBytes, nChannels, stepSize);
  }
  int chunkSteps = (info->protocol == MCCL_PROTO_SIMPLE && info->algorithm == MCCL_ALGO_RING) ? info->chunkSteps : 1;
  int sliceSteps = (info->protocol == MCCL_PROTO_SIMPLE && info->algorithm == MCCL_ALGO_RING) ? info->sliceSteps : 1;
  int chunkSize = stepSize*chunkSteps;
  int proxyStepSize = stepSize;
  if (info->protocol == MCCL_PROTO_LL) chunkSize /= 2;
  if (info->protocol == MCCL_PROTO_LL128) chunkSize = (chunkSize / MCCL_LL128_LINEELEMS) * MCCL_LL128_DATAELEMS;

  mcclTuning::Chunk rootPolicy = mcclTuning::rootCollectiveChunk(
      comm->nNodes,
      info->func == mcclFuncBroadcast || info->func == mcclFuncReduce,
      info->protocol == MCCL_PROTO_SIMPLE, chunkSize, chunkSteps, proxyStepSize);
  chunkSize = rootPolicy.bytes;
  proxyStepSize = rootPolicy.step;

  if (info->algorithm == MCCL_ALGO_COLLNET_DIRECT) {
    // Optimize chunkSize / nSteps
    while (nBytes / (nChannels * comm->channels[0].collnetDirect.nHeads * chunkSize) < comm->channels[0].collnetDirect.depth * 64 && chunkSize > 131072) chunkSize /= 2;
    while (nBytes / (nChannels * comm->channels[0].collnetDirect.nHeads * chunkSize) < comm->channels[0].collnetDirect.depth * 8 && chunkSize > 65536) chunkSize /= 2;
    while (nBytes / (nChannels * comm->channels[0].collnetDirect.nHeads * chunkSize) < comm->channels[0].collnetDirect.depth * 8 && chunkSize > 32768) chunkSize /= 2;
  } else if (info->algorithm == MCCL_ALGO_COLLNET_CHAIN) {
    stepSize = comm->buffSizes[MCCL_PROTO_SIMPLE] / MCCL_STEPS;
    chunkSize = std::min(256 * 1024, stepSize * chunkSteps);
    while (nBytes / (nChannels * chunkSize) < comm->channels[0].collnetChain.depth * 64 && chunkSize > 131072) chunkSize /= 2;
    while (nBytes / (nChannels * chunkSize) < comm->channels[0].collnetChain.depth * 8 && chunkSize > 65536) chunkSize /= 2;
    while (nBytes / (nChannels * chunkSize) < comm->channels[0].collnetChain.depth && chunkSize > 32768) chunkSize /= 2;
  } else if (info->algorithm == MCCL_ALGO_MTLS) {
    if ((info->regBufType & MCCL_MTLS_REG_BUFFER) && (info->func == mcclFuncAllGather || info->func == mcclFuncReduceScatter)) {
      chunkSize = comm->buffSizes[MCCL_PROTO_SIMPLE] / MCCL_STEPS;
    } else {
      int maxChunkSize = comm->mtlsChunkSize;
      if (comm->nNodes > 1 && comm->bandwidths[mcclFuncAllReduce][MCCL_ALGO_MTLS][MCCL_PROTO_SIMPLE] < 150) maxChunkSize = 32768;
      if (chunkSize > maxChunkSize) chunkSize = maxChunkSize;
      // Use uint64_t so that concurrentOps*chunkSize*X does not overflow.
      // However, nChannels * comm->channels[0].mtls.nHeads should easily fit in 32 bits.
      // coverity[overflow_before_widen]
      uint64_t concurrentOps = nChannels * comm->channels[0].mtls.nHeads;
      if ((nBytes < (64 * (concurrentOps * chunkSize))) && (chunkSize > 65536)) chunkSize = 65536;
      if ((nBytes < (8 * (concurrentOps * chunkSize))) && (chunkSize > 32768)) chunkSize = 32768;
      if ((nBytes < (2 * (concurrentOps * chunkSize))) && (chunkSize > 16384)) chunkSize = 16384;
    }
  } else if (info->algorithm == MCCL_ALGO_MTLS_TREE) {
    // Use uint64_t so that concurrentOps*chunkSize*X does not overflow.
    // However, nChannels * comm->channels[0].mtls.nHeads should easily fit in 32 bits.
    // coverity[overflow_before_widen]
    uint64_t concurrentOps = nChannels * comm->channels[0].mtls.nHeads;
    chunkSize = comm->mtlsChunkSize;
    int maxChunkSize = (int)mcclParamMtlsTreeMaxChunkSize();
    if (maxChunkSize == -2) maxChunkSize = comm->nNodes >= 4 ? 65536 : chunkSize;
    chunkSize = std::min(chunkSize, maxChunkSize);
    if ((nBytes < (32 * (concurrentOps * chunkSize))) && (chunkSize > 262144)) chunkSize = 262144;
    if ((nBytes < (16 * (concurrentOps * chunkSize))) && (chunkSize > 131072)) chunkSize = 131072;
    if ((nBytes < (4 * (concurrentOps * chunkSize))) && (chunkSize > 65536)) chunkSize = 65536;
    if ((nBytes < (1 * (concurrentOps * chunkSize))) && (chunkSize > 32768)) chunkSize = 32768;
  } else if (info->algorithm == MCCL_ALGO_TREE && info->protocol == MCCL_PROTO_LL128) {
    int nNodes = comm->nNodes;
    float ppn = comm->nRanks / (float)nNodes;
    float nstepsLL128 = 1+log2i(nNodes) + 0.1*ppn;
    // Yes, we are OK with the division on the left side of the < operand being integer.
    // coverity[integer_division]
    while (nBytes / (nChannels*chunkSize) < nstepsLL128*64/ppn && chunkSize > 131072) chunkSize /= 2;
    // coverity[integer_division]
    while (nBytes / (nChannels*chunkSize) < nstepsLL128*16/ppn && chunkSize > 32768) chunkSize /= 2;
  } else if (info->func == mcclFuncAllGather && info->algorithm == MCCL_ALGO_PAT) {
    while (chunkSize*nChannels*32 > nBytes && chunkSize > 65536) chunkSize /= 2;
  } else if (info->func == mcclFuncReduceScatter && info->algorithm == MCCL_ALGO_PAT) {
    while (chunkSize*nChannels*16 > nBytes && chunkSize > 65536) chunkSize /= 2;
  }

  // Compute directFlags of work struct.
  if (info->algorithm == MCCL_ALGO_COLLNET_DIRECT) {
    // Set direct direction for broadcast-gather (read or write)
    *outDirectFlags = (nBytes/nChannels <= 1024 * 4) ? MCCL_P2P_READ : MCCL_P2P_WRITE;
  } else {
    *outDirectFlags = 0;
  }

  // Compute nSteps for proxies
  chunkSize = chunkSize / grainSize * grainSize; // align chunkSize to multiple grainSize
  switch (pattern) {
  case mcclPatternTreeUp:
  case mcclPatternTreeDown:
  case mcclPatternTreeUpDown:
  case mcclPatternPatUp:
  case mcclPatternPatDown:
  case mcclPatternPipelineFrom:
  case mcclPatternPipelineTo:
  case mcclPatternCollnetChain:
    nstepsPerLoop = nchunksPerLoop = 1;
    break;
  case mcclPatternMtls:
    nstepsPerLoop = 1; nchunksPerLoop = comm->channels[0].mtls.nHeads;
    loopOffset = nChannels * chunkSize * comm->channels[0].mtls.headRank;
    break;
  case mcclPatternCollnetDirect:
    nstepsPerLoop = 1; nchunksPerLoop = comm->channels[0].collnetDirect.nHeads;
    loopOffset = nChannels * chunkSize * comm->channels[0].collnetDirect.headRank;
    break;
  case mcclPatternRing:
    nstepsPerLoop = comm->nRanks-1; nchunksPerLoop = comm->nRanks;
    break;
  case mcclPatternRingTwice:
    nstepsPerLoop = 2*(comm->nRanks-1); nchunksPerLoop = comm->nRanks;
    break;
  case mcclPatternMtlsTree:
    nstepsPerLoop = 1; nchunksPerLoop = comm->channels[0].mtls.nHeads;
    break;
  default:
    WARN("Unknown pattern %d", pattern);
    return mcclInternalError;
  }

  // Compute nSteps for proxies
  size_t loopSize = size_t(nChannels)*nchunksPerLoop*chunkSize;
  int nLoops = (int)DIVUP(nBytes, loopSize);
  memset(proxyOp, 0, sizeof(*proxyOp));
  proxyOp->regAddrMode = mcclProxyRegAddrNone;
  proxyOp->nsteps = nstepsPerLoop * nLoops * chunkSteps;
  proxyOp->sliceSteps = sliceSteps;
  proxyOp->chunkSteps = chunkSteps;
  proxyOp->chunkSize = chunkSize;
  proxyOp->sliceSize = chunkSize / chunkSteps * sliceSteps;
  proxyOp->loopSize = loopSize;
  proxyOp->loopOffset = loopOffset;
  proxyOp->protocol = info->protocol;
  proxyOp->dtype = info->datatype;
  proxyOp->algorithm = info->algorithm;
  if (info->opDev.op == mcclDevPreMulSum || info->opDev.op == mcclDevSumPostDiv) {
    proxyOp->redOp = mcclSum; // Network sees avg as sum
  } else {
    proxyOp->redOp = info->opHost;
  }
  proxyOp->pattern = pattern;
  proxyOp->coll = info->func;
  proxyOp->collAPI = info->func;
  proxyOp->root = info->root;
  proxyOp->isOneRPN = comm->isOneRPN;
  // This is used by P2P to reduce the receive buffer size. We don't use it in collectives
  // because some protocols need to transmit more than the total size, plus they sometimes
  // round up
  proxyOp->nbytes = proxyStepSize*sliceSteps;

  if (info->regBufType & MCCL_NET_REG_BUFFER) {
    proxyOp->reg = 1;
    if (info->algorithm == MCCL_ALGO_COLLNET_DIRECT || info->algorithm == MCCL_ALGO_MTLS || info->algorithm == MCCL_ALGO_COLLNET_CHAIN) {
      if (proxyOp->isOneRPN) {
        proxyOp->nsteps = 1;
        proxyOp->loopOffset = 0;
        proxyOp->sendbuff = (uint8_t*)info->sendbuff;
        proxyOp->sendMhandle = info->sendMhandle;
      } else {
        if (info->func == mcclFuncAllGather || info->func == mcclFuncReduceScatter) {
          proxyOp->nbytes = nBytes / nchunksPerLoop;
          proxyOp->loopSize = proxyOp->loopSize / nchunksPerLoop;
          proxyOp->loopOffset = 0;
          if (info->func == mcclFuncAllGather) {
            proxyOp->sendbuff = (uint8_t*)info->sendbuff;
            proxyOp->sendMhandle = info->sendMhandle;
          }
        } else {
          proxyOp->sendbuff = (uint8_t*)info->recvbuff;
          proxyOp->sendMhandle = info->recvMhandle;
        }
      }
    } else if (info->algorithm == MCCL_ALGO_RING) {
      if (proxyOp->isOneRPN && info->func == mcclFuncAllGather) {
        proxyOp->chunkSize = MCCL_MAX_NET_SIZE;
        proxyOp->sliceSize = MCCL_MAX_NET_SIZE;
        proxyOp->chunkSteps = 1;
        proxyOp->sliceSteps = 1;
        proxyOp->loopSize = size_t(nChannels) * nchunksPerLoop * proxyOp->chunkSize;
        proxyOp->nsteps = DIVUP(nBytes, proxyOp->loopSize) * nstepsPerLoop;
        proxyOp->loopOffset = 0;
      }
    } else {
      WARN("Net registration invalid algorithm %s", mcclAlgoToString(info->algorithm));
      return mcclInternalError;
    }

    proxyOp->recvMhandle = info->recvMhandle;
    proxyOp->recvbuff = (uint8_t*)info->recvbuff;
    proxyOp->nbytes = nBytes;
  } else {
    proxyOp->reg = 0;
  }

  if (pattern == mcclPatternCollnetDirect || pattern == mcclPatternMtls) {
    proxyOp->specifics.collnetDirect.nNodes = comm->nNodes;
    proxyOp->specifics.collnetDirect.node = comm->node;
    if (info->func == mcclFuncAllGather || info->func == mcclFuncReduceScatter) {
      proxyOp->specifics.collnetDirect.sizePerRank = info->count*mcclTypeSize(info->datatype);
    }
  }

  if (pattern == mcclPatternPatUp || pattern == mcclPatternPatDown) {
    proxyOp->nbytes = DIVUP(nBytes, nChannels);
  }

  // Set peer count hints used by network plugin
  switch (proxyOp->pattern) {
  case mcclPatternRing:
  case mcclPatternRingTwice:
  case mcclPatternPipelineFrom:
  case mcclPatternPipelineTo:
  case mcclPatternPatUp:
  case mcclPatternPatDown:
    proxyOp->nPeers = 1;
    break;
  case mcclPatternTreeUp:
  case mcclPatternTreeDown:
  case mcclPatternTreeUpDown:
  case mcclPatternMtlsTree:
    proxyOp->nPeers = (MCCL_MAX_TREE_ARITY - 1) * 2;
    break;
  case mcclPatternCollnetChain:
  case mcclPatternCollnetDirect:
  case mcclPatternMtls:
  case mcclPatternProfiler:
    // Peer count hints unused
    break;
  case mcclPatternSend:
  case mcclPatternRecv:
  default:
    WARN("Unknown pattern %d", pattern);
    return mcclInternalError;
  }

  *outChunkSize = proxyOp->chunkSize;
  return mcclSuccess;
}

static mcclResult_t hostToDevRedOp(
    mcclDevRedOpFull *opFull, mcclRedOp_t op, mcclDataType_t datatype, mcclComm *comm
  ) {
  union {
    int8_t   i8; uint8_t   u8;
    int32_t i32; uint32_t u32;
    int64_t i64; uint64_t u64;
    __half f16; float f32; double f64;
    #if defined(__MUSA_BF16_TYPES_EXIST__)
      __mt_bfloat16 bf16;
    #endif
    #if defined(__mt_fp8_TYPES_EXIST__)
      __mt_fp8_storage_t f8;
    #endif
    void *ptr;
  };
  u64 = 0;
  opFull->scalarArgIsPtr = false;
  opFull->proxyOp = op;

  int nbits = 8*mcclTypeSize(datatype);
  if (nbits <= 0) return mcclInvalidArgument;
  uint64_t allBits = uint64_t(-1)>>(64-nbits);
  uint64_t signBit = allBits^(allBits>>1);
  bool datatype_signed = false;

  switch (int(op)) {
  case mcclSum:  opFull->op = mcclDevSum;  break;
  case mcclProd: opFull->op = mcclDevProd; break;
  case mcclMin:
  case mcclMax:
    opFull->op = mcclDevMinMax;
    opFull->scalarArg = 0;
    // The xormask used by mcclFuncMinMax<[u]int> is the XOR of the sign bit
    // for signed (opposed to unsigned) types and all the bits for max (opposed to min).
    if (datatype==mcclInt8 || datatype==mcclInt32 || datatype==mcclInt64) {
      opFull->scalarArg ^= signBit;
    }
    opFull->scalarArg ^= (op == mcclMax) ? allBits : 0;
    break;
  case mcclAvg:
    switch ((int)datatype) {
    case mcclInt8:  case mcclInt32:  case mcclInt64:
      datatype_signed = true;
      // no break, we want to fall through...
    case mcclUint8: case mcclUint32: case mcclUint64:
      opFull->op = mcclDevSumPostDiv;
      u64 = comm->nRanks<<1 | datatype_signed;
      break;
    #if defined(__mt_fp8_TYPES_EXIST__)
    case mcclFloat8e4m3:
      opFull->op = mcclDevPreMulSum;
      f8 = __musa_cvt_float_to_fp8(float(1.0/comm->nRanks), __MT_SATFINITE, __MT_E4M3);
      break;
    case mcclFloat8e5m2:
      opFull->op = mcclDevPreMulSum;
      f8 = __musa_cvt_float_to_fp8(float(1.0/comm->nRanks), __MT_SATFINITE, __MT_E5M2);
      break;
    #endif
    case mcclFloat16:
      opFull->op = mcclDevPreMulSum;
      f16 = __float2half(float(1.0/comm->nRanks)); // __double2half not supported pre MUSA 11.x
      break;
    #if defined(__MUSA_BF16_TYPES_EXIST__)
    case mcclBfloat16:
      opFull->op = mcclDevPreMulSum;
      bf16 = __float2bfloat16(float(1.0/comm->nRanks));
      break;
    #endif
    case mcclFloat32:
      opFull->op = mcclDevPreMulSum;
      f32 = float(1.0/comm->nRanks);
      break;
    case mcclFloat64:
      opFull->op = mcclDevPreMulSum;
      f64 = 1.0/comm->nRanks;
      break;
    }
    opFull->scalarArgIsPtr = false;
    opFull->scalarArg = u64;
    break;
  default: // user created
    int ix = int(mcclUserRedOpMangle(comm, op)) - int(mcclNumOps);
    mcclUserRedOp *user = &comm->userRedOps[ix];
    if (datatype != user->datatype) {
      WARN("Data type supplied to user-created mcclRedOp_t does not match type "
           "given to reduction operation");
      return mcclInvalidArgument;
    }
    *opFull = user->opFull;
    break;
  }
  return mcclSuccess;
}

static mcclResult_t mcclPlannerSetCapturingGraph(struct mcclComm* comm, struct mcclInfo* info) {
  struct mcclKernelPlanner *planner = &comm->planner;
  if (info->stream != planner->streamRecent || planner->streams == nullptr) {
    planner->streamRecent = info->stream;
    struct mcclMusaStreamList* l = planner->streams;
    while (true) {
      if (l == nullptr) { // Got to the end, this must be a new stream.
        struct mcclMusaGraph graph;
        MCCLCHECK(mcclMusaGetCapturingGraph(&graph, info->stream, comm->config.graphUsageMode));
        if (mcclMusaGraphValid(graph) && comm->config.graphUsageMode == 0) {
          INFO(MCCL_ENV,
               "Comm config graphUsageMode is 0 but the user is capturing a graph. "
               "Graph capture is allowed, but graph mixing is disabled.");
        }
        if (planner->streams != nullptr && !mcclMusaGraphSame(planner->capturingGraph, graph)) {
          WARN("Streams given to a communicator within a MCCL group must either be all uncaptured or all captured by the same graph.");
          return mcclInvalidUsage;
        }
        planner->capturingGraph = graph; // C++ struct assignment
        // Add stream to list
        l = mcclMemoryStackAlloc<struct mcclMusaStreamList>(&comm->memScoped);
        l->stream = info->stream;
        l->next = planner->streams;
        planner->streams = l;
        break;
      }
      if (l->stream == info->stream)
        break; // Already seen stream.
      l = l->next;
    }
  }
  return mcclSuccess;
}

static mcclResult_t p2pTaskAppend(
    struct mcclComm* comm,
    struct mcclInfo* info,
    mcclFunc_t coll,
    mcclFunc_t collAPI,
    void* buff,
    size_t count,
    mcclDataType_t datatype,
    int peer) {
  struct mcclKernelPlanner *planner = &comm->planner;

  // Determine peer and basic parameters.
  ssize_t nBytes = count*mcclTypeSize(datatype);
  bool isSendNotRecv = coll == mcclFuncSend;

  // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
  mcclGroupCommJoin(comm, mcclGroupTaskTypeCollective);
  info->coll = coll;
  // Set capturing graph. Called here so that profiler can emit a group API event with this information
  MCCLCHECK(mcclPlannerSetCapturingGraph(comm, info));
  bool isGraphCaptured = mcclMusaGraphValid(planner->capturingGraph);
  MCCLCHECK(mcclProfilerStartGroupApiEvent(info, isGraphCaptured));
  MCCLCHECK(mcclProfilerRecordGroupApiEventState(mcclProfilerGroupStartApiStop));

  MCCLCHECK(mcclProfilerStartP2pApiEvent(info, isGraphCaptured));

  struct mcclTaskP2p* p2p = mcclMemoryPoolAlloc<struct mcclTaskP2p>(&comm->memPool_mcclTaskP2p, &comm->memPermanent);
  p2p->func = coll;
  p2p->collAPI = collAPI;
  p2p->buff = buff;
  p2p->count = count;
  p2p->datatype = datatype;
  p2p->root = peer;
  p2p->bytes = nBytes;
  // Initialize on every pool allocation; only the selection input keeps the
  // original Scatter size. Actual bytes still drive protocol/transfer steps.
  p2p->tuningBytes = collAPI == mcclFuncScatter ? info->count * mcclTypeSize(datatype) : nBytes;
  p2p->launchCompletionEvent = info->collConfig.launchCompletionEvent;
  p2p->profilerTag = info->collConfig.userProfilerTag;
  p2p->eActivationMask = mcclProfilerApiState.eActivationMask;
  p2p->groupApiEventHandle = mcclProfilerApiState.groupApiEventHandle;
  p2p->p2pApiEventHandle = mcclProfilerApiState.p2pApiEventHandle;
  mcclIntruQueueEnqueue(
    isSendNotRecv ? &planner->peers[peer].sendQueue : &planner->peers[peer].recvQueue,
    p2p);
  planner->nTasksP2p += 1;
  if (isSendNotRecv)
    planner->nTasksP2pSend += 1;
  else
    planner->nTasksP2pRecv += 1;

  // Mark channels that need pre-connect
  if (comm->rank != peer) {
    // Do not stop after the first operation for this peer: a narrower AllToAll
    // or Scatter may be followed by a SendRecv that selects more channels.
    // hasSeen is per-connector and also shared across split comms, so scanning
    // again only connects the channels that are still missing.
    int round = 0;
    while (peer != (isSendNotRecv ? comm->p2pSchedule[round].sendRank
                                  : comm->p2pSchedule[round].recvRank)) {
      round += 1;
    }
    uint8_t base = mcclP2pChannelBaseForRound(comm, round);
    int nConnectChannels = mcclP2pPreconnectChannelsForApi(comm, p2p->collAPI);
    for (int c=0; c < nConnectChannels; c++) {
      int channelId = mcclP2pChannelForPart(comm->p2pnChannels, base, c);
      if (isSendNotRecv) {
        if (comm->channels[channelId].peers[peer]->send[1].hasSeen == 0) { // P2P uses only 1 connector
          // The send/recv connector is shared among split shared comms. Set
          // hasSeen before connecting to avoid duplicate setup when grouped
          // send/recv operations use different split comms.
          comm->channels[channelId].peers[peer]->send[1].hasSeen = 1;
          comm->channels[channelId].peers[peer]->send[1].p2pOnly = 1;
          comm->connectSend[peer] |= (1UL<<channelId);
          mcclGroupCommPreconnect(comm);
        }
      } else {
        if (comm->channels[channelId].peers[peer]->recv[1].hasSeen == 0) { // P2P uses only 1 connector
          comm->channels[channelId].peers[peer]->recv[1].hasSeen = 1;
          comm->channels[channelId].peers[peer]->recv[1].p2pOnly = 1;
          comm->connectRecv[peer] |= (1UL<<channelId);
          mcclGroupCommPreconnect(comm);
        }
      }
    }
  }
  mcclProfilerStopP2pApiEvent();
  return mcclSuccess;
}

static mcclResult_t collTaskAppend(
    struct mcclComm* comm,
    struct mcclInfo* info,
    struct mcclDevRedOpFull opDev) {
  struct mcclKernelPlanner *planner = &comm->planner;

  // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
  mcclGroupCommJoin(info->comm, mcclGroupTaskTypeCollective);
  // Set capturing graph. Called here so that profiler can emit a group API event with this information
  MCCLCHECK(mcclPlannerSetCapturingGraph(comm, info));
  bool isGraphCaptured = mcclMusaGraphValid(planner->capturingGraph);
  MCCLCHECK(mcclProfilerStartGroupApiEvent(info, isGraphCaptured));
  MCCLCHECK(mcclProfilerRecordGroupApiEventState(mcclProfilerGroupStartApiStop));
  MCCLCHECK(mcclProfilerStartCollApiEvent(info, isGraphCaptured));

  struct mcclTaskColl* t = mcclMemoryPoolAlloc<struct mcclTaskColl>(&comm->memPool_mcclTaskColl, &comm->memPermanent);
  t->func = info->coll;
  t->sendbuff = info->sendbuff;
  t->recvbuff = info->recvbuff;
  t->count = info->count;
  t->root = info->root;
  t->datatype = info->datatype;
  size_t elementSize = mcclTypeSize(t->datatype);
  if (t->func == mcclFuncAllGather || t->func == mcclFuncBroadcast) {
    t->count *= elementSize;
    t->datatype = mcclInt8;
    elementSize = 1;
  }
  t->trafficBytes = t->count*elementSize*mcclFuncTrafficPerByte(t->func, comm->nRanks);
  t->opHost = info->op;
  t->opDev = opDev; // C++ struct assignment
  t->chunkSteps = info->chunkSteps;
  t->sliceSteps = info->sliceSteps;
  t->eActivationMask = mcclProfilerApiState.eActivationMask;
  t->collConfig = info->collConfig;
  t->aggIsolate = mcclCollConfigIsolate(&info->collConfig) ||
      info->collConfig.CTAPolicy != comm->config.CTAPolicy;
  t->collConfig.minCTAs = mcclCollConfigResolve(mcclParamMinCTAs(), info->collConfig.minCTAs,
      comm->config.minCTAs, 1, MAXCHANNELS);
  t->collConfig.maxCTAs = mcclCollConfigResolve(mcclParamMaxCTAs(),
      std::min(info->collConfig.maxCTAs, comm->config.maxCTAs), comm->config.maxCTAs, 1, MAXCHANNELS);
  if (t->collConfig.minCTAs > t->collConfig.maxCTAs) t->collConfig.minCTAs = 1;
  t->collConfig.mtlsCTAs = mcclCollConfigResolve(mcclParamMtlsChannels(), info->collConfig.mtlsCTAs,
      comm->config.mtlsCTAs, 1, MAXCHANNELS);
  t->collConfig.cgaClusterSize = mcclCollConfigResolve(mcclParamCGAClusterSize(), info->collConfig.cgaClusterSize,
      comm->config.cgaClusterSize, 0, 8);
  // Strings/lists are caller-owned and cannot be referenced at GroupEnd.
  MCCLCHECK(mcclCollConfigAlgMask(&info->collConfig, info->coll, &t->algMask));
  t->collConfig.algSelection = nullptr;
  t->collConfig.ext = nullptr;
  t->groupApiEventHandle = mcclProfilerApiState.groupApiEventHandle;
  t->collApiEventHandle = mcclProfilerApiState.collApiEventHandle;

  planner->nTasksColl += 1;
  mcclTaskCollSorterInsert(&planner->collSorter, t, t->trafficBytes);

  mcclProfilerStopCollApiEvent();
  return mcclSuccess;
}

static mcclResult_t ceCollTaskAppend(
    struct mcclComm* comm,
    struct mcclInfo* info,
    struct mcclDevrWindow* sendWin,
    struct mcclDevrWindow* recvWin,
    struct mcclDevRedOpFull opDev) {
  const bool transferGraphSupported = mcclCeTransferGraphSupported();
  const bool allGatherGraphSupported = mcclCeAllGatherGraphSupported();
  const size_t allGatherChunkBytes = info->count * mcclTypeSize(info->datatype);
  const bool allGatherInplace = info->coll == mcclFuncAllGather &&
      mcclCeAllGatherIsInplace(info->sendbuff, info->recvbuff,
                               allGatherChunkBytes, comm->rank);
  struct mcclKernelPlanner *planner = &comm->planner;

  // Queue base CE init (shared sync window) on the first CE collective call.
  // The mcclIntruQueueEmpty guard prevents duplicate queueing within a group.
  if (comm->ceColl.baseUCSymReadyPtr == NULL && mcclIntruQueueEmpty(&comm->ceInitTaskQueue)) {
    struct mcclCeInitTask* ceTask;
    MCCLCHECK(mcclCalloc(&ceTask, 1));
    ceTask->comm = comm;
    ceTask->type = mcclCeInitTaskTypeBase;
    mcclIntruQueueEnqueue(&comm->ceInitTaskQueue, ceTask);
    mcclGroupCommJoin(comm, mcclGroupTaskTypeSymRegister);
  }

  // Queue AllReduce graph init lazily: only when AllReduce CE is first used and
  // the MUSA Graph atomic API is available (pfn_muGraphCreate may be nullptr when
  // the driver version doesn't expose those entry points).
  if (info->coll == mcclFuncAllReduce
      && comm->ceAllreduceColl.graphExec == nullptr
      && !comm->ceAllreduceColl.graphInitQueued
      && pfn_muGraphCreate != nullptr
      && pfn_muGraphAddMemAtomicValueNode != nullptr) {
    struct mcclCeInitTask* ceTask;
    MCCLCHECK(mcclCalloc(&ceTask, 1));
    ceTask->comm = comm;
    ceTask->type = mcclCeInitTaskTypeAllReduce;
    mcclIntruQueueEnqueue(&comm->ceInitTaskQueue, ceTask);
    comm->ceAllreduceColl.graphInitQueued = true;
    mcclGroupCommJoin(comm, mcclGroupTaskTypeSymRegister);
  }

  // Queue ReduceScatter graph init lazily: same rationale as AllReduce above.
  if (info->coll == mcclFuncReduceScatter
      && comm->ceReduceScatterColl.graphExec == nullptr
      && !comm->ceReduceScatterColl.graphInitQueued
      && pfn_muGraphCreate != nullptr
      && pfn_muGraphAddMemAtomicValueNode != nullptr) {
    struct mcclCeInitTask* ceTask;
    MCCLCHECK(mcclCalloc(&ceTask, 1));
    ceTask->comm = comm;
    ceTask->type = mcclCeInitTaskTypeReduceScatter;
    mcclIntruQueueEnqueue(&comm->ceInitTaskQueue, ceTask);
    comm->ceReduceScatterColl.graphInitQueued = true;
    mcclGroupCommJoin(comm, mcclGroupTaskTypeSymRegister);
  }

  if (info->coll == mcclFuncAlltoAll
      && comm->ceAlltoallColl.graphExec == nullptr
      && !comm->ceAlltoallColl.graphInitQueued
      && transferGraphSupported) {
    struct mcclCeInitTask* ceTask;
    MCCLCHECK(mcclCalloc(&ceTask, 1));
    ceTask->comm = comm;
    ceTask->type = mcclCeInitTaskTypeAlltoAll;
    mcclIntruQueueEnqueue(&comm->ceInitTaskQueue, ceTask);
    comm->ceAlltoallColl.graphInitQueued = true;
    mcclGroupCommJoin(comm, mcclGroupTaskTypeSymRegister);
  }

  if (info->coll == mcclFuncAllGather
      && !allGatherInplace
      && comm->ceAllgatherColl.graphExec == nullptr
      && !comm->ceAllgatherColl.graphInitQueued
      && allGatherGraphSupported) {
    struct mcclCeInitTask* ceTask;
    MCCLCHECK(mcclCalloc(&ceTask, 1));
    ceTask->comm = comm;
    ceTask->type = mcclCeInitTaskTypeAllGather;
    mcclIntruQueueEnqueue(&comm->ceInitTaskQueue, ceTask);
    comm->ceAllgatherColl.graphInitQueued = true;
    mcclGroupCommJoin(comm, mcclGroupTaskTypeSymRegister);
  }

  if (info->coll == mcclFuncAllGather
      && allGatherInplace
      && comm->ceAllgatherInplaceColl.graphExec == nullptr
      && !comm->ceAllgatherInplaceColl.graphInitQueued
      && allGatherGraphSupported) {
    struct mcclCeInitTask* ceTask;
    MCCLCHECK(mcclCalloc(&ceTask, 1));
    ceTask->comm = comm;
    ceTask->type = mcclCeInitTaskTypeAllGatherInplace;
    mcclIntruQueueEnqueue(&comm->ceInitTaskQueue, ceTask);
    comm->ceAllgatherInplaceColl.graphInitQueued = true;
    mcclGroupCommJoin(comm, mcclGroupTaskTypeSymRegister);
  }

  // Must be in thread local group before tasks can be alloc'd in `comm->memScoped`.
  mcclGroupCommJoin(info->comm, mcclGroupTaskTypeCollective);
  MCCLCHECK(mcclPlannerSetCapturingGraph(comm, info));
  struct mcclTaskColl* t = mcclMemoryPoolAlloc<struct mcclTaskColl>(&comm->memPool_mcclTaskColl, &comm->memPermanent);

  t->func = info->coll;
  t->sendbuff = info->sendbuff;
  t->recvbuff = info->recvbuff;
  t->count = info->count;
  t->root = info->root;
  t->datatype = info->datatype;
  size_t elementSize = mcclTypeSize(t->datatype);
  if (t->func == mcclFuncAllGather || t->func == mcclFuncBroadcast) {
    t->count *= elementSize;
    t->datatype = mcclInt8;
    elementSize = 1;
  }
  t->trafficBytes = t->count*elementSize*mcclFuncTrafficPerByte(t->func, comm->nRanks);
  t->opHost = info->op;
  t->opDev = opDev; // C++ struct assignment
  t->chunkSteps = info->chunkSteps;
  t->sliceSteps = info->sliceSteps;
  t->eActivationMask = __atomic_load_n(&mcclProfilerEventMask, __ATOMIC_RELAXED);
  t->sendWin = sendWin;
  t->recvWin = recvWin;
  t->sendcounts = info->sendcounts;
  t->recvcounts = info->recvcounts;
  t->global_sdispls = info->global_sdispls;
  t->rdispls = info->rdispls;
  mcclIntruQueueEnqueue(&planner->collCeTaskQueue, t);

  return mcclSuccess;
}

static mcclResult_t rmaTaskAppend(struct mcclComm* comm, struct mcclInfo* info) {
  struct mcclKernelPlanner *planner = &comm->planner;
  const void* srcBuff = info->sendbuff;

  if (!comm->symmetricSupport) {
    WARN("One-sided RMA requires symmetric memory support in this communicator.");
    return mcclInvalidUsage;
  }
  if (info->ctx != 0) {
    WARN("%s: context %d is invalid (must be 0)", info->opName, info->ctx);
    return mcclInvalidArgument;
  }
  if (info->sigIdx != 0) {
    WARN("%s: signal index %d is invalid (must be 0)", info->opName, info->sigIdx);
    return mcclInvalidArgument;
  }
  if (info->flags != 0) {
    WARN("%s: flags %u is invalid (must be 0)", info->opName, info->flags);
    return mcclInvalidArgument;
  }

  struct mcclDevrWindow* peerWinHost = NULL;
  struct mcclDevrWindow* srcWinHost = NULL;
  size_t srcWinOffset = 0;

  if (info->coll == mcclFuncPutSignal) {
    if (info->peerWin == NULL || srcBuff == NULL) {
      WARN("mcclPutSignal: localbuff and peerWin must be non-null");
      return mcclInvalidArgument;
    }

    struct mcclWindow_vidmem* peerWinDevHost = NULL;
    MCCLCHECK(mcclShadowPoolToHost(&comm->devrState.shadows, info->peerWin, &peerWinDevHost));
    peerWinHost = (struct mcclDevrWindow*)peerWinDevHost->winHost;
    if (peerWinHost == NULL || !(peerWinHost->winFlags & MCCL_WIN_COLL_SYMMETRIC)) {
      WARN("mcclPutSignal: peerWin is not a valid symmetric window");
      return mcclInvalidArgument;
    }

    MCCLCHECK(mcclDevrFindWindow(comm, srcBuff, &srcWinHost));
    if (srcWinHost == NULL || !(srcWinHost->winFlags & MCCL_WIN_COLL_SYMMETRIC)) {
      WARN("mcclPutSignal: localbuff is not in a valid symmetric window");
      return mcclInvalidArgument;
    }

    size_t eltSize = mcclTypeSize(info->datatype);
    size_t bytes = info->count * eltSize;
    srcWinOffset = (const char*)srcBuff - (const char*)srcWinHost->userPtr;
    if (srcWinOffset + bytes > srcWinHost->size) {
      WARN("mcclPutSignal: source range exceeds registered window");
      return mcclInvalidArgument;
    }
    if (info->peerWinOffset + bytes > peerWinHost->size) {
      WARN("mcclPutSignal: destination range exceeds peer window");
      return mcclInvalidArgument;
    }
  } else if (info->coll == mcclFuncSignal) {
    if (info->count != 0) {
      WARN("mcclSignal: count must be 0");
      return mcclInvalidArgument;
    }
  } else if (info->coll == mcclFuncWaitSignal) {
    if (info->signalDescs == NULL || info->nDesc <= 0) {
      WARN("mcclWaitSignal: invalid arguments");
      return mcclInvalidArgument;
    }
    for (int i = 0; i < info->nDesc; ++i) {
      if (info->signalDescs[i].peer < 0 || info->signalDescs[i].peer >= comm->nRanks) {
        WARN("mcclWaitSignal: descriptor %d has invalid peer %d", i, info->signalDescs[i].peer);
        return mcclInvalidArgument;
      }
      if (info->signalDescs[i].opCnt <= 0) {
        WARN("mcclWaitSignal: descriptor %d has invalid opCnt %d", i, info->signalDescs[i].opCnt);
        return mcclInvalidArgument;
      }
      if (info->signalDescs[i].sigIdx != 0) {
        WARN("mcclWaitSignal: descriptor %d has invalid sigIdx %d (must be 0)", i, info->signalDescs[i].sigIdx);
        return mcclInvalidArgument;
      }
      if (info->signalDescs[i].ctx != 0) {
        WARN("mcclWaitSignal: descriptor %d has invalid context %d (must be 0)", i, info->signalDescs[i].ctx);
        return mcclInvalidArgument;
      }
    }
  }

  if (!comm->rmaState.rmaCeState.initialized && mcclIntruQueueEmpty(&comm->rmaCeInitTaskQueue)) {
    struct mcclRmaCeInitTask* ceTask = nullptr;
    MCCLCHECK(mcclCalloc(&ceTask, 1));
    ceTask->comm = comm;
    mcclIntruQueueEnqueue(&comm->rmaCeInitTaskQueue, ceTask);
    mcclGroupCommJoin(comm, mcclGroupTaskTypeSymRegister);
  }
  if ((mcclRmaPluginRequested() || comm->sharedRes->ginState.ginType == MCCL_NET_DEVICE_GIN_PROXY || comm->nNodes > 1) &&
      !comm->rmaState.rmaProxyState.connected) {
    MCCLCHECK(mcclRmaProxyConnectOnce(comm));
  }
  comm->rmaState.initialized = true;

  mcclGroupCommJoin(info->comm, mcclGroupTaskTypeCollective);
  MCCLCHECK(mcclPlannerSetCapturingGraph(comm, info));

  if (info->coll == mcclFuncWaitSignal) {
    struct mcclTaskRma* t = mcclMemoryPoolAlloc<struct mcclTaskRma>(&comm->memPool_mcclTaskRma, &comm->memPermanent);
    t->func = mcclFuncWaitSignal;
    t->ctx = 0;
    t->signalMode = MCCL_SIGNAL;
    t->npeers = info->nDesc;
    t->peers = mcclMemoryStackAlloc<int>(&comm->memScoped, info->nDesc);
    t->nsignals = mcclMemoryStackAlloc<int>(&comm->memScoped, info->nDesc);
    t->signalIdxs = mcclMemoryStackAlloc<int>(&comm->memScoped, info->nDesc);
    for (int i = 0; i < info->nDesc; ++i) {
      t->peers[i] = info->signalDescs[i].peer;
      t->nsignals[i] = info->signalDescs[i].opCnt;
      t->signalIdxs[i] = info->signalDescs[i].sigIdx;
    }
    t->eActivationMask = __atomic_load_n(&mcclProfilerEventMask, __ATOMIC_RELAXED);
    planner->nTasksRma++;
    mcclIntruQueueEnqueue(&planner->rmaTaskQueues[t->ctx], t);
  } else {
    size_t eltSize = mcclTypeSize(info->datatype);
    size_t totalBytes = info->count * eltSize;
    const size_t chunkSize = 1ULL << 30;
    int numChunks = (info->coll == mcclFuncPutSignal && totalBytes > chunkSize)
        ? (int)((totalBytes + chunkSize - 1) / chunkSize) : 1;

    for (int chunkIdx = 0; chunkIdx < numChunks; ++chunkIdx) {
      size_t chunkOffset = (size_t)chunkIdx * chunkSize;
      size_t chunkBytes = (chunkIdx == numChunks - 1) ? (totalBytes - chunkOffset) : chunkSize;
      struct mcclTaskRma* t = mcclMemoryPoolAlloc<struct mcclTaskRma>(&comm->memPool_mcclTaskRma, &comm->memPermanent);

      t->func = info->coll;
      t->srcBuff = srcBuff ? (const char*)srcBuff + chunkOffset : NULL;
      t->srcWinOffset = srcWinOffset + chunkOffset;
      t->srcWinHost = srcWinHost;
      t->count = eltSize == 0 ? 0 : chunkBytes / eltSize;
      t->datatype = info->datatype;
      t->bytes = chunkBytes;
      t->ctx = info->ctx;
      t->peer = info->root;
      t->signalIdx = info->sigIdx;
      t->peerWinOffset = info->peerWinOffset + chunkOffset;
      t->peerWinHost = peerWinHost;
      t->signalMode = (chunkIdx == numChunks - 1) ? MCCL_SIGNAL : MCCL_SIGNAL_NONE;
      t->eActivationMask = __atomic_load_n(&mcclProfilerEventMask, __ATOMIC_RELAXED);

      planner->nTasksRma++;
      mcclIntruQueueEnqueue(&planner->rmaTaskQueues[t->ctx], t);
    }
  }

  return mcclSuccess;
}

// Converts `info` to a task and adds it to `comm->planner`. The exception is with
// single rank communicators, collectives are issued as `mcclMemcpyAsync`s and
// thus don't need a task.
static mcclResult_t taskAppend(struct mcclComm* comm, struct mcclInfo* info) {
  mcclFunc_t collAPI = info->coll;
  if (info->collConfig.size == 0) MCCLCHECK(mcclParseCollConfig(nullptr, &info->collConfig));
  info->collConfig.CTAPolicy = mcclCollConfigCTAPolicy(info->collConfig.CTAPolicy,
      comm->config.CTAPolicy, mcclParamCtaPolicy() != MCCL_CONFIG_UNDEF_INT);
  // P2P-based collectives have no general-collective algorithm to select.
  uint64_t ignoredMask;
  MCCLCHECK(mcclCollConfigAlgMask(&info->collConfig, info->coll, &ignoredMask));
  if (info->collConfig.launchCompletionEvent && info->count != 0) {
    mcclGroupCommJoin(comm, mcclGroupTaskTypeCollective);
    if (comm->planner.userLaunchEvent) {
      WARN("Only one collective launchCompletionEvent per communicator is supported in a group");
      return mcclInvalidUsage;
    }
    comm->planner.userLaunchEvent = info->collConfig.launchCompletionEvent;
  }

  if (info->coll == mcclFuncSend || info->coll == mcclFuncRecv) {
    MCCLCHECK(p2pTaskAppend(comm, info, info->coll, collAPI, (void*)info->recvbuff, info->count, info->datatype, info->root));
  } else if (info->coll == mcclFuncPutSignal || info->coll == mcclFuncSignal || info->coll == mcclFuncWaitSignal) {
    MCCLCHECK(rmaTaskAppend(comm, info));
  } else {
    // Empty collectives can be discarded.
    if (info->count == 0) return mcclSuccess;

    if (info->datatype == mcclFloat8e4m3 || info->datatype == mcclFloat8e5m2) {
      if (comm->minCompCap < 31 && info->coll != mcclFuncAllGather && info->coll != mcclFuncBroadcast && info->coll != mcclFuncAlltoAll && info->coll != mcclFuncAlltoAllv && info->coll != mcclFuncScatter && info->coll != mcclFuncGather) {
        WARN("FP8 reduction support begins with sm90 capable devices.");
        return mcclInvalidArgument;
      }
    }

    // Copy reduction op state from op handle into info struct here since the
    // op handle may be destroyed before mcclGroupEnd().
    struct mcclDevRedOpFull opDev;
    MCCLCHECK(hostToDevRedOp(&opDev, info->op, info->datatype, comm));

    if (comm->nRanks == 1) {
      const void* src = info->sendbuff;
      void* dst = info->recvbuff;
      size_t count = info->count;
      if (info->coll == mcclFuncAlltoAllv) {
        // AllToAllv uses a placeholder count. Resolve the self transfer in element units.
        if (info->sendcounts == nullptr || info->recvcounts == nullptr ||
            info->sendcounts[0] != info->recvcounts[0]) {
          WARN("AllToAllv requires matching send and receive counts for a single rank");
          return mcclInvalidArgument;
        }
        count = info->sendcounts[0];
        if (count == 0) return mcclSuccess;
        if (src == nullptr || dst == nullptr || info->global_sdispls == nullptr ||
            info->rdispls == nullptr) {
          WARN("AllToAllv requires buffers and displacements for a nonempty transfer");
          return mcclInvalidArgument;
        }
        const size_t eltSize = mcclTypeSize(info->datatype);
        src = static_cast<const char*>(src) + info->global_sdispls[0] * eltSize;
        dst = static_cast<char*>(dst) + info->rdispls[0] * eltSize;
      }
      if (info->collConfig.launchCompletionEvent)
        MUSACHECK(musaEventRecord(info->collConfig.launchCompletionEvent, info->stream));
      MCCLCHECK(mcclLaunchOneRank(dst, src, count, opDev, info->datatype, info->stream));
      return mcclSuccess;
    } else {
      struct mcclDevrWindow* sendWin;
      struct mcclDevrWindow* recvWin;
      mcclDevrFindWindow(comm, info->sendbuff, &sendWin);
      mcclDevrFindWindow(comm, info->recvbuff, &recvWin);
      bool ceImplemented = mcclCeImplemented(info->coll, info->op, info->datatype);

      // Append CE collective task if CE is supported and requested by user.
      // For ReduceScatter and AlltoAllv, recvbuff is a local output buffer (not symmetric);
      // only sendWin needs the MCCL_WIN_COLL_SYMMETRIC flag.
      // Pull-mode AllGather/AlltoAll read peer send windows into local recvbuff,
      // so recvbuff does not need to be a registered symmetric window there.
      bool ceWindowOk;
      if (info->coll == mcclFuncReduceScatter || info->coll == mcclFuncAlltoAllv) {
        ceWindowOk = sendWin != nullptr && (sendWin->winFlags & MCCL_WIN_COLL_SYMMETRIC);
      } else if (mcclCeUsePullMode() &&
                 (info->coll == mcclFuncAllGather || info->coll == mcclFuncAlltoAll) &&
                 info->sendbuff != info->recvbuff) {
        ceWindowOk = sendWin != nullptr && (sendWin->winFlags & MCCL_WIN_COLL_SYMMETRIC);
      } else {
        ceWindowOk = sendWin != nullptr && recvWin != nullptr &&
                     (sendWin->winFlags & recvWin->winFlags & MCCL_WIN_COLL_SYMMETRIC);
      }
      // The graph-atomic AllReduce implementation accumulates directly in
      // sendBuff. Out-of-place AllReduce must use the regular kernel path.
      const bool ceBufferLayoutOk = info->coll != mcclFuncAllReduce ||
                                    info->sendbuff == info->recvbuff;
      bool ceCandidateOk = comm->symmetricSupport && comm->nNodes == 1 && ceWindowOk &&
                           (info->collConfig.CTAPolicy & MCCL_CTA_POLICY_ZERO) && ceImplemented &&
                           !mcclCollConfigIsolate(&info->collConfig) &&
                           ceBufferLayoutOk;
      if (!ceBufferLayoutOk) {
        INFO(MCCL_COLL, "CE AllReduce fallback to kernel: out-of-place layout sendbuff %p recvbuff %p rank %d nRanks %d count %ld datatype %d",
             info->sendbuff, info->recvbuff, comm->rank, comm->nRanks,
             (long)info->count, info->datatype);
      }
      if (!ceCandidateOk && comm->symmetricSupport && comm->nNodes == 1 && ceImplemented) {
        TRACE(MCCL_INIT, "CE candidate rejected coll %d rank %d symmetricSupport %d nNodes %d hasSendWin %d hasRecvWin %d ceWindowOk %d ceBufferLayoutOk %d CTAPolicy %d zeroPolicy %d ceImplemented %d",
              info->coll, comm->rank, comm->symmetricSupport, comm->nNodes, sendWin != nullptr, recvWin != nullptr, ceWindowOk,
              ceBufferLayoutOk, comm->config.CTAPolicy, MCCL_CTA_POLICY_ZERO, ceImplemented);
      }
      if (ceCandidateOk) {
        MCCLCHECK(ceCollTaskAppend(comm, info, sendWin, recvWin, opDev));
      }
      // Append kernel-based collective
      else {
        if (info->coll == mcclFuncAlltoAll) {
          for (int r=0; r<comm->nRanks; r++) {
            MCCLCHECK(p2pTaskAppend(comm, info, mcclFuncSend, collAPI, (void*)((char*)info->sendbuff+r*info->count*mcclTypeSize(info->datatype)), info->count, info->datatype, r));
            MCCLCHECK(p2pTaskAppend(comm, info, mcclFuncRecv, collAPI, (void*)((char*)info->recvbuff+r*info->count*mcclTypeSize(info->datatype)), info->count, info->datatype, r));
          }
        } else if (info->coll == mcclFuncAlltoAllv) {
          size_t eltSize = mcclTypeSize(info->datatype);
          for (int r=0; r<comm->nRanks; r++) {
            int sdispl_idx = comm->rank * comm->nRanks + r;
            if (info->sendcounts[r] > 0) {
              MCCLCHECK(p2pTaskAppend(comm, info, mcclFuncSend, collAPI,
                (void*)((char*)info->sendbuff + info->global_sdispls[sdispl_idx]*eltSize),
                info->sendcounts[r], info->datatype, r));
            }
            if (info->recvcounts[r] > 0) {
              MCCLCHECK(p2pTaskAppend(comm, info, mcclFuncRecv, collAPI,
                (void*)((char*)info->recvbuff + info->rdispls[r]*eltSize),
                info->recvcounts[r], info->datatype, r));
            }
          }
        } else if (info->coll == mcclFuncGather){
          size_t offset = 0;
          MCCLCHECK(p2pTaskAppend(comm, info, mcclFuncSend, collAPI, (void*)info->sendbuff, info->count, info->datatype, info->root));
          if (comm->rank == info->root) {
            for (int r=0; r<comm->nRanks; r++) {
              void* buff = (void*)((char*)info->recvbuff + offset);
              MCCLCHECK(p2pTaskAppend(comm, info, mcclFuncRecv, collAPI, buff, info->count, info->datatype, r));
              offset += info->count * mcclTypeSize(info->datatype);
            }
          }
        } else if (info->coll == mcclFuncScatter) {
          size_t offset = 0;
          // Segment fan-out is useful for single-node MTLink, where the
          // device executes tagged segments with the legacy half-block path.
          // Use roughly 16MiB per segment and cap at 32: fixed 32-way
          // splitting over-fragments small Scatter messages.  Keep
          // multi-node NET Scatter as one work per peer because its proxy
          // round symmetry is different.
          const size_t scatterBytes = info->count * mcclTypeSize(info->datatype);
          const int kScatterSegments = mcclTuning::scatterSegments(comm->nNodes, scatterBytes,
              isMp32LocalP2p(comm), isMp31LocalP2p20MiB(comm) && mcclParamChunkSize() == 0);
          size_t segmentCount = divUp(info->count, (size_t)kScatterSegments);
          if (comm->rank == info->root) {
            for (int r = 0; r < comm->nRanks; r++) {
              size_t peerOffset = 0;
              for (int s = 0; s < kScatterSegments && peerOffset < info->count * mcclTypeSize(info->datatype); s++) {
                size_t count = std::min(segmentCount, info->count - s * segmentCount);
                void* buff = (void*)((char*)info->sendbuff + offset + peerOffset);
                MCCLCHECK(p2pTaskAppend(comm, info, mcclFuncSend, collAPI, buff, count, info->datatype, r));
                peerOffset += count * mcclTypeSize(info->datatype);
              }
              offset += info->count * mcclTypeSize(info->datatype);
            }
          }
          size_t recvOffset = 0;
          for (int s = 0; s < kScatterSegments && recvOffset < info->count * mcclTypeSize(info->datatype); s++) {
            size_t count = std::min(segmentCount, info->count - s * segmentCount);
            MCCLCHECK(p2pTaskAppend(comm, info, mcclFuncRecv, collAPI,
                                    (void*)((char*)info->recvbuff + recvOffset), count,
                                    info->datatype, info->root));
            recvOffset += count * mcclTypeSize(info->datatype);
          }
        } else {
          MCCLCHECK(collTaskAppend(comm, info, opDev));
        }
      }
    }
  }

  return mcclSuccess;
}

mcclResult_t mcclEnqueueCheck(struct mcclInfo* info) {
  // Early-out on invalid or revoked communicator
  mcclResult_t ret = CommCheck(info->comm, info->opName, "comm");
  if (ret != mcclSuccess) return mcclGroupErrCheck(ret);
  if (info->comm->revokedFlag) {
    WARN("%s: communicator was revoked", info->opName);
    return mcclGroupErrCheck(mcclInvalidUsage);
  }
  // Profiler - If a group API event has already started, update the profilerGroupDepth so that the depth
  // updates correctly for implicit mcclGroupStartInternal and mcclGroupEndInternal calls
  if (mcclProfilerApiState.profilerGroupDepth > 0) {
    mcclProfilerApiState.profilerGroupDepth++;
  }
  MCCLCHECK(mcclGroupStartInternal());
  ret = mcclSuccess;
  int devOld = -1;
  // Check whether communicator is ready to communicate
  MCCLCHECKGOTO(mcclCommEnsureReady(info->comm), ret, fail);

  if (info->comm->checkPointers) {
    MUSACHECKGOTO(musaGetDevice(&devOld), ret, fail);
    MUSACHECKGOTO(musaSetDevice(info->comm->musaDev), ret, fail);
  }
  MCCLCHECKGOTO(ArgsCheck(info), ret, fail);
  MCCLCHECKGOTO(AlignmentCheck(info), ret, fail);

  INFO(MCCL_COLL,"%s: opCount %lx sendbuff %p recvbuff %p count %zu datatype %d op %d root %d comm %p [nranks=%d] stream %p",
        info->opName, info->comm->opCount, info->sendbuff, info->recvbuff, info->count,
        info->datatype, info->op, info->root, info->comm, info->comm->nRanks, info->stream);
  TRACE_CALL("mccl%s(%" PRIx64 ",%" PRIx64 ",%zu,%d,%d,%d,%p,%p)", info->opName, reinterpret_cast<int64_t>(info->sendbuff), reinterpret_cast<int64_t>(info->recvbuff), info->count, info->datatype, info->op, info->root, info->comm, info->stream);

  MCCLCHECKGOTO(taskAppend(info->comm, info), ret, fail);

exit:
  if (devOld != -1) MUSACHECK(musaSetDevice(devOld));
  mcclGroupErrCheck(ret);
  MCCLCHECK(mcclGroupEndInternal());
  /* if depth is 1, mcclGroupEndInternal() will trigger group ops. The state can change
   * so we have to check state here. */
  if (info->comm && !info->comm->config.blocking) { MCCLCHECK(mcclCommGetAsyncError(info->comm, &ret)); }
  return ret;
fail:
  if (info->comm && !info->comm->config.blocking) (void) mcclCommSetAsyncError(info->comm, ret);
  goto exit;
}

MCCL_API(mcclResult_t, mcclRedOpCreatePreMulSum, mcclRedOp_t *op, void *scalar, mcclDataType_t datatype, mcclScalarResidence_t residence, mcclComm_t comm);
mcclResult_t mcclRedOpCreatePreMulSum(mcclRedOp_t *op, void *scalar, mcclDataType_t datatype, mcclScalarResidence_t residence, mcclComm_t comm) {
  MCCLCHECK(CommCheck(comm, "mcclRedOpCreatePreMulSum", "comm"));
  /* join init thread before creating PreMulSum op. */
  MCCLCHECK(mcclCommEnsureReady(comm));

  if (comm->userRedOpFreeHead == comm->userRedOpCapacity) {
    // double capacity and resize
    int cap = 2*comm->userRedOpCapacity;
    if (cap < 4) cap = 4;
    mcclUserRedOp *ops = new mcclUserRedOp[cap];
    if (comm->userRedOpCapacity > 0)
      std::memcpy(ops, comm->userRedOps, comm->userRedOpCapacity*sizeof(mcclUserRedOp));
    for(int ix=comm->userRedOpCapacity; ix < cap; ix++)
      ops[ix].freeNext = ix + 1;
    delete[] comm->userRedOps;
    comm->userRedOps = ops;
    comm->userRedOpCapacity = cap;
  }
  // pop from free list
  int ix = comm->userRedOpFreeHead;
  mcclUserRedOp *user = &comm->userRedOps[ix];
  comm->userRedOpFreeHead = user->freeNext;

  user->freeNext = -1; // allocated
  user->datatype = datatype;
  user->opFull.op = mcclDevPreMulSum;
  if (residence == mcclScalarHostImmediate) {
    int size = mcclTypeSize(datatype);
    if (size < 1) return mcclInternalError;
    user->opFull.scalarArgIsPtr = false;
    std::memcpy(&user->opFull.scalarArg, scalar, size);
  } else {
    user->opFull.scalarArgIsPtr = true;
    user->opFull.scalarArg = reinterpret_cast<uint64_t>(scalar);
  }
  *op = mcclRedOp_t(int(mcclNumOps) + ix);
  *op = mcclUserRedOpMangle(comm, *op);
  TRACE_CALL("mcclRedOpCreatePreMulSum(%d,%p,%d,%d,%p)", *op, scalar, datatype, residence, comm);
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclRedOpDestroy, mcclRedOp_t op, mcclComm_t comm);
mcclResult_t mcclRedOpDestroy(mcclRedOp_t op, mcclComm_t comm) {
  if (0 <= int(op) && int(op) < int(mcclNumOps)) {
    WARN("mcclRedOpDestroy : operator is a MCCL builtin.");
    return mcclInvalidArgument;
  }
  // int(mcclMaxRedOp) < int(op) will always be false due to the sizes of
  // the datatypes involved, and that's by design.  We keep the check though
  // just as a reminder.
  // coverity[result_independent_of_operands]
  if (int(op) < 0 || int(mcclMaxRedOp) < int(op)) {
    WARN("mcclRedOpDestroy :  operator is garbage.");
    return mcclInvalidArgument;
  }
  if (comm == NULL) {
    WARN("mcclRedOpDestroy : invalid communicator passed.");
    return mcclInvalidArgument;
  }

  int ix = int(mcclUserRedOpMangle(comm, op)) - int(mcclNumOps);
  if (comm->userRedOpCapacity <= ix || comm->userRedOps[ix].freeNext != -1) {
    WARN("mcclRedOpDestroy : operator unknown to this communicator.");
    return mcclInvalidArgument;
  }
  // push to free list
  comm->userRedOps[ix].freeNext = comm->userRedOpFreeHead;
  comm->userRedOpFreeHead = ix;
  TRACE_CALL("mcclRedOpDestroy(%d,%p)", op, comm);
  return mcclSuccess;
}
