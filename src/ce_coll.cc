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

#include "comm.h"
#include "register_inline.h"
#include <musa.h>
#include "musawrap.h"
#include "ce_coll.h"
#include "alloc.h"
#include "bootstrap.h"
#include "param.h"

enum mcclCeTransferGraphNodeIdx {
  kCeTransferNodeLocalBarrier = 0,
  kCeTransferNodeWaitReady = 1,
  kCeTransferNodeTransfer = 2,
  kCeTransferNodeCompleteSignal = 3,
  kCeTransferNodeWaitFinish = 4,
  kCeTransferGraphNodeCount = 5
};

// Static constant for graph synchronization
static const uint64_t GRAPH_SYNC_VALUE = 1;
// Number of graph nodes per rank in MUSA Graph-based CE reduce collectives
static constexpr int kCeReduceCollSubnodes = 8;

// Static constants for intra-batch synchronization to improve CE collective performance with large scale
// Frequency of intra-batch synchronization
static const uint32_t CE_COLL_INTRA_BATCH_SYNC_FREQ = 8;
// Message threshold for intra-batch synchronization
static const uint64_t CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD = 512*1024*1024;

enum mcclCeTransferMode {
  mcclCeTransferModePush = 0,
  mcclCeTransferModePull = 1
};

MCCL_PARAM(CeUsePullMode, "CE_USE_PULL_MODE", 1);
// AllGather already has a CE batch-transfer implementation. Keep the newer
// graph-transfer optimization opt-in until it is safe on all supported DDKs.
MCCL_PARAM(CeAllGatherGraphEnable, "CE_ALLGATHER_GRAPH_ENABLE", 0);

bool mcclCeUsePullMode() {
  int64_t mode = mcclParamCeUsePullMode();
  if (mode == mcclCeTransferModePush) return false;
  if (mode == mcclCeTransferModePull) return true;
  WARN("Invalid MCCL_CE_USE_PULL_MODE=%lld, defaulting to pull", (long long)mode);
  return true;
}

// Forward declarations for graph-based CE collective init functions defined later in this file
static mcclResult_t mcclCeAllReduceInit(struct mcclComm* comm);
static mcclResult_t mcclCeReduceScatterInit(struct mcclComm* comm);
static mcclResult_t mcclCeAllGatherInit(struct mcclComm* comm);
static mcclResult_t mcclCeAllGatherInplaceInit(struct mcclComm* comm);
static mcclResult_t mcclCeAlltoAllInit(struct mcclComm* comm);

bool mcclCeTransferGraphSupported() {
  return pfn_muGraphCreate != nullptr &&
         pfn_muGraphDestroy != nullptr &&
         pfn_muGraphInstantiate != nullptr &&
         pfn_muGraphExecDestroy != nullptr &&
         pfn_muGraphAddMemAtomicValueNode != nullptr &&
         pfn_muGraphAddMemWaitWriteNode != nullptr &&
         pfn_muGraphAddMemTransferNode != nullptr &&
         pfn_muGraphExecMemWaitWriteNodeSetParams != nullptr &&
         pfn_muGraphExecMemTransferNodeSetParams != nullptr;
}

bool mcclCeAllGatherGraphSupported() {
  return mcclParamCeAllGatherGraphEnable() != 0 && mcclCeTransferGraphSupported();
}

bool mcclCeAllGatherIsInplace(const void* sendBuff, const void* recvBuff,
                              size_t chunkBytes, int rank) {
  if (sendBuff == nullptr || recvBuff == nullptr || rank < 0) return false;
  return sendBuff == static_cast<const uint8_t*>(recvBuff) +
                         static_cast<size_t>(rank) * chunkBytes;
}

static void mcclCeRecordError(mcclResult_t* ret, mcclResult_t next) {
  if (*ret == mcclSuccess && next != mcclSuccess) *ret = next;
}

static void mcclCeRecordMuError(mcclResult_t* ret, MUresult err) {
  if (err != MUSA_SUCCESS) {
    const char* errStr = "unknown";
    if (pfn_muGetErrorString != nullptr) (void)pfn_muGetErrorString(err, &errStr);
    WARN("Musa failure %d '%s'", err, errStr);
    if (*ret == mcclSuccess) *ret = mcclUnhandledMusaError;
  }
}

template <typename Coll>
static mcclResult_t mcclCeTransferGraphFinalize(struct mcclComm* comm, Coll& coll) {
  mcclResult_t ret = mcclSuccess;
  bool wasInit = (coll.baseUCSymReadyPtr != nullptr);

  if (coll.graphExec) {
    mcclCeRecordMuError(&ret, pfn_muGraphExecDestroy(coll.graphExec));
    coll.graphExec = nullptr;
  }
  if (coll.graph) {
    mcclCeRecordMuError(&ret, pfn_muGraphDestroy(coll.graph));
    coll.graph = nullptr;
  }
  if (coll.syncWin && coll.syncWin->vidmem) {
    mcclCeRecordError(&ret, mcclCommWindowDeregister(comm, coll.syncWin->vidmem));
  }
  if (coll.baseUCSymReadyPtr) {
    mcclCeRecordError(&ret, mcclMemFree(coll.baseUCSymReadyPtr));
    coll.baseUCSymReadyPtr = nullptr;
  }
  coll.baseUCSymComplPtr = nullptr;
  coll.syncWin = nullptr;
  if (wasInit) {
    coll.nodes.clear();         coll.nodes.shrink_to_fit();
    coll.waitParams_v2.clear(); coll.waitParams_v2.shrink_to_fit();
    coll.cpyParams_v2.clear();  coll.cpyParams_v2.shrink_to_fit();
  }
  coll.graphInitQueued = false;
  return ret;
}

// Base CE init: allocates and registers the shared sync window used by all CE
// collectives (AllGather, AlltoAll, Scatter, Gather, AllReduce, ReduceScatter).
// Must run before any graph-based init (AllReduce/ReduceScatter).
// The sync window holds nRanks*nRanks uint32_t slots.
// mcclMemOpSync uses musaMemoryAtomicValueAsync (multicast atomic-add) +
// muStreamWaitValue64 (GEQ) for barrier synchronization.
static mcclResult_t mcclCeBaseInit(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;

  uint8_t* ceDevBase;
  size_t ceDevBaseSize = alignUp(comm->nRanks*sizeof(uint64_t), 16) * 2;
  mcclWindow_vidmem* ceWinDev;
  mcclWindow_vidmem* ceWinDevHost;

  // Ensure symmetric memory runtime is initialized
  MCCLCHECKGOTO(mcclDevrInitOnce(comm), ret, fail);
  // Allocate and register memory for the symmetric memory
  MCCLCHECKGOTO(mcclMemAlloc((void**)&ceDevBase, ceDevBaseSize), ret, fail);
  MCCLCHECKGOTO(mcclDevrWindowRegisterInGroup(comm, ceDevBase, ceDevBaseSize, MCCL_WIN_COLL_SYMMETRIC, &ceWinDev), ret, fail);
  MCCLCHECKGOTO(mcclShadowPoolToHost(&comm->devrState.shadows, ceWinDev, &ceWinDevHost), ret, fail);
  // Get the mcclDevrWindow from the winHost field
  comm->ceColl.ceSyncWin = (struct mcclDevrWindow*)ceWinDevHost->winHost;

  comm->ceColl.baseUCSymReadyOffset = 0;
  comm->ceColl.baseUCSymComplOffset = alignUp(comm->nRanks*sizeof(uint64_t), 16);
  comm->ceColl.baseUCSymReadyPtr = (uint8_t*)comm->ceColl.ceSyncWin->userPtr + comm->ceColl.baseUCSymReadyOffset;
  comm->ceColl.baseUCSymComplPtr = (uint8_t*)comm->ceColl.ceSyncWin->userPtr + comm->ceColl.baseUCSymComplOffset;
  comm->ceColl.ceSeqNum = 0;
  comm->ceColl.useCompletePtr = false;
  comm->ceColl.intraBatchSyncFreq = CE_COLL_INTRA_BATCH_SYNC_FREQ;
  comm->ceColl.intraBatchSyncMsgThreshold = CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD;
  INFO(MCCL_INIT, "Init CE, rank %d baseUCSymReadyPtr %p, baseUCSymComplPtr %p, seq num %llu",
       comm->rank, comm->ceColl.baseUCSymReadyPtr, comm->ceColl.baseUCSymComplPtr,
       (unsigned long long)comm->ceColl.ceSeqNum);

exit:
  return ret;
fail:
  WARN("rank %d: mcclCeBaseInit failed ret=%d", comm->rank, ret);
  goto exit;
}

// Dispatch CE initialization based on task type.
// Base init is always performed first (queued before graph inits).
// Graph-based inits (AllReduce/ReduceScatter) are only queued when those
// collectives are actually used and the MUSA Graph atomic API is available.
// The same lazy-init rule now also covers the AllGather/AlltoAll graph paths.
mcclResult_t mcclCeInit(struct mcclComm* comm, mcclCeInitTaskType type) {
  switch (type) {
    case mcclCeInitTaskTypeBase:
      return mcclCeBaseInit(comm);
    case mcclCeInitTaskTypeAllReduce:
      return mcclCeAllReduceInit(comm);
    case mcclCeInitTaskTypeReduceScatter:
      return mcclCeReduceScatterInit(comm);
    case mcclCeInitTaskTypeAllGather:
      return mcclCeAllGatherInit(comm);
    case mcclCeInitTaskTypeAllGatherInplace:
      return mcclCeAllGatherInplaceInit(comm);
    case mcclCeInitTaskTypeAlltoAll:
      return mcclCeAlltoAllInit(comm);
    default:
      WARN("rank %d: unknown mcclCeInitTaskType %d", comm->rank, (int)type);
      return mcclInvalidArgument;
  }
}

// Tear down a single mcclCeReduceColl instance.  Safe to call on a
// zero-initialized (never-inited) struct because all guards are null-checks.
static mcclResult_t mcclCeReduceCollFinalize(struct mcclComm* comm,
                                                struct mcclCeReduceColl& coll) {
  mcclResult_t ret = mcclSuccess;
  bool wasInit = (coll.baseUCSymReadyPtr != nullptr);

  if (coll.graphExec) {
    MUCHECKGOTO(muGraphExecDestroy(coll.graphExec), ret, fail);
    coll.graphExec = nullptr;
  }
  if (coll.graph) {
    MUCHECKGOTO(muGraphDestroy(coll.graph), ret, fail);
    coll.graph = nullptr;
  }
  if (coll.syncWin && coll.syncWin->vidmem) {
    MCCLCHECKGOTO(mcclCommWindowDeregister(comm, coll.syncWin->vidmem), ret, fail);
    MCCLCHECKGOTO(mcclMemFree(coll.baseUCSymReadyPtr), ret, fail);
    coll.syncWin = nullptr;
    coll.baseUCSymReadyPtr = nullptr;
  }
  if (coll.local_barrier_ptr) {
    MUSACHECKGOTO(musaFree(coll.local_barrier_ptr), ret, fail);
    coll.local_barrier_ptr = nullptr;
  }
  // Explicitly release std::vector storage (mcclComm is freed with free(), not delete).
  if (wasInit) {
    coll.nodes.clear();          coll.nodes.shrink_to_fit();
    coll.waitParams_v2.clear();  coll.waitParams_v2.shrink_to_fit();
    coll.cpyParams_v2.clear();   coll.cpyParams_v2.shrink_to_fit();
    coll.atomicParams_v2.clear(); coll.atomicParams_v2.shrink_to_fit();
  }

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCeAllGatherCollFinalize(struct mcclComm* comm,
                                                struct mcclCeAllGatherColl& coll) {
  return mcclCeTransferGraphFinalize(comm, coll);
}

static mcclResult_t mcclCeAlltoAllCollFinalize(struct mcclComm* comm,
                                               struct mcclCeAlltoAllColl& coll) {
  return mcclCeTransferGraphFinalize(comm, coll);
}

mcclResult_t mcclCeFinalize(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;

  // Clean up ceInitTaskQueue
  while (!mcclIntruQueueEmpty(&comm->ceInitTaskQueue)) {
    struct mcclCeInitTask* task = mcclIntruQueueDequeue(&comm->ceInitTaskQueue);
    free(task);
  }

  // Clean up CE resources
  if (comm->ceColl.baseUCSymReadyPtr != NULL) {
    if (comm->ceColl.ceSyncWin && comm->ceColl.ceSyncWin->vidmem) {
      MCCLCHECKGOTO(mcclCommWindowDeregister(comm, comm->ceColl.ceSyncWin->vidmem), ret, fail);
      MCCLCHECKGOTO(mcclMemFree(comm->ceColl.baseUCSymReadyPtr), ret, fail);
    }
    comm->ceColl.baseUCSymReadyPtr = NULL;
    comm->ceColl.baseUCSymComplPtr = NULL;
    comm->ceColl.ceSyncWin = NULL;
  }

  MCCLCHECKGOTO(mcclCeReduceCollFinalize(comm, comm->ceAllreduceColl), ret, fail);
  MCCLCHECKGOTO(mcclCeReduceCollFinalize(comm, comm->ceReduceScatterColl), ret, fail);
  MCCLCHECKGOTO(mcclCeAllGatherCollFinalize(comm, comm->ceAllgatherColl), ret, fail);
  MCCLCHECKGOTO(mcclCeAllGatherCollFinalize(comm, comm->ceAllgatherInplaceColl), ret, fail);
  MCCLCHECKGOTO(mcclCeAlltoAllCollFinalize(comm, comm->ceAlltoallColl), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

// Forward declarations for helpers defined later in this file
static mcclResult_t getAtomicType(mcclDataType_t datatype, mcclRedOp_t op, MUatomicType& type);
static inline bool isAtomicOpSupported(mcclRedOp_t op);

bool mcclCeImplemented(mcclFunc_t coll, int/*mcclDevRedOp_t*/ red, mcclDataType_t ty) {
  int driverVersion;
  if (mcclMusaDriverVersion(&driverVersion) != mcclSuccess) return false;

  // CE collectives are supported in MUSA 4.3.5 and later
  if (driverVersion >= 40350) {
    switch (coll) {
    case mcclFuncAllGather:
    case mcclFuncAlltoAll:
    case mcclFuncAlltoAllv:
    case mcclFuncScatter:
    case mcclFuncGather: {
      // These CE collectives use muMemoryTransferBatchAsync (driver DMA) for
      // data transfer and muStreamWriteValue64 + muStreamWaitValue64 for barrier.
      MUdevice device;
      MUCHECK(muCtxGetDevice(&device));

      int writeWatVal64Supported = false;
      MUCHECK(muDeviceGetAttribute(&writeWatVal64Supported, MU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, device));
      return writeWatVal64Supported;
    }
    case mcclFuncAllReduce:
    case mcclFuncReduceScatter: {
      // Only sum/min/max on supported integer/float types
      mcclRedOp_t proxyOp = (mcclRedOp_t)red;
      if (!isAtomicOpSupported(proxyOp)) return false;
      MUatomicType dummy;
      return getAtomicType(ty, proxyOp, dummy) == mcclSuccess;
    }
    default:
      return false;
    }
  }
  return false;
}

mcclResult_t mcclPrepMCSync(struct mcclComm* comm, bool isComplete, MUstreamBatchMemOpParams* batchParams, size_t* opIdx, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  uint64_t* readyPtrs    = (uint64_t*)comm->ceColl.baseUCSymReadyPtr;
  uint64_t* completePtrs = (uint64_t*)comm->ceColl.baseUCSymComplPtr;

  bool capturing = mcclMusaGraphValid(comm->planner.capturingGraph);
  uint64_t currentSeq = ++comm->ceColl.ceSeqNum;

  void* srcPtr = capturing ? (void*)&GRAPH_SYNC_VALUE : (void*)&currentSeq;
  uint64_t waitValue = capturing ? GRAPH_SYNC_VALUE : currentSeq;

  void* mcDstPtr;
  void* dstPtr = isComplete ? (void*)&completePtrs[comm->rank] : (void*)&readyPtrs[comm->rank];
  size_t offset = (uint8_t*)dstPtr - (uint8_t*)comm->ceColl.ceSyncWin->userPtr;
  MCCLCHECKGOTO(mcclDevrGetLsaTeamPtrMC(comm, comm->ceColl.ceSyncWin, offset, mcclTeamLsa(comm), &mcDstPtr), ret, fail);

  MUSACHECKGOTO(musaMemcpyAsync(mcDstPtr, srcPtr, sizeof(uint32_t), musaMemcpyHostToDevice, stream), ret, fail);

  for (int r = 0; r < comm->nRanks; ++r) {
    if (r == comm->rank) continue;
    batchParams[*opIdx] = {};
    batchParams[*opIdx].waitValue.operation = MU_STREAM_MEM_OP_WAIT_VALUE_64;
    batchParams[*opIdx].waitValue.address = (MUdeviceptr)(isComplete ? (void*)&completePtrs[r] : (void*)&readyPtrs[r]);
    batchParams[*opIdx].waitValue.value64 = waitValue;
    batchParams[*opIdx].waitValue.flags = MU_STREAM_WAIT_VALUE_EQ;
    (*opIdx)++;
  }

exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclPrepUCSync(struct mcclComm* comm, bool isComplete,
                               MUstreamBatchMemOpParams* batchParams,
                               size_t* opIdx) {
  mcclResult_t ret = mcclSuccess;

  uint64_t* readyPtrs    = (uint64_t*)comm->ceColl.baseUCSymReadyPtr;
  uint64_t* completePtrs = (uint64_t*)comm->ceColl.baseUCSymComplPtr;

  bool capturing = mcclMusaGraphValid(comm->planner.capturingGraph);
  uint64_t currentSeq = ++comm->ceColl.ceSeqNum;

  uint64_t waitValue = capturing ? GRAPH_SYNC_VALUE : currentSeq;
  for (int r = 0; r < comm->nRanks; ++r) {
    if (r == comm->rank) continue;
    void* peerDstPtr;
    void* dstPtr = isComplete ? (void*)&completePtrs[comm->rank] : (void*)&readyPtrs[comm->rank];
    size_t offset = (uint8_t*)dstPtr - (uint8_t*)comm->ceColl.ceSyncWin->userPtr;
    MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, comm->ceColl.ceSyncWin, offset, r, &peerDstPtr), ret, fail);
    batchParams[*opIdx] = {};
    batchParams[*opIdx].writeValue.operation = MU_STREAM_MEM_OP_WRITE_VALUE_64;
    batchParams[*opIdx].writeValue.address  = (MUdeviceptr)peerDstPtr;
    batchParams[*opIdx].writeValue.value64 = waitValue;
    batchParams[*opIdx].writeValue.flags = MU_STREAM_WRITE_VALUE_DEFAULT;
    (*opIdx)++;
  }

  for (int r = 0; r < comm->nRanks; ++r) {
    if (r == comm->rank) continue;
    batchParams[*opIdx] = {};
    batchParams[*opIdx].waitValue.operation = MU_STREAM_MEM_OP_WAIT_VALUE_64;
    batchParams[*opIdx].waitValue.address  = (MUdeviceptr)(isComplete ? (void*)&completePtrs[r] : (void*)&readyPtrs[r]);
    batchParams[*opIdx].waitValue.value64 = waitValue;
    batchParams[*opIdx].waitValue.flags = MU_STREAM_WAIT_VALUE_EQ;
    (*opIdx)++;
  }

exit:
  return ret;
fail:
  goto exit;
}


mcclResult_t mcclMemOpSync(struct mcclComm* comm, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  uint64_t* readyPtrs = (uint64_t*)comm->ceColl.baseUCSymReadyPtr;
  uint64_t* completePtrs = (uint64_t*)comm->ceColl.baseUCSymComplPtr;

  size_t batchSize = (comm->mtlsSupport ? MCCL_CE_SYNC_OPS_PER_RANK_MC : MCCL_CE_SYNC_OPS_PER_RANK_UC) * comm->nRanks;
  size_t opIdx = 0;

  MUstreamBatchMemOpParams* batchParams = nullptr;
  MCCLCHECKGOTO(mcclCalloc(&batchParams, batchSize), ret, fail);

  if (comm->mtlsSupport) {
    MCCLCHECKGOTO(mcclPrepMCSync(comm, comm->ceColl.useCompletePtr, batchParams, &opIdx, stream), ret, fail);
  } else {
    MCCLCHECKGOTO(mcclPrepUCSync(comm, comm->ceColl.useCompletePtr, batchParams, &opIdx), ret, fail);
  }

  // For MUSA graph capture, add reset operation
  if (mcclMusaGraphValid(comm->planner.capturingGraph)) {
    for (int i = 0; i < comm->nRanks; i++) {
      batchParams[opIdx] = {};
      batchParams[opIdx].writeValue.operation = MU_STREAM_MEM_OP_WRITE_VALUE_64;
      batchParams[opIdx].writeValue.address = (MUdeviceptr)(comm->ceColl.useCompletePtr ? (void*)&completePtrs[i] : (void*)&readyPtrs[i]);
      batchParams[opIdx].writeValue.value64 = 0;
      batchParams[opIdx].writeValue.flags = MU_STREAM_WRITE_VALUE_DEFAULT;
      opIdx++;
    }
  }

  if (pfn_muStreamBatchMemOp == nullptr) {
    ret = mcclInternalError;
    WARN("rank %d: pfn_muStreamBatchMemOp not available", comm->rank);
    goto fail;
  }
  MUCHECKGOTO(muStreamBatchMemOp(stream, opIdx, batchParams, 0), ret, fail);

  comm->ceColl.useCompletePtr = !comm->ceColl.useCompletePtr;

exit:
  if (batchParams) free(batchParams);
  return ret;
fail:
  goto exit;
}


mcclResult_t mcclCeInitBatchOpsParams(struct mcclCeBatchOpsParams* params, int nRanks) {
  mcclResult_t ret = mcclSuccess;

  params->srcs = nullptr;
  params->dsts = nullptr;
  params->sizes = nullptr;
  params->numOps = 0;
  params->intraBatchSync = false;
#if MUSART_VERSION >= 40380
  params->attrs = nullptr;
  params->attrIdxs = nullptr;
  params->numAttrs = 0;
#endif

  MCCLCHECKGOTO(mcclCalloc(&params->srcs, nRanks), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&params->dsts, nRanks), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&params->sizes, nRanks), ret, fail);
#if MUSART_VERSION >= 40380
  MCCLCHECKGOTO(mcclCalloc(&params->attrs, nRanks), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&params->attrIdxs, nRanks), ret, fail);
#endif
exit:
  return ret;
fail:
  goto exit;
}

void mcclCeFreeBatchOpsParams(struct mcclCeBatchOpsParams* params) {
  if (params->srcs) free(params->srcs);
  if (params->dsts) free(params->dsts);
  if (params->sizes) free(params->sizes);
#if MUSART_VERSION >= 40380
  if (params->attrs) free(params->attrs);
  if (params->attrIdxs) free(params->attrIdxs);
#endif
}

static mcclResult_t mcclCeLaunchMemcpyOps(struct mcclComm* comm, const struct mcclCeBatchOpsParams* params, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  TRACE(MCCL_COLL, "CE LaunchMemcpyOps musaMemcpyAsync rank %d numOps %zu intraBatchSync %d",
       comm->rank, params->numOps, params->intraBatchSync);

  for (size_t i = 0; i < params->numOps; i++) {
    MUSACHECKGOTO(musaMemcpyAsync(
      params->dsts[i],
      params->srcs[i],
      params->sizes[i],
      musaMemcpyDeviceToDevice,
      stream), ret, fail);

    if (params->intraBatchSync && ((i+1) % comm->ceColl.intraBatchSyncFreq == 0) && ((i+1) < params->numOps)) {
      MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);
    }
  }

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCeEnsureDriverInit(void) {
  int driverVersion = 0;
  // mcclMusaDriverVersion performs the driver init side effect we need here.
  return mcclMusaDriverVersion(&driverVersion);
}

mcclResult_t mcclCeLaunchBatchOps(struct mcclComm* comm, struct mcclCeBatchOpsParams* params, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  bool capturing;

  // Check if there are any operations to perform
  if (params->numOps == 0) {
    return mcclSuccess;
  }

  // Ensure the driver is initialized before selecting a backend.
  MCCLCHECKGOTO(mcclCeEnsureDriverInit(), ret, fail);

  // Check if we are in a MUSA graph capture
  capturing = mcclMusaGraphValid(comm->planner.capturingGraph);

  //--------------Graph capture--------------
  // muMemoryTransferBatchAsync is not supported during MUSA graph capture.
  if (capturing) {
    TRACE(MCCL_COLL, "CE LaunchBatchOps dispatch rank %d numOps %zu capturing 1 backend musaMemcpyAsync",
         comm->rank, params->numOps);
    MCCLCHECKGOTO(mcclCeLaunchMemcpyOps(comm, params, stream), ret, fail);
  }
  //--------------No graph capture------------
  else if (pfn_muMemoryTransferBatchAsync != nullptr) {
    // Use driver-level muMemoryTransferBatchAsync which supports VMM peer addresses.
    MUmemcpyAttributes muAttrs = {};
    muAttrs.srcAccessOrder = MU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    size_t muAttrIdx = 0;
    size_t failIdx = 0;

    TRACE(MCCL_COLL, "CE LaunchBatchOps dispatch rank %d numOps %zu capturing 0 backend muMemoryTransferBatchAsync",
         comm->rank, params->numOps);
    if (params->intraBatchSync) {
      size_t batchSize = comm->ceColl.intraBatchSyncFreq;
      for (size_t i = 0; i < params->numOps; i += batchSize) {
        size_t currentBatchSize = (i + batchSize <= params->numOps) ? batchSize : params->numOps - i;
        MUCHECKGOTO(muMemoryTransferBatchAsync(
          (MUdeviceptr*)&params->dsts[i], (MUdeviceptr*)&params->srcs[i],
          &params->sizes[i], currentBatchSize,
          &muAttrs, &muAttrIdx, 1, &failIdx, stream), ret, fail);
        if (i + batchSize < params->numOps) {
          MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);
        }
      }
    } else {
      MUCHECKGOTO(muMemoryTransferBatchAsync(
        (MUdeviceptr*)params->dsts, (MUdeviceptr*)params->srcs,
        params->sizes, params->numOps,
        &muAttrs, &muAttrIdx, 1, &failIdx, stream), ret, fail);
    }
  } else {
    TRACE(MCCL_COLL, "CE LaunchBatchOps dispatch rank %d numOps %zu capturing 0 backend musaMemcpyAsync",
         comm->rank, params->numOps);
    MCCLCHECKGOTO(mcclCeLaunchMemcpyOps(comm, params, stream), ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCeAllGatherGraphLaunch(struct mcclComm* comm,
                                               struct mcclCeCollArgs* args,
                                               musaStream_t stream);
static mcclResult_t mcclCeAlltoAllGraphLaunch(struct mcclComm* comm,
                                              struct mcclCeCollArgs* args,
                                              musaStream_t stream);

mcclResult_t mcclCeAllGather(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  // Calculate the size of each rank's data chunk
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff + comm->rank * chunkBytes;
  const bool inPlace = mcclCeAllGatherIsInplace(args->sendBuff, args->recvBuff,
                                                chunkBytes, comm->rank);
  bool pullMode = mcclCeUsePullMode();
  void* peerSendBuff;
  void* peerRecvBuff;
  size_t offset;

  struct mcclCeBatchOpsParams batchOpsParams = {};
  ret = mcclCeAllGatherGraphLaunch(comm, args, stream);
  if (ret == mcclSuccess) return ret;
  if (ret != mcclInvalidUsage) goto fail;
  ret = mcclSuccess;
  MCCLCHECKGOTO(mcclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  // Ensure all ranks are ready before starting transfers
  MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);

  // Copy own data to receive buffer if operation is out-of-place
  if (myRecvBuff != mySendBuff) {
    batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
    batchOpsParams.dsts[batchOpsParams.numOps] = (void*)myRecvBuff;
    batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
    batchOpsParams.numOps++;
  }

  for (int r = 1; r < comm->nRanks; r++) {
    int targetRank = (comm->rank + r) % comm->nRanks;
    if (pullMode) {
      // Out-of-place send buffers have the same window offset on every rank.
      // In-place AllGather stores each peer's input in that peer's own rank
      // slot inside recvBuff, so use targetRank rather than the local rank.
      offset = inPlace
          ? (uint8_t*)args->recvBuff - (uint8_t*)args->sendWin->userPtr +
                (size_t)targetRank * chunkBytes
          : mySendBuff - (uint8_t*)args->sendWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->sendWin, offset, targetRank, &peerSendBuff), ret, fail);
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)peerSendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)((uint8_t*)args->recvBuff + targetRank * chunkBytes);
    } else {
      offset = myRecvBuff - (uint8_t*)args->recvWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->recvWin, offset, targetRank, &peerRecvBuff), ret, fail);
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
    }
    batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
    batchOpsParams.numOps++;
  }

  // Check if we need to perform intra-batch synchronization
  batchOpsParams.intraBatchSync = (batchOpsParams.numOps > comm->ceColl.intraBatchSyncFreq && chunkBytes*batchOpsParams.numOps >= comm->ceColl.intraBatchSyncMsgThreshold);

  // Launch the batch operations
  MCCLCHECKGOTO(mcclCeLaunchBatchOps(comm, &batchOpsParams, stream), ret, fail);

  // Ensure all transfers are complete across all ranks
  MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);

exit:
  mcclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclCeAlltoAll(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  // Calculate the size of data each rank sends to every other rank
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  bool pullMode = mcclCeUsePullMode();
  void* peerSendBuff;
  void* peerRecvBuff;
  size_t offset;

  struct mcclCeBatchOpsParams batchOpsParams = {};
  ret = mcclCeAlltoAllGraphLaunch(comm, args, stream);
  if (ret == mcclSuccess) return ret;
  if (ret != mcclInvalidUsage) goto fail;
  ret = mcclSuccess;
  MCCLCHECKGOTO(mcclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks * comm->nRanks), ret, fail);

  // Ensure all ranks are ready before starting transfers
  MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);

  for (int r = 0; r < comm->nRanks; r++) {
    int dstRank = (comm->rank + r) % comm->nRanks;
    uint8_t* srcPtr = mySendBuff + dstRank * chunkBytes;
    uint8_t* dstPtr = myRecvBuff + (pullMode ? dstRank : comm->rank) * chunkBytes;

    if (dstRank == comm->rank) {
      // Local copy for own data
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    } else {
      if (pullMode) {
        // The sender's send window is laid out by destination rank, so our local rank
        // selects the slice at comm->rank * chunkBytes.
        // Pull the local rank's slice from the sender's send window.
        offset = mySendBuff - (uint8_t*)args->sendWin->userPtr + (size_t)comm->rank * chunkBytes;
        MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->sendWin, offset, dstRank, &peerSendBuff), ret, fail);
        batchOpsParams.srcs[batchOpsParams.numOps] = (void*)peerSendBuff;
        batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      } else {
        // Push the local rank's slice into the sender's recv window slot.
        offset = dstPtr - (uint8_t*)args->recvWin->userPtr;
        MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->recvWin, offset, dstRank, &peerRecvBuff), ret, fail);
        batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
        batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
      }
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  }

  // Check if we need to perform intra-batch synchronization
  batchOpsParams.intraBatchSync = (batchOpsParams.numOps > comm->ceColl.intraBatchSyncFreq && chunkBytes*batchOpsParams.numOps >= comm->ceColl.intraBatchSyncMsgThreshold);

  // Launch the batch operations
  MCCLCHECKGOTO(mcclCeLaunchBatchOps(comm, &batchOpsParams, stream), ret, fail);

  // Ensure all transfers are complete across all ranks
  MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);

exit:
  mcclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclCeAllToAllv(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  const size_t eltSize = args->eltSize;
  const size_t baseOffset = (uint8_t*)args->sendBuff - (uint8_t*)args->sendWin->userPtr;
  const size_t* recvcounts = args->recvcounts;
  const size_t* global_sdispls = args->global_sdispls;
  const size_t* rdispls = args->rdispls;

  struct mcclCeBatchOpsParams batchOpsParams = {};
  MCCLCHECKGOTO(mcclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);

  for (int i = 0; i < comm->nRanks; i++) {
    size_t count = recvcounts[i];
    if (count == 0) continue;

    const int sdispl_idx = i * comm->nRanks + comm->rank;
    void* srcPtr;

    if (i == comm->rank) {
      srcPtr = (void*)((uint8_t*)args->sendBuff +
                        global_sdispls[sdispl_idx] * eltSize);
    } else {
      size_t sendOffset = global_sdispls[sdispl_idx] * eltSize;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->sendWin,
                     baseOffset + sendOffset, i, &srcPtr), ret, fail);
    }

    void* dstPtr = (void*)((uint8_t*)args->recvBuff + rdispls[i] * eltSize);

    batchOpsParams.srcs[batchOpsParams.numOps] = srcPtr;
    batchOpsParams.dsts[batchOpsParams.numOps] = dstPtr;
    batchOpsParams.sizes[batchOpsParams.numOps] = count * eltSize;
    batchOpsParams.numOps++;
  }
  
  batchOpsParams.intraBatchSync = 0;

  MCCLCHECKGOTO(mcclCeLaunchBatchOps(comm, &batchOpsParams, stream), ret, fail);

  MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);

exit:
  mcclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclCeScatter(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  // Calculate the size of data root sends to each rank
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  int rootRank = args->rootRank;
  void* peerDstPtr;
  size_t offset;

  struct mcclCeBatchOpsParams batchOpsParams = {};
  MCCLCHECKGOTO(mcclCeInitBatchOpsParams(&batchOpsParams, comm->nRanks), ret, fail);

  // Ensure all ranks are ready before starting transfers
  MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);

  if (comm->rank == rootRank) {
    // Check if this is an in-place scatter operation
    bool isInPlace = (myRecvBuff == mySendBuff + comm->rank * chunkBytes);

    // Copy root's own data first if not in-place
    if (!isInPlace) {
      uint8_t* srcPtr = mySendBuff + comm->rank * chunkBytes;
      uint8_t* dstPtr = myRecvBuff;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }

    // Root rank distributes data to other ranks
    for (int r = 1; r < comm->nRanks; r++) {
      int dstRank = (comm->rank + r) % comm->nRanks;
      uint8_t* srcPtr = mySendBuff + dstRank * chunkBytes;
      uint8_t* dstPtr = isInPlace ? myRecvBuff + dstRank * chunkBytes : myRecvBuff;

      offset = dstPtr - (uint8_t*)args->recvWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->recvWin, offset, dstRank, &peerDstPtr), ret, fail);
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerDstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  }
  // Non-root ranks don't need to perform any copy operations

  // Launch the batch operations
  MCCLCHECKGOTO(mcclCeLaunchBatchOps(comm, &batchOpsParams, stream), ret, fail);

  // Ensure all transfers are complete across all ranks
  MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);

exit:
  mcclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclCeGather(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  // Calculate the size of data each rank sends to root
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  int rootRank = args->rootRank;
  void* peerRecvBuff;
  size_t offset;

  struct mcclCeBatchOpsParams batchOpsParams = {};
  MCCLCHECKGOTO(mcclCeInitBatchOpsParams(&batchOpsParams, 1), ret, fail);

  // Ensure all ranks are ready before starting transfers
  MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);

  if (comm->rank == rootRank) {
    // Root rank copies its own data to the correct position in receive buffer
    uint8_t* dstPtr = myRecvBuff + comm->rank * chunkBytes;
    if (mySendBuff != dstPtr) {
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  } else {
    // Non-root ranks send their data to root's receive buffer
    uint8_t* rootRecvPtr = (uint8_t*)args->recvBuff + comm->rank * chunkBytes;
    offset = rootRecvPtr - (uint8_t*)args->recvWin->userPtr;
    MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->recvWin, offset, rootRank, &peerRecvBuff), ret, fail);
    batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
    batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
    batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
    batchOpsParams.numOps++;
  }

  // Launch the batch operations
  MCCLCHECKGOTO(mcclCeLaunchBatchOps(comm, &batchOpsParams, stream), ret, fail);

  // Ensure all transfers are complete across all ranks
  MCCLCHECKGOTO(mcclMemOpSync(comm, stream), ret, fail);

exit:
  mcclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

// ============================================================
// ACE AllReduce and ReduceScatter via MUSA Graph + hardware atomics
// ============================================================

static constexpr size_t kAceLargeSizeDefault = 1ULL * 1024 * 1024 * 1024;
MCCL_PARAM(AceLargeSizeThreshold, "ACE_LARGE_SIZE_THRESHOLD", kAceLargeSizeDefault);

static inline bool isLargeSizeCollective(struct mcclComm* comm, size_t count,
                                         mcclDataType_t datatype) {
  size_t totalSize = count * mcclTypeSize(datatype) * (size_t)comm->nRanks;
  return totalSize >= (size_t)mcclParamAceLargeSizeThreshold();
}

static inline bool mcclCeReduceScatterIsInplace(struct mcclComm* comm,
                                                 struct mcclCeCollArgs* args) {
  const size_t localOffset = (size_t)comm->rank * args->nElts * args->eltSize;
  return args->recvBuff == args->sendBuff + localOffset;
}

static inline bool mcclCeReduceScatterUseZeroInit(struct mcclComm* comm,
                                                   struct mcclCeCollArgs* args) {
  // Zero-initializing recvBuff is valid only when it does not alias the local
  // input slice. In-place ReduceScatter uses that slice as recvBuff, so a
  // memset would erase this rank's contribution before the graph reads it.
  return args->op == mcclSum &&
         isLargeSizeCollective(comm, args->nElts, args->datatype) &&
         !mcclCeReduceScatterIsInplace(comm, args);
}

static mcclResult_t getAtomicType(mcclDataType_t datatype, mcclRedOp_t op,
                                   MUatomicType& type) {
  mcclResult_t result = mcclSuccess;
  switch (op) {
    case mcclSum:
      switch (datatype) {
        case mcclUint64:
        case mcclInt64:   type = MU_ATOMIC_TYPE_ATOMIC_ADD64;    break;
        case mcclBfloat16: type = MU_ATOMIC_TYPE_ATOMIC_ADD_BF16; break;
        case mcclFloat16:  type = MU_ATOMIC_TYPE_ATOMIC_ADD_HF16; break;
        case mcclFloat32:  type = MU_ATOMIC_TYPE_ATOMIC_ADD_F32;  break;
        case mcclFloat64:  type = MU_ATOMIC_TYPE_ATOMIC_ADD_F64;  break;
        case mcclInt32:
        case mcclUint32:  type = MU_ATOMIC_TYPE_ATOMIC_ADD32;    break;
        default: result = mcclInvalidUsage; break;
      }
      break;
    case mcclMin:
      switch (datatype) {
        case mcclUint32: type = MU_ATOMIC_TYPE_ATOMIC_UMIN32; break;
        case mcclUint64: type = MU_ATOMIC_TYPE_ATOMIC_UMIN64; break;
        case mcclInt32:  type = MU_ATOMIC_TYPE_ATOMIC_IMIN32; break;
        case mcclInt64:  type = MU_ATOMIC_TYPE_ATOMIC_IMIN64; break;
        default: result = mcclInvalidUsage; break;
      }
      break;
    case mcclMax:
      switch (datatype) {
        case mcclUint64: type = MU_ATOMIC_TYPE_ATOMIC_UMAX64; break;
        case mcclUint32: type = MU_ATOMIC_TYPE_ATOMIC_UMAX32; break;
        case mcclInt64:  type = MU_ATOMIC_TYPE_ATOMIC_IMAX64; break;
        case mcclInt32:  type = MU_ATOMIC_TYPE_ATOMIC_IMAX32; break;
        default: result = mcclInvalidUsage; break;
      }
      break;
    default:
      result = mcclInvalidUsage;
      break;
  }
  return result;
}

static inline bool isAtomicOpSupported(mcclRedOp_t op) {
  return (op == mcclSum || op == mcclMin || op == mcclMax);
}

// Allocate uint64-based symmetric sync window and populate the reduce-coll state.
static mcclResult_t mcclCeReduceCollInitSync(struct mcclComm* comm,
                                                struct mcclCeReduceColl& ceColl) {
  mcclResult_t ret = mcclSuccess;

  uint8_t* ceDevBase = nullptr;
  size_t ceDevBaseSize = (size_t)comm->nRanks * sizeof(uint64_t) * 2;
  mcclWindow_vidmem* ceWinDev = nullptr;
  mcclWindow_vidmem* ceWinDevHost = nullptr;

  MCCLCHECKGOTO(mcclMemAlloc((void**)&ceDevBase, ceDevBaseSize), ret, fail);
  MUSACHECKGOTO(musaMemset(ceDevBase, 0, ceDevBaseSize), ret, fail);
  MCCLCHECKGOTO(mcclDevrWindowRegisterInGroup(comm, ceDevBase, ceDevBaseSize,
                                                MCCL_WIN_COLL_SYMMETRIC, &ceWinDev), ret, fail);
  MCCLCHECKGOTO(mcclShadowPoolToHost(&comm->devrState.shadows, ceWinDev, &ceWinDevHost), ret, fail);

  ceColl.syncWin = (struct mcclDevrWindow*)ceWinDevHost->winHost;
  ceColl.baseUCSymReadyPtr = (uint8_t*)ceColl.syncWin->userPtr;
  ceColl.baseUCSymComplPtr = (uint8_t*)ceColl.syncWin->userPtr + (size_t)comm->nRanks * sizeof(uint64_t);
  ceColl.ceSeqNum = 0;

exit:
  return ret;
fail:
  goto exit;
}

template <typename Coll>
static mcclResult_t mcclCeTransferGraphInitSync(struct mcclComm* comm, Coll& ceColl) {
  mcclResult_t ret = mcclSuccess;

  uint8_t* ceDevBase = nullptr;
  size_t ceDevBaseSize = (size_t)comm->nRanks * sizeof(uint64_t) * 2;
  mcclWindow_vidmem* ceWinDev = nullptr;
  mcclWindow_vidmem* ceWinDevHost = nullptr;

  MCCLCHECKGOTO(mcclMemAlloc((void**)&ceDevBase, ceDevBaseSize), ret, fail);
  MUSACHECKGOTO(musaMemset(ceDevBase, 0, ceDevBaseSize), ret, fail);
  MCCLCHECKGOTO(mcclDevrWindowRegisterInGroup(comm, ceDevBase, ceDevBaseSize,
                                              MCCL_WIN_COLL_SYMMETRIC, &ceWinDev), ret, fail);
  MCCLCHECKGOTO(mcclShadowPoolToHost(&comm->devrState.shadows, ceWinDev, &ceWinDevHost), ret, fail);

  ceColl.syncWin = (struct mcclDevrWindow*)ceWinDevHost->winHost;
  ceColl.baseUCSymReadyPtr = (uint8_t*)ceColl.syncWin->userPtr;
  ceColl.baseUCSymComplPtr = (uint8_t*)ceColl.syncWin->userPtr + (size_t)comm->nRanks * sizeof(uint64_t);
  ceColl.ceSeqNum = 0;

exit:
  return ret;
fail:
  if (ceWinDev != nullptr) {
    mcclCeRecordError(&ret, mcclCommWindowDeregister(comm, ceWinDev));
  }
  if (ceDevBase != nullptr) {
    mcclCeRecordError(&ret, mcclMemFree(ceDevBase));
  }
  goto exit;
}

template <typename Coll>
static mcclResult_t mcclCeTransferGraphInit(struct mcclComm* comm, Coll& ceColl, bool skipSelfTransfer) {
  mcclResult_t ret = mcclSuccess;

  if (!mcclCeTransferGraphSupported()) {
    ceColl.graphInitQueued = false;
    return mcclInvalidUsage;
  }
  MCCLCHECKGOTO(mcclCeTransferGraphInitSync(comm, ceColl), ret, fail);
  MUCHECKGOTO(muCtxGetCurrent(&ceColl.ctx), ret, fail);
  MUCHECKGOTO(muGraphCreate(&ceColl.graph, 0), ret, fail);

  {
    uint64_t* readyPtrs = (uint64_t*)ceColl.baseUCSymReadyPtr;
    uint64_t* completePtrs = (uint64_t*)ceColl.baseUCSymComplPtr;

    ceColl.nodes.resize(comm->nRanks);
    ceColl.waitParams_v2.resize(comm->nRanks);
    ceColl.cpyParams_v2.resize(comm->nRanks);

    for (int i = 0; i < comm->nRanks; i++) {
      const bool skipTransfer = skipSelfTransfer && i == comm->rank;
      ceColl.nodes[i].resize(skipTransfer ? (kCeTransferNodeLocalBarrier + 1) : kCeTransferGraphNodeCount);

      void* peerDstPtr = nullptr;
      void* dstPtr = (void*)&readyPtrs[comm->rank];
      size_t offset = (uint8_t*)dstPtr - (uint8_t*)ceColl.syncWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceColl.syncWin, offset, i, &peerDstPtr), ret, fail);

      MUSA_MEM_ATOMIC_VALUE_NODE_PARAMS localBarrierParam{
          (unsigned long long)peerDstPtr, 1, MU_ATOMIC_VALUE_TYPE_ATOMIC_ADD64};
      MUCHECKGOTO(muGraphAddMemAtomicValueNode(&ceColl.nodes[i][kCeTransferNodeLocalBarrier], ceColl.graph,
                                               nullptr, 0, &localBarrierParam, ceColl.ctx), ret, fail);

      if (skipTransfer) {
        // Self rank only needs to participate in the ready signal.
        continue;
      }

      MUSA_MEM_WAIT_WRITE_NODE_PARAMS waitReadyParam{
          (unsigned long long)(&readyPtrs[i]), 0,
          MU_STREAM_WAIT_VALUE_EQ, MU_STREAM_MEM_OP_WAIT_VALUE_64};
      MUCHECKGOTO(muGraphAddMemWaitWriteNode(&ceColl.nodes[i][kCeTransferNodeWaitReady], ceColl.graph,
                                             &ceColl.nodes[i][kCeTransferNodeLocalBarrier], 1, &waitReadyParam, ceColl.ctx), ret, fail);

      MUSA_MEM_TRANSFER_NODE_PARAMS transferParam{
          (MUdeviceptr)(&readyPtrs[i]), (MUdeviceptr)(&completePtrs[i]), sizeof(uint64_t)};
      MUCHECKGOTO(muGraphAddMemTransferNode(&ceColl.nodes[i][kCeTransferNodeTransfer], ceColl.graph,
                                            &ceColl.nodes[i][kCeTransferNodeWaitReady], 1, &transferParam, ceColl.ctx), ret, fail);

      dstPtr = (void*)&completePtrs[comm->rank];
      offset = (uint8_t*)dstPtr - (uint8_t*)ceColl.syncWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceColl.syncWin, offset, i, &peerDstPtr), ret, fail);
      MUSA_MEM_ATOMIC_VALUE_NODE_PARAMS completeSignalParam{
          (unsigned long long)peerDstPtr, 1, MU_ATOMIC_VALUE_TYPE_ATOMIC_ADD64};
      MUCHECKGOTO(muGraphAddMemAtomicValueNode(&ceColl.nodes[i][kCeTransferNodeCompleteSignal], ceColl.graph,
                                               &ceColl.nodes[i][kCeTransferNodeTransfer], 1, &completeSignalParam, ceColl.ctx), ret, fail);

      MUSA_MEM_WAIT_WRITE_NODE_PARAMS waitFinishParam{
          (unsigned long long)(&completePtrs[i]), 0,
          MU_STREAM_WAIT_VALUE_EQ, MU_STREAM_MEM_OP_WAIT_VALUE_64};
      MUCHECKGOTO(muGraphAddMemWaitWriteNode(&ceColl.nodes[i][kCeTransferNodeWaitFinish], ceColl.graph,
                                             &ceColl.nodes[i][kCeTransferNodeCompleteSignal], 1, &waitFinishParam, ceColl.ctx), ret, fail);

      ceColl.waitParams_v2[i].push_back(waitReadyParam);
      ceColl.cpyParams_v2[i].push_back(transferParam);
      ceColl.waitParams_v2[i].push_back(waitFinishParam);
    }
  }

  MUCHECKGOTO(muGraphInstantiate(&ceColl.graphExec, ceColl.graph, nullptr, nullptr, 0), ret, fail);
  MCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0), ret, fail);

exit:
  return ret;
fail:
  (void)mcclCeTransferGraphFinalize(comm, ceColl);
  goto exit;
}

static mcclResult_t mcclCeAllGatherInit(struct mcclComm* comm) {
  return mcclCeTransferGraphInit(comm, comm->ceAllgatherColl, false);
}

static mcclResult_t mcclCeAlltoAllInit(struct mcclComm* comm) {
  return mcclCeTransferGraphInit(comm, comm->ceAlltoallColl, false);
}

static mcclResult_t mcclCeAllGatherInplaceInit(struct mcclComm* comm) {
  return mcclCeTransferGraphInit(comm, comm->ceAllgatherInplaceColl, true);
}

static mcclResult_t mcclCeAllGatherUpdateParams(struct mcclComm* comm,
                                                struct mcclCeCollArgs* args) {
  mcclResult_t ret = mcclSuccess;
  auto& ceColl = comm->ceAllgatherColl;
  ceColl.ceSeqNum++;

  size_t chunkBytes = args->nElts * args->eltSize;
  bool pullMode = mcclCeUsePullMode();

  for (int i = 0; i < comm->nRanks; i++) {
    auto& readyParam = ceColl.waitParams_v2[i][0];
    readyParam.value = (muuint64_t)ceColl.ceSeqNum;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][kCeTransferNodeWaitReady],
                                                     &readyParam, ceColl.ctx), ret, fail);

    auto& gatherParam = ceColl.cpyParams_v2[i][0];
    if (pullMode) {
      size_t sendOffset = args->sendBuff - (uint8_t*)args->sendWin->userPtr;
      // Pull mode reads the sender-owned slice from sendWin for rank i.
      void* remoteSendBuff = nullptr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->sendWin, sendOffset, i, &remoteSendBuff), ret, fail);
      gatherParam.dst = (MUdeviceptr)(args->recvBuff + (size_t)i * chunkBytes);
      gatherParam.src = (MUdeviceptr)remoteSendBuff;
    } else {
      size_t recvOffset = args->recvBuff - (uint8_t*)args->recvWin->userPtr;
      // Push mode writes the local sender slice into the remote recvWin slot for rank i.
      void* remoteRecvBuff = nullptr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->recvWin,
          recvOffset + (size_t)comm->rank * chunkBytes, i, &remoteRecvBuff), ret, fail);
      gatherParam.dst = (MUdeviceptr)remoteRecvBuff;
      gatherParam.src = (MUdeviceptr)args->sendBuff;
    }
    gatherParam.ByteCount = chunkBytes;
    MUCHECKGOTO(muGraphExecMemTransferNodeSetParams(ceColl.graphExec, ceColl.nodes[i][kCeTransferNodeTransfer],
                                                    &gatherParam, ceColl.ctx), ret, fail);

    auto& finishParam = ceColl.waitParams_v2[i][1];
    finishParam.value = (muuint64_t)ceColl.ceSeqNum;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][kCeTransferNodeWaitFinish],
                                                     &finishParam, ceColl.ctx), ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCeAllGatherInplaceUpdateParams(struct mcclComm* comm,
                                                       struct mcclCeCollArgs* args) {
  mcclResult_t ret = mcclSuccess;
  auto& ceColl = comm->ceAllgatherInplaceColl;
  ceColl.ceSeqNum++;

  size_t chunkBytes = args->nElts * args->eltSize;
  bool pullMode = mcclCeUsePullMode();

  for (int i = 0; i < comm->nRanks; i++) {
    if (i == comm->rank) continue;

    auto& readyParam = ceColl.waitParams_v2[i][0];
    readyParam.value = (muuint64_t)ceColl.ceSeqNum;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][kCeTransferNodeWaitReady],
                                                     &readyParam, ceColl.ctx), ret, fail);

    auto& gatherParam = ceColl.cpyParams_v2[i][0];
    if (pullMode) {
      size_t recvOffset = args->recvBuff - (uint8_t*)args->recvWin->userPtr;
      // Pull mode reads the peer sender's slice from recvWin for rank i.
      void* remoteSrcBuff = nullptr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->recvWin,
          recvOffset + (size_t)i * chunkBytes, i, &remoteSrcBuff), ret, fail);
      gatherParam.dst = (MUdeviceptr)(args->recvBuff + (size_t)i * chunkBytes);
      gatherParam.src = (MUdeviceptr)remoteSrcBuff;
    } else {
      size_t recvOffset = args->recvBuff - (uint8_t*)args->recvWin->userPtr;
      // Push mode writes the local slice into the remote recvWin slot for rank i.
      void* remoteDstBuff = nullptr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->recvWin,
          recvOffset + (size_t)comm->rank * chunkBytes, i, &remoteDstBuff), ret, fail);
      gatherParam.dst = (MUdeviceptr)remoteDstBuff;
      gatherParam.src = (MUdeviceptr)(args->recvBuff + (size_t)comm->rank * chunkBytes);
    }
    gatherParam.ByteCount = chunkBytes;
    MUCHECKGOTO(muGraphExecMemTransferNodeSetParams(ceColl.graphExec, ceColl.nodes[i][kCeTransferNodeTransfer],
                                                    &gatherParam, ceColl.ctx), ret, fail);

    auto& finishParam = ceColl.waitParams_v2[i][1];
    finishParam.value = (muuint64_t)ceColl.ceSeqNum;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][kCeTransferNodeWaitFinish],
                                                     &finishParam, ceColl.ctx), ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCeAlltoAllUpdateParams(struct mcclComm* comm,
                                               struct mcclCeCollArgs* args) {
  mcclResult_t ret = mcclSuccess;
  auto& ceColl = comm->ceAlltoallColl;
  ceColl.ceSeqNum++;

  size_t chunkBytes = args->nElts * args->eltSize;
  bool pullMode = mcclCeUsePullMode();

  for (int i = 0; i < comm->nRanks; i++) {
    auto& readyParam = ceColl.waitParams_v2[i][0];
    readyParam.value = (muuint64_t)ceColl.ceSeqNum;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][kCeTransferNodeWaitReady],
                                                     &readyParam, ceColl.ctx), ret, fail);

    auto& transferParam = ceColl.cpyParams_v2[i][0];
    if (pullMode) {
      // The sender's send window is laid out by destination rank, so our local rank
      // selects the slice at comm->rank * chunkBytes.
      size_t sendOffset = args->sendBuff - (uint8_t*)args->sendWin->userPtr;
      // Pull mode reads the sender-owned slice from sendWin for rank i.
      void* remoteSendBuff = nullptr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->sendWin,
          sendOffset + (size_t)comm->rank * chunkBytes, i, &remoteSendBuff), ret, fail);
      transferParam.dst = (MUdeviceptr)(args->recvBuff + (size_t)i * chunkBytes);
      transferParam.src = (MUdeviceptr)remoteSendBuff;
    } else {
      size_t recvOffset = args->recvBuff - (uint8_t*)args->recvWin->userPtr;
      // Push mode writes the local slice into the remote recvWin slot for rank i.
      void* remoteRecvBuff = nullptr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->recvWin,
          recvOffset + (size_t)comm->rank * chunkBytes, i, &remoteRecvBuff), ret, fail);
      transferParam.dst = (MUdeviceptr)remoteRecvBuff;
      transferParam.src = (MUdeviceptr)(args->sendBuff + (size_t)i * chunkBytes);
    }
    transferParam.ByteCount = chunkBytes;
    MUCHECKGOTO(muGraphExecMemTransferNodeSetParams(ceColl.graphExec, ceColl.nodes[i][kCeTransferNodeTransfer],
                                                    &transferParam, ceColl.ctx), ret, fail);

    auto& finishParam = ceColl.waitParams_v2[i][1];
    finishParam.value = (muuint64_t)ceColl.ceSeqNum;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][kCeTransferNodeWaitFinish],
                                                     &finishParam, ceColl.ctx), ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCeAllGatherGraphLaunch(struct mcclComm* comm,
                                               struct mcclCeCollArgs* args,
                                               musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  if (!mcclCeAllGatherGraphSupported()) return mcclInvalidUsage;

  const size_t chunkBytes = args->nElts * args->eltSize;
  if (mcclCeAllGatherIsInplace(args->sendBuff, args->recvBuff,
                               chunkBytes, comm->rank)) {
    if (comm->ceAllgatherInplaceColl.graphExec == nullptr || args->recvWin == nullptr) return mcclInvalidUsage;
    MCCLCHECKGOTO(mcclCeAllGatherInplaceUpdateParams(comm, args), ret, fail);
    MUSACHECKGOTO(musaGraphLaunch(comm->ceAllgatherInplaceColl.graphExec, stream), ret, fail);
  } else {
    if (comm->ceAllgatherColl.graphExec == nullptr || args->sendWin == nullptr ||
        (!mcclCeUsePullMode() && args->recvWin == nullptr)) return mcclInvalidUsage;
    MCCLCHECKGOTO(mcclCeAllGatherUpdateParams(comm, args), ret, fail);
    MUSACHECKGOTO(musaGraphLaunch(comm->ceAllgatherColl.graphExec, stream), ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCeAlltoAllGraphLaunch(struct mcclComm* comm,
                                              struct mcclCeCollArgs* args,
                                              musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  if (!mcclCeTransferGraphSupported()) return mcclInvalidUsage;
  if (comm->ceAlltoallColl.graphExec == nullptr ||
      args->sendWin == nullptr ||
      (!mcclCeUsePullMode() && args->recvWin == nullptr)) {
    return mcclInvalidUsage;
  }

  MCCLCHECKGOTO(mcclCeAlltoAllUpdateParams(comm, args), ret, fail);
  MUSACHECKGOTO(musaGraphLaunch(comm->ceAlltoallColl.graphExec, stream), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCeAllReduceInit(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;

  auto& ceColl = comm->ceAllreduceColl;

  MCCLCHECKGOTO(mcclCeReduceCollInitSync(comm, ceColl), ret, fail);

  MUCHECKGOTO(muCtxGetCurrent(&ceColl.ctx), ret, fail);
  MUCHECKGOTO(muGraphCreate(&ceColl.graph, 0), ret, fail);

  {
    uint64_t* readyPtrs   = (uint64_t*)ceColl.baseUCSymReadyPtr;
    uint64_t* completePtrs = (uint64_t*)ceColl.baseUCSymComplPtr;

    ceColl.nodes.resize(comm->nRanks);
    ceColl.waitParams_v2.resize(comm->nRanks);
    ceColl.cpyParams_v2.resize(comm->nRanks);
    ceColl.atomicParams_v2.resize(comm->nRanks);

    for (int i = 0; i < comm->nRanks; i++) {
      ceColl.nodes[i].resize(kCeReduceCollSubnodes);

      void* peerDstPtr = nullptr;
      void* dstPtr = (void*)&readyPtrs[comm->rank];
      size_t offset = (uint8_t*)dstPtr - (uint8_t*)ceColl.syncWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceColl.syncWin, offset, i, &peerDstPtr), ret, fail);

      // Node 0: signal rank i that we are ready (atomic add 1 to peer[i].readyPtrs[rank])
      MUSA_MEM_ATOMIC_VALUE_NODE_PARAMS localBarrierParam{
          (unsigned long long)peerDstPtr, 1, MU_ATOMIC_VALUE_TYPE_ATOMIC_ADD64};
      MUCHECKGOTO(muGraphAddMemAtomicValueNode(&ceColl.nodes[i][0], ceColl.graph,
                                               nullptr, 0, &localBarrierParam, ceColl.ctx), ret, fail);

      // Node 1: wait for readyPtrs[i] == ceSeqNum (placeholder 0)
      MUSA_MEM_WAIT_WRITE_NODE_PARAMS waitReadyParam{
          (unsigned long long)(&readyPtrs[i]), 0,
          MU_STREAM_WAIT_VALUE_EQ, MU_STREAM_MEM_OP_WAIT_VALUE_64};
      MUCHECKGOTO(muGraphAddMemWaitWriteNode(&ceColl.nodes[i][1], ceColl.graph,
                                             &ceColl.nodes[i][0], 1, &waitReadyParam, ceColl.ctx), ret, fail);
      ceColl.waitParams_v2[i].push_back(waitReadyParam);

      if (i == comm->rank) continue;

      // Node 2: atomic reduce – pull rank i's data slice into our slice (placeholder)
      dstPtr = (void*)&completePtrs[comm->rank];
      offset = (uint8_t*)dstPtr - (uint8_t*)ceColl.syncWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceColl.syncWin, offset, i, &peerDstPtr), ret, fail);
      MUSA_MEM_ATOMIC_NODE_PARAMS reduceParam{
          (unsigned long long)dstPtr, (unsigned long long)peerDstPtr, 1,
          MU_ATOMIC_TYPE_ATOMIC_ADD64};
      MUCHECKGOTO(muGraphAddMemAtomicNode(&ceColl.nodes[i][2], ceColl.graph,
                                          &ceColl.nodes[i][1], 1, &reduceParam, ceColl.ctx), ret, fail);

      // Node 3: increment our completePtrs[rank] to signal reduce done for this slice
      MUSA_MEM_ATOMIC_VALUE_NODE_PARAMS localSignalParam{
          (unsigned long long)dstPtr, 1, MU_ATOMIC_VALUE_TYPE_ATOMIC_ADD64};
      MUCHECKGOTO(muGraphAddMemAtomicValueNode(&ceColl.nodes[i][3], ceColl.graph,
                                               &ceColl.nodes[i][2], 1, &localSignalParam, ceColl.ctx), ret, fail);

      // Node 4: wait for peer[i]'s completePtrs[i] == (nRanks-1)*seqNum (all reductions done)
      void* peerComplPtr = nullptr;
      dstPtr = (void*)&completePtrs[i];
      offset = (uint8_t*)dstPtr - (uint8_t*)ceColl.syncWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceColl.syncWin, offset, i, &peerComplPtr), ret, fail);
      MUSA_MEM_WAIT_WRITE_NODE_PARAMS waitReduceParam{
          (unsigned long long)peerComplPtr, (muuint64_t)(comm->nRanks - 1),
          MU_STREAM_WAIT_VALUE_EQ, MU_STREAM_MEM_OP_WAIT_VALUE_64};
      MUCHECKGOTO(muGraphAddMemWaitWriteNode(&ceColl.nodes[i][4], ceColl.graph,
                                             &ceColl.nodes[i][3], 1, &waitReduceParam, ceColl.ctx), ret, fail);

      // Node 5: scatter – transfer peer[i]'s reduced slice back to their buffer (placeholder)
      MUSA_MEM_TRANSFER_NODE_PARAMS scatterParam{
          (MUdeviceptr)peerComplPtr, (MUdeviceptr)dstPtr, sizeof(uint64_t)};
      MUCHECKGOTO(muGraphAddMemTransferNode(&ceColl.nodes[i][5], ceColl.graph,
                                            &ceColl.nodes[i][4], 1, &scatterParam, ceColl.ctx), ret, fail);

      // Node 6: signal rank i that scatter is complete
      dstPtr = (void*)&completePtrs[comm->rank];
      offset = (uint8_t*)dstPtr - (uint8_t*)ceColl.syncWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceColl.syncWin, offset, i, &peerDstPtr), ret, fail);
      MUSA_MEM_ATOMIC_VALUE_NODE_PARAMS readySignalParam{
          (unsigned long long)peerDstPtr, 1, MU_ATOMIC_VALUE_TYPE_ATOMIC_ADD64};
      MUCHECKGOTO(muGraphAddMemAtomicValueNode(&ceColl.nodes[i][6], ceColl.graph,
                                               &ceColl.nodes[i][5], 1, &readySignalParam, ceColl.ctx), ret, fail);

      // Node 7: wait for completePtrs[i] == seqNum+1 (scatter fully done)
      MUSA_MEM_WAIT_WRITE_NODE_PARAMS waitFinishParam{
          (unsigned long long)(&completePtrs[i]),
          static_cast<muuint64_t>(comm->nRanks + 1),
          MU_STREAM_WAIT_VALUE_EQ, MU_STREAM_MEM_OP_WAIT_VALUE_64};
      MUCHECKGOTO(muGraphAddMemWaitWriteNode(&ceColl.nodes[i][7], ceColl.graph,
                                             &ceColl.nodes[i][6], 1, &waitFinishParam, ceColl.ctx), ret, fail);

      ceColl.waitParams_v2[i].push_back(waitReduceParam);
      ceColl.waitParams_v2[i].push_back(waitFinishParam);
      ceColl.cpyParams_v2[i].push_back(scatterParam);
      ceColl.atomicParams_v2[i].push_back(reduceParam);
    }
  }

  MUCHECKGOTO(muGraphInstantiate(&ceColl.graphExec, ceColl.graph, nullptr, nullptr, 0), ret, fail);
  MCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCeReduceScatterInit(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;

  auto& ceColl = comm->ceReduceScatterColl;

  MCCLCHECKGOTO(mcclCeReduceCollInitSync(comm, ceColl), ret, fail);

  MUCHECKGOTO(muCtxGetCurrent(&ceColl.ctx), ret, fail);
  MUCHECKGOTO(muGraphCreate(&ceColl.graph, 0), ret, fail);

  MUSACHECKGOTO(musaMalloc(&ceColl.local_barrier_ptr, sizeof(uint64_t)), ret, fail);
  MUSACHECKGOTO(musaMemset(ceColl.local_barrier_ptr, 0, sizeof(uint64_t)), ret, fail);

  {
    uint64_t* readyPtrs    = (uint64_t*)ceColl.baseUCSymReadyPtr;
    uint64_t* completePtrs = (uint64_t*)ceColl.baseUCSymComplPtr;

    ceColl.nodes.resize(comm->nRanks);
    ceColl.waitParams_v2.resize(comm->nRanks);
    ceColl.cpyParams_v2.resize(comm->nRanks);
    ceColl.atomicParams_v2.resize(comm->nRanks);

    for (int i = 0; i < comm->nRanks; i++) {
      ceColl.nodes[i].resize(kCeReduceCollSubnodes);

      void* peerDstPtr = nullptr;
      void* dstPtr = (void*)&readyPtrs[comm->rank];
      size_t offset = (uint8_t*)dstPtr - (uint8_t*)ceColl.syncWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceColl.syncWin, offset, i, &peerDstPtr), ret, fail);

      // Node 0: signal rank i that we are ready
      MUSA_MEM_ATOMIC_VALUE_NODE_PARAMS localBarrierParam{
          (unsigned long long)peerDstPtr, 1, MU_ATOMIC_VALUE_TYPE_ATOMIC_ADD64};
      MUCHECKGOTO(muGraphAddMemAtomicValueNode(&ceColl.nodes[i][0], ceColl.graph,
                                               nullptr, 0, &localBarrierParam, ceColl.ctx), ret, fail);

      // Node 1: wait for readyPtrs[i] == ceSeqNum (placeholder 0)
      MUSA_MEM_WAIT_WRITE_NODE_PARAMS waitReadyParam{
          (unsigned long long)(&readyPtrs[i]), 0,
          MU_STREAM_WAIT_VALUE_EQ, MU_STREAM_MEM_OP_WAIT_VALUE_64};
      MUCHECKGOTO(muGraphAddMemWaitWriteNode(&ceColl.nodes[i][1], ceColl.graph,
                                             &ceColl.nodes[i][0], 1, &waitReadyParam, ceColl.ctx), ret, fail);
      ceColl.waitParams_v2[i].push_back(waitReadyParam);

      // Node 2: copy local sendbuff slice to recvbuff (placeholder)
      dstPtr = (void*)&completePtrs[comm->rank];
      offset = (uint8_t*)dstPtr - (uint8_t*)ceColl.syncWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceColl.syncWin, offset, i, &peerDstPtr), ret, fail);
      MUSA_MEM_TRANSFER_NODE_PARAMS transferParam{
          (MUdeviceptr)peerDstPtr, (MUdeviceptr)(&readyPtrs[i]), sizeof(uint64_t)};
      MUCHECKGOTO(muGraphAddMemTransferNode(&ceColl.nodes[i][2], ceColl.graph,
                                            &ceColl.nodes[i][1], 1, &transferParam, ceColl.ctx), ret, fail);
      ceColl.cpyParams_v2[i].push_back(transferParam);

      // Node 3: increment local barrier counter to signal this lane's copy is done
      MUSA_MEM_ATOMIC_VALUE_NODE_PARAMS localSignalParam{
          (unsigned long long)(ceColl.local_barrier_ptr), 1,
          MU_ATOMIC_VALUE_TYPE_ATOMIC_ADD64};
      MUCHECKGOTO(muGraphAddMemAtomicValueNode(&ceColl.nodes[i][3], ceColl.graph,
                                               &ceColl.nodes[i][2], 1, &localSignalParam, ceColl.ctx), ret, fail);

      // Node 4: wait for local barrier == ceSeqNum * nRanks (all copies done)
      MUSA_MEM_WAIT_WRITE_NODE_PARAMS waitCopyParam{
          (unsigned long long)(ceColl.local_barrier_ptr), 0,
          MU_STREAM_WAIT_VALUE_EQ, MU_STREAM_MEM_OP_WAIT_VALUE_64};
      MUCHECKGOTO(muGraphAddMemWaitWriteNode(&ceColl.nodes[i][4], ceColl.graph,
                                             &ceColl.nodes[i][3], 1, &waitCopyParam, ceColl.ctx), ret, fail);
      ceColl.waitParams_v2[i].push_back(waitCopyParam);

      // Node 5: atomic reduce – pull rank i's send slice into recvbuff (placeholder)
      dstPtr = (void*)&completePtrs[comm->rank];
      offset = (uint8_t*)dstPtr - (uint8_t*)ceColl.syncWin->userPtr;
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, ceColl.syncWin, offset, i, &peerDstPtr), ret, fail);
      MUSA_MEM_ATOMIC_NODE_PARAMS reduceParam{
          (unsigned long long)dstPtr, (unsigned long long)peerDstPtr, 1,
          MU_ATOMIC_TYPE_ATOMIC_ADD64};
      MUCHECKGOTO(muGraphAddMemAtomicNode(&ceColl.nodes[i][5], ceColl.graph,
                                          &ceColl.nodes[i][4], 1, &reduceParam, ceColl.ctx), ret, fail);
      ceColl.atomicParams_v2[i].push_back(reduceParam);

      // Node 6: signal rank i that reduction is complete
      MUSA_MEM_ATOMIC_VALUE_NODE_PARAMS readySignalParam{
          (unsigned long long)peerDstPtr, 1, MU_ATOMIC_VALUE_TYPE_ATOMIC_ADD64};
      MUCHECKGOTO(muGraphAddMemAtomicValueNode(&ceColl.nodes[i][6], ceColl.graph,
                                               &ceColl.nodes[i][5], 1, &readySignalParam, ceColl.ctx), ret, fail);

      // Node 7: wait for completePtrs[i] == ceSeqNum (reduce-scatter done for rank i)
      MUSA_MEM_WAIT_WRITE_NODE_PARAMS waitFinishParam{
          (unsigned long long)(&completePtrs[i]),
          static_cast<muuint64_t>(comm->nRanks + 1),
          MU_STREAM_WAIT_VALUE_EQ, MU_STREAM_MEM_OP_WAIT_VALUE_64};
      MUCHECKGOTO(muGraphAddMemWaitWriteNode(&ceColl.nodes[i][7], ceColl.graph,
                                             &ceColl.nodes[i][6], 1, &waitFinishParam, ceColl.ctx), ret, fail);
      ceColl.waitParams_v2[i].push_back(waitFinishParam);
    }
  }

  MUCHECKGOTO(muGraphInstantiate(&ceColl.graphExec, ceColl.graph, nullptr, nullptr, 0), ret, fail);
  MCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0), ret, fail);

exit:
  return ret;
fail:
  WARN("rank %d: mcclCeReduceScatterInit failed ret=%d", comm->rank, ret);
  goto exit;
}

mcclResult_t mcclCeAllReduceUpdateParams(struct mcclComm* comm,
                                            struct mcclCeCollArgs* args) {
  mcclResult_t ret = mcclSuccess;
  auto& ceColl = comm->ceAllreduceColl;
  ceColl.ceSeqNum++;

  const size_t stride = args->nElts / (size_t)comm->nRanks;
  uint8_t* local_reduce_ptr = args->sendBuff + (size_t)comm->rank * stride * args->eltSize;

  MUatomicType atomicType;
  MCCLCHECKGOTO(getAtomicType(args->datatype, args->op, atomicType), ret, fail);

  for (int i = 0; i < comm->nRanks; i++) {
    // Update Node 1: waitReadyParam – advance expected sequence number
    auto& readyParam = ceColl.waitParams_v2[i][0];
    readyParam.value = (muuint64_t)ceColl.ceSeqNum;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][1],
                                                     &readyParam, ceColl.ctx), ret, fail);
    if (i == comm->rank) continue;

    // Update Node 2: atomic reduce – local slice dst + peer src
    void* peerSrcPtr = nullptr;
    size_t offset = local_reduce_ptr - (uint8_t*)args->sendWin->userPtr;
    MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->sendWin, offset, i, &peerSrcPtr), ret, fail);
    auto& atomicParam = ceColl.atomicParams_v2[i][0];
    atomicParam.dst = (MUdeviceptr)local_reduce_ptr;
    atomicParam.src = (MUdeviceptr)peerSrcPtr;
    atomicParam.elementCount = (unsigned int)stride;
    atomicParam.operation = atomicType;
    MUCHECKGOTO(muGraphExecMemAtomicNodeSetParams(ceColl.graphExec, ceColl.nodes[i][2],
                                                  &atomicParam, ceColl.ctx), ret, fail);

    // Update Node 4: waitReduceParam – wait for (nRanks-1)*seqNum reductions
    auto& waitReduceParam = ceColl.waitParams_v2[i][1];
    waitReduceParam.value = (muuint64_t)ceColl.ceSeqNum * (muuint64_t)(comm->nRanks - 1);
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][4],
                                                     &waitReduceParam, ceColl.ctx), ret, fail);

    // Update Node 5: scatter – copy our reduced slice back to rank i's position in their buffer
    uint8_t* peer_reduce_ptr = args->sendBuff + (size_t)i * stride * args->eltSize;
    void* peerScatterDst = nullptr;
    offset = peer_reduce_ptr - (uint8_t*)args->sendWin->userPtr;
    MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->sendWin, offset, i, &peerScatterDst), ret, fail);
    auto& scatterParam = ceColl.cpyParams_v2[i][0];
    scatterParam.dst = (MUdeviceptr)peer_reduce_ptr;
    scatterParam.src = (MUdeviceptr)peerScatterDst;
    scatterParam.ByteCount = stride * args->eltSize;
    MUCHECKGOTO(muGraphExecMemTransferNodeSetParams(ceColl.graphExec, ceColl.nodes[i][5],
                                                    &scatterParam, ceColl.ctx), ret, fail);

    // Update Node 7: waitFinishParam – wait for seqNum+1 signals
    auto& finishParam = ceColl.waitParams_v2[i][2];
    finishParam.value = (muuint64_t)ceColl.ceSeqNum;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][7],
                                                     &finishParam, ceColl.ctx), ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclCeAllReduce(struct mcclComm* comm, struct mcclCeCollArgs* args,
                                musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  if (args->sendBuff != args->recvBuff || !isAtomicOpSupported(args->op)) {
    return mcclInvalidUsage;
  }
  if (args->sendWin == nullptr) return mcclInvalidUsage;

  MCCLCHECKGOTO(mcclCeAllReduceUpdateParams(comm, args), ret, fail);
  MUSACHECKGOTO(musaGraphLaunch(comm->ceAllreduceColl.graphExec, stream), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclCeReduceScatterUpdateParams(struct mcclComm* comm,
                                                struct mcclCeCollArgs* args) {
  mcclResult_t ret = mcclSuccess;
  auto& ceColl = comm->ceReduceScatterColl;
  ceColl.ceSeqNum++;

  const size_t count = args->nElts;
  const size_t local_offset = (size_t)comm->rank * count;
  uint8_t* local_reduce_ptr = args->sendBuff + local_offset * args->eltSize;
  const size_t local_copy_stride = count / (size_t)comm->nRanks;
  const bool useZeroInit = mcclCeReduceScatterUseZeroInit(comm, args);

  MUatomicType atomicType;
  MCCLCHECKGOTO(getAtomicType(args->datatype, args->op, atomicType), ret, fail);

  for (int i = 0; i < comm->nRanks; i++) {
    // Update Node 1: waitReadyParam
    auto& readyParam = ceColl.waitParams_v2[i][0];
    readyParam.value = (muuint64_t)ceColl.ceSeqNum;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][1],
                                                     &readyParam, ceColl.ctx), ret, fail);

    // Update Node 2: seed recvBuff from the local input unless the independent
    // receive buffer was zero-initialized for the large Sum optimization.
    if (useZeroInit) {
      MUCHECKGOTO(muGraphNodeSetEnabled(ceColl.graphExec, ceColl.nodes[i][2], 0), ret, fail);
      MUCHECKGOTO(muGraphNodeSetEnabled(ceColl.graphExec, ceColl.nodes[i][4], 0), ret, fail);
    } else {
      auto& copyParam = ceColl.cpyParams_v2[i][0];
      if (count < (size_t)comm->nRanks) {
        if (i == comm->rank) {
          copyParam.dst = (MUdeviceptr)args->recvBuff;
          copyParam.src = (MUdeviceptr)(args->sendBuff + local_offset * args->eltSize);
          copyParam.ByteCount = count * args->eltSize;
          MUCHECKGOTO(muGraphNodeSetEnabled(ceColl.graphExec, ceColl.nodes[i][2], 1), ret, fail);
          MUCHECKGOTO(muGraphExecMemTransferNodeSetParams(ceColl.graphExec, ceColl.nodes[i][2],
                                                          &copyParam, ceColl.ctx), ret, fail);
        } else {
          MUCHECKGOTO(muGraphNodeSetEnabled(ceColl.graphExec, ceColl.nodes[i][2], 0), ret, fail);
        }
      } else {
        copyParam.dst = (MUdeviceptr)(args->recvBuff + (size_t)i * local_copy_stride * args->eltSize);
        copyParam.src = (MUdeviceptr)(args->sendBuff + local_offset * args->eltSize
                                      + (size_t)i * local_copy_stride * args->eltSize);
        copyParam.ByteCount = local_copy_stride * args->eltSize;
        if (count > 0) {
          MUCHECKGOTO(muGraphNodeSetEnabled(ceColl.graphExec, ceColl.nodes[i][2], 1), ret, fail);
          MUCHECKGOTO(muGraphExecMemTransferNodeSetParams(ceColl.graphExec, ceColl.nodes[i][2],
                                                          &copyParam, ceColl.ctx), ret, fail);
        } else {
          MUCHECKGOTO(muGraphNodeSetEnabled(ceColl.graphExec, ceColl.nodes[i][2], 0), ret, fail);
        }
      }
      MUCHECKGOTO(muGraphNodeSetEnabled(ceColl.graphExec, ceColl.nodes[i][4], 1), ret, fail);
    }

    // Update Node 4: waitCopyParam – wait for all nRanks copies to finish
    auto& waitCopyParam = ceColl.waitParams_v2[i][1];
    waitCopyParam.value = (muuint64_t)ceColl.ceSeqNum * (muuint64_t)comm->nRanks;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][4],
                                                     &waitCopyParam, ceColl.ctx), ret, fail);

    // Update Node 5: atomic reduce
    void* peerSrcPtr = nullptr;
    if (i != comm->rank) {
      MCCLCHECKGOTO(mcclDevrGetLsaRankPtr(comm, args->sendWin,
          local_reduce_ptr - (uint8_t*)args->sendWin->userPtr, i, &peerSrcPtr), ret, fail);
    }
    auto& atomicParam = ceColl.atomicParams_v2[i][0];
    atomicParam.dst = (MUdeviceptr)args->recvBuff;
    atomicParam.src = (i == comm->rank)
        ? (MUdeviceptr)(args->sendBuff + local_offset * args->eltSize)
        : (MUdeviceptr)peerSrcPtr;
    atomicParam.elementCount = (unsigned int)count;
    atomicParam.operation = atomicType;

    if (i == comm->rank && !useZeroInit) {
      MUCHECKGOTO(muGraphNodeSetEnabled(ceColl.graphExec, ceColl.nodes[i][5], 0), ret, fail);
    } else {
      MUCHECKGOTO(muGraphNodeSetEnabled(ceColl.graphExec, ceColl.nodes[i][5], 1), ret, fail);
      MUCHECKGOTO(muGraphExecMemAtomicNodeSetParams(ceColl.graphExec, ceColl.nodes[i][5],
                                                    &atomicParam, ceColl.ctx), ret, fail);
    }

    // Update Node 7: waitFinishParam
    auto& finishParam = ceColl.waitParams_v2[i][2];
    finishParam.value = (muuint64_t)ceColl.ceSeqNum;
    MUCHECKGOTO(muGraphExecMemWaitWriteNodeSetParams(ceColl.graphExec, ceColl.nodes[i][7],
                                                     &finishParam, ceColl.ctx), ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclCeReduceScatter(struct mcclComm* comm, struct mcclCeCollArgs* args,
                                    musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;

  if (!args->sendBuff || !args->recvBuff || !isAtomicOpSupported(args->op)) {
    return mcclInvalidUsage;
  }
  if (args->sendWin == nullptr) return mcclInvalidUsage;

  if (mcclCeReduceScatterUseZeroInit(comm, args)) {
    MUSACHECKGOTO(musaMemsetAsync(args->recvBuff, 0, args->nElts * args->eltSize, stream), ret, fail);
  }
  MCCLCHECKGOTO(mcclCeReduceScatterUpdateParams(comm, args), ret, fail);
  MUSACHECKGOTO(musaGraphLaunch(comm->ceReduceScatterColl.graphExec, stream), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclLaunchCeColl(struct mcclComm* comm, struct mcclKernelPlan* plan) {
  mcclResult_t ret = mcclSuccess;
  musaStream_t stream = comm->planner.streams->stream;
  struct mcclCeCollArgs* args = plan->ceCollArgs;

  switch (args->func) {
    case mcclFuncAllGather:
      MCCLCHECKGOTO(mcclCeAllGather(comm, args, stream), ret, fail);
      break;
    case mcclFuncAlltoAll:
      MCCLCHECKGOTO(mcclCeAlltoAll(comm, args, stream), ret, fail);
      break;
    case mcclFuncAlltoAllv:
      MCCLCHECKGOTO(mcclCeAllToAllv(comm, args, stream), ret, fail);
      break;
    case mcclFuncScatter:
      MCCLCHECKGOTO(mcclCeScatter(comm, args, stream), ret, fail);
      break;
    case mcclFuncGather:
      MCCLCHECKGOTO(mcclCeGather(comm, args, stream), ret, fail);
      break;
    case mcclFuncAllReduce:
      MCCLCHECKGOTO(mcclCeAllReduce(comm, args, stream), ret, fail);
      break;
    case mcclFuncReduceScatter:
      MCCLCHECKGOTO(mcclCeReduceScatter(comm, args, stream), ret, fail);
      break;
    default:
      ret = mcclInvalidUsage;
  }

exit:
  return ret;
fail:
  goto exit;
}
