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

#ifndef MCCL_CE_COLL_H_
#define MCCL_CE_COLL_H_

#include "mccl.h"
#include "mccl_common.h"
#include "bitops.h"
#include <musa.h>
#include <vector>

// Memory operations per rank for different synchronization protocols
#define MCCL_CE_SYNC_OPS_PER_RANK_MC 2
#define MCCL_CE_SYNC_OPS_PER_RANK_UC 3

struct mcclCeColl {
  uint8_t* baseUCSymReadyPtr;
  uint8_t* baseUCSymComplPtr;
  size_t baseUCSymReadyOffset;
  size_t baseUCSymComplOffset;
  uint64_t ceSeqNum;
  bool useCompletePtr;
  uint32_t intraBatchSyncFreq;
  uint64_t intraBatchSyncMsgThreshold;
  struct mcclDevrWindow* ceSyncWin;
};

// MUSA Graph-based CE collective state for AllReduce and ReduceScatter.
// Uses hardware atomic operations for in-place reduction over symmetric memory.
struct mcclCeReduceColl {
  MUgraph    graph;
  MUgraphExec graphExec;
  std::vector<std::vector<MUgraphNode>>                       nodes;
  MUcontext  ctx;
  std::vector<std::vector<MUSA_MEM_WAIT_WRITE_NODE_PARAMS>>   waitParams_v2;
  std::vector<std::vector<MUSA_MEM_TRANSFER_NODE_PARAMS>>     cpyParams_v2;
  std::vector<std::vector<MUSA_MEM_ATOMIC_NODE_PARAMS>>       atomicParams_v2;
  uint8_t*   baseUCSymReadyPtr;
  uint8_t*   baseUCSymComplPtr;
  uint64_t   ceSeqNum;
  void*      local_barrier_ptr;   // device allocation (musaMalloc) for local barrier
  struct mcclDevrWindow* syncWin;
  bool       graphInitQueued;     // true once this coll's graph init task is in the queue
};

struct mcclCeAllGatherColl {
  MUgraph    graph;
  MUgraphExec graphExec;
  std::vector<std::vector<MUgraphNode>>                       nodes;
  MUcontext  ctx;
  std::vector<std::vector<MUSA_MEM_WAIT_WRITE_NODE_PARAMS>>   waitParams_v2;
  std::vector<std::vector<MUSA_MEM_TRANSFER_NODE_PARAMS>>     cpyParams_v2;
  uint8_t*   baseUCSymReadyPtr;
  uint8_t*   baseUCSymComplPtr;
  uint64_t   ceSeqNum;
  struct mcclDevrWindow* syncWin;
  bool       graphInitQueued;
};

struct mcclCeAlltoAllColl {
  MUgraph    graph;
  MUgraphExec graphExec;
  std::vector<std::vector<MUgraphNode>>                     nodes;
  MUcontext  ctx;
  std::vector<std::vector<MUSA_MEM_WAIT_WRITE_NODE_PARAMS>> waitParams_v2;
  std::vector<std::vector<MUSA_MEM_TRANSFER_NODE_PARAMS>>   cpyParams_v2;
  uint8_t*   baseUCSymReadyPtr;
  uint8_t*   baseUCSymComplPtr;
  uint64_t   ceSeqNum;
  struct mcclDevrWindow* syncWin;
  bool       graphInitQueued;
};

// Identifies which phase of CE initialization a task performs.
// Base init (sync window) is shared by all CE collectives.
// Graph inits are queued lazily for collectives that use MUSA graph nodes.
enum mcclCeInitTaskType {
  mcclCeInitTaskTypeBase         = 0,
  mcclCeInitTaskTypeAllReduce    = 1,
  mcclCeInitTaskTypeReduceScatter = 2,
  mcclCeInitTaskTypeAllGather = 3,
  mcclCeInitTaskTypeAllGatherInplace = 4,
  mcclCeInitTaskTypeAlltoAll = 5,
};

struct mcclCeInitTask {
  struct mcclCeInitTask *next;
  struct mcclComm* comm;
  mcclCeInitTaskType type;
};

struct alignas(16) mcclCeCollArgs {
  mcclFunc_t func;
  int rootRank;
  size_t nElts;
  size_t eltSize;
  uint8_t* sendBuff;
  uint8_t* recvBuff;
  struct mcclDevrWindow* sendWin;
  struct mcclDevrWindow* recvWin;
  mcclDataType_t datatype;
  mcclRedOp_t    op;
  // AllToAllv-specific (nullptr for other collectives)
  const size_t* sendcounts;
  const size_t* recvcounts;
  const size_t* global_sdispls;
  const size_t* rdispls;
};

struct mcclCeBatchOpsParams {
  void** dsts;
  void** srcs;
  size_t* sizes;
  size_t numOps;
  bool intraBatchSync;
#if MUSART_VERSION >= 40380
  musaMemcpyAttributes* attrs;
  size_t* attrIdxs;
  size_t numAttrs;
#endif
};

bool mcclCeImplemented(mcclFunc_t coll, int/*mcclDevRedOp_t*/ red, mcclDataType_t ty);

bool mcclCeUsePullMode();

bool mcclCeTransferGraphSupported();

bool mcclCeAllGatherGraphSupported();

bool mcclCeAllGatherIsInplace(const void* sendBuff, const void* recvBuff,
                              size_t chunkBytes, int rank);

mcclResult_t mcclCeInit(struct mcclComm* comm, mcclCeInitTaskType type);

mcclResult_t mcclCeFinalize(struct mcclComm* comm);

mcclResult_t mcclMemOpSync(struct mcclComm* comm, musaStream_t stream);

mcclResult_t mcclCeInitBatchOpsParams(struct mcclCeBatchOpsParams* params, int nRanks);
void mcclCeFreeBatchOpsParams(struct mcclCeBatchOpsParams* params);
mcclResult_t mcclCeLaunchBatchOps(struct mcclComm* comm, struct mcclCeBatchOpsParams* params,
                                  musaStream_t stream);


mcclResult_t mcclCeInitBatchOpsParams(struct mcclCeBatchOpsParams* params, int nRanks);
void mcclCeFreeBatchOpsParams(struct mcclCeBatchOpsParams* params);
mcclResult_t mcclCeLaunchBatchOps(struct mcclComm* comm, struct mcclCeBatchOpsParams* params,
                                  musaStream_t stream);


mcclResult_t mcclLaunchCeColl(struct mcclComm* comm, struct mcclKernelPlan* plan);

mcclResult_t mcclCeAllGather(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream);

mcclResult_t mcclCeScatter(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream);

mcclResult_t mcclCeGather(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream);

mcclResult_t mcclCeAlltoAll(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream);

mcclResult_t mcclCeAllToAllv(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream);

mcclResult_t mcclCeAllReduce(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream);

mcclResult_t mcclCeReduceScatter(struct mcclComm* comm, struct mcclCeCollArgs* args, musaStream_t stream);
#endif /* MCCL_CE_COLL_H_ */
