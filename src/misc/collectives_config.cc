/*************************************************************************
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 ************************************************************************/
#include "collconfig.h"
#include "enqueue.h"
#include "group.h"

static mcclResult_t enqueueConfigured(mcclInfo* info, const mcclCollConfig_t* config) {
  mcclResult_t ret = mcclParseCollConfig(config, &info->collConfig);
  if (ret != mcclSuccess) return mcclGroupErrCheck(ret);
  return mcclEnqueueCheck(info);
}

MCCL_API(mcclResult_t, mcclAllReduceConfig, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    mcclRedOp_t op, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config);
mcclResult_t mcclAllReduceConfig(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    mcclRedOp_t op, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config) {
  if (config == nullptr) return mcclAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream);
  mcclInfo info = {mcclFuncAllReduce, "AllReduceConfig", sendbuff, recvbuff,
      count, datatype, op, 0, comm, stream, ALLREDUCE_CHUNKSTEPS, ALLREDUCE_SLICESTEPS};
  return enqueueConfigured(&info, config);
}

MCCL_API(mcclResult_t, mcclAllGatherConfig, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config);
mcclResult_t mcclAllGatherConfig(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config) {
  if (config == nullptr) return mcclAllGather(sendbuff, recvbuff, count, datatype, comm, stream);
  mcclInfo info = {mcclFuncAllGather, "AllGatherConfig", sendbuff, recvbuff,
      count, datatype, mcclSum, 0, comm, stream, ALLGATHER_CHUNKSTEPS, ALLGATHER_SLICESTEPS};
  return enqueueConfigured(&info, config);
}

MCCL_API(mcclResult_t, mcclBroadcastConfig, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    int root, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config);
mcclResult_t mcclBroadcastConfig(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    int root, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config) {
  if (config == nullptr) return mcclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream);
  mcclInfo info = {mcclFuncBroadcast, "BroadcastConfig", sendbuff, recvbuff,
      count, datatype, mcclSum, root, comm, stream, BROADCAST_CHUNKSTEPS, BROADCAST_SLICESTEPS};
  return enqueueConfigured(&info, config);
}

MCCL_API(mcclResult_t, mcclReduceConfig, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    mcclRedOp_t op, int root, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config);
mcclResult_t mcclReduceConfig(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    mcclRedOp_t op, int root, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config) {
  if (config == nullptr) return mcclReduce(sendbuff, recvbuff, count, datatype, op, root, comm, stream);
  mcclInfo info = {mcclFuncReduce, "ReduceConfig", sendbuff, recvbuff,
      count, datatype, op, root, comm, stream, REDUCE_CHUNKSTEPS, REDUCE_SLICESTEPS};
  return enqueueConfigured(&info, config);
}

MCCL_API(mcclResult_t, mcclReduceScatterConfig, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    mcclRedOp_t op, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config);
mcclResult_t mcclReduceScatterConfig(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    mcclRedOp_t op, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config) {
  if (config == nullptr) return mcclReduceScatter(sendbuff, recvbuff, count, datatype, op, comm, stream);
  mcclInfo info = {mcclFuncReduceScatter, "ReduceScatterConfig", sendbuff, recvbuff,
      count, datatype, op, 0, comm, stream, REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS};
  return enqueueConfigured(&info, config);
}

MCCL_API(mcclResult_t, mcclAlltoAllConfig, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config);
mcclResult_t mcclAlltoAllConfig(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config) {
  if (config == nullptr) return mcclAlltoAll(sendbuff, recvbuff, count, datatype, comm, stream);
  mcclInfo info = {mcclFuncAlltoAll, "AlltoAllConfig", sendbuff, recvbuff,
      count, datatype, mcclSum, 0, comm, stream, ALLTOALL_CHUNKSTEPS, ALLTOALL_SLICESTEPS};
  return enqueueConfigured(&info, config);
}

MCCL_API(mcclResult_t, mcclGatherConfig, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    int root, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config);
mcclResult_t mcclGatherConfig(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    int root, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config) {
  if (config == nullptr) return mcclGather(sendbuff, recvbuff, count, datatype, root, comm, stream);
  mcclInfo info = {mcclFuncGather, "GatherConfig", sendbuff, recvbuff,
      count, datatype, mcclSum, root, comm, stream, GATHER_CHUNKSTEPS, GATHER_SLICESTEPS};
  return enqueueConfigured(&info, config);
}

MCCL_API(mcclResult_t, mcclScatterConfig, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    int root, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config);
mcclResult_t mcclScatterConfig(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
    int root, mcclComm_t comm, musaStream_t stream, const mcclCollConfig_t* config) {
  if (config == nullptr) return mcclScatter(sendbuff, recvbuff, count, datatype, root, comm, stream);
  mcclInfo info = {mcclFuncScatter, "ScatterConfig", sendbuff, recvbuff,
      count, datatype, mcclSum, root, comm, stream, SCATTER_CHUNKSTEPS, SCATTER_SLICESTEPS};
  return enqueueConfigured(&info, config);
}
