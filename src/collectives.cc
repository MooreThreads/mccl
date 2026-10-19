/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "argcheck.h" // Need some checks here since we access comm
#include "ce_coll.h"
#include "collectives.h"
#include "dev_runtime.h"
#include "enqueue.h"
#include "mccl.h"
#include "mttx_payload_schemas.h"

const char* mcclFuncToString(mcclFunc_t fn) {
  switch (fn) {
  case mcclFuncAllGather: return "AllGather";
  case mcclFuncAllReduce: return "AllReduce";
  case mcclFuncAlltoAll: return "AlltoAll";
  case mcclFuncAlltoAllv: return "AlltoAllv";
  case mcclFuncBroadcast: return "Broadcast";
  case mcclFuncGather: return "Gather";
  case mcclFuncRecv: return "Recv";
  case mcclFuncReduce: return "Reduce";
  case mcclFuncReduceScatter: return "ReduceScatter";
  case mcclFuncScatter: return "Scatter";
  case mcclFuncSendRecv: return "SendRecv";
  case mcclFuncSend: return "Send";
  case mcclFuncPutSignal: return "PutSignal";
  case mcclFuncSignal: return "Signal";
  case mcclFuncWaitSignal: return "WaitSignal";
  default: return "Invalid";
  }
}

const char* mcclDevRedOpToString(mcclDevRedOp_t op) {
  switch (op) {
  case mcclDevSum: return "Sum";
  case mcclDevProd: return "Prod";
  case mcclDevMinMax: return "MinMax";
  case mcclDevPreMulSum: return "PreMulSum";
  case mcclDevSumPostDiv: return "SumPostDiv";
  default: return "Unknown";
  }
}

const char* mcclDatatypeToString(mcclDataType_t type) {
  switch (type) {
  case mcclInt8: return "mcclInt8";
  case mcclInt32: return "mcclInt32";
  case mcclUint32: return "mcclUint32";
  case mcclInt64: return "mcclInt64";
  case mcclUint64: return "mcclUint64";
  case mcclFloat16: return "mcclFloat16";
  case mcclFloat32: return "mcclFloat32";
  case mcclFloat64: return "mcclFloat64";
  case mcclBfloat16: return "mcclBfloat16";
  case mcclFloat8e4m3: return "mcclFloat8e4m3";
  case mcclFloat8e5m2: return "mcclFloat8e5m2";
  default: return "Unknown";
  }
}

const char* mcclAlgoToString(int algo) {
  switch (algo) {
  case MCCL_ALGO_TREE: return "TREE";
  case MCCL_ALGO_RING: return "RING";
  case MCCL_ALGO_COLLNET_DIRECT: return "COLLNET_DIRECT";
  case MCCL_ALGO_COLLNET_CHAIN: return "COLLNET_CHAIN";
  case MCCL_ALGO_MTLS: return "MTLS";
  case MCCL_ALGO_MTLS_TREE: return "MTLS_TREE";
  case MCCL_ALGO_PAT: return "PAT";
  default: return "Unknown";
  }
}

const char* mcclProtoToString(int proto) {
  switch (proto) {
  case MCCL_PROTO_LL: return "LL";
  case MCCL_PROTO_LL128: return "LL128";
  case MCCL_PROTO_SIMPLE: return "SIMPLE";
  default: return "Unknown";
  }
}

MCCL_API(mcclResult_t, mcclAllGather, const void* sendbuff, void* recvbuff, size_t sendcount,
    mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream);
mcclResult_t mcclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount,
    mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream) {
  // Just pass the size of one message and not the total bytes sent/received.
  MTTX3_FUNC_WITH_PARAMS(AllGather, McclNvtxParamsAllGather,
    MTTX3_PAYLOAD(comm ? comm->commHash : 0, sendcount * mcclTypeSize(datatype)));

  struct mcclInfo info = { mcclFuncAllGather, "AllGather",
    sendbuff, recvbuff, sendcount, datatype, mcclSum, 0, comm, stream, /* Args */
    ALLGATHER_CHUNKSTEPS, ALLGATHER_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclAlltoAll, const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, mcclComm* comm, musaStream_t stream);
mcclResult_t mcclAlltoAll(const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, mcclComm* comm, musaStream_t stream) {
  MTTX3_FUNC_WITH_PARAMS(AlltoAll, McclNvtxParamsAlltoAll,
    MTTX3_PAYLOAD(comm ? comm->commHash : 0, count * mcclTypeSize(datatype)));

  struct mcclInfo info = { mcclFuncAlltoAll, "AlltoAll",
    sendbuff, recvbuff, count, datatype, mcclSum, 0, comm, stream, /* Args */
    ALLTOALL_CHUNKSTEPS, ALLTOALL_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclAllToAllv, const void* sendbuff, const size_t sendcounts[],
    const size_t global_sdispls[], void* recvbuff, const size_t recvcounts[],
    const size_t rdispls[], mcclDataType_t datatype, mcclComm* comm, musaStream_t stream);
mcclResult_t mcclAllToAllv(const void* sendbuff, const size_t sendcounts[],
    const size_t global_sdispls[], void* recvbuff, const size_t recvcounts[],
    const size_t rdispls[], mcclDataType_t datatype, mcclComm* comm, musaStream_t stream) {
  struct mcclInfo info = { mcclFuncAlltoAllv, "AlltoAllv",
    sendbuff, recvbuff, /*count=*/1, datatype, mcclSum, 0, comm, stream,
    ALLTOALL_CHUNKSTEPS, ALLTOALL_SLICESTEPS,
    sendcounts, recvcounts, global_sdispls, rdispls };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclAllReduce, const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, mcclRedOp_t op, mcclComm* comm, musaStream_t stream);
mcclResult_t mcclAllReduce(const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, mcclRedOp_t op, mcclComm* comm, musaStream_t stream) {
  MTTX3_FUNC_WITH_PARAMS(AllReduce, McclNvtxParamsAllReduce,
    MTTX3_PAYLOAD(comm ? comm->commHash : 0, count * mcclTypeSize(datatype), op));

  // CE fast-path: bypass enqueue/group machinery to match 2.11ace latency.
  // Conditions: CE graph init done, in-place, single-node, symmetric window registered.
  if (comm != nullptr &&
      sendbuff == recvbuff &&
      comm->symmetricSupport &&
      comm->nNodes == 1 &&
      comm->config.CTAPolicy == MCCL_CTA_POLICY_ZERO &&
      comm->ceAllreduceColl.graphExec != nullptr &&
      mcclCeImplemented(mcclFuncAllReduce, (int)op, datatype)) {
    struct mcclDevrWindow* sendWin = nullptr;
    mcclDevrFindWindow(comm, sendbuff, &sendWin);
    if (sendWin != nullptr && (sendWin->winFlags & MCCL_WIN_COLL_SYMMETRIC)) {
      struct mcclCeCollArgs args = {};
      args.func     = mcclFuncAllReduce;
      args.nElts    = count;
      args.eltSize  = mcclTypeSize(datatype);
      args.sendBuff = (uint8_t*)sendbuff;
      args.recvBuff = (uint8_t*)recvbuff;
      args.sendWin  = sendWin;
      args.recvWin  = sendWin;
      args.datatype = datatype;
      args.op       = op;
      return mcclCeAllReduce(comm, &args, stream);
    }
  }

  struct mcclInfo info = { mcclFuncAllReduce, "AllReduce",
    sendbuff, recvbuff, count, datatype, op, 0, comm, stream, /* Args */
    ALLREDUCE_CHUNKSTEPS, ALLREDUCE_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclBroadcast, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root,
    mcclComm_t comm, musaStream_t stream);
mcclResult_t mcclBroadcast(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root,
    mcclComm_t comm, musaStream_t stream) {
  MTTX3_FUNC_WITH_PARAMS(Broadcast, McclNvtxParamsBroadcast,
    MTTX3_PAYLOAD(comm ? comm->commHash : 0, count * mcclTypeSize(datatype), root));

  struct mcclInfo info = { mcclFuncBroadcast, "Broadcast",
    sendbuff, recvbuff, count, datatype, mcclSum, root, comm, stream, /* Args */
    BROADCAST_CHUNKSTEPS, BROADCAST_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}
/* Deprecated original "in place" function, similar to MPI */
MCCL_API(mcclResult_t, mcclBcast, void* buff, size_t count, mcclDataType_t datatype, int root,
    mcclComm_t comm, musaStream_t stream);
mcclResult_t mcclBcast(void* buff, size_t count, mcclDataType_t datatype, int root,
    mcclComm_t comm, musaStream_t stream) {
  return mcclBroadcast(buff, buff, count, datatype, root, comm, stream);
}

MCCL_API(mcclResult_t, mcclGather, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root,
    mcclComm* comm, musaStream_t stream);
mcclResult_t mcclGather(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root,
    mcclComm* comm, musaStream_t stream) {
  MTTX3_FUNC_WITH_PARAMS(Gather, McclNvtxParamsGather,
    MTTX3_PAYLOAD(comm ? comm->commHash : 0, count * mcclTypeSize(datatype), root));

  struct mcclInfo info = { mcclFuncGather, "Gather",
    sendbuff, recvbuff, count, datatype, mcclSum, root, comm, stream, /* Args */
    GATHER_CHUNKSTEPS, GATHER_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclReduce, const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, mcclRedOp_t op, int root, mcclComm_t comm, musaStream_t stream);
mcclResult_t mcclReduce(const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, mcclRedOp_t op, int root, mcclComm_t comm, musaStream_t stream) {
  MTTX3_FUNC_WITH_PARAMS(Reduce, McclNvtxParamsReduce,
    MTTX3_PAYLOAD(comm ? comm->commHash : 0, count * mcclTypeSize(datatype), root, op));

  struct mcclInfo info = { mcclFuncReduce, "Reduce",
    sendbuff, recvbuff, count, datatype, op, root, comm, stream, /* Args */
    REDUCE_CHUNKSTEPS, REDUCE_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclReduceScatter, const void* sendbuff, void* recvbuff, size_t recvcount,
    mcclDataType_t datatype, mcclRedOp_t op, mcclComm* comm, musaStream_t stream);
mcclResult_t mcclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount,
    mcclDataType_t datatype, mcclRedOp_t op, mcclComm* comm, musaStream_t stream) {
  MTTX3_FUNC_WITH_PARAMS(ReduceScatter, McclNvtxParamsReduceScatter,
    MTTX3_PAYLOAD(comm ? comm->commHash : 0, recvcount * mcclTypeSize(datatype), op));

  // CE fast-path: bypass enqueue/group machinery.
  // sendbuff must be in a collective-symmetric window; recvbuff is local output.
  if (comm != nullptr &&
      comm->symmetricSupport &&
      comm->nNodes == 1 &&
      comm->config.CTAPolicy == MCCL_CTA_POLICY_ZERO &&
      comm->ceReduceScatterColl.graphExec != nullptr &&
      mcclCeImplemented(mcclFuncReduceScatter, (int)op, datatype)) {
    struct mcclDevrWindow* sendWin = nullptr;
    mcclDevrFindWindow(comm, sendbuff, &sendWin);
    if (sendWin != nullptr && (sendWin->winFlags & MCCL_WIN_COLL_SYMMETRIC)) {
      struct mcclCeCollArgs args = {};
      args.func     = mcclFuncReduceScatter;
      args.nElts    = recvcount;
      args.eltSize  = mcclTypeSize(datatype);
      args.sendBuff = (uint8_t*)sendbuff;
      args.recvBuff = (uint8_t*)recvbuff;
      args.sendWin  = sendWin;
      args.recvWin  = nullptr;
      args.datatype = datatype;
      args.op       = op;
      return mcclCeReduceScatter(comm, &args, stream);
    }
  }

  struct mcclInfo info = { mcclFuncReduceScatter, "ReduceScatter",
    sendbuff, recvbuff, recvcount, datatype, op, 0, comm, stream, /* Args */
    REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclScatter, const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, int root, mcclComm* comm, musaStream_t stream);
mcclResult_t mcclScatter(const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, int root, mcclComm* comm, musaStream_t stream) {
  MTTX3_FUNC_WITH_PARAMS(Scatter, McclNvtxParamsScatter,
    MTTX3_PAYLOAD(comm ? comm->commHash : 0, count * mcclTypeSize(datatype), root));

  struct mcclInfo info = { mcclFuncScatter, "Scatter",
    sendbuff, recvbuff, count, datatype, mcclSum, root, comm, stream, /* Args */
    SCATTER_CHUNKSTEPS, SCATTER_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclSend, const void* sendbuff, size_t count, mcclDataType_t datatype, int peer,
    mcclComm_t comm, musaStream_t stream);
mcclResult_t mcclSend(const void* sendbuff, size_t count, mcclDataType_t datatype, int peer,
    mcclComm_t comm, musaStream_t stream) {
  MTTX3_FUNC_WITH_PARAMS(Send, McclNvtxParamsSendRecv,
    MTTX3_PAYLOAD(comm ? comm->commHash : 0, count * mcclTypeSize(datatype), peer));

  struct mcclInfo info = { mcclFuncSend, "Send",
    NULL, (void*)sendbuff, count, datatype, mcclSum, peer, comm, stream, /* Args */
    1, 1 };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclRecv, void* recvbuff, size_t count, mcclDataType_t datatype, int peer,
    mcclComm_t comm, musaStream_t stream);
mcclResult_t mcclRecv(void* recvbuff, size_t count, mcclDataType_t datatype, int peer,
    mcclComm_t comm, musaStream_t stream) {
  MTTX3_FUNC_WITH_PARAMS(Recv, McclNvtxParamsSendRecv,
    MTTX3_PAYLOAD(comm ? comm->commHash : 0, count * mcclTypeSize(datatype), peer));

  struct mcclInfo info = { mcclFuncRecv, "Recv",
    NULL, recvbuff, count, datatype, mcclSum, peer, comm, stream, /* Args */
    1, 1 };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclPutSignal, const void* localbuff, size_t count, mcclDataType_t datatype,
    int peer, mcclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags,
    mcclComm_t comm, musaStream_t stream);
mcclResult_t mcclPutSignal(const void* localbuff, size_t count, mcclDataType_t datatype,
    int peer, mcclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags,
    mcclComm_t comm, musaStream_t stream) {
  struct mcclInfo info = { mcclFuncPutSignal, "PutSignal",
    localbuff, NULL, count, datatype, mcclSum, peer, comm, stream,
    1, 1, NULL, NULL, NULL, NULL,
    peerWinOffset, peerWin, sigIdx, ctx, flags, 0, NULL };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclSignal, int peer, int sigIdx, int ctx, unsigned int flags,
    mcclComm_t comm, musaStream_t stream);
mcclResult_t mcclSignal(int peer, int sigIdx, int ctx, unsigned int flags,
    mcclComm_t comm, musaStream_t stream) {
  struct mcclInfo info = { mcclFuncSignal, "Signal",
    NULL, NULL, 0, mcclInt8, mcclSum, peer, comm, stream,
    1, 1, NULL, NULL, NULL, NULL,
    0, NULL, sigIdx, ctx, flags, 0, NULL };
  return mcclEnqueueCheck(&info);
}

MCCL_API(mcclResult_t, mcclWaitSignal, int nDesc, mcclWaitSignalDesc_t* signalDescs,
    mcclComm_t comm, musaStream_t stream);
mcclResult_t mcclWaitSignal(int nDesc, mcclWaitSignalDesc_t* signalDescs,
    mcclComm_t comm, musaStream_t stream) {
  struct mcclInfo info = { mcclFuncWaitSignal, "WaitSignal",
    NULL, NULL, 0, mcclInt8, mcclSum, 0, comm, stream,
    1, 1, NULL, NULL, NULL, NULL,
    0, NULL, 0, 0, 0, nDesc, signalDescs };
  return mcclEnqueueCheck(&info);
}
