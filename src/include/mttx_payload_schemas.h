/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

/// Definitions of NVTX payload types and schemas used for the NVTX
/// instrumentation in init.cc and collectives.cc.

#ifndef MTTX_PAYLOAD_SCHEMAS_H_
#define MTTX_PAYLOAD_SCHEMAS_H_


#include "mccl.h"
#include "mttx3/mtToolsExtPayload.h"
#include "mttx3/mtToolsExtPayloadHelper.h"

/**
 * \brief Define a C struct together with the matching schema entries.
 *
 * Does the same as `MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA`, but without creating the
 * schema attributes. (Remove this helper when it is available in the MTTX headers.)
 */
#define MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(struct_id, prefix, entries) \
  _MTTX_PAYLOAD_TYPEDEF_STRUCT(struct_id, _MTTX_PAYLOAD_PASS_THROUGH entries) \
  prefix _MTTX_PAYLOAD_SCHEMA_INIT_ENTRIES(struct_id, _MTTX_PAYLOAD_PASS_THROUGH entries)

// C strings used as MTTX payload entry names.
static constexpr char const* mccl_mttxCommStr = "MCCL communicator ID";
static constexpr char const* mccl_mttxMusaDevStr = "MUSA device";
static constexpr char const* mccl_mttxRankStr = "Rank";
static constexpr char const* mccl_mttxNranksStr = "No. of ranks";
static constexpr char const* mccl_mttxMsgSizeStr = "Message size [bytes]";
static constexpr char const* mccl_mttxReductionOpStrpStr = "Reduction operation";

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsCommInitAll, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, commhash, TYPE_UINT64, mccl_mttxCommStr),
    (int, ndev, TYPE_INT, "No. of devices")
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsCommInitRank, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, newcomm, TYPE_UINT64, mccl_mttxCommStr),
    (int, nranks, TYPE_INT, mccl_mttxNranksStr),
    (int, myrank, TYPE_INT, mccl_mttxRankStr),
    (int, musaDev, TYPE_INT, mccl_mttxMusaDevStr)
  )
)
// The typedef and payload schema for mcclCommInitRank is also used for,
// mcclCommInitRankConfig, mcclCommInitRankScalable, mcclCommDestroy, mcclCommAbort, and mcclCommRevoke.
typedef McclNvtxParamsCommInitRank McclNvtxParamsCommInitRankConfig;
typedef McclNvtxParamsCommInitRank McclNvtxParamsCommInitRankScalable;
typedef McclNvtxParamsCommInitRank McclNvtxParamsCommAbort;
typedef McclNvtxParamsCommInitRank McclNvtxParamsCommDestroy;
typedef McclNvtxParamsCommInitRank McclNvtxParamsCommRevoke;

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsCommSplit, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, newcomm, TYPE_UINT64, mccl_mttxCommStr),
    (uint64_t, parentcomm, TYPE_UINT64, "Parent MCCL communicator ID"),
    (int, nranks, TYPE_INT, mccl_mttxNranksStr),
    (int, myrank, TYPE_INT, mccl_mttxRankStr),
    (int, musaDev, TYPE_INT, mccl_mttxMusaDevStr),
    (int, color, TYPE_INT, "Color"),
    (int, key, TYPE_INT, "Key")
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsCommShrink, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, newcomm, TYPE_UINT64, mccl_mttxCommStr),
    (int, nranks, TYPE_INT, mccl_mttxNranksStr),
    (int, myrank, TYPE_INT, mccl_mttxRankStr),
    (int, musaDev, TYPE_INT, mccl_mttxMusaDevStr),
    (int, num_exclude, TYPE_INT, "num_exclude")
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsCommGrow, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, newcomm, TYPE_UINT64, mccl_mttxCommStr),
    (uint64_t, parentcomm, TYPE_UINT64, "Parent MCCL communicator ID"),
    (int, nranks, TYPE_INT, mccl_mttxNranksStr),
    (int, myrank, TYPE_INT, mccl_mttxRankStr),
    (int, musaDev, TYPE_INT, mccl_mttxMusaDevStr)
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsCommFinalize, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, comm, TYPE_UINT64, mccl_mttxCommStr)
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsAllGather, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, comm, TYPE_UINT64, mccl_mttxCommStr),
    (size_t, bytes, TYPE_SIZE, mccl_mttxMsgSizeStr)
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsAlltoAll, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, comm, TYPE_UINT64, mccl_mttxCommStr),
    (size_t, bytes, TYPE_SIZE, mccl_mttxMsgSizeStr)
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsAllReduce, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, comm, TYPE_UINT64, mccl_mttxCommStr),
    (size_t, bytes, TYPE_SIZE, mccl_mttxMsgSizeStr),
    (mcclRedOp_t, op, MCCL_REDOP, mccl_mttxReductionOpStrpStr)
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsBroadcast, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, comm, TYPE_UINT64, mccl_mttxCommStr),
    (size_t, bytes, TYPE_SIZE, mccl_mttxMsgSizeStr),
    (int, root, TYPE_INT, "Root")
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsGather, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, comm, TYPE_UINT64, mccl_mttxCommStr),
    (size_t, bytes, TYPE_SIZE, mccl_mttxMsgSizeStr),
    (int, root, TYPE_INT, "Root")
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsReduce, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, comm, TYPE_UINT64, mccl_mttxCommStr),
    (size_t, bytes, TYPE_SIZE, mccl_mttxMsgSizeStr),
    (int, root, TYPE_INT, "Root"),
    (mcclRedOp_t, op, MCCL_REDOP, mccl_mttxReductionOpStrpStr)
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsReduceScatter, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, comm, TYPE_UINT64, mccl_mttxCommStr),
    (size_t, bytes, TYPE_SIZE, mccl_mttxMsgSizeStr),
    (mcclRedOp_t, op, MCCL_REDOP, mccl_mttxReductionOpStrpStr)
  )
)

MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsScatter, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, comm, TYPE_UINT64, mccl_mttxCommStr),
    (size_t, bytes, TYPE_SIZE, mccl_mttxMsgSizeStr),
    (int, root, TYPE_INT, "Root")
  )
)

// Used in MCCL APIs `mcclSend` and `mcclRecv`.
MCCL_MTTX_DEFINE_STRUCT_WITH_SCHEMA_ENTRIES(McclNvtxParamsSendRecv, static constexpr,
  MCCL_MTTX_PAYLOAD_ENTRIES(
    (uint64_t, comm, TYPE_UINT64, mccl_mttxCommStr),
    (size_t, bytes, TYPE_SIZE, mccl_mttxMsgSizeStr),
    (int, peer, TYPE_INT, "Peer rank")
  )
)

#endif // end include guard
