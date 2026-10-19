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

#include "core.h"
#include "bitops.h"
#include "../device/symmetric/gin_scratch__funcs.h"
#include <algorithm>
#include <cstring>

MCCL_API(mcclResult_t, mcclGinOutboxCreateRequirement,
  int nBlocks, int size_log2,
  mcclGinOutboxHandle* outHandle, mcclDevResourceRequirements* outReq
);

mcclResult_t mcclGinOutboxCreateRequirement(
    int nBlocks, int size_log2,
    mcclGinOutboxHandle* outHandle, mcclDevResourceRequirements* outReq
  ) {
  memset(outReq, 0, sizeof(*outReq));
  size_log2 = std::max<int>(size_log2, /*log2(128)=*/7);
  outHandle->size_log2 = size_log2;
  outReq->bufferSize = nBlocks*(sizeof(mcclGinOutboxState) + alignUp(1<<size_log2, alignof(mcclGinOutboxState)));
  outReq->bufferAlign = 128;
  outReq->outBufferHandle = &outHandle->bufHandle;
  outReq->ginCounterCount = nBlocks << mcclGinScratchMaxBufs_log2;
  outReq->outGinCounterStart = &outHandle->counter0;
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclGinInboxA2ACreateRequirement,
  mcclTeam peers, int nBlocks, int size_log2,
  mcclGinInboxA2AHandle* outHandle, mcclDevResourceRequirements* outReq
);

mcclResult_t mcclGinInboxA2ACreateRequirement(
    mcclTeam peers, int nBlocks, int size_log2,
    mcclGinInboxA2AHandle* outHandle, mcclDevResourceRequirements* outReq
  ) {
  int nPeers = peers.nRanks - 1;
  memset(outReq, 0, sizeof(*outReq));
  outHandle->size_log2 = size_log2;
  outHandle->nPeers_rcp32 = idivRcp32(nPeers);
  outReq->bufferSize = nBlocks*(sizeof(mcclGinInboxA2AState) + alignUp(1<<size_log2, alignof(mcclGinInboxA2AState)));
  outReq->bufferAlign = 128;
  outReq->outBufferHandle = &outHandle->bufHandle;
  outReq->ginSignalCount = nBlocks*4*(nPeers + (1<<mcclGinScratchMaxBufs_log2));
  outReq->outGinSignalStart = &outHandle->signals;
  return mcclSuccess;
}
