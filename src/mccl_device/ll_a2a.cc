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
#include "mccl_device/host.h"
#include "mccl_device/impl/ll_a2a__funcs.h"

MCCL_API(int, mcclLLA2ACalcSlots, int maxElts, int maxEltSize);
int mcclLLA2ACalcSlots(int maxElts, int maxEltSize) {
  return maxElts*divUp(maxEltSize, 8);
}

MCCL_API(mcclResult_t, mcclLLA2ACreateRequirement, int nBlocks, int nSlots, mcclLLA2AHandle_t* outHandle, mcclDevResourceRequirements_t* outReq);
mcclResult_t mcclLLA2ACreateRequirement(
    int nBlocks, int nSlots, mcclLLA2AHandle_t* outHandle,
    mcclDevResourceRequirements_t* outReq
  ) {
  outHandle->nSlots = nSlots;
  memset(outReq, 0, sizeof(*outReq));
  outReq->bufferSize = nBlocks*(1 + 2*nSlots)*16;
  outReq->bufferAlign = 16;
  outReq->outBufferHandle = &outHandle->bufHandle;
  return mcclSuccess;
}
