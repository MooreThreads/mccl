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
#include "mccl_device/impl/lsa_barrier__funcs.h"

MCCL_API(mcclResult_t, mcclLsaBarrierCreateRequirement, mcclTeam_t team, int nBarriers, mcclLsaBarrierHandle_t* outHandle, mcclDevResourceRequirements_t* outReq);
mcclResult_t mcclLsaBarrierCreateRequirement(
    mcclTeam_t team, int nBarriers, mcclLsaBarrierHandle_t* outHandle,
    mcclDevResourceRequirements_t* outReq
  ) {
  memset(outReq, 0, sizeof(*outReq));
  outHandle->nBarriers = nBarriers;
  outReq->bufferSize = (3*nBarriers + nBarriers*team.nRanks)*sizeof(uint32_t);
  outReq->bufferAlign = alignof(uint32_t);
  outReq->outBufferHandle = &outHandle->bufHandle;
  return mcclSuccess;
}
