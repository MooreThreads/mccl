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
#include "mccl_device/impl/gin_barrier__funcs.h"

MCCL_API(mcclResult_t, mcclGinBarrierCreateRequirement, mcclComm_t comm, mcclTeam_t team, int nBarriers, mcclGinBarrierHandle_t* outHandle, mcclDevResourceRequirements_t* outReq);
mcclResult_t mcclGinBarrierCreateRequirement(
    mcclComm_t comm, mcclTeam_t team, int nBarriers,
    mcclGinBarrierHandle_t* outHandle, mcclDevResourceRequirements_t* outReq
  ) {
  memset(outReq, 0, sizeof(*outReq));
  outReq->ginSignalCount = nBarriers * team.nRanks;
  outReq->outGinSignalStart = &outHandle->signal0;
  return mcclSuccess;
}
