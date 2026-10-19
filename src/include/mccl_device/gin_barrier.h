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

#ifndef _MCCL_DEVICE_GIN_BARRIER_H_
#define _MCCL_DEVICE_GIN_BARRIER_H_
#include "core.h"
#include "gin.h"

struct mcclGinBarrierHandle;

MCCL_EXTERN_C __host__ mcclResult_t mcclGinBarrierCreateRequirement(mcclComm_t, mcclTeam_t, int nBarriers, mcclGinBarrierHandle_t* outHandle, mcclDevResourceRequirements_t* outReq);

#if MCCL_CHECK_MUSACC
enum class mcclGinFenceLevel {
  Relaxed
};

template<typename Coop>
struct mcclGinBarrierSession_internal;

template<typename Coop>
struct mcclGinBarrierSession: mcclGinBarrierSession_internal<Coop> {
  MCCL_DEVICE_INLINE mcclGinBarrierSession(Coop, mcclGin, mcclTeam, mcclGinBarrierHandle, uint32_t index);
  MCCL_DEVICE_INLINE mcclGinBarrierSession(Coop, mcclGin, mcclTeamTagRail, uint32_t index);
  MCCL_DEVICE_INLINE mcclGinBarrierSession(Coop, mcclGin, mcclTeamTagWorld, uint32_t index);

  MCCL_DEVICE_INLINE ~mcclGinBarrierSession();

  mcclGinBarrierSession(mcclGinBarrierSession const&) = delete; // Sessions are not copyable

  MCCL_DEVICE_INLINE void sync(Coop, musa::memory_order, mcclGinFenceLevel);
  MCCL_DEVICE_INLINE mcclResult_t sync(Coop, musa::memory_order, mcclGinFenceLevel, uint64_t timeout);
};
#endif

#endif // _MCCL_DEVICE_GIN_BARRIER_H_
