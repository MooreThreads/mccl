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

#ifndef _MCCL_DEVICE_BARRIER_H_
#define _MCCL_DEVICE_BARRIER_H_
#include "impl/core__types.h"
#include "impl/lsa_barrier__types.h"
#include "impl/gin_barrier__types.h"

#if MCCL_CHECK_MUSACC
template<typename Coop>
struct mcclBarrierSession_internal;

template<typename Coop>
struct mcclBarrierSession: mcclBarrierSession_internal<Coop> {
  // Full featured constructor:
  MCCL_DEVICE_INLINE mcclBarrierSession(
    Coop, mcclTeam innerTeam, mcclTeam outerTeam, mcclGin,
    mcclLsaBarrierHandle innerBarHandle,
    mcclGinBarrierHandle outerBarHandle,
    uint32_t index,
    bool multimem=false, mcclMultimemHandle innerMmHandle={}
  );
  // Convenience constructors for baked in teams:
  MCCL_DEVICE_INLINE mcclBarrierSession(
    Coop, mcclTeamTagWorld, mcclGin, uint32_t index, bool multimem=false
  );
  MCCL_DEVICE_INLINE mcclBarrierSession(
    Coop, mcclTeamTagLsa, mcclDevComm const&, uint32_t index, bool multimem=false
  );
  MCCL_DEVICE_INLINE mcclBarrierSession(
    Coop, mcclTeamTagRail, mcclGin, uint32_t index
  );

  mcclBarrierSession(mcclBarrierSession const&) = delete; // Sessions are not copyable

  MCCL_DEVICE_INLINE mcclLsaBarrierSession<Coop>& lsaBarrier();
  MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop>& ginBarrier();

  MCCL_DEVICE_INLINE void sync(Coop, musa::memory_order, mcclGinFenceLevel);
  MCCL_DEVICE_INLINE mcclResult_t sync(Coop, musa::memory_order, mcclGinFenceLevel, uint64_t timeout);
};
#endif

#endif // _MCCL_DEVICE_BARRIER_H_
