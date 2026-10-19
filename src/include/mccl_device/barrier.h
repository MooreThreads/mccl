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

#ifdef __MUSACC__
template <typename Coop>
struct mcclBarrierSession_internal;

template <typename Coop>
struct mcclBarrierSession : mcclBarrierSession_internal<Coop> {
  // Full featured constructor:
  MCCL_DEVICE_INLINE mcclBarrierSession(Coop, mcclTeam innerTeam, mcclTeam outerTeam, mcclGin,
                                        mcclLsaBarrierHandle innerBarHandle, mcclGinBarrierHandle outerBarHandle,
                                        uint32_t index, bool multimem = false, mcclMultimemHandle innerMmHandle = {});
  // Convenience constructors for baked in teams:
  MCCL_DEVICE_INLINE mcclBarrierSession(Coop, mcclTeamTagWorld, mcclGin, uint32_t index, bool multimem = false);
  MCCL_DEVICE_INLINE mcclBarrierSession(Coop, mcclTeamTagLsa, mcclDevComm const&, uint32_t index,
                                        bool multimem = false);
  MCCL_DEVICE_INLINE mcclBarrierSession(Coop, mcclTeamTagRail, mcclGin, uint32_t index);

  mcclBarrierSession(mcclBarrierSession const&) = delete; // Sessions are not copyable

  MCCL_DEVICE_INLINE mcclLsaBarrierSession<Coop>& lsaBarrier();
  MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop>& ginBarrier();

  MCCL_DEVICE_INLINE void sync(Coop, musa::memory_order,
                               mcclGinFenceLevel = mcclGinFenceLevel::Put | mcclGinFenceLevel::Get);
  MCCL_DEVICE_INLINE mcclResult_t sync(Coop, musa::memory_order, mcclGinFenceLevel, uint64_t timeoutCycles);

private:
  // needsProducerFlush is set when this rank takes the auto-flush path and must flush its own puts
  // before the barrier so peers can observe them.
  MCCL_DEVICE_INLINE void selectBarrierAlgo(mcclGinFenceLevel fence, bool* needsLsaBarrier, bool* needsRailGinBarrier,
                                            bool* needsDenseGinBarrier, bool* needsProducerFlush) const;
};

// Free-function hybrid barrier. Wraps session construct + sync + destruct.

template <typename Coop>
MCCL_DEVICE_INLINE void mcclBarrier(Coop, mcclTeamTagWorld, mcclGin, uint32_t index,
                                    musa::memory_order = musa::memory_order_acq_rel,
                                    mcclGinFenceLevel = mcclGinFenceLevel::Put | mcclGinFenceLevel::Get,
                                    bool multimem = false);
template <typename Coop>
MCCL_DEVICE_INLINE void mcclBarrier(Coop, mcclTeamTagRail, mcclGin, uint32_t index,
                                    musa::memory_order = musa::memory_order_acq_rel,
                                    mcclGinFenceLevel = mcclGinFenceLevel::Put | mcclGinFenceLevel::Get);
#endif

#endif // _MCCL_DEVICE_BARRIER_H_
