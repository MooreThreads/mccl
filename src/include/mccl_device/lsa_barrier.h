/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _MCCL_DEVICE_MEM_BARRIER_H_
#define _MCCL_DEVICE_MEM_BARRIER_H_
#include "impl/core__types.h"

struct mcclLsaBarrierHandle;

#ifdef __MUSACC__
template <typename Coop>
struct mcclLsaBarrierSession_internal;

template <typename Coop>
struct mcclLsaBarrierSession : mcclLsaBarrierSession_internal<Coop> {
  MCCL_DEVICE_INLINE mcclLsaBarrierSession(Coop, mcclDevComm const&, mcclTeam, mcclLsaBarrierHandle, uint32_t index,
                                           bool multimem = false, mcclMultimemHandle mmHandle = {});

  MCCL_DEVICE_INLINE mcclLsaBarrierSession(Coop, mcclDevComm const&, mcclTeamTagLsa, uint32_t index,
                                           bool multimem = false);

  MCCL_DEVICE_INLINE ~mcclLsaBarrierSession();

  mcclLsaBarrierSession(mcclLsaBarrierSession const&) = delete; // Sessions are not copyable

  MCCL_DEVICE_INLINE void arrive(Coop, musa::memory_order);
  MCCL_DEVICE_INLINE void wait(Coop, musa::memory_order);
  MCCL_DEVICE_INLINE void sync(Coop, musa::memory_order);
  MCCL_DEVICE_INLINE mcclResult_t wait(Coop, musa::memory_order, uint64_t timeoutCycles);
  MCCL_DEVICE_INLINE mcclResult_t sync(Coop, musa::memory_order, uint64_t timeoutCycles);
};
#endif

#endif // _MCCL_DEVICE_MEM_BARRIER_H_
