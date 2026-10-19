/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _MCCL_DEVICE_GIN_BARRIER_H_
#define _MCCL_DEVICE_GIN_BARRIER_H_
#include "core.h"
#if defined(MCCL_OS_WINDOWS)
#include "gin_win_stub.h"
#else
#include "gin.h"
#endif

struct mcclGinBarrierHandle;

#ifdef __MUSACC__
// Bit-flag enum: Put and Get (and any future flags) are independent bits that compose via
// bitwise OR.
enum mcclGinFenceLevel : uint32_t {
  None = 0,        // Pure synchronization. No drain.
  Put = 1u << 0,  // After the barrier returns, puts issued by other team members
                      // targeting the calling rank prior to the barrier are visible in
                      // the calling rank's memory.
  Get = 1u << 1,  // After the barrier returns, gets issued by the calling rank prior
                      // to the barrier have landed in the calling rank's local memory.
  Relaxed = None,     // Deprecated alias for None; kept for source-level backward compatibility.
};

// Composition operators so callers can write `mcclGinFenceLevel::Put | mcclGinFenceLevel::Get`.
MCCL_HOST_DEVICE_INLINE constexpr mcclGinFenceLevel operator|(mcclGinFenceLevel a, mcclGinFenceLevel b) {
  return static_cast<mcclGinFenceLevel>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
MCCL_HOST_DEVICE_INLINE constexpr mcclGinFenceLevel operator&(mcclGinFenceLevel a, mcclGinFenceLevel b) {
  return static_cast<mcclGinFenceLevel>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

// Pass `mcclGinAllContexts(comm)` to a barrier in place of an `mcclGin` to expand the fence
// across every GIN context on the comm.
struct mcclGinAllContexts {
  mcclDevComm const& comm;
  MCCL_HOST_DEVICE_INLINE constexpr mcclGinAllContexts(mcclDevComm const& comm_) : comm(comm_) {}
};

template <typename Coop, typename Gin>
struct mcclGinBarrierSession_internal;

template <typename Coop, typename Gin = mcclGin>
struct mcclGinBarrierSession : mcclGinBarrierSession_internal<Coop, Gin> {
  // Bind the barrier's fence to a single GIN context.
  MCCL_DEVICE_INLINE mcclGinBarrierSession(Coop, Gin, mcclTeam, mcclGinBarrierHandle, uint32_t index);
  MCCL_DEVICE_INLINE mcclGinBarrierSession(Coop, Gin, mcclTeamTagRail, uint32_t index);
  MCCL_DEVICE_INLINE mcclGinBarrierSession(Coop, Gin, mcclTeamTagWorld, uint32_t index);

  // Bind the barrier's fence to every GIN context on the comm.
  MCCL_DEVICE_INLINE mcclGinBarrierSession(Coop, mcclGinAllContexts, mcclTeam, mcclGinBarrierHandle, uint32_t index);
  MCCL_DEVICE_INLINE mcclGinBarrierSession(Coop, mcclGinAllContexts, mcclTeamTagRail, uint32_t index);
  MCCL_DEVICE_INLINE mcclGinBarrierSession(Coop, mcclGinAllContexts, mcclTeamTagWorld, uint32_t index);

  MCCL_DEVICE_INLINE ~mcclGinBarrierSession();

  mcclGinBarrierSession(mcclGinBarrierSession const&) = delete; // Sessions are not copyable

  MCCL_DEVICE_INLINE void sync(Coop, musa::memory_order,
                               mcclGinFenceLevel = mcclGinFenceLevel::Put | mcclGinFenceLevel::Get);
  MCCL_DEVICE_INLINE mcclResult_t sync(Coop, musa::memory_order, mcclGinFenceLevel, uint64_t timeoutCycles);
};

// Free-function GIN barrier. Wraps session construct + sync + destruct so callers don't need
// to manage a session object for one-shot barriers.
//
// `gin_or_allCtx` is either an `mcclGin` (single context for both signal and fence) or
// `mcclGinAllContexts(comm)` (signal on context 0; fence iterates every context on the comm).

template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop, mcclGin, mcclTeam, mcclGinBarrierHandle, uint32_t index,
                                       musa::memory_order = musa::memory_order_acq_rel,
                                       mcclGinFenceLevel = mcclGinFenceLevel::Put | mcclGinFenceLevel::Get);
template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop, mcclGin, mcclTeamTagRail, uint32_t index,
                                       musa::memory_order = musa::memory_order_acq_rel,
                                       mcclGinFenceLevel = mcclGinFenceLevel::Put | mcclGinFenceLevel::Get);
template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop, mcclGin, mcclTeamTagWorld, uint32_t index,
                                       musa::memory_order = musa::memory_order_acq_rel,
                                       mcclGinFenceLevel = mcclGinFenceLevel::Put | mcclGinFenceLevel::Get);

template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop, mcclGinAllContexts, mcclTeam, mcclGinBarrierHandle, uint32_t index,
                                       musa::memory_order = musa::memory_order_acq_rel,
                                       mcclGinFenceLevel = mcclGinFenceLevel::Put | mcclGinFenceLevel::Get);
template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop, mcclGinAllContexts, mcclTeamTagRail, uint32_t index,
                                       musa::memory_order = musa::memory_order_acq_rel,
                                       mcclGinFenceLevel = mcclGinFenceLevel::Put | mcclGinFenceLevel::Get);
template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop, mcclGinAllContexts, mcclTeamTagWorld, uint32_t index,
                                       musa::memory_order = musa::memory_order_acq_rel,
                                       mcclGinFenceLevel = mcclGinFenceLevel::Put | mcclGinFenceLevel::Get);
#endif

#endif // _MCCL_DEVICE_GIN_BARRIER_H_
