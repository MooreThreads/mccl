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

#ifndef _MCCL_DEVICE_GIN_SESSION__FUNCS_H_
#define _MCCL_DEVICE_GIN_SESSION__FUNCS_H_
#include "gin__types.h"
#include "ptr__types.h"
#ifdef __MUSACC__
#include "mccl_device/gin/gin_device_api.h"
#include <type_traits>
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE int mcclGinTeamRankToGinRank(mcclDevComm const& comm, mcclTeam team, int teamRank) {
  int worldRank = mcclTeamRankToWorld(comm, team, teamRank);
  return comm.ginIsRailed ? worldRank/comm.lsaSize : worldRank;
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
MCCL_DEVICE_INLINE mcclGin_BackendMask<beMask>::mcclGin_BackendMask(
    mcclDevComm const& comm, int contextIndex, mcclGinResourceSharingMode):
  comm(comm) {
  this->nContexts = comm.ginContextCount;

  static_assert(MCCL_GIN_MAX_CONTEXTS == 4, "Required for following modulo hack to work.");
  // NCCL 2.30 separates connection id from logical context id. MCCL's current
  // GIN v11 plugin ABI exposes one device handle per connection, so multiple
  // logical contexts share handles but get distinct signal-shadow slices.
  uint32_t nConnections = comm.ginConnectionCount;
  this->connectionId = nConnections == 3
    ? uint32_t(contextIndex)%3 // 3 is only non power of 2
    : contextIndex & (nConnections-1); // powers of 2
  this->contextId = nConnections == 3
    ? uint32_t(contextIndex)/3
    : contextIndex >> (nConnections == 4 ? 2 : nConnections-1);

  this->_ginBackend = comm.ginNetDeviceTypes[this->connectionId];
  this->_ginHandle = comm.ginHandles[this->connectionId];
  this->_signalShadows = comm.ginSignalShadows + contextIndex*comm.ginSignalCount;
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
MCCL_DEVICE_INLINE mcclGinCtx_M<beMask> mcclGin_BackendMask<beMask>::_makeCtx() const {
  mcclGinCtx_M<beMask> ans;
  ans.backend = (mcclNetDeviceType)_ginBackend;
  if (comm.ginIsRailed) {
    mcclTeam teamRail = mcclTeamRail(comm);
    ans.rank = teamRail.rank;
    ans.nRanks = teamRail.nRanks;
  } else {
    ans.rank = comm.rank;
    ans.nRanks = comm.nRanks;
  }
  ans.handle = _ginHandle;
  return ans;
}
#endif

////////////////////////////////////////////////////////////////////////////////
// mcclGin descriptor helpers:

#ifdef __MUSACC__
template<typename Descriptor>
MCCL_DEVICE_INLINE constexpr bool mcclGin_isDescriptor(Descriptor) { return false; }
template<typename Descriptor>
MCCL_DEVICE_INLINE constexpr mcclGinDescriptorSmem* mcclGin_getDescriptor(Descriptor) { return nullptr; }

MCCL_DEVICE_INLINE constexpr bool mcclGin_isDescriptor(mcclGin_DescriptorSmem) { return true; }
MCCL_DEVICE_INLINE constexpr mcclGinDescriptorSmem* mcclGin_getDescriptor(mcclGin_DescriptorSmem arg) { return arg.descriptor; }
#endif

////////////////////////////////////////////////////////////////////////////////
// mcclGin signal helpers:

#ifdef __MUSACC__
template<typename RemoteAction>
MCCL_DEVICE_INLINE constexpr bool mcclGin_isSignal(RemoteAction) { return false; }
template<unsigned beMask, typename RemoteAction>
MCCL_DEVICE_INLINE constexpr mcclGinSignal_t mcclGin_getSignalId(mcclGin_BackendMask<beMask> const&, RemoteAction) { return -1u; }
template<typename RemoteAction>
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(RemoteAction) { return (mcclGinSignalOp_t)0; }
template<typename RemoteAction>
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(RemoteAction) { return 0; }
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE constexpr bool mcclGin_isSignal(mcclGin_SignalInc) { return true; }
template<unsigned beMask>
MCCL_DEVICE_INLINE constexpr mcclGinSignal_t mcclGin_getSignalId(
    mcclGin_BackendMask<beMask> const& net, mcclGin_SignalInc arg
  ) {
  return net.comm.ginSignalBase + arg.signal;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_SignalInc arg) {
  return mcclGinSignalInc;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_SignalInc) { return 1; }
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE constexpr bool mcclGin_isSignal(mcclGin_SignalAdd) { return true; }
template<unsigned beMask>
MCCL_DEVICE_INLINE constexpr mcclGinSignal_t mcclGin_getSignalId(
    mcclGin_BackendMask<beMask> const& net, mcclGin_SignalAdd arg
  ) {
  return net.comm.ginSignalBase + arg.signal;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_SignalAdd arg) {
  return mcclGinSignalAdd;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_SignalAdd arg) { return arg.value; }
#endif

////////////////////////////////////////////////////////////////////////////////
// mcclGin counter helpers:

#ifdef __MUSACC__
template<typename LocalAction>
MCCL_DEVICE_INLINE constexpr bool mcclGin_isCounter(LocalAction) { return false; }
template<unsigned beMask, typename LocalAction>
MCCL_DEVICE_INLINE constexpr mcclGinSignal_t mcclGin_getCounterId(mcclGin_BackendMask<beMask> const&, LocalAction) { return -1u; }
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE constexpr bool mcclGin_isCounter(mcclGin_CounterInc) { return true; }
template<unsigned beMask>
MCCL_DEVICE_INLINE constexpr mcclGinSignal_t mcclGin_getCounterId(mcclGin_BackendMask<beMask> const& net, mcclGin_CounterInc arg) { return net.comm.ginCounterBase + arg.counter; }
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<typename Coop>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::flushAsync(
    mcclTeam team, uint32_t peer, mcclGinRequest_t* outRequest, Coop coop
  ) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCall<mcclGinApi_FlushAsync>(this->_makeCtx(),
      mcclGinTeamRankToGinRank(this->comm, team, peer), outRequest);
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::wait(
    mcclGinRequest_t& request, Coop coop, DescriptorSmem descriptor, musa::memory_order ord
  ) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCall<mcclGinApi_Wait>(this->_makeCtx(), request,
      mcclGin_isDescriptor(descriptor), mcclGin_getDescriptor(descriptor), ord);
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::get(
    mcclTeam team, int peer,
    mcclWindow_t dstWin, size_t dstOffset,
    mcclWindow_t srcWin, size_t srcOffset, size_t bytes,
    Coop coop,
    DescriptorSmem descriptor,
    musa::thread_scope alreadyAcquired,
    musa::thread_scope expected_scope
  ) const {
  using mccl::utility::loadConst;
  mcclGinCtx_M<beMask> ctx = this->_makeCtx();
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCall<mcclGinApi_Get>(ctx,
      mcclCoopThread(), mcclGinTeamRankToGinRank(this->comm, team, peer),
      loadConst(&dstWin->ginWins[this->contextId]),
      4096*size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset,
      loadConst(&srcWin->ginWins[this->contextId]),
      4096*size_t(loadConst(&srcWin->ginOffset4K)) + srcOffset, bytes,
      mcclGin_isDescriptor(descriptor),
      mcclGin_getDescriptor(descriptor),
      expected_scope,
      alreadyAcquired
    );
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<typename T, typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::get(
    mcclTeam team, int peer,
    mcclSymPtr<T> dstElts, mcclSymPtr<T> srcElts, size_t nElts,
    Coop coop,
    DescriptorSmem descriptor,
    musa::thread_scope alreadyAcquired,
    musa::thread_scope expected_scope
  ) const {
  this->get(
    team, peer, dstElts.window, dstElts.offset, srcElts.window, srcElts.offset, nElts*sizeof(T),
    coop, descriptor, alreadyAcquired, expected_scope
  );
}
#endif

////////////////////////////////////////////////////////////////////////////////

#ifdef __MUSACC__
template<unsigned beMask>
template<
  typename RemoteAction, // one of mcclGin_{None|SignalInc}
  typename LocalAction, // one of mcclGin_{None|CounterInc}
  typename Coop,
  typename DescriptorSmem,
  typename SegmentType
>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::put(
    mcclTeam team, int peer,
    mcclWindow_t dstWin, size_t dstOffset,
    mcclWindow_t srcWin, size_t srcOffset, size_t bytes,
    RemoteAction remoteAction, LocalAction localAction,
    Coop coop,
    DescriptorSmem descriptor,
    musa::thread_scope requiredRelease,  musa::thread_scope givenRelease,
    SegmentType segmentType
  ) const {
  using mccl::utility::loadConst;
  mcclGinCtx_M<beMask> ctx = this->_makeCtx();
  coop.sync();
  if (coop.thread_rank() == 0) {
    if constexpr (std::is_same<SegmentType, mcclGin_SegmentDevice>::value) {
      mcclGinCall<mcclGinApi_Put>(ctx,
        mcclCoopThread(), mcclGinTeamRankToGinRank(this->comm, team, peer), /*hasWins=*/true,
        loadConst(&dstWin->ginWins[this->connectionId]),
        4096*size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset,
        loadConst(&srcWin->ginWins[this->connectionId]),
        4096*size_t(loadConst(&srcWin->ginOffset4K)) + srcOffset, bytes,
        mcclGin_isSignal(remoteAction),
        mcclGin_getSignalId(*this, remoteAction),
        mcclGin_getSignalOp(remoteAction),
        mcclGin_getSignalOpArg(remoteAction),
        mcclGin_isCounter(localAction),
        mcclGin_getCounterId(*this, localAction),
        mcclGin_isDescriptor(descriptor),
        mcclGin_getDescriptor(descriptor),
        mcclCoopMayHaveMultipleLeadersPerWarp<Coop>{},
        requiredRelease,
        givenRelease
      );
    } else {
      // TODO: Split mixed/HOST_NUMA puts by segment and signal only on the final chunk.
      static_assert(std::is_same<SegmentType, mcclGin_SegmentDevice>::value,
                    "mcclGin mixed/HOST_NUMA segment puts are not supported yet");
    }
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<
  typename T,
  typename RemoteAction, // one of mcclGin_{None|SignalInc}
  typename LocalAction, // one of mcclGin_{None|CounterInc}
  typename Coop,
  typename DescriptorSmem,
  typename SegmentType
>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::put(
    mcclTeam team, int peer,
    mcclSymPtr<T> dstElts, mcclSymPtr<T> srcElts, size_t nElts,
    RemoteAction remoteAction, LocalAction localAction,
    Coop coop,
    DescriptorSmem descriptor,
    musa::thread_scope requiredRelease,
    musa::thread_scope givenRelease,
    SegmentType segmentType
  ) const {
  this->put(
    team, peer, dstElts.window, dstElts.offset, srcElts.window, srcElts.offset, nElts*sizeof(T),
    remoteAction, localAction, coop, descriptor, requiredRelease, givenRelease, segmentType
  );
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<
  typename T,
  typename RemoteAction, // one of mcclGin_{None|SignalInc}
  typename Coop,
  typename DescriptorSmem
>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::putValue(
    mcclTeam team, int peer,
    mcclWindow_t dstWin, size_t dstOffset, T value,
    RemoteAction remoteAction,
    Coop coop,
    DescriptorSmem descriptor,
    musa::thread_scope requiredRelease,
    musa::thread_scope givenRelease
  ) const {
  static_assert(sizeof(T) <= 8, "Required: sizeof(T) <= 8");
  // TODO: Add SegmentType-aware putValue dispatch for mixed/HOST_NUMA windows.
  using mccl::utility::loadConst;
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCall<mcclGinApi_PutValue>(this->_makeCtx(),
      mcclCoopThread(), mcclGinTeamRankToGinRank(this->comm, team, peer),
      loadConst(&dstWin->ginWins[this->connectionId]),
      4096*size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset,
      value,
      mcclGin_isSignal(remoteAction),
      mcclGin_getSignalId(*this, remoteAction),
      mcclGin_getSignalOp(remoteAction),
      mcclGin_getSignalOpArg(remoteAction),
      mcclGin_isDescriptor(descriptor),
      mcclGin_getDescriptor(descriptor),
      mcclCoopMayHaveMultipleLeadersPerWarp<Coop>{},
      requiredRelease, givenRelease
    );
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<
  typename T,
  typename RemoteAction, // one of mcclGin_{None|SignalInc}
  typename Coop,
  typename DescriptorSmem
>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::putValue(
    mcclTeam team, int peer,
    mcclSymPtr<T> dst, T value,
    RemoteAction remoteAction,
    Coop coop,
    DescriptorSmem descriptor,
    musa::thread_scope requiredRelease,
    musa::thread_scope givenRelease
  ) const {
  this->putValue(
    team, peer, dst.window, dst.offset, value, remoteAction, coop, descriptor, requiredRelease, givenRelease
  );
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<typename RemoteAction, typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::signal(
    mcclTeam team, int peer, RemoteAction action, Coop coop, DescriptorSmem descriptor,
    musa::thread_scope requiredRelease,
    musa::thread_scope givenRelease
  ) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCall<mcclGinApi_Put>(this->_makeCtx(),
      mcclCoopThread(), mcclGinTeamRankToGinRank(this->comm, team, peer),
      /*hasWins=*/false, nullptr, 0, nullptr, 0, 0,
      mcclGin_isSignal(action),
      mcclGin_getSignalId(*this, action),
      mcclGin_getSignalOp(action),
      mcclGin_getSignalOpArg(action),
      /*hasCounter=*/false, 0,
      mcclGin_isDescriptor(descriptor),
      mcclGin_getDescriptor(descriptor),
      mcclCoopMayHaveMultipleLeadersPerWarp<Coop>{},
      requiredRelease, givenRelease
    );
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<typename Coop>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::flush(Coop coop, musa::memory_order ord) const {
  coop.sync();
  mcclGinCall<mcclGinApi_Flush>(this->_makeCtx(), coop, ord);
  coop.sync();
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<typename Coop>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::waitCounter(
    Coop coop, mcclGinCounter_t counter, uint64_t least, int bits, musa::memory_order ord
  ) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    uint64_t* ptr = mcclGinCall<mcclGinApi_GetCounterPtr>(this->_makeCtx(), this->comm.ginCounterBase + counter);
    uint64_t got;
    #pragma unroll 1
    do got = musa::atomic_ref<uint64_t>{*ptr}.load(ord);
    while (!mccl::utility::rollingLessEq(least, got));
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
MCCL_DEVICE_INLINE uint64_t mcclGin_BackendMask<beMask>::readCounter(mcclGinCounter_t counter, int bits, musa::memory_order ord) const {
  uint64_t* ptr = mcclGinCall<mcclGinApi_GetCounterPtr>(this->_makeCtx(), this->comm.ginCounterBase + counter);
  uint64_t mask = uint64_t(-1)>>(64-bits);
  return mask & musa::atomic_ref<uint64_t>{*ptr}.load(ord);
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
MCCL_DEVICE_INLINE uint64_t* mcclGin_BackendMask<beMask>::getSignalShadowPtr(mcclGinSignal_t signal) const {
  return &this->_signalShadows[signal];
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::increaseSignalShadow(mcclGinSignal_t signal, uint64_t delta) const {
  asm volatile(".mtx\n"
               "red2.cta.global.add none, [%0], %1.u64;"
               :
               : "R"(this->_signalShadows + signal), "R"(delta)
               : "memory");
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
MCCL_DEVICE_INLINE uint64_t mcclGin_BackendMask<beMask>::readSignal(mcclGinSignal_t signal, int bits, musa::memory_order ord) const {
  uint64_t* ptr = mcclGinCall<mcclGinApi_GetSignalPtr>(this->_makeCtx(), this->comm.ginSignalBase + signal);
  uint64_t mask = uint64_t(-1)>>(64-bits);
  return mask & musa::atomic_ref<uint64_t>{*ptr}.load(ord);
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<typename Coop>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::waitSignal(Coop coop, mcclGinSignal_t signal, uint64_t least, int bits, musa::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    uint64_t* ptr = mcclGinCall<mcclGinApi_GetSignalPtr>(this->_makeCtx(), this->comm.ginSignalBase + signal);
    uint64_t got;
    #pragma unroll 1
    do got = musa::atomic_ref<uint64_t>{*ptr}.load(ord);
    while (!mccl::utility::rollingLessEq(least, got, bits));
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<typename Coop>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::waitSignalMeetShadow(Coop coop, mcclGinSignal_t signal, int bits, musa::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    uint64_t* ptr = mcclGinCall<mcclGinApi_GetSignalPtr>(this->_makeCtx(), this->comm.ginSignalBase + signal);
    uint64_t least = this->_signalShadows[signal];
    uint64_t got;
    #pragma unroll 1
    do got = musa::atomic_ref<uint64_t>{*ptr}.load(ord);
    while (!mccl::utility::rollingLessEq(least, got, bits));
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
template<typename Coop, typename Uint>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::waitSignalFollowShadow(Coop coop, mcclGinSignal_t signal, Uint leastDelta, Uint* before, Uint* delta, int bits, musa::memory_order ord) const {
  coop.sync();
  uint64_t before64 = this->_signalShadows[signal];
  uint64_t after64;
  if (coop.thread_rank() == 0) {
    uint64_t* ptr = mcclGinCall<mcclGinApi_GetSignalPtr>(this->_makeCtx(), this->comm.ginSignalBase + signal);
    #pragma unroll 1
    do after64 = musa::atomic_ref<uint64_t>{*ptr}.load(ord);
    while (!mccl::utility::rollingLessEq(before64 + leastDelta, after64, bits));
  }
  if (mcclCoopWithinWarp(coop) && bits <= 32) { // do a single __shfl_sync instead of 2
    uint32_t mask = uint32_t(-1)>>(32-bits);
    after64 = mcclCoopBcast(coop, (uint32_t)after64, 0, /*entrySync=*/false);
    *before = (Uint)(mask & before64);
    *delta = (Uint)(mask & (after64 - before64));
  } else {
    uint64_t mask = uint64_t(-1)>>(64-bits);
    after64 = mcclCoopBcast(coop, after64, 0, /*entrySync=*/false);
    *before = (Uint)(mask & before64);
    *delta = (Uint)(mask & (after64 - before64));
  }
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::resetCounter(mcclGinCounter_t counter) const {
  mcclGinCall<mcclGinApi_ResetCounter>(this->_makeCtx(), this->comm.ginCounterBase + counter);
}
#endif

#ifdef __MUSACC__
template<unsigned beMask>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask>::resetSignal(mcclGinSignal_t signal) const {
  mcclGinCall<mcclGinApi_ResetSignal>(this->_makeCtx(), this->comm.ginSignalBase + signal);
  this->_signalShadows[signal] = 0;
}
#endif

#endif // _MCCL_DEVICE_GIN_SESSION__FUNCS_H_
