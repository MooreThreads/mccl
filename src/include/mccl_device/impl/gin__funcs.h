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
#include "mccl_device/gin/gin_device_api_232.h"
#include <new>

namespace mccl {
namespace gin {
namespace internal {
MCCL_DEVICE_INLINE size_t windowOffsetToGinOffset(mcclWindow_t window, size_t offset) {
  using mccl::utility::loadConst;
  return 4096 * size_t(loadConst(&window->ginOffset4K)) + offset;
}

MCCL_DEVICE_INLINE mcclGinWindow_t getGinWindow(mcclWindow_t win, int backendIndex, int connectionId) {
  using mccl::utility::loadConst;
  if (backendIndex == 0) {
    return loadConst(&win->ginWins[connectionId]);
  }
  size_t idx = (size_t)backendIndex * loadConst(&win->numSegments);
  return loadConst(&win->ginMultiSegmentWins[idx].ginWins[connectionId]);
}

MCCL_DEVICE_INLINE mcclGinWindow_t getSegmentGinWindow(
  mcclWindow_t win, int seg, struct mcclSegmentWindow const& segWin, int backendIndex, int connectionId) {
  using mccl::utility::loadConst;
  if (backendIndex == 0) {
    return loadConst(&segWin.ginWins[connectionId]);
  }
  size_t idx = (size_t)backendIndex * loadConst(&win->numSegments) + seg;
  return loadConst(&win->ginMultiSegmentWins[idx].ginWins[connectionId]);
}

MCCL_DEVICE_INLINE int teamRankToGinRank(mcclDevComm const& comm, mcclTeam team, int teamRank) {
  int worldRank = mcclTeamRankToWorld(comm, team, teamRank);
  if (comm.ginConnectionStride == 1) {
    return worldRank;
  }
  return mccl::utility::idivFast32(worldRank, comm.ginConnectionStride, comm.ginConnectionStride_rcp32);
}

// Multi-segment put/get helpers
MCCL_DEVICE_INLINE void findSegmentFromWindow(mcclWindow_t win, size_t offset, int* outSeg, size_t* outSegOffset) {
  *outSeg = -1;
  *outSegOffset = 0;
  const size_t baseOffset = 4096 * size_t(win->ginOffset4K);
  if (offset > SIZE_MAX - baseOffset) return;
  offset += baseOffset;
  size_t cumulative = 0;
  if (win->ginMultiSegmentWins == nullptr) return;
  for (int i = 0; i < win->numSegments; i++) {
    struct mcclSegmentWindow const& w = win->ginMultiSegmentWins[i];
    if (cumulative + w.segmentSize > offset) {
      *outSeg = i;
      *outSegOffset = offset - cumulative;
      return;
    }
    cumulative += w.segmentSize;
  }
}

// Scalar writes and VA atomics must fit wholly inside one registered segment.
MCCL_DEVICE_INLINE mcclGinWindow_t resolveScalar(
    mcclWindow_t win, int backendIndex, int connectionId, size_t offset, size_t bytes, size_t* ginOffset) {
  if (win->ginMultiSegmentWins != nullptr && win->numSegments > 0) {
    int seg;
    findSegmentFromWindow(win, offset, &seg, ginOffset);
    if (seg < 0) return nullptr;
    const auto& segment = win->ginMultiSegmentWins[seg];
    if (bytes > segment.segmentSize - *ginOffset) return nullptr;
    return getSegmentGinWindow(win, seg, segment, backendIndex, connectionId);
  }
  *ginOffset = windowOffsetToGinOffset(win, offset);
  return getGinWindow(win, backendIndex, connectionId);
}

MCCL_DEVICE_INLINE size_t getSegmentChunkSize(size_t srcRemaining, size_t dstRemaining, size_t remaining) {
  size_t chunk = srcRemaining;
  if (dstRemaining < chunk) chunk = dstRemaining;
  if (remaining < chunk) chunk = remaining;
  return chunk;
}

MCCL_DEVICE_INLINE void advanceSegmentCursor(int* seg, size_t* segOffset, size_t chunkSize, size_t segmentSize) {
  *segOffset += chunkSize;
  if (*segOffset >= segmentSize) {
    (*seg)++;
    *segOffset = 0;
  }
}

// NIC-updated signals require system-scope acquire observations.
MCCL_DEVICE_INLINE uint64_t loadSignalSystem(uint64_t* ptr, musa::memory_order ord) {
  return musa::atomic_ref<uint64_t, musa::thread_scope_system>{*ptr}.load(ord);
}

template <bool EnableTimeout>
MCCL_DEVICE_INLINE mcclResult_t waitRollingLessEq(mcclGinOffsetPtr ref, uint64_t least, int bits,
                                                  musa::memory_order ord, uint32_t* abortFlag, uint64_t timeoutCycles) {
  using mccl::utility::testAbort;
  if (ref.ptr == nullptr) return mcclInvalidArgument;
  uint32_t steps = 0;
  uint64_t startCycle;
  if MCCL_IF_CONSTEXPR (EnableTimeout) {
    startCycle = clock64();
  }
  least += ref.offset;
  #pragma unroll 1
  while (true) {
    uint64_t got = loadSignalSystem(ref.ptr, ord);
    if (mccl::utility::rollingLessEq(least, got, bits)) return mcclSuccess;
    if MCCL_IF_CONSTEXPR (EnableTimeout) {
      if (clock64() - startCycle >= timeoutCycles) return mcclTimeout;
    }
    if (testAbort(abortFlag, steps)) return mcclSuccess;
  }
}

} // namespace internal
} // namespace gin
} // namespace mccl
#endif // __MUSACC__

#ifdef __MUSACC__
// Common initialization helper for GIN backend
template <typename GinType>
MCCL_DEVICE_INLINE void mcclGinInitCommon(GinType* gin, mcclDevComm const& comm, int contextIndex) {
  gin->nConnections = comm.ginConnectionCount;
  if (comm.ginConnectionCount == 0) {
    gin->connectionId = gin->contextId = gin->_ginBackend = 0;
    gin->_ginHandle = nullptr;
    gin->_signalShadows = nullptr;
    return;
  }

  static_assert(MCCL_GIN_MAX_CONNECTIONS == 4, "Required for following modulo hack to work.");
  // this->connectionId = contextIndex % comm.ginConnectionCount;
  gin->connectionId = comm.ginConnectionCount == 3 ? uint32_t(contextIndex) % 3 // 3 is only non power of 2
                                                     :
                                                     contextIndex & (comm.ginConnectionCount - 1); // powers of 2
  // gin->contextId = contextIndex / comm.ginConnectionCount;
  gin->contextId = comm.ginConnectionCount == 3 ?
                     uint32_t(contextIndex) / 3 // 3 is only non power of 2
                     :
                     contextIndex >> (comm.ginConnectionCount == 4 ? 2 : comm.ginConnectionCount - 1); // powers of 2

  gin->_ginBackend = comm.ginNetDeviceTypes[gin->connectionId];
  gin->_ginHandle = comm.ginHandles[gin->connectionId];
  gin->_signalShadows = comm.ginSignalShadows + contextIndex * comm.ginSignalCount;
}

template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE mcclGin_BackendMask<beMask, ringOnlySubmission>::mcclGin_BackendMask(mcclDevComm const& comm, int contextIndex,
                                                                    mcclGinResourceSharingMode resourceSharingMode_)
  : comm(comm), resourceSharingMode(resourceSharingMode_) {
  mcclGinInitCommon(this, comm, contextIndex);
}

MCCL_DEVICE_INLINE mcclGin_C::mcclGin_C(mcclDevComm const& comm, unsigned backendMask, int contextIndex,
                                        mcclGinResourceSharingMode resourceSharingMode)
  : comm(comm), resourceSharingMode(resourceSharingMode), backendMask(backendMask) {
  mcclGinInitCommon(this, comm, contextIndex);
}

MCCL_DEVICE_INLINE void mcclGin_C_init(mcclGin_C* net, unsigned backendMask, mcclDevComm const& comm,
                                       int contextIndex) {
  ::new (net) mcclGin_C(comm, backendMask, contextIndex, MCCL_GIN_RESOURCE_SHARING_GPU);
}

MCCL_DEVICE_INLINE void mcclGin_C_initWithResourceSharingMode(mcclGin_C* net, unsigned backendMask,
                                                              mcclDevComm const& comm, int contextIndex,
                                                              mcclGinResourceSharingMode resourceSharingMode) {
  ::new (net) mcclGin_C(comm, backendMask, contextIndex, resourceSharingMode);
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE mcclGinCtx_M<beMask> mcclGin_BackendMask<beMask, ringOnlySubmission>::_makeCtx() const {
  using mccl::utility::idivFast32;
  mcclGinCtx_M<beMask> ans;
  ans.backendMask = beMask;
  ans.backend = (mcclNetDeviceType)_ginBackend;
  if (comm.ginConnectionStride == 1) {
    ans.rank = comm.rank;
    ans.nRanks = comm.nRanks;
  } else {
    ans.rank = idivFast32(comm.rank, comm.ginConnectionStride, comm.ginConnectionStride_rcp32);
    ans.nRanks = idivFast32(comm.nRanks, comm.ginConnectionStride, comm.ginConnectionStride_rcp32);
  }
  ans.handle = _ginHandle;
  ans.contextId = contextId;
  ans.ringOnly = ringOnlySubmission;
  ans.signalBase = comm.ginSignalBase;
  ans.counterBase = comm.ginCounterBase;
  ans.resourceSharingMode = (uint8_t)this->resourceSharingMode;
  return ans;
}

MCCL_DEVICE_INLINE mcclGinCtx mcclGin_C_makeCtx(mcclGin_C* net) {
  using mccl::utility::idivFast32;
  mcclGinCtx ans;
  ans.backendMask = net->backendMask;
  ans.backend = (mcclNetDeviceType)net->_ginBackend;
  if (net->comm.ginConnectionStride == 1) {
    ans.rank = net->comm.rank;
    ans.nRanks = net->comm.nRanks;
  } else {
    ans.rank = idivFast32(net->comm.rank, net->comm.ginConnectionStride, net->comm.ginConnectionStride_rcp32);
    ans.nRanks = idivFast32(net->comm.nRanks, net->comm.ginConnectionStride, net->comm.ginConnectionStride_rcp32);
  }
  ans.handle = net->_ginHandle;
  ans.contextId = net->contextId;
  ans.ringOnly = false;
  ans.signalBase = net->comm.ginSignalBase;
  ans.counterBase = net->comm.ginCounterBase;
  ans.resourceSharingMode = (uint8_t)net->resourceSharingMode;
  return ans;
}
#endif

////////////////////////////////////////////////////////////////////////////////
// mcclGin descriptor helpers:

#ifdef __MUSACC__
template <typename Descriptor>
MCCL_DEVICE_INLINE constexpr bool mcclGin_isDescriptor(Descriptor) {
  return false;
}
template <typename Descriptor>
MCCL_DEVICE_INLINE constexpr mcclGinDescriptorSmem* mcclGin_getDescriptor(Descriptor) {
  return nullptr;
}

MCCL_DEVICE_INLINE constexpr bool mcclGin_isDescriptor(mcclGin_DescriptorSmem) {
  return true;
}
MCCL_DEVICE_INLINE constexpr mcclGinDescriptorSmem* mcclGin_getDescriptor(mcclGin_DescriptorSmem arg) {
  return arg.descriptor;
}
#endif

////////////////////////////////////////////////////////////////////////////////
// mcclGin signal helpers:

#ifdef __MUSACC__
template <typename RemoteAction>
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(RemoteAction) {
  return (mcclGinSignalOp_t)0;
}
template <typename RemoteAction>
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(RemoteAction) {
  return 0;
}
template <typename RemoteAction, unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE constexpr mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const&, RemoteAction) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_NONE;
  return desc;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net, mcclGin_SignalInc arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = net.comm.ginStrongLegacySignals;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_SignalInc) {
  return mcclGinSignalInc;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_SignalInc) {
  return 1;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE constexpr mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net,
                                                                                 mcclGin_StrongSignalInc arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = true;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_StrongSignalInc) {
  return mcclGinSignalInc;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_StrongSignalInc) {
  return 1;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE constexpr mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net,
                                                                                 mcclGin_WeakSignalInc arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = false;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_WeakSignalInc) {
  return mcclGinSignalInc;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_WeakSignalInc) {
  return 1;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net, mcclGin_SignalAdd arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = net.comm.ginStrongLegacySignals;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_SignalAdd) {
  return mcclGinSignalAdd;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_SignalAdd arg) {
  return arg.value;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE constexpr mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net,
                                                                                 mcclGin_StrongSignalAdd arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = true;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_StrongSignalAdd) {
  return mcclGinSignalAdd;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_StrongSignalAdd arg) {
  return arg.value;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE constexpr mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net,
                                                                                 mcclGin_WeakSignalAdd arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = false;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_WeakSignalAdd) {
  return mcclGinSignalAdd;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_WeakSignalAdd arg) {
  return arg.value;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net, mcclGin_VASignalInc arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_VA;
  if (arg.signalOffset % alignof(uint64_t)) return desc;
  desc.vaSignal.signalWindow = mccl::gin::internal::resolveScalar(
    arg.signalWindow, net.comm.backendIndex, net.connectionId, arg.signalOffset, sizeof(uint64_t),
    &desc.vaSignal.signalOffset);
  desc.vaSignal.localWindow = arg.signalWindow;
  desc.isStrong = net.comm.ginStrongLegacySignals;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_VASignalInc) {
  return mcclGinSignalInc;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_VASignalInc) {
  return 1;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net,
                                                                       mcclGin_StrongVASignalInc arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_VA;
  if (arg.signalOffset % alignof(uint64_t)) return desc;
  desc.vaSignal.signalWindow = mccl::gin::internal::resolveScalar(
    arg.signalWindow, net.comm.backendIndex, net.connectionId, arg.signalOffset, sizeof(uint64_t),
    &desc.vaSignal.signalOffset);
  desc.vaSignal.localWindow = arg.signalWindow;
  desc.isStrong = true;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_StrongVASignalInc) {
  return mcclGinSignalInc;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_StrongVASignalInc) {
  return 1;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net,
                                                                       mcclGin_WeakVASignalInc arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_VA;
  if (arg.signalOffset % alignof(uint64_t)) return desc;
  desc.vaSignal.signalWindow = mccl::gin::internal::resolveScalar(
    arg.signalWindow, net.comm.backendIndex, net.connectionId, arg.signalOffset, sizeof(uint64_t),
    &desc.vaSignal.signalOffset);
  desc.vaSignal.localWindow = arg.signalWindow;
  desc.isStrong = false;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_WeakVASignalInc) {
  return mcclGinSignalInc;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_WeakVASignalInc) {
  return 1;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net, mcclGin_VASignalAdd arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_VA;
  if (arg.signalOffset % alignof(uint64_t)) return desc;
  desc.vaSignal.signalWindow = mccl::gin::internal::resolveScalar(
    arg.signalWindow, net.comm.backendIndex, net.connectionId, arg.signalOffset, sizeof(uint64_t),
    &desc.vaSignal.signalOffset);
  desc.vaSignal.localWindow = arg.signalWindow;
  desc.isStrong = net.comm.ginStrongLegacySignals;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_VASignalAdd) {
  return mcclGinSignalAdd;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_VASignalAdd arg) {
  return arg.value;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net,
                                                                       mcclGin_StrongVASignalAdd arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_VA;
  if (arg.signalOffset % alignof(uint64_t)) return desc;
  desc.vaSignal.signalWindow = mccl::gin::internal::resolveScalar(
    arg.signalWindow, net.comm.backendIndex, net.connectionId, arg.signalOffset, sizeof(uint64_t),
    &desc.vaSignal.signalOffset);
  desc.vaSignal.localWindow = arg.signalWindow;
  desc.isStrong = true;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_StrongVASignalAdd) {
  return mcclGinSignalAdd;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_StrongVASignalAdd arg) {
  return arg.value;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE mcclGinSignalDescriptor mcclGin_getSignalDescriptor(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net,
                                                                       mcclGin_WeakVASignalAdd arg) {
  mcclGinSignalDescriptor desc{};
  desc.type = MCCL_GIN_SIGNAL_TYPE_VA;
  if (arg.signalOffset % alignof(uint64_t)) return desc;
  desc.vaSignal.signalWindow = mccl::gin::internal::resolveScalar(
    arg.signalWindow, net.comm.backendIndex, net.connectionId, arg.signalOffset, sizeof(uint64_t),
    &desc.vaSignal.signalOffset);
  desc.vaSignal.localWindow = arg.signalWindow;
  desc.isStrong = false;
  return desc;
}
MCCL_DEVICE_INLINE constexpr mcclGinSignalOp_t mcclGin_getSignalOp(mcclGin_WeakVASignalAdd) {
  return mcclGinSignalAdd;
}
MCCL_DEVICE_INLINE constexpr uint64_t mcclGin_getSignalOpArg(mcclGin_WeakVASignalAdd arg) {
  return arg.value;
}
#endif

////////////////////////////////////////////////////////////////////////////////
// mcclGin counter helpers:

#ifdef __MUSACC__
template <typename LocalAction>
MCCL_DEVICE_INLINE constexpr bool mcclGin_isCounter(LocalAction) {
  return false;
}
template <typename LocalAction, unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE constexpr mcclGinCounter_t mcclGin_getCounterId(mcclGin_BackendMask<beMask, ringOnlySubmission> const&, LocalAction) {
  return -1u;
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE constexpr bool mcclGin_isCounter(mcclGin_CounterInc) {
  return true;
}
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE constexpr mcclGinCounter_t mcclGin_getCounterId(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net, mcclGin_CounterInc arg) {
  return arg.counter;
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE constexpr bool mcclGin_isCounter(mcclGin_WeakCounterInc) {
  return true;
}
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE constexpr mcclGinCounter_t mcclGin_getCounterId(mcclGin_BackendMask<beMask, ringOnlySubmission> const& net, mcclGin_WeakCounterInc arg) {
  return arg.counter;
}
#endif

////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
// mcclGin bufType helpers:

#ifdef __MUSACC__
MCCL_DEVICE_INLINE constexpr bool mcclGin_isDeviceOnly(mcclGin_SegmentDevice) {
  return true;
}
MCCL_DEVICE_INLINE constexpr bool mcclGin_isDeviceOnly(mcclGin_SegmentMixed) {
  return false;
}
MCCL_DEVICE_INLINE constexpr bool mcclGin_isDeviceOnly(mcclGin_SegmentHostNuma) {
  return false;
}
#endif
////////////////////////////////////////////////////////////////////////////////

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void mcclGinPut_C_impl(
  mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset, mcclWindow_t srcWin, size_t srcOffset,
  size_t bytes, mcclGinSignalDescriptor signal, mcclGinSignalOp_t signalOp, uint64_t signalOpArg, bool isCounter,
  mcclGinCounter_t counterId, mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
  musa::thread_scope givenRelease, musa::thread_scope requiredRelease, uint32_t optFlags, bool isDeviceOnly) {
  using mccl::utility::loadConst;
  using mccl::gin::internal::teamRankToGinRank;
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    mcclDevComm const& comm = net->comm;
    uint8_t connectionId = net->connectionId;
    if (isDeviceOnly) {
      mcclGinCall<mcclGinApi232_Put>(ctx, mcclCoopThread(), teamRankToGinRank(comm, team, peer), /*hasWins=*/true,
                                  mccl::gin::internal::getGinWindow(dstWin, comm.backendIndex, connectionId),
                                  4096 * size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset,
                                  mccl::gin::internal::getGinWindow(srcWin, comm.backendIndex, connectionId),
                                  4096 * size_t(loadConst(&srcWin->ginOffset4K)) + srcOffset, bytes, signal, signalOp,
                                  signalOpArg, isCounter, counterId, isDescriptor, descriptor, requiredRelease,
                                  givenRelease, optFlags);
    } else if (srcWin->numSegments == 1 && dstWin->numSegments == 1) {
      mcclGinCall<mcclGinApi232_Put>(
        ctx, mcclCoopThread(), teamRankToGinRank(comm, team, peer), /*hasWins=*/true,
        mccl::gin::internal::getGinWindow(dstWin, comm.backendIndex, connectionId),
        4096 * size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset,
        mccl::gin::internal::getGinWindow(srcWin, comm.backendIndex, connectionId),
        4096 * size_t(loadConst(&srcWin->ginOffset4K)) + srcOffset, bytes, signal, signalOp, signalOpArg, isCounter,
        counterId, isDescriptor, descriptor,
        musa::thread_scope_system, // for safety, escalate to system regardless of what the user requested
        givenRelease, optFlags);
    } else {
      int srcSeg;
      size_t srcSegOffset;
      mccl::gin::internal::findSegmentFromWindow(srcWin, srcOffset, &srcSeg, &srcSegOffset);
      int dstSeg;
      size_t dstSegOffset;
      mccl::gin::internal::findSegmentFromWindow(dstWin, dstOffset, &dstSeg, &dstSegOffset);
      if (bytes == 0 && (signal.type != MCCL_GIN_SIGNAL_TYPE_NONE || isCounter)) {
        const bool counterOnly = signal.type == MCCL_GIN_SIGNAL_TYPE_NONE;
        mcclGinCall<mcclGinApi232_Put>(ctx, mcclCoopThread(), teamRankToGinRank(comm, team, peer),
          counterOnly,
          counterOnly ? mccl::gin::internal::getSegmentGinWindow(dstWin, 0, dstWin->ginMultiSegmentWins[0],
              comm.backendIndex, connectionId) : nullptr, 0,
          counterOnly ? mccl::gin::internal::getSegmentGinWindow(srcWin, 0, srcWin->ginMultiSegmentWins[0],
              comm.backendIndex, connectionId) : nullptr, 0, 0, signal, signalOp, signalOpArg,
          isCounter, counterId, isDescriptor, descriptor, requiredRelease, givenRelease, optFlags);
      }
      bool doneSysmemFence = false;
      size_t remaining = bytes;
      musa::thread_scope localRequiredRelease = requiredRelease;

      while (remaining > 0 && srcSeg >= 0 && dstSeg >= 0) {
        struct mcclSegmentWindow const& dstSegmentWindow = dstWin->ginMultiSegmentWins[dstSeg];
        struct mcclSegmentWindow const& srcSegmentWindow = srcWin->ginMultiSegmentWins[srcSeg];
        if (!doneSysmemFence && srcSegmentWindow.memType == MU_MEM_LOCATION_TYPE_HOST_NUMA) {
          localRequiredRelease = musa::thread_scope_system;
          doneSysmemFence = true;
        }
        const size_t srcRemaining = srcSegmentWindow.segmentSize - srcSegOffset;
        const size_t dstRemaining = dstSegmentWindow.segmentSize - dstSegOffset;
        const size_t putSize = mccl::gin::internal::getSegmentChunkSize(srcRemaining, dstRemaining, remaining);
        const bool isLastPut = (remaining == putSize);
        // Value initialization sets type to MCCL_GIN_SIGNAL_TYPE_NONE, which is zero.
        mcclGinSignalDescriptor putSignal = isLastPut ? signal : mcclGinSignalDescriptor{};
        mcclGinCall<mcclGinApi232_Put>(
          ctx, mcclCoopThread(), teamRankToGinRank(comm, team, peer), /*hasWins=*/true,
          mccl::gin::internal::getSegmentGinWindow(dstWin, dstSeg, dstSegmentWindow, comm.backendIndex, connectionId),
          dstSegOffset,
          mccl::gin::internal::getSegmentGinWindow(srcWin, srcSeg, srcSegmentWindow, comm.backendIndex, connectionId),
          srcSegOffset, putSize, putSignal, signalOp, signalOpArg, isLastPut ? isCounter : false, counterId,
          isDescriptor, descriptor, localRequiredRelease, givenRelease, optFlags);
        remaining -= putSize;
        mccl::gin::internal::advanceSegmentCursor(&srcSeg, &srcSegOffset, putSize, srcSegmentWindow.segmentSize);
        mccl::gin::internal::advanceSegmentCursor(&dstSeg, &dstSegOffset, putSize, dstSegmentWindow.segmentSize);
        localRequiredRelease = musa::thread_scope_thread;
      }
    }
  }
  coop.sync();
}

MCCL_DEVICE_INLINE void mcclGinPut_v3(
  mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset, mcclWindow_t srcWin, size_t srcOffset,
  size_t bytes, mcclGinSignalType signalType, mcclWindow_t signalWin, size_t signalOffset, mcclGinSignal_t signalId,
  bool isStrong, mcclGinSignalOp_t signalOp, uint64_t signalOpArg, bool isCounter, mcclGinCounter_t counterId,
  mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor, musa::thread_scope givenRelease,
  musa::thread_scope requiredRelease, uint32_t optFlags, mcclGinSegmentType_t segmentType) {
  mcclGinSignalDescriptor signal{};
  signal.type = signalType;
  if (signalType == MCCL_GIN_SIGNAL_TYPE_INDEXED) {
    signal.indexedSignal.signalId = signalId;
    signal.isStrong = isStrong;
  } else if (signalType == MCCL_GIN_SIGNAL_TYPE_VA) {
    if (signalOffset % alignof(uint64_t) == 0) {
      signal.vaSignal.signalWindow = mccl::gin::internal::resolveScalar(
        signalWin, net->comm.backendIndex, net->connectionId, signalOffset, sizeof(uint64_t),
        &signal.vaSignal.signalOffset);
    }
    signal.vaSignal.localWindow = signalWin;
    signal.isStrong = isStrong;
  }
  mcclGinPut_C_impl(net, team, peer, dstWin, dstOffset, srcWin, srcOffset, bytes, signal, signalOp, signalOpArg,
                    isCounter, counterId, coop, isDescriptor, descriptor, givenRelease, requiredRelease, optFlags,
                    segmentType == mcclGinSegmentTypeDevice);
}

MCCL_DEVICE_INLINE void mcclGinPut_v2(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset,
                                      mcclWindow_t srcWin, size_t srcOffset, size_t bytes, bool isSignal,
                                      mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                      bool isCounter, mcclGinCounter_t counterId, mcclCoopAny coop, bool isDescriptor,
                                      mcclGinDescriptorSmem* descriptor, musa::thread_scope givenRelease,
                                      musa::thread_scope requiredRelease, uint32_t optFlags) {
  mcclGinSignalDescriptor signal{};
  signal.type = isSignal ? MCCL_GIN_SIGNAL_TYPE_INDEXED : MCCL_GIN_SIGNAL_TYPE_NONE;
  if (isSignal) {
    signal.indexedSignal.signalId = signalId;
    signal.isStrong = net->comm.ginStrongLegacySignals;
  }
  mcclGinPut_C_impl(net, team, peer, dstWin, dstOffset, srcWin, srcOffset, bytes, signal, signalOp, signalOpArg,
                    isCounter, counterId, coop, isDescriptor, descriptor, givenRelease, requiredRelease, optFlags,
                    /*isDeviceOnly=*/true);
}

MCCL_DEVICE_INLINE void mcclGinPut(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset,
                                   mcclWindow_t srcWin, size_t srcOffset, size_t bytes, bool isSignal,
                                   mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                   bool isCounter, mcclGinCounter_t counterId, mcclCoopAny coop, bool isDescriptor,
                                   mcclGinDescriptorSmem* descriptor, musa::thread_scope givenRelease,
                                   musa::thread_scope requiredRelease) {
  mcclGinSignalDescriptor signal{};
  signal.type = isSignal ? MCCL_GIN_SIGNAL_TYPE_INDEXED : MCCL_GIN_SIGNAL_TYPE_NONE;
  if (isSignal) {
    signal.indexedSignal.signalId = signalId;
    signal.isStrong = net->comm.ginStrongLegacySignals;
  }
  mcclGinPut_C_impl(net, team, peer, dstWin, dstOffset, srcWin, srcOffset, bytes, signal, signalOp, signalOpArg,
                    isCounter, counterId, coop, isDescriptor, descriptor, givenRelease, requiredRelease,
                    mcclGinOptFlagsDefault, /*isDeviceOnly=*/true);
}

template <unsigned beMask, bool ringOnlySubmission>
template <typename RemoteAction, // one of mcclGin_{None|SignalInc}
          typename LocalAction, // one of mcclGin_{None|CounterInc}
          typename Coop, typename DescriptorSmem,
          typename SegmentType // one of mcclGin_{SegmentDevice|SegmentMixed|SegmentHostNuma}
          >
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::put(
  mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset, mcclWindow_t srcWin, size_t srcOffset, size_t bytes,
  RemoteAction remoteAction, LocalAction localAction, Coop coop, DescriptorSmem descriptor,
  musa::thread_scope givenRelease, musa::thread_scope requiredRelease, uint32_t optFlags, SegmentType bufType) const {
  using mccl::utility::loadConst;
  using mccl::gin::internal::teamRankToGinRank;
  mcclGinCtx_M<beMask> ctx = this->_makeCtx();
  coop.sync();
  if (coop.thread_rank() == 0) {
    if (mcclGin_isDeviceOnly(bufType)) {
      mcclGinCall<mcclGinApi232_Put>(
        ctx, mcclCoopThread(), teamRankToGinRank(this->comm, team, peer), /*hasWins=*/true,
        mccl::gin::internal::getGinWindow(dstWin, this->comm.backendIndex, this->connectionId),
        4096 * size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset,
        mccl::gin::internal::getGinWindow(srcWin, this->comm.backendIndex, this->connectionId),
        4096 * size_t(loadConst(&srcWin->ginOffset4K)) + srcOffset, bytes,
        mcclGin_getSignalDescriptor(*this, remoteAction), mcclGin_getSignalOp(remoteAction),
        mcclGin_getSignalOpArg(remoteAction), mcclGin_isCounter(localAction), mcclGin_getCounterId(*this, localAction),
        mcclGin_isDescriptor(descriptor), mcclGin_getDescriptor(descriptor), requiredRelease, givenRelease, optFlags);
    } else {
      if (srcWin->numSegments == 1 && dstWin->numSegments == 1) {
        mcclGinCall<mcclGinApi232_Put>(
          ctx, mcclCoopThread(), teamRankToGinRank(this->comm, team, peer), /*hasWins=*/true,
          mccl::gin::internal::getGinWindow(dstWin, this->comm.backendIndex, this->connectionId),
          4096 * size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset,
          mccl::gin::internal::getGinWindow(srcWin, this->comm.backendIndex, this->connectionId),
          4096 * size_t(loadConst(&srcWin->ginOffset4K)) + srcOffset, bytes,
          mcclGin_getSignalDescriptor(*this, remoteAction), mcclGin_getSignalOp(remoteAction),
          mcclGin_getSignalOpArg(remoteAction), mcclGin_isCounter(localAction),
          mcclGin_getCounterId(*this, localAction), mcclGin_isDescriptor(descriptor), mcclGin_getDescriptor(descriptor),
          musa::thread_scope_system, // for safety, escalate to system regardless of what the user requested
          givenRelease, optFlags);
      } else {
        // Multi-segment case. The puts are chunked to handle multiple registration entries and src/dst windows that
        // potentially have a different number of segments
        int srcSeg;
        size_t srcSegOffset;
        mccl::gin::internal::findSegmentFromWindow(srcWin, srcOffset, &srcSeg, &srcSegOffset);
        int dstSeg;
        size_t dstSegOffset;
        mccl::gin::internal::findSegmentFromWindow(dstWin, dstOffset, &dstSeg, &dstSegOffset);
        const auto zeroSignal = mcclGin_getSignalDescriptor(*this, remoteAction);
        const bool zeroCounter = mcclGin_isCounter(localAction);
        if (bytes == 0 && (zeroSignal.type != MCCL_GIN_SIGNAL_TYPE_NONE || zeroCounter)) {
          const bool counterOnly = zeroSignal.type == MCCL_GIN_SIGNAL_TYPE_NONE;
          mcclGinCall<mcclGinApi232_Put>(ctx, mcclCoopThread(), teamRankToGinRank(this->comm, team, peer),
            counterOnly,
            counterOnly ? mccl::gin::internal::getSegmentGinWindow(dstWin, 0, dstWin->ginMultiSegmentWins[0],
                this->comm.backendIndex, this->connectionId) : nullptr, 0,
            counterOnly ? mccl::gin::internal::getSegmentGinWindow(srcWin, 0, srcWin->ginMultiSegmentWins[0],
                this->comm.backendIndex, this->connectionId) : nullptr, 0, 0,
            zeroSignal, mcclGin_getSignalOp(remoteAction), mcclGin_getSignalOpArg(remoteAction),
            zeroCounter, mcclGin_getCounterId(*this, localAction), mcclGin_isDescriptor(descriptor),
            mcclGin_getDescriptor(descriptor), requiredRelease, givenRelease, optFlags);
        }
        bool doneSysmemFence = false;
        size_t remaining = bytes;
        musa::thread_scope localRequiredRelease = requiredRelease;

        while (remaining > 0 && srcSeg >= 0 && dstSeg >= 0) {
          struct mcclSegmentWindow const& dstSegmentWindow = dstWin->ginMultiSegmentWins[dstSeg];
          struct mcclSegmentWindow const& srcSegmentWindow = srcWin->ginMultiSegmentWins[srcSeg];
          if (!doneSysmemFence && srcSegmentWindow.memType == MU_MEM_LOCATION_TYPE_HOST_NUMA) {
            // for safety, escalate to system regardless of what the user requested
            localRequiredRelease = musa::thread_scope_system;
            doneSysmemFence = true;
          }
          const size_t srcRemaining = srcSegmentWindow.segmentSize - srcSegOffset;
          const size_t dstRemaining = dstSegmentWindow.segmentSize - dstSegOffset;
          const size_t putSize = mccl::gin::internal::getSegmentChunkSize(srcRemaining, dstRemaining, remaining);
          const bool isLastPut = (remaining == putSize);
          mcclGinCall<mcclGinApi232_Put>(ctx, mcclCoopThread(), teamRankToGinRank(this->comm, team, peer),
                                      /*hasWins=*/true,
                                      mccl::gin::internal::getSegmentGinWindow(
                                        dstWin, dstSeg, dstSegmentWindow, this->comm.backendIndex, this->connectionId),
                                      dstSegOffset,
                                      mccl::gin::internal::getSegmentGinWindow(
                                        srcWin, srcSeg, srcSegmentWindow, this->comm.backendIndex, this->connectionId),
                                      srcSegOffset, putSize,
                                      isLastPut ? mcclGin_getSignalDescriptor(*this, remoteAction) :
                                                  mcclGin_getSignalDescriptor(*this, mcclGin_None{}),
                                      mcclGin_getSignalOp(remoteAction), mcclGin_getSignalOpArg(remoteAction),
                                      isLastPut ? mcclGin_isCounter(localAction) : false,
                                      mcclGin_getCounterId(*this, localAction), mcclGin_isDescriptor(descriptor),
                                      mcclGin_getDescriptor(descriptor), localRequiredRelease, givenRelease, optFlags);
          remaining -= putSize;
          mccl::gin::internal::advanceSegmentCursor(&srcSeg, &srcSegOffset, putSize, srcSegmentWindow.segmentSize);
          mccl::gin::internal::advanceSegmentCursor(&dstSeg, &dstSegOffset, putSize, dstSegmentWindow.segmentSize);
          localRequiredRelease = musa::thread_scope_thread;
        }
      }
    }
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE bool mcclGin_BackendMask<beMask, ringOnlySubmission>::_supportsStrongSignal() const {
  return mcclGinCall<mcclGinApi232_SupportsStrongSignal>(this->_makeCtx());
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
template <typename T,
          typename RemoteAction, // one of mcclGin_{None|SignalInc}
          typename LocalAction, // one of mcclGin_{None|CounterInc}
          typename Coop, typename DescriptorSmem, typename SegmentType>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::put(
  mcclTeam team, int peer, mcclSymPtr<T> dstElts, mcclSymPtr<T> srcElts, size_t nElts, RemoteAction remoteAction,
  LocalAction localAction, Coop coop, DescriptorSmem descriptor, musa::thread_scope givenRelease,
  musa::thread_scope requiredRelease, uint32_t optFlags, SegmentType bufType) const {
  this->put(team, peer, dstElts.window, dstElts.offset, srcElts.window, srcElts.offset, nElts * sizeof(T), remoteAction,
            localAction, coop, descriptor, givenRelease, requiredRelease, optFlags, bufType);
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
template <typename T,
          typename RemoteAction, // one of mcclGin_{None|SignalInc}
          typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::putValue(
  mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset, T value, RemoteAction remoteAction, Coop coop,
  DescriptorSmem descriptor, musa::thread_scope givenRelease, musa::thread_scope requiredRelease,
  uint32_t optFlags) const {
  static_assert(sizeof(T) <= 8, "Required: sizeof(T) <= 8");
  using mccl::utility::loadConst;
  using mccl::gin::internal::teamRankToGinRank;
  coop.sync();
  if (coop.thread_rank() == 0) {
    size_t offset;
    mcclGinWindow_t handle = mccl::gin::internal::resolveScalar(
      dstWin, this->comm.backendIndex, this->connectionId, dstOffset, sizeof(T), &offset);
    mcclGinCall<mcclGinApi232_PutValue>(
      this->_makeCtx(), mcclCoopThread(), teamRankToGinRank(this->comm, team, peer),
      handle, offset, value,
      mcclGin_getSignalDescriptor(*this, remoteAction), mcclGin_getSignalOp(remoteAction),
      mcclGin_getSignalOpArg(remoteAction), mcclGin_isDescriptor(descriptor), mcclGin_getDescriptor(descriptor),
      requiredRelease, givenRelease, optFlags);
  }
  coop.sync();
}

MCCL_DEVICE_INLINE void mcclGinPutValue_C_impl(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin,
                                               size_t dstOffset, uint64_t value, size_t size,
                                               mcclGinSignalDescriptor signal, mcclGinSignalOp_t signalOp,
                                               uint64_t signalOpArg, mcclCoopAny coop, bool isDescriptor,
                                               mcclGinDescriptorSmem* descriptor, musa::thread_scope givenRelease,
                                               musa::thread_scope requiredRelease, uint32_t optFlags) {
  using mccl::utility::loadConst;
  using mccl::gin::internal::teamRankToGinRank;
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    size_t offset;
    mcclGinWindow_t handle = mccl::gin::internal::resolveScalar(
      dstWin, net->comm.backendIndex, net->connectionId, dstOffset, size, &offset);
    // Convert the runtime C API size into the compile-time type used by the backend.
    switch (size) {
    case 1:
      mcclGinCall<mcclGinApi232_PutValue>(
        ctx, mcclCoopThread(), teamRankToGinRank(net->comm, team, peer),
        handle, offset, (uint8_t)value, signal, signalOp, signalOpArg,
        isDescriptor, descriptor, requiredRelease, givenRelease, optFlags);
      break;
    case 2:
      mcclGinCall<mcclGinApi232_PutValue>(
        ctx, mcclCoopThread(), teamRankToGinRank(net->comm, team, peer),
        handle, offset, (uint16_t)value, signal, signalOp, signalOpArg,
        isDescriptor, descriptor, requiredRelease, givenRelease, optFlags);
      break;
    case 4:
      mcclGinCall<mcclGinApi232_PutValue>(
        ctx, mcclCoopThread(), teamRankToGinRank(net->comm, team, peer),
        handle, offset, (uint32_t)value, signal, signalOp, signalOpArg,
        isDescriptor, descriptor, requiredRelease, givenRelease, optFlags);
      break;
    case 8:
    default:
      mcclGinCall<mcclGinApi232_PutValue>(
        ctx, mcclCoopThread(), teamRankToGinRank(net->comm, team, peer),
        handle, offset, value, signal, signalOp, signalOpArg, isDescriptor,
        descriptor, requiredRelease, givenRelease, optFlags);
      break;
    }
  }
  coop.sync();
}

MCCL_DEVICE_INLINE void mcclGinPutValue_v3(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin,
                                           size_t dstOffset, uint64_t value, size_t size, mcclGinSignalType signalType,
                                           mcclWindow_t signalWin, size_t signalOffset, mcclGinSignal_t signalId,
                                           bool isStrong, mcclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                           mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                           musa::thread_scope givenRelease, musa::thread_scope requiredRelease,
                                           uint32_t optFlags) {
  mcclGinSignalDescriptor signal{};
  signal.type = signalType;
  if (signalType == MCCL_GIN_SIGNAL_TYPE_INDEXED) {
    signal.indexedSignal.signalId = signalId;
    signal.isStrong = isStrong;
  } else if (signalType == MCCL_GIN_SIGNAL_TYPE_VA) {
    if (signalOffset % alignof(uint64_t) == 0) {
      signal.vaSignal.signalWindow = mccl::gin::internal::resolveScalar(
        signalWin, net->comm.backendIndex, net->connectionId, signalOffset, sizeof(uint64_t),
        &signal.vaSignal.signalOffset);
    }
    signal.vaSignal.localWindow = signalWin;
    signal.isStrong = isStrong;
  }
  mcclGinPutValue_C_impl(net, team, peer, dstWin, dstOffset, value, size, signal, signalOp, signalOpArg, coop,
                         isDescriptor, descriptor, givenRelease, requiredRelease, optFlags);
}

MCCL_DEVICE_INLINE void mcclGinPutValue_v2(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin,
                                           size_t dstOffset, uint64_t value, size_t size, bool isSignal,
                                           mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                           mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                           musa::thread_scope givenRelease, musa::thread_scope requiredRelease,
                                           uint32_t optFlags) {
  mcclGinSignalDescriptor signal{};
  signal.type = isSignal ? MCCL_GIN_SIGNAL_TYPE_INDEXED : MCCL_GIN_SIGNAL_TYPE_NONE;
  if (isSignal) {
    signal.indexedSignal.signalId = signalId;
    signal.isStrong = net->comm.ginStrongLegacySignals;
  }
  mcclGinPutValue_C_impl(net, team, peer, dstWin, dstOffset, value, size, signal, signalOp, signalOpArg, coop,
                         isDescriptor, descriptor, givenRelease, requiredRelease, optFlags);
}

MCCL_DEVICE_INLINE void mcclGinPutValue(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset,
                                        uint64_t value, size_t size, bool isSignal, mcclGinSignal_t signalId,
                                        mcclGinSignalOp_t signalOp, uint64_t signalOpArg, mcclCoopAny coop,
                                        bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                        musa::thread_scope givenRelease, musa::thread_scope requiredRelease) {
  mcclGinSignalDescriptor signal{};
  signal.type = isSignal ? MCCL_GIN_SIGNAL_TYPE_INDEXED : MCCL_GIN_SIGNAL_TYPE_NONE;
  if (isSignal) {
    signal.indexedSignal.signalId = signalId;
    signal.isStrong = net->comm.ginStrongLegacySignals;
  }
  mcclGinPutValue_C_impl(net, team, peer, dstWin, dstOffset, value, size, signal, signalOp, signalOpArg, coop,
                         isDescriptor, descriptor, givenRelease, requiredRelease, mcclGinOptFlagsDefault);
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
template <typename T,
          typename RemoteAction, // one of mcclGin_{None|SignalInc}
          typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::putValue(
  mcclTeam team, int peer, mcclSymPtr<T> dst, T value, RemoteAction remoteAction, Coop coop, DescriptorSmem descriptor,
  musa::thread_scope givenRelease, musa::thread_scope requiredRelease, uint32_t optFlags) const {
  static_assert(sizeof(T) <= sizeof(uint64_t), "Required: T must fit into 64 bits");
  this->putValue(team, peer, dst.window, dst.offset, value, remoteAction, coop, descriptor, givenRelease,
                 requiredRelease, optFlags);
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
template <typename RemoteAction, typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::signal(mcclTeam team, int peer, RemoteAction action, Coop coop,
                                                            DescriptorSmem descriptor, musa::thread_scope givenRelease,
                                                            musa::thread_scope requiredRelease,
                                                            uint32_t optFlags) const {
  using mccl::gin::internal::teamRankToGinRank;
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCall<mcclGinApi232_Put>(this->_makeCtx(), mcclCoopThread(), teamRankToGinRank(this->comm, team, peer),
                                /*hasWins=*/false, nullptr, 0, nullptr, 0, 0,
                                mcclGin_getSignalDescriptor(*this, action), mcclGin_getSignalOp(action),
                                mcclGin_getSignalOpArg(action),
                                /*hasCounter=*/false, 0, mcclGin_isDescriptor(descriptor),
                                mcclGin_getDescriptor(descriptor), requiredRelease, givenRelease, optFlags);
  }
  coop.sync();
}

MCCL_DEVICE_INLINE void mcclGinSignal_C_impl(mcclGin_C* net, mcclTeam team, int peer, mcclGinSignalDescriptor signal,
                                             mcclGinSignalOp_t signalOp, uint64_t signalOpArg, mcclCoopAny coop,
                                             bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                             musa::thread_scope givenRelease, musa::thread_scope requiredRelease,
                                             uint32_t optFlags) {
  using mccl::gin::internal::teamRankToGinRank;
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    mcclGinCall<mcclGinApi232_Put>(ctx, mcclCoopThread(), teamRankToGinRank(net->comm, team, peer),
                                /*hasWins=*/false, nullptr, 0, nullptr, 0, 0, signal, signalOp, signalOpArg,
                                /*hasCounter=*/false, 0, isDescriptor, descriptor, requiredRelease, givenRelease,
                                optFlags);
  }
  coop.sync();
}

MCCL_DEVICE_INLINE void mcclGinSignal_v3(mcclGin_C* net, mcclTeam team, int peer, mcclGinSignalType signalType,
                                         mcclWindow_t signalWin, size_t signalOffset, mcclGinSignal_t signalId,
                                         bool isStrong, mcclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                         mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                         musa::thread_scope givenRelease, musa::thread_scope requiredRelease,
                                         uint32_t optFlags) {
  mcclGinSignalDescriptor signal{};
  signal.type = signalType;
  if (signalType == MCCL_GIN_SIGNAL_TYPE_INDEXED) {
    signal.indexedSignal.signalId = signalId;
    signal.isStrong = isStrong;
  } else if (signalType == MCCL_GIN_SIGNAL_TYPE_VA) {
    if (signalOffset % alignof(uint64_t) == 0) {
      signal.vaSignal.signalWindow = mccl::gin::internal::resolveScalar(
        signalWin, net->comm.backendIndex, net->connectionId, signalOffset, sizeof(uint64_t),
        &signal.vaSignal.signalOffset);
    }
    signal.vaSignal.localWindow = signalWin;
    signal.isStrong = isStrong;
  }
  mcclGinSignal_C_impl(net, team, peer, signal, signalOp, signalOpArg, coop, isDescriptor, descriptor, givenRelease,
                       requiredRelease, optFlags);
}

MCCL_DEVICE_INLINE void mcclGinSignal_v2(mcclGin_C* net, mcclTeam team, int peer, bool isSignal,
                                         mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                         mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                         musa::thread_scope givenRelease, musa::thread_scope requiredRelease,
                                         uint32_t optFlags) {
  mcclGinSignalDescriptor signal{};
  signal.type = isSignal ? MCCL_GIN_SIGNAL_TYPE_INDEXED : MCCL_GIN_SIGNAL_TYPE_NONE;
  if (isSignal) {
    signal.indexedSignal.signalId = signalId;
    signal.isStrong = net->comm.ginStrongLegacySignals;
  }
  mcclGinSignal_C_impl(net, team, peer, signal, signalOp, signalOpArg, coop, isDescriptor, descriptor, givenRelease,
                       requiredRelease, optFlags);
}

MCCL_DEVICE_INLINE void mcclGinSignal(mcclGin_C* net, mcclTeam team, int peer, bool isSignal, mcclGinSignal_t signalId,
                                      mcclGinSignalOp_t signalOp, uint64_t signalOpArg, mcclCoopAny coop,
                                      bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                      musa::thread_scope givenRelease, musa::thread_scope requiredRelease) {
  mcclGinSignalDescriptor signal{};
  signal.type = isSignal ? MCCL_GIN_SIGNAL_TYPE_INDEXED : MCCL_GIN_SIGNAL_TYPE_NONE;
  if (isSignal) {
    signal.indexedSignal.signalId = signalId;
    signal.isStrong = net->comm.ginStrongLegacySignals;
  }
  mcclGinSignal_C_impl(net, team, peer, signal, signalOp, signalOpArg, coop, isDescriptor, descriptor, givenRelease,
                       requiredRelease, mcclGinOptFlagsDefault);
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::flush(Coop coop, musa::memory_order ord,
                                                           DescriptorSmem descriptor) const {
  coop.sync();
  mcclGinCall<mcclGinApi232_Flush>(this->_makeCtx(), coop, mcclGin_isDescriptor(descriptor),
                                mcclGin_getDescriptor(descriptor), ord, this->comm.abortFlag);
  coop.sync();
}

template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE mcclResult_t mcclGin_BackendMask<beMask, ringOnlySubmission>::flush(
  Coop coop, musa::memory_order ord, DescriptorSmem descriptor, uint64_t timeoutCycles) const {
  coop.sync();
  mcclResult_t ret =
    mcclGinCall<mcclGinApi232_Flush>(this->_makeCtx(), coop, mcclGin_isDescriptor(descriptor),
                                  mcclGin_getDescriptor(descriptor), ord, this->comm.abortFlag, timeoutCycles);
  coop.sync();
  return ret;
}

MCCL_DEVICE_INLINE void mcclGinFlush_v2(mcclGin_C* net, mcclCoopAny coop, musa::memory_order ord, bool isDescriptor,
                                        mcclGinDescriptorSmem* descriptor) {
  coop.sync();
  mcclGinCtx ctx = mcclGin_C_makeCtx(net);
  mcclGinCall<mcclGinApi232_Flush>(ctx, coop, isDescriptor, descriptor, ord, net->comm.abortFlag);
  coop.sync();
}

MCCL_DEVICE_INLINE void mcclGinFlush(mcclGin_C* net, mcclCoopAny coop, musa::memory_order ord) {
  mcclGinFlush_v2(net, coop, ord, /*isDescriptor=*/false, /*descriptor=*/nullptr);
}

MCCL_DEVICE_INLINE mcclResult_t mcclGinFlushTimeout(mcclGin_C* net, mcclCoopAny coop, musa::memory_order ord,
                                                    bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                                    uint64_t timeoutCycles) {
  coop.sync();
  mcclGinCtx ctx = mcclGin_C_makeCtx(net);
  mcclResult_t ret =
    mcclGinCall<mcclGinApi232_Flush>(ctx, coop, isDescriptor, descriptor, ord, net->comm.abortFlag, timeoutCycles);
  coop.sync();
  return ret;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE bool mcclGin_BackendMask<beMask, ringOnlySubmission>::_flushesAllPutsOnAnySignal() const {
  return mcclGinCall<mcclGinApi232_FlushesAllPutsOnAnySignal>(this->_makeCtx());
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::waitCounter(Coop coop, mcclGinCounter_t counter, uint64_t least,
                                                                 int bits, musa::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    auto ctr = mcclGinCall<mcclGinApi232_GetCounterPtr>(this->_makeCtx(), counter);
    (void)mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>(ctr, least, bits, ord, this->comm.abortFlag,
                                                                          0ULL);
  }
  coop.sync();
}

template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop>
MCCL_DEVICE_INLINE mcclResult_t mcclGin_BackendMask<beMask, ringOnlySubmission>::waitCounter(
  Coop coop, mcclGinCounter_t counter, uint64_t least, int bits, musa::memory_order ord, uint64_t timeoutCycles) const {
  mcclResult_t ret = mcclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    auto ctr = mcclGinCall<mcclGinApi232_GetCounterPtr>(this->_makeCtx(), counter);
    ret = mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/true>(ctr, least, bits, ord, this->comm.abortFlag,
                                                                         timeoutCycles);
  }
  coop.sync();
  return ret;
}

MCCL_DEVICE_INLINE void mcclGinWaitCounter(mcclGin_C* net, mcclCoopAny coop, mcclGinCounter_t counter, uint64_t least,
                                           int bits, musa::memory_order ord) {
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    auto ctr = mcclGinCall<mcclGinApi232_GetCounterPtr>(ctx, counter);
    (void)mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>(ctr, least, bits, ord, net->comm.abortFlag,
                                                                          0ULL);
  }
  coop.sync();
}

MCCL_DEVICE_INLINE mcclResult_t mcclGinWaitCounterTimeout(mcclGin_C* net, mcclCoopAny coop, mcclGinCounter_t counter,
                                                          uint64_t least, int bits, musa::memory_order ord,
                                                          uint64_t timeoutCycles) {
  mcclResult_t ret = mcclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    auto ctr = mcclGinCall<mcclGinApi232_GetCounterPtr>(ctx, counter);
    ret = mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/true>(ctr, least, bits, ord, net->comm.abortFlag,
                                                                         timeoutCycles);
  }
  coop.sync();
  return ret;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE uint64_t mcclGin_BackendMask<beMask, ringOnlySubmission>::readCounter(mcclGinCounter_t counter, int bits,
                                                                     musa::memory_order ord) const {
  auto ctr = mcclGinCall<mcclGinApi232_GetCounterPtr>(this->_makeCtx(), counter);
  uint64_t mask = uint64_t(-1) >> (64 - bits);
  uint64_t raw = musa::atomic_ref<uint64_t>{*ctr.ptr}.load(ord);
  return (raw - ctr.offset) & mask;
}

MCCL_DEVICE_INLINE uint64_t mcclGinReadCounter(mcclGin_C* net, mcclGinCounter_t counter, int bits,
                                               musa::memory_order ord) {
  mcclGinCtx ctx = mcclGin_C_makeCtx(net);
  auto ctr = mcclGinCall<mcclGinApi232_GetCounterPtr>(ctx, counter);
  uint64_t mask = uint64_t(-1) >> (64 - bits);
  uint64_t raw = musa::atomic_ref<uint64_t>{*ctr.ptr}.load(ord);
  return (raw - ctr.offset) & mask;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE uint64_t* mcclGin_BackendMask<beMask, ringOnlySubmission>::getSignalShadowPtr(mcclGinSignal_t signal) const {
  return &this->_signalShadows[signal];
}

MCCL_DEVICE_INLINE uint64_t* mcclGinGetSignalShadowPtr(mcclGin_C* net, mcclGinSignal_t signal) {
  return &net->_signalShadows[signal];
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::increaseSignalShadow(mcclGinSignal_t signal,
                                                                          uint64_t delta) const {
  musa::atomic_ref<uint64_t, musa::thread_scope_block>{this->_signalShadows[signal]}.fetch_add(delta, musa::memory_order_relaxed);
}

MCCL_DEVICE_INLINE void mcclGinIncreaseSignalShadow(mcclGin_C* net, mcclGinSignal_t signal, uint64_t delta) {
  musa::atomic_ref<uint64_t, musa::thread_scope_block>{net->_signalShadows[signal]}.fetch_add(delta, musa::memory_order_relaxed);
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE uint64_t mcclGin_BackendMask<beMask, ringOnlySubmission>::readSignal(mcclGinSignal_t signal, int bits,
                                                                    musa::memory_order ord) const {
  auto sig = mcclGinCall<mcclGinApi232_GetSignalPtr>(this->_makeCtx(), signal);
  uint64_t mask = uint64_t(-1) >> (64 - bits);
  uint64_t raw = mccl::gin::internal::loadSignalSystem(sig.ptr, ord);
  return (raw - sig.offset) & mask;
}

template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE uint64_t mcclGin_BackendMask<beMask, ringOnlySubmission>::readSignal(mcclWindow_t signalWindow, size_t signalOffset,
                                                                    int bits, musa::memory_order ord) const {
  uint64_t* ptr = mcclGinLocalSignalPointer(signalWindow, signalOffset);
  if (ptr == nullptr) return 0;
  uint64_t mask = uint64_t(-1) >> (64 - bits);
  return mask & mccl::gin::internal::loadSignalSystem(ptr, ord);
}

MCCL_DEVICE_INLINE uint64_t mcclGinReadSignal(mcclGin_C* net, mcclGinSignal_t signal, int bits,
                                              musa::memory_order ord) {
  mcclGinCtx ctx = mcclGin_C_makeCtx(net);
  auto sig = mcclGinCall<mcclGinApi232_GetSignalPtr>(ctx, signal);
  uint64_t mask = uint64_t(-1) >> (64 - bits);
  uint64_t raw = mccl::gin::internal::loadSignalSystem(sig.ptr, ord);
  return (raw - sig.offset) & mask;
}

MCCL_DEVICE_INLINE uint64_t mcclGinReadSignalVA(mcclGin_C* net, mcclWindow_t signalWindow, size_t signalOffset,
                                                int bits, musa::memory_order ord) {
  (void)net;
  // VA signals live in the window as-is, so unlike mcclGinReadSignal there is no NIC offset to subtract.
  uint64_t* ptr = mcclGinLocalSignalPointer(signalWindow, signalOffset);
  if (ptr == nullptr) return 0;
  uint64_t mask = uint64_t(-1) >> (64 - bits);
  return mask & mccl::gin::internal::loadSignalSystem(ptr, ord);
}
#endif

#ifdef __MUSACC__

template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::wait(mcclGinRequest_t& request, Coop coop,
                                                          DescriptorSmem descriptor, musa::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCall<mcclGinApi232_Wait>(this->_makeCtx(), request, mcclGin_isDescriptor(descriptor),
                                 mcclGin_getDescriptor(descriptor), ord, this->comm.abortFlag);
  }
  coop.sync();
}

template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE mcclResult_t mcclGin_BackendMask<beMask, ringOnlySubmission>::wait(mcclGinRequest_t& request, Coop coop,
                                                                  DescriptorSmem descriptor, musa::memory_order ord,
                                                                  uint64_t timeoutCycles) const {
  mcclResult_t ret = mcclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    ret = mcclGinCall<mcclGinApi232_Wait>(this->_makeCtx(), request, mcclGin_isDescriptor(descriptor),
                                       mcclGin_getDescriptor(descriptor), ord, this->comm.abortFlag, timeoutCycles);
  }
  coop.sync();
  return ret;
}

MCCL_DEVICE_INLINE void mcclGinWait(mcclGin_C* net, mcclGinRequest_t* request, mcclCoopAny coop, bool isDescriptor,
                                    mcclGinDescriptorSmem* descriptor, musa::memory_order ord) {
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    mcclGinCall<mcclGinApi232_Wait>(ctx, *request, isDescriptor, descriptor, ord, net->comm.abortFlag);
  }
  coop.sync();
}

MCCL_DEVICE_INLINE mcclResult_t mcclGinWaitTimeout(mcclGin_C* net, mcclGinRequest_t* request, mcclCoopAny coop,
                                                   bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                                   musa::memory_order ord, uint64_t timeoutCycles) {
  mcclResult_t ret = mcclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    ret =
      mcclGinCall<mcclGinApi232_Wait>(ctx, *request, isDescriptor, descriptor, ord, net->comm.abortFlag, timeoutCycles);
  }
  coop.sync();
  return ret;
}

template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop, typename DescriptorSmem>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::flushAsync(mcclTeam team, uint32_t peer,
                                                                mcclGinRequest_t* outRequest, Coop coop,
                                                                uint32_t optFlags, DescriptorSmem descriptor) const {
  using mccl::gin::internal::teamRankToGinRank;
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCall<mcclGinApi232_FlushAsync>(this->_makeCtx(), teamRankToGinRank(this->comm, team, peer), outRequest,
                                       mcclGin_isDescriptor(descriptor), mcclGin_getDescriptor(descriptor), optFlags);
  }
  coop.sync();
}

MCCL_DEVICE_INLINE void mcclGinFlushAsync(mcclGin_C* net, mcclTeam team, uint32_t peer, mcclGinRequest_t* outRequest,
                                          mcclCoopAny coop, uint32_t optFlags, bool isDescriptor,
                                          mcclGinDescriptorSmem* descriptor) {
  using mccl::gin::internal::teamRankToGinRank;
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    mcclGinCall<mcclGinApi232_FlushAsync>(ctx, teamRankToGinRank(net->comm, team, peer), outRequest, isDescriptor,
                                       descriptor, optFlags);
  }
  coop.sync();
}

template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop, typename DescriptorSmem, typename SegmentType>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::get(mcclTeam team, int peer, mcclWindow_t remoteWnd,
                                                         size_t remoteOffset, mcclWindow_t localWnd, size_t localOffset,
                                                         size_t bytes, Coop coop, DescriptorSmem descriptor,
                                                         uint32_t optFlags, SegmentType bufType) const {
  using mccl::utility::loadConst;
  using mccl::gin::internal::teamRankToGinRank;
  mcclGinCtx_M<beMask> ctx = this->_makeCtx();
  coop.sync();
  if (mcclGin_isDeviceOnly(bufType)) {
    mcclGinCall<mcclGinApi232_Get>(
      ctx, coop, teamRankToGinRank(this->comm, team, peer),
      mccl::gin::internal::getGinWindow(remoteWnd, this->comm.backendIndex, this->connectionId),
      4096 * size_t(loadConst(&remoteWnd->ginOffset4K)) + remoteOffset,
      mccl::gin::internal::getGinWindow(localWnd, this->comm.backendIndex, this->connectionId),
      4096 * size_t(loadConst(&localWnd->ginOffset4K)) + localOffset, bytes, mcclGin_isDescriptor(descriptor),
      mcclGin_getDescriptor(descriptor), optFlags);
  } else {
    if (remoteWnd->numSegments == 1 && localWnd->numSegments == 1) {
      const auto chunkScope = localWnd->ginMultiSegmentWins != nullptr &&
          localWnd->ginMultiSegmentWins[0].memType == MU_MEM_LOCATION_TYPE_HOST_NUMA
          ? musa::thread_scope_system : musa::thread_scope_device;
      mcclGinCall<mcclGinApi232_Get>(
        ctx, coop, teamRankToGinRank(this->comm, team, peer),
        mccl::gin::internal::getGinWindow(remoteWnd, this->comm.backendIndex, this->connectionId),
        4096 * size_t(loadConst(&remoteWnd->ginOffset4K)) + remoteOffset,
        mccl::gin::internal::getGinWindow(localWnd, this->comm.backendIndex, this->connectionId),
        4096 * size_t(loadConst(&localWnd->ginOffset4K)) + localOffset, bytes, mcclGin_isDescriptor(descriptor),
        mcclGin_getDescriptor(descriptor), optFlags, chunkScope);
    } else {
      // Multi-segment case: chunk the get across separate per-segment registrations
      int remoteSeg, localSeg;
      size_t remoteSegOffset, localSegOffset;
      mccl::gin::internal::findSegmentFromWindow(remoteWnd, remoteOffset, &remoteSeg, &remoteSegOffset);
      mccl::gin::internal::findSegmentFromWindow(localWnd, localOffset, &localSeg, &localSegOffset);
      size_t remaining = bytes;
      while (remaining > 0 && remoteSeg >= 0 && localSeg >= 0) {
        struct mcclSegmentWindow const& remoteSegmentWindow = remoteWnd->ginMultiSegmentWins[remoteSeg];
        struct mcclSegmentWindow const& localSegmentWindow = localWnd->ginMultiSegmentWins[localSeg];
        const size_t remoteRemaining = remoteSegmentWindow.segmentSize - remoteSegOffset;
        const size_t localRemaining = localSegmentWindow.segmentSize - localSegOffset;
        const size_t getSize = mccl::gin::internal::getSegmentChunkSize(remoteRemaining, localRemaining, remaining);
        const auto chunkScope = localSegmentWindow.memType == MU_MEM_LOCATION_TYPE_HOST_NUMA
          ? musa::thread_scope_system : musa::thread_scope_device;
        mcclGinCall<mcclGinApi232_Get>(
          ctx, coop, teamRankToGinRank(this->comm, team, peer),
          mccl::gin::internal::getSegmentGinWindow(remoteWnd, remoteSeg, remoteSegmentWindow, this->comm.backendIndex,
                                                   this->connectionId),
          remoteSegOffset,
          mccl::gin::internal::getSegmentGinWindow(localWnd, localSeg, localSegmentWindow, this->comm.backendIndex,
                                                   this->connectionId),
          localSegOffset, getSize, mcclGin_isDescriptor(descriptor), mcclGin_getDescriptor(descriptor), optFlags, chunkScope);
        remaining -= getSize;
        mccl::gin::internal::advanceSegmentCursor(&remoteSeg, &remoteSegOffset, getSize,
                                                  remoteSegmentWindow.segmentSize);
        mccl::gin::internal::advanceSegmentCursor(&localSeg, &localSegOffset, getSize, localSegmentWindow.segmentSize);
      }
    }
  }
  coop.sync();
}

MCCL_DEVICE_INLINE void mcclGinGet_C_impl(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t remoteWnd,
                                          size_t remoteOffset, mcclWindow_t localWnd, size_t localOffset, size_t bytes,
                                          mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                          uint32_t optFlags, bool isDeviceOnly) {
  using mccl::utility::loadConst;
  using mccl::gin::internal::teamRankToGinRank;
  coop.sync();
  mcclGinCtx ctx = mcclGin_C_makeCtx(net);
  mcclDevComm const& comm = net->comm;
  uint8_t connectionId = net->connectionId;
  if (isDeviceOnly) {
    mcclGinCall<mcclGinApi232_Get>(ctx, coop, teamRankToGinRank(comm, team, peer),
                                mccl::gin::internal::getGinWindow(remoteWnd, comm.backendIndex, connectionId),
                                4096 * size_t(loadConst(&remoteWnd->ginOffset4K)) + remoteOffset,
                                mccl::gin::internal::getGinWindow(localWnd, comm.backendIndex, connectionId),
                                4096 * size_t(loadConst(&localWnd->ginOffset4K)) + localOffset, bytes, isDescriptor,
                                descriptor, optFlags);
  } else if (remoteWnd->numSegments == 1 && localWnd->numSegments == 1) {
      const auto chunkScope = localWnd->ginMultiSegmentWins != nullptr &&
          localWnd->ginMultiSegmentWins[0].memType == MU_MEM_LOCATION_TYPE_HOST_NUMA
          ? musa::thread_scope_system : musa::thread_scope_device;
    mcclGinCall<mcclGinApi232_Get>(ctx, coop, teamRankToGinRank(comm, team, peer),
                                mccl::gin::internal::getGinWindow(remoteWnd, comm.backendIndex, connectionId),
                                4096 * size_t(loadConst(&remoteWnd->ginOffset4K)) + remoteOffset,
                                mccl::gin::internal::getGinWindow(localWnd, comm.backendIndex, connectionId),
                                4096 * size_t(loadConst(&localWnd->ginOffset4K)) + localOffset, bytes, isDescriptor,
                                descriptor, optFlags, chunkScope);
  } else {
    int remoteSeg, localSeg;
    size_t remoteSegOffset, localSegOffset;
    mccl::gin::internal::findSegmentFromWindow(remoteWnd, remoteOffset, &remoteSeg, &remoteSegOffset);
    mccl::gin::internal::findSegmentFromWindow(localWnd, localOffset, &localSeg, &localSegOffset);
    size_t remaining = bytes;
    while (remaining > 0 && remoteSeg >= 0 && localSeg >= 0) {
      struct mcclSegmentWindow const& remoteSegmentWindow = remoteWnd->ginMultiSegmentWins[remoteSeg];
      struct mcclSegmentWindow const& localSegmentWindow = localWnd->ginMultiSegmentWins[localSeg];
      const size_t remoteRemaining = remoteSegmentWindow.segmentSize - remoteSegOffset;
      const size_t localRemaining = localSegmentWindow.segmentSize - localSegOffset;
      const size_t getSize = mccl::gin::internal::getSegmentChunkSize(remoteRemaining, localRemaining, remaining);
        const auto chunkScope = localSegmentWindow.memType == MU_MEM_LOCATION_TYPE_HOST_NUMA
          ? musa::thread_scope_system : musa::thread_scope_device;
      mcclGinCall<mcclGinApi232_Get>(ctx, coop, teamRankToGinRank(comm, team, peer),
                                  mccl::gin::internal::getSegmentGinWindow(remoteWnd, remoteSeg, remoteSegmentWindow,
                                                                           comm.backendIndex, connectionId),
                                  remoteSegOffset,
                                  mccl::gin::internal::getSegmentGinWindow(localWnd, localSeg, localSegmentWindow,
                                                                           comm.backendIndex, connectionId),
                                  localSegOffset, getSize, isDescriptor, descriptor, optFlags, chunkScope);
      remaining -= getSize;
      mccl::gin::internal::advanceSegmentCursor(&remoteSeg, &remoteSegOffset, getSize, remoteSegmentWindow.segmentSize);
      mccl::gin::internal::advanceSegmentCursor(&localSeg, &localSegOffset, getSize, localSegmentWindow.segmentSize);
    }
  }
  coop.sync();
}

MCCL_DEVICE_INLINE void mcclGinGet_v2(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t remoteWnd,
                                      size_t remoteOffset, mcclWindow_t localWnd, size_t localOffset, size_t bytes,
                                      mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                      uint32_t optFlags, mcclGinSegmentType_t segmentType) {
  mcclGinGet_C_impl(net, team, peer, remoteWnd, remoteOffset, localWnd, localOffset, bytes, coop, isDescriptor,
                    descriptor, optFlags, segmentType == mcclGinSegmentTypeDevice);
}

MCCL_DEVICE_INLINE void mcclGinGet(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t remoteWnd, size_t remoteOffset,
                                   mcclWindow_t localWnd, size_t localOffset, size_t bytes, mcclCoopAny coop,
                                   bool isDescriptor, mcclGinDescriptorSmem* descriptor, uint32_t optFlags) {
  mcclGinGet_C_impl(net, team, peer, remoteWnd, remoteOffset, localWnd, localOffset, bytes, coop, isDescriptor,
                    descriptor, optFlags, /*isDeviceOnly=*/true);
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::waitSignal(Coop coop, mcclGinSignal_t signal, uint64_t least,
                                                                int bits, musa::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    auto sig = mcclGinCall<mcclGinApi232_GetSignalPtr>(this->_makeCtx(), signal);
    (void)mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>(sig, least, bits, ord, this->comm.abortFlag,
                                                                          0ULL);
  }
  coop.sync();
}

template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop>
MCCL_DEVICE_INLINE mcclResult_t mcclGin_BackendMask<beMask, ringOnlySubmission>::waitSignal(
  Coop coop, mcclGinSignal_t signal, uint64_t least, int bits, musa::memory_order ord, uint64_t timeoutCycles) const {
  mcclResult_t ret = mcclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    auto sig = mcclGinCall<mcclGinApi232_GetSignalPtr>(this->_makeCtx(), signal);
    ret = mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/true>(sig, least, bits, ord, this->comm.abortFlag,
                                                                         timeoutCycles);
  }
  coop.sync();
  return ret;
}

template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::waitSignal(
  Coop coop, mcclWindow_t signalWindow, size_t signalOffset, uint64_t least, int bits, musa::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    uint64_t* ptr = mcclGinLocalSignalPointer(signalWindow, signalOffset);
    (void)mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>({ptr, 0}, least, bits, ord,
                                                                          this->comm.abortFlag, 0ULL);
  }
  coop.sync();
}

template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop>
MCCL_DEVICE_INLINE mcclResult_t mcclGin_BackendMask<beMask, ringOnlySubmission>::waitSignal(Coop coop, mcclWindow_t signalWindow,
                                                                        size_t signalOffset, uint64_t least, int bits,
                                                                        musa::memory_order ord,
                                                                        uint64_t timeoutCycles) const {
  mcclResult_t ret = mcclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    uint64_t* ptr = mcclGinLocalSignalPointer(signalWindow, signalOffset);
    ret = mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/true>({ptr, 0}, least, bits, ord,
                                                                         this->comm.abortFlag, timeoutCycles);
  }
  coop.sync();
  return ret;
}

MCCL_DEVICE_INLINE void mcclGinWaitSignal(mcclGin_C* net, mcclCoopAny coop, mcclGinSignal_t signal, uint64_t least,
                                          int bits, musa::memory_order ord) {
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    auto sig = mcclGinCall<mcclGinApi232_GetSignalPtr>(ctx, signal);
    (void)mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>(sig, least, bits, ord, net->comm.abortFlag,
                                                                          0ULL);
  }
  coop.sync();
}

MCCL_DEVICE_INLINE mcclResult_t mcclGinWaitSignalTimeout(mcclGin_C* net, mcclCoopAny coop, mcclGinSignal_t signal,
                                                         uint64_t least, int bits, musa::memory_order ord,
                                                         uint64_t timeoutCycles) {
  mcclResult_t ret = mcclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    auto sig = mcclGinCall<mcclGinApi232_GetSignalPtr>(ctx, signal);
    ret = mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/true>(sig, least, bits, ord, net->comm.abortFlag,
                                                                         timeoutCycles);
  }
  coop.sync();
  return ret;
}

MCCL_DEVICE_INLINE void mcclGinWaitSignalVA(mcclGin_C* net, mcclCoopAny coop, mcclWindow_t signalWindow,
                                            size_t signalOffset, uint64_t least, int bits, musa::memory_order ord) {
  coop.sync();
  if (coop.thread_rank() == 0) {
    uint64_t* ptr = mcclGinLocalSignalPointer(signalWindow, signalOffset);
    (void)mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>({ptr, 0}, least, bits, ord,
                                                                          net->comm.abortFlag, 0ULL);
  }
  coop.sync();
}

MCCL_DEVICE_INLINE mcclResult_t mcclGinWaitSignalTimeoutVA(mcclGin_C* net, mcclCoopAny coop, mcclWindow_t signalWindow,
                                                           size_t signalOffset, uint64_t least, int bits,
                                                           musa::memory_order ord, uint64_t timeoutCycles) {
  mcclResult_t ret = mcclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    uint64_t* ptr = mcclGinLocalSignalPointer(signalWindow, signalOffset);
    ret = mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/true>({ptr, 0}, least, bits, ord,
                                                                         net->comm.abortFlag, timeoutCycles);
  }
  coop.sync();
  return ret;
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::waitSignalMeetShadow(Coop coop, mcclGinSignal_t signal, int bits,
                                                                          musa::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    auto sig = mcclGinCall<mcclGinApi232_GetSignalPtr>(this->_makeCtx(), signal);
    (void)mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>(sig, this->_signalShadows[signal], bits, ord,
                                                                          this->comm.abortFlag, 0ULL);
  }
  coop.sync();
}

MCCL_DEVICE_INLINE void mcclGinWaitSignalMeetShadow(mcclGin_C* net, mcclCoopAny coop, mcclGinSignal_t signal, int bits,
                                                    musa::memory_order ord) {
  coop.sync();
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    auto sig = mcclGinCall<mcclGinApi232_GetSignalPtr>(ctx, signal);
    (void)mccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>(sig, net->_signalShadows[signal], bits, ord,
                                                                          net->comm.abortFlag, 0ULL);
  }
  coop.sync();
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
template <typename Coop, typename Uint>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::waitSignalFollowShadow(Coop coop, mcclGinSignal_t signal,
                                                                            Uint leastDelta, Uint* before, Uint* delta,
                                                                            int bits, musa::memory_order ord) const {
  using mccl::utility::testAbort;
  uint32_t steps = 0;
  coop.sync();
  uint64_t before64 = this->_signalShadows[signal];
  uint64_t after64;
  if (coop.thread_rank() == 0) {
    auto sig = mcclGinCall<mcclGinApi232_GetSignalPtr>(this->_makeCtx(), signal);
    uint64_t offset = sig.offset;
    uint64_t least = before64 + leastDelta + offset;
    #pragma unroll 1
    do after64 = mccl::gin::internal::loadSignalSystem(sig.ptr, ord);
    while (!mccl::utility::rollingLessEq(least, after64, bits) && !testAbort(this->comm.abortFlag, steps));
    // Convert NIC value back to logical space for shadow
    after64 = after64 - offset;
    this->_signalShadows[signal] = after64;
  }
  if (mcclCoopWithinWarp(coop) && bits <= 32) {
    // do a single __shfl_sync instead of 2
    uint32_t mask = uint32_t(-1) >> (32 - bits);
    after64 = mcclCoopBcast(coop, (uint32_t)after64, 0, /*entrySync=*/false);
    *before = (Uint)(mask & before64);
    *delta = (Uint)(mask & (after64 - before64));
  } else {
    uint64_t mask = uint64_t(-1) >> (64 - bits);
    after64 = mcclCoopBcast(coop, after64, 0, /*entrySync=*/false);
    *before = (Uint)(mask & before64);
    *delta = (Uint)(mask & (after64 - before64));
  }
}

MCCL_DEVICE_INLINE void mcclGinWaitSignalFollowShadow(mcclGin_C* net, mcclCoopAny coop, mcclGinSignal_t signal,
                                                      uint64_t leastDelta, uint64_t* before, uint64_t* delta, int bits,
                                                      musa::memory_order ord) {
  using mccl::utility::testAbort;
  uint32_t steps = 0;
  coop.sync();
  uint64_t before64 = net->_signalShadows[signal];
  uint64_t after64;
  if (coop.thread_rank() == 0) {
    mcclGinCtx ctx = mcclGin_C_makeCtx(net);
    auto sig = mcclGinCall<mcclGinApi232_GetSignalPtr>(ctx, signal);
    uint64_t offset = sig.offset;
    uint64_t least = before64 + leastDelta + offset;
    #pragma unroll 1
    do after64 = mccl::gin::internal::loadSignalSystem(sig.ptr, ord);
    while (!mccl::utility::rollingLessEq(least, after64, bits) && !testAbort(net->comm.abortFlag, steps));
    // Convert NIC value back to logical space for shadow.
    after64 = after64 - offset;
    net->_signalShadows[signal] = after64;
  }
  // TODO: use mcclCoopBcast once mcclCoopAny supports it; its vtable exposes only thread_rank/size/sync. Until then
  // the updated shadow doubles as broadcast storage, costing an extra sync and the bits<=32 shuffle path.
  coop.sync();
  after64 = net->_signalShadows[signal];
  uint64_t mask = uint64_t(-1) >> (64 - bits);
  *before = mask & before64;
  *delta = mask & (after64 - before64);
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::resetCounter(mcclGinCounter_t counter) const {
  mcclGinCall<mcclGinApi232_ResetCounter>(this->_makeCtx(), counter);
}

MCCL_DEVICE_INLINE void mcclGinResetCounter(mcclGin_C* net, mcclGinCounter_t counter) {
  mcclGinCtx ctx = mcclGin_C_makeCtx(net);
  mcclGinCall<mcclGinApi232_ResetCounter>(ctx, counter);
}
#endif

#ifdef __MUSACC__
template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::resetSignal(mcclGinSignal_t signal) const {
  mcclGinSignalDescriptor signalDesc;
  signalDesc.type = MCCL_GIN_SIGNAL_TYPE_INDEXED;
  signalDesc.indexedSignal.signalId = signal;
  mcclGinCall<mcclGinApi232_ResetSignal>(this->_makeCtx(), signalDesc);
  this->_signalShadows[signal] = 0;
}

template <unsigned beMask, bool ringOnlySubmission>
MCCL_DEVICE_INLINE void mcclGin_BackendMask<beMask, ringOnlySubmission>::resetSignal(mcclWindow_t signalWindow, size_t signalOffset) const {
  mcclGinSignalDescriptor signal;
  signal.type = MCCL_GIN_SIGNAL_TYPE_VA;
  signal.vaSignal.signalWindow =
    mccl::gin::internal::getGinWindow(signalWindow, this->comm.backendIndex, this->connectionId);
  signal.vaSignal.signalOffset = mccl::gin::internal::windowOffsetToGinOffset(signalWindow, signalOffset);
  signal.vaSignal.localWindow = signalWindow;
  mcclGinCall<mcclGinApi232_ResetSignal>(this->_makeCtx(), signal);
}

MCCL_DEVICE_INLINE void mcclGinResetSignal(mcclGin_C* net, mcclGinSignal_t signal) {
  mcclGinCtx ctx = mcclGin_C_makeCtx(net);
  mcclGinSignalDescriptor signalDesc{};
  signalDesc.type = MCCL_GIN_SIGNAL_TYPE_INDEXED;
  signalDesc.indexedSignal.signalId = signal;
  mcclGinCall<mcclGinApi232_ResetSignal>(ctx, signalDesc);
  net->_signalShadows[signal] = 0;
}

MCCL_DEVICE_INLINE void mcclGinResetSignalVA(mcclGin_C* net, mcclWindow_t signalWindow, size_t signalOffset) {
  mcclGinSignalDescriptor signal{};
  signal.type = MCCL_GIN_SIGNAL_TYPE_VA;
  signal.vaSignal.signalWindow =
    mccl::gin::internal::getGinWindow(signalWindow, net->comm.backendIndex, net->connectionId);
  signal.vaSignal.signalOffset = mccl::gin::internal::windowOffsetToGinOffset(signalWindow, signalOffset);
  signal.vaSignal.localWindow = signalWindow;
  mcclGinCall<mcclGinApi232_ResetSignal>(mcclGin_C_makeCtx(net), signal);
}
#endif

#endif // _MCCL_DEVICE_GIN_SESSION__FUNCS_H_
