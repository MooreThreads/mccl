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

#ifndef _MCCL_DEVICE_GIN_SESSION_H_
#define _MCCL_DEVICE_GIN_SESSION_H_
#include "core.h"
#include "gin/gin_device_common.h"

struct mcclGin_None {};
struct mcclGin_SegmentDevice {};
struct mcclGin_SegmentMixed {};
struct mcclGin_SegmentHostNuma {};

#ifdef __MUSACC__
struct mcclGinCtx; // Definition in mccl_device/gin/gin_device_host_common.h
template<unsigned> struct mcclGinCtx_M; // ...

struct mcclGinDescriptorSmem; // A type user allocates in __shared__ memory

// Used as completion actions for mcclGinSession::put
struct mcclGin_SignalAdd { mcclGinSignal_t signal; uint64_t value; };
// SignalInc: equivalent to SignalAdd{+1} except it may not be mixed with any
// other signal operator without intervening signal reset(). Formally: for a
// given signal, all operations between successive reset()'s of that signal must
// either all be SignalInc or all not SignalInc.
struct mcclGin_SignalInc { mcclGinSignal_t signal; };
// Support deferred:
// struct mcclGin_SignalSet { mcclGinSignal_t signal; uint64_t value; };
struct mcclGin_CounterInc { mcclGinCounter_t counter; };

struct mcclGin_DescriptorSmem { mcclGinDescriptorSmem* descriptor; };

enum mcclGinResourceSharingMode {
  MCCL_GIN_RESOURCE_SHARING_CTA = 0,
  MCCL_GIN_RESOURCE_SHARING_GPU = 1,
};

template<unsigned backendMask>
struct mcclGin_BackendMask;

template<mcclNetDeviceType backend>
using mcclGin_BackendOne = mcclGin_BackendMask<(1u<<(int)backend)>;

using mcclGin = mcclGin_BackendMask<MCCL_GIN_BACKEND_MASK_ALL>;
template<unsigned backendMask>
struct mcclGin_BackendMask {
  mcclDevComm const& comm;
  uint32_t nContexts:8, connectionId:8, contextId:8, _ginBackend:8;

  MCCL_DEVICE_INLINE mcclGin_BackendMask(mcclDevComm const& comm, int contextIndex,
                                         mcclGinResourceSharingMode mode = MCCL_GIN_RESOURCE_SHARING_GPU);

  template<
    typename Coop = mcclCoopThread,
    typename DescriptorSmem = mcclGin_None
  >
  MCCL_DEVICE_INLINE void get(
    mcclTeam, int peer,
    mcclWindow_t dstWnd, size_t dstOffset,
    mcclWindow_t srcWnd, size_t srcOffset, size_t bytes,
    Coop coop = mcclCoopThread{},
    DescriptorSmem descriptor = mcclGin_None{},
    musa::thread_scope alreadyAcquired = musa::thread_scope_thread,
    musa::thread_scope expected_scope = musa::thread_scope_device
  ) const;

  template<
    typename T,
    typename Coop = mcclCoopThread,
    typename DescriptorSmem = mcclGin_None
  >
  MCCL_DEVICE_INLINE void get(
    mcclTeam, int peer,
    mcclSymPtr<T> dstElts, mcclSymPtr<T> srcElts, size_t nElts,
    Coop coop = mcclCoopThread{},
    DescriptorSmem descriptor = mcclGin_None{},
    musa::thread_scope alreadyAcquired = musa::thread_scope_thread,
    musa::thread_scope expected_scope = musa::thread_scope_device
  ) const;

  template<
    // Action to take on peer when put completes. If a signalling action is used
    // then that signal will be visible only after the payload of this put as well as
    // the payloads of preceding puts on this netContext to the same peer are settled.
    typename RemoteAction = mcclGin_None, // one of mcclGin_{None|SignalInc|SignalAdd|SignalSet}
    // Action to take locally when source has been consumed.
    typename LocalAction = mcclGin_None, // one of mcclGin_{None|CounterInc}
    // Set of threads participating in this put. Must be a subset of Coop.
    typename Coop = mcclCoopThread,
    // Optional smem descriptor space to use. Either mcclGin_{None|DescriptorSmem}
    typename DescriptorSmem = mcclGin_None,
    typename SegmentType = mcclGin_SegmentDevice
  >
  MCCL_DEVICE_INLINE void put(
    mcclTeam, int peer,
    mcclWindow_t dstWnd, size_t dstOffset,
    mcclWindow_t srcWnd, size_t srcOffset, size_t bytes,
    RemoteAction remoteAction = mcclGin_None{},
    LocalAction localAction = mcclGin_None{},
    Coop coop = mcclCoopThread{},
    DescriptorSmem descriptor = mcclGin_None{},
    musa::thread_scope alreadyReleased = musa::thread_scope_thread,
    musa::thread_scope expected_scope = musa::thread_scope_device,
    SegmentType segmentType = mcclGin_SegmentDevice{}
  ) const;


  template<
    typename T,
    // Action to take on peer when put completes. If a signalling action is used
    // then that signal will be visible only after the payload of this put as well as
    // the payloads of preceding puts on this context to the same peer are settled.
    typename RemoteAction = mcclGin_None, // one of mcclGin_{None|SignalInc|SignalAdd|SignalSet}
    // Action to take locally when source has been consumed.
    typename LocalAction = mcclGin_None, // one of mcclGin_{None|CounterInc}
    // Set of threads participating in this put. Must be a subset of Coop.
    typename Coop = mcclCoopThread,
    // Optional smem descriptor space to use. Either mcclGin_{None|DescriptorSmem}
    typename DescriptorSmem = mcclGin_None,
    typename SegmentType = mcclGin_SegmentDevice
  >
  MCCL_DEVICE_INLINE void put(
    mcclTeam, int peer,
    mcclSymPtr<T> dstElts, mcclSymPtr<T> srcElts, size_t nElts,
    RemoteAction remoteAction = mcclGin_None{},
    LocalAction localAction = mcclGin_None{},
    Coop coop = mcclCoopThread{},
    DescriptorSmem descriptor = mcclGin_None{},
    musa::thread_scope alreadyReleased = musa::thread_scope_thread,
    musa::thread_scope expected_scope = musa::thread_scope_device,
    SegmentType segmentType = mcclGin_SegmentDevice{}
  ) const;

  template<
    typename T, // requires sizeof(T) <= 8
    // See put() for all template arguments.
    typename RemoteAction = mcclGin_None,
    typename Coop = mcclCoopThread,
    typename DescriptorSmem = mcclGin_None
  >
  MCCL_DEVICE_INLINE void putValue(
    mcclTeam, int peer,
    mcclWindow_t dstWnd, size_t dstOffset, T value,
    RemoteAction remoteAction = mcclGin_None{},
    Coop coop = mcclCoopThread{},
    DescriptorSmem descriptor = mcclGin_None{},
    musa::thread_scope alreadyReleased = musa::thread_scope_thread,
    musa::thread_scope expected_scope = musa::thread_scope_device
  ) const;

  template<
    typename T, // requires sizeof(T) <= 8
    // See put() for all template arguments.
    typename RemoteAction = mcclGin_None,
    typename Coop = mcclCoopThread,
    typename DescriptorSmem = mcclGin_None
  >
  MCCL_DEVICE_INLINE void putValue(
    mcclTeam, int peer,
    mcclSymPtr<T> dst, T value,
    RemoteAction remoteAction = mcclGin_None{},
    Coop coop = mcclCoopThread{},
    DescriptorSmem descriptor = mcclGin_None{},
    musa::thread_scope alreadyReleased = musa::thread_scope_thread,
    musa::thread_scope expected_scope = musa::thread_scope_device
  ) const;

  template<typename RemoteAction,
           typename Coop = mcclCoopThread,
           typename DescriptorSmem = mcclGin_None>
  MCCL_DEVICE_INLINE void signal(
    mcclTeam, int peer, RemoteAction remoteAction,
    Coop coop = mcclCoopThread(),
    DescriptorSmem descriptor = mcclGin_None{},
    musa::thread_scope alreadyReleased = musa::thread_scope_thread,
    musa::thread_scope expected_scope = musa::thread_scope_device
  ) const;

  template <typename Coop = mcclCoopThread>
  MCCL_DEVICE_INLINE void flushAsync(mcclTeam team, uint32_t peer, mcclGinRequest_t* outRequest,
                                     Coop coop = mcclCoopThread{}) const;

  template <typename Coop = mcclCoopThread, typename DescriptorSmem = mcclGin_None>
  MCCL_DEVICE_INLINE void wait(mcclGinRequest_t& request, Coop coop = mcclCoopThread{},
                               DescriptorSmem descriptor = mcclGin_None{},
                               musa::memory_order ord = musa::memory_order_acquire) const;

  template<typename Coop>
  MCCL_DEVICE_INLINE void flush(Coop, musa::memory_order ord = musa::memory_order_acquire) const;

  // Counter and signal wait use "rolling" comparison logic of a given bit-width
  // such that unsigned overflow does not disturb the property that: x < x+1.
  //
  // bool rolling_less_equal(uint64_t a, uint64_t b, int bits) {
  //   uint64_t m = uint64_t(-1)>>(64-bits);
  //   return ((b-a) & m) <= (m>>1);
  // }
  //
  // The condition waited for is that the supplied value is rolling_less_equal
  // to the internal value.
  //
  // Counters are restricted to using a maximum of 56 bits despite that being fewer
  // than a uint64_t can carry.

  MCCL_DEVICE_INLINE uint64_t readCounter(mcclGinCounter_t counter, int bits=56, musa::memory_order ord = musa::memory_order_acquire) const;

  template<typename Coop>
  MCCL_DEVICE_INLINE void waitCounter(Coop, mcclGinCounter_t counter, uint64_t least, int bits=56, musa::memory_order ord = musa::memory_order_acquire) const;

  // Each signal has a dedicated "shadow" which the user is free to manipulate for
  // any reason. The only calls which manipulate the shadow are `increaseSignalShadow`
  // and `resetSignal`.
  MCCL_DEVICE_INLINE uint64_t* getSignalShadowPtr(mcclGinSignal_t signal) const;
  MCCL_DEVICE_INLINE void increaseSignalShadow(mcclGinSignal_t signal, uint64_t delta) const;

  // Returns current value of signal with all but bottom bits set to zero.
  MCCL_DEVICE_INLINE uint64_t readSignal(mcclGinSignal_t signal, int bits=64, musa::memory_order ord = musa::memory_order_acquire) const;

  // Wait for signal to meet or exceed value.
  template<typename Coop>
  MCCL_DEVICE_INLINE void waitSignal(Coop, mcclGinSignal_t signal, uint64_t least, int bits=64, musa::memory_order ord = musa::memory_order_acquire) const;

  // Wait for signal to meet or exceed shadow value.
  template<typename Coop>
  MCCL_DEVICE_INLINE void waitSignalMeetShadow(Coop, mcclGinSignal_t signal, int bits=64, musa::memory_order ord = musa::memory_order_acquire) const;

  // Wait until signal exceeds shadow by `leastDelta` (typically 1), updates shadow
  // with latest value, and returns with `before` equal to previous shadow value
  // and `delta` equal to difference.
  template<typename Coop, typename Uint>
  MCCL_DEVICE_INLINE void waitSignalFollowShadow(Coop, mcclGinSignal_t signal, Uint leastDelta, Uint* before, Uint* delta, int bits=64, musa::memory_order ord = musa::memory_order_acquire) const;

  // Sets to zero. May not race with concurrent modifications to counter.
  MCCL_DEVICE_INLINE void resetCounter(mcclGinCounter_t counter) const;
  // Sets signal and shadow to zero. May not race with concurrent modifcations to signal.
  MCCL_DEVICE_INLINE void resetSignal(mcclGinSignal_t signal) const;

  //////////////////////////////////////////////////////////////////////////////
  // internal:

  void* _ginHandle;
  uint64_t* _signalShadows;

  MCCL_DEVICE_INLINE mcclGinCtx_M<backendMask> _makeCtx() const;
};
#endif

#endif // _MCCL_DEVICE_GIN_SESSION_H_
