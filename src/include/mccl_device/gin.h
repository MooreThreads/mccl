/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _MCCL_DEVICE_GIN_SESSION_H_
#define _MCCL_DEVICE_GIN_SESSION_H_
#include "core.h"
#if __cplusplus
#include "gin/gin_device_common.h"
#endif

#if __cplusplus
struct mcclGinCtx; // Definition in mccl_device/gin/gin_device_host_common.h
template <unsigned>
struct mcclGinCtx_M; // ...

struct mcclGinDescriptorSmem; // A type user allocates in __shared__ memory

// Used as completion actions for mcclGinSession::put
struct mcclGin_None {};

// Strong VA signal: visibility implies all preceding puts are settled.
struct mcclGin_StrongVASignalInc {
  mcclWindow_t signalWindow;
  size_t signalOffset;
};
// Weak VA signal: guarantees only the bundled put is settled.
struct mcclGin_WeakVASignalInc {
  mcclWindow_t signalWindow;
  size_t signalOffset;
};
// Deprecated: use mcclGin_StrongVASignalInc or mcclGin_WeakVASignalInc.
struct mcclGin_VASignalInc {
  mcclWindow_t signalWindow;
  size_t signalOffset;
};

// Strong VA add signal: visibility implies all preceding puts are settled.
struct mcclGin_StrongVASignalAdd {
  mcclWindow_t signalWindow;
  size_t signalOffset;
  uint64_t value;
};
// Weak VA add signal: guarantees only the bundled put is settled.
struct mcclGin_WeakVASignalAdd {
  mcclWindow_t signalWindow;
  size_t signalOffset;
  uint64_t value;
};
// Deprecated: use mcclGin_StrongVASignalAdd or mcclGin_WeakVASignalAdd.
struct mcclGin_VASignalAdd {
  mcclWindow_t signalWindow;
  size_t signalOffset;
  uint64_t value;
};

// Strong add signal: visibility implies all preceding puts are settled.
struct mcclGin_StrongSignalAdd {
  mcclGinSignal_t signal;
  uint64_t value;
};
// Weak add signal: guarantees only the bundled put is settled.
struct mcclGin_WeakSignalAdd {
  mcclGinSignal_t signal;
  uint64_t value;
};
// Deprecated: use mcclGin_StrongSignalAdd or mcclGin_WeakSignalAdd.
struct mcclGin_SignalAdd {
  mcclGinSignal_t signal;
  uint64_t value;
};

// Strong signal: visibility implies all preceding puts are settled.
// Inc may not be mixed with other signal operators without an intervening reset().
struct mcclGin_StrongSignalInc {
  mcclGinSignal_t signal;
};

// Weak signal: guarantees only the bundled put is settled.
// Inc may not be mixed with other signal operators without an
// intervening reset().
struct mcclGin_WeakSignalInc {
  mcclGinSignal_t signal;
};

// Deprecated: use mcclGin_StrongSignalInc or mcclGin_WeakSignalInc explicitly.
struct mcclGin_SignalInc {
  mcclGinSignal_t signal;
};

// Support deferred:
// struct mcclGin_SignalSet { mcclGinSignal_t signal; uint64_t value; };

// Deprecated: use mcclGin_WeakCounterInc.
struct mcclGin_CounterInc {
  mcclGinCounter_t counter;
};

// Weak counter increment: only guarantees that the bundled put is locally complete.
struct mcclGin_WeakCounterInc {
  mcclGinCounter_t counter;
};

struct mcclGin_DescriptorSmem {
  mcclGinDescriptorSmem* descriptor;
};

// Segment type tags describe the composition of a buffer's physical cuMem segments.
struct mcclGin_SegmentDevice {};       // all segments are device-backed
struct mcclGin_SegmentMixed {}; // mix of HOST_NUMA and device-backed segments
struct mcclGin_SegmentHostNuma {};     // all segments are HOST_NUMA (CPU-backed)

// C API counterpart of the segment type tags above.
typedef enum mcclGinSegmentType {
  mcclGinSegmentTypeDevice = 0,
  mcclGinSegmentTypeMixed = 1,
  mcclGinSegmentTypeHostNuma = 2,
} mcclGinSegmentType_t;

template <unsigned backendMask, bool ringOnlySubmission = false>
struct mcclGin_BackendMask;

template <mcclNetDeviceType backend, bool ringOnlySubmission = false>
using mcclGin_BackendOne = mcclGin_BackendMask<(1u << (int)backend), ringOnlySubmission>;

using mcclGin = mcclGin_BackendMask<MCCL_GIN_BACKEND_MASK_ALL>;
using mcclGinRingOnly = mcclGin_BackendMask<MCCL_GIN_BACKEND_MASK_ALL, true>;

#endif

#ifdef __MUSACC__
struct mcclGin_C {
  mcclDevComm const& comm;
  uint32_t nConnections:8, connectionId:8, _ginBackend:8;
  uint32_t contextId;
  mcclGinResourceSharingMode resourceSharingMode;

  //////////////////////////////////////////////////////////////////////////////
  // internal:
  void* _ginHandle;
  uint64_t* _signalShadows;
  unsigned backendMask;

  MCCL_DEVICE_INLINE mcclGin_C(mcclDevComm const& comm_, unsigned backendMask_, int contextIndex,
                               mcclGinResourceSharingMode resourceSharingMode_ = MCCL_GIN_RESOURCE_SHARING_GPU);
};

// Helper init function that wraps placement new
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGin_C_init(mcclGin_C* net, unsigned backendMask, mcclDevComm const& comm,
                                                        int contextIndex);

// Helper init function with explicit resource sharing mode.
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGin_C_initWithResourceSharingMode(
  mcclGin_C* net, unsigned backendMask, mcclDevComm const& comm, int contextIndex,
  mcclGinResourceSharingMode resourceSharingMode);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinPut(
  mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset, mcclWindow_t srcWin, size_t srcOffset,
  size_t bytes, bool isSignal, mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp, uint64_t signalOpArg,
  bool isCounter, mcclGinCounter_t counterId, mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
  musa::thread_scope givenRelease, musa::thread_scope requiredRelease);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinPut_v2(
  mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset, mcclWindow_t srcWin, size_t srcOffset,
  size_t bytes, bool isSignal, mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp, uint64_t signalOpArg,
  bool isCounter, mcclGinCounter_t counterId, mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
  musa::thread_scope givenRelease, musa::thread_scope requiredRelease, uint32_t optFlags);

// Full C API counterpart of mcclGin::put. Unlike mcclGinPut_v2, this entry point can express VA and strong signals and
// handles windows containing HOST_NUMA segments.
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinPut_v3(
  mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset, mcclWindow_t srcWin, size_t srcOffset,
  size_t bytes, mcclGinSignalType signalType, mcclWindow_t signalWin, size_t signalOffset, mcclGinSignal_t signalId,
  bool isStrong, mcclGinSignalOp_t signalOp, uint64_t signalOpArg, bool isCounter, mcclGinCounter_t counterId,
  mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor, musa::thread_scope givenRelease,
  musa::thread_scope requiredRelease, uint32_t optFlags, mcclGinSegmentType_t segmentType);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinPutValue(
  mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset, uint64_t value, size_t size,
  bool isSignal, mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp, uint64_t signalOpArg, mcclCoopAny coop,
  bool isDescriptor, mcclGinDescriptorSmem* descriptor, musa::thread_scope givenRelease,
  musa::thread_scope requiredRelease);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinPutValue_v2(
  mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset, uint64_t value, size_t size,
  bool isSignal, mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp, uint64_t signalOpArg, mcclCoopAny coop,
  bool isDescriptor, mcclGinDescriptorSmem* descriptor, musa::thread_scope givenRelease,
  musa::thread_scope requiredRelease, uint32_t optFlags);

// Full C API counterpart of mcclGin::putValue with explicit indexed/VA and strong/weak signal selection.
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinPutValue_v3(
  mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t dstWin, size_t dstOffset, uint64_t value, size_t size,
  mcclGinSignalType signalType, mcclWindow_t signalWin, size_t signalOffset, mcclGinSignal_t signalId, bool isStrong,
  mcclGinSignalOp_t signalOp, uint64_t signalOpArg, mcclCoopAny coop, bool isDescriptor,
  mcclGinDescriptorSmem* descriptor, musa::thread_scope givenRelease, musa::thread_scope requiredRelease,
  uint32_t optFlags);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinGet(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t remoteWnd,
                                                    size_t remoteOffset, mcclWindow_t localWnd, size_t localOffset,
                                                    size_t bytes, mcclCoopAny coop, bool isDescriptor,
                                                    mcclGinDescriptorSmem* descriptor, uint32_t optFlags);

// Full C API counterpart of mcclGin::get with explicit segment type selection.
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinGet_v2(mcclGin_C* net, mcclTeam team, int peer, mcclWindow_t remoteWnd,
                                                       size_t remoteOffset, mcclWindow_t localWnd, size_t localOffset,
                                                       size_t bytes, mcclCoopAny coop, bool isDescriptor,
                                                       mcclGinDescriptorSmem* descriptor, uint32_t optFlags,
                                                       mcclGinSegmentType_t segmentType);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinSignal(
  mcclGin_C* net, mcclTeam team, int peer, bool isSignal, mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp,
  uint64_t signalOpArg, mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
  musa::thread_scope givenRelease, musa::thread_scope requiredRelease);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinSignal_v2(
  mcclGin_C* net, mcclTeam team, int peer, bool isSignal, mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp,
  uint64_t signalOpArg, mcclCoopAny coop, bool isDescriptor, mcclGinDescriptorSmem* descriptor,
  musa::thread_scope givenRelease, musa::thread_scope requiredRelease, uint32_t optFlags);

// Full C API counterpart of mcclGin::signal with explicit indexed/VA and strong/weak signal selection.
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinSignal_v3(
  mcclGin_C* net, mcclTeam team, int peer, mcclGinSignalType signalType, mcclWindow_t signalWin, size_t signalOffset,
  mcclGinSignal_t signalId, bool isStrong, mcclGinSignalOp_t signalOp, uint64_t signalOpArg, mcclCoopAny coop,
  bool isDescriptor, mcclGinDescriptorSmem* descriptor, musa::thread_scope givenRelease,
  musa::thread_scope requiredRelease, uint32_t optFlags);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinFlush(mcclGin_C* net, mcclCoopAny coop, musa::memory_order ord);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinFlush_v2(mcclGin_C* net, mcclCoopAny coop, musa::memory_order ord,
                                                         bool isDescriptor, mcclGinDescriptorSmem* descriptor);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE mcclResult_t mcclGinFlushTimeout(mcclGin_C* net, mcclCoopAny coop,
                                                                     musa::memory_order ord, bool isDescriptor,
                                                                     mcclGinDescriptorSmem* descriptor,
                                                                     uint64_t timeoutCycles);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinFlushAsync(mcclGin_C* net, mcclTeam team, uint32_t peer,
                                                           mcclGinRequest_t* outRequest, mcclCoopAny coop,
                                                           uint32_t optFlags, bool isDescriptor,
                                                           mcclGinDescriptorSmem* descriptor);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinWait(mcclGin_C* net, mcclGinRequest_t* request, mcclCoopAny coop,
                                                     bool isDescriptor, mcclGinDescriptorSmem* descriptor,
                                                     musa::memory_order ord);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE mcclResult_t mcclGinWaitTimeout(mcclGin_C* net, mcclGinRequest_t* request,
                                                                    mcclCoopAny coop, bool isDescriptor,
                                                                    mcclGinDescriptorSmem* descriptor,
                                                                    musa::memory_order ord, uint64_t timeoutCycles);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE uint64_t mcclGinReadCounter(mcclGin_C* net, mcclGinCounter_t counter, int bits,
                                                                musa::memory_order ord);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinWaitCounter(mcclGin_C* net, mcclCoopAny coop, mcclGinCounter_t counter,
                                                            uint64_t least, int bits, musa::memory_order ord);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE mcclResult_t mcclGinWaitCounterTimeout(mcclGin_C* net, mcclCoopAny coop,
                                                                           mcclGinCounter_t counter, uint64_t least,
                                                                           int bits, musa::memory_order ord,
                                                                           uint64_t timeoutCycles);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinResetCounter(mcclGin_C* net, mcclGinCounter_t counter);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE uint64_t* mcclGinGetSignalShadowPtr(mcclGin_C* net, mcclGinSignal_t signal);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinIncreaseSignalShadow(mcclGin_C* net, mcclGinSignal_t signal,
                                                                     uint64_t delta);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE uint64_t mcclGinReadSignal(mcclGin_C* net, mcclGinSignal_t signal, int bits,
                                                               musa::memory_order ord);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE uint64_t mcclGinReadSignalVA(mcclGin_C* net, mcclWindow_t signalWindow,
                                                                 size_t signalOffset, int bits, musa::memory_order ord);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinWaitSignal(mcclGin_C* net, mcclCoopAny coop, mcclGinSignal_t signal,
                                                           uint64_t least, int bits, musa::memory_order ord);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE mcclResult_t mcclGinWaitSignalTimeout(mcclGin_C* net, mcclCoopAny coop,
                                                                          mcclGinSignal_t signal, uint64_t least,
                                                                          int bits, musa::memory_order ord,
                                                                          uint64_t timeoutCycles);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinWaitSignalVA(mcclGin_C* net, mcclCoopAny coop,
                                                             mcclWindow_t signalWindow, size_t signalOffset,
                                                             uint64_t least, int bits, musa::memory_order ord);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE mcclResult_t mcclGinWaitSignalTimeoutVA(
  mcclGin_C* net, mcclCoopAny coop, mcclWindow_t signalWindow, size_t signalOffset, uint64_t least, int bits,
  musa::memory_order ord, uint64_t timeoutCycles);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinWaitSignalMeetShadow(
  mcclGin_C* net, mcclCoopAny coop, mcclGinSignal_t signal, int bits, musa::memory_order ord);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinWaitSignalFollowShadow(mcclGin_C* net, mcclCoopAny coop,
                                                                       mcclGinSignal_t signal, uint64_t leastDelta,
                                                                       uint64_t* before, uint64_t* delta, int bits,
                                                                       musa::memory_order ord);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinResetSignal(mcclGin_C* net, mcclGinSignal_t signal);

MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void mcclGinResetSignalVA(mcclGin_C* net, mcclWindow_t signalWindow,
                                                              size_t signalOffset);

template <unsigned backendMask, bool ringOnlySubmission>
struct mcclGin_BackendMask {
  static constexpr bool ringOnly = ringOnlySubmission;
  mcclDevComm const& comm;
  uint32_t nConnections:8, connectionId:8, _ginBackend:8;
  uint32_t contextId;
  // Runtime-selected resource sharing mode for this context.
  mcclGinResourceSharingMode resourceSharingMode;

  // Loads GIN context into registers. Each context has one QP per peer.
  MCCL_DEVICE_INLINE mcclGin_BackendMask(
    mcclDevComm const&, int contextIndex,
    mcclGinResourceSharingMode resourceSharingMode_ = MCCL_GIN_RESOURCE_SHARING_GPU);

  MCCL_DEVICE_INLINE bool _supportsStrongSignal() const;

  template <typename Coop = mcclCoopThread, typename DescriptorSmem = mcclGin_None>
  MCCL_DEVICE_INLINE void flushAsync(mcclTeam team, uint32_t peer, mcclGinRequest_t* outRequest,
                                     Coop coop = mcclCoopThread{}, uint32_t optFlags = mcclGinOptFlagsDefault,
                                     DescriptorSmem descriptor = mcclGin_None{}) const;

  template <typename Coop = mcclCoopThread, typename DescriptorSmem = mcclGin_None>
  MCCL_DEVICE_INLINE void wait(mcclGinRequest_t& outRequest, Coop coop = mcclCoopThread{},
                               DescriptorSmem descriptor = mcclGin_None{},
                               musa::memory_order ord = musa::memory_order_acquire) const;

  template <typename Coop = mcclCoopThread, typename DescriptorSmem = mcclGin_None>
  MCCL_DEVICE_INLINE mcclResult_t wait(mcclGinRequest_t& outRequest, Coop coop, DescriptorSmem descriptor,
                                       musa::memory_order ord, uint64_t timeoutCycles) const;

  template <typename Coop = mcclCoopThread, typename DescriptorSmem = mcclGin_None,
            typename SegmentType = mcclGin_SegmentDevice>
  MCCL_DEVICE_INLINE void get(mcclTeam, int peer, mcclWindow_t remoteWnd, size_t remoteOffset, mcclWindow_t localWnd,
                              size_t localOffset, size_t bytes, Coop coop = mcclCoopThread{},
                              DescriptorSmem descriptor = mcclGin_None{}, uint32_t optFlags = mcclGinOptFlagsDefault,
                              SegmentType bufType = mcclGin_SegmentDevice{}) const;

  template <
    // Action to take on peer when put completes.
    // For strong signals: guarantees this put AND all
    // preceding puts on this context to the same peer are settled.
    // For weak signals: only guarantees the bundled put is settled.
    typename RemoteAction = mcclGin_None, // one of mcclGin_{None|StrongVASignal[Inc|Add]|WeakVASignal[Inc|Add],
                                          // StrongSignal[Inc|Add]|WeakSignal[Inc|Add]}
    // Action to take locally when source has been consumed.
    typename LocalAction = mcclGin_None, // one of mcclGin_{None|WeakCounterInc}
    // Set of threads participating in this put. Must be a subset of Coop.
    typename Coop = mcclCoopThread,
    // Optional smem descriptor space to use. Either mcclGin_{None|DescriptorSmem}
    typename DescriptorSmem = mcclGin_None,
    // Use mcclGin_SegmentMixed or mcclGin_SegmentHostNuma when the VA contains
    // CPU-backed (HOST_NUMA) segments
    typename SegmentType = mcclGin_SegmentDevice>
  MCCL_DEVICE_INLINE void put(
    mcclTeam, int peer, mcclWindow_t dstWnd, size_t dstOffset, mcclWindow_t srcWnd, size_t srcOffset, size_t bytes,
    RemoteAction remoteAction = mcclGin_None{}, LocalAction localAction = mcclGin_None{}, Coop coop = mcclCoopThread{},
    DescriptorSmem descriptor = mcclGin_None{}, musa::thread_scope givenRelease = musa::thread_scope_thread,
    musa::thread_scope requiredRelease = musa::thread_scope_device, uint32_t optFlags = mcclGinOptFlagsDefault,
    SegmentType bufType = mcclGin_SegmentDevice{}) const;

  template <
    typename T,
    // Action to take on peer when put completes.
    // For strong signals: guarantees this put AND all preceding puts on this context to the same peer are settled.
    // For weak signals: only guarantees the bundled put is settled.
    typename RemoteAction = mcclGin_None, // one of mcclGin_{None|StrongVASignal[Inc|Add]|WeakVASignal[Inc|Add],
                                          // StrongSignal[Inc|Add]|WeakSignal[Inc|Add]}
    // Action to take locally when source has been consumed.
    typename LocalAction = mcclGin_None, // one of mcclGin_{None|mcclGin_WeakCounterInc}
    // Set of threads participating in this put. Must be a subset of Coop.
    typename Coop = mcclCoopThread,
    // Optional smem descriptor space to use. Either mcclGin_{None|DescriptorSmem}
    typename DescriptorSmem = mcclGin_None,
    // One of mcclGin_{SegmentDevice|SegmentMixed|SegmentHostNuma}; use a non-Device tag when the VA contains
    // CPU-backed (HOST_NUMA) segments
    typename SegmentType = mcclGin_SegmentDevice>
  MCCL_DEVICE_INLINE void put(mcclTeam, int peer, mcclSymPtr<T> dstElts, mcclSymPtr<T> srcElts, size_t nElts,
                              RemoteAction remoteAction = mcclGin_None{}, LocalAction localAction = mcclGin_None{},
                              Coop coop = mcclCoopThread{}, DescriptorSmem descriptor = mcclGin_None{},
                              musa::thread_scope givenRelease = musa::thread_scope_thread,
                              musa::thread_scope requiredRelease = musa::thread_scope_device,
                              uint32_t optFlags = mcclGinOptFlagsDefault,
                              SegmentType bufType = mcclGin_SegmentDevice{}) const;

  template <typename T, // requires sizeof(T) <= 8
    // See put() for all template arguments.
            typename RemoteAction = mcclGin_None, typename Coop = mcclCoopThread,
            typename DescriptorSmem = mcclGin_None>
  MCCL_DEVICE_INLINE void putValue(mcclTeam, int peer, mcclWindow_t dstWnd, size_t dstOffset, T value,
                                   RemoteAction remoteAction = mcclGin_None{}, Coop coop = mcclCoopThread{},
                                   DescriptorSmem descriptor = mcclGin_None{},
                                   musa::thread_scope givenRelease = musa::thread_scope_thread,
                                   musa::thread_scope requiredRelease = musa::thread_scope_device,
                                   uint32_t optFlags = mcclGinOptFlagsDefault) const;

  template <typename T, // requires sizeof(T) <= 8
    // See put() for all template arguments.
            typename RemoteAction = mcclGin_None, typename Coop = mcclCoopThread,
            typename DescriptorSmem = mcclGin_None>
  MCCL_DEVICE_INLINE void putValue(mcclTeam, int peer, mcclSymPtr<T> dst, T value,
                                   RemoteAction remoteAction = mcclGin_None{}, Coop coop = mcclCoopThread{},
                                   DescriptorSmem descriptor = mcclGin_None{},
                                   musa::thread_scope givenRelease = musa::thread_scope_thread,
                                   musa::thread_scope requiredRelease = musa::thread_scope_device,
                                   uint32_t optFlags = mcclGinOptFlagsDefault) const;

  template <typename RemoteAction, typename Coop = mcclCoopThread, typename DescriptorSmem = mcclGin_None>
  MCCL_DEVICE_INLINE void signal(mcclTeam, int peer, RemoteAction remoteAction, Coop coop = mcclCoopThread(),
                                 DescriptorSmem descriptor = mcclGin_None{},
                                 musa::thread_scope givenRelease = musa::thread_scope_thread,
                                 musa::thread_scope requiredRelease = musa::thread_scope_device,
                                 uint32_t optFlags = mcclGinOptFlagsDefault) const;

  // All source buffers from put's from any thread in this coop will be safe to reuse.
  // Flush does not guarantee that data has settled in remote memory.
  template <typename Coop, typename DescriptorSmem = mcclGin_None>
  MCCL_DEVICE_INLINE void flush(Coop coop, musa::memory_order ord = musa::memory_order_acquire,
                                DescriptorSmem descriptor = mcclGin_None{}) const;

  template <typename Coop, typename DescriptorSmem = mcclGin_None>
  MCCL_DEVICE_INLINE mcclResult_t flush(Coop coop, musa::memory_order ord, DescriptorSmem descriptor,
                                        uint64_t timeoutCycles) const;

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

  MCCL_DEVICE_INLINE uint64_t readCounter(mcclGinCounter_t counter, int bits = 56,
                                          musa::memory_order ord = musa::memory_order_acquire) const;

  template <typename Coop>
  MCCL_DEVICE_INLINE void waitCounter(Coop, mcclGinCounter_t counter, uint64_t least, int bits = 56,
                                      musa::memory_order ord = musa::memory_order_acquire) const;

  template <typename Coop>
  MCCL_DEVICE_INLINE mcclResult_t waitCounter(Coop, mcclGinCounter_t counter, uint64_t least, int bits,
                                              musa::memory_order ord, uint64_t timeoutCycles) const;

  // Each signal has a dedicated "shadow" which the user is free to manipulate for
  // any reason. The only calls which manipulate the shadow are `increaseSignalShadow`
  // and `resetSignal`.
  MCCL_DEVICE_INLINE uint64_t* getSignalShadowPtr(mcclGinSignal_t signal) const;
  MCCL_DEVICE_INLINE void increaseSignalShadow(mcclGinSignal_t signal, uint64_t delta) const;

  // Returns current value of signal with all but bottom bits set to zero.
  MCCL_DEVICE_INLINE uint64_t readSignal(mcclGinSignal_t signal, int bits = 64,
                                         musa::memory_order ord = musa::memory_order_acquire) const;

  // Returns current value of VA signal at given window and offset with all but bottom bits set to zero.
  MCCL_DEVICE_INLINE uint64_t readSignal(mcclWindow_t signalWindow, size_t signalOffset, int bits = 64,
                                         musa::memory_order ord = musa::memory_order_acquire) const;

  // Wait for signal to meet or exceed value.
  template <typename Coop>
  MCCL_DEVICE_INLINE void waitSignal(Coop, mcclGinSignal_t signal, uint64_t least, int bits = 64,
                                     musa::memory_order ord = musa::memory_order_acquire) const;

  template <typename Coop>
  MCCL_DEVICE_INLINE mcclResult_t waitSignal(Coop, mcclGinSignal_t signal, uint64_t least, int bits,
                                             musa::memory_order ord, uint64_t timeoutCycles) const;

  // Wait for VA signal at given window and offset to meet or exceed value.
  template <typename Coop>
  MCCL_DEVICE_INLINE void waitSignal(Coop, mcclWindow_t signalWindow, size_t signalOffset, uint64_t least,
                                     int bits = 64, musa::memory_order ord = musa::memory_order_acquire) const;

  template <typename Coop>
  MCCL_DEVICE_INLINE mcclResult_t waitSignal(Coop, mcclWindow_t signalWindow, size_t signalOffset, uint64_t least,
                                             int bits, musa::memory_order ord, uint64_t timeoutCycles) const;

  // Wait for signal to meet or exceed shadow value.
  template <typename Coop>
  MCCL_DEVICE_INLINE void waitSignalMeetShadow(Coop, mcclGinSignal_t signal, int bits = 64,
                                               musa::memory_order ord = musa::memory_order_acquire) const;

  // Wait until signal exceeds shadow by `leastDelta` (typically 1), updates shadow
  // with latest value, and returns with `before` equal to previous shadow value
  // and `delta` equal to difference.
  template <typename Coop, typename Uint>
  MCCL_DEVICE_INLINE void waitSignalFollowShadow(Coop, mcclGinSignal_t signal, Uint leastDelta, Uint* before,
                                                 Uint* delta, int bits = 64,
                                                 musa::memory_order ord = musa::memory_order_acquire) const;

  // Sets to zero. May not race with concurrent modifications to counter.
  MCCL_DEVICE_INLINE void resetCounter(mcclGinCounter_t counter) const;
  // Sets signal and shadow to zero. May not race with concurrent modifcations to signal.
  MCCL_DEVICE_INLINE void resetSignal(mcclGinSignal_t signal) const;
  // Resets a VA signal at the given window and offset.
  MCCL_DEVICE_INLINE void resetSignal(mcclWindow_t signalWindow, size_t signalOffset) const;

  // True when the backend flushes all previously-received puts on any received signal, from any peer.
  MCCL_DEVICE_INLINE bool _flushesAllPutsOnAnySignal() const;

  //////////////////////////////////////////////////////////////////////////////
  // internal:

  void* _ginHandle;
  uint64_t* _signalShadows;

  MCCL_DEVICE_INLINE mcclGinCtx_M<backendMask> _makeCtx() const;
};
#endif

#endif // _MCCL_DEVICE_GIN_SESSION_H_
