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

#ifndef _MCCL_GIN_DEVICE_COMMON_H_
#define _MCCL_GIN_DEVICE_COMMON_H_

#include "../net_device.h"
#include "../utility.h"
#include "gin_device_host_common.h"

#if MUSA_VERSION >= 50100 && __MUSA_ARCH__ >= 310
#define MCCL_GIN_HAS_FENCE_ACQUIRE_RELEASE_MTX 1
#endif

#ifndef MCCL_GIN_PROXY_ENABLE
#define MCCL_GIN_PROXY_ENABLE 1
#endif

#ifndef MCCL_GIN_GDAKI_ENABLE
#if MUSA_VERSION >= 40300 && __MUSA_ARCH__ >= 310
#define MCCL_GIN_GDAKI_ENABLE 1
#else
#define MCCL_GIN_GDAKI_ENABLE 0
#endif
#endif

#define MCCL_GIN_BACKEND_MASK_ALL                                               \
  (((MCCL_GIN_PROXY_ENABLE) ? 1u : 0u) << (unsigned)MCCL_NET_DEVICE_GIN_PROXY | \
   ((MCCL_GIN_GDAKI_ENABLE) ? 1u : 0u) << (unsigned)MCCL_NET_DEVICE_GIN_GDAKI)

struct mcclGinCtx {
  mcclNetDeviceType backend;
  int rank;
  int nRanks;
  void* handle;
};

template <unsigned backendMask>
struct mcclGinCtx_M : mcclGinCtx {};

struct mcclGinDescriptorSmem {
  alignas(16) char space[64];
};

#ifdef __MUSACC__
template <mcclNetDeviceType backend>
struct mcclGinApi_Put {
  template <typename Coop, typename SerializeSameWarp>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx, Coop coop, int peer, bool hasWins,
                                      mcclGinWindow_t dstWin, size_t dstOff, mcclGinWindow_t srcWin,
                                      size_t srcOff, size_t bytes, bool hasSignal,
                                      mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasCounter,
                                      mcclGinCounter_t counterId, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor,
                                      SerializeSameWarp,
                                      musa::thread_scope required, musa::thread_scope given);
};

template <mcclNetDeviceType backend>
struct mcclGinApi_Get {
  template <typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx, Coop coop, int peer,
                                      mcclGinWindow_t dstWin, size_t dstOff, mcclGinWindow_t srcWin,
                                      size_t srcOff, size_t bytes, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor,
                                      musa::thread_scope required, musa::thread_scope given);
};

template <mcclNetDeviceType backend>
struct mcclGinApi_PutValue {
  template <typename Coop, typename T, typename SerializeSameWarp>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx, Coop coop, int peer, mcclGinWindow_t dstWin,
                                      size_t dstOff, T srcData, bool hasSignal,
                                      mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor,
                                      SerializeSameWarp,
                                      musa::thread_scope required, musa::thread_scope given);
};

template <mcclNetDeviceType backend>
struct mcclGinApi_GetSignalPtr {
  MCCL_DEVICE_INLINE static uint64_t* call(mcclGinCtx, int peer, mcclGinSignal_t signalId);
};
template <mcclNetDeviceType backend>
struct mcclGinApi_GetCounterPtr {
  MCCL_DEVICE_INLINE static uint64_t* call(mcclGinCtx, int peer, mcclGinCounter_t counterId);
};

template <mcclNetDeviceType backend>
struct mcclGinApi_ResetSignal {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx, mcclGinSignal_t signalId);
};

template <mcclNetDeviceType backend>
struct mcclGinApi_ResetCounter {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx, mcclGinCounter_t counterId);
};

template <mcclNetDeviceType backend>
struct mcclGinApi_FlushAsync {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx, int peer, mcclGinRequest_t* outRequest);
};

template <mcclNetDeviceType backend>
struct mcclGinApi_Wait {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx, mcclGinRequest_t& request, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor, musa::memory_order ord);
};

template <mcclNetDeviceType backend>
struct mcclGinApi_Flush {
  template <typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx, Coop, musa::memory_order ord);
};
#endif

#ifdef __MUSACC__
template <template <mcclNetDeviceType> typename ApiFn, unsigned beMask, typename... Arg>
MCCL_DEVICE_INLINE static decltype(auto) mcclGinCall(mcclGinCtx_M<beMask> ctx, Arg&&... arg) {
  if constexpr ((beMask & (beMask - 1)) == 0) {
#if MCCL_GIN_PROXY_ENABLE
    if constexpr (beMask == (1u << (int)MCCL_NET_DEVICE_GIN_PROXY)) {
      return ApiFn<MCCL_NET_DEVICE_GIN_PROXY>::call(ctx, static_cast<Arg&&>(arg)...);
    }
#endif
#if MCCL_GIN_GDAKI_ENABLE
    if constexpr (beMask == (1u << (int)MCCL_NET_DEVICE_GIN_GDAKI)) {
      return ApiFn<MCCL_NET_DEVICE_GIN_GDAKI>::call(ctx, static_cast<Arg&&>(arg)...);
    }
#endif
    __builtin_unreachable();
  } else {
    switch ((int)ctx.backend) {
#if MCCL_GIN_PROXY_ENABLE
      case (int)MCCL_NET_DEVICE_GIN_PROXY:
        if (!(1 & (beMask >> (int)MCCL_NET_DEVICE_GIN_PROXY))) __builtin_unreachable();
        return ApiFn<MCCL_NET_DEVICE_GIN_PROXY>::call(ctx, static_cast<Arg&&>(arg)...);
#endif
#if MCCL_GIN_GDAKI_ENABLE
      case (int)MCCL_NET_DEVICE_GIN_GDAKI:
        if (!(1 & (beMask >> (int)MCCL_NET_DEVICE_GIN_GDAKI))) __builtin_unreachable();
        return ApiFn<MCCL_NET_DEVICE_GIN_GDAKI>::call(ctx, static_cast<Arg&&>(arg)...);
#endif
      default:
        __builtin_unreachable();
    }
  }
}
#endif

#endif
