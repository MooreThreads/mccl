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

#ifndef _MCCL_DEVICE_GIN_PROXY_H_
#define _MCCL_DEVICE_GIN_PROXY_H_

//#include <config.h>

#include <cstdint>
#include <musa_runtime.h>
#include <cooperative_groups.h>
#include "mccl.h"
#include "mccl_device/utility.h"
#include "../gin_device_host_common.h"
#include "gin_proxy_device_host_common.h"

namespace mccl {
namespace gin {
namespace proxy {

struct mcclGinCpuProxyRequest {
  int peer;
  uint32_t nextGfdIdx;
};
static_assert(sizeof(mcclGinCpuProxyRequest) <= sizeof(mcclGinRequest_t),
              "mcclGinCpuProxyRequest must fit in mcclGinRequest_t");

MCCL_DEVICE_INLINE void waitForGfdComplete(mcclGinProxyGpuCtx_t* proxyCtx, uint32_t pe, uint32_t nextGfdIdx,
                                           musa::memory_order ord) {
  using mccl::utility::loadConst;
  using mccl::utility::rollingLessEq;
  musa::atomic_ref<uint32_t, musa::thread_scope_system> ci(loadConst(&proxyCtx->cis)[pe]);
#pragma unroll 1
  while (!rollingLessEq<uint32_t>(nextGfdIdx, ci.load(ord))) continue;
}

MCCL_DEVICE_INLINE void flush(mcclGinProxyGpuCtx_t* proxyCtx, uint32_t pe, musa::memory_order ord) {
  using mccl::utility::loadConst;
  using mccl::utility::rollingLessEq;
  musa::atomic_ref<uint32_t, musa::thread_scope_system> pi(loadConst(&proxyCtx->pis)[pe]);
  musa::atomic_ref<uint32_t, musa::thread_scope_system> ci(loadConst(&proxyCtx->cis)[pe]);

  // The PI and CI can keep moving because of concurrent threads posting GFDs to this queue, and the CPU consuming them.
  // Therefore, to prevent overflow issues in the while statement, we need to use a special comparison function.
  uint32_t p = pi.load(musa::memory_order_relaxed);
#pragma unroll 1
  while (!rollingLessEq<uint32_t>(p, ci.load(ord))) continue;
  musa::atomic_thread_fence(musa::memory_order_acquire, musa::thread_scope_system);
}


template <typename Coop>
MCCL_DEVICE_INLINE void postGfd(Coop coop, mcclGinProxyGpuCtx_t* proxyCtx, mcclGinProxyGfd_t* gfd,
                                uint32_t pe, uint32_t* gfdIdx = nullptr) {
  using mccl::utility::loadConst;
  musa::atomic_ref<uint32_t, musa::thread_scope_system> pi(loadConst(&proxyCtx->pis)[pe]);
  musa::atomic_ref<uint32_t, musa::thread_scope_system> ci(loadConst(&proxyCtx->cis)[pe]);
  mcclGinProxyGfd_t* q = &loadConst(&proxyCtx->queues)[pe * proxyCtx->queueSize];
  uint32_t queueSize = loadConst(&proxyCtx->queueSize);

  if (coop.thread_rank() == 0) {
    // claim a slot in the gfd queue
    uint32_t idx = pi.fetch_add(1, musa::memory_order_relaxed);
    if (gfdIdx != nullptr) {
      *gfdIdx = idx;
    }
    // wait for credits
    while (queueSize <= idx - ci.load(musa::memory_order_relaxed)) {
    }
    idx &= queueSize - 1;
// 4x16 byte store with the write-through cache hint
#pragma unroll
    for (uint8_t i = 0; i < 4; i++) {
      __stwt((uint4*)&q[idx] + i, ((uint4*)gfd)[i]);
    }
  }
}

template <typename T>
// Descriptor must be at least GWQ_GFD_SIZE bytes and it should be aligned
__device__ __forceinline__ void buildGfd(mcclGinProxyGfd_t* gfd, mcclGinProxyOp_t op, T srcVal,
                                         bool hasInline, size_t srcOff, mcclGinWindow_t srcHandle,
                                         size_t dstOff, mcclGinWindow_t dstHandle, size_t size,
                                         mcclGinCounter_t counterId, mcclGinSignal_t signalId,
                                         uint64_t signalVal) {
  gfd->qword[mcclGinProxyGfdHeader].header.flag = 1;
  gfd->qword[mcclGinProxyGfdHeader].header.op = op;
  gfd->qword[mcclGinProxyGfdHeader].header.size = (uint64_t)size;

  if (hasInline) {
    gfd->qword[mcclGinProxyGfdInlineLow].inlineLow.flag = 1;
    gfd->qword[mcclGinProxyGfdInlineLow].inlineLow.inlineValLow = (uint32_t)srcVal;
    gfd->qword[mcclGinProxyGfdInlineHigh].inlineHigh.flag = 1;
    if (sizeof(T) > 4)
      gfd->qword[mcclGinProxyGfdInlineLow].inlineLow.inlineValLow2 = (uint64_t)srcVal >> 32;
    if (sizeof(T) > 6)
      gfd->qword[mcclGinProxyGfdInlineHigh].inlineHigh.inlineValHigh = (uint64_t)srcVal >> 48;
  } else {
    gfd->qword[mcclGinProxyGfdSrcOff].srcOff.flag = 1;
    gfd->qword[mcclGinProxyGfdSrcOff].srcOff.srcOff = (uint64_t)srcOff;
    gfd->qword[mcclGinProxyGfdSrcHandle].srcHandle.flag = 1;
    gfd->qword[mcclGinProxyGfdSrcHandle].srcHandle.srcHandle = (uint64_t)srcHandle;
  }

  gfd->qword[mcclGinProxyGfdDstOff].dstOff.flag = 1;
  gfd->qword[mcclGinProxyGfdDstOff].dstOff.dstOff = (uint64_t)dstOff;
  gfd->qword[mcclGinProxyGfdDstHandle].dstHandle.flag = 1;
  gfd->qword[mcclGinProxyGfdDstHandle].dstHandle.dstHandle = (uint64_t)dstHandle;

  gfd->qword[mcclGinProxyGfdCompletion].completion.flag = 1;
  gfd->qword[mcclGinProxyGfdCompletion].completion.counterId = (uint16_t)counterId;
  gfd->qword[mcclGinProxyGfdCompletion].completion.signalId = (uint16_t)signalId;

  // The signal value is split between two qwords, as the signal value is a full 64 bits
  gfd->qword[mcclGinProxyGfdCompletion].completion.signalValLow = (uint16_t)signalVal;
  gfd->qword[mcclGinProxyGfdSignalVal].signalVal.flag = 1;
  gfd->qword[mcclGinProxyGfdSignalVal].signalVal.signalValLow2 = (uint16_t)(signalVal >> 16);
  gfd->qword[mcclGinProxyGfdSignalVal].signalVal.signalValHigh = (uint32_t)(signalVal >> 32);

  gfd->qword[mcclGinProxyGfdReserved].flag.v = 1;
}

__device__ __forceinline__ void constructProxyOp(mcclGinProxyOp_t& op, bool hasInline,
                                                 bool hasSignal, mcclGinSignalOp_t signalOp,
                                                 bool hasCounter) {
  op = mcclGinProxyOpPut;
  if (hasInline)
    op = static_cast<mcclGinProxyOp_t>(static_cast<uint8_t>(op) |
                                       static_cast<uint8_t>(mcclGinProxyOpWithInline));
  if (hasCounter)
    op = static_cast<mcclGinProxyOp_t>(static_cast<uint8_t>(op) |
                                       static_cast<uint8_t>(mcclGinProxyOpWithCounter));
  if (hasSignal) {
    switch (signalOp) {
      case mcclGinSignalInc:
        op = static_cast<mcclGinProxyOp_t>(static_cast<uint8_t>(op) |
                                           static_cast<uint8_t>(mcclGinProxyOpWithSignalInc));
        break;
      case mcclGinSignalAdd:
        op = static_cast<mcclGinProxyOp_t>(static_cast<uint8_t>(op) |
                                           static_cast<uint8_t>(mcclGinProxyOpWithSignalAdd));
        break;
      default:
        __builtin_unreachable();
    }
  }
}

__device__ __forceinline__ void constructProxyFlushOp(mcclGinProxyOp_t& op) {
  op = mcclGinProxyOpFlush;
}

template <typename Coop, typename T>
MCCL_DEVICE_INLINE void put(Coop coop, mcclGinProxyGfd_t* gfd, mcclGinProxyGpuCtx_t* proxyCtx,
                            int peer, mcclGinWindow_t dstWnd, size_t dstOff, T srcVal,
                            bool hasInline, mcclGinWindow_t srcWnd, size_t srcOff, size_t bytes,
                            bool hasSignal, mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp,
                            uint64_t signalVal, bool hasCounter, mcclGinCounter_t counterId,
                            musa::thread_scope required, musa::thread_scope given) {
  if ((int)given > (int)musa::thread_scope_system) {
    musa::atomic_thread_fence(musa::memory_order_release, musa::thread_scope_system);
  }
  mcclGinProxyOp_t op;
  constructProxyOp(op, hasInline, hasSignal, signalOp, hasCounter);
  mccl::gin::proxy::buildGfd(gfd, op, srcVal, hasInline, srcOff, srcWnd, dstOff, dstWnd, bytes,
                             hasCounter ? counterId : 0, hasSignal ? signalId : 0, signalVal);
  mccl::gin::proxy::postGfd<Coop>(coop, proxyCtx, gfd, peer);
}
}  // namespace proxy
}  // namespace gin
}  // namespace mccl

template <>
struct mcclGinApi_GetCounterPtr<MCCL_NET_DEVICE_GIN_PROXY> {
  MCCL_DEVICE_INLINE static uint64_t* call(mcclGinCtx ctx, mcclGinCounter_t counterId) {
    mcclGinProxyGpuCtx_t* proxyCtx = (mcclGinProxyGpuCtx_t*)ctx.handle;
    uint64_t* counter = mccl::utility::loadConst(&proxyCtx->counters) + counterId;
    return counter;
  }
};

template <>
struct mcclGinApi_ResetCounter<MCCL_NET_DEVICE_GIN_PROXY> {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, mcclGinCounter_t counterId) {
    mcclGinProxyGpuCtx_t* proxyCtx = (mcclGinProxyGpuCtx_t*)ctx.handle;
    uint64_t* counter = mccl::utility::loadConst(&proxyCtx->counters) + counterId;
    *counter = 0;
  }
};

template <>
struct mcclGinApi_GetSignalPtr<MCCL_NET_DEVICE_GIN_PROXY> {
  MCCL_DEVICE_INLINE static uint64_t* call(mcclGinCtx ctx, mcclGinSignal_t signalId) {
    mcclGinProxyGpuCtx_t* proxyCtx = (mcclGinProxyGpuCtx_t*)ctx.handle;
    uint64_t* signal = mccl::utility::loadConst(&proxyCtx->signals) + signalId;
    return signal;
  }
};

template <>
struct mcclGinApi_ResetSignal<MCCL_NET_DEVICE_GIN_PROXY> {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, mcclGinSignal_t signalId) {
    mcclGinProxyGpuCtx_t* proxyCtx = (mcclGinProxyGpuCtx_t*)ctx.handle;
    uint64_t* signal = mccl::utility::loadConst(&proxyCtx->signals) + signalId;
    *signal = 0;
  }
};

template <>
struct mcclGinApi_FlushAsync<MCCL_NET_DEVICE_GIN_PROXY> {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, int peer, mcclGinRequest_t* outRequest) {
    using mccl::utility::loadConst;
    mccl::gin::proxy::mcclGinCpuProxyRequest* req = reinterpret_cast<mccl::gin::proxy::mcclGinCpuProxyRequest*>(outRequest);
    req->peer = peer;
    mcclGinProxyGpuCtx_t* proxyCtx = (mcclGinProxyGpuCtx_t*)ctx.handle;
    musa::atomic_ref<uint32_t, musa::thread_scope_system> pi(loadConst(&proxyCtx->pis)[peer]);
    req->nextGfdIdx = pi.load(musa::memory_order_relaxed);
  }
};

template <>
struct mcclGinApi_Wait<MCCL_NET_DEVICE_GIN_PROXY> {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, mcclGinRequest_t& request, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor, musa::memory_order ord) {
    (void)hasDescriptor;
    (void)descriptor;
    mccl::gin::proxy::mcclGinCpuProxyRequest& req = reinterpret_cast<mccl::gin::proxy::mcclGinCpuProxyRequest&>(request);
    mcclGinProxyGpuCtx_t* proxyCtx = (mcclGinProxyGpuCtx_t*)ctx.handle;
    mccl::gin::proxy::waitForGfdComplete(proxyCtx, req.peer, req.nextGfdIdx, ord);
    musa::atomic_thread_fence(musa::memory_order_acquire, musa::thread_scope_system);
  }
};

template <>
struct mcclGinApi_Flush<MCCL_NET_DEVICE_GIN_PROXY> {
  template <typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, musa::memory_order ord) {
    mcclGinProxyGpuCtx_t* proxyCtx = (mcclGinProxyGpuCtx_t*)ctx.handle;
#pragma unroll 1
    for (int pe = coop.thread_rank(); pe < ctx.nRanks; pe += coop.size()) {
      mccl::gin::proxy::flush(proxyCtx, pe, ord);
    }
  }
};

template <>
struct mcclGinApi_Put<MCCL_NET_DEVICE_GIN_PROXY> {
  template <typename Coop, typename SerializeSameWarp>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer, bool hasWins,
                                      mcclGinWindow_t dstWin, size_t dstOff, mcclGinWindow_t srcWin,
                                      size_t srcOff, size_t bytes, bool hasSignal,
                                      mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasCounter,
                                      mcclGinCounter_t counterId, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor,
                                      SerializeSameWarp,
                                      musa::thread_scope required, musa::thread_scope given) {
    mcclGinProxyGfd_t tmpDesc;
    mcclGinProxyGfd_t* desc = hasDescriptor ? (mcclGinProxyGfd_t*)descriptor : &tmpDesc;
    mccl::gin::proxy::put<Coop, uint64_t>(
      coop, desc, (mcclGinProxyGpuCtx_t*)ctx.handle, peer, dstWin, dstOff, 0, false, srcWin, srcOff,
      bytes, hasSignal, signalId, signalOp, signalOpArg, hasCounter, counterId, required, given);
  }
};

template <>
struct mcclGinApi_Get<MCCL_NET_DEVICE_GIN_PROXY> {
  template <typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer,
                                      mcclGinWindow_t dstWin, size_t dstOff,
                                      mcclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                      bool hasDescriptor, mcclGinDescriptorSmem* descriptor,
                                      musa::thread_scope alreadyAcquired,
                                      musa::thread_scope expected_scope) {
    if ((int)alreadyAcquired < (int)expected_scope) {
      musa::atomic_thread_fence(musa::memory_order_release, musa::thread_scope_system);
    }
    mcclGinProxyGfd_t tmpDesc;
    mcclGinProxyGfd_t* desc = hasDescriptor ? (mcclGinProxyGfd_t*)descriptor : &tmpDesc;
    mccl::gin::proxy::buildGfd(desc, mcclGinProxyOpGet, uint64_t{0}, false, srcOff, srcWin,
                               dstOff, dstWin, bytes, 0, 0, 0);
    mccl::gin::proxy::postGfd(coop, (mcclGinProxyGpuCtx_t*)ctx.handle, desc, peer);
  }
};

template <>
struct mcclGinApi_PutValue<MCCL_NET_DEVICE_GIN_PROXY> {
  template <typename Coop, typename T, typename SerializeSameWarp>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer, mcclGinWindow_t dstWin,
                                      size_t dstOff, T srcVal, bool hasSignal,
                                      mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor,
                                      SerializeSameWarp,
                                      musa::thread_scope required, musa::thread_scope given) {
    mcclGinProxyGfd_t tmpDesc;
    mcclGinProxyGfd_t* desc = hasDescriptor ? (mcclGinProxyGfd_t*)descriptor : &tmpDesc;
    mccl::gin::proxy::put<Coop, T>(coop, desc, (mcclGinProxyGpuCtx_t*)ctx.handle, peer, dstWin,
                                   dstOff, srcVal, true, nullptr, 0, sizeof(T), hasSignal, signalId,
                                   signalOp, signalOpArg, false, 0, required, given);
  }
};

#endif
