/*************************************************************************
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/
#ifndef MCCL_GIN_DEVICE_API_232_H_
#define MCCL_GIN_DEVICE_API_232_H_
#include "gin_device_api.h"

// Adapt the NCCL 2.32 device API to MCCL's shared signal/counter pools and
// existing GPU-safe submission paths. optFlags are optional optimizations:
// retaining credit checks and submitting immediately satisfies both hints.
MCCL_DEVICE_INLINE mcclGinSignalDescriptor mcclGinPhysicalSignal(mcclGinCtx ctx, mcclGinSignalDescriptor s) {
  if (s.type == MCCL_GIN_SIGNAL_TYPE_INDEXED) s.indexedSignal.signalId += ctx.signalBase;
  return s;
}

template <mcclNetDeviceType backend>
struct mcclGinApi232_Put {
  template <typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer, bool hasWins,
      mcclGinWindow_t dst, size_t dstOff, mcclGinWindow_t src, size_t srcOff, size_t bytes,
      mcclGinSignalDescriptor signal, mcclGinSignalOp_t op, uint64_t value,
      bool hasCounter, mcclGinCounter_t counter, bool hasDescriptor, mcclGinDescriptorSmem* desc,
      musa::thread_scope required, musa::thread_scope given, uint32_t optFlags = 0) {
    if (signal.type == MCCL_GIN_SIGNAL_TYPE_VA && signal.vaSignal.signalWindow == nullptr) return;
    signal = mcclGinPhysicalSignal(ctx, signal);
    counter += ctx.counterBase;
    // Multiple independent leaders can occupy one warp, including type-erased
    // coops. Preserve the develop branch's serialized submission in that case.
    using Serialize = mccl::utility::ValueAsType<bool, true>;
#if MCCL_GIN_GDAKI_ENABLE
    if constexpr (backend == MCCL_NET_DEVICE_GIN_GDAKI) {
      if (ctx.ringOnly) {
        mcclGinApi_Put<backend>::template call<true>(ctx, coop, peer, hasWins, dst, dstOff,
          src, srcOff, bytes, signal, op, value, hasCounter, counter, hasDescriptor, desc,
          Serialize{}, required, given);
        return;
      }
    }
#endif
    mcclGinApi_Put<backend>::call(ctx, coop, peer, hasWins, dst, dstOff, src, srcOff, bytes,
      signal, op, value, hasCounter, counter, hasDescriptor, desc, Serialize{}, required, given);
  }
};

template <mcclNetDeviceType backend>
struct mcclGinApi232_PutValue {
  template <typename Coop, typename T>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer, mcclGinWindow_t dst,
      size_t dstOff, T value, mcclGinSignalDescriptor signal, mcclGinSignalOp_t op,
      uint64_t opArg, bool hasDescriptor, mcclGinDescriptorSmem* desc,
      musa::thread_scope required, musa::thread_scope given, uint32_t optFlags = 0) {
    if (dst == nullptr || (signal.type == MCCL_GIN_SIGNAL_TYPE_VA && signal.vaSignal.signalWindow == nullptr)) return;
    signal = mcclGinPhysicalSignal(ctx, signal);
    using Serialize = mccl::utility::ValueAsType<bool, true>;
#if MCCL_GIN_GDAKI_ENABLE
    if constexpr (backend == MCCL_NET_DEVICE_GIN_GDAKI) {
      if (ctx.ringOnly) {
        mcclGinApi_PutValue<backend>::template call<true>(ctx, coop, peer, dst, dstOff, value,
          signal, op, opArg, hasDescriptor, desc, Serialize{}, required, given);
        return;
      }
    }
#endif
    mcclGinApi_PutValue<backend>::call(ctx, coop, peer, dst, dstOff, value, signal, op,
      opArg, hasDescriptor, desc, Serialize{}, required, given);
  }
};

template <mcclNetDeviceType backend>
struct mcclGinApi232_Get {
  template <typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer,
      mcclGinWindow_t remote, size_t remoteOff, mcclGinWindow_t local, size_t localOff,
      size_t bytes, bool hasDescriptor, mcclGinDescriptorSmem* desc, uint32_t optFlags = 0,
      musa::thread_scope expected = musa::thread_scope_device,
      musa::thread_scope acquired = musa::thread_scope_thread) {
    // Public 2.32 API is remote-source first; the existing transport is local-destination first.
#if MCCL_GIN_GDAKI_ENABLE
    if constexpr (backend == MCCL_NET_DEVICE_GIN_GDAKI) {
      if (ctx.ringOnly) {
        mcclGinApi_Get<backend>::template call<true>(ctx, coop, peer, local, localOff, remote,
          remoteOff, bytes, hasDescriptor, desc, expected, acquired);
        return;
      }
    }
#endif
    mcclGinApi_Get<backend>::call(ctx, coop, peer, local, localOff, remote, remoteOff, bytes,
      hasDescriptor, desc, expected, acquired);
  }
};

template <mcclNetDeviceType backend>
struct mcclGinApi232_GetSignalPtr {
  MCCL_DEVICE_INLINE static mcclGinOffsetPtr call(mcclGinCtx ctx, mcclGinSignal_t id) {
    return {mcclGinApi_GetSignalPtr<backend>::call(ctx, ctx.signalBase + id), 0};
  }
};
template <mcclNetDeviceType backend>
struct mcclGinApi232_GetCounterPtr {
  MCCL_DEVICE_INLINE static mcclGinOffsetPtr call(mcclGinCtx ctx, mcclGinCounter_t id) {
    return {mcclGinApi_GetCounterPtr<backend>::call(ctx, ctx.counterBase + id), 0};
  }
};
template <mcclNetDeviceType backend>
struct mcclGinApi232_ResetSignal {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, mcclGinSignalDescriptor s) {
    mcclGinApi_ResetSignal<backend>::call(ctx, mcclGinPhysicalSignal(ctx, s));
  }
};
template <mcclNetDeviceType backend>
struct mcclGinApi232_ResetCounter {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, mcclGinCounter_t id) {
    mcclGinApi_ResetCounter<backend>::call(ctx, ctx.counterBase + id);
  }
};

template <mcclNetDeviceType backend>
struct mcclGinApi232_FlushAsync {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, uint32_t peer, mcclGinRequest_t* req,
      bool hasDescriptor, mcclGinDescriptorSmem* desc, uint32_t optFlags) {
    mcclGinApi_FlushAsync<backend>::call(ctx, peer, req);
  }
};

template <mcclNetDeviceType backend>
struct mcclGinApi232_Wait {
  template <bool Timed>
  MCCL_DEVICE_INLINE static mcclResult_t wait(mcclGinCtx ctx, mcclGinRequest_t& request,
      musa::memory_order ord, uint32_t* abortFlag, uint64_t timeoutCycles) {
    uint64_t start = clock64();
    uint32_t steps = 0;
    while (true) {
#if MCCL_GIN_PROXY_ENABLE
      if constexpr (backend == MCCL_NET_DEVICE_GIN_PROXY) {
        auto& req = reinterpret_cast<mccl::gin::proxy::mcclGinCpuProxyRequest&>(request);
        auto* proxy = &static_cast<mcclGinProxyGpuCtx_t*>(ctx.handle)[ctx.contextId];
        musa::atomic_ref<uint32_t, musa::thread_scope_system> ci(mccl::utility::loadConst(&proxy->cis)[req.peer]);
        if (mccl::utility::rollingLessEq(req.nextGfdIdx, ci.load(ord))) {
          mccl::utility::fenceAcquireSystem();
          return mcclSuccess;
        }
      }
#endif
#if MCCL_GIN_GDAKI_ENABLE
      if constexpr (backend == MCCL_NET_DEVICE_GIN_GDAKI) {
        auto& req = reinterpret_cast<mcclGinGdakiRequest&>(request);
        auto* gdaki = &static_cast<mcclGinGdakiGPUContext*>(ctx.handle)[ctx.contextId];
        auto* qp = mccl::utility::loadConst(&gdaki->gdqp) + req.peer;
        int status = doca_gpu_dev_verbs_poll_one_cq_at(doca_gpu_dev_verbs_qp_get_cq_sq(qp), req.docaTicket);
        if (status == 0) return mcclSuccess;
        if (status < 0) return mcclRemoteError;
      }
#endif
      if constexpr (Timed) {
        if (clock64() - start >= timeoutCycles) return mcclTimeout;
      }
      // Like NCCL, abort releases polling; the host communicator reports the error.
      if (mccl::utility::testAbort(abortFlag, steps)) return mcclSuccess;
    }
  }
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, mcclGinRequest_t& request, bool,
      mcclGinDescriptorSmem*, musa::memory_order ord, uint32_t* abortFlag) {
    (void)wait<false>(ctx, request, ord, abortFlag, 0);
  }
  MCCL_DEVICE_INLINE static mcclResult_t call(mcclGinCtx ctx, mcclGinRequest_t& request, bool,
      mcclGinDescriptorSmem*, musa::memory_order ord, uint32_t* abortFlag, uint64_t timeoutCycles) {
    return wait<true>(ctx, request, ord, abortFlag, timeoutCycles);
  }
};

template <mcclNetDeviceType backend>
struct mcclGinApi232_Flush {
  template <bool Timed, typename Coop>
  MCCL_DEVICE_INLINE static mcclResult_t flush(mcclGinCtx ctx, Coop coop, musa::memory_order ord,
      uint32_t* abortFlag, uint64_t timeoutCycles) {
    uint64_t start = clock64();
    mcclResult_t result = mcclSuccess;
    coop.sync();
    for (int peer = coop.thread_rank(); peer < ctx.nRanks; peer += coop.size()) {
      mcclGinRequest_t request;
#if MCCL_GIN_GDAKI_ENABLE
      if constexpr (backend == MCCL_NET_DEVICE_GIN_GDAKI) {
        // Snapshot outstanding work without posting a new WQE. This keeps timeout
        // bounded even when the SQ has no credits and works for every CTA.
        auto* gdaki = &static_cast<mcclGinGdakiGPUContext*>(ctx.handle)[ctx.contextId];
        auto* qp = mccl::utility::loadConst(&gdaki->gdqp) + peer;
        uint64_t end = doca_gpu_dev_verbs_atomic_read<uint64_t, DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(&qp->sq_rsvd_index);
        if (end == 0) continue;
        auto& req = reinterpret_cast<mcclGinGdakiRequest&>(request);
        req.peer = peer;
        req.docaTicket = end - 1;
      } else
#endif
      { mcclGinApi_FlushAsync<backend>::call(ctx, peer, &request); }
      uint64_t elapsed = clock64() - start;
      uint64_t remaining = elapsed < timeoutCycles ? timeoutCycles - elapsed : 0;
      auto status = mcclGinApi232_Wait<backend>::template wait<Timed>(ctx, request, ord, abortFlag, remaining);
      if (status != mcclSuccess) { result = status; break; }
    }
    coop.sync();
    return result;
  }
  template <typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, bool, mcclGinDescriptorSmem*,
      musa::memory_order ord, uint32_t* abortFlag) {
    (void)flush<false>(ctx, coop, ord, abortFlag, 0);
  }
  template <typename Coop>
  MCCL_DEVICE_INLINE static mcclResult_t call(mcclGinCtx ctx, Coop coop, bool, mcclGinDescriptorSmem*,
      musa::memory_order ord, uint32_t* abortFlag, uint64_t timeoutCycles) {
    return flush<true>(ctx, coop, ord, abortFlag, timeoutCycles);
  }
};

template <mcclNetDeviceType backend>
struct mcclGinApi232_SupportsStrongSignal {
  MCCL_DEVICE_INLINE static bool call(mcclGinCtx) { return true; }
};
template <mcclNetDeviceType backend>
struct mcclGinApi232_FlushesAllPutsOnAnySignal {
  MCCL_DEVICE_INLINE static bool call(mcclGinCtx ctx) {
#if MCCL_GIN_PROXY_ENABLE
    if constexpr (backend == MCCL_NET_DEVICE_GIN_PROXY) {
      auto* proxy = &static_cast<mcclGinProxyGpuCtx_t*>(ctx.handle)[ctx.contextId];
      return mccl::utility::loadConst(&proxy->flushesAllPutsOnAnySignal) != 0;
    }
#endif
    return false;
  }
};
#endif
