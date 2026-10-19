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

#ifndef _MCCL_DEVICE_GIN_GDAKI_H_
#define _MCCL_DEVICE_GIN_GDAKI_H_

#ifndef DOCA_VERBS_USE_MUSA_WRAPPER
#define DOCA_VERBS_USE_MUSA_WRAPPER
#endif

#ifndef DOCA_VERBS_USE_NET_WRAPPER
#define DOCA_VERBS_USE_NET_WRAPPER
#endif

#ifdef MCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
#define DOCA_GPUNETIO_VERBS_ENABLE_DEBUG 1
#endif

#include "gin_gdaki_perf.h"

#if MCCL_DEVICE_GIN_GDAKI_ENABLE_PERF_COUNTERS
#define MCCL_GIN_GDAKI_PERF_COUNT(counter, value)                                      \
  atomicAdd(&mcclGinGdakiPerfCounters[(counter)], (unsigned long long)(value))
#define DOCA_GPUNETIO_VERBS_PERF_WQE_RESERVE(count)                                    \
  do {                                                                                  \
    MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfWqeReserveCalls, 1);                      \
    MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfWqesReserved, (count));                   \
  } while (0)
#define DOCA_GPUNETIO_VERBS_PERF_READY_PUBLISH(count)                                  \
  do {                                                                                  \
    MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfReadyPublishCalls, 1);                    \
    MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfWqesPublished, (count));                  \
  } while (0)
#define DOCA_GPUNETIO_VERBS_PERF_DOORBELL()                                             \
  MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfDoorbells, 1)
#define DOCA_GPUNETIO_VERBS_PERF_DBR_UPDATE()                                           \
  MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfDbrUpdates, 1)
#define DOCA_GPUNETIO_VERBS_PERF_NO_DBR_SUBMIT(mode)                                    \
  MCCL_GIN_GDAKI_PERF_COUNT(                                                            \
      (mode) == DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_NO_DBR_HW                         \
          ? mcclGinGdakiPerfNoDbrHwSubmits                                              \
      : (mode) == DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_NO_DBR_SW_EMULATED              \
          ? mcclGinGdakiPerfNoDbrSwSubmits                                              \
          : mcclGinGdakiPerfRingOnlySubmits,                                            \
      1)
#define DOCA_GPUNETIO_VERBS_PERF_CQ_POLL()                                              \
  MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfCqPolls, 1)
#else
#define MCCL_GIN_GDAKI_PERF_COUNT(counter, value) do { } while (0)
#endif

#include "../gin_device_common.h"
#include "gin_gdaki_device_host_common.h"

#include "doca_gpunetio/doca_gpunetio_device.h"

MCCL_DEVICE_INLINE int* mcclGinGdakiWarpSubmitLock(doca_gpu_dev_verbs_qp* qp) {
  uint32_t warpsPerBlock = (blockDim.x + warpSize - 1) / warpSize;
  uint32_t warp = blockIdx.x * warpsPerBlock + threadIdx.x / warpSize;
  return &qp->sq_submit_locks[warp % DOCA_GPUNETIO_VERBS_QP_SUBMIT_LOCK_COUNT];
}

typedef struct {
  int peer;
  doca_gpu_dev_verbs_ticket_t docaTicket;
} mcclGinGdakiRequest;
static_assert(sizeof(mcclGinGdakiRequest) <= sizeof(mcclGinRequest_t),
              "mcclGinGdakiRequest must fit in mcclGinRequest_t");

template <>
struct mcclGinApi_FlushAsync<MCCL_NET_DEVICE_GIN_GDAKI> {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, int peer, mcclGinRequest_t* outRequest) {
    using mccl::utility::loadConst;
    mcclGinGdakiRequest* req = reinterpret_cast<mcclGinGdakiRequest*>(outRequest);
    req->peer = peer;
    mcclGinGdakiGPUContext* gdaki = (mcclGinGdakiGPUContext*)ctx.handle;
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    doca_gpu_dev_verbs_addr raddr = {};
    doca_gpu_dev_verbs_addr laddr = {};
    doca_gpu_dev_verbs_put<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                           DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO>(qp, raddr, laddr, 0, &req->docaTicket);
  }
};

template <>
struct mcclGinApi_Wait<MCCL_NET_DEVICE_GIN_GDAKI> {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, mcclGinRequest_t& request, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor, musa::memory_order ord) {
    (void)hasDescriptor;
    (void)descriptor;
    (void)ord;
    using mccl::utility::loadConst;
    mcclGinGdakiRequest& req = reinterpret_cast<mcclGinGdakiRequest&>(request);
    mcclGinGdakiGPUContext* gdaki = (mcclGinGdakiGPUContext*)ctx.handle;
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + req.peer;
    doca_gpu_dev_verbs_wait(qp, req.docaTicket);
  }
};

template <>
struct mcclGinApi_Put<MCCL_NET_DEVICE_GIN_GDAKI> {
 private:
  MCCL_DEVICE_INLINE static void submit(mcclGinCtx ctx, int peer, bool hasWins,
                                        mcclGinWindow_t dstWin, size_t dstOff,
                                        mcclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                        bool hasSignal, mcclGinSignal_t signalId,
                                        mcclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                        bool hasCounter, mcclGinCounter_t counterId,
                                        musa::thread_scope required, musa::thread_scope given) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = (struct mcclGinGdakiGPUContext*)ctx.handle;
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    doca_gpu_dev_verbs_qp* companion_qp;
    mcclGinGdakiMemHandle* dstMh = (mcclGinGdakiMemHandle*)dstWin;
    mcclGinGdakiMemHandle* srcMh = (mcclGinGdakiMemHandle*)srcWin;

    doca_gpu_dev_verbs_addr raddr, laddr;
    if (hasWins) {
      raddr.addr = dstOff;
      raddr.key = loadConst(loadConst(&dstMh->rkeys) + peer);
      laddr.addr = srcOff, laddr.key = loadConst(&srcMh->lkey);
    }

    doca_gpu_dev_verbs_addr sig_raddr, sig_laddr;
    if (hasSignal) {
      if (signalOp == mcclGinSignalInc) signalOpArg = 1;
      sig_raddr.addr = sizeof(uint64_t) * (signalId + loadConst(&gdaki->signals_table.offset));
      sig_raddr.key = loadConst(loadConst(&gdaki->signals_table.rkeys) + peer);
      sig_laddr.addr = 0;
      sig_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }

    doca_gpu_dev_verbs_addr counter_raddr, counter_laddr;
    if (hasCounter) {
      companion_qp = loadConst(&gdaki->companion_gdqp) + peer;
      counter_raddr.addr =
          sizeof(uint64_t) * (counterId + loadConst(&gdaki->counters_table.offset));
      counter_raddr.key = loadConst(loadConst(&gdaki->counters_table.rkeys) + ctx.rank);
      counter_laddr.addr = 0;
      counter_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }

    if ((required == musa::thread_scope_system) && (given > required)) {
      doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    }

    if (hasWins) {
      if (hasSignal && hasCounter) {
        doca_gpu_dev_verbs_put_signal_counter<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD>(
            qp, raddr, laddr, bytes, sig_raddr, sig_laddr, signalOpArg, companion_qp,
            counter_raddr, counter_laddr, 1);
      } else if (hasSignal) {
        doca_gpu_dev_verbs_put_signal<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD>(
            qp, raddr, laddr, bytes, sig_raddr, sig_laddr, signalOpArg);
      } else if (hasCounter) {
        doca_gpu_dev_verbs_put_counter(qp, raddr, laddr, bytes, companion_qp, counter_raddr,
                                       counter_laddr, 1);
      } else {
        doca_gpu_dev_verbs_put(qp, raddr, laddr, bytes);
      }
    } else if (hasCounter) {
      doca_gpu_dev_verbs_signal_counter<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD>(
          qp, sig_raddr, sig_laddr, signalOpArg, companion_qp, counter_raddr, counter_laddr, 1);
    } else {
      doca_gpu_dev_verbs_signal<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD>(
          qp, sig_raddr, sig_laddr, signalOpArg, ctx.rank, peer, (uint32_t)signalId);
    }

#ifdef MCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
    doca_gpu_dev_verbs_wait(qp);
    if (hasCounter) doca_gpu_dev_verbs_wait(companion_qp);
#endif
  }

 public:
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
    using mccl::utility::loadConst;

    coop.sync();
    if (coop.thread_rank() == 0) {
      mcclGinGdakiGPUContext* gdaki = (struct mcclGinGdakiGPUContext*)ctx.handle;
      doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
      if constexpr (!SerializeSameWarp::value) {
        MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfSubmitLockBypasses, 1);
        submit(ctx, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes, hasSignal, signalId,
               signalOp, signalOpArg, hasCounter, counterId, required, given);
      } else {
        int* submitLock = mcclGinGdakiWarpSubmitLock(qp);
        bool submitted = false;
        while (!submitted) {
          if (atomicCAS(submitLock, 0, 1) == 0) {
            MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfSubmitLockAcquires, 1);
            doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>();
            submit(ctx, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes, hasSignal,
                   signalId, signalOp, signalOpArg, hasCounter, counterId, required, given);
            doca_gpu_dev_verbs_unlock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                submitLock);
            submitted = true;
          } else {
            MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfSubmitLockRetries, 1);
          }
        }
      }
    }
    coop.sync();
  }
};

template <>
struct mcclGinApi_Get<MCCL_NET_DEVICE_GIN_GDAKI> {
  template <typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer,
                                      mcclGinWindow_t dstWin, size_t dstOff, mcclGinWindow_t srcWin,
                                      size_t srcOff, size_t bytes, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor,
                                      musa::thread_scope alreadyAcquired,
                                      musa::thread_scope expected_scope) {
    (void)ctx;
    (void)coop;
    (void)peer;
    (void)dstWin;
    (void)dstOff;
    (void)srcWin;
    (void)srcOff;
    (void)bytes;
    (void)hasDescriptor;
    (void)descriptor;
    (void)alreadyAcquired;
    (void)expected_scope;
    static_assert(sizeof(Coop) == 0, "GIN GDAKI device GET is unsupported");
  }
};

template <>
struct mcclGinApi_PutValue<MCCL_NET_DEVICE_GIN_GDAKI> {
 private:
  template <typename T>
  MCCL_DEVICE_INLINE static void submit(mcclGinCtx ctx, int peer, mcclGinWindow_t dstWin,
                                        size_t dstOff, T srcVal, bool hasSignal,
                                        mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp,
                                        uint64_t signalOpArg, musa::thread_scope required,
                                        musa::thread_scope given) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = (struct mcclGinGdakiGPUContext*)ctx.handle;
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    mcclGinGdakiMemHandle* dstMh = (mcclGinGdakiMemHandle*)dstWin;
    doca_gpu_dev_verbs_addr raddr;
    raddr.addr = dstOff;
    raddr.key = loadConst(loadConst(&dstMh->rkeys) + peer);

    doca_gpu_dev_verbs_addr sig_raddr, sig_laddr;
    if (hasSignal) {
      if (signalOp == mcclGinSignalInc) signalOpArg = 1;
      sig_raddr.addr = sizeof(uint64_t) * (signalId + loadConst(&gdaki->signals_table.offset));
      sig_raddr.key = loadConst(loadConst(&gdaki->signals_table.rkeys) + peer);
      sig_laddr.addr = 0;
      sig_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }

    if ((required == musa::thread_scope_system) && (given > required)) {
      doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    }
    if (hasSignal) {
      doca_gpu_dev_verbs_p_signal<T, DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD>(
          qp, raddr, srcVal, sig_raddr, sig_laddr, signalOpArg);
    } else {
      doca_gpu_dev_verbs_p(qp, raddr, srcVal);
    }

#ifdef MCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
    doca_gpu_dev_verbs_wait(qp);
#endif
  }

 public:
  template <typename Coop, typename T, typename SerializeSameWarp>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer, mcclGinWindow_t dstWin,
                                      size_t dstOff, T srcVal, bool hasSignal,
                                      mcclGinSignal_t signalId, mcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor,
                                      SerializeSameWarp,
                                      musa::thread_scope required, musa::thread_scope given) {
    using mccl::utility::loadConst;

    coop.sync();
    if (coop.thread_rank() == 0) {
      mcclGinGdakiGPUContext* gdaki = (struct mcclGinGdakiGPUContext*)ctx.handle;
      doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
      if constexpr (!SerializeSameWarp::value) {
        MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfSubmitLockBypasses, 1);
        submit(ctx, peer, dstWin, dstOff, srcVal, hasSignal, signalId, signalOp, signalOpArg,
               required, given);
      } else {
        int* submitLock = mcclGinGdakiWarpSubmitLock(qp);
        bool submitted = false;
        // See mcclGinApi_Put: keep the successful critical section in-loop.
        while (!submitted) {
          if (atomicCAS(submitLock, 0, 1) == 0) {
            MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfSubmitLockAcquires, 1);
            doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>();
            submit(ctx, peer, dstWin, dstOff, srcVal, hasSignal, signalId, signalOp,
                   signalOpArg, required, given);
            doca_gpu_dev_verbs_unlock<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                submitLock);
            submitted = true;
          } else {
            MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfSubmitLockRetries, 1);
          }
        }
      }
    }
    coop.sync();
  }
};

template <>
struct mcclGinApi_ResetCounter<MCCL_NET_DEVICE_GIN_GDAKI> {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, mcclGinCounter_t counterId) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = (mcclGinGdakiGPUContext*)ctx.handle;
    loadConst(&gdaki->counters_table.buffer)[counterId] = 0;
  }
};

template <>
struct mcclGinApi_ResetSignal<MCCL_NET_DEVICE_GIN_GDAKI> {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, mcclGinSignal_t signalId) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = (mcclGinGdakiGPUContext*)ctx.handle;
    loadConst(&gdaki->signals_table.buffer)[signalId] = 0;
  }
};

template <>
struct mcclGinApi_GetCounterPtr<MCCL_NET_DEVICE_GIN_GDAKI> {
  MCCL_DEVICE_INLINE static uint64_t* call(mcclGinCtx ctx, mcclGinCounter_t counterId) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = (mcclGinGdakiGPUContext*)ctx.handle;
    return loadConst(&gdaki->counters_table.buffer) + counterId;
  }
};

template <>
struct mcclGinApi_GetSignalPtr<MCCL_NET_DEVICE_GIN_GDAKI> {
  MCCL_DEVICE_INLINE static uint64_t* call(mcclGinCtx ctx, mcclGinSignal_t signalId) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = (mcclGinGdakiGPUContext*)ctx.handle;
    return loadConst(&gdaki->signals_table.buffer) + signalId;
  }
};

template <>
struct mcclGinApi_Flush<MCCL_NET_DEVICE_GIN_GDAKI> {
  template <typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, musa::memory_order ord) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = (mcclGinGdakiGPUContext*)ctx.handle;
    doca_gpu_dev_verbs_qp* qps = loadConst(&gdaki->gdqp);
    coop.sync();
    /* One CTA flushes all peer QPs to avoid 16-way parallel wait on shared SQ state. */
    if (blockIdx.x == 0 && coop.thread_rank() == 0) {
#pragma unroll 1
      for (int peer = 0; peer < ctx.nRanks; peer++) {
        doca_gpu_dev_verbs_wait<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(qps + peer);
      }
    }
    coop.sync();
  }
};

#endif /* _MCCL_DEVICE_GIN_GDAKI_H_ */
