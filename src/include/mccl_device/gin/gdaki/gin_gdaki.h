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

#ifndef MCCL_GIN_GDAKI_WARP_COOPERATIVE_WQE
// Keep the cooperative path opt-in until SQ/CQ queue-wrap progress is validated.
#define MCCL_GIN_GDAKI_WARP_COOPERATIVE_WQE 0
#endif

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
    mcclGinGdakiGPUContext* gdaki = &((mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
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
    mcclGinGdakiGPUContext* gdaki = &((mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + req.peer;
    doca_gpu_dev_verbs_wait(qp, req.docaTicket);
  }
};

MCCL_DEVICE_INLINE uint64_t mcclGinGdakiShflU64(uint32_t mask, uint64_t value, int sourceLane) {
  uint32_t low = __shfl_sync(mask, static_cast<uint32_t>(value), sourceLane);
  uint32_t high = __shfl_sync(mask, static_cast<uint32_t>(value >> 32), sourceLane);
  return static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32);
}

MCCL_DEVICE_INLINE uint32_t mcclGinGdakiQpGroupMask(uint32_t leaders,
                                                    doca_gpu_dev_verbs_qp* qp,
                                                    int ownerLane) {
  uintptr_t owner = static_cast<uintptr_t>(mcclGinGdakiShflU64(
      leaders, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qp)), ownerLane));
  return __ballot_sync(leaders, reinterpret_cast<uintptr_t>(qp) == owner) & leaders;
}

MCCL_DEVICE_INLINE bool mcclGinGdakiAllLeadersShareQp(uint32_t leaders,
                                                      doca_gpu_dev_verbs_qp* qp) {
  const int owner = __ffs(leaders) - 1;
  return mcclGinGdakiQpGroupMask(leaders, qp, owner) == leaders;
}

MCCL_DEVICE_INLINE uint32_t mcclGinGdakiGroupWqeLayout(uint32_t group,
                                                       uint32_t myWqeCount,
                                                       uint32_t* myPrefix) {
  uint32_t prefix = 0;
  uint32_t total = 0;
  uint32_t remaining = group;
  int lane = mccl::utility::lane();
  while (remaining != 0) {
    int source = __ffs(remaining) - 1;
    uint32_t count = __shfl_sync(group, myWqeCount, source);
    if (source < lane) prefix += count;
    total += count;
    remaining &= remaining - 1;
  }
  *myPrefix = prefix;
  return total;
}

MCCL_DEVICE_INLINE bool mcclGinGdakiWarpBatchSupported(doca_gpu_dev_verbs_qp* qp) {
  // Only the GDRCopy-backed producer-index protocol has completed cooperative batching
  // validation. Other doorbell modes retain the serialized submit path.
  return __ldg(reinterpret_cast<int*>(&qp->send_dbr_mode_ext)) ==
         DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_NO_DBR_SW_EMULATED;
}

template <>
struct mcclGinApi_Put<MCCL_NET_DEVICE_GIN_GDAKI> {
 private:
  MCCL_DEVICE_INLINE static bool tryWarpCooperativeBatch(
      uint32_t leaders, mcclGinCtx ctx, int peer, bool hasWins,
      mcclGinWindow_t dstWin, size_t dstOff,
      mcclGinWindow_t srcWin, size_t srcOff, size_t bytes, bool hasSignal,
      size_t signalOffset, __be32 signalKey, uint32_t signalId,
      mcclGinSignalOp_t signalOp, uint64_t signalOpArg,
      bool hasCounter, musa::thread_scope required, musa::thread_scope given) {
    using mccl::utility::loadConst;
    const bool eligible = !hasCounter && (hasWins || hasSignal);
    if (__ballot_sync(leaders, eligible) != leaders) {
      return false;
    }

    mcclGinGdakiGPUContext* gdaki = &((struct mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    if (!mcclGinGdakiWarpBatchSupported(qp)) {
      return false;
    }
    if (!mcclGinGdakiAllLeadersShareQp(leaders, qp)) {
      return false;
    }

    uint32_t myWqeCount = hasWins ? doca_gpu_dev_verbs_put_wqe_count(bytes) : 0;
    myWqeCount += hasSignal ? 1 : 0;
    const int owner = __ffs(leaders) - 1;
    uint32_t prefix = 0;
    const uint32_t total = mcclGinGdakiGroupWqeLayout(leaders, myWqeCount, &prefix);
    const uint32_t capacity = __shfl_sync(
        leaders, static_cast<uint32_t>(__ldg(&qp->sq_wqe_num)), owner);
    if (total > capacity) {
      return false;
    }

    mcclGinGdakiMemHandle* dstMh = (mcclGinGdakiMemHandle*)dstWin;
    mcclGinGdakiMemHandle* srcMh = (mcclGinGdakiMemHandle*)srcWin;
    doca_gpu_dev_verbs_addr raddr = {};
    doca_gpu_dev_verbs_addr laddr = {};
    if (hasWins) {
      raddr.addr = dstOff;
      raddr.key = loadConst(loadConst(&dstMh->rkeys) + peer);
      laddr.addr = srcOff;
      laddr.key = loadConst(&srcMh->lkey);
    }

    doca_gpu_dev_verbs_addr sig_raddr = {};
    doca_gpu_dev_verbs_addr sig_laddr = {};
    if (hasSignal) {
      if (signalOp == mcclGinSignalInc) signalOpArg = 1;
      sig_raddr.addr = signalOffset;
      sig_raddr.key = signalKey;
      sig_laddr.addr = 0;
      sig_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }
    if ((required == musa::thread_scope_system) && (given > required)) {
      doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    }

    uint64_t groupBase = 0;
    if (mccl::utility::lane() == owner) {
      groupBase = doca_gpu_dev_verbs_reserve_wq_slots<
          DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(qp, total);
    }
    groupBase = mcclGinGdakiShflU64(leaders, groupBase, owner);
    uint64_t wqeIdx = groupBase + prefix;
    if (hasWins) {
      wqeIdx = doca_gpu_dev_verbs_prepare_put_reserved(qp, raddr, laddr, bytes, wqeIdx);
    }
    if (hasSignal) {
      wqeIdx = doca_gpu_dev_verbs_prepare_signal_reserved<
          DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD>(qp, sig_raddr, sig_laddr, signalOpArg,
                                             hasWins ? wqeIdx + 1 : wqeIdx);
    }

    __syncwarp(leaders);
    if (mccl::utility::lane() == owner) {
      doca_gpunetio_wqe_seq_fence();
      // Publish the independently prepared range in ticket order. Ring-only CX7 also advances
      // sq_ready_index only after its UAR write, so the next CTA cannot ring a lower index late.
      doca_gpu_dev_verbs_mark_wqes_ready_and_submit<
          DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(qp, groupBase, groupBase + total - 1);
    }
    __syncwarp(leaders);
    return true;
  }

  template <bool ringOnly>
  MCCL_DEVICE_INLINE static void submit(mcclGinCtx ctx, int peer, bool hasWins,
                                        mcclGinWindow_t dstWin, size_t dstOff,
                                        mcclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                        bool hasSignal, size_t signalOffset, __be32 signalKey,
                                        uint32_t signalId, mcclGinSignalOp_t signalOp,
                                        uint64_t signalOpArg,
                                        bool hasCounter, mcclGinCounter_t counterId,
                                        musa::thread_scope required, musa::thread_scope given) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = &((struct mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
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
      sig_raddr.addr = signalOffset;
      sig_raddr.key = signalKey;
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

    constexpr enum doca_gpu_dev_verbs_submission_mode submission_mode =
        ringOnly ? DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_RING_ONLY
                 : DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO;

    if (hasWins) {
      if (hasSignal && hasCounter) {
        doca_gpu_dev_verbs_put_signal_counter<
            DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD,
            DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
            DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO, submission_mode>(
            qp, raddr, laddr, bytes, sig_raddr, sig_laddr, signalOpArg, companion_qp,
            counter_raddr, counter_laddr, 1);
      } else if (hasSignal) {
        doca_gpu_dev_verbs_put_signal<
            DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD,
            DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
            DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
            DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD, submission_mode>(
            qp, raddr, laddr, bytes, sig_raddr, sig_laddr, signalOpArg);
      } else if (hasCounter) {
        doca_gpu_dev_verbs_put_counter<
            DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
            DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO, submission_mode>(
            qp, raddr, laddr, bytes, companion_qp, counter_raddr, counter_laddr, 1);
      } else {
        doca_gpu_dev_verbs_put<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                               DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
                               DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD, submission_mode>(
            qp, raddr, laddr, bytes);
      }
    } else if (hasCounter) {
      doca_gpu_dev_verbs_signal_counter<
          DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD,
          DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO, submission_mode>(
          qp, sig_raddr, sig_laddr, signalOpArg, companion_qp, counter_raddr, counter_laddr, 1);
    } else {
      doca_gpu_dev_verbs_signal<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD,
                                DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO, submission_mode>(
          qp, sig_raddr, sig_laddr, signalOpArg, ctx.rank, peer, (uint32_t)signalId);
    }

#ifdef MCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
    doca_gpu_dev_verbs_wait(qp);
    if (hasCounter) doca_gpu_dev_verbs_wait(companion_qp);
#endif
  }

 public:
  template <bool ringOnly = false, typename Coop, typename SerializeSameWarp>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer, bool hasWins,
                                      mcclGinWindow_t dstWin, size_t dstOff, mcclGinWindow_t srcWin,
                                      size_t srcOff, size_t bytes, mcclGinSignalDescriptor signal,
                                      mcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasCounter,
                                      mcclGinCounter_t counterId, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor,
                                      SerializeSameWarp,
                                      musa::thread_scope required, musa::thread_scope given) {
    using mccl::utility::loadConst;

    coop.sync();
    if (coop.thread_rank() == 0) {
      mcclGinGdakiGPUContext* gdaki = &((struct mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
      const bool hasSignal = signal.type != MCCL_GIN_SIGNAL_TYPE_NONE;
      size_t signalOffset = 0;
      __be32 signalKey = 0;
      uint32_t signalId = 0;
      if (signal.type == MCCL_GIN_SIGNAL_TYPE_INDEXED) {
        signalId = signal.indexedSignal.signalId;
        signalOffset = sizeof(uint64_t) * (signalId + loadConst(&gdaki->signals_table.offset));
        signalKey = loadConst(loadConst(&gdaki->signals_table.rkeys) + peer);
      } else if (signal.type == MCCL_GIN_SIGNAL_TYPE_VA) {
        mcclGinGdakiMemHandle* signalMh = (mcclGinGdakiMemHandle*)signal.vaSignal.signalWindow;
        signalKey = loadConst(loadConst(&signalMh->rkeys) + peer);
        signalOffset = signal.vaSignal.signalOffset;
      }
      if constexpr (ringOnly || !SerializeSameWarp::value) {
        MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfSubmitLockBypasses, 1);
        submit<ringOnly>(ctx, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes, hasSignal,
                         signalOffset, signalKey, signalId, signalOp, signalOpArg, hasCounter,
                         counterId, required, given);
      } else {
#if MCCL_GIN_GDAKI_WARP_COOPERATIVE_WQE
        const uint32_t leaders = hasWins ? __activemask() : 0;
        if (__popc(leaders) >= 2 &&
            tryWarpCooperativeBatch(leaders, ctx, peer, hasWins, dstWin, dstOff, srcWin, srcOff,
                                    bytes, hasSignal, signalOffset, signalKey, signalId, signalOp,
                                    signalOpArg, hasCounter, required, given)) {
          coop.sync();
          return;
        }
#endif
        int* submitLock = mcclGinGdakiWarpSubmitLock(qp);
        bool submitted = false;
        while (!submitted) {
          if (atomicCAS(submitLock, 0, 1) == 0) {
            MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfSubmitLockAcquires, 1);
            doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>();
            submit<false>(ctx, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes, hasSignal,
                          signalOffset, signalKey, signalId, signalOp, signalOpArg, hasCounter,
                          counterId, required, given);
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
  template <bool ringOnly = false, typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer,
                                      mcclGinWindow_t dstWin, size_t dstOff, mcclGinWindow_t srcWin,
                                      size_t srcOff, size_t bytes, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor,
                                      musa::thread_scope expectedScope,
                                      musa::thread_scope alreadyAcquired) {
    using mccl::utility::loadConst;
    (void)hasDescriptor;
    (void)descriptor;

    coop.sync();
    if (coop.thread_rank() == 0) {
      // Order prior local accesses before an RDMA read overwrites host
      // backing. Completion visibility is provided by CQ acquire in flush;
      // this submission fence does not make GET synchronous.
      if (expectedScope == musa::thread_scope_system && alreadyAcquired > expectedScope)
        mccl::utility::fenceReleaseSystem();
      mcclGinGdakiGPUContext* gdaki = &((struct mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
      mcclGinGdakiMemHandle* dstMh = (mcclGinGdakiMemHandle*)dstWin;
      mcclGinGdakiMemHandle* srcMh = (mcclGinGdakiMemHandle*)srcWin;

      doca_gpu_dev_verbs_addr raddr;
      raddr.addr = srcOff;
      raddr.key = loadConst(loadConst(&srcMh->rkeys) + peer);
      doca_gpu_dev_verbs_addr laddr;
      laddr.addr = dstOff;
      laddr.key = loadConst(&dstMh->lkey);

      constexpr enum doca_gpu_dev_verbs_submission_mode submission_mode =
          ringOnly ? DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_RING_ONLY
                   : DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO;
      doca_gpu_dev_verbs_get<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                             DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO, submission_mode>(
          qp, raddr, laddr, bytes);
    }
    coop.sync();
  }
};

template <>
struct mcclGinApi_PutValue<MCCL_NET_DEVICE_GIN_GDAKI> {
 private:
  template <typename T>
  MCCL_DEVICE_INLINE static bool tryWarpCooperativeBatch(
      uint32_t leaders, mcclGinCtx ctx, int peer, mcclGinWindow_t dstWin,
      size_t dstOff, T srcVal,
      bool hasSignal, size_t signalOffset, __be32 signalKey, uint32_t signalId,
      mcclGinSignalOp_t signalOp,
      uint64_t signalOpArg, musa::thread_scope required, musa::thread_scope given) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = &((struct mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    if (!mcclGinGdakiWarpBatchSupported(qp)) {
      return false;
    }
    if (!mcclGinGdakiAllLeadersShareQp(leaders, qp)) {
      return false;
    }

    const uint32_t myWqeCount = hasSignal ? 2 : 1;
    const int owner = __ffs(leaders) - 1;
    uint32_t prefix = 0;
    const uint32_t total = mcclGinGdakiGroupWqeLayout(leaders, myWqeCount, &prefix);
    const uint32_t capacity = __shfl_sync(
        leaders, static_cast<uint32_t>(__ldg(&qp->sq_wqe_num)), owner);
    if (total > capacity) {
      return false;
    }

    mcclGinGdakiMemHandle* dstMh = (mcclGinGdakiMemHandle*)dstWin;
    doca_gpu_dev_verbs_addr raddr;
    raddr.addr = dstOff;
    raddr.key = loadConst(loadConst(&dstMh->rkeys) + peer);
    doca_gpu_dev_verbs_addr sig_raddr = {};
    doca_gpu_dev_verbs_addr sig_laddr = {};
    if (hasSignal) {
      if (signalOp == mcclGinSignalInc) signalOpArg = 1;
      sig_raddr.addr = signalOffset;
      sig_raddr.key = signalKey;
      sig_laddr.addr = 0;
      sig_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }
    if ((required == musa::thread_scope_system) && (given > required)) {
      doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    }

    uint64_t groupBase = 0;
    if (mccl::utility::lane() == owner) {
      groupBase = doca_gpu_dev_verbs_reserve_wq_slots<
          DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(qp, total);
    }
    groupBase = mcclGinGdakiShflU64(leaders, groupBase, owner);
    uint64_t wqeIdx = doca_gpu_dev_verbs_prepare_p_reserved<T>(
        qp, raddr, srcVal, groupBase + prefix);
    if (hasSignal) {
      wqeIdx = doca_gpu_dev_verbs_prepare_signal_reserved<
          DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD>(qp, sig_raddr, sig_laddr, signalOpArg,
                                             wqeIdx + 1);
    }

    __syncwarp(leaders);
    if (mccl::utility::lane() == owner) {
      doca_gpunetio_wqe_seq_fence();
      // Publish the independently prepared range in ticket order. Ring-only CX7 also advances
      // sq_ready_index only after its UAR write, so the next CTA cannot ring a lower index late.
      doca_gpu_dev_verbs_mark_wqes_ready_and_submit<
          DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(qp, groupBase, groupBase + total - 1);
    }
    __syncwarp(leaders);
    return true;
  }

  template <bool ringOnly, typename T>
  MCCL_DEVICE_INLINE static void submit(mcclGinCtx ctx, int peer, mcclGinWindow_t dstWin,
                                        size_t dstOff, T srcVal, bool hasSignal,
                                        size_t signalOffset, __be32 signalKey, uint32_t signalId,
                                        mcclGinSignalOp_t signalOp,
                                        uint64_t signalOpArg, musa::thread_scope required,
                                        musa::thread_scope given) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = &((struct mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    mcclGinGdakiMemHandle* dstMh = (mcclGinGdakiMemHandle*)dstWin;
    doca_gpu_dev_verbs_addr raddr;
    raddr.addr = dstOff;
    raddr.key = loadConst(loadConst(&dstMh->rkeys) + peer);

    doca_gpu_dev_verbs_addr sig_raddr, sig_laddr;
    if (hasSignal) {
      if (signalOp == mcclGinSignalInc) signalOpArg = 1;
      sig_raddr.addr = signalOffset;
      sig_raddr.key = signalKey;
      sig_laddr.addr = 0;
      sig_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }

    if ((required == musa::thread_scope_system) && (given > required)) {
      doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    }
    constexpr enum doca_gpu_dev_verbs_submission_mode submission_mode =
        ringOnly ? DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_RING_ONLY
                 : DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO;
    if (hasSignal) {
      doca_gpu_dev_verbs_p_signal<
          T, DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD,
          DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO, submission_mode>(
          qp, raddr, srcVal, sig_raddr, sig_laddr, signalOpArg);
    } else {
      doca_gpu_dev_verbs_p<T, DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                           DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
                           DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD, submission_mode>(
          qp, raddr, srcVal);
    }

#ifdef MCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
    doca_gpu_dev_verbs_wait(qp);
#endif
  }

 public:
  template <bool ringOnly = false, typename Coop, typename T, typename SerializeSameWarp>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, int peer, mcclGinWindow_t dstWin,
                                      size_t dstOff, T srcVal, mcclGinSignalDescriptor signal,
                                      mcclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor,
                                      mcclGinDescriptorSmem* descriptor,
                                      SerializeSameWarp,
                                      musa::thread_scope required, musa::thread_scope given) {
    using mccl::utility::loadConst;

    coop.sync();
    if (coop.thread_rank() == 0) {
      mcclGinGdakiGPUContext* gdaki = &((struct mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
      const bool hasSignal = signal.type != MCCL_GIN_SIGNAL_TYPE_NONE;
      size_t signalOffset = 0;
      __be32 signalKey = 0;
      uint32_t signalId = 0;
      if (signal.type == MCCL_GIN_SIGNAL_TYPE_INDEXED) {
        signalId = signal.indexedSignal.signalId;
        signalOffset = sizeof(uint64_t) * (signalId + loadConst(&gdaki->signals_table.offset));
        signalKey = loadConst(loadConst(&gdaki->signals_table.rkeys) + peer);
      } else if (signal.type == MCCL_GIN_SIGNAL_TYPE_VA) {
        mcclGinGdakiMemHandle* signalMh = (mcclGinGdakiMemHandle*)signal.vaSignal.signalWindow;
        signalKey = loadConst(loadConst(&signalMh->rkeys) + peer);
        signalOffset = signal.vaSignal.signalOffset;
      }
      if constexpr (ringOnly || !SerializeSameWarp::value) {
        MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfSubmitLockBypasses, 1);
        submit<ringOnly>(ctx, peer, dstWin, dstOff, srcVal, hasSignal, signalOffset, signalKey,
                         signalId, signalOp, signalOpArg, required, given);
      } else {
#if MCCL_GIN_GDAKI_WARP_COOPERATIVE_WQE
        const uint32_t leaders = __activemask();
        if (__popc(leaders) >= 2 &&
            tryWarpCooperativeBatch(leaders, ctx, peer, dstWin, dstOff, srcVal, hasSignal,
                                    signalOffset, signalKey, signalId, signalOp, signalOpArg,
                                    required, given)) {
          coop.sync();
          return;
        }
#endif
        int* submitLock = mcclGinGdakiWarpSubmitLock(qp);
        bool submitted = false;
        // See mcclGinApi_Put: keep the successful critical section in-loop.
        while (!submitted) {
          if (atomicCAS(submitLock, 0, 1) == 0) {
            MCCL_GIN_GDAKI_PERF_COUNT(mcclGinGdakiPerfSubmitLockAcquires, 1);
            doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>();
            submit<false>(ctx, peer, dstWin, dstOff, srcVal, hasSignal, signalOffset, signalKey,
                          signalId, signalOp, signalOpArg, required, given);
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
    mcclGinGdakiGPUContext* gdaki = &((mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    loadConst(&gdaki->counters_table.buffer)[counterId] = 0;
  }
};

template <>
struct mcclGinApi_ResetSignal<MCCL_NET_DEVICE_GIN_GDAKI> {
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, mcclGinSignalDescriptor signal) {
    using mccl::utility::loadConst;
    if (signal.type == MCCL_GIN_SIGNAL_TYPE_VA) {
      uint64_t* signalPtr =
          mcclGinLocalSignalPointer(signal.vaSignal.localWindow, signal.vaSignal.signalOffset);
      if (signalPtr != nullptr) *signalPtr = 0;
    } else {
      mcclGinGdakiGPUContext* gdaki = &((mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      loadConst(&gdaki->signals_table.buffer)[signal.indexedSignal.signalId] = 0;
    }
  }
};

template <>
struct mcclGinApi_GetCounterPtr<MCCL_NET_DEVICE_GIN_GDAKI> {
  MCCL_DEVICE_INLINE static uint64_t* call(mcclGinCtx ctx, mcclGinCounter_t counterId) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = &((mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    return loadConst(&gdaki->counters_table.buffer) + counterId;
  }
};

template <>
struct mcclGinApi_GetSignalPtr<MCCL_NET_DEVICE_GIN_GDAKI> {
  MCCL_DEVICE_INLINE static uint64_t* call(mcclGinCtx ctx, mcclGinSignal_t signalId) {
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = &((mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    return loadConst(&gdaki->signals_table.buffer) + signalId;
  }
};

template <>
struct mcclGinApi_Flush<MCCL_NET_DEVICE_GIN_GDAKI> {
  template <typename Coop>
  MCCL_DEVICE_INLINE static void call(mcclGinCtx ctx, Coop coop, musa::memory_order ord) {
    /* CQ polling performs a system-scope acquire before returning completion. */
    (void)ord;
    using mccl::utility::loadConst;
    mcclGinGdakiGPUContext* gdaki = &((mcclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qps = loadConst(&gdaki->gdqp);
    coop.sync();
    /* One CTA flushes all peer QPs to avoid 16-way parallel wait on shared SQ state. */
    if (blockIdx.x == 0 && coop.thread_rank() == 0) {
#pragma unroll 1
      for (int peer = 0; peer < ctx.nRanks; peer++) {
        doca_gpu_dev_verbs_wait<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(qps + peer);
      }
      // Acquire after all peer completions have been observed.
      mccl::utility::fenceAcquireSystem();
    }
    coop.sync();
  }
};

#endif /* _MCCL_DEVICE_GIN_GDAKI_H_ */
