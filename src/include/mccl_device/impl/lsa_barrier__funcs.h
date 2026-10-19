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

#ifndef _MCCL_DEVICE_MEM_BARRIER__FUNCS_H_
#define _MCCL_DEVICE_MEM_BARRIER__FUNCS_H_
#include "lsa_barrier__types.h"
#include "comm__types.h"

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclLsaBarrierSession<Coop>::mcclLsaBarrierSession(
    Coop coop, mcclDevComm const& comm, mcclTeam team,
    mcclLsaBarrierHandle handle, uint32_t index,
    bool multimem, mcclMultimemHandle mmHandle
  ):
  mcclLsaBarrierSession_internal<Coop>{
    coop, comm, team, handle, (int)index,
#if MUSART_VERSION >= 40360
    multimem,
#else // WAR for an issue with mtxas in CTK < 12.6
    /*multimem=*/false,
#endif
    mmHandle, /*epoch=*/0
  } {
  uint32_t* state = (uint32_t*)mcclGetResourceBufferLocalPointer(comm, handle.bufHandle);
  this->epoch = state[(this->multimem ? 0 : 1)*this->handle.nBarriers + this->index];
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclLsaBarrierSession<Coop>::mcclLsaBarrierSession(
    Coop coop, mcclDevComm const& comm, mcclTeamTagLsa, uint32_t index, bool multimem
  ): mcclLsaBarrierSession(
    coop, comm, mcclTeamLsa(comm), comm.lsaBarrier, index, multimem, comm.lsaMultimem
  ) {
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclLsaBarrierSession<Coop>::~mcclLsaBarrierSession() {
  uint32_t* state = (uint32_t*)mcclGetResourceBufferLocalPointer(this->comm, this->handle.bufHandle);
  if (this->coop.thread_rank() == 0) {
#if __MUSA_ARCH__ == 910 && MUSART_VERSION < 41300
    // WAR for a compiler issue with CTK < 13.0
    if (this->index == 0)
      state[(this->multimem ? 0 : 1)*this->handle.nBarriers] = this->epoch;
    else
#endif
    state[(this->multimem ? 0 : 1)*this->handle.nBarriers + this->index] = this->epoch;
  }
  this->coop.sync();
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE void mcclLsaBarrierSession<Coop>::arrive(Coop, musa::memory_order order) {
  this->coop.sync();
  if (this->multimem) {
  #if __MUSA_ARCH__ >= 610
    if (this->coop.thread_rank() == 0) {
      uint32_t* inbox = this->mcInbox(/*multimem=*/true);
      if (mccl::utility::releaseOrderOf(order) != musa::memory_order_relaxed) {
        /*asm volatile("multimem.red.release.sys.add.u32 [%0],1;" :: "l"(inbox));*/
        // TODO We don't support multimen now.
        // __trap();
      } else {
        /*asm volatile("multimem.red.relaxed.sys.add.u32 [%0],1;" :: "l"(inbox));*/
        // TODO We don't support multimen now.
        // __trap();
      }
    }
  #endif
  } else {
    // Every participating thread publishes its writes before the elected
    // threads notify peers, matching the NCCL 2.32 release-fence protocol.
    if (this->team.nRanks > 1 && mccl::utility::releaseOrderOf(order) != musa::memory_order_relaxed) {
      mccl::utility::fenceReleaseSystem();
    }
    #pragma unroll 1
    for (int i = this->coop.thread_rank(); i < this->team.nRanks-1; i += this->coop.size()) {
      int peer = i + (this->team.rank <= i ? 1 : 0);
      musa::atomic_ref<uint32_t> inbox(*this->ucInbox(peer, this->team.rank));
      inbox.store(this->epoch+1, musa::memory_order_relaxed);
    }
  }
}
#endif

#ifdef __MUSACC__
template <typename Coop>
template <bool EnableTimeout>
MCCL_DEVICE_INLINE mcclResult_t mcclLsaBarrierSession_internal<Coop>::waitInternal(Coop, musa::memory_order order,
                                                                                   uint64_t timeoutCycles) {
  using mccl::utility::testAbort;
  uint32_t steps;
  uint64_t startCycle;
  (void)startCycle;
  mcclResult_t ret = mcclSuccess;
  if MCCL_IF_CONSTEXPR (EnableTimeout) {
    startCycle = clock64();
  } else {
    steps = 0;
  }
  if (this->multimem) {
#if __MUSA_ARCH__ >= 610
    if (this->coop.thread_rank() == 0) {
      musa::atomic_ref<uint32_t> inbox(*this->mcInbox(/*multimem=*/false));
      #pragma unroll 1
      while (true) {
        uint32_t got = inbox.load(mccl::utility::acquireOrderOf(order));
        if (got - (this->epoch + this->team.nRanks) <= uint32_t(-1) >> 1) break;

        if MCCL_IF_CONSTEXPR (EnableTimeout) {
          if (clock64() - startCycle >= timeoutCycles) {
            ret = mcclTimeout;
            goto exit;
          }
        } else {
          if (testAbort(this->comm.abortFlag, steps)) break;
        }
      }
      this->epoch += this->team.nRanks;
    }
#endif
  } else {
    #pragma unroll 1
    for (int i = this->coop.thread_rank(); i < this->team.nRanks - 1; i += this->coop.size()) {
      int peer = i + (this->team.rank <= i ? 1 : 0);
      musa::atomic_ref<uint32_t> inbox(*this->ucInbox(this->team.rank, peer));
      #pragma unroll 1
      while (true) {
        uint32_t got = inbox.load(mccl::utility::acquireOrderOf(order));
        if (got - (this->epoch + 1) <= uint32_t(-1) >> 1) break;

        if MCCL_IF_CONSTEXPR (EnableTimeout) {
          if (clock64() - startCycle >= timeoutCycles) {
            ret = mcclTimeout;
            goto exit;
          }
        } else {
          if (testAbort(this->comm.abortFlag, steps)) break;
        }
      }
    }
    this->epoch += 1;
  }
  goto exit; // Silence a compiler warning.
exit:
  this->coop.sync();
  return ret;
}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE void mcclLsaBarrierSession<Coop>::wait(Coop coop, musa::memory_order order) {
  (void)(this->template waitInternal</*EnableTimeout=*/false>(coop, order, 0ULL));
}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE mcclResult_t mcclLsaBarrierSession<Coop>::wait(Coop coop, musa::memory_order order,
                                                                  uint64_t timeoutCycles) {
  this->coop.sync();
  return this->template waitInternal</*EnableTimeout=*/true>(coop, order, timeoutCycles);
}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE void mcclLsaBarrierSession<Coop>::sync(Coop coop, musa::memory_order order) {
  this->arrive(coop, order);
  this->wait(coop, order);
}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE mcclResult_t mcclLsaBarrierSession<Coop>::sync(Coop coop, musa::memory_order order,
                                                                  uint64_t timeoutCycles) {
  this->arrive(coop, order);
  return this->wait(coop, order, timeoutCycles);
}
#endif

#endif // _MCCL_DEVICE_MEM_BARRIER__FUNCS_H_
