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

#ifndef _MCCL_DEVICE_GIN__SCRATCH_A2A__TYPES_H_
#define _MCCL_DEVICE_GIN__SCRATCH_A2A__TYPES_H_
#if 1 // When this file is not in "mccl_device/impl/"
  #include "gin_scratch.h"
#else // When this file is public in "mccl_device/impl/"
  #include "../gin_scratch.h"
  #include "core__types.h"
  #include "ptr__types.h"
  #include "../utility.h"
#endif

struct mcclGinOutboxHandle {
  mcclDevResourceHandle bufHandle;
  mcclGinCounter_t counter0;
  uint32_t size_log2;
};

#if __cplusplus
struct alignas(128) mcclGinOutboxState {
  static constexpr int CursorBits = 32-5;
  struct Unpadded {
    uint32_t nBufs_log2:5, cursor:CursorBits;
  } unpadded;
};
#endif

struct mcclGinInboxA2AHandle {
  mcclDevResourceHandle bufHandle;
  mcclGinSignal_t signals;
  uint32_t size_log2;
  uint32_t nPeers_rcp32;
};

#if __cplusplus
struct alignas(128) mcclGinInboxA2AState {
  static constexpr int RoundBits = 16;
  //static constexpr int RoundBits = mcclGinScratchMaxBufsPerPeer_log2 + 1;
  static_assert(mcclGinScratchMaxBufsPerPeer_log2 + 1 <= RoundBits, "Required");
  struct Unpadded {
    // Memory to ensure the same buffers aren't controlled with different contexts.
    uint32_t ginContextId_plus_1:9;
    // Num of bufs we are divided into. +1 so the zero default is invalid (-1).
    uint32_t nBufs_log2_plus_1:5;
    // Every time num bufs changes we move to next phase.
    uint32_t phase:2;
    // Number of completed alltoalls for this phase.
    uint32_t monoRound:RoundBits;
    // Step counter that does not reset.
    uint32_t monoStep;
  } unpadded;
};
#endif

#if MCCL_CHECK_MUSACC
struct mcclGinScratch_GetBufPtr {
  char* bufs;
  uint32_t nBufs_minus_1, bufSize_log2;
  uint32_t cursor;
  MCCL_DEVICE_INLINE void* operator()(int i) const {
    return bufs + (((cursor + i) & nBufs_minus_1) << bufSize_log2);
  }
};
#endif

#if MCCL_CHECK_MUSACC
template<typename Coop, unsigned ginBackendMask>
struct mcclGinOutboxSession_internal {
  Coop coop;
  mcclDevComm const& comm;
  mcclGin_BackendMask<ginBackendMask> gin;
  mcclGinOutboxHandle handle;
  int block;
  mcclGinOutboxState::Unpadded state;

  MCCL_DEVICE_INLINE mcclGinOutboxState* getStatePtr() const {
    char* p = (char*)mcclGetResourceBufferLocalPointer(comm, handle.bufHandle);
    p += block*size_t((int)sizeof(mcclGinOutboxState) + alignUp(1<<handle.size_log2, (int)alignof(mcclGinOutboxState)));
    return (mcclGinOutboxState*)p;
  }
  MCCL_DEVICE_INLINE mcclSymPtr<mcclGinOutboxState> getStateSymPtr() const {
    mcclSymPtr<char> p = mcclGetResourceBuffer(comm, handle.bufHandle);
    p += block*size_t((int)sizeof(mcclGinOutboxState) + alignUp(1<<handle.size_log2, (int)alignof(mcclGinOutboxState)));
    return (mcclSymPtr<mcclGinOutboxState>)p;
  }
};
#endif

#if MCCL_CHECK_MUSACC
template<typename Coop, unsigned ginBackendMask>
struct mcclGinInboxA2ASession_internal {
  Coop coop;
  mcclDevComm const& comm;
  mcclGin_BackendMask<ginBackendMask> gin;
  mcclTeam team;
  mcclGinInboxA2AHandle handle;
  int block;
  int nPeers;
  mcclGinInboxA2AState::Unpadded state;

  MCCL_DEVICE_INLINE mcclGinInboxA2AState* getStatePtr() const {
    char* p = (char*)mcclGetResourceBufferLocalPointer(comm, handle.bufHandle);
    p += block*size_t((int)sizeof(mcclGinInboxA2AState) + alignUp(1<<handle.size_log2, (int)alignof(mcclGinInboxA2AState)));
    return (mcclGinInboxA2AState*)p;
  }

  MCCL_DEVICE_INLINE mcclSymPtr<char> getBufSymPtr(uint32_t monoStep) const {
    mcclSymPtr<char> p = mcclGetResourceBuffer(comm, handle.bufHandle);
    p += block*size_t((int)sizeof(mcclGinInboxA2AState) + alignUp(1<<handle.size_log2, (int)alignof(mcclGinInboxA2AState)));
    p += sizeof(mcclGinInboxA2AState);
    int nBufs_log2 = state.nBufs_log2_plus_1 - 1;
    uint32_t nBufs = 1 << nBufs_log2;
    uint32_t bufSize_log2 = handle.size_log2 - nBufs_log2;
    return p + ((monoStep & nBufs-1) << bufSize_log2);
  }
  MCCL_DEVICE_INLINE char* getBufsPtr() const {
    char* p = (char*)mcclGetResourceBufferLocalPointer(comm, handle.bufHandle);
    p += block*size_t((int)sizeof(mcclGinInboxA2AState) + alignUp(1<<handle.size_log2, (int)alignof(mcclGinInboxA2AState)));
    p += sizeof(mcclGinInboxA2AState);
    return p;
  }

  MCCL_DEVICE_INLINE mcclGinSignal_t getSignal0(int phaseDelta) const {
    mcclGinSignal_t signal0 = handle.signals;
    signal0 += (4*block + unsigned(state.phase + phaseDelta)%4)*(nPeers + (1<<mcclGinScratchMaxBufs_log2));
    return signal0;
  }
  template<typename SubCoop>
  MCCL_DEVICE_INLINE void resetSignals(SubCoop subcoop, int phaseDelta) {
    int nSigs = nPeers + (1<<mcclGinScratchMaxBufs_log2);
    mcclGinSignal_t sig0 = getSignal0(phaseDelta);
    #pragma unroll 1
    for (int i=subcoop.thread_rank(); i < nSigs; i += subcoop.size()) {
      this->gin.resetSignal(sig0 + i);
    }
  }

  MCCL_DEVICE_INLINE mcclGinSignal_t getC2SSignal(int phaseDelta, uint32_t step) const {
    return getSignal0(phaseDelta) + step;
  }
  MCCL_DEVICE_INLINE mcclGinSignal_t getR2RSignal(uint32_t monoStep) const {
    int nBufs = 1 << (state.nBufs_log2_plus_1 - 1);
    return getSignal0(/*phaseDelta=*/0) + nPeers + (monoStep & (nBufs-1));
  }

  MCCL_DEVICE_INLINE void waitC2S(uint32_t step) const {
    mcclGinSignal_t sig = getC2SSignal(/*phaseDelta=*/0, step);
    uint32_t desired = state.monoRound + 1;
    gin.waitSignal(mcclCoopThread(), sig, desired, /*bits=*/mcclGinInboxA2AState::RoundBits);
  }

  MCCL_DEVICE_INLINE void waitR2R(uint32_t monoStep) const {
    int nBufs_log2 = state.nBufs_log2_plus_1 - 1;
    uint32_t desired = 1 + (monoStep >> nBufs_log2);
    gin.waitSignal(mcclCoopThread(), getR2RSignal(monoStep), desired,
                   /*bits=*/32-mcclGinScratchMaxBufs_log2);
  }

  MCCL_DEVICE_INLINE int getPeer(bool sendNotRecv, int step, bool step_lt_nPeers) const {
    if (!step_lt_nPeers) step = imodFast32(step, nPeers, handle.nPeers_rcp32);
    int sign = sendNotRecv ? 1 : -1;
    int peer = team.rank + sign*(1 + step);
    if (unsigned(team.nRanks) <= unsigned(peer)) peer += -sign*team.nRanks;
    return peer;
  }

  MCCL_DEVICE_INLINE void sendC2S(int phaseDelta, int step, bool step_lt_nPeers, int credits) {
    int peer = getPeer(/*sendNotRecv=*/false, step, step_lt_nPeers);
    mcclGinSignal_t sig = getC2SSignal(phaseDelta, step);
    gin.signal(team, peer, mcclGin_SignalAdd{sig, (uint64_t)credits});
  }
};
#endif

struct mcclGinSyncHandle {
  // signals to sync with remote peers
  mcclGinSignal_t railSignals;
};

#endif // _MCCL_DEVICE_GIN__SCRATCH_A2A__TYPES_H_
