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

#ifndef _MCCL_DEVICE_GIN_SCRATCH_H_
#define _MCCL_DEVICE_GIN_SCRATCH_H_
#if 1 // When this file is not in "mccl_device/"
  #include "mccl_device.h"
#else // When this file is public in "mccl_device/"
  #include "core.h"
#endif

struct mcclGinOutboxHandle;
struct mcclGinInboxA2AHandle;

constexpr int mcclGinScratchMaxBufs_log2 = /*log2(512)=*/9;
constexpr int mcclGinScratchMaxBufsPerPeer_log2 = /*log2(4)=*/2;

MCCL_EXTERN_C __host__ mcclResult_t mcclGinOutboxCreateRequirement(
  int nBlocks, int size_log2,
  mcclGinOutboxHandle* outHandle, mcclDevResourceRequirements* outReq
);

MCCL_EXTERN_C __host__ mcclResult_t mcclGinInboxA2ACreateRequirement(
  mcclTeam peers, int nBlocks, int size_log2,
  mcclGinInboxA2AHandle* outHandle, mcclDevResourceRequirements* outReq
);

#if MCCL_CHECK_MUSACC
template<typename Coop, unsigned ginBackendMask>
struct mcclGinOutboxSession_internal;

struct mcclGinScratch_GetBufPtr;

template<typename Coop, unsigned ginBackendMask = MCCL_GIN_BACKEND_MASK_ALL>
struct mcclGinOutboxSession: mcclGinOutboxSession_internal<Coop, ginBackendMask> {
  MCCL_DEVICE_INLINE mcclGinOutboxSession(Coop, mcclGin_BackendMask<ginBackendMask> const&, mcclGinOutboxHandle handle, uint32_t index);
  MCCL_DEVICE_INLINE ~mcclGinOutboxSession();

  mcclGinOutboxSession(mcclGinOutboxSession const&) = delete; // non-copyable

  // Subdivide the capacity into (1<<nBufs_log2) buffers. Cooperative over all
  // threads in Coop but that can be partitioned across multiple subcoop's of which
  // exactly one must have subcoopIsNonTrivial=true. That is the one which will
  // do the heavy work.
  template<typename SubCoop>
  MCCL_DEVICE_INLINE void apportion(Coop, SubCoop, bool subcoopIsNonTrivial, int nBufs_log2, bool deferSync=false);
  template<typename SubCoop>
  MCCL_DEVICE_INLINE void waitBufs(SubCoop, int i0, int n);
  MCCL_DEVICE_INLINE mcclSymPtr<char> getBuf(int i) const;
  MCCL_DEVICE_INLINE mcclGinScratch_GetBufPtr make_getBufPtr(int i0) const;
  MCCL_DEVICE_INLINE mcclGinCounter_t getCounter(int i) const;
  MCCL_DEVICE_INLINE void advance(Coop, int n);
};
#endif

#if MCCL_CHECK_MUSACC
template<typename Coop, unsigned ginBackendMask>
struct mcclGinInboxA2ASession_internal;

struct mcclGinInboxA2A_GetBufPtr;

template<typename Coop, unsigned ginBackendMask = MCCL_GIN_BACKEND_MASK_ALL>
struct mcclGinInboxA2ASession: mcclGinInboxA2ASession_internal<Coop, ginBackendMask> {
  MCCL_DEVICE_INLINE mcclGinInboxA2ASession(Coop, mcclGin_BackendMask<ginBackendMask> const&, mcclTeam team, mcclGinInboxA2AHandle, uint32_t index);
  MCCL_DEVICE_INLINE ~mcclGinInboxA2ASession();

  mcclGinInboxA2ASession(mcclGinInboxA2ASession const&) = delete; // non-copyable

  // Subdivide the available space into individual buffers. Cooperative over all threads
  // in Coop but they can be partitioned into multiple subcoop's of which exactly
  // one must have subcoopIsNonTrivial=true. Before entry the nontrivial coop
  // must already be synced with threads doing waitRecvs/finishRecvs from the previous
  // round.
  // Required: nBufs_log2 <= mcclGinScratchMaxBufs_log2
  template<typename SubCoop>
  MCCL_DEVICE_INLINE void apportion(Coop, SubCoop, bool subcoopIsNonTrivial, int nBufs_log2);

  // When `stepLtPeers=true` we require `step < team.nRanks-1`
  MCCL_DEVICE_INLINE int getSendPeer(int step, bool stepLtPeers=false) const;
  MCCL_DEVICE_INLINE int getRecvPeer(int step, bool stepLtPeers=false) const;

  MCCL_DEVICE_INLINE mcclSymPtr<char> getBuf(int step) const;
  MCCL_DEVICE_INLINE mcclGinScratch_GetBufPtr make_getBufPtr(int step0) const;

  // Post sends for steps [step0, step0+nSteps). The lambdas take index in [0, nSteps).
  template<typename SubCoop, typename GetPtr, typename GetEltCount, typename GetCompletion>
  MCCL_DEVICE_INLINE void postSends(
    SubCoop, int step0, int nSteps,
    /*(int index, int peer)->mcclSymPtr<T>*/GetPtr getPtr,
    /*(int index, int peer)->int*/GetEltCount getEltCount,
    /*(int index, int peer)->mcclGin_???*/GetCompletion getCompletion
  );
  // Wait for recvs for steps [step0, step0+nSteps).
  template<typename SubCoop>
  MCCL_DEVICE_INLINE void waitRecvs(SubCoop, int step0, int nSteps);
  // Finish recvs for steps [step0, step0+nSteps).
  template<typename SubCoop>
  MCCL_DEVICE_INLINE void finishRecvs(SubCoop, int step0, int nSteps);

  // Move to next round of steps.
  MCCL_DEVICE_INLINE void endRound(Coop);
};
#endif

#endif // _MCCL_DEVICE_GIN_SCRATCH_H_

// Remove if we move to public "mccl_device/"
#include "gin_scratch__funcs.h"
