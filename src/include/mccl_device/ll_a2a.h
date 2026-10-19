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

#ifndef _MCCL_DEVICE_LL_A2A_H_
#define _MCCL_DEVICE_LL_A2A_H_
#include "impl/core__types.h"

struct mcclLLA2AHandle;

MCCL_EXTERN_C __host__ int mcclLLA2ACalcSlots(int maxElts, int maxEltSize);

MCCL_EXTERN_C __host__ mcclResult_t mcclLLA2ACreateRequirement(int nBlocks, int nSlots, mcclLLA2AHandle_t* outHandle, mcclDevResourceRequirements_t* outReq);

#ifdef __MUSACC__
template<typename Coop>
struct mcclLLA2ASession_internal;

template<typename Coop>
struct mcclLLA2ASession: mcclLLA2ASession_internal<Coop> {
  MCCL_DEVICE_INLINE mcclLLA2ASession(Coop, mcclDevComm const&, mcclTeam, mcclLLA2AHandle, uint32_t block, int maxElts, bool multimem=false, mcclMultimemHandle mmHandle={});

  MCCL_DEVICE_INLINE ~mcclLLA2ASession();

  mcclLLA2ASession(mcclLLA2ASession const&) = delete; // Sessions are not copyable

  template<typename T>
  MCCL_DEVICE_INLINE void send(int peer, int slot, T data);

  template<typename T>
  MCCL_DEVICE_INLINE void bcast(int slot, T data);

  template<typename T>
  MCCL_DEVICE_INLINE T recv(int slot);

  template<int MinEltCount, int MaxEltCount, typename T>
  MCCL_DEVICE_INLINE void recvUnrolled(int eltStart, int eltCount, int eltStride, T(&vals)[MaxEltCount]);

  template<int Unroll, typename Elt, typename EltToAcc, typename Reduce>
  MCCL_DEVICE_INLINE auto recvReduce(int eltStart, int eltCount, int eltStride, EltToAcc eltToAcc, Reduce red)
    -> decltype(eltToAcc(mccl::utility::declval<Elt>())) ;

  // End an alltoall region. For every peer in team you must have done both of the
  // following each of which can be accomplished using any thread in coop:
  //  1. Targeted that peer with at least one send().
  //  2. Received from a slot targeted by that peer.
  MCCL_DEVICE_INLINE void endEpoch(Coop);
};
#endif

#endif // _MCCL_DEVICE_LL_A2A_H_
