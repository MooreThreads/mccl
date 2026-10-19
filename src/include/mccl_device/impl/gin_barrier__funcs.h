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

#ifndef _MCCL_DEVICE_GIN_BARRIER__FUNCS_H_
#define _MCCL_DEVICE_GIN_BARRIER__FUNCS_H_
#include "gin_barrier__types.h"
#include "comm__types.h"

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop>::mcclGinBarrierSession(
    Coop coop, mcclGin net, mcclTeam team, mcclGinBarrierHandle handle, uint32_t barrierIndex
  ):
  mcclGinBarrierSession_internal<Coop>{coop, net, team, handle, (int)barrierIndex} {
  this->signal = handle.signal0 + barrierIndex * team.nRanks;
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop>::mcclGinBarrierSession(
    Coop coop, mcclGin net, mcclTeamTagRail, uint32_t barrierIndex
  ):
  mcclGinBarrierSession(coop, net, mcclTeamRail(net.comm), net.comm.hybridRailGinBarrier, barrierIndex) {
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop>::mcclGinBarrierSession(
    Coop coop, mcclGin net, mcclTeamTagWorld, uint32_t barrierIndex
  ):
  mcclGinBarrierSession(coop, net, mcclTeamWorld(net.comm), net.comm.worldGinBarrier, barrierIndex) {
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop>::~mcclGinBarrierSession() {
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrierSession<Coop>::sync(Coop, musa::memory_order ord, mcclGinFenceLevel fence) {
  this->coop.sync();
  #pragma unroll 1
  for (int i=this->coop.thread_rank(); i < this->team.nRanks-1; i += this->coop.size()) {
    int peer = 1 + this->team.rank + i;
    if (this->team.nRanks <= peer) peer -= this->team.nRanks;
    this->net.signal(
      this->team, peer, mcclGin_SignalInc{this->signal + this->team.rank},
      mcclCoopThread(), mcclGin_None(),
      mccl::utility::releaseOrderOf(ord) != musa::memory_order_relaxed
        ? musa::thread_scope_thread
        : musa::thread_scope_system
    );
    uint32_t* shadowPtr = (uint32_t*)this->net.getSignalShadowPtr(this->signal + peer);
    int waitVal = ++*shadowPtr;
    this->net.waitSignal(
      mcclCoopThread(), this->signal + peer, waitVal, 32,
      mccl::utility::acquireOrderOf(ord));
  }
  this->coop.sync();
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclResult_t mcclGinBarrierSession<Coop>::sync(Coop coop, musa::memory_order ord, mcclGinFenceLevel fence, uint64_t timeout) {
  (void)timeout;
  this->sync(coop, ord, fence);
  return mcclSuccess;
}
#endif

#endif // _MCCL_DEVICE_GIN_BARRIER__FUNCS_H_
