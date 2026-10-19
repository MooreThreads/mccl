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

#ifndef _MCCL_DEVICE_BARRIER__FUNCS_H_
#define _MCCL_DEVICE_BARRIER__FUNCS_H_
#include "barrier__types.h"
#include "lsa_barrier__funcs.h"
#include "gin_barrier__funcs.h"
#include "../utility.h"

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclBarrierSession<Coop>::mcclBarrierSession(
    Coop coop, mcclTeam innerTeam, mcclTeam outerTeam, mcclGin gin,
    mcclLsaBarrierHandle innerHandle, mcclGinBarrierHandle outerHandle,
    uint32_t index, bool multimem, mcclMultimemHandle innerMmHandle
  ):
  mcclBarrierSession_internal<Coop>(coop,
    mccl::utility::present(gin),
    mccl::utility::present(coop, gin.comm, innerTeam, innerHandle, index, multimem, innerMmHandle),
    mccl::utility::present(coop, gin, outerTeam, outerHandle, index)
  ) {
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclBarrierSession<Coop>::mcclBarrierSession(
    Coop coop, mcclTeamTagWorld, mcclGin gin, uint32_t index, bool multimem
  ):
  mcclBarrierSession<Coop>(
    coop, mcclTeamLsa(gin.comm), mcclTeamRail(gin.comm), gin,
    gin.comm.hybridLsaBarrier, gin.comm.hybridRailGinBarrier,
    index, multimem, gin.comm.lsaMultimem
  ) {
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclBarrierSession<Coop>::mcclBarrierSession(
    Coop coop, mcclTeamTagLsa, mcclDevComm const& comm, uint32_t index, bool multimem
  ):
  mcclBarrierSession_internal<Coop>(coop,
    mccl::utility::Absent(),
    mccl::utility::present(coop, comm, mcclTeamLsa(comm), comm.lsaBarrier, index, multimem, comm.lsaMultimem),
    mccl::utility::Absent()
  ) {
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclBarrierSession<Coop>::mcclBarrierSession(
    Coop coop, mcclTeamTagRail, mcclGin gin, uint32_t index
  ):
  mcclBarrierSession_internal<Coop>(coop,
    mccl::utility::present(gin),
    mccl::utility::Absent(),
    mccl::utility::present(coop, gin, mcclTeamRail(gin.comm), gin.comm.hybridRailGinBarrier, index)
  ) {
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclLsaBarrierSession<Coop>& mcclBarrierSession<Coop>::lsaBarrier() {
  return this->innerLsaBar.thing;
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop>& mcclBarrierSession<Coop>::ginBarrier() {
  return this->outerGinBar.thing;
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE void mcclBarrierSession<Coop>::sync(Coop, musa::memory_order ord, mcclGinFenceLevel fence) {
  if (this->innerLsaBar.present) {
    this->innerLsaBar.thing.sync(this->coop, this->outerGinBar.present ? mccl::utility::releaseOrderOf(ord) : ord);
  }
  if (this->outerGinBar.present) {
    this->outerGinBar.thing.sync(this->coop, this->innerLsaBar.present ? mccl::utility::acquireOrderOf(ord) : ord, fence);
  }
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclResult_t mcclBarrierSession<Coop>::sync(Coop coop, musa::memory_order ord, mcclGinFenceLevel fence, uint64_t timeout) {
  (void)timeout;
  this->sync(coop, ord, fence);
  return mcclSuccess;
}
#endif

#endif // _MCCL_DEVICE_BARRIER__FUNCS_H_
