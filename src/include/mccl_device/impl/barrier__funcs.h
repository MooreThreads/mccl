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
#if defined(MCCL_OS_LINUX)
#include "gin_barrier__funcs.h"
#endif
#include "../utility.h"

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE mcclBarrierSession<Coop>::mcclBarrierSession(Coop coop, mcclTeam innerTeam, mcclTeam outerTeam,
                                                                mcclGin gin, mcclLsaBarrierHandle innerHandle,
                                                                mcclGinBarrierHandle outerHandle, uint32_t index,
                                                                bool multimem, mcclMultimemHandle innerMmHandle)
  : mcclBarrierSession_internal<Coop>(
      coop, mccl::utility::present(gin),
      mccl::utility::present(coop, gin.comm, innerTeam, innerHandle, index, multimem, innerMmHandle),
      mccl::utility::present(coop, gin, outerTeam, outerHandle, index), mccl::utility::Absent()) {}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE mcclBarrierSession<Coop>::mcclBarrierSession(Coop coop, mcclTeamTagWorld, mcclGin gin,
                                                                uint32_t index, bool multimem)
  : mcclBarrierSession_internal<Coop>(
      coop, mccl::utility::present(gin),
      mccl::utility::present(coop, gin.comm, mcclTeamLsa(gin.comm), gin.comm.hybridLsaBarrier, index, multimem,
                             gin.comm.lsaMultimem),
      mccl::utility::present(coop, gin, mcclTeamRail(gin.comm), gin.comm.hybridRailGinBarrier, index),
      mccl::utility::present(coop, gin,
                             mcclTeam{gin.comm.nRanks / gin.comm.ginContextStride,
                                      gin.comm.rank / gin.comm.ginContextStride, gin.comm.ginContextStride},
                             gin.comm.hybridDenseGinBarrier, index)) {}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE mcclBarrierSession<Coop>::mcclBarrierSession(Coop coop, mcclTeamTagLsa, mcclDevComm const& comm,
                                                                uint32_t index, bool multimem)
  : mcclBarrierSession_internal<Coop>(coop, mccl::utility::Absent(),
                                      mccl::utility::present(coop, comm, mcclTeamLsa(comm), comm.hybridLsaBarrier,
                                                             index, multimem, comm.lsaMultimem),
                                      mccl::utility::Absent(), mccl::utility::Absent()) {}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE mcclBarrierSession<Coop>::mcclBarrierSession(Coop coop, mcclTeamTagRail, mcclGin gin, uint32_t index)
  : mcclBarrierSession_internal<Coop>(coop, mccl::utility::present(gin), mccl::utility::Absent(),
                                      mccl::utility::present(coop, gin, mcclTeamRail(gin.comm),
                                                             gin.comm.hybridRailGinBarrier, index),
                                      mccl::utility::Absent()) {}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE mcclLsaBarrierSession<Coop>& mcclBarrierSession<Coop>::lsaBarrier() {
  return this->innerLsaBar.thing;
}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop>& mcclBarrierSession<Coop>::ginBarrier() {
  return this->outerRailGinBar.thing;
}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE void mcclBarrierSession<Coop>::selectBarrierAlgo(mcclGinFenceLevel fence, bool* needsLsaBarrier,
                                                                    bool* needsRailGinBarrier,
                                                                    bool* needsDenseGinBarrier,
                                                                    bool* needsProducerFlush) const {
  *needsProducerFlush = false;

  // Barrier on TeamLsa
  if (!this->gin.present) {
    *needsLsaBarrier = this->innerLsaBar.present;
    *needsRailGinBarrier = false;
    *needsDenseGinBarrier = false;
    return;
  }

  // Barrier on TeamRail
  if (!this->innerLsaBar.present) {
    *needsLsaBarrier = false;
    *needsRailGinBarrier = true;
    *needsDenseGinBarrier = false;
    return;
  }

  bool wantPut = fence & mcclGinFenceLevel::Put;
  const mcclDevComm& comm = this->gin.thing.comm;

  // Use the hierarchical barrier if:
  // (1) Remote data visibility is not needed or
  // (2) The only GIN connections that exist are the rail team
  if (!wantPut || comm.ginContextStride == mcclTeamRail(comm).stride) {
    *needsLsaBarrier = this->innerLsaBar.present;
    *needsRailGinBarrier = this->outerRailGinBar.present;
    *needsDenseGinBarrier = false;
    return;
  }

  // Optimize for the auto-flush fence path.
  if (this->outerDenseGinBar.present && this->gin.thing._flushesAllPutsOnAnySignal()) {
    *needsLsaBarrier = this->innerLsaBar.present;
    *needsRailGinBarrier = this->outerRailGinBar.present;
    *needsDenseGinBarrier = false;
    *needsProducerFlush = true;
    return;
  }

  // If all ranks are connected via GIN, use a dense GIN barrier (=full GIN barrier) to sync all ranks.
  if (comm.ginContextStride == 1) {
    *needsLsaBarrier = false;
    *needsRailGinBarrier = false;
    *needsDenseGinBarrier = this->outerDenseGinBar.present;
    return;
  }

  // Else, GIN is denser than the rail team but not fully connected.
  // LSA barrier first, then a GIN barrier among all connected ranks.
  // Note: GIN is never less dense than mcclTeamRail (checked in DevCommCreate).
  *needsLsaBarrier = this->innerLsaBar.present;
  *needsRailGinBarrier = false;
  *needsDenseGinBarrier = this->outerDenseGinBar.present;
}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE void mcclBarrierSession<Coop>::sync(Coop, musa::memory_order ord, mcclGinFenceLevel fence) {
  bool needsLsaBarrier, needsRailGinBarrier, needsDenseGinBarrier, needsProducerFlush;
  selectBarrierAlgo(fence, &needsLsaBarrier, &needsRailGinBarrier, &needsDenseGinBarrier, &needsProducerFlush);
  if (needsProducerFlush) {
    // Push this rank's own puts out before the barrier so peers' auto-flush makes them visible.
    this->gin.thing.flush(this->coop, mccl::utility::releaseOrderOf(ord));
  }
  if (needsLsaBarrier) {
    this->innerLsaBar.thing.sync(
      this->coop, (needsRailGinBarrier || needsDenseGinBarrier) ? mccl::utility::releaseOrderOf(ord) : ord);
  }
  if (needsRailGinBarrier) {
    this->outerRailGinBar.thing.sync(this->coop, needsLsaBarrier ? mccl::utility::acquireOrderOf(ord) : ord, fence);
  }
  if (needsDenseGinBarrier) {
    this->outerDenseGinBar.thing.sync(this->coop, needsLsaBarrier ? mccl::utility::acquireOrderOf(ord) : ord, fence);
  }
}
#endif

#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE mcclResult_t mcclBarrierSession<Coop>::sync(Coop, musa::memory_order ord, mcclGinFenceLevel fence,
                                                               uint64_t timeoutCycles) {
  bool needsLsaBarrier, needsRailGinBarrier, needsDenseGinBarrier, needsProducerFlush;
  selectBarrierAlgo(fence, &needsLsaBarrier, &needsRailGinBarrier, &needsDenseGinBarrier, &needsProducerFlush);

  mcclResult_t flushResult = mcclSuccess;

  if (needsProducerFlush) {
    // Push this rank's own puts out before the barrier so peers' auto-flush makes them visible.
    uint64_t startCycle = clock64();
    flushResult = this->gin.thing.flush(this->coop, mccl::utility::releaseOrderOf(ord), mcclGin_None{}, timeoutCycles);
    uint64_t elapsed = clock64() - startCycle;
    timeoutCycles -= min(elapsed, timeoutCycles);
    // As with the barriers below, threads within a coop don't synchronize about the timeout
    // condition, so we must not return early here: every thread has to reach the coop syncs below.
  }

  mcclResult_t lsaResult = mcclSuccess, railResult = mcclSuccess, denseResult = mcclSuccess;

  if (needsLsaBarrier) {
    uint64_t startCycle = clock64();
    lsaResult = this->innerLsaBar.thing.sync(
      this->coop, (needsRailGinBarrier || needsDenseGinBarrier) ? mccl::utility::releaseOrderOf(ord) : ord,
      timeoutCycles);
    uint64_t elapsed = clock64() - startCycle;
    timeoutCycles -= min(elapsed, timeoutCycles);
    // Because threads within a coop don't synchronize about the timeout condition,
    // we need to invoke the second barrier even if the first one times out,
    // to ensure that all the threads arrive at the coop sync.
  }

  if (needsRailGinBarrier) {
    railResult = this->outerRailGinBar.thing.sync(
      this->coop, needsLsaBarrier ? mccl::utility::acquireOrderOf(ord) : ord, fence, timeoutCycles);
  }

  if (needsDenseGinBarrier) {
    denseResult = this->outerDenseGinBar.thing.sync(
      this->coop, needsLsaBarrier ? mccl::utility::acquireOrderOf(ord) : ord, fence, timeoutCycles);
  }

  if (flushResult != mcclSuccess) return flushResult;
  if (lsaResult != mcclSuccess) return lsaResult;
  if (railResult != mcclSuccess) return railResult;
  return denseResult;
}
#endif

// Free-function hybrid barrier: thin wrappers around session construct + sync + destruct.
#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE void mcclBarrier(Coop coop, mcclTeamTagWorld tag, mcclGin gin, uint32_t index,
                                    musa::memory_order ord, mcclGinFenceLevel fence, bool multimem) {
  mcclBarrierSession<Coop> session(coop, tag, gin, index, multimem);
  session.sync(coop, ord, fence);
}

template <typename Coop>
MCCL_DEVICE_INLINE void mcclBarrier(Coop coop, mcclTeamTagRail tag, mcclGin gin, uint32_t index, musa::memory_order ord,
                                    mcclGinFenceLevel fence) {
  mcclBarrierSession<Coop> session(coop, tag, gin, index);
  session.sync(coop, ord, fence);
}
#endif

#endif // _MCCL_DEVICE_BARRIER__FUNCS_H_
