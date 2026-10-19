/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _MCCL_DEVICE_GIN_BARRIER__FUNCS_H_
#define _MCCL_DEVICE_GIN_BARRIER__FUNCS_H_
#include "gin_barrier__types.h"

#ifdef __MUSACC__
template <typename Coop, typename Gin>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop, Gin>::mcclGinBarrierSession(
  Coop coop, Gin net, mcclTeam team, mcclGinBarrierHandle handle, uint32_t barrierIndex)
  : mcclGinBarrierSession_internal<Coop, Gin>{coop, net, team, handle, (int)barrierIndex} {
  this->signal = handle.signal0 + barrierIndex * team.nRanks;
  this->fenceAllContexts = false;
}
#endif

#ifdef __MUSACC__
template <typename Coop, typename Gin>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop, Gin>::mcclGinBarrierSession(Coop coop, Gin net, mcclTeamTagRail,
                                                                      uint32_t barrierIndex)
  : mcclGinBarrierSession(coop, net, mcclTeamRail(net.comm), net.comm.railGinBarrier, barrierIndex) {}
#endif

#ifdef __MUSACC__
template <typename Coop, typename Gin>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop, Gin>::mcclGinBarrierSession(Coop coop, Gin net, mcclTeamTagWorld,
                                                                      uint32_t barrierIndex)
  : mcclGinBarrierSession(coop, net, mcclTeamWorld(net.comm), net.comm.worldGinBarrier, barrierIndex) {}
#endif

// All-contexts constructors use context 0 as a prototype. The barrier iterates
// every context for signals, waits and flushes because MCCL uses independent QPs.
#ifdef __MUSACC__
template <typename Coop, typename Gin>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop, Gin>::mcclGinBarrierSession(
  Coop coop, mcclGinAllContexts allCtx, mcclTeam team, mcclGinBarrierHandle handle, uint32_t barrierIndex)
  : mcclGinBarrierSession_internal<Coop, Gin>{coop, Gin(allCtx.comm, 0), team, handle, (int)barrierIndex} {
  this->signal = handle.signal0 + barrierIndex * team.nRanks;
  this->fenceAllContexts = true;
}
#endif

#ifdef __MUSACC__
template <typename Coop, typename Gin>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop, Gin>::mcclGinBarrierSession(Coop coop, mcclGinAllContexts allCtx,
                                                                      mcclTeamTagRail, uint32_t barrierIndex)
  : mcclGinBarrierSession(coop, allCtx, mcclTeamRail(allCtx.comm), allCtx.comm.railGinBarrier, barrierIndex) {}
#endif

#ifdef __MUSACC__
template <typename Coop, typename Gin>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop, Gin>::mcclGinBarrierSession(Coop coop, mcclGinAllContexts allCtx,
                                                                      mcclTeamTagWorld, uint32_t barrierIndex)
  : mcclGinBarrierSession(coop, allCtx, mcclTeamWorld(allCtx.comm), allCtx.comm.worldGinBarrier, barrierIndex) {}
#endif

#ifdef __MUSACC__
template <typename Coop, typename Gin>
MCCL_DEVICE_INLINE mcclGinBarrierSession<Coop, Gin>::~mcclGinBarrierSession() {}
#endif

#ifdef __MUSACC__
template <typename Coop, typename Gin>
template <bool EnableTimeout>
MCCL_DEVICE_INLINE mcclResult_t mcclGinBarrierSession_internal<Coop, Gin>::syncInternal(
  Coop, musa::memory_order ord, mcclGinFenceLevel fence, uint64_t timeoutCycles) {
  uint64_t startCycle = clock64();
  mcclResult_t ret = mcclSuccess;
  mcclResult_t flushResult = mcclSuccess;
  this->coop.sync();

  // Drain outgoing puts/gets across either the bound context or every GIN context on the
  // comm. The multi-context branch flattens (ctx, peer) to 1D and assigns one (ctx, peer)
  // pair per thread so the flush is parallelised on both axes.
  auto remaining = [&]() {
    uint64_t elapsed = clock64() - startCycle;
    return elapsed >= timeoutCycles ? uint64_t(0) : timeoutCycles - elapsed;
  };
  auto fenceFlush = [&](musa::memory_order order) -> mcclResult_t {
    if (this->fenceAllContexts) {
      int nCtx = (int)this->net.comm.ginContextCount;
      if MCCL_IF_CONSTEXPR (EnableTimeout) {
        // A timed flush snapshots the queue without submitting another WQE.
        // Share one timeout budget across contexts and the subsequent waits.
        for (int ctx = this->coop.thread_rank(); ctx < nCtx; ctx += this->coop.size()) {
          Gin scratch(this->net.comm, ctx, this->net.resourceSharingMode);
          mcclResult_t r = scratch.flush(mcclCoopThread{}, order, mcclGin_None{}, remaining());
          if (r != mcclSuccess) return r;
        }
        return mcclSuccess;
      }
      int nPeers = this->team.nRanks;
      int total = nCtx * nPeers;
      #pragma unroll 1
      for (int i = this->coop.thread_rank(); i < total; i += this->coop.size()) {
        int ctx = i / nPeers;
        int peer = i - ctx * nPeers;
        Gin scratch(this->net.comm, ctx, this->net.resourceSharingMode);
        mcclGinRequest_t req;
        scratch.flushAsync(this->team, (uint32_t)peer, &req);
        scratch.wait(req, mcclCoopThread{}, mcclGin_None{}, order);
      }
    } else {
      if MCCL_IF_CONSTEXPR (EnableTimeout) {
        return this->net.flush(this->coop, order, mcclGin_None{}, remaining());
      } else {
        this->net.flush(this->coop, order);
      }
    }
    return mcclSuccess;
  };
  auto signalPeer = [&](Gin& net, int peer) {
    net.signal(this->team, peer, mcclGin_StrongSignalInc{this->signal + this->team.rank}, mcclCoopThread(), mcclGin_None(),
               mccl::utility::releaseOrderOf(ord) != musa::memory_order_relaxed ? musa::thread_scope_thread :
                                                                                  musa::thread_scope_system);
  };

  auto waitForPeer = [&](Gin& net, int peer) -> mcclResult_t {
    uint32_t* shadowPtr = (uint32_t*)net.getSignalShadowPtr(this->signal + peer);
    int waitVal = ++*shadowPtr;
    if MCCL_IF_CONSTEXPR (EnableTimeout) {
      return net.waitSignal(mcclCoopThread{}, this->signal + peer, waitVal, 32,
                            mccl::utility::acquireOrderOf(ord), remaining());
    } else {
      net.waitSignal(mcclCoopThread(), this->signal + peer, waitVal, 32, mccl::utility::acquireOrderOf(ord));
    }
    return mcclSuccess;
  };

  if MCCL_IF_CONSTEXPR (EnableTimeout) {
    startCycle = clock64();
  }

  if ((fence & mcclGinFenceLevel::Put) && !this->net._supportsStrongSignal()) {
    flushResult = fenceFlush(mccl::utility::acquireOrderOf(ord));
  }

  // Signal/wait with the calling rank's own slot included on Put so self-puts get the same
  // visibility guarantee as puts to other peers. Peer rotation `peer = (rank+1+i) % nRanks`
  // spreads the load and visits self last (only when Put is requested).
  int nPeerSigs = (fence & mcclGinFenceLevel::Put) ? this->team.nRanks : this->team.nRanks - 1;
  if (this->fenceAllContexts) {
    // Signal on each context, not just context 0: signals and puts on different QPs are
    // not ordered at the receiving NIC, so a ctx-0 signal could overtake an in-flight
    // ctx-X put. Each context has its own signal memory and shadow slot for the same
    // signal id, so no extra slot allocation is needed.
    int nCtx = (int)this->net.comm.ginContextCount;
    int total = nCtx * nPeerSigs;
    #pragma unroll 1
    for (int i = this->coop.thread_rank(); i < total; i += this->coop.size()) {
      // Unflatten i back into (ctx, peerStep): ctx picks the GIN context to signal on,
      // peerStep is the index into the peer rotation (peer is computed just below).
      int ctx = i / nPeerSigs;
      int peerStep = i - ctx * nPeerSigs;
      int peer = 1 + this->team.rank + peerStep;
      if (this->team.nRanks <= peer) peer -= this->team.nRanks;
      Gin scratch(this->net.comm, ctx, this->net.resourceSharingMode);
      signalPeer(scratch, peer);
    }
    #pragma unroll 1
    for (int i = this->coop.thread_rank(); i < total; i += this->coop.size()) {
      int ctx = i / nPeerSigs;
      int peerStep = i - ctx * nPeerSigs;
      int peer = 1 + this->team.rank + peerStep;
      if (this->team.nRanks <= peer) peer -= this->team.nRanks;
      Gin scratch(this->net.comm, ctx, this->net.resourceSharingMode);
      if ((ret = waitForPeer(scratch, peer)) != mcclSuccess) break;
    }
  } else {
    #pragma unroll 1
    for (int i = this->coop.thread_rank(); i < nPeerSigs; i += this->coop.size()) {
      int peer = 1 + this->team.rank + i;
      if (this->team.nRanks <= peer) peer -= this->team.nRanks;
      signalPeer(this->net, peer);
    }
    #pragma unroll 1
    for (int i = this->coop.thread_rank(); i < nPeerSigs; i += this->coop.size()) {
      int peer = 1 + this->team.rank + i;
      if (this->team.nRanks <= peer) peer -= this->team.nRanks;
      if ((ret = waitForPeer(this->net, peer)) != mcclSuccess) break;
    }
  }

  // Post-signal flush ensures our prior gets have completed before the barrier returns.
  // Placed after signal/wait so peers don't have to wait for our gets to complete.
  // A timed-out lane must still enter the collective flush: it contains coop
  // synchronizations that the other lanes will reach.
  if (fence & mcclGinFenceLevel::Get) {
    mcclResult_t r = fenceFlush(mccl::utility::acquireOrderOf(ord));
    if (r != mcclSuccess) flushResult = r;
  }
  goto exit; // Silence a compiler warning.
exit:
  this->coop.sync();
  return ret != mcclSuccess ? ret : flushResult;
}
#endif

#ifdef __MUSACC__
template <typename Coop, typename Gin>
MCCL_DEVICE_INLINE void mcclGinBarrierSession<Coop, Gin>::sync(Coop coop, musa::memory_order ord, mcclGinFenceLevel fence) {
  (void)(this->template syncInternal</*EnableTimeout=*/false>(coop, ord, fence, 0ULL));
}
#endif

#ifdef __MUSACC__
template <typename Coop, typename Gin>
MCCL_DEVICE_INLINE mcclResult_t mcclGinBarrierSession<Coop, Gin>::sync(Coop coop, musa::memory_order ord,
                                                                  mcclGinFenceLevel fence, uint64_t timeoutCycles) {
  return this->template syncInternal</*EnableTimeout=*/true>(coop, ord, fence, timeoutCycles);
}
#endif

// Free-function GIN barrier: thin wrappers around session construct + sync + destruct.
#ifdef __MUSACC__
template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop coop, mcclGin gin, mcclTeam team, mcclGinBarrierHandle handle,
                                       uint32_t index, musa::memory_order ord, mcclGinFenceLevel fence) {
  mcclGinBarrierSession<Coop> session(coop, gin, team, handle, index);
  session.sync(coop, ord, fence);
}

template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop coop, mcclGin gin, mcclTeamTagRail tag, uint32_t index,
                                       musa::memory_order ord, mcclGinFenceLevel fence) {
  mcclGinBarrierSession<Coop> session(coop, gin, tag, index);
  session.sync(coop, ord, fence);
}

template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop coop, mcclGin gin, mcclTeamTagWorld tag, uint32_t index,
                                       musa::memory_order ord, mcclGinFenceLevel fence) {
  mcclGinBarrierSession<Coop> session(coop, gin, tag, index);
  session.sync(coop, ord, fence);
}

template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop coop, mcclGinAllContexts allCtx, mcclTeam team, mcclGinBarrierHandle handle,
                                       uint32_t index, musa::memory_order ord, mcclGinFenceLevel fence) {
  mcclGinBarrierSession<Coop> session(coop, allCtx, team, handle, index);
  session.sync(coop, ord, fence);
}

template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop coop, mcclGinAllContexts allCtx, mcclTeamTagRail tag, uint32_t index,
                                       musa::memory_order ord, mcclGinFenceLevel fence) {
  mcclGinBarrierSession<Coop> session(coop, allCtx, tag, index);
  session.sync(coop, ord, fence);
}

template <typename Coop>
MCCL_DEVICE_INLINE void mcclGinBarrier(Coop coop, mcclGinAllContexts allCtx, mcclTeamTagWorld tag, uint32_t index,
                                       musa::memory_order ord, mcclGinFenceLevel fence) {
  mcclGinBarrierSession<Coop> session(coop, allCtx, tag, index);
  session.sync(coop, ord, fence);
}
#endif

#endif // _MCCL_DEVICE_GIN_BARRIER__FUNCS_H_
