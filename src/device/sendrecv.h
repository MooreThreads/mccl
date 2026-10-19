/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "device.h"
#include "collectives.h"
#include "primitives.h"

// Parameterize the SIMPLE copy unroll so the host can select the deeper-unroll
// mp32 kernel without duplicating this work-batch implementation.
template<typename T, typename RedOp, int SimpleP2pUnroll>
struct RunWorkBatchP2p {
  static_assert(sizeof(T)==1, "SendRecv only works on single byte types T.");

  template<typename Proto>
  __device__ void runSend(int tid, int tn, int group, struct mcclDevWorkP2p* work) {
    size_t bytes = work->sendBytes;
    bool useLargeChunk = (work->sendIpcReg && mcclShmem.comm.isAllMtlink) || work->sendNetReg;
    int chunkSize = useLargeChunk ? MCCL_MAX_NET_SIZE : u32fp8Decode(work->sendChunkSize_u32fp8);
    int stepSize = useLargeChunk ? MCCL_MAX_NET_SIZE : mcclShmem.comm.p2pChunkSize;
    // The specialized copy8 kernel may be selected for one-step messages;
    // clamp so its inner unroll never advances past this work's bytes.
    if (!useLargeChunk && SimpleP2pUnroll == 8) {
      stepSize = bytes < size_t(chunkSize) ? (int)bytes : chunkSize;
    }
    Primitives<T, RedOp, FanAsymmetric<0, 1>, 1, Proto, 1>
      prims(tid, tn, nullptr, &work->sendRank, work->sendAddr, nullptr,
            /*redOpArg(ignored)=*/0, group, 1, 1, nullptr, work, stepSize);
    size_t cursor = 0;
    do {
      int n = min(size_t(chunkSize), bytes-cursor);
      prims.directSend(cursor, cursor, n);
      cursor += n;
    } while (cursor < bytes);
  }

  template<typename Proto>
  __device__ void runRecv(int tid, int tn, int group, struct mcclDevWorkP2p* work) {
    size_t bytes = work->recvBytes;
    bool useLargeChunk = (work->recvIpcReg && mcclShmem.comm.isAllMtlink) || work->recvNetReg;
    int chunkSize = useLargeChunk ? MCCL_MAX_NET_SIZE : u32fp8Decode(work->recvChunkSize_u32fp8);
    int stepSize = useLargeChunk ? MCCL_MAX_NET_SIZE : mcclShmem.comm.p2pChunkSize;
    if (!useLargeChunk && SimpleP2pUnroll == 8) {
      stepSize = bytes < size_t(chunkSize) ? (int)bytes : chunkSize;
    }
    Primitives<T, RedOp, FanAsymmetric<1, 0>, 1, Proto, 1>
      prims(tid, tn, &work->recvRank, nullptr, nullptr, work->recvAddr,
            /*redOpArg(ignored)=*/0, group, 1, 1, nullptr, work, stepSize);
    size_t cursor = 0;
    do {
      int n = min(size_t(chunkSize), bytes-cursor);
      prims.directRecv(cursor, n);
      cursor += n;
    } while (cursor < bytes);
  }

  __device__ __forceinline__ void run() {
    const int tid = threadIdx.x;
    const int tn = blockDim.x;
    const int wid = tid/WARP_SIZE;
    const int nWarps = tn/WARP_SIZE;
    const int lane = tid%WARP_SIZE;

    struct Shared {
      uint32_t workSendMask; // bitmasks of which work indices have send/recv
      uint32_t workRecvMask;
    };
    Shared* shared = (Shared*)mcclScratchForWarp(0);

    struct mcclDevWorkP2p* works = (mcclDevWorkP2p*)mcclShmem.workStorage;
    int nWorks = mcclShmem.nWorks;

    if (wid == 0) {
      // Modify the memory range of each work[] to reflect this channel's
      // partition of the work. Since integer divides are very heavy it's
      // best to do them all in one warp.
      int workIx = lane%16;
      int isSend = lane < 16 ? 0 : 1;
      bool hasWork = false;
      if (workIx < nWorks) {
        struct mcclDevWorkP2p* work = &works[workIx];
        size_t bytes = isSend ? work->sendBytes : work->recvBytes;
        int nParts = isSend ? work->nSendChannels : work->nRecvChannels;
        int part = mcclP2pChannelToPart(work->nP2pChannels, work->channelBase, mcclShmem.channelId);
        hasWork = (part < nParts);
        if (nParts != 0) {
          size_t partBeg, partEnd;
          mcclP2pPartBounds(nParts, part, bytes, &partBeg, &partEnd);
          (isSend ? work->sendAddr : work->recvAddr) = (char*)(isSend ? work->sendAddr : work->recvAddr) + partBeg;
          (isSend ? work->sendBytes : work->recvBytes) = partEnd - partBeg;
        }
      }
      // Coverity reports a possible thread divergence due to not all threads participating in the collective.
      // However, the code ensures that the participation is on a per-warp basis.
      // coverity[device_thread_diverged:FALSE]
      uint32_t mask = __ballot_sync(~0u, hasWork);
      if (lane == 0) {
        shared->workSendMask = mask>>16;
        shared->workRecvMask = mask & 0xffff;
      }
    }

    // The fastest way to compute a warp uniform division x/y in [0,32) is to
    // use each lane to guess a solution and count the ones that don't exceed
    // the numerator:
    //   __popc(__ballot_sync(~0u, y*(lane+1) <= x))
    // That takes 1/3 the time of standard division and about 3/4 the time of
    // approximate floating point division:
    //   __float2int_rd(__fdividef(float(x),float(y))).

    // nWarpPerWork = nWarps/nWorks
    int nWarpPerWork = __popc(__ballot_sync(~0u, nWorks*(lane+1) <= nWarps));
    int nRecvWarpPerWork = nWarpPerWork<=4 ? nWarpPerWork/2 : (nWarpPerWork-1)/2;
    int nSendWarpPerWork = nWarpPerWork<=4 ? nRecvWarpPerWork : nRecvWarpPerWork+1;
    // This might reduce nWarpPerWork which is probably desirable. It is better
    // to have a balanced number of reading and writing threads even if that
    // leaves warps unused.
    nWarpPerWork = nSendWarpPerWork + nRecvWarpPerWork;
    // The work index this warp belongs to: workIx = wid/nWarpPerWork
    int workIx = __popc(__ballot_sync(~0u, (lane+1)*nWarpPerWork <= wid));

    __syncthreads(); // Wait for works[] and shared->* to be updated by warp=0

    uint32_t workSendMask = shared->workSendMask;
    uint32_t workRecvMask = shared->workRecvMask;

    __syncthreads(); // release scratch space used by shared->*

    // Scatter fan-out segments are lowered to P2P works.  The legacy 2.11
    // kernel executed each segment with a send/recv half-block, whereas the
    // generic batch path below divides a block into warps per peer.  Preserve
    // the old segment execution shape only for this explicitly tagged work.
    if (nWorks != 0 && works[0].scatterFanout) {
      int group = 0;
      int halfThreads = (tn / 2) & ~(WARP_SIZE - 1);
      for (int ix = 0; ix < nWorks; ix++) {
        struct mcclDevWorkP2p* work = &works[ix];
        bool hasSend = 1 & (workSendMask >> ix);
        bool hasRecv = 1 & (workRecvMask >> ix);
        bool isCopy = work->sendRank == mcclShmem.comm.rank;
        if (isCopy) {
          reduceCopy<4, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>
            (tid, tn, 0, nullptr, false, 1, &work->sendAddr, 1,
             &work->recvAddr, (ssize_t)work->sendBytes);
        } else if (hasSend && hasRecv) {
          if (tid < halfThreads) {
            if (work->recvProtoLL) runRecv<ProtoLLInternal<0>>(tid, halfThreads, group, work);
            else runRecv<ProtoSimple<1, 1, SimpleP2pUnroll, 0, 0, 0>>(tid, halfThreads, group, work);
          } else {
            int subtid = tid - halfThreads;
            int subtn = tn - halfThreads;
            if (work->sendProtoLL) runSend<ProtoLLInternal<0>>(subtid, subtn, group + 1, work);
            else runSend<ProtoSimple<1, 1, SimpleP2pUnroll, 0, 0, 0>>(subtid, subtn, group + 1, work);
          }
          group += 2;
        } else if (hasSend) {
          if (tid >= tn - halfThreads) {
            int subtid = tid - (tn - halfThreads);
            if (work->sendProtoLL) runSend<ProtoLLInternal<0>>(subtid, halfThreads, group, work);
            else runSend<ProtoSimple<1, 1, SimpleP2pUnroll, 0, 0, 0>>(subtid, halfThreads, group, work);
          }
          group += 2;
        } else if (hasRecv) {
          if (tid < halfThreads) {
            if (work->recvProtoLL) runRecv<ProtoLLInternal<0>>(tid, halfThreads, group, work);
            else runRecv<ProtoSimple<1, 1, SimpleP2pUnroll, 0, 0, 0>>(tid, halfThreads, group, work);
          }
          group += 1;
        }
      }
      return;
    }
    if (nWorks <= workIx) return;

    // Thread range for whole work (send & recv combined)
    int subtid = tid - workIx*nWarpPerWork*WARP_SIZE;
    int subtn = nWarpPerWork*WARP_SIZE;
    struct mcclDevWorkP2p* work = &works[workIx];
#if __MUSA_ARCH__ == 320
    // Unregistered dense AllToAll is send/recv balanced but not perfectly
    // symmetric at every size. Bias the warp split from the host-side tuning.
    if (nWorks == 1 && work->p2pSendPercent && !work->sendIpcReg && !work->recvIpcReg &&
        !work->sendProtoLL && !work->recvProtoLL && mcclShmem.comm.nNodes == 1 &&
        mcclShmem.comm.nRanks == 8 && mcclShmem.comm.isAllMtlink &&
        work->sendRank >= 0 && work->recvRank >= 0 &&
        work->sendRank != mcclShmem.comm.rank && work->recvRank != mcclShmem.comm.rank) {
      // The host enables this bias only for the validated unregistered mp32
      // P2P-read path. Recheck the connector mode so a mixed/NET plan can never
      // inherit the split by accident.
      uint32_t sendFlags = mcclShmem.channel.peers[work->sendRank]->send[1].flags;
      uint32_t recvFlags = mcclShmem.channel.peers[work->recvRank]->recv[1].flags;
      if ((sendFlags & MCCL_P2P_READ) && (recvFlags & MCCL_P2P_READ)) {
        nSendWarpPerWork = max(1, min(nWarpPerWork-1, nWarpPerWork*work->p2pSendPercent/100));
        nRecvWarpPerWork = nWarpPerWork - nSendWarpPerWork;
      }
    }
    if (nWorks == 1 && work->sendIpcReg && work->recvIpcReg &&
        !work->sendProtoLL && !work->recvProtoLL && mcclShmem.comm.isAllMtlink &&
        work->sendRank != mcclShmem.comm.rank) {
      uint32_t sendFlags = mcclShmem.channel.peers[work->sendRank]->send[1].flags;
      uint32_t recvFlags = mcclShmem.channel.peers[work->recvRank]->recv[1].flags;
      if ((sendFlags & MCCL_P2P_READ) && (recvFlags & MCCL_P2P_READ)) {
        nSendWarpPerWork = 1;
        nRecvWarpPerWork = nWarpPerWork - 1;
      }
    }
#endif

    // A send primtive of sufficient size requires 2 musa barrier ids.
    constexpr int nSendWarpsForExtraGroup = MCCL_SIMPLE_EXTRA_GROUP_IF_NTHREADS_GE/WARP_SIZE;
    // Count up all group ids used below this workIx:
    int group, extra;
    // Each recv gets one group id:
    group = __popc(workRecvMask & ((1<<workIx)-1));
    // Sends accompanying recvs get one and maybe an extra:
    extra = (nSendWarpPerWork >= nSendWarpsForExtraGroup) ? 1 : 0;
    group += __popc((workSendMask & workRecvMask) & ((1<<workIx)-1))*(1+extra);
    // Sends without recvs use more warps so compute extra accordingly:
    extra = (nWarpPerWork >= nSendWarpsForExtraGroup) ? 1 : 0;
    group += __popc((workSendMask & ~workRecvMask) & ((1<<workIx)-1))*(1+extra);

    bool hasSend = 1 & (workSendMask>>workIx);
    bool hasRecv = 1 & (workRecvMask>>workIx);
    bool isCopy = work->sendRank == mcclShmem.comm.rank;
    bool isSend = !hasRecv || (hasSend && subtid < nSendWarpPerWork*WARP_SIZE);

    if (!isCopy && hasSend && hasRecv) {
      // Translate thread ids to reflect just this send or recv as opposed to whole work.
      if (isSend) {
        subtn = nSendWarpPerWork*WARP_SIZE;
      } else {
        subtid -= nSendWarpPerWork*WARP_SIZE;
        subtn = nRecvWarpPerWork*WARP_SIZE;
        group += 1 + (nSendWarpPerWork >= nSendWarpsForExtraGroup ? 1 : 0);
      }
    }

    if (isCopy) {
      reduceCopy<4, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>
        (subtid, subtn, 0, nullptr, false, 1, &work->sendAddr, 1, &work->recvAddr, (ssize_t)work->sendBytes);
    } else if (isSend) {
      if (work->sendProtoLL) {
        // TODO - We need this split LL to make sure we won't hang. We need more efficient way.
        runSend<ProtoLLInternal<0>>(subtid, subtn, group, work);
#if __MUSA_ARCH__ >= 310 && __MUSA_ARCH__ < 320
      } else if (work->sendCoalesced()) {
        runSend<ProtoSimple<1, mcclP2pCoalescedSteps, SimpleP2pUnroll, 0, 0, 0>>(subtid, subtn, group, work);
#endif
      } else {
        runSend<ProtoSimple<1, 1, SimpleP2pUnroll, 0, 0, 0>>(subtid, subtn, group, work);
      }
    } else {
      if (work->recvProtoLL) {
        // TODO - We need this split LL to make sure we won't hang. We need more efficient way.
        runRecv<ProtoLLInternal<0>>(subtid, subtn, group, work);
#if __MUSA_ARCH__ >= 310 && __MUSA_ARCH__ < 320
      } else if (work->recvCoalesced()) {
        runRecv<ProtoSimple<1, mcclP2pCoalescedSteps, SimpleP2pUnroll, 0, 0, 0>>(subtid, subtn, group, work);
#endif
      } else {
        runRecv<ProtoSimple<1, 1, SimpleP2pUnroll, 0, 0, 0>>(subtid, subtn, group, work);
      }
    }
  }
};

template<typename T, typename RedOp>
struct RunWorkBatch<mcclFuncSendRecv, T, RedOp, MCCL_ALGO_RING, MCCL_PROTO_SIMPLE>
    : RunWorkBatchP2p<T, RedOp, 4> {};
