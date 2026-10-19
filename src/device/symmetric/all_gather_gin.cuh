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

#ifndef MCCL_DEVICE_SYMMETRIC_ALL_GATHER_GIN_CUH_
#define MCCL_DEVICE_SYMMETRIC_ALL_GATHER_GIN_CUH_

#include "sym_kernels.h"
#include "kernel.cuh"
#include "all_gather.cuh"
#include "primitives.cuh"
#include "gin_scratch__types.h"

// NCCL's hierarchical rail-ring semantics, using PH1 P2P local distribution.
__device__ __forceinline__ void mcclSymkRun_AllGather_RailRing_LsaSTMC(mcclSymkDevWorkArgs const* args) {
  mcclCoopCta cta;
  mcclSymkArgsHandler handler{args};
  mcclTeam rail = mcclTeamRail(handler.comm);
  mcclGin gin(handler.comm, int(blockIdx.x % handler.comm.ginContextCount));
  mcclGinSignal_t railSignals = args->kcomm.ginSyncHandle.railSignals + blockIdx.x * rail.nRanks;
  mcclBarrierSession<mcclCoopCta> bar(cta, mcclTeamTagWorld(), gin, blockIdx.x, /*multimem=*/false);
  int nextPeer = (rail.rank + 1) % rail.nRanks;
  int prevPeer = (rail.rank + rail.nRanks - 1) % rail.nRanks;
  uint64_t* localSignalPtr = gin.getSignalShadowPtr(railSignals + prevPeer);
  uint64_t localSignalValue = *localSignalPtr;
  constexpr int chunkSize = 16 << 10;

  bar.sync(cta, musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);
  handler.forEachWorkNoFusion<char>([&] __device__(size_t nElts, size_t nAllElts,
                                            mcclSymPtr<char> input, mcclSymPtr<char> output) {
    // ponytail: serialize rail transfer and local broadcast. PH1's deployed
    // compiler lowers counted/named barriers to a whole-CTA barrier; restore
    // overlapping warp groups only after subgroup synchronization is qualified.
    int ownWorld = mcclTeamRankToWorld(handler.comm, rail, rail.rank);
    for (size_t i = threadIdx.x; i < nElts; i += blockDim.x) {
      char value = input.localPtr()[i];
      for (int r = 0; r < mcclTeamLsa(handler.comm).nRanks; ++r)
        output.lsaPtr(r)[ownWorld*nAllElts + i] = value;
    }
    mccl::utility::fenceReleaseSystem();
    cta.sync();
    for (int step = 0; step < rail.nRanks - 1; ++step) {
      int sendPeer = (rail.rank - step + rail.nRanks) % rail.nRanks;
      int recvPeer = (sendPeer + rail.nRanks - 1) % rail.nRanks;
      int sendWorld = mcclTeamRankToWorld(handler.comm, rail, sendPeer);
      int recvWorld = mcclTeamRankToWorld(handler.comm, rail, recvPeer);
      for (size_t offset = 0; offset < nElts; offset += chunkSize) {
        size_t bytes = min(nElts - offset, size_t(chunkSize));
        mcclSymPtr<char> src = output + sendWorld*nAllElts + offset;
        if (sendPeer == rail.rank) src = input + offset;
        gin.put(rail, nextPeer, output + sendWorld*nAllElts + offset, src, bytes,
                mcclGin_SignalInc{railSignals + rail.rank}, mcclGin_None{}, cta);
        gin.waitSignal(cta, railSignals + prevPeer, ++localSignalValue, 32);
        for (size_t i = threadIdx.x; i < bytes; i += blockDim.x) {
          char value = output.localPtr()[recvWorld*nAllElts + offset + i];
          for (int r = 0; r < mcclTeamLsa(handler.comm).nRanks; ++r)
            output.lsaPtr(r)[recvWorld*nAllElts + offset + i] = value;
        }
        mccl::utility::fenceReleaseSystem();
        cta.sync();
      }
    }
    gin.flush(cta);
  });
  if (threadIdx.x == 0) *localSignalPtr = localSignalValue;
  bar.sync(cta, musa::memory_order_release, mcclGinFenceLevel::Relaxed);
}

#endif // MCCL_DEVICE_SYMMETRIC_ALL_GATHER_GIN_CUH_
