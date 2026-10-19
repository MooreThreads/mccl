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

// Native MUSA GIN rail-ring. S5000 has no multimem interface, so this path
// uses ordinary symmetric-window puts and leaves multimem as an explicit
// fallback in the non-GIN kernels.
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
  constexpr int ringThreads = WARP_SIZE;
  constexpr int chunkSize = 16 << 10;

  __shared__ mccl_mbarrier_t tmaBarrier;
  __shared__ uint4 tmaPayload[1];
  if (threadIdx.x == 0) mccl_mbarrier_init(&tmaBarrier, 1);
  cta.sync();

  bar.sync(cta, musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);
  handler.forEachWork<char>([&] __device__(int, int, size_t nElts, size_t nAllElts,
                                            mcclSymPtr<char> input, mcclSymPtr<char> output) {
    // Exercise the native global->shared transaction on aligned input. The
    // staged bytes are only a local prefetch; GIN continues to own transport.
    if (threadIdx.x == 0 && mcclSymkTmaNativeSupported() && nElts >= 16 &&
        (reinterpret_cast<uintptr_t>(input.localPtr()) & 15) == 0) {
      mccl_cp_async_bulk_global_to_shared(tmaPayload, input.localPtr(), &tmaBarrier, 16);
      mccl_mbarrier_token_t token = mccl_barrier_arrive1_tx_relaxed(&tmaBarrier, 16);
      mccl_barrier_try_wait_token_relaxed(&tmaBarrier, token);
    }
    cta.sync();
    if (threadIdx.x < ringThreads) {
      mcclCoopWarpSpan warp0(0, 1, 0);
      for (int step = 0; step < rail.nRanks - 1; ++step) {
        int dataPeer = (rail.rank - step + rail.nRanks) % rail.nRanks;
        int dataWorld = mcclTeamRankToWorld(handler.comm, rail, dataPeer);
        size_t remaining = nElts;
        size_t offset = 0;
        while (remaining != 0) {
          size_t bytes = min(remaining, size_t(chunkSize));
          if (dataPeer != rail.rank) {
            gin.waitSignal(warp0, railSignals + prevPeer, localSignalValue + 1, 32);
            ++localSignalValue;
          }
          mcclSymPtr<char> src = output + dataWorld*nAllElts + offset;
          if (dataPeer == rail.rank) src = input + offset;
          gin.put(rail, nextPeer, output + dataWorld*nAllElts + offset, src, bytes,
                  mcclGin_SignalInc{railSignals + rail.rank}, mcclGin_None{}, warp0);
          offset += bytes;
          remaining -= bytes;
        }
      }
      gin.flush(warp0);
    }
  });

  if (threadIdx.x == ringThreads) *localSignalPtr = localSignalValue;
  bar.sync(cta, musa::memory_order_release, mcclGinFenceLevel::Relaxed);
}

#endif // MCCL_DEVICE_SYMMETRIC_ALL_GATHER_GIN_CUH_
