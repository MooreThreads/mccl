/*************************************************************************
 * Copyright (c) 2026, Moore Threads CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef MCCL_DEVICE_SYMMETRIC_REDUCE_SCATTER_GIN_CUH_
#define MCCL_DEVICE_SYMMETRIC_REDUCE_SCATTER_GIN_CUH_

#include "sym_kernels.h"
#include "kernel.cuh"
#include "reduce_scatter.cuh"
#include "primitives.cuh"
#include "gin_scratch__types.h"
#include "data_ops.cuh"

template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_ReduceScatter_RailA2A_Native(mcclSymkDevWorkArgs const* args) {
  mcclCoopCta cta;
  mcclSymkArgsHandler handler{args};
  mcclTeam rail = mcclTeamRail(handler.comm);
  if (rail.nRanks <= 1 || handler.comm.ginContextCount == 0) {
    mcclSymkRun_ReduceScatter_LD<Red, T>(args);
    return;
  }
  mcclGin gin(handler.comm, int(blockIdx.x % handler.comm.ginContextCount));
  mcclGinInboxA2ASession<mcclCoopCta> inbox{cta, gin, rail, args->kcomm.ginInboxRail, blockIdx.x};
  mcclBarrierSession<mcclCoopCta> bar(cta, mcclTeamTagWorld(), gin, blockIdx.x, /*multimem=*/false);
  Red<T> red(handler.devWork->redOpArg);
  __shared__ mccl_mbarrier_t tmaBarrier;
  __shared__ uint4 tmaPayload[1];
  if (threadIdx.x == 0) mccl_mbarrier_init(&tmaBarrier, 1);
  cta.sync();
  bar.sync(cta, musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);

  handler.forEachWork<T>([&] __device__(int, int, size_t nElts, size_t nAllElts,
                                        mcclSymPtr<T> input, mcclSymPtr<T> output) {
    if (threadIdx.x == 0 && mcclSymkTmaNativeSupported() && nElts*sizeof(T) >= 16 &&
        (reinterpret_cast<uintptr_t>(input.localPtr()) & 15) == 0) {
      mccl_cp_async_bulk_global_to_shared(tmaPayload, input.localPtr(), &tmaBarrier, 16);
      mccl_mbarrier_token_t token = mccl_barrier_arrive1_tx_relaxed(&tmaBarrier, 16);
      mccl_barrier_try_wait_token_relaxed(&tmaBarrier, token);
    }
    cta.sync();
    int nPeers = rail.nRanks - 1;
    int nBufsLog2 = min(log2Up(max(1, rail.nRanks - 1)), int(mcclGinScratchMaxBufs_log2));
    inbox.apportion(cta, cta, /*subcoopIsNonTrivial=*/true, nBufsLog2);
    size_t offset = 0;
    while (offset < nElts) {
      int count = int(min(nElts - offset, size_t(1 << 14)));
      inbox.postSends(cta, 0, nPeers,
        [&] __device__(int, int peer) {
          int dstWorld = mcclTeamRankToWorld(handler.comm, rail, peer);
          return input + dstWorld*nAllElts + offset;
        },
        [&] __device__(int, int) { return count; },
        [&] __device__(int, int) { return mcclGin_None{}; });
      inbox.waitRecvs(cta, 0, nPeers);
      for (size_t i = threadIdx.x; i < size_t(count); i += blockDim.x) {
        T acc = input.localPtr()[(handler.comm.rank)*nAllElts + offset + i];
        for (int step = 0; step < nPeers; ++step) {
          T val = reinterpret_cast<T*>(inbox.getBuf(step).localPtr())[i];
          acc = applyReduce(red, acc, val);
        }
        output.localPtr()[offset + i] = acc;
      }
      cta.sync();
      inbox.finishRecvs(cta, 0, nPeers);
      inbox.endRound(cta);
      offset += count;
    }
  });
  bar.sync(cta, musa::memory_order_release, mcclGinFenceLevel::Relaxed);
}

template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_ReduceScatter_RailA2A_LsaLD(mcclSymkDevWorkArgs const* args) {
  mcclSymkRun_ReduceScatter_RailA2A_Native<Red, T>(args);
}

template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_ReduceScatter_RailA2A_LsaLDMC(mcclSymkDevWorkArgs const* args) {
  mcclSymkRun_ReduceScatter_RailA2A_Native<Red, T>(args);
}

#endif // MCCL_DEVICE_SYMMETRIC_REDUCE_SCATTER_GIN_CUH_
