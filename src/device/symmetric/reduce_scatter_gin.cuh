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
  mcclGinOutboxSession<mcclCoopCta> outbox{cta, gin, args->kcomm.ginOutbox, blockIdx.x};
  mcclBarrierSession<mcclCoopCta> bar(cta, mcclTeamTagWorld(), gin, blockIdx.x, /*multimem=*/false);
  Red<T> red(handler.devWork->redOpArg);
  bar.sync(cta, musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);

  handler.forEachWorkNoFusion<T>([&] __device__(size_t nElts, size_t nAllElts,
                                        mcclSymPtr<T> input, mcclSymPtr<T> output) {
    int nPeers = rail.nRanks - 1;
    int nBufsLog2 = log2Up(nPeers);
    inbox.apportion(cta, cta, /*subcoopIsNonTrivial=*/true, nBufsLog2);
    outbox.apportion(cta, cta, /*subcoopIsNonTrivial=*/true, nBufsLog2);
    int capacity = (1 << (min(args->kcomm.ginInboxRail.size_log2,
                             args->kcomm.ginOutbox.size_log2) - nBufsLog2)) / sizeof(T);
    size_t offset = 0;
    while (offset < nElts) {
      int count = int(min(nElts - offset, size_t(capacity)));
      outbox.waitBufs(cta, 0, nPeers);
      cta.sync();
      // NCCL's hierarchical algorithm first reduces the LSA team, then
      // exchanges those partials along the rail. PH1 uses ordinary P2P loads.
      // ponytail: serialize the two stages for the initial correctness path;
      // overlap producer/transport warps only after performance qualification.
      for (int step = 0; step < nPeers; ++step) {
        int dstWorld = mcclTeamRankToWorld(handler.comm, rail, inbox.getSendPeer(step, true));
        T* partial = reinterpret_cast<T*>(outbox.getBuf(step).localPtr());
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
          size_t index = dstWorld*nAllElts + offset + i;
          T acc = input.lsaPtr(0)[index];
          for (int r = 1; r < mcclTeamLsa(handler.comm).nRanks; ++r)
            acc = applyReduce(red, acc, input.lsaPtr(r)[index]);
          partial[i] = acc;
        }
      }
      mccl::utility::fenceReleaseSystem();
      cta.sync();
      inbox.postSends(cta, 0, nPeers,
        [&] __device__(int i, int) { return (mcclSymPtr<T>)outbox.getBuf(i); },
        [&] __device__(int, int) { return count; },
        [&] __device__(int i, int) { return mcclGin_CounterInc{outbox.getCounter(i)}; });
      inbox.waitRecvs(cta, 0, nPeers);
      cta.sync();
      for (size_t i = threadIdx.x; i < size_t(count); i += blockDim.x) {
        size_t index = handler.comm.rank*nAllElts + offset + i;
        T acc = input.lsaPtr(0)[index];
        for (int r = 1; r < mcclTeamLsa(handler.comm).nRanks; ++r)
          acc = applyReduce(red, acc, input.lsaPtr(r)[index]);
        for (int step = 0; step < nPeers; ++step) {
          T val = reinterpret_cast<T*>(inbox.getBuf(step).localPtr())[i];
          acc = applyReduce(red, acc, val);
        }
        output.localPtr()[offset + i] = acc;
      }
      cta.sync();
      inbox.finishRecvs(cta, 0, nPeers);
      inbox.endRound(cta);
      outbox.advance(cta, nPeers);
      offset += count;
    }
  });
  gin.flush(cta);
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
