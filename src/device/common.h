/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_DEVICE_COMMON_H_
#define MCCL_DEVICE_COMMON_H_

#include "collectives.h"
#include "device.h"
#include "op128.h"
#include "reduce_kernel.h"
#include "common_kernel.h"
#include "network/unpack/unpack_defs.h"

#define COLL_UNROLL (mcclCollUnroll())

#define MCCL_GRID_CONSTANT __grid_constant__

typedef void(*mcclDevFuncPtr_t)();
extern __device__ mcclDevFuncPtr_t const mcclDevFuncTable[];

struct mcclShmemGroup {
  mcclConnInfo *recvConns[MCCL_MAX_ARITY];
  mcclConnInfo *sendConns[MCCL_MAX_ARITY];
  void* userInput;
  void* userOutput;
  void* srcs[MCCL_MAX_ARITY+1];
  void* dsts[MCCL_MAX_ARITY+1];
  union {
    unpackGroupShmem unpack;
  } devicePlugin;
  int32_t dstSizes[MCCL_MAX_ARITY+1];
  alignas(32) uint32_t barrier_next[MCCL_MAX_WARPS]; // 0x1fc0  1bc0
  alignas(32) uint32_t barrier[1];                    // 0x2020  1c20
  alignas(32) uint32_t barrier_red_or_result[1];      // 0x2040  1c40 0x1
};

struct mcclShmemData {
  struct mcclDevKernelArgs args;
  int channelId;
  int aborted;
  alignas(16) struct mcclKernelComm comm;
  alignas(16) struct mcclDevChannel channel;

  int batchIx, nextBatchIx;
  enum mcclDevWorkType workType;
  uint8_t directMode;
  uint16_t funcId;
  int nWorks;
  int workSize;
  uint64_t workCounter;
  bool profilerEnabled;
  struct mcclShmemGroup groups[MCCL_MAX_GROUPS];
  uint64_t redOpArgs[MCCL_MAX_MTLS_ARITY+1];

  alignas(16) char workStorage[1024];

  alignas(16) union {
    unpackShmem unpack;
  } devicePlugin;
};

extern __shared__ mcclShmemData mcclShmem;
#if __MUSA_ARCH__ > 430
  extern __shared__ ulong2 mcclShmemPerWarp[/*mcclShmemDynamicSize()/sizeof(ulong2)*/];
#else
  extern __shared__ ulong2 mcclShmemPerWarp[mcclShmemScratchWarpSize()*(MCCL_MAX_NTHREADS/WARP_SIZE)/sizeof(ulong2)];
#endif

__device__ inline void* mcclScratchForWarp(int warp) {
  return (char*)mcclShmemPerWarp + warp*mcclShmemScratchWarpSize();
}

__device__ inline void barrier_sync(int name) {
  #if 0
  /*asm volatile("barrier.sync %0;" :: "r"(name) : "memory");*/
  #else
  /*asm volatile("barrier.sync.aligned %0;" :: "r"(name) : "memory");*/
  #endif
  __syncthreads();
}
__device__ inline void barrier_sync(int name, int nThreads) {
  #if 0
  /*asm volatile("barrier.sync %0, %1;" :: "r"(name), "r"(nThreads) : "memory");*/
  #else
  /*asm volatile("barrier.sync.aligned %0, %1;" :: "r"(name), "r"(nThreads) : "memory");*/
  #endif
  // TODO Use warp level sync instead later.
  if (nThreads == WARP_SIZE) {
    __syncwarp();
  } else {
    int tid = threadIdx.x;
    uint32_t* warps_next = mcclShmem.groups[name].barrier_next;
    uint32_t* warps_sync = mcclShmem.groups[name].barrier;
    const int warp_id = threadIdx.x >> 5;
    if ((tid & (WARP_SIZE - 1)) == 0) {
      warps_next[warp_id] += nThreads >> 5;
      atomicAdd(warps_sync, 1);
      while (atomicAdd(warps_sync, 0) < warps_next[warp_id]) {
        ;
      }
    }
  }
}
__device__ inline void barrier_sync_aligned(int name) {
  /*asm volatile("barrier.sync.aligned %0;" :: "r"(name) : "memory");*/
  // We won't use this function.
  // __trap();
}
__device__ inline void barrier_sync_aligned(int name, int nThreads) {
  /*asm volatile("barrier.sync.aligned %0, %1;" :: "r"(name), "r"(nThreads) : "memory");*/
  // We won't use this function.
  // __trap();
}

__device__ inline bool barrier_red_or(bool vote, int name) {
  int ans;
  /*asm volatile("{ .reg .pred p;"
      "  setp.ne.s32 p, %1, 0;"
      "  barrier.red.or.pred p, %2, p; "
      "  selp.s32 %0, 1, 0, p; }"
      : "=r"(ans) : "r"((int)vote), "r"(name) : "memory");*/
  // TODO We won't use this function.
  // __trap();
  return bool(ans);
}
__device__ inline bool barrier_red_or(bool vote, int name, int nThreads) {
  int tid = threadIdx.x;
  uint32_t ans;
  /*asm volatile("{ .reg .pred p;"
      "  setp.ne.s32 p, %1, 0;"
      "  barrier.red.or.pred p, %2, %3, p; "
      "  selp.s32 %0, 1, 0, p; }"
      : "=r"(ans) : "r"((int)vote), "r"(name), "r"(nThreads) : "memory");*/
  uint32_t* warps_next = mcclShmem.groups[name].barrier_next;
  uint32_t* barrier_red_or_result = mcclShmem.groups[name].barrier_red_or_result;
  uint32_t* warps_sync = mcclShmem.groups[name].barrier;
  const int warp_id = threadIdx.x / WARP_SIZE;
  uint32_t warp_result = __any_sync(~0u, vote);

  if (tid % WARP_SIZE == 0) {
    warps_next[warp_id] += nThreads / WARP_SIZE;
    atomicOr(barrier_red_or_result, warp_result);
    atomicAdd(warps_sync, 1);
    while (atomicAdd(warps_sync, 0) < warps_next[warp_id]) {
      ;
    }
  }
  ans = volatile_load(barrier_red_or_result);
  return bool(ans);
}

__device__ inline void barrier_sync_group_init(int tn) {
  for (int i = threadIdx.x; i < MCCL_MAX_GROUPS; i += tn) {
    mcclShmem.groups[i].barrier[0] = 0U;
    mcclShmem.groups[i].barrier_red_or_result[0] = 0U;
  }

  for (int i = threadIdx.x; i < MCCL_MAX_GROUPS * MCCL_MAX_WARPS; i += tn) {
    mcclShmem.groups[i / MCCL_MAX_WARPS].barrier_next[i % MCCL_MAX_WARPS] = 0U;
  }

  // __syncthreads_lm();
}

// Copy 16-byte aligned data. You must call with at least `(bytes+15)/16` threads.
inline __device__ void copyToShmem16(int tid, void* dst, void const* src, int bytes) {
  int offset = 16*tid;
  if (offset < bytes) {
    uint64_t* d = (uint64_t*)(reinterpret_cast<char*>(dst) + offset);
    uint64_t const* s = (uint64_t const*)(reinterpret_cast<char const*>(src) + offset);
    *d++ = *s++;
    *d = *s;

    // uint64_t a=0, b=0;
    // /*asm volatile("ld.v2.u64 {%0,%1},[%2];" : "=l"(a),"=l"(b) : "l"((char const*)src + offset) : "memory");*/
    // a = *((const uint64_t __attribute__((address_space(1)))*)src);
    // auto src1 = (uint64_t*)src;
    // src1++;
    // b = *((const uint64_t __attribute__((address_space(1)))*)src1);
    // // uint32_t udst = (uint32_t)__cvta_generic_to_shared(dst);
    // /*asm volatile("st.shared.v2.u64 [%0],{%1,%2};" :: "r"(udst + offset), "l"(a), "l"(b) : "memory");*/
    // ((volatile uint64_t*)(dst))[0] = a;
    // ((volatile uint64_t*)(dst))[1] = b;
  }
}

// Must run with at least 64 threads
__device__ __forceinline__ void loadWorkBatchToShmem(
    int tid, int tn, mcclDevKernelArgs4K const& args4K, int batchIx
  ) {
  int lane = tid%WARP_SIZE;
  int workCursor = 0; // num works written in previous loop iterations.
  while (true) {
    struct mcclDevWorkBatch batch = ((struct mcclDevWorkBatch*)(&args4K.args+1))[batchIx];
    // struct mcclDevWorkBatch batch = args4K.batches[batchIx];

    // fnsOfBitset[n] = index of n'th set bit in batch.offsetBitset.
    // MTX has instruction "fns" (find n-th set) but it expands to a lot of SASS,
    // since we know all lanes will be querying the same bitmask we can compute
    // much faster using shared memory.
    uint8_t* fnsOfBitset = (uint8_t*)mcclScratchForWarp(threadIdx.x/WARP_SIZE);
    __syncwarp();
    if (uint32_t(batch.offsetBitset) & (1u<<lane)) {
      int nWorksBelow = __popc(uint32_t(batch.offsetBitset) & ((1u<<lane)-1));
      fnsOfBitset[nWorksBelow] = lane;
    }
    int nWorksLow32 = __popc(uint32_t(batch.offsetBitset)); // just of low 32 bits
    if (uint32_t(batch.offsetBitset>>32) & (1u<<lane)) {
      int nWorksBelow = nWorksLow32;
      nWorksBelow += __popc(uint32_t(batch.offsetBitset>>32) & ((1u<<lane)-1));
      fnsOfBitset[nWorksBelow] = 32 + lane;
    }
    int nWorks = nWorksLow32 + __popc(uint32_t(batch.offsetBitset>>32)); // add high 32 bits
    __syncwarp();

    int workSize;
    int nPacks; // total number of packs loaded, each pack is 16 bytes
    int packInWork; // my pack index within work struct
    int dstWork; // my work index in contiguous destination shmem
    switch (batch.workType) {
    case (int)mcclDevWorkTypeP2p:
      workSize = sizeof(struct mcclDevWorkP2p);
      nPacks = nWorks*(workSize/16);
      packInWork = tid%(workSize/16);
      dstWork = tid/(workSize/16);
      break;
    case (int)mcclDevWorkTypeColl:
      workSize = sizeof(struct mcclDevWorkColl);
      nPacks = nWorks*(workSize/16);
      packInWork = tid%(workSize/16);
      dstWork = tid/(workSize/16);
      break;
    case (int)mcclDevWorkTypeCollReg:
    default:
      workSize = sizeof(struct mcclDevWorkCollReg);
      nPacks = nWorks*(workSize/16);
      packInWork = tid%(workSize/16);
      dstWork = tid/(workSize/16);
      break;
    }
    if (tid == 0) {
      mcclShmem.workSize = workSize;
    }
    // We deliberately replicate these div and mod calculations into the case
    // blocks above so that they get constant divisor optimizations by the compiler.
    //   packInWork = tid%(workSize/16);
    //   dstWork = tid/(workSize/16);

    // We can only assume we have 64 threads, which means we can read at most 1024 bytes
    // here which is the per batch maximum.
    if (tid < nPacks) {
      int srcWork = fnsOfBitset[dstWork]; // find n'th set bit in batch.offsetBitset
      ulong2 tmp;
      // The loads done in these two cases must be kept separate since we are
      // relying on the compiler to use "ld.param" in the first one. The parameter
      // space is not generically addressable, so any attempt to load through
      // a pointer that *might* be parameter space backed will cause the
      // compiler to spill the parameter struct (4K!) to each thread's local space
      // before creating a pointer (to the spill) and decimate perf.
      //
      // An example of what not to do would be the following:
      //
      // if (condition) {
      //   // The compiler could spill parameter_variable to local space and take
      //   // the address of that, since when src is loaded below it could also
      //   // be global space.
      //   src = &parameter_variable;
      // } else {
      //   src = &global_variable;
      // }
      // memcpy(dst, src, n);
      if (mcclShmem.args.workStorageType == mcclDevWorkStorageTypeArgs) {
        // char* src = (char*)args + (batch.offsetBase + srcWork*workSize + packInWork*16);
        // tmp = *(ulong2*)src; // becomes ld.param.v2.u64
        tmp = args4K.storage[(batch.offsetBase >> 4) + srcWork * (workSize >> 4) + packInWork];
        // printf("rank=%d tid=%d indx=%lu\n", mcclShmem.comm.rank, blockIdx.x, (sizeof(mcclDevKernelArgs) >> 4) + (batch.offsetBase >> 4) + srcWork * (workSize >> 4) + packInWork);
      } else {
        char* src = (char*)mcclShmem.args.workBuf + ((batch.offsetBase + srcWork*workSize + packInWork*16) & mcclShmem.args.workMask);
        tmp = *(ulong2*)src; // becomes ld.v2.u64
      }
      char* dst = mcclShmem.workStorage;
      dst += (workCursor + dstWork)*workSize + packInWork*16;
      *(ulong2*)dst = tmp;
    }
    workCursor += nWorks;

    if (batch.nextExtends) {
      batchIx += batch.nextJump;
      tid -= 64; // Rotate threads so we use the next two warps for next batch struct.
      if (tid < 0) tid += tn;
    } else {
      if (tid == 0) {
        mcclShmem.batchIx = batchIx;
        mcclShmem.nextBatchIx = (batch.nextJump == 0) ? -1 : batchIx + batch.nextJump;
        mcclShmem.workType = (enum mcclDevWorkType)batch.workType;
        mcclShmem.nWorks = workCursor;
        mcclShmem.funcId = batch.funcId;
      }
      break;
    }
  }
}

__device__ __forceinline__ unsigned long long int globaltimer() {
  // unsigned long long int timer;
  /*asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timer));*/

  // return timer;
  return clock64();
}

template<mcclFunc_t Fn, typename T, typename RedOp, int Algo, int Proto>
struct RunWorkColl {
  __device__ void run(int tid, int tn, struct mcclDevWorkColl* work) {
    // Put NOT IMPLEMENTED behavior here.
  }
};

template<mcclFunc_t Fn, typename T, typename RedOp, int Algo, int Proto>
struct RunWorkBatch;

// Specialized for P2p in sendrecv.h
template<typename T, typename RedOp>
struct RunWorkBatch<mcclFuncSendRecv, T, RedOp, MCCL_ALGO_RING, MCCL_PROTO_SIMPLE>;

// Specialized here for non-P2p (Coll and CollReg)
template<mcclFunc_t Fn, typename T, typename RedOp, int Algo, int Proto>
struct RunWorkBatch {
  // This __forceinline__ is necessary. The compiler was inserting a function call
  // here from the LL mcclKernel.
  __device__ __forceinline__ void run() {
    int tid = threadIdx.x;
    int tn = blockDim.x;

    if (RedOpArg<RedOp>::ArgUsed) {
      int nWorks = mcclShmem.nWorks;
      for (int w=tid; w < nWorks; w += tn) {
        struct mcclDevWorkColl* work = (mcclDevWorkColl*)(mcclShmem.workStorage + w*mcclShmem.workSize);
        if (work->redOpArgIsPtr) {
          work->redOpArg = RedOpArg<RedOp>::loadArg(reinterpret_cast<void*>(work->redOpArg));
        }
      }
      __syncthreads();
    }

    #pragma unroll 1
    for (int w=0; w < mcclShmem.nWorks; w++) {
      struct mcclDevWorkColl* work = (struct mcclDevWorkColl*)(mcclShmem.workStorage + w*mcclShmem.workSize);
      if (w != 0) {
        struct mcclDevWorkColl* workPrev = (struct mcclDevWorkColl*)(mcclShmem.workStorage + (w-1)*mcclShmem.workSize);
        if (work->nWarps != workPrev->nWarps) __syncthreads();
      }
      int subtn = work->nWarps*WARP_SIZE;
      // Coverity reports a possible thread divergence due to not all threads participating in the collective.
      // However, the code ensures that the participation is on a per-warp basis.
      // coverity[device_thread_diverged:FALSE]

      // NOTE: SW-74604 tracks this limitation.  
      // We should use all threads to work, otherwise will hang at barrier()
      // if (tid < subtn)
      RunWorkColl<Fn, T, RedOp, Algo, Proto>().run(tid, subtn, work);
    }
  }
};

#define START 0
#define STOP  1
#define FINI  2

__device__ __forceinline__ bool profilerEnabled(int workItemIdx) {
  return (mcclShmem.workType == mcclDevWorkTypeP2p) ?
    ((struct mcclDevWorkP2p*)mcclShmem.workStorage)[workItemIdx].profilerEnabled :
    ((struct mcclDevWorkColl*)mcclShmem.workStorage)[workItemIdx].profilerEnabled;
}

__device__ __forceinline__ void profiler(int action) {
  if (threadIdx.x == 0) {
    int idx = 0;
    uint64_t wc = mcclShmem.channel.workCounter + 1;
    if (action == START) {
      for (; wc <= mcclShmem.channel.workCounter + mcclShmem.nWorks; wc++) {
        if (!profilerEnabled(idx++)) continue;
        mcclShmem.comm.workStarted[mcclShmem.channelId].data[wc%MAX_PROFILER_EVENTS_PER_CHANNEL].timestamp = globaltimer();
        mcclShmem.comm.workStarted[mcclShmem.channelId].data[wc%MAX_PROFILER_EVENTS_PER_CHANNEL].counter = wc;
      }
    } else {
      for (; wc <= mcclShmem.channel.workCounter + mcclShmem.nWorks; wc++) {
        if (!profilerEnabled(idx++)) continue;
        mcclShmem.comm.workCompleted[mcclShmem.channelId].data[wc%MAX_PROFILER_EVENTS_PER_CHANNEL].timestamp = globaltimer();
        mcclShmem.comm.workCompleted[mcclShmem.channelId].data[wc%MAX_PROFILER_EVENTS_PER_CHANNEL].counter = wc;
      }
      mcclShmem.channel.workCounter += mcclShmem.nWorks;
      if (action == FINI)
        mcclShmem.args.comm->channels[mcclShmem.channelId].workCounter = mcclShmem.channel.workCounter;
    }
  }
}

template<int SpecializedFnId, typename SpecializedRunWorkBatch>
__device__ __forceinline__ void mcclKernelMain(mcclDevKernelArgs4K const& args4K) {
  int tid = threadIdx.x;
  int tn = blockDim.x;
  barrier_sync_group_init(tn);

  // Copy kernel args to shmem and then only read those. Otherwise the compiler
  // will end up putting the args into thread local stack which is very wasteful.
  if (tid < sizeof(mcclDevKernelArgs)/sizeof(uint32_t)) {
    ((uint32_t*)&mcclShmem.args)[tid] = ((uint32_t*)&(args4K.args))[tid];
  }

  // To map blockId to channelId, we need the n'th set bit of channelMask which
  // is the inverse of counting the number of set bits among the the first n.
  // MTX has the fns instruction which does this but is extremely slow. We can
  // do better when we know all threads are querying the same bitmask.
  if (tid < MAXCHANNELS && (args4K.args.channelMask & (1ull<<tid))) {
    int n = __popcll(args4K.args.channelMask & ((1ull<<tid)-1));
    if (blockIdx.x == n) mcclShmem.channelId = tid;
  }
  __syncthreads(); // publish mcclShmem.{args, channelId}

  /* set abort flag to 0 */
  if (tid == 0) {
    mcclShmem.aborted = 0;
    // mcclShmem.channel.workCounter = ((mcclKernelCommAndChannels*)mcclShmem.args.comm)->channels[mcclShmem.channelId].workCounter;
    mcclShmem.channel.workCounter = mcclShmem.args.comm->channels[mcclShmem.channelId].workCounter;
    // printf("workCounter addr: %p\n", &mcclShmem.args.comm->channels[mcclShmem.channelId].workCounter);
  }

  // Use first 2 warps to load comm and channel, and remaining load work batch.
  switch (tid/WARP_SIZE) {
  case 0:
    { void* dst = &(mcclShmem.comm);
      void* src = mcclShmem.args.comm;
      int bytes = sizeof(mcclKernelComm);
      static_assert(sizeof(mcclKernelComm) <= 16*WARP_SIZE, "mcclKernelComm cannot be loaded by a single warp in one insn.");
      copyToShmem16(tid, dst, src, bytes);
    } break;
  case 1:
    { // Get address of channel without incurring indirect load from mcclKernelComm::channels
      void* dst = &(mcclShmem.channel);
      // void* src = &((mcclKernelCommAndChannels*)mcclShmem.args.comm)->channels[mcclShmem.channelId];
      void* src = &(mcclShmem.args.comm->channels[mcclShmem.channelId]);
      int bytes = sizeof(mcclDevChannel);
      static_assert(sizeof(mcclDevChannel) <= 16*WARP_SIZE, "mcclDevChannel cannot be loaded by a single warp in one insn.");
      copyToShmem16(tid-WARP_SIZE, dst, src, bytes);
    } break;
  default:
    { int subtid = tid - 2*WARP_SIZE;
      int subtn = tn - 2*WARP_SIZE;
      // Coverity reports a possible thread divergence due to not all threads participating in the collective.
      // However, the code ensures that the participation is on a per-warp basis.
      // coverity[device_thread_diverged:FALSE]
      loadWorkBatchToShmem(subtid, subtn, args4K, /*batchIx=*/blockIdx.x);
    } break;
  }
  __syncthreads(); // publish mcclShmem

  while (mcclShmem.aborted == 0) {
    profiler(START);
    // TODO -Fix me: Since device function potiner will impact performance a lot. We specialize all functions at compile time.
    // if (0 <= SpecializedFnId && mcclShmem.funcId == (unsigned)SpecializedFnId) {
      // SpecializedRunWorkBatch().run();
    // } else {
    //   mcclDevFuncTable[mcclShmem.funcId]();
    // }
    // We should have a sentence here to make sure we are doing right things. But forget this now.
    // if (0 > SpecializedFnId || mcclShmem.funcId != (unsigned)SpecializedFnId) {
    //   trap();
    // }
    SpecializedRunWorkBatch().run();
    // TODO - End.

    if (mcclShmem.nextBatchIx == -1) break;
    int batchIx = mcclShmem.nextBatchIx;
    __syncthreads();
    profiler(STOP);
    loadWorkBatchToShmem(tid, tn, args4K, batchIx);
    __syncthreads();
  }
  profiler(FINI);
}

__global__ void mcclDevKernel_Generic(mcclDevKernelArgs4K MCCL_GRID_CONSTANT const args4K);
__device__ void mcclDevFunc_Nop();

#define DEFINE_mcclDevKernel(suffix, coll, redop, ty, algo, proto, specializedFnId) \
  __global__ __launch_bounds__(MCCL_MAX_NTHREADS) void mcclDevKernel_##suffix(mcclDevKernelArgs4K MCCL_GRID_CONSTANT const args4K) { \
    mcclKernelMain<specializedFnId, RunWorkBatch<coll, ty, redop<ty>, algo, proto>>(args4K); \
  }

#define DEFINE_mcclDevKernel_nop(suffix, coll, redop, ty, algo, proto, specializedFnId) \
  __global__ void mcclDevKernel_##suffix(mcclDevKernelArgs4K MCCL_GRID_CONSTANT const args4K) {}

#define DEFINE_mcclDevFunc(suffix, coll, redop, ty, algo, proto) \
  __device__ void mcclDevFunc_##suffix() { \
    return; \
    RunWorkBatch<coll, ty, redop<ty>, algo, proto>().run(); \
  }

namespace {
  template<typename RedOp>
  __device__ __forceinline__ void oneRankReduce(void* dst, void* src, size_t nElts, uint64_t redOpArg, bool redOpArgIsPtr) {
    using T = typename RedOp::EltType;
    int tid = threadIdx.x;
    int tn = blockDim.x;
    int bid = blockIdx.x;
    int bn = gridDim.x;

    // each block/channel gets a roughly equal segment of 16 byte packs
    constexpr int EltPerPack = 16/sizeof(T);
    intptr_t i0 = (bid+0)*alignUp(nElts/bn, EltPerPack);
    intptr_t i1 = (bid+1)*alignUp(nElts/bn, EltPerPack);
    i0 = min(i0, nElts);
    i1 = min(i1, nElts);
    src = (T*)src + i0;
    dst = (T*)dst + i0;

    if (redOpArgIsPtr) {
      if (redOpArg%2 != 0) {
        redOpArg = *reinterpret_cast<uint8_t*>(redOpArg);
      } else if (redOpArg%4 != 0) {
        redOpArg = *reinterpret_cast<uint16_t*>(redOpArg);
      } else if (redOpArg%8 != 0) {
        redOpArg = *reinterpret_cast<uint32_t*>(redOpArg);
      } else {
        redOpArg = *reinterpret_cast<uint64_t*>(redOpArg);
      }
    }
    reduceCopy<COLL_UNROLL, RedOp, T, 0,1,1, 0,1,1, /*PreOpSrcs=*/1>
      (tid, tn, redOpArg, &redOpArg, true, 1, &src, 1, &dst, i1-i0);
  }
}

#define DEFINE_mcclOneRankReduce(type) \
  __global__ __launch_bounds__(512,1) void oneRankReduce_##type(void* dst, void* src, size_t nElts, uint64_t redOpArg, bool redOpArgIsPtr) {\
    oneRankReduce<FuncPreMulSum<type>>(dst, src, nElts, redOpArg, redOpArgIsPtr); \
  }

#endif
