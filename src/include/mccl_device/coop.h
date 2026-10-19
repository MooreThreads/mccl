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

#ifndef _MCCL_DEVICE_COOP_H_
#define _MCCL_DEVICE_COOP_H_
#include "utility.h"
#ifdef __MUSACC__
#include <new>
#endif

// mcclCoop[Foo]: MCCL's versions of MUSA's Cooperative Groups. They conform
// to just this subset of the MUSA API:
//   int Coop::thread_rank();
//   int Coop::size();
//   int Coop::num_threads(); // same as size()
//   void Coop::sync();

#ifdef __MUSACC__
struct mcclCoopAny {
  struct Storage {
    alignas(alignof(void*)) char space[16];
  };
  struct VTable {
    int (*thread_rank)(void const*);
    int (*size)(void const*);
    void (*sync)(void*);
  };

  template <typename Impl>
  __device__ static int thread_rank(void const* o) {
    return static_cast<Impl const*>(o)->thread_rank();
  }
  template <typename Impl>
  __device__ static int size(void const* o) {
    return static_cast<Impl const*>(o)->size();
  }
  template <typename Impl>
  __device__ static void sync(void* o) {
    static_cast<Impl*>(o)->sync();
  }

  template <typename Impl>
  __device__ static VTable const* get_vtable() {
    static_assert(sizeof(Impl) <= sizeof(Storage), "Incompatible coop type size");
    static_assert(alignof(Impl) <= alignof(Storage), "Incompatible coop type alignment");
    // MUSA code objects cannot relocate function addresses in a constant-data
    // initializer. Materialize them in device code, once per Impl and device.
    // The table retains the NCCL Storage/VTable ABI, including custom coops.
    __device__ static VTable v;
    __device__ static unsigned ready = 0;
    if (atomicCAS(&ready, 0u, 1u) == 0u) {
      v = {&thread_rank<Impl>, &size<Impl>, &sync<Impl>};
      mccl::utility::fenceReleaseGpu();
      atomicExch(&ready, 2u);
    }
    while (atomicAdd(&ready, 0u) != 2u) {}
    mccl::utility::fenceAcquireGpu();
    return &v;
  }

  Storage storage;
  VTable const* vtable;

  mcclCoopAny(mcclCoopAny const&) = default;
  mcclCoopAny(mcclCoopAny&&) = default;
  mcclCoopAny() = default;

  template <typename Impl>
  __device__ mcclCoopAny(Impl impl) {
    ::new (&this->storage) Impl(impl);
    this->vtable = get_vtable<Impl>();
  }

  __device__ int thread_rank() const {
    return vtable->thread_rank(&storage);
  }
  __device__ int size() const {
    return vtable->size(&storage);
  }
  __device__ int num_threads() const {
    return vtable->size(&storage);
  }
  __device__ void sync() {
    vtable->sync(&storage);
  }
};
#endif

#ifdef __MUSACC__
template<int nThreadsPow2>
struct mcclCoopTile { // An aligned pow2 set of threads within the warp.
  static_assert(mccl::utility::isPow2(nThreadsPow2) && nThreadsPow2 <= 32, "Condition required");

  MCCL_DEVICE_INLINE int thread_rank() const {
    return mccl::utility::lane() % nThreadsPow2;
  }
  MCCL_DEVICE_INLINE constexpr int size() const { return nThreadsPow2; }
  MCCL_DEVICE_INLINE constexpr int num_threads() const { return nThreadsPow2; }

  MCCL_DEVICE_INLINE uint32_t laneMask() const {
    return (-1u>>(32-nThreadsPow2))<<(mccl::utility::lane() & -nThreadsPow2);
  }
  MCCL_DEVICE_INLINE void sync() {
    if (nThreadsPow2 > 1) __syncwarp(laneMask());
  }
};
#endif

#ifdef __MUSACC__
typedef mcclCoopTile<1> mcclCoopThread;
typedef mcclCoopTile<32> mcclCoopWarp;
#endif

#ifdef __MUSACC__
struct mcclCoopLanes { // Some lanes of this warp.
  uint32_t lmask;

  MCCL_DEVICE_INLINE constexpr mcclCoopLanes(uint32_t lmask=-1u): lmask(lmask) {}

  MCCL_DEVICE_INLINE int thread_rank() const {
    return __popc(lmask & mccl::utility::lanemask_lt());
  }
  MCCL_DEVICE_INLINE int size() const {
    return __popc(lmask);
  }
  MCCL_DEVICE_INLINE int num_threads() const {
    return __popc(lmask);
  }
  MCCL_DEVICE_INLINE void sync() {
    __syncwarp(lmask);
  }
};
#endif

#ifdef __MUSACC__
// A set of consecutive warps that the user has also supplied with a unique
// id from [0..15]. It is an error for two different warp spans with the same
// id to be in a collective concurrently.
struct mcclCoopWarpSpan {
  uint32_t warp0:8, nWarps:8, id:8;

  MCCL_DEVICE_INLINE constexpr mcclCoopWarpSpan(int warp0, int nWarps, int id):
    warp0(warp0), nWarps(nWarps), id(id) {
  }

  MCCL_DEVICE_INLINE int thread_rank() const {
    return threadIdx.x - 32*warp0;
  }
  MCCL_DEVICE_INLINE int size() const {
    return 32*nWarps;
  }
  MCCL_DEVICE_INLINE int num_threads() const {
    return 32*nWarps;
  }

  MCCL_DEVICE_INLINE void sync() {
    ///*asm volatile("barrier.sync %0, %1;" :: "r"(1+id), "r"(32*nWarps) : "memory");*/
    __barrier_sync_count(1+id, 32*nWarps);
  }
};
#endif

#ifdef __MUSACC__
struct mcclCoopCta {
  MCCL_DEVICE_INLINE int thread_rank() const { return threadIdx.x; }
  MCCL_DEVICE_INLINE int size() const { return blockDim.x; }
  MCCL_DEVICE_INLINE int num_threads() const { return blockDim.x; }
  MCCL_DEVICE_INLINE void sync() { __syncthreads(); }
};
#endif

#ifdef __MUSACC__
template<int nThreadsPow2>
MCCL_DEVICE_INLINE uint32_t mcclCoopGetLaneMask(mcclCoopTile<nThreadsPow2> coop) {
  return coop.laneMask();
}
MCCL_DEVICE_INLINE uint32_t mcclCoopGetLaneMask(mcclCoopLanes coop) {
  return coop.lmask;
}
MCCL_DEVICE_INLINE uint32_t mcclCoopGetLaneMask(mcclCoopWarpSpan coop) {
  return -1u;
}
MCCL_DEVICE_INLINE uint32_t mcclCoopGetLaneMask(mcclCoopCta coop) {
  return -1u;
}
#endif

#ifdef __MUSACC__
// mcclCoopIsThread:
// At compile time do we know the given coop is a single thread only.
template<int nThreads>
MCCL_DEVICE_INLINE constexpr bool mcclCoopIsThread(mcclCoopTile<nThreads>) {
  return nThreads == 1;
}
MCCL_DEVICE_INLINE constexpr bool mcclCoopIsThread(mcclCoopAny) { return false; }
MCCL_DEVICE_INLINE constexpr bool mcclCoopIsThread(mcclCoopLanes) { return false; }
MCCL_DEVICE_INLINE constexpr bool mcclCoopIsThread(mcclCoopWarpSpan) { return false; }
MCCL_DEVICE_INLINE constexpr bool mcclCoopIsThread(mcclCoopCta) { return false; }
#endif

#ifdef __MUSACC__
// True when independent groups in one warp may elect different leaders.
template<typename Coop>
struct mcclCoopMayHaveMultipleLeadersPerWarp;
template<int nThreads>
struct mcclCoopMayHaveMultipleLeadersPerWarp<mcclCoopTile<nThreads>> {
  static constexpr bool value = nThreads < 32;
};
template<>
struct mcclCoopMayHaveMultipleLeadersPerWarp<mcclCoopAny> { static constexpr bool value = true; };
template<>
struct mcclCoopMayHaveMultipleLeadersPerWarp<mcclCoopLanes> {
  static constexpr bool value = true;
};
template<>
struct mcclCoopMayHaveMultipleLeadersPerWarp<mcclCoopWarpSpan> {
  static constexpr bool value = false;
};
template<>
struct mcclCoopMayHaveMultipleLeadersPerWarp<mcclCoopCta> {
  static constexpr bool value = false;
};
#endif

#ifdef __MUSACC__
template<int nThreads>
MCCL_DEVICE_INLINE constexpr bool mcclCoopWithinWarp(mcclCoopTile<nThreads>) { return true; }
MCCL_DEVICE_INLINE constexpr bool mcclCoopWithinWarp(mcclCoopAny) { return false; }
MCCL_DEVICE_INLINE constexpr bool mcclCoopWithinWarp(mcclCoopLanes) { return true; }
MCCL_DEVICE_INLINE constexpr bool mcclCoopWithinWarp(mcclCoopWarpSpan) { return false; }
MCCL_DEVICE_INLINE constexpr bool mcclCoopWithinWarp(mcclCoopCta) { return false; }
#endif

#ifdef __MUSACC__
// Pick threads of our warp that are safe to use collectively.
MCCL_DEVICE_INLINE mcclCoopLanes mcclCoopCoalesced() {
  return mcclCoopLanes{__activemask()};
}
#endif

#ifdef __MUSACC__
// Pick threads of our warp that are safe to use collectively given that this
// is a collective on the provided cooperative group.
template<typename Coop>
MCCL_DEVICE_INLINE mcclCoopTile<32> mcclCoopCoalesced(Coop) {
  return mcclCoopTile<32>();
}
MCCL_DEVICE_INLINE mcclCoopLanes mcclCoopCoalesced(mcclCoopLanes coop) {
  return coop;
}
template<int nThreads>
MCCL_DEVICE_INLINE mcclCoopTile<nThreads> mcclCoopCoalesced(mcclCoopTile<nThreads> coop) {
  return coop;
}
#endif

#ifdef __MUSACC__
template<int nThreads, typename T>
MCCL_DEVICE_INLINE T mcclCoopBcast(mcclCoopTile<nThreads>, T value, int root, bool entrySync=true) {
  constexpr int n = (sizeof(T)+4-1)/4;
  union { uint32_t u[n]; T v; };
  v = value;
  #pragma unroll
  for (int i=0; i < n; i++) u[i] = __shfl_sync(-1u, u[i], root, nThreads);
  return v;
}
template<typename T>
MCCL_DEVICE_INLINE T mcclCoopBcast(mcclCoopLanes coop, T value, int root, bool entrySync=true) {
  uint32_t m = coop.lmask;
  uint32_t r = root == 0 ? __ffs(m)-1 : __fns(m, 0, 1+root);
  constexpr int n = (sizeof(T)+4-1)/4;
  union { uint32_t u[n]; T v; };
  v = value;
  #pragma unroll
  for (int i=0; i < n; i++) u[i] = __shfl_sync(m, u[i], r);
  return v;
}

MCCL_DEVICE_INLINE ulong2* mcclCoopBcast_WarpSpan_stash() {
  __shared__ ulong2 stash[15];
  return stash;
}

template<typename T>
MCCL_DEVICE_INLINE T mcclCoopBcast(mcclCoopWarpSpan coop, T value, int root, bool entrySync=true) {
  static_assert(sizeof(T) <= sizeof(mcclCoopBcast_WarpSpan_stash()[0]), "Required");
  if (entrySync) coop.sync();
  if (coop.thread_rank() == root) *(T*)&mcclCoopBcast_WarpSpan_stash()[coop.id] = value;
  coop.sync();
  return *(T*)&mcclCoopBcast_WarpSpan_stash()[coop.id];
}

MCCL_DEVICE_INLINE ulong2* mcclCoopBcast_Cta_stash() {
  __shared__ ulong2 stash;
  return &stash;
}

template<typename T>
MCCL_DEVICE_INLINE T mcclCoopBcast(mcclCoopCta coop, T value, int root, bool entrySync=true) {
  static_assert(sizeof(T) <= sizeof(*mcclCoopBcast_Cta_stash()), "Required");
  if (entrySync) coop.sync();
  if (coop.thread_rank() == root) *(T*)mcclCoopBcast_Cta_stash() = value;
  coop.sync();
  return *(T*)mcclCoopBcast_Cta_stash();
}
#endif

#endif
