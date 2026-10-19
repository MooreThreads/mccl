/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * Portions of this file are adapted from DeepEP (https://github.com/deepseek-ai/DeepEP).
 * Copyright (c) 2025 DeepSeek. Licensed under the MIT License.
 * SPDX-License-Identifier: MIT
 */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

// ============================================================================
// MUSA Compatibility Shims
//
// Provides compatibility functions for features introduced in newer MUSA versions.
// These shims enable code written for newer MUSA toolkits to compile and run on
// MUSA 5.x by implementing missing wrappers with MUSA inline assembly.
//
// Functions provided:
// - elect_sync: Warp leader election primitive (MUSA 13.0+)
// - mbarrier wrappers used by HT kernels
// - cp_async_bulk overloads and group operations used by HT kernels
//
// These shims automatically disable when the native implementations are available.
// ============================================================================

#if __has_include(<musa/mtx>)
#include <musa/mtx>
#else
#include <musa/ptx>
#endif
#include <musa/barrier>

namespace mccl_ep { namespace mtx {

#if __has_include(<musa/mtx>)
using namespace musa::mtx;
#else
using namespace musa::ptx;
#endif

// Only provide shims for MUSA versions that need them
#if !defined(__MUSACC_VER_MAJOR__) || (__MUSACC_VER_MAJOR__ < 13) || \
  ((__MUSACC_VER_MAJOR__ == 13) &&                                   \
   (!defined(__MUSACC_VER_MINOR__) || (__MUSACC_VER_MINOR__ < 1)))

  __device__ __forceinline__ int mccl_ep_tme_barrier_id(uint64_t* mbar_ptr) {
    auto smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_ptr));
    return 17 + static_cast<int>((smem_addr >> 3) % 47);
  }

  __device__ __forceinline__ bool mccl_ep_tme_aligned(
      const void* ptr_a, const void* ptr_b, uint32_t size)
  {
    constexpr uintptr_t kAlign = 128;
    return ((reinterpret_cast<uintptr_t>(ptr_a) |
             reinterpret_cast<uintptr_t>(ptr_b) |
             static_cast<uintptr_t>(size)) & (kAlign - 1)) == 0;
  }

  // ============================================================================
  // elect_sync - Warp Leader Election
  // ============================================================================
  // Elects a single thread from active threads in a warp.
  // Some toolkit versions expose the instruction but do not provide this C++ API.
  //
  // Usage: if (mccl_ep::mtx::elect_sync(mask)) { /* leader code */ }
  //
  // MUSA inline instruction: elect.sync
  // ============================================================================
  __device__ __forceinline__ bool elect_sync(unsigned mask) {
    (void)mask;
    return (threadIdx.x & 31) == 0;
  }

  // ============================================================================
  // mbarrier wrappers
  // ============================================================================
  __device__ __forceinline__ bool mbarrier_try_wait_parity(
      uint64_t* mbar_ptr, const uint32_t& phase_parity)
  {
    __musa::async_barrier barrier(mccl_ep_tme_barrier_id(mbar_ptr));
    barrier.wait(phase_parity);
    return true;
  }

  __device__ __forceinline__ void mbarrier_init(
      uint64_t* mbar_ptr, const uint32_t& arrive_count)
  {
    __musa::async_barrier barrier(mccl_ep_tme_barrier_id(mbar_ptr));
    barrier.init_arrival(arrive_count);
  }

  __device__ __forceinline__ void fence_proxy_async(space_shared_t)
  {
    __threadfence_block();
  }

  __device__ __forceinline__ bool mbarrier_try_wait(
      uint64_t* mbar_ptr, const uint64_t& state_token)
  {
    __musa::async_barrier barrier(mccl_ep_tme_barrier_id(mbar_ptr));
    barrier.wait(static_cast<unsigned>(state_token));
    return true;
  }

  __device__ __forceinline__ uint64_t mbarrier_arrive(uint64_t* mbar_ptr)
  {
    __musa::async_barrier barrier(mccl_ep_tme_barrier_id(mbar_ptr));
    __threadfence_block();
    return static_cast<uint64_t>(barrier.arrive());
  }

  template <dot_scope Scope>
  __device__ __forceinline__ uint64_t mbarrier_arrive_expect_tx(
      sem_release_t, scope_t<Scope>, space_shared_t,
      uint64_t* mbar_ptr, const uint32_t& tx_count)
  {
    (void)tx_count;
    __musa::async_barrier barrier(mccl_ep_tme_barrier_id(mbar_ptr));
    __threadfence_block();
    return static_cast<uint64_t>(barrier.arrive());
  }

  // ============================================================================
  // cp_async_bulk - Async Bulk Copy wrappers
  // ============================================================================
  // Performs asynchronous bulk copy from shared memory to global memory
  // with mbarrier-based completion tracking.
  //
  // This specific overload (space_shared, space_global) may be missing from
  // older MUSA toolkit headers even when the instruction is supported.
  //
  // Parameters:
  // - First two params: Memory space tags (shared source, global destination)
  // - __dst: Destination pointer in shared memory
  // - __src: Source pointer in global memory
  // - __size: Number of bytes to copy
  // - __mbar: Memory barrier for tracking completion
  //
  // MUSA inline instruction: cp.async.bulk
  // ============================================================================
  __device__ __forceinline__ void cp_async_bulk(
      space_shared_t, space_global_t,
      void* __dst, const void* __src,
      const uint32_t& __size, uint64_t* __mbar)
  {
    if (mccl_ep_tme_aligned(__dst, __src, __size)) {
      __musa::async_barrier barrier(mccl_ep_tme_barrier_id(__mbar));
      __musa::memcpy_async_blk(__dst, __src, __size, barrier);
      const unsigned phase = barrier.arrive();
      barrier.wait(phase);
    } else {
      auto* dst = static_cast<uint8_t*>(__dst);
      auto* src = static_cast<const uint8_t*>(__src);
      for (uint32_t i = 0; i < __size; ++i) dst[i] = src[i];
      __threadfence_block();
    }
  }

  __device__ __forceinline__ void cp_async_bulk(
      space_global_t, space_shared_t,
      void* __dst, const void* __src,
      const uint32_t& __size)
  {
    if (mccl_ep_tme_aligned(__dst, __src, __size)) {
      __musa::memcpy_blk(__src, __dst, __size);
    } else {
      auto* dst = static_cast<uint8_t*>(__dst);
      auto* src = static_cast<const uint8_t*>(__src);
      for (uint32_t i = 0; i < __size; ++i) dst[i] = src[i];
      __threadfence();
    }
  }

  __device__ __forceinline__ void cp_async_bulk_commit_group()
  {
    __musa_tme_store_commit();
  }

  template <int N>
  __device__ __forceinline__ void cp_async_bulk_wait_group(n32_t<N>)
  {
    __musa_tme_store_read_wait();
  }

  template <int N>
  __device__ __forceinline__ void cp_async_bulk_wait_group_read(n32_t<N>)
  {
    __musa_tme_store_read_wait();
  }

#endif // MUSA < 13

}}
