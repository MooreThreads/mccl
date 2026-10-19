/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
 *
 * See COPYRIGHT for license information
 */

#ifndef MCCL_DEVICE_SYMMETRIC_TMA_PTX_CUH_
#define MCCL_DEVICE_SYMMETRIC_TMA_PTX_CUH_

#include <cstdint>

// MUSA 5.2 on S5000 (MP_31) exposes the MTX asyncbar/cp.async instruction
// family. Keep one source-level wrapper so kernels can compile on older
// toolkits and explicitly fall back when the instruction set is unavailable.
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310) && defined(MUSART_VERSION) && (MUSART_VERSION >= 50200)
#define MCCL_TMA_NATIVE_COMPILED 1
#else
#define MCCL_TMA_NATIVE_COMPILED 0
#endif

using mccl_mbarrier_t = uint32_t;
using mccl_mbarrier_token_t = uint32_t;

#if MCCL_TMA_NATIVE_COMPILED

static __device__ __forceinline__ bool mcclSymkTmaNativeSupported() { return true; }

static __device__ __forceinline__ void mccl_cp_async_bulk_global_to_shared(
    void* dst, void* src, mccl_mbarrier_t* barrier, int bytes) {
  uint32_t bid = *barrier;
  uintptr_t d = reinterpret_cast<uintptr_t>(dst);
  uintptr_t s = reinterpret_cast<uintptr_t>(src);
  asm volatile(
      ".mtx\n"
      "asyncbar.expect_tx %2, %3;\n"
      "cp.async.ld.data [%0].sh, [%1].gl, %3, %2, 0, 0, 0;\n"
      :
      : "l"(d), "l"(s), "R"(bid), "R"(bytes)
      : "memory");
}

// MTX has no fence.proxy.async equivalent. cp.async completion and the
// asyncbar wait provide the ordering required by this path on S5000.
static __device__ __forceinline__ void mccl_fence_proxy_async() {
  asm volatile("" ::: "memory");
}

static __device__ __forceinline__ void mccl_cp_async_bulk_shared_to_global(
    void* dst, void* src, int bytes) {
  uintptr_t d = reinterpret_cast<uintptr_t>(dst);
  uintptr_t s = reinterpret_cast<uintptr_t>(src);
  asm volatile(
      ".mtx\n"
      "cp.async.st.data [%0].gl, [%1].sh, %2, 0, 0, 0;\n"
      :
      : "l"(d), "l"(s), "R"(bytes)
      : "memory");
}

// Multimem has no S5000 MTX equivalent; callers use the normal global path
// or the existing LSA fallback.
static __device__ __forceinline__ void mccl_multimem_cp_async_bulk_shared_to_global(void*, void*, int) {}

static __device__ __forceinline__ void mccl_cp_async_bulk_commit_group() {
  asm volatile(".mtx\ncp.async.commit_group;" ::: "memory");
}
static __device__ __forceinline__ void mccl_cp_async_bulk_wait_all() {
  asm volatile(".mtx\ncp.async.wait_all;" ::: "memory");
}
static __device__ __forceinline__ void mccl_cp_async_bulk_wait_all_read() {
  asm volatile(".mtx\ncp.async.wait_all;" ::: "memory");
}

static __device__ __forceinline__ mccl_mbarrier_token_t mccl_barrier_arrive1_tx_relaxed(
    mccl_mbarrier_t* barrier, uint32_t expectedTx) {
  (void)expectedTx;
  uint32_t bid = *barrier;
  uint32_t phase;
  asm volatile(
      ".mtx\n"
      "asyncbar.arrive %0, %1, 0;\n"
      : "=R"(phase)
      : "R"(bid)
      : "memory");
  return phase;
}

static __device__ __forceinline__ bool mccl_barrier_try_wait_token_relaxed(
    mccl_mbarrier_t* barrier, mccl_mbarrier_token_t token) {
  uint32_t bid = *barrier;
  asm volatile(
      ".mtx\n"
      "asyncbar.try_wait %0, %1;\n"
      :
      : "R"(bid), "R"(token)
      : "memory");
  return true;
}

static __device__ __forceinline__ void mccl_mbarrier_init(mccl_mbarrier_t* barrier, int id) {
  uint32_t bid = static_cast<uint32_t>(id);
  *barrier = bid;
  asm volatile(
      ".mtx\n"
      "asyncbar.init %0, 1, 0;\n"
      :
      : "R"(bid)
      : "memory");
}

#else

static __device__ __forceinline__ bool mcclSymkTmaNativeSupported() { return false; }
static __device__ __forceinline__ void mccl_cp_async_bulk_global_to_shared(void*, void*, mccl_mbarrier_t*, int) {}
static __device__ __forceinline__ void mccl_fence_proxy_async() {}
static __device__ __forceinline__ void mccl_cp_async_bulk_shared_to_global(void*, void*, int) {}
static __device__ __forceinline__ void mccl_multimem_cp_async_bulk_shared_to_global(void*, void*, int) {}
static __device__ __forceinline__ void mccl_cp_async_bulk_commit_group() {}
static __device__ __forceinline__ void mccl_cp_async_bulk_wait_all() {}
static __device__ __forceinline__ void mccl_cp_async_bulk_wait_all_read() {}
static __device__ __forceinline__ mccl_mbarrier_token_t mccl_barrier_arrive1_tx_relaxed(mccl_mbarrier_t*, uint32_t) { return 0; }
static __device__ __forceinline__ bool mccl_barrier_try_wait_token_relaxed(mccl_mbarrier_t*, mccl_mbarrier_token_t) { return false; }
static __device__ __forceinline__ void mccl_mbarrier_init(mccl_mbarrier_t*, int) {}

#endif

#endif // MCCL_DEVICE_SYMMETRIC_TMA_PTX_CUH_
