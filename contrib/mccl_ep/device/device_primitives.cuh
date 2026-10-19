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

#include "include/common.hpp"

//==============================================================================
// Macros
//==============================================================================

#define UNROLLED_WARP_COPY(UNROLL_FACTOR, LANE_ID, N, DST, SRC, LD_FUNC, ST_FUNC) \
{ \
    constexpr int kLoopStride = 32 * (UNROLL_FACTOR); \
    typename std::remove_reference<decltype(LD_FUNC((SRC) + 0))>::type unrolled_values[(UNROLL_FACTOR)]; \
    auto __src = (SRC); \
    auto __dst = (DST); \
    for (int __i = (LANE_ID); __i < ((N) / kLoopStride) * kLoopStride; __i += kLoopStride) { \
        _Pragma("unroll") \
        for (int __j = 0; __j < (UNROLL_FACTOR); ++ __j) \
            unrolled_values[__j] = LD_FUNC(__src + __i + __j * 32); \
        _Pragma("unroll") \
        for (int __j = 0; __j < (UNROLL_FACTOR); ++ __j) \
            ST_FUNC(__dst + __i + __j * 32, unrolled_values[__j]); \
    } \
    { \
        int __i = ((N) / kLoopStride) * kLoopStride + (LANE_ID); \
        _Pragma("unroll") \
        for (int __j = 0; __j < (UNROLL_FACTOR); ++ __j) { \
            if (__i + __j * 32 < (N)) { \
                unrolled_values[__j] = LD_FUNC(__src + __i + __j * 32); \
            } \
        } \
        _Pragma("unroll") \
        for (int __j = 0; __j < (UNROLL_FACTOR); ++ __j) { \
            if (__i + __j * 32 < (N)) { \
                ST_FUNC(__dst + __i + __j * 32, unrolled_values[__j]); \
            } \
        } \
    } \
}

namespace mccl_ep {

//==============================================================================
// Type Traits and Helper Types
//==============================================================================

template <int kBytes>
struct VecInt {};
template<> struct VecInt<1>  { using vec_t = int8_t; };
template<> struct VecInt<2>  { using vec_t = int16_t; };
template<> struct VecInt<4>  { using vec_t = int; };
template<> struct VecInt<8>  { using vec_t = int64_t; };
template<> struct VecInt<16> { using vec_t = int4; };

template <typename FuncT>
struct PatternVisitor {
    FuncT func;

    __device__ __host__
    explicit PatternVisitor(FuncT&& func): func(std::forward<FuncT>(func)) {}

    __device__ __host__
    auto operator [](const uint32_t& i) {
        return func(i);
    }
};

//==============================================================================
// Basic Device Utilities
//==============================================================================

__device__ __forceinline__ void trap() {
    __trap();
}

__forceinline__ __device__ int get_lane_id() {
    return static_cast<int>(threadIdx.x) & 31;
}

//==============================================================================
// Math Utilities
//==============================================================================

__device__ __forceinline__ float log2f_approx(const float &x) {
    float ret;
    asm volatile(".mtx\n\t"
                 "ftrm1.lg2 %0.f32, %1.f32;"
                 : "=f"(ret)
                 : "f"(x));
    return ret;
}

__device__ __forceinline__ float exp2f_approx(const float &x) {
    float ret;
    asm volatile(".mtx\n\t"
                 "ftrm1.ex2 %0.f32, %1.f32;"
                 : "=f"(ret)
                 : "f"(x));
    return ret;
}

__forceinline__ __device__ float fast_pow2(int x) {
    // We can ensure `-126 <= x and x <= 127`
    uint32_t bits_x = (x + 127) << 23;
    return *reinterpret_cast<float*>(&bits_x);
}

__forceinline__ __device__ int fast_log2_ceil(float x) {
    auto bits_x = *reinterpret_cast<uint32_t*>(&x);
    auto exp_x = (bits_x >> 23) & 0xff;
    auto man_bits = bits_x & ((1 << 23) - 1);
    return exp_x - 127 + (man_bits != 0);
}

//==============================================================================
// FP8 Utilities
//==============================================================================

constexpr float kFP8Margin = 1e-4;
constexpr float kFinfoAmaxE4M3 = 448.0f;
constexpr float kFinfoAmaxInvE4M3 = 1 / 448.0f;

__forceinline__ __device__ void calculate_fp8_scales(float amax, float& scale, float& scale_inv, bool round_scale) {
    if (round_scale) {
        auto exp_scale_inv = fast_log2_ceil(amax * kFinfoAmaxInvE4M3);
        scale = fast_pow2(-exp_scale_inv);
        scale_inv = fast_pow2(exp_scale_inv);
    } else {
        scale_inv = amax * kFinfoAmaxInvE4M3;
        scale = kFinfoAmaxE4M3 / amax;
    }
}

template <bool kIsUE8M0, typename out_dtype_t = std::conditional_t<kIsUE8M0, uint8_t, float>>
__forceinline__ __device__ out_dtype_t extract_required_scale_format(float value) {
    if constexpr (kIsUE8M0) {
        return static_cast<uint8_t>((*reinterpret_cast<uint32_t*>(&value)) >> 23);
    } else {
        return value;
    }
}

//==============================================================================
// Memory Fences
//==============================================================================

#ifndef MCCL_EP_DISABLE_SYS_SCOPE_FOR_PERF_TEST
#define MCCL_EP_DISABLE_SYS_SCOPE_FOR_PERF_TEST 0
#endif

__device__ __forceinline__ void memory_fence() {
#if MCCL_EP_DISABLE_SYS_SCOPE_FOR_PERF_TEST
    asm volatile("" ::: "memory");
#else
    asm volatile(".mtx\n\t"
                 "mbar.acq_rel.sys;"
                 ::: "memory");
#endif
}

__device__ __forceinline__ void memory_fence_gpu() {
    asm volatile(".mtx\n\t"
                 "mbar.acq_rel.gpu;"
                 ::: "memory");
}

__device__ __forceinline__ void memory_fence_cta() {
    __threadfence_block();
}

//==============================================================================
// Load Operations - Volatile
//==============================================================================

__device__ __forceinline__ int ld_volatile_global(const int *ptr) {
    int ret;
    asm volatile(".mtx\n\t"
                 "ld1.volatile %0.s32, [%1].global;"
                 : "=r"(ret)
                 : "l"(ptr)
                 : "memory");
    return ret;
}

__device__ __forceinline__ float ld_volatile_global(const float *ptr) {
    float ret;
    asm volatile(".mtx\n\t"
                 "ld1.volatile %0.f32, [%1].global;"
                 : "=f"(ret)
                 : "l"(ptr)
                 : "memory");
    return ret;
}

__device__ __forceinline__ int64_t ld_volatile_global(const int64_t *ptr) {
    int64_t ret;
    asm volatile(".mtx\n\t"
                 "ld1.volatile %0.s64, [%1].global;"
                 : "=l"(ret)
                 : "l"(ptr)
                 : "memory");
    return ret;
}

__device__ __forceinline__ int64_t ld_volatile_global(const uint64_t *ptr) {
    uint64_t ret;
    asm volatile(".mtx\n\t"
                 "ld1.volatile %0.u64, [%1].global;"
                 : "=l"(ret)
                 : "l"(ptr)
                 : "memory");
    return static_cast<int64_t>(ret);
}

//==============================================================================
// Load Operations - Acquire
//==============================================================================

__device__ __forceinline__ int ld_acquire_sys_global(const int *ptr) {
    int ret;
#if MCCL_EP_DISABLE_SYS_SCOPE_FOR_PERF_TEST
    asm volatile(".mtx\n\t"
                 "ld1.volatile %0.s32, [%1].global;"
                 : "=r"(ret)
                 : "l"(ptr)
                 : "memory");
#else
    asm volatile(".mtx\n\t"
                 "ld1.acquire.sys %0.s32, [%1].global;"
                 : "=r"(ret)
                 : "l"(ptr)
                 : "memory");
#endif
    return ret;
}

__device__ __forceinline__ uint64_t ld_acquire_sys_global(const uint64_t *ptr) {
    uint64_t ret = *reinterpret_cast<const volatile uint64_t*>(ptr);
#if !MCCL_EP_DISABLE_SYS_SCOPE_FOR_PERF_TEST
    mccl::utility::fenceAcquireSystem();
#endif
    return ret;
}

__device__ __forceinline__ int ld_acquire_global(const int *ptr) {
    int ret;
    asm volatile(".mtx\n\t"
                 "ld1.acquire.gpu %0.s32, [%1].global;"
                 : "=r"(ret)
                 : "l"(ptr)
                 : "memory");
    return ret;
}

__device__ __forceinline__ int ld_acquire_cta(const int *ptr) {
    int ret = *reinterpret_cast<const volatile int*>(ptr);
    __threadfence_block();
    return ret;
}

//==============================================================================
// Load Operations - Relaxed (No Allocate)
//==============================================================================

__device__ __forceinline__ uint8_t ld_na_relaxed(const uint8_t *ptr) {
    return *reinterpret_cast<const volatile uint8_t*>(ptr);
}

__device__ __forceinline__ uint16_t ld_na_relaxed(const uint16_t *ptr) {
    return *reinterpret_cast<const volatile uint16_t*>(ptr);
}

__device__ __forceinline__ uint32_t ld_na_relaxed(const uint32_t *ptr) {
    return *reinterpret_cast<const volatile uint32_t*>(ptr);
}

__device__ __forceinline__ uint64_t ld_na_relaxed(const uint64_t *ptr) {
    return *reinterpret_cast<const volatile uint64_t*>(ptr);
}

template <typename dtype_t>
__device__ __forceinline__ dtype_t ld_nc_global(const dtype_t *ptr) {
    auto ret = ld_nc_global(reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(ptr));
    return *reinterpret_cast<dtype_t*>(&ret);
}

template <>
__device__ __forceinline__ uint8_t ld_nc_global(const uint8_t *ptr) {
    return *reinterpret_cast<const volatile uint8_t*>(ptr);
}

template <>
__device__ __forceinline__ int16_t ld_nc_global(const int16_t *ptr) {
    return *reinterpret_cast<const volatile int16_t*>(ptr);
}

template <>
__device__ __forceinline__ uint16_t ld_nc_global(const uint16_t *ptr) {
    return *reinterpret_cast<const volatile uint16_t*>(ptr);
}

template <>
__device__ __forceinline__ int ld_nc_global(const int *ptr) {
    int ret;
    asm volatile(".mtx\n\t"
                 "ld1.weak %0.s32, [%1].global;"
                 : "=r"(ret)
                 : "l"(ptr)
                 : "memory");
    return ret;
}

template <>
__device__ __forceinline__ int64_t ld_nc_global(const int64_t *ptr) {
    int64_t ret;
    asm volatile(".mtx\n\t"
                 "ld1.weak %0.s64, [%1].global;"
                 : "=l"(ret)
                 : "l"(ptr)
                 : "memory");
    return ret;
}

template <>
__device__ __forceinline__ float ld_nc_global(const float *ptr) {
    float ret;
    asm volatile(".mtx\n\t"
                 "ld1.weak %0.f32, [%1].global;"
                 : "=f"(ret)
                 : "l"(ptr)
                 : "memory");
    return ret;
}

template <>
__device__ __forceinline__ int2 ld_nc_global(const int2 *ptr) {
    const volatile int* p = reinterpret_cast<const volatile int*>(ptr);
    return make_int2(p[0], p[1]);
}

template <>
__device__ __forceinline__ int4 ld_nc_global(const int4 *ptr) {
    const volatile int* p = reinterpret_cast<const volatile int*>(ptr);
    return make_int4(p[0], p[1], p[2], p[3]);
}

//==============================================================================
// Store Operations - Release
//==============================================================================

__device__ __forceinline__ void st_release_sys_global(const int *ptr, int val) {
#if MCCL_EP_DISABLE_SYS_SCOPE_FOR_PERF_TEST
    asm volatile(".mtx\n\t"
                 "st2.weak [%0].global, %1.s32;"
                 :
                 : "l"(ptr), "r"(val)
                 : "memory");
#else
    asm volatile(".mtx\n\t"
                 "st2.release.sys [%0].global, %1.s32;"
                 :
                 : "l"(ptr), "r"(val)
                 : "memory");
#endif
}

__device__ __forceinline__ void st_release_cta(const int *ptr, int val) {
    __threadfence_block();
    *reinterpret_cast<volatile int*>(const_cast<int*>(ptr)) = val;
}

//==============================================================================
// Store Operations - Relaxed
//==============================================================================

__device__ __forceinline__ void st_relaxed_sys_global(const int *ptr, int val) {
    asm volatile(".mtx\n\t"
                 "st2.relaxed.sys [%0].global, %1.s32;"
                 :
                 : "l"(ptr), "r"(val)
                 : "memory");
}

__device__ __forceinline__ void st_na_relaxed(const uint8_t *ptr, uint8_t val) {
    *reinterpret_cast<volatile uint8_t*>(const_cast<uint8_t*>(ptr)) = val;
}

__device__ __forceinline__ void st_na_relaxed(const uint16_t *ptr, uint16_t val) {
    *reinterpret_cast<volatile uint16_t*>(const_cast<uint16_t*>(ptr)) = val;
}

__device__ __forceinline__ void st_na_relaxed(const uint32_t *ptr, uint32_t val) {
    *reinterpret_cast<volatile uint32_t*>(const_cast<uint32_t*>(ptr)) = val;
}

__device__ __forceinline__ void st_na_relaxed(const int *ptr, int val) {
    *reinterpret_cast<volatile int*>(const_cast<int*>(ptr)) = val;
}

__device__ __forceinline__ void st_na_relaxed(const int4 *ptr, int4 val) {
    volatile int* p = reinterpret_cast<volatile int*>(const_cast<int4*>(ptr));
    p[0] = val.x;
    p[1] = val.y;
    p[2] = val.z;
    p[3] = val.w;
}

__device__ __forceinline__ void st_na_release(const int *ptr, int val) {
    *reinterpret_cast<volatile int*>(const_cast<int*>(ptr)) = val;
    mccl::utility::fenceReleaseGpu();
}

__device__ __forceinline__ void st_na_release(const uint32_t *ptr, uint32_t val) {
    *reinterpret_cast<volatile uint32_t*>(const_cast<uint32_t*>(ptr)) = val;
    mccl::utility::fenceReleaseGpu();
}

__device__ __forceinline__ void st_na_release(const uint64_t *ptr, uint64_t val) {
    *reinterpret_cast<volatile uint64_t*>(const_cast<uint64_t*>(ptr)) = val;
    mccl::utility::fenceReleaseGpu();
}

template <typename dtype_t>
__device__ __forceinline__ void st_na_global(const dtype_t *ptr, const dtype_t& value) {
    st_na_global(reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(ptr),
                 *reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(&value));
}

template <>
__device__ __forceinline__ void st_na_global(const int *ptr, const int& value) {
    asm volatile(".mtx\n\t"
                 "st2.weak [%0].global, %1.s32;"
                 :
                 : "l"(ptr), "r"(value)
                 : "memory");
}

template <>
__device__ __forceinline__ void st_na_global(const int64_t *ptr, const int64_t& value) {
    asm volatile(".mtx\n\t"
                 "st2.weak [%0].global, %1.s64;"
                 :
                 : "l"(ptr), "l"(value)
                 : "memory");
}

template <>
__device__ __forceinline__ void st_na_global(const float *ptr, const float& value) {
    asm volatile(".mtx\n\t"
                 "st2.weak [%0].global, %1.f32;"
                 :
                 : "l"(ptr), "f"(value)
                 : "memory");
}

template <>
__device__ __forceinline__ void st_na_global(const int4 *ptr, const int4& value) {
    volatile int* p = reinterpret_cast<volatile int*>(const_cast<int4*>(ptr));
    p[0] = value.x;
    p[1] = value.y;
    p[2] = value.z;
    p[3] = value.w;
}

//==============================================================================
// Atomic Operations
//==============================================================================

__device__ __forceinline__ int atomic_add_release_sys_global(const int* ptr, int value) {
    mccl::utility::fenceReleaseSystem();
    int ret = atomicAdd(const_cast<int*>(ptr), value);
    return ret;
}

__device__ __forceinline__ int atomic_add_release_global(const int* ptr, int value) {
    mccl::utility::fenceReleaseGpu();
    int ret = atomicAdd(const_cast<int*>(ptr), value);
    return ret;
}

__forceinline__ __device__ int atomic_cas_cta_acquire(int* addr, int x, int y) {
    int ret = atomicCAS(addr, x, y);
    __threadfence_block();
    return ret;
}

__forceinline__ __device__ int atomic_exch_cta_release(int* addr, int x) {
    __threadfence_block();
    return atomicExch(addr, x);
}

//==============================================================================
// Data Packing and Broadcasting
//==============================================================================

template <typename dtype_a_t, typename dtype_b_t>
__device__ __forceinline__ dtype_b_t pack2(const dtype_a_t& x, const dtype_a_t& y) {
    EP_STATIC_ASSERT(sizeof(dtype_a_t) * 2 == sizeof(dtype_b_t), "Invalid dtypes");
    dtype_b_t packed;
    auto unpacked_ptr = reinterpret_cast<dtype_a_t*>(&packed);
    unpacked_ptr[0] = x, unpacked_ptr[1] = y;
    return packed;
}

template <typename dtype_a_t, typename dtype_b_t>
__device__ __forceinline__ void unpack2(const dtype_b_t& packed, dtype_a_t& x, dtype_a_t& y) {
    EP_STATIC_ASSERT(sizeof(dtype_a_t) * 2 == sizeof(dtype_b_t), "Invalid dtypes");
    auto unpacked_ptr = reinterpret_cast<const dtype_a_t*>(&packed);
    x = unpacked_ptr[0], y = unpacked_ptr[1];
}

template <typename dtype_t>
__device__ __forceinline__ dtype_t broadcast(dtype_t& ptr, int src_lane_idx) {
    EP_STATIC_ASSERT(sizeof(dtype_t) % sizeof(int) == 0, "");
    auto send_int_values = reinterpret_cast<int*>(&ptr);
    int recv_int_values[sizeof(dtype_t) / sizeof(int)];
    #pragma unroll
    for (int i = 0; i < sizeof(dtype_t) / sizeof(int); ++ i)
        recv_int_values[i] = __shfl_sync(0xffffffff, send_int_values[i], src_lane_idx);
    return *reinterpret_cast<dtype_t*>(recv_int_values);
}

//==============================================================================
// Warp-Level Reduction Operations
//==============================================================================

template <typename T> struct ReduceSum { __device__ T operator()(T a, T b) const { return a + b; } };
template <typename T> struct ReduceMax { __device__ T operator()(T a, T b) const { return a > b ? a : b; } };
template <typename T> struct ReduceMin { __device__ T operator()(T a, T b) const { return a < b ? a : b; } };
template <typename T> struct ReduceAnd { __device__ T operator()(T a, T b) const { return a & b; } };
template <typename T> struct ReduceOr  { __device__ T operator()(T a, T b) const { return a | b; } };

template <int kNumLanesPerGroup, bool kIntergroupReduce, typename T, typename Op>
__forceinline__ __device__ T warp_reduce(T value, Op op) {
    EP_STATIC_ASSERT(kNumLanesPerGroup == 32 or kNumLanesPerGroup == 16 or kNumLanesPerGroup == 8 or
                     kNumLanesPerGroup ==  4 or kNumLanesPerGroup == 2  or kNumLanesPerGroup == 1,
                     "Invalid number of lanes");
    constexpr uint32_t mask = 0xffffffff;
    if constexpr (kIntergroupReduce) {
        if constexpr (kNumLanesPerGroup <=  1) value = op(value, __shfl_xor_sync(mask, value,  1));
        if constexpr (kNumLanesPerGroup <=  2) value = op(value, __shfl_xor_sync(mask, value,  2));
        if constexpr (kNumLanesPerGroup <=  4) value = op(value, __shfl_xor_sync(mask, value,  4));
        if constexpr (kNumLanesPerGroup <=  8) value = op(value, __shfl_xor_sync(mask, value,  8));
        if constexpr (kNumLanesPerGroup <= 16) value = op(value, __shfl_xor_sync(mask, value, 16));
    } else {
        if constexpr (kNumLanesPerGroup >= 32) value = op(value, __shfl_xor_sync(mask, value, 16));
        if constexpr (kNumLanesPerGroup >= 16) value = op(value, __shfl_xor_sync(mask, value,  8));
        if constexpr (kNumLanesPerGroup >=  8) value = op(value, __shfl_xor_sync(mask, value,  4));
        if constexpr (kNumLanesPerGroup >=  4) value = op(value, __shfl_xor_sync(mask, value,  2));
        if constexpr (kNumLanesPerGroup >=  2) value = op(value, __shfl_xor_sync(mask, value,  1));
    }
    return value;
}

template <int kNumLanesPerGroup = 32, bool kIntergroupReduce = false, typename T>
__forceinline__ __device__ T warp_reduce_sum(T value) {
    return warp_reduce<kNumLanesPerGroup, kIntergroupReduce, T>(value, ReduceSum<T>{});
}

template <int kNumLanesPerGroup = 32, bool kIntergroupReduce = false, typename T>
__forceinline__ __device__ T warp_reduce_max(T value) {
    return warp_reduce<kNumLanesPerGroup, kIntergroupReduce, T>(value, ReduceMax<T>{});
}

template <int kNumLanesPerGroup = 32, bool kIntergroupReduce = false, typename T>
__forceinline__ __device__ T warp_reduce_min(T value) {
    return warp_reduce<kNumLanesPerGroup, kIntergroupReduce, T>(value, ReduceMin<T>{});
}

template <int kNumLanesPerGroup = 32, bool kIntergroupReduce = false, typename T>
__forceinline__ __device__ T warp_reduce_and(T value) {
    return warp_reduce<kNumLanesPerGroup, kIntergroupReduce, T>(value, ReduceAnd<T>{});
}

template <int kNumLanesPerGroup = 32, bool kIntergroupReduce = false, typename T>
__forceinline__ __device__ T warp_reduce_or(T value) {
    return warp_reduce<kNumLanesPerGroup, kIntergroupReduce, T>(value, ReduceOr<T>{});
}

//==============================================================================
// Block-Level Synchronization
//==============================================================================

__forceinline__ __device__ void acquire_lock(int* mutex) {
    // To make later memory operations valid, we must use `acquire` for memory semantics
    while (atomic_cas_cta_acquire(mutex, 0, 1) != 0);
}

__forceinline__ __device__ void release_lock(int* mutex) {
    // To make previous memory operations visible to other threads, we must use `release` for memory semantics
    atomic_exch_cta_release(mutex, 0);
}

template <int kNumRanks, bool kSyncOnly = false>
__forceinline__ __device__ void
barrier_block(int** barrier_signal_ptrs, int rank) {
    auto thread_id = static_cast<int>(threadIdx.x);

    // For non-sync-only cases, the memory operations by other threads in the block must be visible to the `sys` scope
    if constexpr (not kSyncOnly) {
        memory_fence();
        __syncthreads();
    }

    // Add self-ranks, sub other ranks
    if (thread_id < kNumRanks) {
        atomicAdd_system(barrier_signal_ptrs[rank] + thread_id, FINISHED_SUM_TAG);
        atomicSub_system(barrier_signal_ptrs[thread_id] + rank, FINISHED_SUM_TAG);
    }
    EP_DEVICE_ASSERT(kNumRanks <= blockDim.x);

    // Check timeout
    auto start_time = clock64();
    while (true) {
        auto value = thread_id < kNumRanks ? ld_volatile_global(barrier_signal_ptrs[rank] + thread_id) : 0;
        if (__all_sync(0xffffffff, value <= 0))
            break;

        if (clock64() - start_time > NUM_TIMEOUT_CYCLES and thread_id < kNumRanks) {
            printf("MCCL EP timeout check failed: rank = %d, thread = %d, value = %d)\n", rank, thread_id, value);
            trap();
        }
    }
    __syncthreads();
}

//==============================================================================
// Task Distribution
//==============================================================================

__forceinline__ __device__ void get_channel_task_range(int num_tokens, int num_sms, int sm_id,
                                                       int& token_start_idx, int& token_end_idx) {
    int num_tokens_per_sm = ceil_div(num_tokens, num_sms);
    token_start_idx = min(num_tokens_per_sm * sm_id, num_tokens);
    token_end_idx = min(token_start_idx + num_tokens_per_sm, num_tokens);
}

//==============================================================================
// MUSA TME async copy and barrier primitives
//==============================================================================

__device__ __forceinline__ uint32_t elect_one_sync() {
    return get_lane_id() == 0;
}

// Fence operations for async proxy
__device__ __forceinline__ void fence_view_async_shared() {
    __threadfence_block();
}

__device__ __forceinline__ void fence_barrier_init() {
    __threadfence_block();
}

__device__ __forceinline__ int tme_barrier_id(uint64_t* mbar_ptr) {
    // MUSA TME async barriers are named objects.  The LL code still passes the
    // original mbarrier shared-memory slot, so derive a stable named
    // barrier from both the 128B TME stage and the 8B slot inside that stage.
    // Using only the 8B slot aliases 128B-aligned stages; using only the 128B
    // stage aliases adjacent full/empty barriers.
    auto smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_ptr));
    return 1 + static_cast<int>(((smem_addr >> 7) + ((smem_addr >> 3) & 0xf)) & 0x3f);
}

// Mbarrier operations
__device__ __forceinline__ void mbarrier_init(uint64_t* mbar_ptr, uint32_t arrive_count) {
    __musa::async_barrier barrier(tme_barrier_id(mbar_ptr));
    barrier.init_arrival(arrive_count);
}

__device__ __forceinline__ void mbarrier_inval(uint64_t* mbar_ptr) {
    (void)mbar_ptr;
}

template <bool kWithMultiStages = false>
__device__ __forceinline__ void mbarrier_wait(uint64_t* mbar_ptr, uint32_t& phase, int stage_idx = 0) {
    const auto wait_phase = kWithMultiStages ? (phase >> stage_idx) & 1 : phase;
    __musa::async_barrier barrier(tme_barrier_id(mbar_ptr));
    barrier.wait(wait_phase);
    phase ^= kWithMultiStages ? (1 << stage_idx) : 1;
}

__device__ __forceinline__ void mbarrier_arrive_and_expect_tx(uint64_t* mbar_ptr, int num_bytes) {
    (void)num_bytes;
    __musa::async_barrier barrier(tme_barrier_id(mbar_ptr));
    __threadfence_block();
    barrier.arrive_noret();
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* mbar_ptr) {
    __musa::async_barrier barrier(tme_barrier_id(mbar_ptr));
    __threadfence_block();
    barrier.arrive_noret();
}

// TMA operations
constexpr uint64_t kEvictFirst = 0x12f0000000000000;
constexpr uint64_t kEvictNormal = 0x1000000000000000;

__device__ __forceinline__ void tma_store_fence() {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 420
    __musa::memcpy_idf_gpu();
#else
    __musa::memcpy_idf_l2();
#endif
    __threadfence_block();
}

__device__ __forceinline__ void tma_load_1d(const void* smem_ptr, const void* gmem_ptr, uint64_t* mbar_ptr, int num_bytes,
                                             bool evict_first = true) {
    (void)evict_first;
    __musa::async_barrier barrier(tme_barrier_id(mbar_ptr));
    __musa::memcpy_async_blk(smem_ptr, gmem_ptr, static_cast<uint32_t>(num_bytes), barrier);
}

__device__ __forceinline__ void tma_store_1d(const void* smem_ptr, const void* gmem_ptr, int num_bytes,
                                             bool evict_first = true) {
    (void)evict_first;
    __musa::memcpy_blk(smem_ptr, gmem_ptr, static_cast<uint32_t>(num_bytes));
    __musa_tme_store_commit();
}

template <int N = 0>
__device__ __forceinline__ void tma_store_wait() {
    (void)N;
    __musa_tme_store_read_wait();
}

} // namespace mccl_ep
