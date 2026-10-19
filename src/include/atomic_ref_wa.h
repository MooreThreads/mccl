/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __ATOMIC_REF_WA_H__
#define __ATOMIC_REF_WA_H__
#include <musa_runtime.h>
#include <musa.h>
#include <musa_fp16.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa/atomic>

namespace musa
{
    // enum class memory_order  : int
    // {
    //     relaxed,
    //     consume,
    //     acquire,
    //     release,
    //     acq_rel,
    //     seq_cst
    // };

    // enum class thread_scope : int {
    //     thread,
    //     block,
    //     device,
    //     system
    // };

    template <typename T>
    struct IsFloatingPoint : std::false_type
    {
    };
#if defined(__clang__) && defined(__MUSA__)   
    template <>
    struct IsFloatingPoint<__half> : std::true_type
    {
    };
#endif
#if defined(__MUSA_BF16_TYPES_EXIST__)
    template <>
    struct IsFloatingPoint<__mt_bfloat16> : std::true_type
    {
    };
#endif
#if defined(__MUSA_FP8_TYPES_EXIST__)
    template <>
    struct IsFloatingPoint<__mt_fp8_e4m3> : std::true_type
    {
    };
    template <>
    struct IsFloatingPoint<__mt_fp8_e5m2> : std::true_type
    {
    };
#endif
    template <>
    struct IsFloatingPoint<float> : std::true_type
    {
    };
    template <>
    struct IsFloatingPoint<double> : std::true_type
    {
    };

    // inline constexpr memory_order  memory_order_relaxed = memory_order ::relaxed;
    // inline constexpr memory_order  memory_order_consume = memory_order ::consume;
    // inline constexpr memory_order  memory_order_acquire = memory_order ::acquire;
    // inline constexpr memory_order  memory_order_release = memory_order ::release;
    // inline constexpr memory_order  memory_order_acq_rel = memory_order ::acq_rel;
    // inline constexpr memory_order  memory_order_seq_cst = memory_order ::seq_cst;


    // inline constexpr thread_scope thread_scope_thread = thread_scope::thread;
    // inline constexpr thread_scope thread_scope_block = thread_scope::block;
    // inline constexpr thread_scope thread_scope_device = thread_scope::device;
    // inline constexpr thread_scope thread_scope_system = thread_scope::system;

    

#if !defined(MUSART_VERSION) || MUSART_VERSION < 50000
    // base class for non-integral, non-floating-point, non-pointer types
    template <typename _Tp, musa::thread_scope _Scope = thread_scope::thread_scope_thread>
    struct atomic_ref
    {
    public:
        using value_type = _Tp;

        atomic_ref  &operator=(const atomic_ref  &) = delete;

        explicit __device__ atomic_ref (_Tp &__t) : _M_ptr(&__t)
        {
        }

        __device__ atomic_ref (const atomic_ref  &) noexcept = default;

        __device__ _Tp
        operator=(_Tp __t) const noexcept
        {
            this->store(__t);
            return __t;
        }

        __device__ operator _Tp() const noexcept { return this->load(); }

        __device__ void
        store(_Tp __t, memory_order  __m = musa::memory_order_seq_cst) const noexcept
        {
            this->sync_scope(__m);
            *_M_ptr = __t;
        }

        __device__ _Tp
        load(memory_order  __m = musa::memory_order_seq_cst) const noexcept
        {   
            this->sync_scope(__m);
            return *_M_ptr;
        }

        __device__ _Tp
        fetch_add(_Tp __i, memory_order  __m = musa::memory_order_seq_cst) const noexcept
        {
            this->sync_scope(__m);
            return atomicAdd(_M_ptr, __i);
        }

        __device__ _Tp
        fetch_max(_Tp __i, memory_order  __m = musa::memory_order_seq_cst) const noexcept
        {
            this->sync_scope(__m);
            return atomicMax(_M_ptr, __i);
        }

    private:
        _Tp *_M_ptr;

        __device__ const void sync_scope(const memory_order  __m = musa::memory_order_seq_cst) const noexcept{
            switch (_Scope)
            {
            case thread_scope_thread:
                __syncwarp();
                break;
            case thread_scope_block:
                __threadfence_block();
                break;
            case thread_scope_device:
                __threadfence();
                break;
            case thread_scope_system:
                __threadfence_system();
                break;
            default:
                // __trap();
                break;
            };
        }
    };
#endif
}

#endif // __ATOMIC_REF_WA_H__
