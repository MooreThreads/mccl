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

#ifndef _MCCL_DEVICE_UTILITY_H_
#define _MCCL_DEVICE_UTILITY_H_

// Compiler-specific check for MUSA device compilation. Some host-only clang
// invocations may define compiler-family macros without enabling device code.
#ifndef MCCL_CHECK_MUSACC
    #if defined(MCCL_HOSTLIB_ONLY)
        #define MCCL_CHECK_MUSACC 0
    #elif defined(__MUSACC__) || defined(__MUSA_ARCH__) || defined(__MUSA__)
        #define MCCL_CHECK_MUSACC 1
    #else
        #define MCCL_CHECK_MUSACC 0
    #endif
#endif

#if MCCL_CHECK_MUSACC
#include "atomic_ref_wa.h"
#endif

#if MCCL_CHECK_MUSACC
  #if defined(MCCL_HOSTLIB_ONLY) || defined(__clang_llvm_bitcode_lib__)
    #define MCCL_DEVICE_INLINE __device__ __attribute__((always_inline))
    #define MCCL_HOST_DEVICE_INLINE __host__ __device__ __attribute__((always_inline))
  #else
    #define MCCL_DEVICE_INLINE __device__ __forceinline__
    #define MCCL_HOST_DEVICE_INLINE __host__ __device__ __forceinline__
  #endif
#else
  #ifndef __host__
    #define __host__
  #endif
  #define MCCL_DEVICE_INLINE
  #if defined(MCCL_OS_WINDOWS)
    #define MCCL_HOST_DEVICE_INLINE __forceinline
  #else
    #define MCCL_HOST_DEVICE_INLINE inline __attribute__((always_inline))
  #endif
#endif

#if defined(__cpp_if_constexpr) && __cpp_if_constexpr >= 201606
  #ifndef MCCL_IF_CONSTEXPR
    #define MCCL_IF_CONSTEXPR constexpr
  #endif
#else
  #ifndef MCCL_IF_CONSTEXPR
    #define MCCL_IF_CONSTEXPR
  #endif
#endif

#if __cplusplus
#define MCCL_EXTERN_C extern "C"
#else
#define MCCL_EXTERN_C
#endif

#ifdef __clang_llvm_bitcode_lib__
#define MCCL_IR_EXTERN_C extern "C"
#else
#define MCCL_IR_EXTERN_C
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#if defined(MCCL_OS_WINDOWS)
#include <intrin.h>
#endif

#if MCCL_CHECK_MUSACC
#include <musa/atomic>
#endif

#if __cplusplus
namespace mccl {
namespace utility {

#if MCCL_CHECK_MUSACC
// mp_32 must avoid noflush. MTCC selects scoped SYSTEM lowering on HS.
static MCCL_DEVICE_INLINE void fenceReleaseSystem() {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 320
  __threadfence_system_release();
#else
  __threadfence_system_noflush();
#endif
}

// The legacy system fence must flush cached writes before publishing progress.
static MCCL_DEVICE_INLINE void fenceReleaseSystemWithFlush() {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ == 320
  __musa_fence_rel();
#elif defined(__MUSA_ARCH__) && __MUSA_ARCH__ > 320
  fenceReleaseSystem();
#else
  __threadfence_system();
#endif
}

static MCCL_DEVICE_INLINE void fenceAcquireSystem() {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 320
  __threadfence_system_wait();
#else
  __musa_fence_acq();
#endif
}

// The scoped-system builtin identifies compilers that also expose the GPU wrappers.
static MCCL_DEVICE_INLINE void fenceReleaseGpu() {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310 && __has_builtin(__musa_fence_rel_sys)
  __threadfence_release();
#else
  __musa_fence_rel();
#endif
}

static MCCL_DEVICE_INLINE void fenceAcquireGpu() {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310 && __has_builtin(__musa_fence_acq_sys)
  __threadfence_wait();
#else
  __musa_fence_acq();
#endif
}

// musa/atomic is included so device code can poll the abort flag cheaply.
static MCCL_DEVICE_INLINE bool testAbort(uint32_t* abortFlag, uint32_t& steps) {
  const uint32_t maxSteps = 10000;
  if (++steps < maxSteps) {
    return false;
  } else {
    steps = 0;
    return abortFlag != nullptr && musa::atomic_ref<uint32_t>{*abortFlag}.load(musa::memory_order_relaxed) != 0;
  }
}
#else
static MCCL_DEVICE_INLINE bool testAbort(uint32_t* abortFlag, uint32_t& steps) {
  const uint32_t maxSteps = 10000;
  if (++steps < maxSteps) {
    return false;
  } else {
    volatile uint32_t *ptr = (volatile uint32_t*)abortFlag;
    steps = 0;
    return ptr != nullptr && *ptr != 0;
  }
}
#endif

template<typename T>
T&& declval() noexcept {
  static_assert(sizeof(T)!=sizeof(T), "You can't evaluate declval.");
}

template <typename>
struct always_false {
  static constexpr bool value = false;
};

template<typename T, T value_>
struct ValueAsType { static constexpr T value = value_; };

// Returns the value zero but the compiler cannot prove that it is zero so it
// is useful to inhibit compiler optimizations.
#if MCCL_CHECK_MUSACC
template<typename=void>
MCCL_DEVICE_INLINE int opaqueZero() {
  __device__ static int zero = 0;
  return __ldg(&zero);
}
#endif

template<typename X, typename Y, typename Z = decltype(X()+Y())>
MCCL_HOST_DEVICE_INLINE constexpr Z divUp(X x, Y y) {
  return (x+y-1)/y;
}

template<typename X, typename Y, typename Z = decltype(X()+Y())>
MCCL_HOST_DEVICE_INLINE constexpr Z roundUp(X x, Y y) {
  return (x+y-1) - (x+y-1)%y;
}
template<typename X, typename Y, typename Z = decltype(X()+Y())>
MCCL_HOST_DEVICE_INLINE constexpr Z roundDown(X x, Y y) {
  return x - x%y;
}

// assumes second argument is a power of 2
template<typename X, typename Y, typename Z = decltype(X()+Y())>
MCCL_HOST_DEVICE_INLINE constexpr Z alignUp(X x, Y a) {
  return (x + a-1) & -Z(a);
}
template<typename T>
MCCL_HOST_DEVICE_INLINE T* alignUp(T* x, size_t a) {
  static_assert(sizeof(T) == 1, "Only single byte types allowed.");
  return reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(x) + a-1) & -uintptr_t(a));
}
template<typename T>
MCCL_HOST_DEVICE_INLINE void* alignUp(void const* x, size_t a) {
  return reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(x) + a-1) & -uintptr_t(a));
}

// assumes second argument is a power of 2
template<typename X, typename Y, typename Z = decltype(X()+int())>
MCCL_HOST_DEVICE_INLINE constexpr Z alignDown(X x, Y a) {
  return x & -Z(a);
}
template<typename T>
MCCL_HOST_DEVICE_INLINE T* alignDown(T* x, size_t a) {
  static_assert(sizeof(T) == 1, "Only single byte types allowed.");
  return reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(x) & -uintptr_t(a));
}
template<typename T>
MCCL_HOST_DEVICE_INLINE void* alignDown(void const* x, size_t a) {
  return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(x) & -uintptr_t(a));
}

template<typename T>
MCCL_HOST_DEVICE_INLINE T add4G(T base, int delta4G) {
  union { uint32_t u32[2]; T tmp; };
  tmp = base;
  u32[1] += delta4G;
  return tmp;
}


template<typename Int>
MCCL_HOST_DEVICE_INLINE constexpr bool isPow2(Int x) {
  return (x & (x-1)) == 0;
}

template<typename Uint>
MCCL_HOST_DEVICE_INLINE bool rollingLessEq(Uint a, Uint b, int nBits = 8*sizeof(Uint)) {
  static_assert(Uint(0) < Uint(-1), "Uint must be unsigned.");
  Uint m = Uint(-1) >> (8*sizeof(Uint) - nBits);
  return ((b-a) & m) <= m>>1;
}
template<typename Uint>
MCCL_HOST_DEVICE_INLINE bool rollingLessThan(Uint a, Uint b, int nBits = 8*sizeof(Uint)) {
  return !rollingLessEq(b, a, nBits);
}

// Produce the reciprocal of x for use in idivByRcp
MCCL_HOST_DEVICE_INLINE constexpr uint32_t idivRcp32(uint32_t x) {
  return uint32_t(-1)/x + isPow2(x);
}
MCCL_HOST_DEVICE_INLINE constexpr uint64_t idivRcp64(uint64_t x) {
  return uint64_t(-1)/x + isPow2(x);
}

MCCL_HOST_DEVICE_INLINE uint32_t mul32hi(uint32_t a, uint32_t b) {
#if __MUSA_ARCH__
  return __umulhi(a, b);
#else
  return uint64_t(a)*b >> 32;
#endif
}
MCCL_HOST_DEVICE_INLINE uint64_t mul64hi(uint64_t a, uint64_t b) {
#if __MUSA_ARCH__
  return __umul64hi(a, b);
#elif defined(MCCL_OS_WINDOWS)
  return __umulh(a, b);
#else
  return (uint64_t)(((unsigned __int128)a)*b >> 64);
#endif
}

// Produce the reciprocal of x*y given their respective reciprocals. This incurs
// no integer division on device.
MCCL_HOST_DEVICE_INLINE uint32_t imulRcp32(uint32_t x, uint32_t xrcp, uint32_t y, uint32_t yrcp) {
  if (xrcp == 0) return yrcp;
  if (yrcp == 0) return xrcp;
  uint32_t rcp = mul32hi(xrcp, yrcp);
  uint32_t rem = -x*y*rcp;
  if (x*y <= rem) rcp += 1;
  return rcp;
}
MCCL_HOST_DEVICE_INLINE uint64_t imulRcp64(uint64_t x, uint64_t xrcp, uint64_t y, uint64_t yrcp) {
  if (xrcp == 0) return yrcp;
  if (yrcp == 0) return xrcp;
  uint64_t rcp = mul64hi(xrcp, yrcp);
  uint64_t rem = -x*y*rcp;
  if (x*y <= rem) rcp += 1;
  return rcp;
}

// Fast unsigned integer division where divisor has precomputed reciprocal.
// idivFast(x, y, idivRcp(y)) == x/y
MCCL_HOST_DEVICE_INLINE void idivmodFast32(uint32_t *quo, uint32_t *rem, uint32_t x, uint32_t y, uint32_t yrcp) {
  uint32_t q = yrcp == 0 ? x : mul32hi(x, yrcp);
  uint32_t r = x - y*q;
  if (r >= y) { q += 1; r -= y; }
  *quo = q;
  *rem = r;
}
MCCL_HOST_DEVICE_INLINE void idivmodFast64(uint64_t *quo, uint64_t *rem, uint64_t x, uint64_t y, uint64_t yrcp) {
  uint64_t q = yrcp == 0 ? x : mul64hi(x, yrcp);
  uint64_t r = x - y*q;
  if (r >= y) { q += 1; r -= y; }
  *quo = q;
  *rem = r;
}

MCCL_HOST_DEVICE_INLINE uint32_t idivFast32(uint32_t x, uint32_t y, uint32_t yrcp) {
  uint32_t q, r;
  idivmodFast32(&q, &r, x, y, yrcp);
  return q;
}
MCCL_HOST_DEVICE_INLINE uint32_t idivFast64(uint64_t x, uint64_t y, uint64_t yrcp) {
  uint64_t q, r;
  idivmodFast64(&q, &r, x, y, yrcp);
  return q;
}

MCCL_HOST_DEVICE_INLINE uint32_t imodFast32(uint32_t x, uint32_t y, uint32_t yrcp) {
  uint32_t q, r;
  idivmodFast32(&q, &r, x, y, yrcp);
  return r;
}
MCCL_HOST_DEVICE_INLINE uint64_t imodFast64(uint64_t x, uint64_t y, uint64_t yrcp) {
  uint64_t q, r;
  idivmodFast64(&q, &r, x, y, yrcp);
  return r;
}

#if MCCL_CHECK_MUSACC
// Precomputed integer reciprocoals for denominator values 1..64 inclusive.
// Pass these to idivFast64() for fast division on the GPU.
MCCL_DEVICE_INLINE uint64_t idivRcp64_upto64(int x) {
  static constexpr uint64_t table[65] = {
    idivRcp64(0x01), idivRcp64(0x01), idivRcp64(0x02), idivRcp64(0x03),
    idivRcp64(0x04), idivRcp64(0x05), idivRcp64(0x06), idivRcp64(0x07),
    idivRcp64(0x08), idivRcp64(0x09), idivRcp64(0x0a), idivRcp64(0x0b),
    idivRcp64(0x0c), idivRcp64(0x0d), idivRcp64(0x0e), idivRcp64(0x0f),
    idivRcp64(0x10), idivRcp64(0x11), idivRcp64(0x12), idivRcp64(0x13),
    idivRcp64(0x14), idivRcp64(0x15), idivRcp64(0x16), idivRcp64(0x17),
    idivRcp64(0x18), idivRcp64(0x19), idivRcp64(0x1a), idivRcp64(0x1b),
    idivRcp64(0x1c), idivRcp64(0x1d), idivRcp64(0x1e), idivRcp64(0x1f),
    idivRcp64(0x20), idivRcp64(0x21), idivRcp64(0x22), idivRcp64(0x23),
    idivRcp64(0x24), idivRcp64(0x25), idivRcp64(0x26), idivRcp64(0x27),
    idivRcp64(0x28), idivRcp64(0x29), idivRcp64(0x2a), idivRcp64(0x2b),
    idivRcp64(0x2c), idivRcp64(0x2d), idivRcp64(0x2e), idivRcp64(0x2f),
    idivRcp64(0x30), idivRcp64(0x31), idivRcp64(0x32), idivRcp64(0x33),
    idivRcp64(0x34), idivRcp64(0x35), idivRcp64(0x36), idivRcp64(0x37),
    idivRcp64(0x38), idivRcp64(0x39), idivRcp64(0x3a), idivRcp64(0x3b),
    idivRcp64(0x3c), idivRcp64(0x3d), idivRcp64(0x3e), idivRcp64(0x3f),
    idivRcp64(0x40)
  };
  return table[x];
}
#endif

#if MCCL_CHECK_MUSACC
MCCL_DEVICE_INLINE uint32_t idivRcp32_upto64(int x) {
  // Match the exact 32-bit result without the MUSA device-local 64-bit table.
  return idivRcp32(uint32_t(x == 0 ? 1 : x));
}
#endif

#if MCCL_CHECK_MUSACC
MCCL_DEVICE_INLINE musa::memory_order acquireOrderOf(musa::memory_order ord) {
  return ord == musa::memory_order_release ? musa::memory_order_relaxed :
         ord == musa::memory_order_acq_rel ? musa::memory_order_acquire :
         ord;
}
MCCL_DEVICE_INLINE musa::memory_order releaseOrderOf(musa::memory_order ord) {
  return ord == musa::memory_order_acquire ? musa::memory_order_relaxed :
         ord == musa::memory_order_acq_rel ? musa::memory_order_release :
         ord;
}
#endif

#if MCCL_CHECK_MUSACC
template<typename T>
MCCL_DEVICE_INLINE T atomicLoad(T* ptr, musa::memory_order ord, musa::thread_scope scope) {
  switch (scope) {
  case musa::thread_scope_thread:
    return musa::atomic_ref<T, musa::thread_scope_thread>{*ptr}.load(ord);
  case musa::thread_scope_block:
    return musa::atomic_ref<T, musa::thread_scope_block>{*ptr}.load(ord);
  case musa::thread_scope_device:
    return musa::atomic_ref<T, musa::thread_scope_device>{*ptr}.load(ord);
  case musa::thread_scope_system:
    return musa::atomic_ref<T, musa::thread_scope_system>{*ptr}.load(ord);
  default: __builtin_unreachable();
  }
}
#endif

#if MCCL_CHECK_MUSACC
template<typename T>
MCCL_DEVICE_INLINE void atomicStore(T* ptr, T val, musa::memory_order ord, musa::thread_scope scope) {
  switch (scope) {
  case musa::thread_scope_thread:
    musa::atomic_ref<T, musa::thread_scope_thread>{*ptr}.store(val, ord);
    break;
  case musa::thread_scope_block:
    musa::atomic_ref<T, musa::thread_scope_block>{*ptr}.store(val, ord);
    break;
  case musa::thread_scope_device:
    musa::atomic_ref<T, musa::thread_scope_device>{*ptr}.store(val, ord);
    break;
  case musa::thread_scope_system:
    musa::atomic_ref<T, musa::thread_scope_system>{*ptr}.store(val, ord);
    break;
  default: __builtin_unreachable();
  }
}
#endif

#if MCCL_CHECK_MUSACC
MCCL_DEVICE_INLINE int lane() {
  int ret;
  asm("mov.u32 %0, %%laneid;" : "=r"(ret));
  return ret;
}
MCCL_DEVICE_INLINE unsigned int lanemask_lt() {
  unsigned int ret;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(ret));
  return ret;
}
#endif

#if MCCL_CHECK_MUSACC
// Load anything, but cache like its constant memory.
template<typename T>
MCCL_DEVICE_INLINE T loadConst(T const *p) {
  if (alignof(T) == 1) {
    union { uint8_t part[sizeof(T)]; T ret; };
    for (int i=0; i < (int)sizeof(T); i++) part[i] = __ldg((uint8_t const*)p + i);
    return ret;
  } else if (alignof(T) == 2) {
    union { uint16_t part[sizeof(T)/2]; T ret; };
    for (int i=0; i < (int)sizeof(T)/2; i++) part[i] = __ldg((uint16_t const*)p + i);
    return ret;
  } else if (alignof(T) == 4) {
    union { uint32_t part[sizeof(T)/4]; T ret; };
    for (int i=0; i < (int)sizeof(T)/4; i++) part[i] = __ldg((uint32_t const*)p + i);
    return ret;
  } else if (alignof(T) == 8) {
    union { uint64_t part[sizeof(T)/8]; T ret; };
    for (int i=0; i < (int)sizeof(T)/8; i++) part[i] = __ldg((uint64_t const*)p + i);
    return ret;
  } else { // alignof(T) >= 16
    union { ulonglong2 part[sizeof(T)/16]; T ret; };
    for (int i=0; i < (int)sizeof(T)/16; i++) part[i] = __ldg((ulonglong2 const*)p + i);
    return ret;
  }
}
#endif

////////////////////////////////////////////////////////////////////////////////
// Optional<T>: Holds a T that may or may not be constructed. An Optional
// constructed with a Present<Arg...> will have its T constructed via the
// T::T(Arg...) constructor. An Optional constructed with a Absent will not
// have its T constructed.

template<int ...vals>
struct IntSeq {};

template<int n, int m, int ...i>
struct IntSeqUpTo: IntSeqUpTo<n, m+1, i..., m> {};
template<int n, int ...i>
struct IntSeqUpTo<n, n, i...> { using Type = IntSeq<i...>; };

// Present<Arg...>: Packs a list of arguments together to be passed to Optional<T>.
template<typename ...Arg>
struct Present;
template<>
struct Present<> {};
template<typename H, typename ...T>
struct Present<H, T...> {
  H h;
  Present<T...> t;

  MCCL_HOST_DEVICE_INLINE Present(H h, Present<T...> t): h(static_cast<H>(h)), t(t) {}
  MCCL_HOST_DEVICE_INLINE Present(Present const& that): h(static_cast<H>(that.h)), t(that.t) {}

  MCCL_HOST_DEVICE_INLINE H get(IntSeq<0>) {
    return static_cast<H>(h);
  }
  template<int i>
  MCCL_HOST_DEVICE_INLINE decltype(auto) get(IntSeq<i>) {
    return t.get(IntSeq<i-1>{});
  }
};

MCCL_HOST_DEVICE_INLINE Present<> present() {
  return Present<>{};
}
template<typename H, typename ...T>
MCCL_HOST_DEVICE_INLINE Present<H&&, T&&...> present(H&& h, T&& ...t) {
  return Present<H&&, T&&...>{static_cast<H&&>(h), present(static_cast<T&&>(t)...)};
}

struct Absent {};

template<typename T>
struct Optional {
  bool present; // Is `thing` constructed.
  union { T thing; };

  // Construct with absent thing:
  MCCL_HOST_DEVICE_INLINE constexpr Optional(): present(false) {}
  MCCL_HOST_DEVICE_INLINE constexpr Optional(Absent): present(false) {}

  // Helper constructor
  template<int ...i, typename ...Arg>
  MCCL_HOST_DEVICE_INLINE Optional(Present<Arg...> args, IntSeq<i...>):
    present(true),
    thing{args.get(IntSeq<i>())...} {
  }
  // Construct with present thing:
  template<typename ...Arg>
  MCCL_HOST_DEVICE_INLINE Optional(Present<Arg...> args):
    Optional(args, typename IntSeqUpTo<sizeof...(Arg), 0>::Type()) {
  }

  MCCL_HOST_DEVICE_INLINE ~Optional() {
    if (present) thing.~T();
  }
};

}}
#endif // __cplusplus
#endif
