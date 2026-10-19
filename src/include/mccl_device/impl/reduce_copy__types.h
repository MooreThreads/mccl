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

#ifndef _MCCL_DEVICE_REDUCE_COPY__TYPES_H_
#define _MCCL_DEVICE_REDUCE_COPY__TYPES_H_

#include "vector__types.h"
#include "../coop.h"
#include "../ptr.h"
#include "../utility.h"
#include <type_traits>

namespace mccl {
namespace utility {

template<typename T>
struct OpSum {
  using EltType = T;
  MCCL_DEVICE_INLINE T operator()(const T& a, const T& b) const { return a + b; }
};

#if MCCL_CHECK_MUSACC
// MUSA FP8 scalars expose explicit conversions rather than arithmetic operators.
template<> struct OpSum<__mt_fp8_e4m3> {
  using EltType = __mt_fp8_e4m3;
  MCCL_DEVICE_INLINE EltType operator()(const EltType& a, const EltType& b) const {
    return EltType(float(a) + float(b));
  }
};
template<> struct OpSum<__mt_fp8_e5m2> {
  using EltType = __mt_fp8_e5m2;
  MCCL_DEVICE_INLINE EltType operator()(const EltType& a, const EltType& b) const {
    return EltType(float(a) + float(b));
  }
};
#endif

template<typename RedOp, typename AccEltType>
struct AccRedOp { using Type = RedOp; };

template<template<typename> typename Red, typename T, typename AccEltType>
struct AccRedOp<Red<T>, AccEltType> { using Type = Red<AccEltType>; };

template<typename Coop>
struct CoopStride { static constexpr int value = 0; };

#if MCCL_CHECK_MUSACC
template<>
struct CoopStride<mcclCoopThread> { static constexpr int value = 1; };

template<>
struct CoopStride<mcclCoopWarp> { static constexpr int value = 32; };

template<>
struct CoopStride<mcclCoopCta> { static constexpr int value = 32; };
#endif

} // namespace utility
} // namespace mccl

#endif // _MCCL_DEVICE_REDUCE_COPY__TYPES_H_
