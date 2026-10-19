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

#ifndef _MCCL_DEVICE_VECTOR__FUNCS_H_
#define _MCCL_DEVICE_VECTOR__FUNCS_H_

#include "vector__types.h"

namespace mccl {
namespace utility {

template<typename Pack>
MCCL_DEVICE_INLINE Pack loadVector(const Pack* addr) {
  return *addr;
}

template<typename Pack>
MCCL_DEVICE_INLINE void storeVector(Pack* addr, Pack value) {
  *addr = value;
}

template<typename Y, typename X, int N>
MCCL_DEVICE_INLINE EltPack<Y, N> castPack(EltPack<X, N> value) {
  EltPack<Y, N> out{};
  #pragma unroll
  for (int i = 0; i < N; ++i) out.elts()[i] = static_cast<Y>(value.elts()[i]);
  return out;
}

template<typename Y, typename X>
MCCL_DEVICE_INLINE EltPack<Y, 0> castPack(EltPack<X, 0>) {
  return EltPack<Y, 0>{};
}

template<typename RedOp, typename T, int N>
MCCL_DEVICE_INLINE EltPack<T, N> reducePack(RedOp const& redOp, EltPack<T, N> a, EltPack<T, N> b) {
  EltPack<T, N> out{};
  #pragma unroll
  for (int i = 0; i < N; ++i) out.elts()[i] = redOp(a.elts()[i], b.elts()[i]);
  return out;
}

template<typename RedOp, typename T>
MCCL_DEVICE_INLINE EltPack<T, 0> reducePack(RedOp const&, EltPack<T, 0>, EltPack<T, 0>) {
  return EltPack<T, 0>{};
}

} // namespace utility
} // namespace mccl

#endif // _MCCL_DEVICE_VECTOR__FUNCS_H_
