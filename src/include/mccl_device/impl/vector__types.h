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

#ifndef _MCCL_DEVICE_VECTOR__TYPES_H_
#define _MCCL_DEVICE_VECTOR__TYPES_H_

#include "../utility.h"
#include <stdint.h>

namespace mccl {
namespace utility {

template<typename T, int N>
struct EltPack {
  using EltType = T;
  static constexpr int Count = N;
  T data[N];

  MCCL_HOST_DEVICE_INLINE T* elts() { return data; }
  MCCL_HOST_DEVICE_INLINE const T* elts() const { return data; }
  MCCL_HOST_DEVICE_INLINE char* bytes() { return reinterpret_cast<char*>(data); }
  MCCL_HOST_DEVICE_INLINE const char* bytes() const { return reinterpret_cast<const char*>(data); }
};

template<typename T>
struct EltPack<T, 0> {
  using EltType = T;
  static constexpr int Count = 0;

  MCCL_HOST_DEVICE_INLINE T* elts() { return nullptr; }
  MCCL_HOST_DEVICE_INLINE const T* elts() const { return nullptr; }
  MCCL_HOST_DEVICE_INLINE char* bytes() { return nullptr; }
  MCCL_HOST_DEVICE_INLINE const char* bytes() const { return nullptr; }
};

template<typename T, int Bytes>
using EltPackForBytes = EltPack<T, Bytes / static_cast<int>(sizeof(T))>;

} // namespace utility
} // namespace mccl

#endif // _MCCL_DEVICE_VECTOR__TYPES_H_
