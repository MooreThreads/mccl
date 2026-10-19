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

#ifndef _MCCL_DEVICE_PTR_H_
#define _MCCL_DEVICE_PTR_H_
#include "core.h"
#include <stdint.h>

#if __cplusplus
template<typename T>
struct mcclSymPtr {
  using ElementType = T;
  mcclWindow_t window;
  size_t offset;

  MCCL_HOST_DEVICE_INLINE constexpr mcclSymPtr(mcclWindow_t window=nullptr, size_t offset=0);

  template<typename U>
  MCCL_HOST_DEVICE_INLINE operator mcclSymPtr<U>() const;

  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator+=(int d);
  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator+=(unsigned int d);
  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator+=(long d);
  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator+=(unsigned long d);
  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator+=(long long d);
  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator+=(unsigned long long d);

  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator-=(int d);
  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator-=(unsigned int d);
  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator-=(long d);
  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator-=(unsigned long d);
  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator-=(long long d);
  MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& operator-=(unsigned long long d);

  #ifdef __MUSACC__
  MCCL_DEVICE_INLINE T* localPtr() const;
  MCCL_DEVICE_INLINE T* lsaPtr(int peer) const;
  MCCL_DEVICE_INLINE T* peerPtr(int peer) const;
  MCCL_DEVICE_INLINE T* peerPtr(mcclTeam team, int peer) const;
  MCCL_DEVICE_INLINE T* multimemPtr(mcclMultimemHandle mmHandle) const;
  MCCL_DEVICE_INLINE T* lsaMultimemPtr(mcclDevComm const&) const;
  #endif
};

template<typename T, typename Int>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T> operator+(mcclSymPtr<T> p, Int d);
template<typename T, typename Int>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T> operator-(mcclSymPtr<T> p, Int d);
template<typename T>
MCCL_HOST_DEVICE_INLINE ptrdiff_t operator-(mcclSymPtr<T> a, mcclSymPtr<T> b);

template<typename T, typename Int>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T> operator==(mcclSymPtr<T> a, mcclSymPtr<T> b);
template<typename T, typename Int>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T> operator!=(mcclSymPtr<T> a, mcclSymPtr<T> b);
#endif

#endif
