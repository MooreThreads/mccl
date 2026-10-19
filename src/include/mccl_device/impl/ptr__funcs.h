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

#ifndef _MCCL_DEVICE_PTR__FUNCS_H_
#define _MCCL_DEVICE_PTR__FUNCS_H_
#include "ptr__types.h"
#include "core__funcs.h"
#include "comm__types.h"

#if __cplusplus

template<typename T>
MCCL_HOST_DEVICE_INLINE constexpr mcclSymPtr<T>::mcclSymPtr(mcclWindow_t window, size_t offset):
  window(window), offset(offset) {
}

template<typename T>
template<typename U>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>::operator mcclSymPtr<U>() const {
  return {window, offset};
}

template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator+=(int d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) + d);
  return *this;
}
template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator+=(unsigned int d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) + d);
  return *this;
}

template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator+=(long d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) + d);
  return *this;
}
template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator+=(unsigned long d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) + d);
  return *this;
}

template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator+=(long long d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) + d);
  return *this;
}
template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator+=(unsigned long long d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) + d);
  return *this;
}

template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator-=(int d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) - d);
  return *this;
}
template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator-=(unsigned int d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) - d);
  return *this;
}

template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator-=(long d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) - d);
  return *this;
}
template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator-=(unsigned long d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) - d);
  return *this;
}

template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator-=(long long d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) - d);
  return *this;
}
template<typename T>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T>& mcclSymPtr<T>::operator-=(unsigned long long d) {
  offset = reinterpret_cast<size_t>(reinterpret_cast<T*>(offset) - d);
  return *this;
}

#ifdef __MUSACC__
template<typename T>
MCCL_DEVICE_INLINE T* mcclSymPtr<T>::localPtr() const {
  return (T*)mcclGetLocalPointer(window, offset);
}
#endif

#ifdef __MUSACC__
template<typename T>
MCCL_DEVICE_INLINE T* mcclSymPtr<T>::lsaPtr(int peer) const {
  return (T*)mcclGetLsaPointer(window, offset, peer);
}
#endif

#ifdef __MUSACC__
template<typename T>
MCCL_DEVICE_INLINE T* mcclSymPtr<T>::peerPtr(int peer) const {
  return (T*)mcclGetPeerPointer(window, offset, peer);
}
#endif

#ifdef __MUSACC__
template<typename T>
MCCL_DEVICE_INLINE T* mcclSymPtr<T>::peerPtr(mcclTeam team, int peer) const {
  return (T*)mcclGetPeerPointer(window, offset, team, peer);
}
#endif

#ifdef __MUSACC__
template<typename T>
MCCL_DEVICE_INLINE T* mcclSymPtr<T>::multimemPtr(mcclMultimemHandle mmHandle) const {
  return (T*)mcclGetMultimemPointer(window, offset, mmHandle);
}
#endif

#ifdef __MUSACC__
template<typename T>
MCCL_DEVICE_INLINE T* mcclSymPtr<T>::lsaMultimemPtr(mcclDevComm const& comm) const {
  return (T*)mcclGetLsaMultimemPointer(window, offset, comm);
}
#endif

template<typename T, typename Int>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T> operator+(mcclSymPtr<T> p, Int d) {
  return p += d;
}
template<typename T, typename Int>
MCCL_HOST_DEVICE_INLINE mcclSymPtr<T> operator-(mcclSymPtr<T> p, Int d) {
  return p -= d;
}
template<typename T>
MCCL_HOST_DEVICE_INLINE ptrdiff_t operator-(mcclSymPtr<T> a, mcclSymPtr<T> b) {
  return reinterpret_cast<T*>(a.offset) - reinterpret_cast<T*>(b.offset);
}

template<typename T>
MCCL_HOST_DEVICE_INLINE bool operator==(mcclSymPtr<T> a, mcclSymPtr<T> b) {
  return a.window == b.window && a.offset == b.offset;
}
template<typename T>
MCCL_HOST_DEVICE_INLINE bool operator!=(mcclSymPtr<T> a, mcclSymPtr<T> b) {
  return a.window != b.window || a.offset != b.offset;
}

#endif // __cplusplus
#endif // _MCCL_DEVICE_PTR__FUNCS_H_
