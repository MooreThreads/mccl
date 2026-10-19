/*************************************************************************
 * Copyright (c) 2026, Moore Threads CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef MCCL_DEVICE_SYMMETRIC_DATA_OPS_CUH_
#define MCCL_DEVICE_SYMMETRIC_DATA_OPS_CUH_

#include "primitives.cuh"

struct mcclSymkSMemTag {};
struct mcclSymkGMemTag {};
struct mcclSymkGenMemTag {};

template<typename T>
static __device__ __forceinline__ T mcclSymkLoad(mcclSymkGenMemTag, T* p) { return *p; }
template<typename T>
static __device__ __forceinline__ T mcclSymkLoad(mcclSymkSMemTag, T* p) { return *p; }
template<typename T>
static __device__ __forceinline__ T mcclSymkLoad(mcclSymkGMemTag, T* p) { return *p; }

template<typename T>
static __device__ __forceinline__ void mcclSymkStore(mcclSymkGenMemTag, T* p, T v) { *p = v; }
template<typename T>
static __device__ __forceinline__ void mcclSymkStore(mcclSymkSMemTag, T* p, T v) { *p = v; }
template<typename T>
static __device__ __forceinline__ void mcclSymkStore(mcclSymkGMemTag, T* p, T v) { *p = v; }

#endif // MCCL_DEVICE_SYMMETRIC_DATA_OPS_CUH_
