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

#ifndef MCCL_DEVICE_SYMMETRIC_KERNEL_H_
#define MCCL_DEVICE_SYMMETRIC_KERNEL_H_

#include "sym_kernels.h"

template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_AllReduce_AGxLL_R(struct mcclSymkDevWorkArgs const* args);
template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_AllReduce_AGxLLMC_R(struct mcclSymkDevWorkArgs const* args);

template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_AllReduce_RSxLD_AGxST(struct mcclSymkDevWorkArgs const* args);
template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_AllReduce_RSxLDMC_AGxSTMC(struct mcclSymkDevWorkArgs const* args);

__device__ __forceinline__ void mcclSymkRun_AllGather_LL(struct mcclSymkDevWorkArgs const* args);
__device__ __forceinline__ void mcclSymkRun_AllGather_LLMC(struct mcclSymkDevWorkArgs const* args);
__device__ __forceinline__ void mcclSymkRun_AllGather_ST(struct mcclSymkDevWorkArgs const* args);
__device__ __forceinline__ void mcclSymkRun_AllGather_STMC(struct mcclSymkDevWorkArgs const* args);
__device__ __forceinline__ void mcclSymkRun_AllGather_RailRing_LsaSTMC(struct mcclSymkDevWorkArgs const* args);

template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_ReduceScatter_LL(struct mcclSymkDevWorkArgs const* args);
template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_ReduceScatter_LD(struct mcclSymkDevWorkArgs const* args);
template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_ReduceScatter_LDMC(struct mcclSymkDevWorkArgs const* args);
template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_ReduceScatter_RailA2A_LsaLD(struct mcclSymkDevWorkArgs const* args);
template<template<typename> typename Red, typename T>
__device__ __forceinline__ void mcclSymkRun_ReduceScatter_RailA2A_LsaLDMC(struct mcclSymkDevWorkArgs const* args);
#endif
