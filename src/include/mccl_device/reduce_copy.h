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

#ifndef _MCCL_DEVICE_REDUCE_COPY_H_
#define _MCCL_DEVICE_REDUCE_COPY_H_
#include "core.h"
#include "impl/reduce_copy__types.h"

// Forward declarations for public API functions. Implementations are provided
// by impl/reduce_copy__funcs.h when the reduce/copy device path is enabled.

#if MCCL_CHECK_MUSACC
// SERIES 1.x - Generic ReduceCopy with RedOp (LSA sources only)
template<typename T, typename Coop, typename SrcLambda, typename DstLambda,
         typename RedOp, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceLsaCopy(Coop, SrcLambda, int, DstLambda, int, RedOp const&, IntCount);

template<typename T, typename Coop, typename SrcLambda, typename DstLambda,
         typename RedOp, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceMultimemCopy(Coop, SrcLambda, int, DstLambda, int, RedOp const&, IntCount);

// SERIES 2.x - Sum-Specific ReduceCopy (lambda-based foundation)
template<typename T, typename Coop, typename SrcLambda, typename DstLambda,
         typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSumLsaCopy(Coop, SrcLambda, int, DstLambda, int, IntCount);

template<typename T, typename Coop, typename SrcLambda, typename DstLambda,
         typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSumMultimemCopy(Coop, SrcLambda, int, DstLambda, int, IntCount);

template<typename T, typename Coop, typename SrcLambda, typename DstLambda,
         typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumLsaCopy(Coop, SrcLambda, int, DstLambda, int, IntCount);

template<typename T, typename Coop, typename SrcLambda, typename DstLambda,
         typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumMultimemCopy(Coop, SrcLambda, int, DstLambda, int, IntCount);

// SERIES 3.x - ReduceSum (N->1)
template<typename T, typename Coop, typename SrcLambda, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSum(Coop, SrcLambda, int, T*, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSum(Coop, mcclSymPtr<T>, T*, IntCount, mcclTeam);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSum(Coop, mcclSymPtr<T>, T*, IntCount, mcclDevComm_t);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSum(Coop, mcclWindow_t, size_t, T*, IntCount, mcclTeam);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSum(Coop, mcclWindow_t, size_t, T*, IntCount, mcclDevComm_t);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemReduceSum(Coop, mcclSymPtr<T>, T*, IntCount, mcclMultimemHandle);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemReduceSum(Coop, T*, T*, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemReduceSum(Coop, mcclWindow_t, size_t, T*, IntCount, mcclMultimemHandle);

template<typename T, typename Coop, typename SrcLambda, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLocalReduceSum(Coop, SrcLambda, int, T*, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLocalReduceSum(Coop, int, T*, size_t, T*, IntCount);

// SERIES 4.x - Copy/Broadcast (1->N)
template<typename T, typename Coop, typename DstLambda, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaCopy(Coop, T*, DstLambda, int, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaCopy(Coop, T*, mcclSymPtr<T>, IntCount, mcclTeam);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaCopy(Coop, T*, mcclSymPtr<T>, IntCount, mcclDevComm_t);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaCopy(Coop, T*, mcclWindow_t, size_t, IntCount, mcclTeam);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaCopy(Coop, T*, mcclWindow_t, size_t, IntCount, mcclDevComm_t);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemCopy(Coop, T*, mcclSymPtr<T>, IntCount, mcclMultimemHandle);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemCopy(Coop, T*, T*, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemCopy(Coop, T*, mcclWindow_t, size_t, IntCount, mcclMultimemHandle);

template<typename T, typename Coop, typename DstLambda, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLocalCopy(Coop, T*, DstLambda, int, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLocalCopy(Coop, T*, int, T*, size_t, IntCount);

// SERIES 5.x - ReduceSumCopy (N->M)
template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSumCopy(Coop, mcclSymPtr<T>, mcclSymPtr<T>, IntCount, mcclTeam);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSumCopy(Coop, mcclSymPtr<T>, mcclSymPtr<T>, IntCount, mcclDevComm_t);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSumCopy(Coop, mcclWindow_t, size_t, mcclWindow_t, size_t, IntCount, mcclTeam);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSumCopy(Coop, mcclWindow_t, size_t, mcclWindow_t, size_t, IntCount, mcclDevComm_t);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSumCopy(Coop, mcclSymPtr<T>, mcclTeam, mcclSymPtr<T>, mcclTeam, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumCopy(Coop, mcclSymPtr<T>, mcclMultimemHandle, mcclSymPtr<T>, mcclMultimemHandle, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumCopy(Coop, T*, T*, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumCopy(Coop, mcclWindow_t, size_t, mcclMultimemHandle, mcclWindow_t, size_t, mcclMultimemHandle, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSumMultimemCopy(Coop, mcclSymPtr<T>, mcclTeam, mcclSymPtr<T>, mcclMultimemHandle, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLsaReduceSumMultimemCopy(Coop, mcclSymPtr<T>, mcclTeam, T*, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumLsaCopy(Coop, mcclSymPtr<T>, mcclMultimemHandle, mcclSymPtr<T>, mcclTeam, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumLsaCopy(Coop, T*, mcclSymPtr<T>, mcclTeam, IntCount);

template<typename T, typename Coop, typename IntCount, int UNROLL=4*16/sizeof(T)>
MCCL_DEVICE_INLINE void mcclLocalReduceSumCopy(Coop, int, T*, size_t, int, T*, size_t, IntCount);

#endif // MCCL_CHECK_MUSACC

#endif // _MCCL_DEVICE_REDUCE_COPY_H_
