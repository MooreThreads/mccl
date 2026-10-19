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

#ifndef _MCCL_DEVICE_REDUCE_COPY__FUNCS_H_
#define _MCCL_DEVICE_REDUCE_COPY__FUNCS_H_

#include "../reduce_copy.h"

#if MCCL_CHECK_MUSACC
#include "reduce_copy__impl.h"

// SERIES 1.x - Generic ReduceCopy with RedOp (LSA sources only)
template <typename T, typename Coop, typename SrcLambda, typename DstLambda,
          typename RedOp, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceLsaCopy(
    Coop coop, SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst,
    RedOp const& redOp, IntCount count) {
  mccl::utility::reduceCopy<T, RedOp, Coop, false, false, SrcLambda, DstLambda, IntCount, UNROLL>(
      coop, srcLambda, nSrc, dstLambda, nDst, redOp, count);
}

template <typename T, typename Coop, typename SrcLambda, typename DstLambda,
          typename RedOp, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceMultimemCopy(
    Coop coop, SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst,
    RedOp const& redOp, IntCount count) {
  mccl::utility::reduceCopy<T, RedOp, Coop, false, true, SrcLambda, DstLambda, IntCount, UNROLL>(
      coop, srcLambda, nSrc, dstLambda, nDst, redOp, count);
}

// SERIES 2.x - Sum-Specific ReduceCopy
template <typename T, typename Coop, typename SrcLambda, typename DstLambda,
          typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSumLsaCopy(
    Coop coop, SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst, IntCount count) {
  mcclLsaReduceLsaCopy<T, Coop, SrcLambda, DstLambda, mccl::utility::OpSum<T>, IntCount, UNROLL>(
      coop, srcLambda, nSrc, dstLambda, nDst, mccl::utility::OpSum<T>{}, count);
}

template <typename T, typename Coop, typename SrcLambda, typename DstLambda,
          typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSumMultimemCopy(
    Coop coop, SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst, IntCount count) {
  mcclLsaReduceMultimemCopy<T, Coop, SrcLambda, DstLambda, mccl::utility::OpSum<T>, IntCount, UNROLL>(
      coop, srcLambda, nSrc, dstLambda, nDst, mccl::utility::OpSum<T>{}, count);
}

template <typename T, typename Coop, typename SrcLambda, typename DstLambda,
          typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumLsaCopy(
    Coop coop, SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst, IntCount count) {
  mccl::utility::reduceCopy<T, mccl::utility::OpSum<T>, Coop, true, false, SrcLambda, DstLambda, IntCount, UNROLL>(
      coop, srcLambda, nSrc, dstLambda, nDst, mccl::utility::OpSum<T>{}, count);
}

template <typename T, typename Coop, typename SrcLambda, typename DstLambda,
          typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumMultimemCopy(
    Coop coop, SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst, IntCount count) {
  mccl::utility::reduceCopy<T, mccl::utility::OpSum<T>, Coop, true, true, SrcLambda, DstLambda, IntCount, UNROLL>(
      coop, srcLambda, nSrc, dstLambda, nDst, mccl::utility::OpSum<T>{}, count);
}

// SERIES 3.x - ReduceSum (N->1)
template<typename T, typename Coop, typename SrcLambda, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSum(Coop coop, SrcLambda srcLambda, int nSrc, T* dstPtr, IntCount count) {
  auto dstLambda = [=] __device__ (int) -> T* { return dstPtr; };
  mcclLsaReduceSumLsaCopy<T, Coop, SrcLambda, decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, nSrc, dstLambda, 1, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSum(Coop coop, mcclSymPtr<T> src, T* dstPtr, IntCount count, mcclTeam team) {
  auto srcLambda = [=] __device__ (int i) -> T* { return src.peerPtr(team, i); };
  mcclLsaReduceSum<T, Coop, decltype(srcLambda), IntCount, UNROLL>(coop, srcLambda, team.nRanks, dstPtr, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSum(Coop coop, mcclSymPtr<T> src, T* dstPtr, IntCount count, mcclDevComm_t devComm) {
  mcclLsaReduceSum<T, Coop, IntCount, UNROLL>(coop, src, dstPtr, count, mcclTeamLsa(devComm));
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSum(Coop coop, mcclWindow_t window, size_t offset, T* dstPtr, IntCount count, mcclTeam team) {
  mcclLsaReduceSum<T, Coop, IntCount, UNROLL>(coop, mcclSymPtr<T>{window, offset}, dstPtr, count, team);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSum(Coop coop, mcclWindow_t window, size_t offset, T* dstPtr, IntCount count, mcclDevComm_t devComm) {
  mcclLsaReduceSum<T, Coop, IntCount, UNROLL>(coop, mcclSymPtr<T>{window, offset}, dstPtr, count, devComm);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemReduceSum(Coop coop, mcclSymPtr<T> src, T* dstPtr, IntCount count, mcclMultimemHandle mmHandle) {
  auto srcLambda = [=] __device__ (int) -> T* { return src.multimemPtr(mmHandle); };
  auto dstLambda = [=] __device__ (int) -> T* { return dstPtr; };
  mcclMultimemReduceSumLsaCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, 1, dstLambda, 1, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemReduceSum(Coop coop, T* mcSrcPtr, T* dstPtr, IntCount count) {
  auto srcLambda = [=] __device__ (int) -> T* { return mcSrcPtr; };
  auto dstLambda = [=] __device__ (int) -> T* { return dstPtr; };
  mcclMultimemReduceSumLsaCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, 1, dstLambda, 1, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemReduceSum(Coop coop, mcclWindow_t window, size_t offset, T* dstPtr, IntCount count, mcclMultimemHandle mmHandle) {
  mcclMultimemReduceSum<T, Coop, IntCount, UNROLL>(coop, mcclSymPtr<T>{window, offset}, dstPtr, count, mmHandle);
}

template<typename T, typename Coop, typename SrcLambda, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLocalReduceSum(Coop coop, SrcLambda srcLambda, int nSrc, T* dstPtr, IntCount count) {
  mcclLsaReduceSum<T, Coop, SrcLambda, IntCount, UNROLL>(coop, srcLambda, nSrc, dstPtr, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLocalReduceSum(Coop coop, int nSrc, T* basePtr, size_t displ, T* dstPtr, IntCount count) {
  auto srcLambda = [=] __device__ (int i) -> T* { return basePtr + i * displ; };
  mcclLocalReduceSum<T, Coop, decltype(srcLambda), IntCount, UNROLL>(coop, srcLambda, nSrc, dstPtr, count);
}

// SERIES 4.x - Copy/Broadcast (1->N)
template<typename T, typename Coop, typename DstLambda, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaCopy(Coop coop, T* srcPtr, DstLambda dstLambda, int nDst, IntCount count) {
  auto srcLambda = [=] __device__ (int) -> T* { return srcPtr; };
  mcclLsaReduceSumLsaCopy<T, Coop, decltype(srcLambda), DstLambda, IntCount, UNROLL>(
      coop, srcLambda, 1, dstLambda, nDst, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaCopy(Coop coop, T* srcPtr, mcclSymPtr<T> dst, IntCount count, mcclTeam team) {
  auto dstLambda = [=] __device__ (int i) -> T* { return dst.peerPtr(team, i); };
  mcclLsaCopy<T, Coop, decltype(dstLambda), IntCount, UNROLL>(coop, srcPtr, dstLambda, team.nRanks, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaCopy(Coop coop, T* srcPtr, mcclSymPtr<T> dst, IntCount count, mcclDevComm_t devComm) {
  mcclLsaCopy<T, Coop, IntCount, UNROLL>(coop, srcPtr, dst, count, mcclTeamLsa(devComm));
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaCopy(Coop coop, T* srcPtr, mcclWindow_t window, size_t offset, IntCount count, mcclTeam team) {
  mcclLsaCopy<T, Coop, IntCount, UNROLL>(coop, srcPtr, mcclSymPtr<T>{window, offset}, count, team);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaCopy(Coop coop, T* srcPtr, mcclWindow_t window, size_t offset, IntCount count, mcclDevComm_t devComm) {
  mcclLsaCopy<T, Coop, IntCount, UNROLL>(coop, srcPtr, mcclSymPtr<T>{window, offset}, count, devComm);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemCopy(Coop coop, T* srcPtr, mcclSymPtr<T> dst, IntCount count, mcclMultimemHandle mmHandle) {
  auto dstLambda = [=] __device__ (int) -> T* { return dst.multimemPtr(mmHandle); };
  mcclLsaCopy<T, Coop, decltype(dstLambda), IntCount, UNROLL>(coop, srcPtr, dstLambda, 1, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemCopy(Coop coop, T* srcPtr, T* mcDstPtr, IntCount count) {
  auto dstLambda = [=] __device__ (int) -> T* { return mcDstPtr; };
  mcclLsaCopy<T, Coop, decltype(dstLambda), IntCount, UNROLL>(coop, srcPtr, dstLambda, 1, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemCopy(Coop coop, T* srcPtr, mcclWindow_t window, size_t offset, IntCount count, mcclMultimemHandle mmHandle) {
  mcclMultimemCopy<T, Coop, IntCount, UNROLL>(coop, srcPtr, mcclSymPtr<T>{window, offset}, count, mmHandle);
}

template<typename T, typename Coop, typename DstLambda, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLocalCopy(Coop coop, T* srcPtr, DstLambda dstLambda, int nDst, IntCount count) {
  mcclLsaCopy<T, Coop, DstLambda, IntCount, UNROLL>(coop, srcPtr, dstLambda, nDst, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLocalCopy(Coop coop, T* srcPtr, int nDst, T* basePtr, size_t displ, IntCount count) {
  auto dstLambda = [=] __device__ (int i) -> T* { return basePtr + i * displ; };
  mcclLocalCopy<T, Coop, decltype(dstLambda), IntCount, UNROLL>(coop, srcPtr, dstLambda, nDst, count);
}

// SERIES 5.x - ReduceSumCopy (N->M)
template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSumCopy(Coop coop, mcclSymPtr<T> src, mcclSymPtr<T> dst, IntCount count, mcclTeam team) {
  auto srcLambda = [=] __device__ (int i) -> T* { return src.peerPtr(team, i); };
  auto dstLambda = [=] __device__ (int i) -> T* { return dst.peerPtr(team, i); };
  mcclLsaReduceSumLsaCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, team.nRanks, dstLambda, team.nRanks, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSumCopy(Coop coop, mcclSymPtr<T> src, mcclSymPtr<T> dst, IntCount count, mcclDevComm_t devComm) {
  mcclLsaReduceSumCopy<T, Coop, IntCount, UNROLL>(coop, src, dst, count, mcclTeamLsa(devComm));
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSumCopy(Coop coop, mcclWindow_t srcWindow, size_t srcOffset, mcclWindow_t dstWindow, size_t dstOffset, IntCount count, mcclTeam team) {
  mcclLsaReduceSumCopy<T, Coop, IntCount, UNROLL>(coop, mcclSymPtr<T>{srcWindow, srcOffset}, mcclSymPtr<T>{dstWindow, dstOffset}, count, team);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSumCopy(Coop coop, mcclWindow_t srcWindow, size_t srcOffset, mcclWindow_t dstWindow, size_t dstOffset, IntCount count, mcclDevComm_t devComm) {
  mcclLsaReduceSumCopy<T, Coop, IntCount, UNROLL>(coop, mcclSymPtr<T>{srcWindow, srcOffset}, mcclSymPtr<T>{dstWindow, dstOffset}, count, devComm);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSumCopy(Coop coop, mcclSymPtr<T> src, mcclTeam srcTeam, mcclSymPtr<T> dst, mcclTeam dstTeam, IntCount count) {
  auto srcLambda = [=] __device__ (int i) -> T* { return src.peerPtr(srcTeam, i); };
  auto dstLambda = [=] __device__ (int i) -> T* { return dst.peerPtr(dstTeam, i); };
  mcclLsaReduceSumLsaCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, srcTeam.nRanks, dstLambda, dstTeam.nRanks, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumCopy(Coop coop, mcclSymPtr<T> src, mcclMultimemHandle srcHandle, mcclSymPtr<T> dst, mcclMultimemHandle dstHandle, IntCount count) {
  auto srcLambda = [=] __device__ (int) -> T* { return src.multimemPtr(srcHandle); };
  auto dstLambda = [=] __device__ (int) -> T* { return dst.multimemPtr(dstHandle); };
  mcclMultimemReduceSumMultimemCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, 1, dstLambda, 1, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumCopy(Coop coop, T* mcSrcPtr, T* mcDstPtr, IntCount count) {
  auto srcLambda = [=] __device__ (int) -> T* { return mcSrcPtr; };
  auto dstLambda = [=] __device__ (int) -> T* { return mcDstPtr; };
  mcclMultimemReduceSumMultimemCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, 1, dstLambda, 1, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumCopy(Coop coop, mcclWindow_t srcWindow, size_t srcOffset, mcclMultimemHandle srcHandle, mcclWindow_t dstWindow, size_t dstOffset, mcclMultimemHandle dstHandle, IntCount count) {
  mcclMultimemReduceSumCopy<T, Coop, IntCount, UNROLL>(
      coop, mcclSymPtr<T>{srcWindow, srcOffset}, srcHandle, mcclSymPtr<T>{dstWindow, dstOffset}, dstHandle, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSumMultimemCopy(Coop coop, mcclSymPtr<T> src, mcclTeam srcTeam, mcclSymPtr<T> dst, mcclMultimemHandle dstHandle, IntCount count) {
  auto srcLambda = [=] __device__ (int i) -> T* { return src.peerPtr(srcTeam, i); };
  auto dstLambda = [=] __device__ (int) -> T* { return dst.multimemPtr(dstHandle); };
  mcclLsaReduceSumMultimemCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, srcTeam.nRanks, dstLambda, 1, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLsaReduceSumMultimemCopy(Coop coop, mcclSymPtr<T> src, mcclTeam srcTeam, T* mcDstPtr, IntCount count) {
  auto srcLambda = [=] __device__ (int i) -> T* { return src.peerPtr(srcTeam, i); };
  auto dstLambda = [=] __device__ (int) -> T* { return mcDstPtr; };
  mcclLsaReduceSumMultimemCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, srcTeam.nRanks, dstLambda, 1, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumLsaCopy(Coop coop, mcclSymPtr<T> src, mcclMultimemHandle srcHandle, mcclSymPtr<T> dst, mcclTeam dstTeam, IntCount count) {
  auto srcLambda = [=] __device__ (int) -> T* { return src.multimemPtr(srcHandle); };
  auto dstLambda = [=] __device__ (int i) -> T* { return dst.peerPtr(dstTeam, i); };
  mcclMultimemReduceSumLsaCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, 1, dstLambda, dstTeam.nRanks, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclMultimemReduceSumLsaCopy(Coop coop, T* mcSrcPtr, mcclSymPtr<T> dst, mcclTeam dstTeam, IntCount count) {
  auto srcLambda = [=] __device__ (int) -> T* { return mcSrcPtr; };
  auto dstLambda = [=] __device__ (int i) -> T* { return dst.peerPtr(dstTeam, i); };
  mcclMultimemReduceSumLsaCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, 1, dstLambda, dstTeam.nRanks, count);
}

template<typename T, typename Coop, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void mcclLocalReduceSumCopy(Coop coop, int nSrc, T* srcBasePtr, size_t srcDispl, int nDst, T* dstBasePtr, size_t dstDispl, IntCount count) {
  auto srcLambda = [=] __device__ (int i) -> T* { return srcBasePtr + i * srcDispl; };
  auto dstLambda = [=] __device__ (int i) -> T* { return dstBasePtr + i * dstDispl; };
  mcclLsaReduceSumLsaCopy<T, Coop, decltype(srcLambda), decltype(dstLambda), IntCount, UNROLL>(
      coop, srcLambda, nSrc, dstLambda, nDst, count);
}

#endif // MCCL_CHECK_MUSACC
#endif // _MCCL_DEVICE_REDUCE_COPY__FUNCS_H_
