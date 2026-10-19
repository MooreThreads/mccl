/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "alloc.h"
#include "collectives.h"
#include "common_kernel.h"
#include "common.h"
#include <musa_runtime.h>

DEFINE_mcclOneRankReduce(int8_t);
DEFINE_mcclOneRankReduce(uint8_t);
DEFINE_mcclOneRankReduce(int32_t);
DEFINE_mcclOneRankReduce(uint32_t);
DEFINE_mcclOneRankReduce(int64_t);
DEFINE_mcclOneRankReduce(uint64_t);
#if defined(__mt_fp8_TYPES_EXIST__) && __MUSA_ARCH__ >= 310
  DEFINE_mcclOneRankReduce(__mt_fp8_e4m3);
  DEFINE_mcclOneRankReduce(__mt_fp8_e5m2);
#endif
DEFINE_mcclOneRankReduce(half);
#if defined(__MUSA_BF16_TYPES_EXIST__)
  DEFINE_mcclOneRankReduce(__mt_bfloat16);
#endif
DEFINE_mcclOneRankReduce(float);
DEFINE_mcclOneRankReduce(double);

static void const* oneRankReduceKernel(mcclDataType_t eltType) {
  switch (eltType) {
  case mcclInt8: return (void const*)&oneRankReduce_int8_t;
  case mcclUint8: return (void const*)&oneRankReduce_uint8_t;
  case mcclInt32: return (void const*)&oneRankReduce_int32_t;
  case mcclUint32: return (void const*)&oneRankReduce_uint32_t;
  case mcclInt64: return (void const*)&oneRankReduce_int64_t;
  case mcclUint64: return (void const*)&oneRankReduce_uint64_t;
  case mcclFloat16: return (void const*)&oneRankReduce_half;
#if defined(__MUSA_BF16_TYPES_EXIST__)
  case mcclBfloat16: return (void const*)&oneRankReduce___mt_bfloat16;
#endif
#if defined(__mt_fp8_TYPES_EXIST__) && __MUSA_ARCH__ >= 310
  case mcclFloat8e4m3: return (void const*)&oneRankReduce___mt_fp8_e4m3;
  case mcclFloat8e5m2: return (void const*)&oneRankReduce___mt_fp8_e5m2;
#endif
  case mcclFloat32: return (void const*)&oneRankReduce_float;
  case mcclFloat64: return (void const*)&oneRankReduce_double;
  default: return nullptr;
  }
}

mcclResult_t mcclLaunchOneRank(void* dst, void const* src, size_t nElts, struct mcclDevRedOpFull redOp, mcclDataType_t eltType, musaStream_t stream) {
  int eltSize = mcclTypeSize(eltType);
  if (eltSize < 0) {
    return mcclInvalidArgument;
  }
  const int redOpValue = static_cast<int>(redOp.op);
  if (redOpValue < 0 || redOpValue >= static_cast<int>(mcclNumDevRedOps)) {
    return mcclInvalidArgument;
  }
  if (nElts == 0) {
    return mcclSuccess;
  }

  if (redOp.op != mcclDevPreMulSum) {
    if (dst != src) {
      MCCLCHECK(mcclMusaMemcpyAsync((char*)dst, (char*)src,
                                    nElts*static_cast<size_t>(eltSize), stream));
    }
    return mcclSuccess;
  }

  void const* kernel = oneRankReduceKernel(eltType);
  if (kernel == nullptr) {
    return mcclInvalidArgument;
  }
  dim3 grid = {0, 1, 1};
  grid.x = std::min(
      32, (int)divUp(nElts*static_cast<size_t>(eltSize), 16<<10));
  dim3 block = {512, 1, 1};
  void* args[5] = {&dst, &src, &nElts, &redOp.scalarArg, &redOp.scalarArgIsPtr};
  MUSACHECK(musaLaunchKernel(kernel, grid, block, args, 0, stream));
  return mcclSuccess;
}
