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

mcclResult_t mcclLaunchOneRank(void* dst, void const* src, size_t nElts, struct mcclDevRedOpFull redOp, mcclDataType_t eltType, musaStream_t stream) {
  size_t eltSize = mcclTypeSize(eltType);
  if (redOp.op != mcclDevPreMulSum) {
    if (dst != src) {
      MCCLCHECK(mcclMusaMemcpyAsync((char*)dst, (char*)src, nElts*eltSize, stream));
    }
    return mcclSuccess;
  }

  void const* kernel = (void const*)&oneRankReduce_float;
  dim3 grid = {0, 1, 1};
  grid.x = std::min(32, (int)divUp(nElts*eltSize, 16<<10));
  dim3 block = {512, 1, 1};
  void* args[5] = {&dst, &src, &nElts, &redOp.scalarArg, &redOp.scalarArgIsPtr};
  MUSACHECK(musaLaunchKernel(kernel, grid, block, args, 0, stream));
  return mcclSuccess;
}
