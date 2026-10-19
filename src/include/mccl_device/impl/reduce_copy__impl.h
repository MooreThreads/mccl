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

#ifndef _MCCL_DEVICE_REDUCE_COPY__IMPL_H_
#define _MCCL_DEVICE_REDUCE_COPY__IMPL_H_

#include "multimem__funcs.h"

namespace mccl {
namespace utility {

template<typename T, typename RedOp, typename Coop, bool SrcMultimem, bool DstMultimem,
         typename SrcLambda, typename DstLambda, typename IntCount, int UNROLL>
MCCL_DEVICE_INLINE void reduceCopy(
    Coop coop,
    SrcLambda srcLambda, int nSrc,
    DstLambda dstLambda, int nDst,
    RedOp const& redOp,
    IntCount count) {
  (void)SrcMultimem;
  (void)DstMultimem;
  (void)UNROLL;
  const int rank = coop.thread_rank();
  const int stride = coop.size();

  for (IntCount idx = rank; idx < count; idx += stride) {
    T acc{};
    if (nSrc > 0) {
      acc = srcLambda(0)[idx];
      #pragma unroll 1
      for (int src = 1; src < nSrc; ++src) {
        acc = redOp(acc, srcLambda(src)[idx]);
      }
    }

    #pragma unroll 1
    for (int dst = 0; dst < nDst; ++dst) {
      dstLambda(dst)[idx] = acc;
    }
  }
}

} // namespace utility
} // namespace mccl

#endif // _MCCL_DEVICE_REDUCE_COPY__IMPL_H_
