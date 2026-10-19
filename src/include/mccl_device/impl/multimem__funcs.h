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

#ifndef _MCCL_DEVICE_MULTIMEM__FUNCS_H_
#define _MCCL_DEVICE_MULTIMEM__FUNCS_H_

#include "vector__funcs.h"
#include "reduce_copy__types.h"

namespace mccl {
namespace utility {

MCCL_HOST_DEVICE_INLINE constexpr bool multimemReduceCopyNativeSupported() {
  return false;
}

template<typename Pack, bool UseMultimem, typename RedOp>
MCCL_DEVICE_INLINE Pack load(const Pack* addr) {
  (void)sizeof(RedOp);
  return loadVector(addr);
}

template<typename Pack, bool UseMultimem>
MCCL_DEVICE_INLINE void store(Pack* addr, Pack value) {
  storeVector(addr, value);
}

} // namespace utility
} // namespace mccl

#endif // _MCCL_DEVICE_MULTIMEM__FUNCS_H_
