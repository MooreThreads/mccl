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

#ifndef _MCCL_DEVICE_BARRIER__TYPES_H_
#define _MCCL_DEVICE_BARRIER__TYPES_H_
#include "../barrier.h"
#include "../utility.h"

#ifdef __MUSACC__
template<typename Coop>
struct mcclBarrierSession_internal {
  Coop coop;
  mccl::utility::Optional<mcclGin> gin;
  mccl::utility::Optional<mcclLsaBarrierSession<Coop>> innerLsaBar;
  mccl::utility::Optional<mcclGinBarrierSession<Coop>> outerGinBar;

  template<typename GinInit, typename InnerInit, typename OuterInit>
  MCCL_DEVICE_INLINE mcclBarrierSession_internal(
      Coop coop, GinInit ginInit, InnerInit innerInit, OuterInit outerInit
    ):
    coop(coop), gin{ginInit}, innerLsaBar{innerInit}, outerGinBar{outerInit} {
  }
};
#endif

#endif // _MCCL_DEVICE_BARRIER__TYPES_H_
