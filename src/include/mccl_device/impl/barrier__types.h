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
template <typename Coop>
struct mcclBarrierSession_internal {
  Coop coop;
  mccl::utility::Optional<mcclGin> gin;
  mccl::utility::Optional<mcclLsaBarrierSession<Coop>> innerLsaBar;
  mccl::utility::Optional<mcclGinBarrierSession<Coop>> outerRailGinBar;
  mccl::utility::Optional<mcclGinBarrierSession<Coop>> outerDenseGinBar;

  template <typename GinInit, typename InnerInit, typename OuterInit, typename OuterWorldInit>
  MCCL_DEVICE_INLINE mcclBarrierSession_internal(Coop coop, GinInit ginInit, InnerInit innerInit, OuterInit outerInit,
                                                 OuterWorldInit outerDenseInit)
    : coop(coop), gin{ginInit}, innerLsaBar{innerInit}, outerRailGinBar{outerInit}, outerDenseGinBar{outerDenseInit} {}
};
#endif

#endif // _MCCL_DEVICE_BARRIER__TYPES_H_
