/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _MCCL_DEVICE_GIN_BARRIER__TYPES_H_
#define _MCCL_DEVICE_GIN_BARRIER__TYPES_H_
#include "../gin_barrier.h"
#include "core__types.h"
#include "gin__types.h"

struct mcclGinBarrierHandle {
  mcclGinSignal_t signal0;
  mcclDevResourceHandle_t unused;
};

#ifdef __MUSACC__
template <typename Coop, typename Gin>
struct mcclGinBarrierSession_internal {
  Coop coop;
  Gin net;
  mcclTeam team;
  mcclGinBarrierHandle handle;
  int index;
  mcclGinSignal_t signal;
  // True when the fence covers every GIN context on the comm.
  bool fenceAllContexts;

  template <bool EnableTimeout>
  MCCL_DEVICE_INLINE mcclResult_t syncInternal(Coop, musa::memory_order ord, mcclGinFenceLevel fence,
                                               uint64_t timeoutCycles);
};
#endif

#endif // _MCCL_DEVICE_GIN_BARRIER__TYPES_H_
