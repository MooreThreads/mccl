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

#ifndef _MCCL_DEVICE_GIN_BARRIER__TYPES_H_
#define _MCCL_DEVICE_GIN_BARRIER__TYPES_H_
#include "../gin_barrier.h"
#include "core__types.h"
#include "gin__types.h"

struct mcclGinBarrierHandle {
  mcclGinSignal_t signal0;
  mcclDevResourceHandle_t bufHandle;
};

#ifdef __MUSACC__
template<typename Coop>
struct mcclGinBarrierSession_internal {
  Coop coop;
  mcclGin net;
  mcclTeam team;
  mcclGinBarrierHandle handle;
  int index;
  uint32_t epoch;
  mcclGinSignal_t signal;
};
#endif

#endif // _MCCL_DEVICE_GIN_BARRIER__TYPES_H_
