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

#ifndef _MCCL_DEVICE_LL_A2A__TYPES_H_
#define _MCCL_DEVICE_LL_A2A__TYPES_H_
#include "../ll_a2a.h"
#include "core__types.h"

struct mcclLLA2AHandle {
  mcclDevResourceHandle_t bufHandle;
  uint32_t nSlots;
};

#ifdef __MUSACC__
template<typename Coop>
struct mcclLLA2ASession_internal {
  Coop coop;
  mcclDevComm const& comm;
  mcclTeam team;
  mcclLLA2AHandle handle;
  int block;
  int pitch;
  bool multimem;
  mcclMultimemHandle mmHandle;
  uint32_t epoch;
  uint32_t slotsOffset;

  MCCL_DEVICE_INLINE uint32_t calcSlotOffset() const {
    return block*(1 + 2*handle.nSlots) + 1 + (epoch & 1)*handle.nSlots;
  }
};
#endif

#endif // _MCCL_DEVICE_LL_A2A__TYPES_H_
