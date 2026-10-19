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

#ifndef _MCCL_DEVICE_MEM_BARRIER__TYPES_H_
#define _MCCL_DEVICE_MEM_BARRIER__TYPES_H_
#include "../lsa_barrier.h"
#include "core__types.h"

struct mcclLsaBarrierHandle {
  mcclDevResourceHandle_t bufHandle;
  int nBarriers;
};

#ifdef __MUSACC__
template<typename Coop>
struct mcclLsaBarrierSession_internal {
  Coop coop;
  mcclDevComm const& comm;
  mcclTeam team;
  mcclLsaBarrierHandle handle;
  int index;
  bool multimem;
  mcclMultimemHandle mmHandle;
  uint32_t epoch;

  template <bool EnableTimeout>
  MCCL_DEVICE_INLINE mcclResult_t waitInternal(Coop, musa::memory_order, uint64_t timeoutCycles);

  MCCL_DEVICE_INLINE uint32_t* mcInbox(bool multimem) {
    uint32_t* state;
    if (multimem) { // multicast
      state = (uint32_t*)mcclGetResourceBufferMultimemPointer(comm, handle.bufHandle, mmHandle);
    } else { // unicast
      state = (uint32_t*)mcclGetResourceBufferLocalPointer(comm, handle.bufHandle);
    }
    return state + 2*handle.nBarriers + index;
  }

  MCCL_DEVICE_INLINE uint32_t* ucInbox(int owner, int peer) {
    uint32_t* state = (uint32_t*)mcclGetResourceBufferPeerPointer(comm, handle.bufHandle, team, owner);
    return state + 3*handle.nBarriers + index*team.nRanks + peer;
  }
};
#endif

#endif // _MCCL_DEVICE_MEM_BARRIER__TYPES_H_
