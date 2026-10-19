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

#ifndef _MCCL_DEVICE_COMM__TYPES_H_
#define _MCCL_DEVICE_COMM__TYPES_H_
#include "../comm.h"
#include "core__types.h"
#include "ll_a2a__types.h"
#include "lsa_barrier__types.h"
#include "gin_barrier__types.h"

struct mcclDevCommWindowTable;
#if __cplusplus
struct mcclDevCommWindowTable {
  struct Entry {
    uintptr_t base, size;
    mcclWindow_t window;
  } entries[32];
  struct mcclDevCommWindowTable* next;
};
#endif
typedef struct mcclDevCommWindowTable* mcclDevCommWindowTable_t;

struct mcclDevComm {
  // Internal MCCL structure versioning metadata. Do not modify.
  unsigned int magic;
  unsigned int version;

  int rank, nRanks;
  uint32_t nRanks_rcp32;
  int lsaRank, lsaSize;
  uint32_t lsaSize_rcp32;

  mcclDevCommWindowTable_t windowTable;

  mcclWindow_t resourceWindow;
  struct mcclResourceWindow_vidmem resourceWindow_inlined;

  mcclMultimemHandle_t lsaMultimem;
  mcclLsaBarrierHandle_t lsaBarrier;
  mcclGinBarrierHandle_t railGinBarrier;

  uint8_t ginConnectionCount;
  uint8_t ginNetDeviceTypes[MCCL_GIN_MAX_CONNECTIONS];
  void* ginHandles[MCCL_GIN_MAX_CONNECTIONS];
  int ginSignalCount;
  int ginCounterCount;
  uint64_t* ginSignalShadows;
  uint32_t ginContextCount;
  bool ginIsRailed; // Whether the GIN connections are railed.

  // FT related.
  uint32_t* abortFlag;

  mcclLsaBarrierHandle_t hybridLsaBarrier;
  mcclGinBarrierHandle_t hybridRailGinBarrier;

  mcclGinBarrierHandle_t worldGinBarrier;

  // Transitional MCCL fields used by the current runtime until
  // signal/counter allocation and GIN context setup move to the NCCL 2.30.4 model.
  uint8_t ginTypes[MCCL_GIN_MAX_CONTEXTS];
  uint32_t ginSignalBase;
  uint32_t ginCounterBase;
};

#endif // _MCCL_DEVICE_COMM__TYPES_H_
