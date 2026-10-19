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
  // Internal MCCL structure versioning metadata.  Do not modify.
  unsigned int magic;
  unsigned int version;

  int rank, nRanks;
  uint32_t nRanks_rcp32;
  int lsaRank, lsaSize;
  uint32_t lsaSize_rcp32;

  mcclDevCommWindowTable_t windowTable;

  mcclWindow_t resourceWindow;
  mcclResourceWindow_vidmem_t resourceWindow_inlined;

  mcclGinBarrierHandle_t hybridDenseGinBarrier;

  mcclMultimemHandle_t lsaMultimem;
  mcclLsaBarrierHandle_t lsaBarrier;
  mcclGinBarrierHandle_t railGinBarrier;

  uint8_t ginConnectionCount;
  uint8_t backendIndex;
  uint8_t ginNetDeviceTypes[MCCL_GIN_MAX_CONNECTIONS];
  void* ginHandles[MCCL_GIN_MAX_CONNECTIONS];
  int ginSignalCount;
  int ginCounterCount;
  uint64_t* ginSignalShadows;
  uint32_t ginContextCount;
  int ginConnectionRank;
  int ginConnectionSize;
  int ginConnectionStride;
  int ginConnectionBase;
  int ginContextStride; // Stride according to world team, not according to connected ranks
  bool ginIsRailed;
  bool ginStrongLegacySignals;

  // FT related
  uint32_t* abortFlag;

  mcclLsaBarrierHandle_t hybridLsaBarrier;
  mcclGinBarrierHandle_t hybridRailGinBarrier;

  mcclGinBarrierHandle_t worldGinBarrier;
  uint32_t ginConnectionStride_rcp32;

  // CFT
  int cftRank, cftSize;
  int cftMultimemRank, cftMultimemSize;
  uint32_t cftMultimemSize_rcp32;
  mcclCftLeId ucLeId; // base UC LE ID, +cftSize for counted UC LE ID base
  mcclCftLeId mcLeId; // MC LE ID, +1 for counted MC LE ID
  mcclCftBarrierHandle_t cftBarrier;
  mcclCftBarrierHandle_t cftMultimemBarrier;

  // MCCL resource-pool offsets. The NCCL-compatible prefix ends above.
  uint32_t ginSignalBase, ginCounterBase;
};

#endif // _MCCL_DEVICE_COMM__TYPES_H_
