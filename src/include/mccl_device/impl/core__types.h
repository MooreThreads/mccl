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

#ifndef _MCCL_DEVICE_CORE__TYPES_H_
#define _MCCL_DEVICE_CORE__TYPES_H_
#include "../core.h"
#include "mccl_device/gin/gin_device_host_common.h"

struct mcclSegmentWindow {
  mcclGinWindow_t ginWins[MCCL_GIN_MAX_CONNECTIONS];
  size_t segmentSize;
  MUmemLocationType memType;
};

// mccl.h has: typedef mcclWindow_vidmem* mcclWindow_t;
struct mcclWindow_vidmem {
  void* winHost;
  char* lsaFlatBase; // pointer to first byte for rank 0 of lsa team
  int lsaRank;
  int worldRank;
  uint32_t stride4G;
  uint32_t mcOffset4K;
  uint32_t ginOffset4K;
  mcclGinWindow_t ginWins[MCCL_GIN_MAX_CONNECTIONS];
  struct mcclSegmentWindow* ginMultiSegmentWins;
  int numSegments;
  int winFlags;
  char* localBase; // original local VA; not an LSA mapping (GIN_ONLY included)
};

// Resource-buffer addressing subset, matching NCCL 2.32.3.
typedef struct mcclResourceWindow_vidmem {
  char* lsaFlatBase;
  uint32_t stride4G;
  uint32_t mcOffset4K;
} mcclResourceWindow_vidmem_t;

#ifndef MCCL_MULTIMEM_HANDLE_DEFINED
#define MCCL_MULTIMEM_HANDLE_DEFINED 1
struct mcclMultimemHandle {
  void* mcBasePtr;
};
#endif

#endif
