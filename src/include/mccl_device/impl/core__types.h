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

#ifndef MCCL_GIN_MAX_CONNECTIONS
#define MCCL_GIN_MAX_CONNECTIONS MCCL_GIN_MAX_CONTEXTS
#endif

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
};

// Inlined resource-window. This is the subset of mcclWindow_vidmem needed for
// resource-buffer addressing. Keep the layout size-compatible with
// mcclWindow_vidmem while runtime migration is completed.
struct mcclResourceWindow_vidmem {
  char reserved1[8];
  char* lsaFlatBase;
  char reserved2[8];
  uint32_t stride4G;
  uint32_t mcOffset4K;
  char reserved3[40];
};

#ifndef MCCL_MULTIMEM_HANDLE_DEFINED
#define MCCL_MULTIMEM_HANDLE_DEFINED 1
struct mcclMultimemHandle {
  void* mcBasePtr;
};
#endif

#endif
