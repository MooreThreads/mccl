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

#ifndef _MCCL_GIN_DEVICE_HOST_COMMON_H_
#define _MCCL_GIN_DEVICE_HOST_COMMON_H_

#include <musa.h>
#include "../net_device.h"
#include "../core.h"  // for mcclGin{Signal|Counter}_t

#define MCCL_GIN_MAX_CONTEXTS 4
#ifndef MCCL_GIN_MAX_CONNECTIONS
#define MCCL_GIN_MAX_CONNECTIONS MCCL_GIN_MAX_CONTEXTS
#endif

typedef struct mcclGinGpuCtx *mcclGinGpuCtx_t;
typedef void *mcclGinWindow_t;

typedef enum mcclGinSignalOp_t {
  mcclGinSignalInc = 0,
  mcclGinSignalAdd,
} mcclGinSignalOp_t;

#endif
