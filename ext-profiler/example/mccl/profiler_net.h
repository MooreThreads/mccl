/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PROFILER_NET_H_
#define PROFILER_NET_H_

#define MCCL_PROFILER_NET_VER_BITS  (16)
#define MCCL_PROFILER_NET_VER_MASK  (~0U >> MCCL_PROFILER_NET_VER_BITS)
#define MCCL_PROFILER_NET_TYPE_MASK (~0U << MCCL_PROFILER_NET_VER_BITS)

typedef enum {
  MCCL_PROFILER_NET_TYPE_IB   = (1U << MCCL_PROFILER_NET_VER_BITS),
  MCCL_PROFILER_NET_TYPE_SOCK = (2U << MCCL_PROFILER_NET_VER_BITS),
} mcclProfilerNetType;

#include "net_ib_v1.h"
#include "net_socket_v1.h"

#endif
