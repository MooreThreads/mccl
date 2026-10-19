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

#ifndef COMMON_H_
#define COMMON_H_

#include <stdint.h>

typedef enum {MCCL_LOG_NONE=0, MCCL_LOG_VERSION=1, MCCL_LOG_WARN=2, MCCL_LOG_INFO=3, MCCL_LOG_ABORT=4, MCCL_LOG_TRACE=5} mcclDebugLogLevel;
typedef enum {MCCL_INIT=1, MCCL_COLL=2, MCCL_P2P=4, MCCL_SHM=8, MCCL_NET=16, MCCL_GRAPH=32, MCCL_TUNING=64, MCCL_ENV=128, MCCL_ALLOC=256, MCCL_CALL=512, MCCL_PROXY=1024, MCCL_MTLS=2048, MCCL_BOOTSTRAP=4096, MCCL_REG=8192, MCCL_ALL=~0} mcclDebugLogSubSys;

typedef void (*mcclDebugLogger_t)(mcclDebugLogLevel level, unsigned long flags, const char *file, int line, const char *fmt, ...);

enum { mcclProfilerNetEventStart = 0, mcclProfilerNetEventStop, mcclProfilerNetEventUpdate, mcclProfilerNetEventUpdateAndStop };

typedef mcclResult_t (*mcclProfilerCallback_t)(void** eHandle, int type, void* phandle, int64_t pluginId, void* extData);

#endif
