/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_DEBUG_H_
#define MCCL_DEBUG_H_

// Workaround for libstdc++ trying to force public visibility of std:: symbols.  We don't want to do that in libmccl.so.
#include <bits/c++config.h>
#undef _GLIBCXX_VISIBILITY
#define _GLIBCXX_VISIBILITY(V)

#include <cstdint>

typedef enum {
  MCCL_LOG_NONE = 0,
  MCCL_LOG_VERSION = 1,
  MCCL_LOG_WARN = 2,
  MCCL_LOG_INFO = 3,
  MCCL_LOG_ABORT = 4,
  MCCL_LOG_TRACE = 5
} mcclDebugLogLevel;

typedef enum {
  MCCL_LOG_SEVERE = 0,
  MCCL_LOG_EVENT_WARN = 1,
  MCCL_LOG_FALLBACK = 2,
  MCCL_LOG_EVENT_SEVERITY_COUNT = 3
} mcclLogEventSeverity;

typedef enum {
  MCCL_DOMAIN_UNKNOWN = 0,
  MCCL_DOMAIN_SOCKET,
  MCCL_DOMAIN_IB_VERBS,
  MCCL_DOMAIN_RDMA_PROVIDER,
  MCCL_DOMAIN_GDR,
  MCCL_DOMAIN_MUSA_RUNTIME,
  MCCL_DOMAIN_MEMORY,
  MCCL_DOMAIN_FILESYSTEM,
  MCCL_DOMAIN_THREAD,
  MCCL_DOMAIN_TOPOLOGY,
  MCCL_DOMAIN_CONFIGURATION,
  MCCL_DOMAIN_MTML,
  MCCL_DOMAIN_COLLNET,
  MCCL_DOMAIN_COUNT
} mcclErrorDomain;

typedef enum {
  MCCL_INIT = 0x1,
  MCCL_COLL = 0x2,
  MCCL_P2P = 0x4,
  MCCL_SHM = 0x8,
  MCCL_NET = 0x10,
  MCCL_GRAPH = 0x20,
  MCCL_TUNING = 0x40,
  MCCL_ENV = 0x80,
  MCCL_ALLOC = 0x100,
  MCCL_CALL = 0x200,
  MCCL_PROXY = 0x400,
  MCCL_MTLS = 0x800,
  MCCL_BOOTSTRAP = 0x1000,
  MCCL_REG = 0x2000,
  MCCL_PROFILE = 0x4000,
  MCCL_RAS = 0x8000,
  MCCL_ALL = ~0
} mcclDebugLogSubSys;

typedef void (*mcclDebugLogger_t)(mcclDebugLogLevel level, unsigned long flags, const char *file, int line, const char *fmt, ...);

// MCCL core profiler callback for network defined events instrumentation
enum {
  mcclProfilerNetEventStart = 0,
  mcclProfilerNetEventStop,
  mcclProfilerNetEventUpdate,
  mcclProfilerNetEventUpdateAndStop,
};

typedef mcclResult_t (*mcclProfilerCallback_t)(void** eHandle, int type, void* pHandle, int64_t pluginId, void* extData);

#define MCCL_NUM_FUNCTIONS 5 // Send/Recv not included for now
typedef enum {
  mcclFuncBroadcast = 0,
  mcclFuncReduce = 1,
  mcclFuncAllGather = 2,
  mcclFuncReduceScatter = 3,
  mcclFuncAllReduce = 4,
  mcclFuncSendRecv = 5,
  mcclFuncSend = 6,
  mcclFuncRecv = 7,
  mcclFuncAlltoAll = 8,
  mcclFuncScatter = 9,
  mcclFuncGather = 10,
  mcclFuncAlltoAllv = 11,
  mcclFuncPutSignal = 12,
  mcclFuncSignal = 13,
  mcclFuncWaitSignal = 14,
  mcclNumFuncs = 15
} mcclFunc_t;


#endif
