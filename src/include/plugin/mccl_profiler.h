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

#ifndef MCCL_PROFILER_H_
#define MCCL_PROFILER_H_

enum {
  mcclProfileGroup          = (1 << 0),  // group event type
  mcclProfileColl           = (1 << 1),  // host collective call event type
  mcclProfileP2p            = (1 << 2),  // host point-to-point call event type
  mcclProfileProxyOp        = (1 << 3),  // proxy operation event type
  mcclProfileProxyStep      = (1 << 4),  // proxy step event type
  mcclProfileProxyCtrl      = (1 << 5),  // proxy control event type
  mcclProfileKernelCh       = (1 << 6),  // kernel channel event type
  mcclProfileNetPlugin      = (1 << 7),  // network plugin-defined, events
  mcclProfileGroupApi       = (1 << 8),  // Group API events
  mcclProfileCollApi        = (1 << 9),  // Collective API events
  mcclProfileP2pApi         = (1 << 10), // Point-to-Point API events
  mcclProfileKernelLaunch   = (1 << 11), // Kernel launch events
};

typedef enum {
  mcclProfilerProxyOpSendPosted        = 0,  // deprecated in v4
  mcclProfilerProxyOpSendRemFifoWait   = 1,  // deprecated in v4
  mcclProfilerProxyOpSendTransmitted   = 2,  // deprecated in v4
  mcclProfilerProxyOpSendDone          = 3,  // deprecated in v4
  mcclProfilerProxyOpRecvPosted        = 4,  // deprecated in v4
  mcclProfilerProxyOpRecvReceived      = 5,  // deprecated in v4
  mcclProfilerProxyOpRecvTransmitted   = 6,  // deprecated in v4
  mcclProfilerProxyOpRecvDone          = 7,  // deprecated in v4
  mcclProfilerProxyOpInProgress_v4     = 19,

  /* Legacy proxy profiler states */
  mcclProfilerProxyStepSendGPUWait     = 8,
  mcclProfilerProxyStepSendPeerWait_v4 = 20,
  mcclProfilerProxyStepSendWait        = 9,
  mcclProfilerProxyStepRecvWait        = 10,
  mcclProfilerProxyStepRecvFlushWait   = 11,
  mcclProfilerProxyStepRecvGPUWait     = 12,

  /* Legacy proxy control states */
  mcclProfilerProxyCtrlIdle            = 13,
  mcclProfilerProxyCtrlActive          = 14,
  mcclProfilerProxyCtrlSleep           = 15,
  mcclProfilerProxyCtrlWakeup          = 16,
  mcclProfilerProxyCtrlAppend          = 17,
  mcclProfilerProxyCtrlAppendEnd       = 18,

  /* Network defined event states */
  mcclProfilerNetPluginUpdate          = 21,

  /* Kernel event states */
  mcclProfilerKernelChStop             = 22,

  /* Group API States */
  mcclProfilerGroupStartApiStop        = 23,
  mcclProfilerGroupEndApiStart         = 24
} mcclProfilerEventState_t;

typedef mcclProfilerEventState_t mcclProfilerEventState_v1_t;
typedef mcclProfilerEventState_t mcclProfilerEventState_v2_t;
typedef mcclProfilerEventState_t mcclProfilerEventState_v3_t;
typedef mcclProfilerEventState_t mcclProfilerEventState_v4_t;
typedef mcclProfilerEventState_t mcclProfilerEventState_v5_t;

#include <cstdint>
#include "profiler/profiler_v5.h"
#include "profiler/profiler_v4.h"
#include "profiler/profiler_v3.h"
#include "profiler/profiler_v2.h"
#include "profiler/profiler_v1.h"

typedef mcclProfiler_v5_t mcclProfiler_t;
typedef mcclProfilerEventDescr_v5_t mcclProfilerEventDescr_t;
typedef mcclProfilerEventStateArgs_v5_t mcclProfilerEventStateArgs_t;

#define MCCL_PROFILER_NET_VER_BITS  (16)
#define MCCL_PROFILER_NET_VER_MASK  (~0U >> MCCL_PROFILER_NET_VER_BITS)
#define MCCL_PROFILER_NET_TYPE_MASK (~0U << MCCL_PROFILER_NET_VER_BITS)

typedef enum {
  MCCL_PROFILER_NET_TYPE_IB   = (1U << MCCL_PROFILER_NET_VER_BITS),
  MCCL_PROFILER_NET_TYPE_SOCK = (2U << MCCL_PROFILER_NET_VER_BITS),
} mcclProfilerNetType;

#endif
