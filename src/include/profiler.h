/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef PROFILER_H_
#define PROFILER_H_

#include <musa_runtime.h>
#include "mccl_profiler.h"

struct mcclProxyArgs;
struct mcclKernelPlan;
struct mcclTaskColl;
struct mcclTaskP2p;
struct mcclInfo;
struct mcclComm;
struct mcclProxyOp;
struct mcclProxyConnector;

struct mcclProfilerProxy {
  bool initialized;
  struct mcclDevProfiler* workStarted/*[MAXCHANNELS]*/;
  struct mcclDevProfiler* workCompleted/*[MAXCHANNELS]*/;
  uint64_t workCounter[MAXCHANNELS]; // host work counter
  struct mcclProxyConnector sendProxyConn[MAXCHANNELS];
  struct mcclProxyConnector recvProxyConn[MAXCHANNELS];
};

enum groupApiState {
  mcclProfilerGroupApiStartStateReset   = 0,
  mcclProfilerGroupApiStartStateStarted = 1,
  mcclProfilerGroupApiStartStateStopped = 2,
};

// Used by the profiler to track state for API events
typedef struct mcclProfilerApiState {
  int profilerGroupDepth;
  int eActivationMask;
  groupApiState state;
  void *groupApiEventHandle;
  // Tracks the latest API event handles for p2p/collectives
  void* p2pApiEventHandle;
  void *collApiEventHandle;
  // State used to correlate eBPF API begin/end probes without loading a profiler plugin.
  uint64_t ebpfApiCommHash;
  int ebpfApiRank;
  uint64_t ebpfApiOpSeq;
  int ebpfApiKind;
  bool ebpfApiActive;
} mcclProfilerApiState_t;

extern __thread mcclProfilerApiState_t mcclProfilerApiState;

extern int mcclProfilerEventMask;

// Plugin Init/Finalize Wrappers
mcclResult_t mcclProfilerPluginInit(struct mcclComm* comm);
mcclResult_t mcclProfilerPluginFinalize(struct mcclComm* comm);

// Profiler Start/Stop/Record wrappers for mcclGroupStart and mcclGroupEnd API calls
mcclResult_t mcclProfilerStartGroupApiEvent(struct mcclInfo *info, bool isGraphCaptured);
mcclResult_t mcclProfilerStopGroupApiEvent();
mcclResult_t mcclProfilerRecordGroupApiEventState(mcclProfilerEventState_t eState);

//Profiler Start/Stop wrappers for P2p API calls
mcclResult_t mcclProfilerStartP2pApiEvent(struct mcclInfo *info, bool isGraphCaptured);
mcclResult_t mcclProfilerStopP2pApiEvent();

//Profiler Start/Stop wrappers for Collective API calls
mcclResult_t mcclProfilerStartCollApiEvent(struct mcclInfo *info, bool isGraphCaptured);
mcclResult_t mcclProfilerStopCollApiEvent();

// Kernel Launch Start/Stop Event Wrappers
mcclResult_t mcclProfilerStartKernelLaunchEvent(struct mcclKernelPlan* plan, musaStream_t stream);
mcclResult_t mcclProfilerStopKernelLaunchEvent(struct mcclKernelPlan* plan);

// Profiler Start/Stop Group Wrappers
mcclResult_t mcclProfilerStartGroupEvent(struct mcclKernelPlan* plan);
mcclResult_t mcclProfilerStopGroupEvent(struct mcclKernelPlan* plan);

// Profiler Start/Stop Task Events Wrappers
mcclResult_t mcclProfilerStartTaskEvents(struct mcclKernelPlan* plan);
mcclResult_t mcclProfilerStopTaskEvents(struct mcclKernelPlan* plan);

// Proxy Op Start/Stop Event Wrappers
mcclResult_t mcclProfilerStartProxyOpEvent(int sub, struct mcclProxyArgs* args);
mcclResult_t mcclProfilerStopProxyOpEvent(int sub, struct mcclProxyArgs* args);

// Proxy Step Start/Stop Event Wrappers
mcclResult_t mcclProfilerStartSendProxyStepEvent(int sub, struct mcclProxyArgs* args, int stepId);
mcclResult_t mcclProfilerStartRecvProxyStepEvent(int sub, struct mcclProxyArgs* args, int stepId);
mcclResult_t mcclProfilerStopProxyStepEvent(int sub, struct mcclProxyArgs* args, int stepId);

// Proxy Control Start/Stop Events Wrappers
mcclResult_t mcclProfilerStartProxyCtrlEvent(void* profilerContext, void** eHandle);
mcclResult_t mcclProfilerStopProxyCtrlEvent(void* eHandle);

// Kernel Channel Start/Stop Event Wrappers
mcclResult_t mcclProfilerStartKernelChEvent(struct mcclProxyArgs* args, int s, uint64_t start);
mcclResult_t mcclProfilerStopKernelChEvent(struct mcclProxyArgs* args, int s, uint64_t stop);

// Record Event Wrappers
mcclResult_t mcclProfilerRecordProxyOpEventState(int sub, struct mcclProxyArgs* args, mcclProfilerEventState_t eState);
mcclResult_t mcclProfilerRecordProxyStepEventState(int sub, struct mcclProxyArgs* args, int stepId, mcclProfilerEventState_t eState);
mcclResult_t mcclProfilerRecordProxyCtrlEventState(void*eHandle, int appended, mcclProfilerEventState_t eState);

// Profiler utility functions
mcclResult_t mcclProfilerAddPidToProxyOp(struct mcclProxyOp* op);
bool mcclProfilerNeedsProxy(struct mcclComm* comm, struct mcclProxyOp* op);
bool mcclProfilerPluginLoaded(void);

// Profiler callback for network plugin
mcclResult_t mcclProfilerCallback(void** eHandle, int type, void* pHandle, int64_t pluginId, void* extData);

#endif
