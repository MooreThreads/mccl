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

#ifndef _MCCL_GIN_HOST_H_
#define _MCCL_GIN_HOST_H_

#include "allocator.h"
#include "mccl.h"
#include "mccl_net.h"
#include "mccl_device/gin/gin_device_host_common.h"
#include "gin/gin_capability.h"
#include <pthread.h>

struct mcclGinState {
  mcclGin_t* mcclGin;
  void* ginInstance;
  bool connected;
  int ginType;
  mcclGinConnectionType_t ginConnectionType;
  int ginCommCount;
  int requestedContextCount;
  int ginContextCount;
  int contextsPerConnection;
  int ginConnectionRank;
  int ginConnectionSize;
  int ginConnectionStride;
  int ginConnectionBase;
  int ginContextStride;
  int requestedGinStride;
  void* ginComms[MCCL_GIN_MAX_CONNECTIONS];
  void* ginCtx[MCCL_GIN_MAX_CONNECTIONS];
  mcclNetDeviceHandle_t* ginDevHandles[MCCL_GIN_MAX_CONNECTIONS];
  mcclGinLegacyV12Adapter legacyBackend;
  mcclGinBackend* backend;
  mcclGinBackendCapabilities backendCapabilities;
  mcclGinContextConfig contextConfig;
  mcclGinRuntimeProperties connectionProperties[MCCL_GIN_MAX_CONNECTIONS];
  mcclGinRuntimeProperties runtimeProperties;
  int needsProxyProgress;  // Whether we need to progress GIN operations with the proxy
  int ginProgress;         // GIN progress is enabled
  pthread_t thread;
  pthread_mutex_t threadLock;
  pthread_cond_t threadCond;
  mcclResult_t asyncResult;

  int signalSpaceSize;
  int counterSpaceSize;
  int queueDepth;     // From reqs->ginQueueDepth; stored here, consumed by mcclGinConnectOnce.
  int trafficClass;   // From reqs->ginTrafficClass; stored here, consumed by mcclGinConnectOnce.
  mcclSpace signalSpace;
  mcclSpace counterSpace;
};

extern int64_t mcclParamGinType();
int mcclGinSignalPoolCapacity();
int mcclGinCounterPoolCapacity();

// Mirror NCCL helpers used by CommQueryProperties.
mcclResult_t setLocalGinType(struct mcclComm* comm);
mcclResult_t getGlobalGinType(struct mcclComm* comm, mcclGinType_t* ginType);
mcclResult_t getGlobalRailedGinType(struct mcclComm* comm, mcclGinType_t* ginType);
mcclResult_t mcclGinGetCommCapabilities(struct mcclComm* comm,
                                        mcclGinRuntimeProperties* properties);

// FIXME change to mcclGinState instead of mcclComm, no need to pass comm
mcclResult_t mcclGinConnectOnce(struct mcclComm* comm);
mcclResult_t mcclGinFinalize(struct mcclComm* comm);
mcclResult_t mcclGinProgress(struct mcclGinState* ginState);
mcclResult_t mcclGinRegister(struct mcclComm* comm, void* address, size_t size, int ptrType,
                             void* ginHostWins[MCCL_GIN_MAX_CONNECTIONS],
                             mcclGinWindow_t ginDevWins[MCCL_GIN_MAX_CONNECTIONS]);
mcclResult_t mcclGinDeregister(struct mcclComm* comm,
                               void* ginHostWins[MCCL_GIN_MAX_CONNECTIONS]);
mcclResult_t mcclGinAllocSignalsCounters(struct mcclComm* comm, int nSignals, uint32_t* outSignal0,
                                         int nCounters, uint32_t* outCounter0);
mcclResult_t mcclGinFreeSignalsCounters(struct mcclComm* comm, uint32_t signal0, int nSignals,
                                        uint32_t counter0, int nCounters);
mcclResult_t mcclGinQueryLastError(struct mcclGinState* ginState, bool* hasError);

#endif
