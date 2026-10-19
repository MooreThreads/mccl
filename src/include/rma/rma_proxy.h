/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_RMA_PROXY_H_
#define MCCL_RMA_PROXY_H_

#include "mccl.h"
#include "mccl_common.h"
#include "plugin/mccl_net.h"
#include "gin/gin_host.h"
#include "alloc.h"
#include <pthread.h>

struct mcclComm;
struct mcclKernelPlan;

struct mcclRmaSignal {
  void* signalMhandle;
  uint64_t offset;
  uint64_t val;
  uint32_t op;
};

typedef enum mcclRmaDescState {
  mcclRmaDescStateInit = 0,
  mcclRmaDescStateReady = 1,
  mcclRmaDescStateInProgress = 2,
} mcclRmaDescState_t;

typedef enum mcclRmaDescType {
  mcclRmaDescTypePutSignal = 0,
  mcclRmaDescTypeWaitSignal,
} mcclRmaDescType_t;

struct mcclRmaPutSignalDesc {
  uint64_t srcOff;
  void* srcHandle;
  uint64_t dstOff;
  void* dstHandle;
  size_t size;
  int targetRank;
  struct mcclRmaSignal signal;
  void* request;
};

struct mcclRmaWaitSignalDesc {
  int npeers;
  int* waitPeers;
  int* waitSignals;
  int needFlush;
};

struct mcclRmaProxyDesc {
  struct mcclRmaProxyDesc* next;
  mcclRmaDescType_t rmaDescType;
  mcclRmaDescState_t rmaDescState;
  union {
    struct mcclRmaPutSignalDesc putSignal;
    struct mcclRmaWaitSignalDesc waitSignal;
  };
  uint64_t opSeq;
  uint64_t* readySeq;
  uint64_t* readySeqDev;
  void* readySeqGdrHandle;
  uint64_t* doneSeq;
  uint64_t* doneSeqDev;
  void* doneSeqGdrHandle;
  struct mcclKernelPlan* persistPlan;
  bool persistDescValid;
};

struct mcclRmaProxyCtx {
  struct mcclComm* comm;
  void* ginCollComm;
  void* ginCtx;
  int ginCommIdx;
  mcclNetDeviceHandle_t* devHandle;
  mcclNetProperties_t props;
  size_t queueSize;
  struct mcclRmaProxyDesc** circularBuffers;
  uint32_t* pis;
  uint32_t* cis;
  struct mcclIntruQueue<struct mcclRmaProxyDesc, &mcclRmaProxyDesc::next>* inProgressQueues;
  uint64_t* opSeqs;
  uint64_t* readySeqs;
  uint64_t* readySeqsDev;
  void* readySeqsGdrHandle;
  uint64_t* doneSeqs;
  uint64_t* doneSeqsDev;
  void* doneSeqsGdrHandle;
  void* signalsMhandle;
  void* signalHostWins[MCCL_GIN_MAX_CONTEXTS];
  mcclGinWindow_t signalsGinHandle;
  uint64_t* signalsDev;
  uint64_t* signalsHost;
  struct mcclIntruQueue<struct mcclRmaProxyDesc, &mcclRmaProxyDesc::next>* persistentQueues;
  void* cpuAccessSignalsGdrHandle;
  void* cpuAccessSignalsMhandle;
  void* cpuAccessSignalHostWins[MCCL_GIN_MAX_CONTEXTS];
  mcclGinWindow_t cpuAccessSignalsGinHandle;
  uint64_t* cpuAccessSignals;
  uint64_t* cpuAccessSignalsDev;
  uint64_t* cpuAccessSignalsHost;
  void* flushBufMhandle;
  void* flushBufHostWins[MCCL_GIN_MAX_CONTEXTS];
  mcclGinWindow_t flushBufGinHandle;
  uint64_t* flushBufDev;
};

struct mcclRmaProxyState {
  bool initialized;
  struct mcclComm* comm;
  mcclGin_t* mcclGin;
  void* ginInstance;
  bool connected;
  int ginCommCount;
  void* ginComms[MCCL_GIN_MAX_CONTEXTS];
  mcclNetProperties_t props[MCCL_GIN_MAX_CONTEXTS];
  int rmaProxyCtxCount;
  void** rmaProxyCtxs;
  int needsProxyProgress;
  int ginProgress;
  pthread_t thread;
  pthread_mutex_t mutex;
  pthread_cond_t cond;
  mcclResult_t asyncResult;
};

mcclResult_t mcclRmaProxyPutLaunch(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream);
mcclResult_t mcclRmaProxyWaitLaunch(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream);
mcclResult_t mcclRmaProxyReclaimPlan(struct mcclComm* comm, struct mcclKernelPlan* plan);
mcclResult_t mcclRmaProxyConnectOnce(struct mcclComm* comm);
mcclResult_t mcclRmaProxyFinalize(struct mcclComm* comm);
mcclResult_t mcclRmaProxyRegister(struct mcclComm* comm, void* address, size_t size,
                                  void* rmaHostWins[MCCL_GIN_MAX_CONTEXTS]);
mcclResult_t mcclRmaProxyDeregister(struct mcclComm* comm, void* rmaHostWins[MCCL_GIN_MAX_CONTEXTS]);
mcclResult_t mcclRmaProxyProgress(mcclGin_t* mcclGin, void* rmaProxyCtx);
bool mcclRmaProxyCircularBufFull(struct mcclRmaProxyCtx* ctx, int peer);
bool mcclRmaProxyCircularBufEmpty(struct mcclRmaProxyCtx* ctx, int peer);
mcclResult_t mcclRmaProxyDestroyDescNonPersistent(struct mcclRmaProxyDesc* desc);
mcclResult_t mcclRmaProxyDestroyDescPersistent(struct mcclComm* comm, struct mcclRmaProxyDesc* desc);
void* mcclRmaProxyProgressThread(void* rmaProxyState);

#endif
