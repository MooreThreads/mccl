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
#include "plugin/mccl_rma.h"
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
  mcclRma_t* rmaBackend;
  int ginCommIdx;
  void* rmaCollComm;
  void* rmaCtx;
  int collCommIdx;
  mcclNetDeviceHandle_t* devHandle;
  mcclNetProperties_v12_t props;
  size_t queueSize;
  struct mcclRmaProxyDesc** circularBuffers;
  uint32_t* pis;
  uint32_t* cis;
  uint32_t* inflightRequests;
  struct mcclIntruQueue<struct mcclRmaProxyDesc, &mcclRmaProxyDesc::next>* inProgressQueues;
  uint64_t* opSeqs;
  uint64_t* readySeqs;
  uint64_t* readySeqsDev;
  void* readySeqsGdrHandle;
  uint64_t* doneSeqs;
  uint64_t* doneSeqsDev;
  void* doneSeqsGdrHandle;
  void* signalsMhandle;
  uint64_t* signalsDev;
  uint64_t* signalsHost;
  struct mcclIntruQueue<struct mcclRmaProxyDesc, &mcclRmaProxyDesc::next>* persistentQueues;
  void* cpuAccessSignalsGdrHandle;
  void* cpuAccessSignalsMhandle;
  uint64_t* cpuAccessSignals;
  uint64_t* cpuAccessSignalsDev;
  uint64_t* cpuAccessSignalsHost;
  void* flushBufMhandle;
  uint64_t* flushBufDev;
};

struct mcclRmaProxyState {
  bool initialized;
  struct mcclComm* comm;
  mcclRma_t* mcclRma;
  void* rmaInstance;
  bool connected;
  int ginCommCount;
  void* ginComms[MCCL_GIN_MAX_CONNECTIONS];
  mcclNetProperties_v12_t props[MCCL_GIN_MAX_CONNECTIONS];
  int rmaProxyCtxCount;
  void** rmaProxyCtxs;
  int needsProxyProgress;
  int ginProgress;
  pthread_t thread;
  pthread_mutex_t mutex;
  pthread_cond_t cond;
  mcclResult_t asyncResult;
};

bool mcclRmaPluginRequested();
mcclResult_t mcclRmaPluginLoad(struct mcclRmaProxyState* state, uint64_t commId);
mcclResult_t mcclRmaPluginUnload(struct mcclRmaProxyState* state);

mcclResult_t mcclRmaProxyPutLaunch(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream);
mcclResult_t mcclRmaProxyWaitLaunch(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream);
mcclResult_t mcclRmaProxyReclaimPlan(struct mcclComm* comm, struct mcclKernelPlan* plan);
mcclResult_t mcclRmaProxyConnectOnce(struct mcclComm* comm);
mcclResult_t mcclRmaProxyCreateContexts(struct mcclComm* comm);
mcclResult_t mcclRmaProxyDestroyContexts(struct mcclComm* comm);
mcclResult_t mcclRmaProxyFinalize(struct mcclComm* comm);
mcclResult_t mcclRmaProxyRegister(struct mcclComm* comm, void* address, size_t size,
                                  void* rmaHostWins[MCCL_GIN_MAX_CONNECTIONS]);
mcclResult_t mcclRmaProxyDeregister(struct mcclComm* comm,
                                    void* rmaHostWins[MCCL_GIN_MAX_CONNECTIONS]);
mcclResult_t mcclRmaProxyCreateRmaContext(struct mcclComm* comm, mcclRma_t* rmaBackend,
                                          void* collComm, mcclNetProperties_v12_t props,
                                          int collCommIdx, void** outRmaProxyCtx);
mcclResult_t mcclRmaProxyDestroyRmaContext(mcclRma_t* rmaBackend, void* rmaProxyCtx);
mcclResult_t mcclRmaProxyProgressRma(mcclRma_t* rmaBackend, void* rmaProxyCtx);
bool mcclRmaProxyCircularBufFull(struct mcclRmaProxyCtx* ctx, int peer);
bool mcclRmaProxyCircularBufEmpty(struct mcclRmaProxyCtx* ctx, int peer);
mcclResult_t mcclRmaProxyDestroyDescNonPersistent(struct mcclRmaProxyDesc* desc);
mcclResult_t mcclRmaProxyDestroyDescPersistent(struct mcclComm* comm, struct mcclRmaProxyDesc* desc);
void* mcclRmaProxyProgressThread(void* rmaProxyState);

#endif
