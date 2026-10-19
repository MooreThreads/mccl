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

#ifndef MCCL_RMA_H_
#define MCCL_RMA_H_

#include "mccl.h"
#include "mccl_common.h"
#include "dev_runtime.h"
#include "rma/rma_ce.h"
#include "rma/rma_proxy.h"

struct mcclComm;
struct mcclKernelPlan;

typedef enum {
  MCCL_SIGNAL_NONE = 0,
  MCCL_SIGNAL = 1,
} mcclSignalMode_t;

// CE RMA signal storage is addressed by the signal index and the LSA-local rank.
static inline size_t mcclRmaSignalSlot(int lsaSize, int sigIdx, int lsaRank) {
  return (size_t)sigIdx * lsaSize + lsaRank;
}

static inline size_t mcclRmaSignalOffset(int lsaSize, int sigIdx, int lsaRank) {
  return mcclRmaSignalSlot(lsaSize, sigIdx, lsaRank) * sizeof(uint64_t);
}

struct mcclRmaArgs {
  int ctx;
  mcclFunc_t func;
  int nRmaTasks;
  int nRmaTasksProxy;
  int nRmaTasksCe;
};

enum {
  mcclRmaSignalValue = 0,
  mcclRmaLocalShadow = 1,
  mcclRmaGinShadow = 2,
  mcclRmaSignalSlots = 3,
};

struct mcclRmaState {
  bool initialized;
  void* rmaContext;
  mcclRma_t* rmaBackend;
  int rmaVersion;
  int rmaPluginIndex;
  struct mcclRmaProxyState rmaProxyState;
  struct mcclRmaCeState rmaCeState;
};

mcclResult_t mcclRmaBackendInit(struct mcclComm* comm);
mcclResult_t mcclRmaBackendInitFromParent(struct mcclComm* comm, struct mcclComm* parent);
mcclResult_t mcclRmaBackendFinalize(struct mcclComm* comm);
mcclResult_t mcclRmaCommFreeResources(struct mcclComm* comm);
mcclResult_t mcclRmaInitOnce(struct mcclComm* comm);
mcclResult_t mcclRmaFinalize(struct mcclComm* comm);
mcclResult_t scheduleRmaTasksToPlan(struct mcclComm* comm, struct mcclKernelPlan* plan);
mcclResult_t mcclLaunchRma(struct mcclComm* comm, struct mcclKernelPlan* plan);
mcclResult_t mcclRmaPut(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream);
mcclResult_t mcclRmaWaitSignal(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream);
bool mcclRmaPeerToLsaRank(struct mcclComm* comm, int peer, int* lsaRank);

#endif
