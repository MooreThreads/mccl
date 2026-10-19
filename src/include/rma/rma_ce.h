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

#ifndef MCCL_RMA_CE_H_
#define MCCL_RMA_CE_H_

#include "mccl.h"
#include "mccl_common.h"
#include "dev_runtime.h"

struct mcclComm;
struct mcclKernelPlan;

struct mcclRmaCeInitTask {
  struct mcclRmaCeInitTask* next;
  struct mcclComm* comm;
};

struct mcclRmaCeCtx {
  struct mcclComm* comm;
  uint64_t* signalOpSeqs;
  uint64_t* signalOpSeqsDev;
  uint64_t* signalsHost;
  struct mcclDevrWindow* signalsWin;
  uint64_t* signalsDev;
  uint64_t* graphSignalsDev;
  uint64_t* graphAckDev;
  size_t signalOffset;
  size_t graphSignalOffset;
  size_t graphAckOffset;
  uint64_t* signalConstDev;
  uint64_t* signalConstOneDev;
  uint64_t* signalConstZeroDev;
};

struct mcclRmaCeState {
  bool initialized;
  bool canFlushRemoteWrites;
  int rmaCeCtxCount;
  void** rmaCeCtxs;
  musaStream_t ceStream;
  musaEvent_t ceEvent;
};

mcclResult_t mcclRmaCeInit(struct mcclComm* comm);
mcclResult_t mcclRmaCeFinalize(struct mcclComm* comm);
mcclResult_t mcclRmaCePutLaunch(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream);
mcclResult_t mcclRmaCeWaitLaunch(struct mcclComm* comm, struct mcclKernelPlan* plan, musaStream_t stream);
mcclResult_t mcclRmaNcclOrderedPutLaunch(void* peerDst, const void* src,
                                         size_t bytes, uint64_t* peerSignal,
                                         uint64_t sequence, musaStream_t stream);
mcclResult_t mcclRmaNcclOrderedWaitLaunch(const uint64_t* signal,
                                          uint64_t sequence,
                                          musaStream_t stream);


#endif
