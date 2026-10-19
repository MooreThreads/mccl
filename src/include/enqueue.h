/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_ENQUEUE_H_
#define MCCL_ENQUEUE_H_

#include "comm.h"
#include "group.h"
#include "collectives.h"
#include "utils.h"

#define MCCL_LL_ALIGNMENT_PER_THREAD sizeof(uint64_t)
#define MCCL_LL128_ALIGNMENT_PER_WARP 480
#define MCCL_SIMPLE_ALIGNMENT (WARP_SIZE * 8LL * 16LL)
#define MCCL_BYTES_ALIGNMENT 16

mcclResult_t mcclInitKernelsForDevice(int musaArch, int maxSharedMem, size_t* maxStackSize);
mcclResult_t mcclEnqueueCheck(struct mcclInfo* info);
mcclResult_t mcclLaunchPrepare(struct mcclComm* comm);
mcclResult_t mcclLaunchKernelBefore_NoUncapturedMusa(struct mcclComm* comm, struct mcclKernelPlan* plan);
mcclResult_t mcclLaunchKernel(struct mcclComm* comm, struct mcclKernelPlan* plan);
mcclResult_t mcclLaunchKernelAfter_NoMusa(struct mcclComm* comm, struct mcclKernelPlan* plan);
mcclResult_t mcclLaunchFinish(struct mcclComm* comm);
mcclResult_t mcclPrepareTasks(struct mcclComm* comm, bool* algoNeedConnect, bool* needConnect, mcclSimInfo_t* simInfo);
mcclResult_t mcclTasksRegAndEnqueue(struct mcclComm* comm);

static inline size_t mcclFuncSendCount(mcclFunc_t func, int nRanks, size_t count) {
  return func == mcclFuncReduceScatter ? nRanks*count : count;
}
static inline size_t mcclFuncRecvCount(mcclFunc_t func, int nRanks, size_t count) {
  return func == mcclFuncAllGather ? nRanks*count : count;
}
static inline size_t mcclFuncMaxSendRecvCount(mcclFunc_t func, int nRanks, size_t count) {
  return func == mcclFuncAllGather || func == mcclFuncReduceScatter ? nRanks*count : count;
}

#endif // End include guard
