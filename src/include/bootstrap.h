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

#ifndef MCCL_BOOTSTRAP_H_
#define MCCL_BOOTSTRAP_H_

#include "mccl.h"
#include "comm.h"

struct mcclBootstrapHandle {
  uint64_t magic;
  union mcclSocketAddress addr;
  int nRanks; // number of existing ranks
};
static_assert(sizeof(struct mcclBootstrapHandle) <= sizeof(mcclUniqueId), "Bootstrap handle is too large to fit inside MCCL unique ID");

mcclResult_t bootstrapNetInit();
mcclResult_t bootstrapCreateRoot(struct mcclBootstrapHandle* handle, bool idFromEnv);
mcclResult_t bootstrapGetUniqueId(struct mcclBootstrapHandle* handle, struct mcclComm* comm);
mcclResult_t bcastGrowHandle(struct mcclBootstrapHandle* handle, struct mcclComm* parent, bool isRoot);
mcclResult_t bootstrapInit(int nHandles, void* handle, struct mcclComm* comm, struct mcclComm* parent);
mcclResult_t bootstrapSplit(uint64_t magic, struct mcclComm* comm, struct mcclComm* parent, int color, int key, int* parentRanks);
mcclResult_t bootstrapAllGather(void* commState, void* allData, int size);
mcclResult_t bootstrapSend(void* commState, int peer, int tag, void* data, int size);
mcclResult_t bootstrapRecv(void* commState, int peer, int tag, void* data, int size);
mcclResult_t bootstrapBarrier(void* commState, int rank, int nranks, int tag);
mcclResult_t bootstrapBroadcast(void* commState, int rank, int nranks, int root, void* bcastData, int size);
mcclResult_t bootstrapIntraNodeBarrier(void* commState, int *ranks, int rank, int nranks, int tag);
mcclResult_t bootstrapIntraNodeAllGather(void* commState, int *ranks, int rank, int nranks, void* allData, int size);
mcclResult_t bootstrapIntraNodeBroadcast(void* commState, int *ranks, int rank, int nranks, int root, void* bcastData, int size);
mcclResult_t bootstrapClose(void* commState);
mcclResult_t bootstrapAbort(void* commState);
#endif
