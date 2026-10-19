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

#ifndef MCCL_INT_NET_H_
#define MCCL_INT_NET_H_

#include "mccl.h"
#include "mccl_net.h"
#include "comm.h"
#include "checks.h"

#define MCCL_UNDEF_DEV_COUNT -1

typedef char mcclNetHandle_t[MCCL_NET_HANDLE_MAXSIZE];

mcclResult_t mcclNetInit(struct mcclComm* comm);
mcclResult_t mcclNetInitFromParent(struct mcclComm* comm, struct mcclComm* parent);
mcclResult_t mcclNetFinalize(struct mcclComm* comm);
mcclResult_t mcclNetGetDevCount(int netPluginIndex, int* nPhysDev, int* nVirtDev);
mcclResult_t mcclNetSetVirtDevCount(int netPluginIndex, int nVirtDev);
mcclResult_t mcclCollNetGetDevCount(int netPluginIndex, int* nPhysDev, int* nVirtDev);
mcclResult_t mcclCollNetSetVirtDevCount(int netPluginIndex, int nVirtDev);

// Test whether the current GPU support GPU Direct RDMA.
mcclResult_t mcclGpuGdrSupport(struct mcclComm* comm, int* gdrSupport);

extern mcclNet_t mcclNetIb;
extern mcclNet_t mcclNetSocket;
extern mcclGin_t mcclGinIbGdaki;
extern mcclGin_t mcclGinIbProxy;

#endif
