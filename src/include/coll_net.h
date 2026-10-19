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

#ifndef COLL_NET_H_
#define COLL_NET_H_

#include "mccl.h"
#include "mccl_net.h"

typedef char collNetHandle_t[MCCL_NET_HANDLE_MAXSIZE];

// Translation to external API
static const char* collNetName(struct mcclComm* comm) { return comm->mcclCollNet->name; }
static mcclResult_t collNetDevices(struct mcclComm* comm, int* ndev) { MCCLCHECK(comm->mcclCollNet->devices(ndev)); return mcclSuccess; }
static mcclResult_t collNetGetProperties(struct mcclComm* comm, int dev, mcclNetProperties_t* props) { MCCLCHECK(comm->mcclCollNet->getProperties(dev, props)); return mcclSuccess; }
static mcclResult_t collNetListen(struct mcclComm* comm, int dev, void* handle, void** listenComm) { MCCLCHECK(comm->mcclCollNet->listen(comm->collNetContext, dev, handle, listenComm)); return mcclSuccess; }
static mcclResult_t collNetConnect(struct mcclComm* comm, void* handles[], int nranks, int rank, void* listenComm, void** collComm) { MCCLCHECK(comm->mcclCollNet->connect(handles, nranks, rank, listenComm, collComm)); return mcclSuccess; }
static mcclResult_t collNetReduceSupport(struct mcclComm* comm, mcclDataType_t dataType, mcclRedOp_t redOp, int* supported) { MCCLCHECK(comm->mcclCollNet->reduceSupport(dataType, redOp, supported)); return mcclSuccess; }
static mcclResult_t collNetRegMr(struct mcclComm* comm, void* collComm, void* data, size_t size, int type, void** mhandle) { MCCLCHECK(comm->mcclCollNet->regMr(collComm, data, size, type, mhandle)); return mcclSuccess; }
/* DMA-BUF support */
static mcclResult_t collNetRegMrDmaBuf(struct mcclComm* comm, void* collComm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle) { MCCLCHECK(comm->mcclCollNet->regMrDmaBuf(collComm, data, size, type, offset, fd, mhandle)); return mcclSuccess; }
static mcclResult_t collNetDeregMr(struct mcclComm* comm, void* collComm, void* mhandle) { MCCLCHECK(comm->mcclCollNet->deregMr(collComm, mhandle)); return mcclSuccess; }
static mcclResult_t collNetIallreduce(struct mcclComm* comm, void* collComm, void* sendData, void* recvData, int count, mcclDataType_t dataType, mcclRedOp_t redOp, void* sendMhandle, void* recvMhandle,  void** request) {
  MCCLCHECK(comm->mcclCollNet->iallreduce(collComm, sendData, recvData, count, dataType, redOp, sendMhandle, recvMhandle, request)); return mcclSuccess; }
static mcclResult_t collNetIflush(struct mcclComm* comm, void* collComm, void* data, int size, void* mhandle, void** request) { MCCLCHECK(comm->mcclCollNet->iflush(collComm, data, size, mhandle, request)); return mcclSuccess; }
static mcclResult_t collNetTest(struct mcclComm* comm, void* request, int* done, int* size) { MCCLCHECK(comm->mcclCollNet->test(request, done, size)); return mcclSuccess; }
static mcclResult_t collNetCloseColl(struct mcclComm* comm, void* collComm) { MCCLCHECK(comm->mcclCollNet->closeColl(collComm)); return mcclSuccess; }
static mcclResult_t collNetCloseListen(struct mcclComm* comm, void* listenComm) { MCCLCHECK(comm->mcclCollNet->closeListen(listenComm)); return mcclSuccess; }
static mcclResult_t collNetFinalize(struct mcclComm* comm, void* ctx) { MCCLCHECK(comm->mcclCollNet->finalize(ctx)); return mcclSuccess; }

static int collNetSupport(struct mcclComm* comm) { return comm->mcclCollNet != nullptr ? 1 : 0; }

#endif
