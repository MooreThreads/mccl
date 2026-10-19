/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef _MCCL_NET_IB_GIN_H_
#define _MCCL_NET_IB_GIN_H_

#include <stddef.h>
#include <stdint.h>
#include "mccl.h"

struct mcclGinIbCollComm {
  void*         ctx;
  int           rank;
  int           nranks;
  void*         recvComm;
  void*         sendComm;
  void**        fullRecvComm;
  void**        fullSendComm;
  int           dev;
  void*         ginCtx;
  mcclResult_t (*getProperties)(int dev, void *props);
  mcclResult_t (*allGather)(struct mcclGinIbCollComm *cComm, void *srcBuf, void *recvBuf, size_t len);
  mcclResult_t (*allToAll)(struct mcclGinIbCollComm *cComm, void *srcBuf, void *recvBuf, size_t len);
  mcclResult_t (*getGidIndex)(struct ibv_context *context, uint8_t portNum, struct ibv_port_attr* portAttr, int *gidIndex);
};

mcclResult_t mcclGinIbInit(void** ctx, uint64_t commId,
                           mcclDebugLogger_t logFunction);
mcclResult_t mcclGinIbConnect(void* ctx, void* handles[], int nranks, int rank,
                              void* listenComm, void** collComm);
mcclResult_t mcclGinIbAllGather(struct mcclGinIbCollComm* cComm, void* srcBuf,
                                void* recvBuf, size_t len);
mcclResult_t mcclGinIbAllToAll(struct mcclGinIbCollComm* cComm, void* srcBuf,
                               void* recvBuf, size_t len);
mcclResult_t mcclGinIbP2PBarrier(struct mcclGinIbCollComm* cComm);
mcclResult_t mcclGinIbCloseColl(void* collComm);
mcclResult_t mcclGinIbFinalize(void* ctx);

#endif
