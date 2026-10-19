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

#ifndef MCCL_IPCSOCKET_H
#define MCCL_IPCSOCKET_H

#include "mccl.h"
#include <stdio.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <errno.h>
#include <sys/wait.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <memory.h>
#include <sys/un.h>
#include <inttypes.h>

#define MCCL_IPC_SOCKNAME_LEN 64

struct mcclIpcSocket {
  int fd;
  char socketName[MCCL_IPC_SOCKNAME_LEN];
  volatile uint32_t* abortFlag;
};

mcclResult_t mcclIpcSocketInit(struct mcclIpcSocket *handle, int rank, uint64_t hash, volatile uint32_t* abortFlag);
mcclResult_t mcclIpcSocketClose(struct mcclIpcSocket *handle);
mcclResult_t mcclIpcSocketGetFd(struct mcclIpcSocket* handle, int* fd);

mcclResult_t mcclIpcSocketRecvFd(struct mcclIpcSocket *handle, int *fd);
mcclResult_t mcclIpcSocketSendFd(struct mcclIpcSocket *handle, const int fd, int rank, uint64_t hash);

mcclResult_t mcclIpcSocketSendMsg(mcclIpcSocket *handle, void *hdr, int hdrLen, const int sendFd, int rank, uint64_t hash);
mcclResult_t mcclIpcSocketRecvMsg(mcclIpcSocket *handle, void *hdr, int hdrLen, int *recvFd);

#endif /* MCCL_IPCSOCKET_H */
