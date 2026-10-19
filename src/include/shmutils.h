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

#ifndef MCCL_SHMUTILS_H_
#define MCCL_SHMUTILS_H_

#include "mccl.h"

typedef void* mcclShmHandle_t;
mcclResult_t mcclShmOpen(char* shmPath, size_t shmPathSize, size_t shmSize, void** shmPtr, void** devShmPtr, int refcount, mcclShmHandle_t* handle);
mcclResult_t mcclShmClose(mcclShmHandle_t handle);
mcclResult_t mcclShmUnlink(mcclShmHandle_t handle);

struct mcclShmemCollBuff {
  size_t *cnt[2];
  void *ptr[2];
  int round;
  size_t maxTypeSize;
};

mcclResult_t mcclShmemAllgather(struct mcclComm *comm, struct mcclShmemCollBuff *shmem, void *sendbuff, void *recvbuff, size_t typeSize);

#endif
