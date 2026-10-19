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

#ifndef MCCL_SHM_H_
#define MCCL_SHM_H_

#include "comm.h"

struct shmLegacyIpc {
  char shmSuffix[7];
  mcclShmHandle_t handle;
  size_t shmSize;
};

struct shmMuIpc {
  union {
    MUmemFabricHandle handle;
    MUmemGenericAllocationHandle data;
  };
  void *ptr;
  size_t size;
};

struct shmIpcDesc {
  union
  {
    struct shmLegacyIpc shmli;
    struct shmMuIpc shmci;
  };
  bool legacy;
};

typedef struct shmIpcDesc mcclShmIpcDesc_t;

mcclResult_t mcclShmAllocateShareableBuffer(size_t size, bool legacy, mcclShmIpcDesc_t *descOut, void **hptr, void **dptr);
mcclResult_t mcclShmImportShareableBuffer(struct mcclComm *comm, int proxyRank, mcclShmIpcDesc_t *desc, void **hptr, void **dptr, mcclShmIpcDesc_t *descOut);
mcclResult_t mcclShmIpcClose(mcclShmIpcDesc_t *desc);

#endif
