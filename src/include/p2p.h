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

#include <stdlib.h>

#ifndef MCCL_P2P_H_
#define MCCL_P2P_H_

#include <musa.h>
#include <musa_runtime.h>

#include "core.h"

#if MUSART_VERSION < 40300
// MNMTL: FABRIC handle support lifted from MUSA 12.3
#define MU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED ((MUdevice_attribute)128)
#define MU_MEM_HANDLE_TYPE_FABRIC ((MUmemAllocationHandleType)0x8ULL)
#define MU_FABRIC_HANDLE_SIZE 128
typedef struct MUmemFabricHandle_st {
    unsigned char data[MU_FABRIC_HANDLE_SIZE];
} MUmemFabricHandle_v1;
typedef MUmemFabricHandle_v1 MUmemFabricHandle;
#endif

typedef union {
  uint64_t data; // Needs to hold a MUmemGenericAllocationHandle for UDS fd support
  MUmemFabricHandle handle;
} mcclMuDesc;

typedef union {
  // Legacy MUSA IPC
  musaIpcMemHandle_t devIpc;
  // muMem API support
  struct {
    mcclMuDesc muDesc;
    MUmemGenericAllocationHandle memHandle;
  };
} mcclIpcDesc;

enum mcclIpcRegType {
  MCCL_IPC_SENDRECV = 0,
  MCCL_IPC_COLLECTIVE = 1
};

struct mcclIpcImpInfo {
  void* rmtRegAddr;
  bool legacyIpcCap;
  uintptr_t offset;
};

struct mcclIpcRegInfo {
  int peerRank;
  void* baseAddr;
  struct mcclProxyConnector* ipcProxyconn;
  struct mcclIpcImpInfo impInfo;
};

mcclResult_t mcclP2pAllocateShareableBuffer(size_t size, int directMap, mcclIpcDesc *ipcDesc, void **ptr);
mcclResult_t mcclP2pFreeShareableBuffer(mcclIpcDesc *ipcDesc);
mcclResult_t mcclP2pImportShareableBuffer(struct mcclComm *comm, int peer, size_t size, mcclIpcDesc *ipcDesc, void **devMemPtr);
mcclResult_t mcclIpcLocalRegisterBuffer(mcclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks, int nPeers, mcclIpcRegType type, int* regBufFlag, uintptr_t* offsetOut, uintptr_t** peerRmtAddrsOut);
mcclResult_t mcclIpcGraphRegisterBuffer(mcclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks, int nPeers, mcclIpcRegType type, int* regBufFlag, uintptr_t* offsetOut, uintptr_t** peerRmtAddrsOut, void* cleanupQueuePtr, int* nCleanupQueueElts);

mcclResult_t mcclIpcDeregBuffer(struct mcclComm* comm, struct mcclIpcRegInfo* regInfo);

#endif
