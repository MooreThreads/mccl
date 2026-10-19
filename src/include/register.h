/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_REGISTER_H_
#define MCCL_REGISTER_H_

#include "device.h"

#include <musa.h>
#include <stdint.h>

int64_t mcclParamLocalRegister();
int64_t mcclParamGraphRegister();

enum {
  NET_REG_COMPLETE = 0x01,
  MTLS_REG_COMPLETE = 0x02,
  MTLS_REG_POSSIBLE = 0x04,
  MTLS_REG_NO_SUPPORT = 0x08,
  COLLNET_REG_COMPLETE = 0x10,
  IPC_REG_COMPLETE = 0x20
};

struct mcclPeerRegIpcAddr {
  uintptr_t* devPeerRmtAddrs;
  uintptr_t* hostPeerRmtAddrs;
};

struct mcclRegNetHandles {
  void* handle;
  struct mcclProxyConnector* proxyConn;
  struct mcclRegNetHandles* next;
};

struct mcclReg {
  // common attributes
  uintptr_t begAddr, endAddr; // page aligned
  int localRefs;
  int graphRefs;
  uint32_t state;
  // net reg
  struct mcclRegNetHandles* netHandleHead;
  // mtls reg
  MUdeviceptr regAddr;
  size_t regUCSize, regMCSize;
  int dev;
  MUmemGenericAllocationHandle mcHandle;
  uintptr_t caddrs[MCCL_MAX_LOCAL_RANKS]; /* use to check if MTLS buffers match among intra-node ranks */
  // collnet reg
  void* collnetHandle;
  // gin reg
  void** ginMhandles;
  void** ginHandles;
  struct mcclProxyConnector* collnetProxyconn;
  // general ipc reg
  struct mcclPeerRegIpcAddr regIpcAddrs;
  struct mcclIpcRegInfo* ipcInfos[MCCL_MAX_LOCAL_RANKS];
};

struct mcclRegCache {
  struct mcclReg **slots;
  int capacity, population;
  uintptr_t pageSize;
};

mcclResult_t mcclRegCleanup(struct mcclComm* comm);
mcclResult_t mcclCommGraphRegister(const mcclComm_t comm, void* buff, size_t size, void** handle);
mcclResult_t mcclCommGraphDeregister(const mcclComm_t comm, struct mcclReg *handle);
mcclResult_t mcclRegLocalIsValid(struct mcclReg *reg, bool *isValid);

#endif
