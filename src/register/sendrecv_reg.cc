/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "register.h"
#include "transport.h"

mcclResult_t mcclRegisterP2pNetBuffer(struct mcclComm* comm, void* userbuff, size_t size, struct mcclConnector* conn, int* regFlag, void** handle, struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue) {
  mcclResult_t ret = mcclSuccess;

  *regFlag = 0;
  if (comm->netDeviceType != MCCL_NET_DEVICE_UNPACK) {
    if (comm->planner.persistent && mcclParamGraphRegister()) {
      mcclNetGraphRegisterBuffer(comm, userbuff, size, &conn, 1, regFlag, handle, cleanupQueue, NULL);
    }
    if (*regFlag == 0 && mcclParamLocalRegister()) {
      mcclNetLocalRegisterBuffer(comm, userbuff, size, &conn, 1, regFlag, handle);
    }
  }
  return ret;
}

mcclResult_t mcclRegisterP2pIpcBuffer(struct mcclComm* comm, void* userbuff, size_t size, int peerRank, int* regFlag, void** regAddr, struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue) {
  mcclResult_t ret = mcclSuccess;
  uintptr_t offset = 0;
  uintptr_t* peerRmtAddrs = NULL;

  *regFlag = 0;
  if (comm->planner.persistent && mcclParamGraphRegister()) {
    mcclIpcGraphRegisterBuffer(comm, userbuff, size, &peerRank, 1, MCCL_IPC_SENDRECV, regFlag, &offset, &peerRmtAddrs, reinterpret_cast<void*>(cleanupQueue), NULL);
  }
  if (*regFlag == 0 && mcclParamLocalRegister()) {
    mcclIpcLocalRegisterBuffer(comm, userbuff, size, &peerRank, 1, MCCL_IPC_SENDRECV, regFlag, &offset, &peerRmtAddrs);
  }

  if (*regFlag)
    *regAddr = (void*)((uintptr_t)peerRmtAddrs + offset);
  return ret;
}
