/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "argcheck.h" // Need some checks here since we access comm
#include "mccl.h"
#include "comm.h"
#include "net.h"
#include "register.h"
#include "transport.h"
#include "group.h"

MCCL_PARAM(LocalRegister, "LOCAL_REGISTER", 1);

mcclResult_t mcclRegLocalIsValid(struct mcclReg *reg, bool *isValid) {
  if (reg && isValid) {
    if (reg->localRefs)
      *isValid = true;
    else
      *isValid = false;
  }
  return mcclSuccess;
}

mcclResult_t mcclRegister(struct mcclComm* comm, void* data, size_t size, bool isGraph, void** handle) {
  MCCLCHECK(CommCheck(comm, "mcclCommRegister", "comm"));
  struct mcclRegCache* cache = &comm->regCache;
  uintptr_t pageSize = cache->pageSize;
  uintptr_t begAddr = (uintptr_t)data & -pageSize;
  uintptr_t endAddr = ((uintptr_t)data + size + pageSize-1) & -pageSize;

  if (comm->checkPointers) MCCLCHECK(MusaPtrCheck(data, comm, "buff", "mcclCommRegister"));
  INFO(MCCL_REG, "register comm %p buffer %p size %zi", comm, data, size);

  for (int slot=0; /*true*/; slot++) {
    if ((slot == cache->population) || (begAddr < cache->slots[slot]->begAddr)) {
      if (cache->population == cache->capacity) { // must grow cache
        cache->capacity = cache->capacity < 32 ? 32 : 2*cache->capacity;
        MCCLCHECK(mcclRealloc(&cache->slots, cache->population, cache->capacity));
      }
      memmove(cache->slots+slot+1, cache->slots+slot, (cache->population-slot)*sizeof(struct mcclReg*));
      MCCLCHECK(mcclCalloc(cache->slots+slot, 1));
      struct mcclReg* regSlot = cache->slots[slot];
      regSlot->begAddr = begAddr;
      regSlot->endAddr = endAddr;
      if (isGraph) regSlot->graphRefs = 1;
      else regSlot->localRefs = 1;
      cache->population += 1;
      *handle = regSlot;
      goto exit;
    } else if ((cache->slots[slot]->begAddr <= begAddr) &&
               (cache->slots[slot]->endAddr >= endAddr)) {
      if (isGraph) cache->slots[slot]->graphRefs++;
      else cache->slots[slot]->localRefs++;
      *handle = cache->slots[slot];
      goto exit;
    }
  }

exit:
  return mcclSuccess;
}

static mcclResult_t regCleanup(struct mcclComm* comm, struct mcclReg* reg) {
  if (reg->state & NET_REG_COMPLETE) {
    struct mcclRegNetHandles* netHandle = reg->netHandleHead;
    struct mcclRegNetHandles* netHandlePrev;
    while(netHandle) {
      if (mcclNetDeregBuffer(comm, netHandle->proxyConn, netHandle->handle) != mcclSuccess) {
        WARN("rank %d deregister NET buffer handle %p proxy rank %d failed\n", comm->rank, netHandle->handle, netHandle->proxyConn->rank);
      }
      netHandlePrev = netHandle;
      netHandle = netHandle->next;
      free(netHandlePrev);
    }
  }
  if (reg->state & MTLS_REG_COMPLETE) {
    if (mcclMtlsDeregBuffer(comm, &reg->mcHandle, reg->regAddr, reg->dev, reg->regUCSize, reg->regMCSize) != mcclSuccess) {
      WARN("rank %d deregister MTLS buffer %p dev %d ucsize %ld mcsize %ld failed", comm->rank, (void*)reg->regAddr, reg->dev, reg->regUCSize, reg->regMCSize);
    }
    reg->regAddr = (MUdeviceptr)NULL;
  }
  if (reg->state & COLLNET_REG_COMPLETE) {
    if (mcclCollnetDeregBuffer(comm, reg->collnetProxyconn, reg->collnetHandle) != mcclSuccess) {
      WARN("rank %d deregister COLLNET buffer handle %p proxy rank %d failed", comm->rank, reg->collnetHandle, reg->collnetProxyconn->rank);
    }
  }
  if (reg->state & IPC_REG_COMPLETE) {
    for (int i = 0; i < MCCL_MAX_LOCAL_RANKS; ++i)
      if (reg->ipcInfos[i]) {
        if (mcclIpcDeregBuffer(comm, reg->ipcInfos[i]) != mcclSuccess) {
          WARN("rank %d deregister IPC buffer %p peerRank %d failed", comm->rank, reg->ipcInfos[i]->baseAddr, reg->ipcInfos[i]->peerRank);
        }
        free(reg->ipcInfos[i]);
      }
    if (reg->regIpcAddrs.hostPeerRmtAddrs) free(reg->regIpcAddrs.hostPeerRmtAddrs);
    if (reg->regIpcAddrs.devPeerRmtAddrs) MCCLCHECK(mcclMusaFree(reg->regIpcAddrs.devPeerRmtAddrs));
  }
  return mcclSuccess;
}

mcclResult_t mcclRegCleanup(struct mcclComm* comm) {
  struct mcclRegCache* cache = &comm->regCache;
  for (int i = 0; i < cache->population; i++) {
    struct mcclReg* reg = cache->slots[i];
    INFO(MCCL_INIT, "Cleanup buffer %p pages %lx", (void*)reg->begAddr, (reg->endAddr-reg->begAddr)/cache->pageSize);
    MCCLCHECK(regCleanup(comm, reg));
    free(reg);
  }
  free(cache->slots);
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommRegister, const mcclComm_t comm, void* buff, size_t size, void** handle);
mcclResult_t mcclCommRegister(const mcclComm_t comm, void* buff, size_t size, void** handle) {
  if (!mcclParamLocalRegister() || mcclP2pUsesMemcpy()) {
    *handle = NULL;
    INFO(MCCL_REG, "Skipping registration for buffer %p size %zi (LocalRegister=%ld, P2pUsesMemcpy=%d)",
         buff, size, mcclParamLocalRegister(), mcclP2pUsesMemcpy());
  } else {
    MCCLCHECK(mcclRegister(comm, buff, size, false, handle));
  }
  return mcclSuccess;
}

mcclResult_t mcclCommGraphRegister(const mcclComm_t comm, void* buff, size_t size, void** handle) {
  if (mcclP2pUsesMemcpy()) {
    *handle = NULL;
    INFO(MCCL_REG, "Skipping graph registration for buffer %p size %zi (P2pUsesMemcpy=%d)",
         buff, size, mcclP2pUsesMemcpy());
  } else {
    MCCLCHECK(mcclRegister(comm, buff, size, true, handle));
  }
  return mcclSuccess;
}

static mcclResult_t commDeregister(struct mcclComm *comm, bool isGraph, struct mcclReg* reg) {
  MCCLCHECK(CommCheck(comm, "mcclCommRegister", "comm"));
  struct mcclRegCache* cache = &comm->regCache;
  int slot;
  int saveDev;
  if (reg == NULL) goto exit;
  MUSACHECK(musaGetDevice(&saveDev));
  MUSACHECK(musaSetDevice(comm->musaDev));
  for (slot = 0; slot < cache->population && cache->slots[slot] != reg; slot++);
  if (slot == cache->population) {
    WARN("Deregister: Could not find handle");
    return mcclInvalidUsage;
  }
  if (isGraph) --reg->graphRefs;
  else --reg->localRefs;
  if (reg->localRefs || reg->graphRefs) return mcclSuccess;
  MCCLCHECK(regCleanup(comm, reg));
  free(reg);
  memmove(cache->slots + slot, cache->slots + slot + 1, (cache->population - slot - 1) * sizeof(struct mcclReg*));
  cache->population -= 1;
  MUSACHECK(musaSetDevice(saveDev));
exit:
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommDeregister, const mcclComm_t comm, void* handle);
mcclResult_t mcclCommDeregister(const mcclComm_t comm, void *handle) {
  MCCLCHECK(commDeregister(comm, false, (struct mcclReg*)handle));
  return mcclSuccess;
}

mcclResult_t mcclCommGraphDeregister(const mcclComm_t comm, struct mcclReg *handle) {
  MCCLCHECK(commDeregister(comm, true, handle));
  return mcclSuccess;
}
