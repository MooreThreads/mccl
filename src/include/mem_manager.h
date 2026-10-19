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

#ifndef MCCL_MEM_MANAGER_H_
#define MCCL_MEM_MANAGER_H_

#include "mccl.h"
#include "p2p.h"

#include <stdint.h>
#include <pthread.h>

#ifdef __cplusplus
extern "C" {
#endif

struct mcclComm;

#define MCCL_MEM_EXPORT_PEERS_INIT 8

typedef enum {
  mcclMemPersist = 0,
  mcclMemScratch = 1,
  mcclMemOffload = 2
} mcclMemType_t;

typedef enum {
  mcclDynMemStateActive = 0,
  mcclDynMemStateSuspending = 1,
  mcclDynMemStateReleased = 2,
  mcclDynMemStateResuming = 3
} mcclDynMemState_t;

typedef enum {
  mcclMemManagerActive = 0,
  mcclMemManagerSuspending = 1,
  mcclMemManagerReleased = 2,
  mcclMemManagerResuming = 3,
  mcclMemManagerError = 4
} mcclMemManagerState_t;

typedef struct mcclDynMemLocalDesc {
  mcclMuDesc shareableHandle;
  bool shareableHandleValid;
  int numExportedPeers;
  int exportedPeersCapacity;
  int* exportedPeerRanks;
} mcclDynMemLocalDesc;

typedef struct mcclDynMemImportDesc {
  int ownerRank;
  int ownerDev;
  void* ownerPtr;
} mcclDynMemImportDesc;

typedef struct mcclDynMemEntry {
  void* ptr;
  size_t size;
  int refCount;
  MUmemGenericAllocationHandle handle;
  MUmemAllocationHandleType handleType;
  mcclMemType_t memType;
  mcclDynMemState_t state;
  int musaDev;
  void* cpuBackup;
  bool isMapped;
  bool isImportedFromPeer;
  union {
    mcclDynMemLocalDesc local;
    mcclDynMemImportDesc imported;
  } desc;
  struct mcclDynMemEntry* next;
} mcclDynMemEntry;

typedef struct mcclMemManager {
  mcclDynMemEntry* entries;
  int numEntries;
  pthread_mutex_t lock;
  mcclMemManagerState_t state;
  int initialized;

  uint64_t totalPersist;
  uint64_t totalPersistImported;
  uint64_t totalScratch;
  uint64_t totalScratchImported;
  uint64_t totalOffload;
  uint64_t totalOffloadImported;
  uint64_t cpuBackupUsage;

  int commMusaDev;
} mcclMemManager;

mcclResult_t mcclMemManagerInit(struct mcclComm* comm);
mcclResult_t mcclMemManagerEnsureInit(struct mcclComm* comm);
mcclResult_t mcclMemManagerDestroy(struct mcclComm* comm);

mcclResult_t mcclMemTrack(
  struct mcclMemManager* manager,
  void* ptr,
  size_t size,
  MUmemGenericAllocationHandle handle,
  MUmemAllocationHandleType handleType,
  mcclMemType_t memType
);

mcclResult_t mcclMemTrackImportFromPeer(
  struct mcclMemManager* manager,
  void* ptr,
  size_t size,
  MUmemGenericAllocationHandle handle,
  MUmemAllocationHandleType handleType,
  mcclMemType_t memType,
  int ownerRank,
  int ownerDev,
  void* ownerPtr
);

mcclResult_t mcclMemUntrack(struct mcclMemManager* manager, void* ptr, size_t size);
mcclResult_t mcclDynMemMarkExportToPeer(struct mcclMemManager* manager, void* ptr, int peerRank);
mcclResult_t mcclCommMemSuspend(struct mcclComm* comm);
mcclResult_t mcclCommMemResume(struct mcclComm* comm);

#ifdef __cplusplus
}
#endif

#endif
