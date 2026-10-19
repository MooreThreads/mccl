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

#include "mem_manager.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <musa.h>
#include <musa_runtime.h>

#include "alloc.h"
#include "argcheck.h"
#include "bootstrap.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "mttx.h"
#include "param.h"
#include "proxy.h"
#include "transport.h"
#include "utils.h"

MCCL_PARAM(MemManagerDisable, "DISABLE_MEM_MANAGER", 0);

struct mcclDynMemP2pHandleInfo {
  void* ptr;
  int ownerRank;
  int ownerDev;
  size_t size;
  mcclMemType_t memType;
  int handleType;
  uint64_t handleData;
  mcclMuDesc handleDesc;
};

namespace {

constexpr int kMemManagerBarrierP2pExchange = 0xFEED;

class PthreadMutexGuard {
 public:
  explicit PthreadMutexGuard(pthread_mutex_t* mutex)
      : mutex_(mutex), locked_(false), status_(mcclSuccess) {
    int ret = pthread_mutex_lock(mutex_);
    if (ret != 0) {
      MCCL_ERROR_EVENT(MCCL_DOMAIN_THREAD,
                       "pthread_mutex_lock failed mutex=%p ret=%d(%s)",
                       mutex_, ret, strerror(ret));
      status_ = mcclSystemError;
      return;
    }
    locked_ = true;
  }

  ~PthreadMutexGuard() {
    if (!locked_) return;
    int ret = pthread_mutex_unlock(mutex_);
    if (ret != 0) {
      WARN("Call to pthread_mutex_unlock failed: %s", strerror(ret));
    }
  }

  mcclResult_t status() const { return status_; }

 private:
  pthread_mutex_t* mutex_;
  bool locked_;
  mcclResult_t status_;
};

static const char* mcclMuErrorString(MUresult result) {
  const char* errStr = "unknown";
  (void)pfn_muGetErrorString(result, &errStr);
  return errStr;
}

static const char* mcclMemManagerStateString(mcclMemManagerState_t state) {
  switch (state) {
    case mcclMemManagerActive:
      return "active";
    case mcclMemManagerSuspending:
      return "suspending";
    case mcclMemManagerReleased:
      return "released";
    case mcclMemManagerResuming:
      return "resuming";
    case mcclMemManagerError:
      return "error";
    default:
      return "unknown";
  }
}

struct mcclMemManagerSuspendOp {
  mcclDynMemEntry* entry;
  void* ptr;
  size_t size;
  MUmemGenericAllocationHandle oldHandle;
  mcclMemType_t memType;
  bool isImportedFromPeer;
  void* cpuBackup;
  bool backupReady;
  bool unmapped;
  bool released;
};

struct mcclMemManagerResumeLocalOp {
  mcclDynMemEntry* entry;
  void* ptr;
  size_t size;
  int musaDev;
  MUmemAllocationHandleType handleType;
  mcclMemType_t memType;
  int exportedPeerCount;
  int* exportedPeerRanks;
  MUmemGenericAllocationHandle newHandle;
  mcclMuDesc shareableHandle;
  bool shareableHandleValid;
  bool completed;
};

struct mcclMemManagerResumePeerOp {
  mcclDynMemEntry* entry;
  void* ptr;
  size_t size;
  int ownerRank;
  int ownerDev;
  void* ownerPtr;
  mcclMemType_t memType;
  MUmemGenericAllocationHandle newHandle;
  bool completed;
};

static bool mcclMemTypeIsValid(mcclMemType_t memType) {
  return memType == mcclMemPersist || memType == mcclMemScratch ||
         memType == mcclMemOffload;
}

static mcclResult_t addSizeChecked(uint64_t* value, size_t delta,
                                   const char* counterName, void* ptr) {
  uint64_t newValue = 0;
  if (__builtin_add_overflow(*value, (uint64_t)delta, &newValue)) {
    WARN("MemManager: %s overflow for ptr=%p current=%llu delta=%zu",
         counterName, ptr, (unsigned long long)*value, delta);
    return mcclInternalError;
  }
  *value = newValue;
  return mcclSuccess;
}

static void subSizeSaturating(uint64_t* value, size_t delta,
                              const char* counterName, void* ptr) {
  uint64_t newValue = 0;
  if (__builtin_sub_overflow(*value, (uint64_t)delta, &newValue)) {
    WARN("MemManager: %s underflow for ptr=%p current=%llu delta=%zu",
         counterName, ptr, (unsigned long long)*value, delta);
    *value = 0;
    return;
  }
  *value = newValue;
}

static mcclResult_t checkedRangeEnd(void* ptr, size_t size, uintptr_t* endOut) {
  uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
  if (__builtin_add_overflow(begin, (uintptr_t)size, endOut)) {
    WARN("MemManager: tracked range overflow for ptr=%p size=%zu", ptr, size);
    return mcclInvalidArgument;
  }
  return mcclSuccess;
}

static void closeIfOpen(int* fd) {
  if (*fd >= 0) {
    (void)close(*fd);
    *fd = -1;
  }
}

static mcclResult_t unmapTrackedPtr(void* ptr, size_t size, const char* context) {
  MUresult err = MUPFN(muMemUnmap)((MUdeviceptr)ptr, size);
  if (err != MUSA_SUCCESS) {
    WARN("MemManager: %s muMemUnmap failed for ptr=%p size=%zu: %d '%s'",
         context, ptr, size, err, mcclMuErrorString(err));
    return mcclUnhandledMusaError;
  }
  return mcclSuccess;
}

static mcclResult_t releaseTrackedHandle(MUmemGenericAllocationHandle handle, void* ptr, size_t size,
                                         const char* context) {
  if (handle == 0) return mcclSuccess;
  MUresult err = MUPFN(muMemRelease)(handle);
  if (err != MUSA_SUCCESS) {
    WARN("MemManager: %s muMemRelease failed for ptr=%p size=%zu handle=%llu: %d '%s'",
         context, ptr, size, (unsigned long long)handle, err, mcclMuErrorString(err));
    return mcclUnhandledMusaError;
  }
  return mcclSuccess;
}

static void mcclMemManagerCleanupEntry(mcclDynMemEntry* entry) {
  if (entry == nullptr) return;

  bool needsManagedCleanup =
      entry->isImportedFromPeer || entry->memType != mcclMemPersist;
  if (needsManagedCleanup && entry->isMapped) {
    (void)unmapTrackedPtr(entry->ptr, entry->size, "destroy tracked entry");
    entry->isMapped = false;
  }
  if (needsManagedCleanup && entry->handle != 0) {
    (void)releaseTrackedHandle(entry->handle, entry->ptr, entry->size,
                               "destroy tracked entry");
    entry->handle = 0;
  }

  if (entry->cpuBackup != nullptr) {
    mcclMusaHostFree(entry->cpuBackup);
    entry->cpuBackup = nullptr;
  }

  if (!entry->isImportedFromPeer &&
      entry->desc.local.exportedPeerRanks != nullptr) {
    free(entry->desc.local.exportedPeerRanks);
    entry->desc.local.exportedPeerRanks = nullptr;
  }
}

static void mcclMemManagerFreeEntryList(mcclDynMemEntry* entry) {
  while (entry != nullptr) {
    mcclDynMemEntry* next = entry->next;
    mcclMemManagerCleanupEntry(entry);
    free(entry);
    entry = next;
  }
}

static mcclResult_t mcclMemManagerAccumulateStat(uint64_t* total, uint64_t value,
                                                 const char* counterName) {
  return addSizeChecked(total, value, counterName, nullptr);
}

static void mcclMemManagerSetErrorBestEffort(mcclMemManager* manager) {
  if (manager == nullptr) return;
  PthreadMutexGuard lock(&manager->lock);
  if (lock.status() == mcclSuccess) manager->state = mcclMemManagerError;
}

static mcclResult_t mcclMemManagerPropagateCollectiveResult(
    struct mcclComm* comm, mcclMemManager* manager, mcclResult_t localRet,
    const char* phase) {
  if (localRet != mcclSuccess &&
      (comm == nullptr || comm->bootstrap == nullptr || comm->nRanks <= 1)) {
    mcclMemManagerSetErrorBestEffort(manager);
    return localRet;
  }
  if (comm == nullptr || comm->bootstrap == nullptr || comm->nRanks <= 1) {
    return localRet;
  }

  int* allStatus = nullptr;
  mcclResult_t ret = mcclCalloc(&allStatus, comm->nRanks);
  if (ret != mcclSuccess) {
    mcclMemManagerSetErrorBestEffort(manager);
    return ret;
  }

  allStatus[comm->rank] = (int)localRet;
  ret = bootstrapAllGather(comm->bootstrap, allStatus, sizeof(int));
  if (ret != mcclSuccess) {
    free(allStatus);
    mcclMemManagerSetErrorBestEffort(manager);
    return ret;
  }

  mcclResult_t globalRet = localRet;
  int failedRank = -1;
  for (int r = 0; r < comm->nRanks; ++r) {
    if (allStatus[r] == (int)mcclSuccess) continue;
    if (failedRank == -1) failedRank = r;
    if (globalRet == mcclSuccess) globalRet = (mcclResult_t)allStatus[r];
  }
  free(allStatus);

  if (globalRet != mcclSuccess) {
    WARN("MemManager: rank %d observed %s failure from rank %d: %d",
         comm->rank, phase, failedRank, globalRet);
    mcclMemManagerSetErrorBestEffort(manager);
  }
  return globalRet;
}

}  // namespace

static inline int loadInt(int* value) {
  return __atomic_load_n(value, __ATOMIC_ACQUIRE);
}

static mcclResult_t mcclMuMemMapAndSetAccess(void* ptr, size_t size, MUmemGenericAllocationHandle handle, int musaDev) {
  MUmemAccessDesc accessDesc = {};
  MUCHECK(muMemMap((MUdeviceptr)ptr, size, 0, handle, 0));
  accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = musaDev;
  accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  MUCHECK(muMemSetAccess((MUdeviceptr)ptr, size, &accessDesc, 1));
  return mcclSuccess;
}

mcclResult_t mcclMemManagerInit(struct mcclComm* comm) {
  if (mcclParamMemManagerDisable()) return mcclSuccess;
  if (comm == nullptr) return mcclInvalidArgument;
  if (comm->memManager != nullptr) return mcclSuccess;

  mcclMemManager* mgr;
  MCCLCHECK(mcclCalloc(&mgr, 1));
  int pthreadRet = pthread_mutex_init(&mgr->lock, nullptr);
  if (pthreadRet != 0) {
    MCCL_ERROR_EVENT(MCCL_DOMAIN_THREAD,
                     "pthread_mutex_init failed mutex=%p rank=%d device=%d ret=%d(%s)",
                     &mgr->lock, comm->rank, comm->musaDev, pthreadRet, strerror(pthreadRet));
    free(mgr);
    return mcclSystemError;
  }

  mgr->commMusaDev = comm->musaDev;
  __atomic_store_n(&mgr->initialized, 1, __ATOMIC_RELEASE);
  comm->memManager = mgr;

  INFO(MCCL_ALLOC, "MemManager: initialized for device %d", comm->musaDev);
  return mcclSuccess;
}

mcclResult_t mcclMemManagerEnsureInit(struct mcclComm* comm) {
  if (mcclParamMemManagerDisable()) return mcclSuccess;
  if (comm == nullptr) return mcclInvalidArgument;
  if (comm->memManager != nullptr) return mcclSuccess;
  return mcclMemManagerInit(comm);
}

mcclResult_t mcclMemManagerDestroy(struct mcclComm* comm) {
  if (mcclParamMemManagerDisable()) return mcclSuccess;
  if (comm == nullptr) return mcclInvalidArgument;
  if (comm->memManager == nullptr) return mcclSuccess;

  mcclResult_t ret = mcclSuccess;
  mcclMemManager* mgr = comm->memManager;
  if (!loadInt(&mgr->initialized)) {
    comm->memManager = nullptr;
    return mcclSuccess;
  }

  mcclDynMemEntry* entries = nullptr;
  {
    // Communicator destroy is expected to serialize all remaining mem-manager
    // users. Grab the lock so new work observes the shutdown state before we
    // detach the tracked entries for cleanup.
    PthreadMutexGuard lock(&mgr->lock);
    if (lock.status() != mcclSuccess) {
      ret = lock.status();
    } else {
      __atomic_store_n(&mgr->initialized, 0, __ATOMIC_RELEASE);
      mgr->state = mcclMemManagerError;
      entries = mgr->entries;
      mgr->entries = nullptr;
      mgr->numEntries = 0;
    }
  }

  mcclMemManagerFreeEntryList(entries);

  int pthreadRet = pthread_mutex_destroy(&mgr->lock);
  if (pthreadRet != 0) {
    WARN("Call to pthread_mutex_destroy failed: %s", strerror(pthreadRet));
    ret = mcclSystemError;
  }
  free(mgr);
  comm->memManager = nullptr;

  INFO(MCCL_ALLOC, "MemManager: destroyed");
  return ret;
}

static mcclResult_t mcclMemTrackInternal(
  struct mcclMemManager* manager,
  void* ptr,
  size_t size,
  MUmemGenericAllocationHandle handle,
  MUmemAllocationHandleType handleType,
  mcclMemType_t memType,
  bool isImportedFromPeer,
  int ownerRank,
  int ownerDev,
  void* ownerPtr
) {
  mcclResult_t ret = mcclSuccess;
  if (mcclParamMemManagerDisable()) return mcclSuccess;
  if (manager == nullptr || ptr == nullptr) return mcclInternalError;
  if (size == 0) {
    WARN("MemManager: cannot track zero-sized range for ptr=%p", ptr);
    return mcclInvalidArgument;
  }
  if (!mcclMemTypeIsValid(memType)) {
    WARN("MemManager: invalid memType=%d for ptr=%p size=%zu", memType, ptr,
         size);
    return mcclInvalidArgument;
  }
  if (!loadInt(&manager->initialized)) {
    WARN("MemManager: cannot track ptr=%p, manager is not initialized", ptr);
    return mcclInternalError;
  }

  uintptr_t newRangeEnd = 0;
  MCCLCHECK(checkedRangeEnd(ptr, size, &newRangeEnd));

  mcclDynMemEntry* entry = nullptr;
  MCCLCHECK(mcclCalloc(&entry, 1));

  entry->ptr = ptr;
  entry->size = size;
  entry->handle = handle;
  entry->handleType = handleType;
  entry->memType = memType;
  entry->state = mcclDynMemStateActive;
  entry->musaDev = manager->commMusaDev;
  entry->isMapped = true;
  entry->isImportedFromPeer = isImportedFromPeer;

  if (isImportedFromPeer) {
    entry->desc.imported.ownerRank = ownerRank;
    entry->desc.imported.ownerDev = ownerDev;
    entry->desc.imported.ownerPtr = ownerPtr;
  } else {
    entry->desc.local.shareableHandleValid = false;
    entry->desc.local.numExportedPeers = 0;
    entry->desc.local.exportedPeersCapacity = 0;
    entry->desc.local.exportedPeerRanks = nullptr;
  }

  {
    PthreadMutexGuard lock(&manager->lock);
    mcclResult_t lockRet = lock.status();
    if (lockRet != mcclSuccess) {
      free(entry);
      return lockRet;
    }

    if (manager->state != mcclMemManagerActive) {
      WARN("MemManager: cannot track ptr=%p while manager state is %s",
           ptr, mcclMemManagerStateString(manager->state));
      free(entry);
      return mcclInvalidUsage;
    }

    for (mcclDynMemEntry* existing = manager->entries; existing != nullptr;
         existing = existing->next) {
      uintptr_t existingRangeEnd = 0;
      MCCLCHECKGOTO(
          checkedRangeEnd(existing->ptr, existing->size, &existingRangeEnd),
          ret, fail);
      bool exactMatch = existing->ptr == ptr && existing->size == size;
      if (!exactMatch &&
          reinterpret_cast<uintptr_t>(ptr) < existingRangeEnd &&
          reinterpret_cast<uintptr_t>(existing->ptr) < newRangeEnd) {
        WARN("MemManager: overlapping track range ptr=%p size=%zu conflicts "
             "with existing ptr=%p size=%zu",
             ptr, size, existing->ptr, existing->size);
        ret = mcclInvalidUsage;
        goto fail;
      }
      if (!exactMatch) {
        continue;
      }
      if (existing->memType != memType ||
          existing->isImportedFromPeer != isImportedFromPeer ||
          (isImportedFromPeer &&
           (existing->desc.imported.ownerRank != ownerRank ||
            existing->desc.imported.ownerDev != ownerDev ||
            existing->desc.imported.ownerPtr != ownerPtr))) {
        WARN("MemManager: conflicting track for ptr=%p size=%zu existing type=%d "
             "imported=%d new type=%d imported=%d",
             ptr, size, existing->memType, existing->isImportedFromPeer,
             memType, isImportedFromPeer);
        free(entry);
        return mcclInvalidUsage;
      }
      if (existing->refCount == INT_MAX) {
        WARN("MemManager: refCount overflow for ptr=%p size=%zu type=%d "
             "imported=%d",
             ptr, size, memType, isImportedFromPeer);
        free(entry);
        return mcclInternalError;
      }
      existing->refCount += 1;
      free(entry);
      TRACE(MCCL_ALLOC,
            "MemManager: re-track ptr=%p size=%zu type=%d imported=%d ref=%d",
            ptr, size, memType, isImportedFromPeer, existing->refCount);
      return mcclSuccess;
    }

    if (isImportedFromPeer) {
      if (memType == mcclMemPersist) {
        MCCLCHECKGOTO(addSizeChecked(&manager->totalPersistImported, size, "totalPersistImported", ptr), ret, fail);
      } else if (memType == mcclMemScratch) {
        MCCLCHECKGOTO(addSizeChecked(&manager->totalScratchImported, size, "totalScratchImported", ptr), ret, fail);
      } else if (memType == mcclMemOffload) {
        MCCLCHECKGOTO(addSizeChecked(&manager->totalOffloadImported, size, "totalOffloadImported", ptr), ret, fail);
      }
    } else {
      if (memType == mcclMemPersist) {
        MCCLCHECKGOTO(addSizeChecked(&manager->totalPersist, size, "totalPersist", ptr), ret, fail);
      } else if (memType == mcclMemScratch) {
        MCCLCHECKGOTO(addSizeChecked(&manager->totalScratch, size, "totalScratch", ptr), ret, fail);
      } else if (memType == mcclMemOffload) {
        MCCLCHECKGOTO(addSizeChecked(&manager->totalOffload, size, "totalOffload", ptr), ret, fail);
      }
    }

    entry->next = manager->entries;
    manager->entries = entry;
    manager->numEntries++;
    entry->refCount = 1;
  }

  TRACE(MCCL_ALLOC, "MemManager: track ptr=%p size=%zu type=%d imported=%d entries=%d",
        ptr, size, memType, isImportedFromPeer, manager->numEntries);
  return mcclSuccess;

fail:
  free(entry);
  return ret;
}

mcclResult_t mcclMemTrack(
  struct mcclMemManager* manager,
  void* ptr,
  size_t size,
  MUmemGenericAllocationHandle handle,
  MUmemAllocationHandleType handleType,
  mcclMemType_t memType
) {
  return mcclMemTrackInternal(manager, ptr, size, handle, handleType, memType, false, -1, -1, nullptr);
}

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
) {
  return mcclMemTrackInternal(manager, ptr, size, handle, handleType, memType, true, ownerRank, ownerDev, ownerPtr);
}

mcclResult_t mcclMemUntrack(struct mcclMemManager* manager, void* ptr, size_t size) {
  if (mcclParamMemManagerDisable()) return mcclSuccess;
  if (manager == nullptr || ptr == nullptr) return mcclInternalError;
  if (!loadInt(&manager->initialized)) {
    WARN("MemManager: cannot untrack ptr=%p, manager is not initialized", ptr);
    return mcclInternalError;
  }

  size_t entrySize = 0;
  bool ptrMatchedWrongSize = false;
  mcclResult_t ret = mcclSuccess;

  {
    PthreadMutexGuard lock(&manager->lock);
    MCCLCHECK(lock.status());
    if (manager->state == mcclMemManagerError ||
        manager->state == mcclMemManagerSuspending ||
        manager->state == mcclMemManagerResuming) {
      WARN("MemManager: cannot untrack ptr=%p while manager state is %s",
           ptr, mcclMemManagerStateString(manager->state));
      return mcclInvalidUsage;
    }
    mcclDynMemEntry* prev = nullptr;
    mcclDynMemEntry* entry = manager->entries;
    while (entry != nullptr) {
      if (entry->ptr != ptr) {
        prev = entry;
        entry = entry->next;
        continue;
      }
      if (entry->size != size) {
        ptrMatchedWrongSize = true;
        prev = entry;
        entry = entry->next;
        continue;
      }

      if (entry->refCount > 1) {
        entry->refCount -= 1;
        TRACE(MCCL_ALLOC,
              "MemManager: decrement track ref ptr=%p size=%zu ref=%d", ptr,
              entry->size, entry->refCount);
        return mcclSuccess;
      }
      if (prev == nullptr) {
        manager->entries = entry->next;
      } else {
        prev->next = entry->next;
      }
      manager->numEntries--;

      entrySize = entry->size;
      if (entry->isImportedFromPeer) {
        if (entry->memType == mcclMemPersist) subSizeSaturating(&manager->totalPersistImported, entrySize, "totalPersistImported", ptr);
        if (entry->memType == mcclMemScratch) subSizeSaturating(&manager->totalScratchImported, entrySize, "totalScratchImported", ptr);
        if (entry->memType == mcclMemOffload) subSizeSaturating(&manager->totalOffloadImported, entrySize, "totalOffloadImported", ptr);
      } else {
        if (entry->memType == mcclMemPersist) subSizeSaturating(&manager->totalPersist, entrySize, "totalPersist", ptr);
        if (entry->memType == mcclMemScratch) subSizeSaturating(&manager->totalScratch, entrySize, "totalScratch", ptr);
        if (entry->memType == mcclMemOffload) subSizeSaturating(&manager->totalOffload, entrySize, "totalOffload", ptr);
      }
      if (entry->cpuBackup != nullptr) {
        subSizeSaturating(&manager->cpuBackupUsage, entry->size,
                          "cpuBackupUsage", ptr);
      }
      mcclMemManagerCleanupEntry(entry);
      free(entry);
      break;
    }

    if (entrySize > 0) {
      TRACE(MCCL_ALLOC, "MemManager: untrack ptr=%p size=%zu entries=%d", ptr, entrySize, manager->numEntries);
    } else {
      if (ptrMatchedWrongSize) {
        WARN("MemManager: cannot untrack ptr=%p, size mismatch passed=%zu",
             ptr, size);
      } else {
        WARN("MemManager: cannot untrack ptr=%p, entry not found", ptr);
      }
      ret = mcclInternalError;
    }
  }

  return ret;
}

mcclResult_t mcclDynMemMarkExportToPeer(struct mcclMemManager* manager, void* ptr, int peerRank) {
  if (mcclParamMemManagerDisable()) return mcclSuccess;
  if (manager == nullptr || ptr == nullptr) return mcclInternalError;
  if (!loadInt(&manager->initialized)) {
    WARN("MemManager: cannot mark export ptr=%p, manager is not initialized", ptr);
    return mcclInternalError;
  }

  PthreadMutexGuard lock(&manager->lock);
  MCCLCHECK(lock.status());
  if (manager->state != mcclMemManagerActive) {
    WARN("MemManager: cannot mark export ptr=%p while manager state is %s",
         ptr, mcclMemManagerStateString(manager->state));
    return mcclInvalidUsage;
  }
  mcclDynMemEntry* entry = manager->entries;
  while (entry != nullptr && entry->ptr != ptr) entry = entry->next;
  if (entry == nullptr) {
    WARN("MemManager: cannot mark export ptr=%p, entry not found", ptr);
    return mcclInternalError;
  }
  if (entry->isImportedFromPeer) {
    WARN("MemManager: cannot mark imported buffer ptr=%p as exported", ptr);
    return mcclInternalError;
  }
  for (int i = 0; i < entry->desc.local.numExportedPeers; ++i) {
    if (entry->desc.local.exportedPeerRanks[i] == peerRank) return mcclSuccess;
  }
  if (entry->desc.local.numExportedPeers >= entry->desc.local.exportedPeersCapacity) {
    int oldCapacity = entry->desc.local.exportedPeersCapacity;
    int newCapacity = oldCapacity == 0 ? MCCL_MEM_EXPORT_PEERS_INIT : oldCapacity * 2;
    MCCLCHECK(mcclRealloc(&entry->desc.local.exportedPeerRanks, oldCapacity, newCapacity));
    entry->desc.local.exportedPeersCapacity = newCapacity;
  }
  entry->desc.local.exportedPeerRanks[entry->desc.local.numExportedPeers++] = peerRank;
  return mcclSuccess;
}

static mcclResult_t mcclMemManagerSuspendLocalEntries(
    struct mcclComm* comm, struct mcclMemManager* manager,
    uint64_t* releasedScratch, uint64_t* releasedOffload,
    uint64_t* releasedPeerImport, int* releasedCount, int* peerImportCount,
    bool* partialProgress) {
  mcclResult_t ret = mcclSuccess;
  mcclMemManagerSuspendOp* ops = nullptr;
  int opCount = 0;

  {
    PthreadMutexGuard lock(&manager->lock);
    MCCLCHECKGOTO(lock.status(), ret, fail);

    if (manager->state != mcclMemManagerActive) {
      WARN("MemManager: rank %d cannot suspend while manager state is %s",
           comm->rank, mcclMemManagerStateString(manager->state));
      ret = mcclInvalidUsage;
      goto fail;
    }

    if (manager->numEntries > 0) {
      MCCLCHECKGOTO(mcclCalloc(&ops, manager->numEntries), ret, fail);
    }
    manager->state = mcclMemManagerSuspending;

    for (mcclDynMemEntry* entry = manager->entries; entry != nullptr;
         entry = entry->next) {
      if (entry->memType == mcclMemPersist ||
          entry->state != mcclDynMemStateActive) {
        continue;
      }

      entry->state = mcclDynMemStateSuspending;
      ops[opCount].entry = entry;
      ops[opCount].ptr = entry->ptr;
      ops[opCount].size = entry->size;
      ops[opCount].oldHandle = entry->handle;
      ops[opCount].memType = entry->memType;
      ops[opCount].isImportedFromPeer = entry->isImportedFromPeer;
      opCount++;
    }
  }

  for (int i = 0; i < opCount; ++i) {
    mcclMemManagerSuspendOp* op = &ops[i];

    if (!op->isImportedFromPeer && op->memType == mcclMemOffload) {
      MCCLCHECKGOTO(mcclMusaHostCalloc((char**)&op->cpuBackup, op->size), ret,
                    commit);
      musaError_t err = musaMemcpy(op->cpuBackup, op->ptr, op->size,
                                   musaMemcpyDeviceToHost);
      if (err != musaSuccess) {
        WARN("MemManager: failed to offload ptr=%p: %s", op->ptr,
             musaGetErrorString(err));
        mcclMusaHostFree(op->cpuBackup);
        op->cpuBackup = nullptr;
        ret = mcclUnhandledMusaError;
        goto commit;
      }
      op->backupReady = true;
    }

    MCCLCHECKGOTO(unmapTrackedPtr(
                      op->ptr, op->size,
                      op->isImportedFromPeer ? "suspend peer import"
                                             : "suspend local"),
                  ret, commit);
    op->unmapped = true;

    MCCLCHECKGOTO(releaseTrackedHandle(
                      op->oldHandle, op->ptr, op->size,
                      op->isImportedFromPeer ? "suspend peer import"
                                             : "suspend local"),
                  ret, commit);
    op->released = true;
  }

commit: {
    PthreadMutexGuard lock(&manager->lock);
    MCCLCHECKGOTO(lock.status(), ret, fail);

    for (int i = 0; i < opCount; ++i) {
      mcclMemManagerSuspendOp* op = &ops[i];
      bool becameReleased = op->unmapped || op->released;

      if (becameReleased) {
        op->entry->state = mcclDynMemStateReleased;
        op->entry->isMapped = false;
        op->entry->handle = op->released ? 0 : op->oldHandle;
        if (!op->isImportedFromPeer) {
          op->entry->desc.local.shareableHandleValid = false;
        }
        if (op->backupReady) {
          op->entry->cpuBackup = op->cpuBackup;
          op->cpuBackup = nullptr;
          mcclResult_t usageRet = addSizeChecked(&manager->cpuBackupUsage,
                                                 op->entry->size,
                                                 "cpuBackupUsage", op->ptr);
          if (ret == mcclSuccess && usageRet != mcclSuccess) ret = usageRet;
        }
        *partialProgress = true;
      } else {
        op->entry->state = mcclDynMemStateActive;
      }

      if (!op->released) continue;
      if (op->isImportedFromPeer) {
        mcclResult_t countRet = addSizeChecked(releasedPeerImport, op->size,
                                               "releasedPeerImport", op->ptr);
        if (ret == mcclSuccess && countRet != mcclSuccess) ret = countRet;
        (*peerImportCount)++;
        continue;
      }

      if (op->memType == mcclMemOffload) {
        mcclResult_t countRet = addSizeChecked(releasedOffload, op->size,
                                               "releasedOffload", op->ptr);
        if (ret == mcclSuccess && countRet != mcclSuccess) ret = countRet;
      } else {
        mcclResult_t countRet = addSizeChecked(releasedScratch, op->size,
                                               "releasedScratch", op->ptr);
        if (ret == mcclSuccess && countRet != mcclSuccess) ret = countRet;
      }
      (*releasedCount)++;
    }

    manager->state =
        ret == mcclSuccess ? mcclMemManagerReleased : mcclMemManagerError;
  }

fail:
  if (ops != nullptr) {
    for (int i = 0; i < opCount; ++i) {
      if (ops[i].cpuBackup != nullptr) {
        mcclMusaHostFree(ops[i].cpuBackup);
      }
    }
  }
  free(ops);
  return ret;
}

mcclResult_t mcclCommMemSuspend(struct mcclComm* comm) {
  if (mcclParamMemManagerDisable()) {
    WARN("MemManager: suspend is disabled");
    return mcclInvalidUsage;
  }
  if (comm == nullptr) return mcclInvalidArgument;
  if (comm->memManager == nullptr) return mcclInvalidUsage;

  mcclMemManager* manager = comm->memManager;
  mcclResult_t ret = mcclSuccess;
  mcclResult_t localRet = mcclSuccess;
  uint64_t releasedScratch = 0;
  uint64_t releasedOffload = 0;
  uint64_t releasedPeerImport = 0;
  int releasedCount = 0;
  int peerImportCount = 0;
  bool partialProgress = false;

  musaError_t syncErr = musaDeviceSynchronize();
  if (syncErr != musaSuccess) {
    WARN("Musa failure '%s'", musaGetErrorString(syncErr));
    localRet = mcclUnhandledMusaError;
  }
  MCCLCHECKGOTO(mcclMemManagerPropagateCollectiveResult(
                    comm, manager, localRet, "pre-suspend synchronize"),
                ret, fail);

  localRet = mcclMemManagerSuspendLocalEntries(
      comm, manager, &releasedScratch, &releasedOffload, &releasedPeerImport,
      &releasedCount, &peerImportCount, &partialProgress);
  MCCLCHECKGOTO(mcclMemManagerPropagateCollectiveResult(
                    comm, manager, localRet, "suspend local release"),
                ret, fail);

  INFO(MCCL_ALLOC,
       "MemManager: rank %d suspended %d local + %d peer entries "
       "(scratch=%llu offload=%llu peerImport=%llu cpuBackup=%llu)",
       comm->rank, releasedCount, peerImportCount,
       (unsigned long long)releasedScratch,
       (unsigned long long)releasedOffload,
       (unsigned long long)releasedPeerImport,
       (unsigned long long)manager->cpuBackupUsage);

  return mcclSuccess;

fail:
  mcclMemManagerSetErrorBestEffort(manager);
  if (releasedCount > 0 || peerImportCount > 0 || partialProgress) {
    WARN("MemManager: rank %d suspend failed after partial progress", comm->rank);
  }
  return ret;
}

static mcclResult_t mcclMemManagerGatherP2pInfo(
  struct mcclComm* comm,
  struct mcclMemManager* manager,
  int* totalInfoCount,
  int** allCountsOut,
  struct mcclDynMemP2pHandleInfo** localInfosOut,
  struct mcclDynMemP2pHandleInfo** allInfosOut
) {
  mcclResult_t ret = mcclSuccess;
  int localBroadcastCount = 0;
  int* allCounts = nullptr;
  int* offsets = nullptr;
  mcclDynMemP2pHandleInfo* localInfos = nullptr;
  mcclDynMemP2pHandleInfo* allInfos = nullptr;
  int idx = 0;

  if (comm->bootstrap == nullptr || comm->nRanks <= 1) {
    *totalInfoCount = 0;
    *allCountsOut = nullptr;
    *localInfosOut = nullptr;
    *allInfosOut = nullptr;
    return mcclSuccess;
  }

  {
    PthreadMutexGuard lock(&manager->lock);
    MCCLCHECKGOTO(lock.status(), ret, sync_fail);

    for (mcclDynMemEntry* entry = manager->entries; entry != nullptr; entry = entry->next) {
      if (!entry->isImportedFromPeer && entry->desc.local.numExportedPeers > 0 &&
          entry->memType != mcclMemPersist &&
          entry->state == mcclDynMemStateActive) {
        localBroadcastCount++;
      }
    }

    if (localBroadcastCount > 0) {
      MCCLCHECKGOTO(mcclCalloc(&localInfos, localBroadcastCount), ret,
                    sync_fail);
      for (mcclDynMemEntry* entry = manager->entries; entry != nullptr && idx < localBroadcastCount; entry = entry->next) {
        if (entry->isImportedFromPeer || entry->desc.local.numExportedPeers == 0 ||
            entry->memType == mcclMemPersist ||
            entry->state != mcclDynMemStateActive) {
          continue;
        }
        localInfos[idx].ptr = entry->ptr;
        localInfos[idx].ownerRank = comm->rank;
        localInfos[idx].ownerDev = entry->musaDev;
        localInfos[idx].size = entry->size;
        localInfos[idx].memType = entry->memType;
        localInfos[idx].handleType = entry->handleType;
        if (entry->handleType == MU_MEM_HANDLE_TYPE_FABRIC) {
          if (entry->desc.local.shareableHandleValid) {
            memcpy(&localInfos[idx].handleDesc, &entry->desc.local.shareableHandle, sizeof(mcclMuDesc));
          } else {
            WARN("MemManager: FABRIC shareable handle missing for ptr=%p", entry->ptr);
            ret = mcclInternalError;
            goto sync_fail;
          }
        } else {
          memcpy(&localInfos[idx].handleData, &entry->handle, sizeof(entry->handle));
        }
        idx++;
      }
      if (idx != localBroadcastCount) {
        WARN("MemManager: expected %d local P2P entries, packed %d", localBroadcastCount, idx);
        ret = mcclInternalError;
        goto sync_fail;
      }
    }
  }

  MCCLCHECKGOTO(mcclCalloc(&allCounts, comm->nRanks), ret, sync_fail);
  MCCLCHECKGOTO(mcclCalloc(&offsets, comm->nRanks), ret, sync_fail);

sync_fail:
  MCCLCHECKGOTO(mcclMemManagerPropagateCollectiveResult(
                    comm, manager, ret, "resume p2p metadata setup"),
                ret, fail);

  allCounts[comm->rank] = localBroadcastCount;
  MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allCounts, sizeof(int)), ret, fail);

  *totalInfoCount = 0;
  for (int r = 0; r < comm->nRanks; ++r) {
    if (allCounts[r] < 0) {
      WARN("MemManager: invalid negative P2P handle count %d from rank %d", allCounts[r], r);
      ret = mcclInternalError;
      goto fail;
    }
    offsets[r] = *totalInfoCount;
    if (__builtin_add_overflow(*totalInfoCount, allCounts[r], totalInfoCount)) {
      WARN("MemManager: P2P handle count overflow while gathering metadata");
      ret = mcclInternalError;
      goto fail;
    }
  }
  if (*totalInfoCount == 0) goto exit;

  MCCLCHECKGOTO(mcclCalloc(&allInfos, *totalInfoCount), ret, fail);

  if (localBroadcastCount > 0) {
    memcpy(allInfos + offsets[comm->rank], localInfos, localBroadcastCount * sizeof(*localInfos));
  }
  // Resume metadata currently uses a simple pairwise exchange. This keeps the
  // transport logic straightforward for the host API path, but it is not
  // intended as a large-scale control-plane protocol.
  for (int r = 0; r < comm->nRanks; ++r) {
    if (r == comm->rank) continue;
    if (comm->rank < r) {
      if (localBroadcastCount > 0) {
        MCCLCHECKGOTO(bootstrapSend(comm->bootstrap, r,
                                    kMemManagerBarrierP2pExchange, localInfos,
                                    localBroadcastCount * sizeof(*localInfos)),
                      ret, fail);
      }
      if (allCounts[r] > 0) {
        MCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, r,
                                    kMemManagerBarrierP2pExchange,
                                    allInfos + offsets[r],
                                    allCounts[r] * sizeof(*allInfos)),
                      ret, fail);
      }
    } else {
      if (allCounts[r] > 0) {
        MCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, r,
                                    kMemManagerBarrierP2pExchange,
                                    allInfos + offsets[r],
                                    allCounts[r] * sizeof(*allInfos)),
                      ret, fail);
      }
      if (localBroadcastCount > 0) {
        MCCLCHECKGOTO(bootstrapSend(comm->bootstrap, r,
                                    kMemManagerBarrierP2pExchange, localInfos,
                                    localBroadcastCount * sizeof(*localInfos)),
                      ret, fail);
      }
    }
  }

exit:
  free(offsets);
  *allCountsOut = allCounts;
  *localInfosOut = localInfos;
  *allInfosOut = allInfos;
  return mcclSuccess;

fail:
  free(offsets);
  free(allCounts);
  free(localInfos);
  free(allInfos);
  return ret;
}

static mcclResult_t mcclMemManagerResumeLocalEntries(
    struct mcclComm* comm, struct mcclMemManager* manager,
    int* restoredLocalCount, uint64_t* restoredLocalBytes,
    bool* partialProgress) {
  mcclResult_t ret = mcclSuccess;
  mcclMemManagerResumeLocalOp* ops = nullptr;
  int opCount = 0;

  {
    PthreadMutexGuard lock(&manager->lock);
    MCCLCHECKGOTO(lock.status(), ret, fail);

    if (manager->state != mcclMemManagerReleased) {
      WARN("MemManager: rank %d cannot resume while manager state is %s",
           comm->rank, mcclMemManagerStateString(manager->state));
      ret = mcclInvalidUsage;
      goto fail;
    }

    if (manager->numEntries > 0) {
      MCCLCHECKGOTO(mcclCalloc(&ops, manager->numEntries), ret, fail);
    }
    manager->state = mcclMemManagerResuming;

    for (mcclDynMemEntry* entry = manager->entries; entry != nullptr;
         entry = entry->next) {
      if (entry->isImportedFromPeer || entry->memType == mcclMemPersist ||
          entry->state != mcclDynMemStateReleased) {
        continue;
      }

      entry->state = mcclDynMemStateResuming;
      ops[opCount].entry = entry;
      ops[opCount].ptr = entry->ptr;
      ops[opCount].size = entry->size;
      ops[opCount].musaDev = entry->musaDev;
      ops[opCount].handleType = entry->handleType;
      ops[opCount].memType = entry->memType;
      ops[opCount].exportedPeerCount = entry->desc.local.numExportedPeers;
      ops[opCount].exportedPeerRanks = entry->desc.local.exportedPeerRanks;
      opCount++;
    }
  }

  for (int i = 0; i < opCount; ++i) {
    mcclMemManagerResumeLocalOp* op = &ops[i];
    MUmemAllocationProp prop = {};
    prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = op->musaDev;
    prop.requestedHandleTypes = op->handleType;

    MUmemGenericAllocationHandle newHandle = 0;
    MUCHECKGOTO(muMemCreate(&newHandle, op->size, &prop, 0), ret, commit);
    ret = mcclMuMemMapAndSetAccess(op->ptr, op->size, newHandle, op->musaDev);
    if (ret != mcclSuccess) {
      (void)unmapTrackedPtr(op->ptr, op->size, "resume local cleanup");
      (void)releaseTrackedHandle(newHandle, op->ptr, op->size,
                                 "resume local cleanup");
      goto commit;
    }

    for (int peerIdx = 0; peerIdx < op->exportedPeerCount; ++peerIdx) {
      int peerRank = op->exportedPeerRanks[peerIdx];
      if (peerRank < 0 || peerRank >= comm->nRanks || comm->peerInfo == nullptr ||
          !comm->peerInfoValid) {
        continue;
      }
      if (comm->peerInfo[peerRank].pidHash ==
              comm->peerInfo[comm->rank].pidHash &&
          comm->peerInfo[peerRank].hostHash ==
              comm->peerInfo[comm->rank].hostHash) {
        MUmemAccessDesc peerAccessDesc = {};
        peerAccessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
        peerAccessDesc.location.id = comm->peerInfo[peerRank].musaDev;
        peerAccessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        MUresult accessRet = MUPFN(muMemSetAccess)(
            (MUdeviceptr)op->ptr, op->size, &peerAccessDesc, 1);
        if (accessRet != MUSA_SUCCESS) {
          WARN("MemManager: resume local muMemSetAccess failed for ptr=%p "
               "peerRank=%d: %d '%s'",
               op->ptr, peerRank, accessRet, mcclMuErrorString(accessRet));
          ret = mcclUnhandledMusaError;
          (void)unmapTrackedPtr(op->ptr, op->size, "resume local cleanup");
          (void)releaseTrackedHandle(newHandle, op->ptr, op->size,
                                     "resume local cleanup");
          goto commit;
        }
      }
    }

    if (op->memType == mcclMemOffload && op->entry->cpuBackup != nullptr) {
      musaError_t err = musaMemcpy(op->ptr, op->entry->cpuBackup, op->size,
                                   musaMemcpyHostToDevice);
      if (err != musaSuccess) {
        WARN("MemManager: failed to restore ptr=%p: %s", op->ptr,
             musaGetErrorString(err));
        ret = mcclUnhandledMusaError;
        (void)unmapTrackedPtr(op->ptr, op->size, "resume local cleanup");
        (void)releaseTrackedHandle(newHandle, op->ptr, op->size,
                                   "resume local cleanup");
        goto commit;
      }
    }

    if (op->handleType == MU_MEM_HANDLE_TYPE_FABRIC) {
      MUresult exportRet = MUPFN(muMemExportToShareableHandle)(
          &op->shareableHandle.handle, newHandle, MU_MEM_HANDLE_TYPE_FABRIC,
          0);
      if (exportRet != MUSA_SUCCESS) {
        WARN("MemManager: muMemExportToShareableHandle failed for ptr=%p: %d "
             "'%s'",
             op->ptr, exportRet, mcclMuErrorString(exportRet));
        ret = mcclUnhandledMusaError;
        (void)unmapTrackedPtr(op->ptr, op->size, "resume local cleanup");
        (void)releaseTrackedHandle(newHandle, op->ptr, op->size,
                                   "resume local cleanup");
        goto commit;
      }
      op->shareableHandleValid = true;
    }

    op->newHandle = newHandle;
    op->completed = true;
  }

commit: {
    PthreadMutexGuard lock(&manager->lock);
    MCCLCHECKGOTO(lock.status(), ret, fail);

    for (int i = 0; i < opCount; ++i) {
      mcclMemManagerResumeLocalOp* op = &ops[i];
      if (!op->completed) {
        op->entry->state = mcclDynMemStateReleased;
        op->entry->isMapped = false;
        continue;
      }

      op->entry->handle = op->newHandle;
      op->entry->desc.local.shareableHandle = op->shareableHandle;
      op->entry->desc.local.shareableHandleValid = op->shareableHandleValid;
      op->entry->isMapped = true;
      op->entry->state = mcclDynMemStateActive;

      if (op->memType == mcclMemOffload && op->entry->cpuBackup != nullptr) {
        mcclResult_t freeRet = mcclMusaHostFree(op->entry->cpuBackup);
        if (freeRet == mcclSuccess) {
          op->entry->cpuBackup = nullptr;
          subSizeSaturating(&manager->cpuBackupUsage, op->entry->size,
                            "cpuBackupUsage", op->ptr);
        } else if (ret == mcclSuccess) {
          ret = freeRet;
        }
      }

      *partialProgress = true;
      (*restoredLocalCount)++;
      mcclResult_t countRet =
          addSizeChecked(restoredLocalBytes, op->size, "restoredLocalBytes",
                         op->ptr);
      if (ret == mcclSuccess && countRet != mcclSuccess) ret = countRet;
    }

    manager->state =
        ret == mcclSuccess ? mcclMemManagerResuming : mcclMemManagerError;
  }

fail:
  free(ops);
  return ret;
}

static mcclResult_t mcclMemManagerResumePeerEntries(
    struct mcclComm* comm, struct mcclMemManager* manager, int totalInfoCount,
    mcclDynMemP2pHandleInfo* allInfos, int* restoredPeerCount,
    uint64_t* restoredPeerBytes, bool* partialProgress) {
  mcclResult_t ret = mcclSuccess;
  mcclMemManagerResumePeerOp* ops = nullptr;
  int opCount = 0;

  {
    PthreadMutexGuard lock(&manager->lock);
    MCCLCHECKGOTO(lock.status(), ret, fail);

    if (manager->state != mcclMemManagerResuming) {
      WARN("MemManager: rank %d cannot import peer entries while manager "
           "state is %s",
           comm->rank, mcclMemManagerStateString(manager->state));
      ret = mcclInvalidUsage;
      goto fail;
    }

    if (manager->numEntries > 0) {
      MCCLCHECKGOTO(mcclCalloc(&ops, manager->numEntries), ret, fail);
    }

    for (mcclDynMemEntry* entry = manager->entries; entry != nullptr;
         entry = entry->next) {
      if (!entry->isImportedFromPeer ||
          entry->state != mcclDynMemStateReleased) {
        continue;
      }

      entry->state = mcclDynMemStateResuming;
      ops[opCount].entry = entry;
      ops[opCount].ptr = entry->ptr;
      ops[opCount].size = entry->size;
      ops[opCount].ownerRank = entry->desc.imported.ownerRank;
      ops[opCount].ownerDev = entry->desc.imported.ownerDev;
      ops[opCount].ownerPtr = entry->desc.imported.ownerPtr;
      ops[opCount].memType = entry->memType;
      opCount++;
    }
  }

  for (int i = 0; i < opCount; ++i) {
    mcclMemManagerResumePeerOp* op = &ops[i];
    mcclDynMemP2pHandleInfo* matchedInfo = nullptr;
    for (int infoIdx = 0; infoIdx < totalInfoCount; ++infoIdx) {
      if (allInfos[infoIdx].ownerRank != op->ownerRank ||
          allInfos[infoIdx].ownerDev != op->ownerDev ||
          allInfos[infoIdx].ptr != op->ownerPtr ||
          allInfos[infoIdx].size != op->size ||
          allInfos[infoIdx].memType != op->memType) {
        continue;
      }
      if (matchedInfo != nullptr) {
        WARN("MemManager: duplicate peer handle metadata for ownerRank=%d "
             "ownerDev=%d ownerPtr=%p size=%zu memType=%d",
             op->ownerRank, op->ownerDev, op->ownerPtr, op->size,
             op->memType);
        ret = mcclInternalError;
        goto commit;
      }
      matchedInfo = &allInfos[infoIdx];
    }
    if (matchedInfo == nullptr) {
      WARN("MemManager: no peer handle info for import ptr=%p ownerRank=%d "
           "ownerDev=%d ownerPtr=%p size=%zu memType=%d",
           op->ptr, op->ownerRank, op->ownerDev, op->ownerPtr, op->size,
           op->memType);
      ret = mcclInternalError;
      goto commit;
    }
    if ((MUmemAllocationHandleType)matchedInfo->handleType !=
        op->entry->handleType) {
      WARN("MemManager: peer handle type mismatch for import ptr=%p ownerRank=%d "
           "expected=%d got=%d",
           op->ptr, op->ownerRank, op->entry->handleType,
           matchedInfo->handleType);
      ret = mcclInternalError;
      goto commit;
    }

    MUmemGenericAllocationHandle newHandle = 0;
    MUresult curet = MUSA_SUCCESS;
    int fd = -1;
    if (matchedInfo->handleType == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      if (comm->peerInfo && comm->peerInfoValid &&
          comm->peerInfo[op->ownerRank].hostHash !=
              comm->peerInfo[comm->rank].hostHash) {
        WARN("MemManager: cannot import POSIX peer handle from rank %d on "
             "another host",
             op->ownerRank);
        ret = mcclInvalidUsage;
        goto commit;
      }
      ret = mcclProxyClientGetFdBlocking(comm, op->ownerRank,
                                         &matchedInfo->handleData, &fd);
      if (ret != mcclSuccess) {
        closeIfOpen(&fd);
        goto commit;
      }
      curet = MUPFN(muMemImportFromShareableHandle)(
          &newHandle, (void*)(uintptr_t)fd,
          (MUmemAllocationHandleType)matchedInfo->handleType);
      closeIfOpen(&fd);
    } else if (matchedInfo->handleType == MU_MEM_HANDLE_TYPE_FABRIC) {
      curet = MUPFN(muMemImportFromShareableHandle)(
          &newHandle, &matchedInfo->handleDesc.handle,
          (MUmemAllocationHandleType)matchedInfo->handleType);
    } else {
      WARN("MemManager: unknown peer handle type %d", matchedInfo->handleType);
      ret = mcclInternalError;
      goto commit;
    }

    if (curet != MUSA_SUCCESS) {
      WARN("MemManager: muMemImportFromShareableHandle failed for ptr=%p: %d "
           "'%s'",
           op->ptr, curet, mcclMuErrorString(curet));
      if (newHandle != 0) {
        (void)releaseTrackedHandle(newHandle, op->ptr, op->size,
                                   "resume peer cleanup");
      }
      ret = mcclUnhandledMusaError;
      goto commit;
    }

    ret = mcclMuMemMapAndSetAccess(op->ptr, op->size, newHandle,
                                   comm->musaDev);
    if (ret != mcclSuccess) {
      (void)unmapTrackedPtr(op->ptr, op->size, "resume peer cleanup");
      (void)releaseTrackedHandle(newHandle, op->ptr, op->size,
                                 "resume peer cleanup");
      goto commit;
    }

    op->newHandle = newHandle;
    op->completed = true;
  }

commit: {
    PthreadMutexGuard lock(&manager->lock);
    MCCLCHECKGOTO(lock.status(), ret, fail);

    for (int i = 0; i < opCount; ++i) {
      mcclMemManagerResumePeerOp* op = &ops[i];
      if (!op->completed) {
        op->entry->state = mcclDynMemStateReleased;
        op->entry->isMapped = false;
        continue;
      }

      op->entry->handle = op->newHandle;
      op->entry->isMapped = true;
      op->entry->state = mcclDynMemStateActive;
      *partialProgress = true;
      (*restoredPeerCount)++;
      mcclResult_t countRet =
          addSizeChecked(restoredPeerBytes, op->size, "restoredPeerBytes",
                         op->ptr);
      if (ret == mcclSuccess && countRet != mcclSuccess) ret = countRet;
    }

    manager->state =
        ret == mcclSuccess ? mcclMemManagerActive : mcclMemManagerError;
  }

fail:
  free(ops);
  return ret;
}

mcclResult_t mcclCommMemResume(struct mcclComm* comm) {
  if (mcclParamMemManagerDisable()) {
    WARN("MemManager: resume is disabled");
    return mcclInvalidUsage;
  }
  if (comm == nullptr) return mcclInvalidArgument;
  if (comm->memManager == nullptr) return mcclInvalidUsage;

  mcclMemManager* manager = comm->memManager;
  mcclResult_t ret = mcclSuccess;
  mcclResult_t localRet = mcclSuccess;
  int restoredLocalCount = 0;
  int restoredPeerCount = 0;
  uint64_t restoredLocalBytes = 0;
  uint64_t restoredPeerBytes = 0;
  int totalInfoCount = 0;
  int* allCounts = nullptr;
  mcclDynMemP2pHandleInfo* localInfos = nullptr;
  mcclDynMemP2pHandleInfo* allInfos = nullptr;
  bool partialProgress = false;

  localRet = mcclMemManagerResumeLocalEntries(
      comm, manager, &restoredLocalCount, &restoredLocalBytes,
      &partialProgress);
  MCCLCHECKGOTO(mcclMemManagerPropagateCollectiveResult(
                    comm, manager, localRet, "resume local restore"),
                ret, fail);

  MCCLCHECKGOTO(mcclMemManagerGatherP2pInfo(comm, manager, &totalInfoCount, &allCounts, &localInfos, &allInfos), ret, fail);

  localRet = mcclMemManagerResumePeerEntries(
      comm, manager, totalInfoCount, allInfos, &restoredPeerCount,
      &restoredPeerBytes, &partialProgress);
  MCCLCHECKGOTO(mcclMemManagerPropagateCollectiveResult(
                    comm, manager, localRet, "resume peer import"),
                ret, fail);

  INFO(MCCL_ALLOC,
       "MemManager: rank %d resumed %d local + %d peer entries "
       "(%llu + %llu bytes)",
       comm->rank, restoredLocalCount, restoredPeerCount,
       (unsigned long long)restoredLocalBytes,
       (unsigned long long)restoredPeerBytes);

  free(allCounts);
  free(localInfos);
  free(allInfos);
  return mcclSuccess;

fail:
  mcclMemManagerSetErrorBestEffort(manager);
  if (restoredLocalCount > 0 || restoredPeerCount > 0 || partialProgress) {
    WARN("MemManager: rank %d resume failed after partial progress", comm->rank);
  }
  free(allCounts);
  free(localInfos);
  free(allInfos);
  return ret;
}

MCCL_API(mcclResult_t, mcclCommSuspend, mcclComm_t comm, int flags);
mcclResult_t mcclCommSuspend(mcclComm_t comm, int flags) {
  MCCL_MTTX3_FUNC_RANGE;

  MCCLCHECK(CommCheck(comm, "mcclCommSuspend", "comm"));
  MCCLCHECK(mcclCommEnsureReady(comm));
  if (flags == 0 || (flags & ~MCCL_SUSPEND_MEM) != 0) {
    return mcclInvalidArgument;
  }

  mcclResult_t ret = mcclSuccess;
  int saveDev = 0;
  musaError_t restoreErr = musaSuccess;
  MUSACHECK(musaGetDevice(&saveDev));
  MUSACHECKGOTO(musaSetDevice(comm->musaDev), ret, fail);

  if (flags & MCCL_SUSPEND_MEM) {
    if (mcclParamMemManagerDisable()) {
      WARN("MemManager: suspend not supported, memory manager is disabled");
      ret = mcclInvalidUsage;
      goto fail;
    }
    if (comm->shareResources) {
      WARN("Memory suspend not supported with split-share communicators");
      ret = mcclInvalidUsage;
      goto fail;
    }
    MCCLCHECKGOTO(mcclMemManagerEnsureInit(comm), ret, fail);
    MCCLCHECKGOTO(mcclCommMemSuspend(comm), ret, fail);
  }

exit:
  restoreErr = musaSetDevice(saveDev);
  if (restoreErr != musaSuccess && ret == mcclSuccess) {
    WARN("Musa failure '%s'", musaGetErrorString(restoreErr));
    ret = mcclUnhandledMusaError;
  }
  return ret;
fail:
  goto exit;
}

MCCL_API(mcclResult_t, mcclCommResume, mcclComm_t comm);
mcclResult_t mcclCommResume(mcclComm_t comm) {
  MCCL_MTTX3_FUNC_RANGE;

  MCCLCHECK(CommCheck(comm, "mcclCommResume", "comm"));
  MCCLCHECK(mcclCommEnsureReady(comm));

  mcclResult_t ret = mcclSuccess;
  int saveDev = 0;
  musaError_t restoreErr = musaSuccess;
  MUSACHECK(musaGetDevice(&saveDev));
  MUSACHECKGOTO(musaSetDevice(comm->musaDev), ret, fail);

  if (mcclParamMemManagerDisable()) {
    WARN("MemManager: resume not supported, memory manager is disabled");
    ret = mcclInvalidUsage;
    goto fail;
  }
  if (comm->shareResources) {
    WARN("Memory resume not supported with split-share communicators");
    ret = mcclInvalidUsage;
    goto fail;
  }
  MCCLCHECKGOTO(mcclMemManagerEnsureInit(comm), ret, fail);

  MCCLCHECKGOTO(mcclCommMemResume(comm), ret, fail);

exit:
  restoreErr = musaSetDevice(saveDev);
  if (restoreErr != musaSuccess && ret == mcclSuccess) {
    WARN("Musa failure '%s'", musaGetErrorString(restoreErr));
    ret = mcclUnhandledMusaError;
  }
  return ret;
fail:
  goto exit;
}

MCCL_API(mcclResult_t, mcclCommMemStats, mcclComm_t comm, mcclCommMemStat_t stat, uint64_t* value);
mcclResult_t mcclCommMemStats(mcclComm_t comm, mcclCommMemStat_t stat, uint64_t* value) {
  MCCL_MTTX3_FUNC_RANGE;

  MCCLCHECK(CommCheck(comm, "mcclCommMemStats", "comm"));
  MCCLCHECK(mcclCommEnsureReady(comm));
  MCCLCHECK(PtrCheck(value, "mcclCommMemStats", "value"));

  if (mcclParamMemManagerDisable()) {
    WARN("MemManager: memstats not supported, memory manager is disabled");
    return mcclInvalidUsage;
  }

  MCCLCHECK(mcclMemManagerEnsureInit(comm));
  if (comm->memManager == nullptr) {
    *value = 0;
    return mcclSuccess;
  }

  mcclMemManager* manager = comm->memManager;
  PthreadMutexGuard lock(&manager->lock);
  MCCLCHECK(lock.status());
  if (manager->state == mcclMemManagerError ||
      manager->state == mcclMemManagerSuspending ||
      manager->state == mcclMemManagerResuming) {
    WARN("MemManager: memstats not supported while manager state is %s",
         mcclMemManagerStateString(manager->state));
    return mcclInvalidUsage;
  }
  switch (stat) {
    case mcclStatGpuMemTotal: {
      uint64_t total = 0;
      MCCLCHECK(mcclMemManagerAccumulateStat(&total, manager->totalPersist,
                                             "stats totalPersist"));
      MCCLCHECK(mcclMemManagerAccumulateStat(&total,
                                             manager->totalPersistImported,
                                             "stats totalPersistImported"));
      MCCLCHECK(mcclMemManagerAccumulateStat(&total, manager->totalScratch,
                                             "stats totalScratch"));
      MCCLCHECK(mcclMemManagerAccumulateStat(&total,
                                             manager->totalScratchImported,
                                             "stats totalScratchImported"));
      MCCLCHECK(mcclMemManagerAccumulateStat(&total, manager->totalOffload,
                                             "stats totalOffload"));
      MCCLCHECK(mcclMemManagerAccumulateStat(&total,
                                             manager->totalOffloadImported,
                                             "stats totalOffloadImported"));
      *value = total;
      return mcclSuccess;
    }
    case mcclStatGpuMemPersist: {
      uint64_t total = 0;
      MCCLCHECK(mcclMemManagerAccumulateStat(&total, manager->totalPersist,
                                             "stats totalPersist"));
      MCCLCHECK(mcclMemManagerAccumulateStat(&total,
                                             manager->totalPersistImported,
                                             "stats totalPersistImported"));
      *value = total;
      return mcclSuccess;
    }
    case mcclStatGpuMemSuspend: {
      uint64_t total = 0;
      MCCLCHECK(mcclMemManagerAccumulateStat(&total, manager->totalScratch,
                                             "stats totalScratch"));
      MCCLCHECK(mcclMemManagerAccumulateStat(&total,
                                             manager->totalScratchImported,
                                             "stats totalScratchImported"));
      MCCLCHECK(mcclMemManagerAccumulateStat(&total, manager->totalOffload,
                                             "stats totalOffload"));
      MCCLCHECK(mcclMemManagerAccumulateStat(&total,
                                             manager->totalOffloadImported,
                                             "stats totalOffloadImported"));
      *value = total;
      return mcclSuccess;
    }
    case mcclStatGpuMemSuspended:
      *value = manager->state == mcclMemManagerReleased ? 1 : 0;
      return mcclSuccess;
    default:
      return mcclInvalidArgument;
  }
}
