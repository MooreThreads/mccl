/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "dev_runtime.h"
#include "config_compat.h"
#include "comm.h"
#include "device.h"
#include "transport.h"
#include "group.h"
#include "mccl_device.h"
#include "argcheck.h"
#include "mem_manager.h"
#include "host_overlay.h"
#include "mccl_device/net_device.h"
#include "gin/gin_host.h"
#include "rma/rma_proxy.h"
#include "dev_runtime_legacy.h"

#include <mutex>
#include <sys/mman.h>
#include <unistd.h>

MCCL_PARAM(WinStride, "WIN_STRIDE", -1);
MCCL_PARAM(LsaTeamSize, "LSA_TEAM_SIZE", 0);

namespace {
std::mutex gWinDevToHostMutex;
mcclIntruAddressMap<struct mcclDevrWindow, struct mcclWindow_vidmem*, &mcclDevrWindow::vidmem, &mcclDevrWindow::next> gWinDevToHostMap;

static const char* mcclVersionToString(unsigned int version, char* buf, size_t n) {
  unsigned int major = 0, minor = 0, patch = 0;
  if (version >= 10000) {
    major = version / 10000;
    minor = (version % 10000) / 100;
    patch = version % 100;
  } else {
    major = version / 1000;
    minor = (version % 1000) / 100;
    patch = version % 100;
  }
  snprintf(buf, n, "%u.%u.%u", major, minor, patch);
  return buf;
}

struct mcclDevCommCompat {
  mcclResult_t (*commPropertiesFilter)(mcclComm_t comm, struct mcclCommProperties* props);
};

enum mcclApiLayoutVersion {
  MCCL_API_LAYOUT_INVALID = 0,
  MCCL_API_LAYOUT_V1 = 1,
  MCCL_API_LAYOUT_V2 = 2,
};

static enum mcclApiLayoutVersion mcclCommPropertiesLayoutVersion(size_t size, unsigned int version) {
  if (size == sizeof(mcclCommPropertiesLegacy) || size == MCCL_COMM_PROPERTIES_V1_SIZE)
    return MCCL_API_LAYOUT_V1;
  if ((size == sizeof(mcclCommPropertiesCapabilitiesLegacy) || size == MCCL_COMM_PROPERTIES_V2_SIZE) &&
      version >= MCCL_COMM_PROPERTIES_V2_MIN_VERSION) return MCCL_API_LAYOUT_V2;
  return MCCL_API_LAYOUT_INVALID;
}

static enum mcclApiLayoutVersion mcclDevCommRequirementsLayoutVersion(size_t size, unsigned int version) {
  if (size == MCCL_DEV_COMM_REQUIREMENTS_V1_SIZE || size == mcclLegacyRequirementsSize)
    return MCCL_API_LAYOUT_V1;
  if ((size == sizeof(mcclDevCommRequirements) && version >= MCCL_DEV_COMM_REQUIREMENTS_V2_MIN_VERSION) ||
      (size == sizeof(mcclDevCommRequirementsCapabilitiesLegacy) && version >= MCCL_VERSION(2,32,4)))
    return MCCL_API_LAYOUT_V2;
  return MCCL_API_LAYOUT_INVALID;
}

static mcclResult_t getMcclVersionCompat(unsigned int compiledVersion, struct mcclDevCommCompat** devCompatPtr) {
  // Reject future headers. Legacy MCCL layouts with the same version number
  // are distinguished by the Requirements / Properties size below.
  if (compiledVersion > MCCL_VERSION(MCCL_MAJOR, MCCL_MINOR, MCCL_PATCH)) {
    char compiledBuf[16], runtimeBuf[16];
    WARN("MCCL library is not backwards compatible. This application was compiled with MCCL version %s, but is running with MCCL library version %s.",
         mcclVersionToString(compiledVersion, compiledBuf, sizeof(compiledBuf)),
         mcclVersionToString(MCCL_VERSION(MCCL_MAJOR, MCCL_MINOR, MCCL_PATCH), runtimeBuf, sizeof(runtimeBuf)));
    return mcclInvalidUsage;
  }
  static struct mcclDevCommCompat compat = {
    /*commPropertiesFilter=*/nullptr,
  };
  *devCompatPtr = &compat;
  return mcclSuccess;
}

static mcclGinType_t inferGinTypeFromComm(struct mcclComm* comm) {
  struct mcclGinState* gs = &comm->sharedRes->ginState;
  if (!gs->connected) return MCCL_GIN_TYPE_NONE;
  for (int i = 0; i < MCCL_GIN_MAX_CONTEXTS; ++i) {
    mcclNetDeviceHandle_t* h = gs->ginDevHandles[i];
    if (h == nullptr) continue;
    if (h->netDeviceType == MCCL_NET_DEVICE_GIN_PROXY) return MCCL_GIN_TYPE_PROXY;
    if (h->netDeviceType == MCCL_NET_DEVICE_GIN_GDAKI) return MCCL_GIN_TYPE_GDAKI;
  }
  return MCCL_GIN_TYPE_NONE;
}
} // namespace

// Compute the LSA team size from the comm topology without any side effects.
static int computeLsaSize(struct mcclComm* comm) {
  if (comm->devrState.bigSize != 0) return comm->devrState.lsaSize;

  // LSA needs to be the same size for all ranks, and it needs to represent
  // a consecutive set of ranks.
  int lsaSize = mcclParamLsaTeamSize();
  if (comm->MNMTL && comm->isAllDirectP2p && comm->clique.size == comm->nRanks) {
    // One clique domain: all ranks can share memory via fabric handles. Extend LSA to full domain.
    lsaSize = comm->nRanks;
    INFO(MCCL_INIT, "LSA extended to full clique domain: lsaSize=%d (direct P2P)", lsaSize);
  } else {
    int nodeSize = 1;
    for (int r=1; r < comm->nRanks; r++) {
      if (comm->rankToNode[r] == comm->rankToNode[r-1]) {
        nodeSize += 1;
      } else {
        lsaSize = gcd(lsaSize, nodeSize);
        nodeSize = 1;
      }
    }
    lsaSize = gcd(lsaSize, nodeSize);
  }
  return lsaSize;
}

bool mcclDevrIsOneLsaTeam(struct mcclComm* comm) {
  int lsaSize = computeLsaSize(comm);
  return lsaSize == comm->nRanks;
}

struct multiSegmentGinInfo {
  void* ginHostWins[MCCL_GIN_MAX_CONTEXTS];
  mcclGinWindow_t ginDevWins[MCCL_GIN_MAX_CONTEXTS];
  MUmemLocationType memType;
  size_t segmentSize;
};

// Complete types from src/include/dev_runtime.h
struct mcclDevrMemory {
  int refCount;
  struct mcclDevrMemory* next;
  MUmemGenericAllocationHandle memHandle;
  void* primaryAddr; // What we hope is the VA of this memory's first mapping.
  size_t size;
  size_t bigOffset; // offset in big VA space
  void* ginHostWins[MCCL_GIN_MAX_CONTEXTS];
  mcclGinWindow_t ginDevWins[MCCL_GIN_MAX_CONTEXTS];
  void* rmaHostWins[MCCL_GIN_MAX_CONTEXTS];
  int numSegments;
  size_t* segmentSizes;
  int numGinSegments;
  struct multiSegmentGinInfo* ginSegmentInfos;
  int winFlags;
  bool ginRegistered;
  bool singleAllocation; // (primaryAddr,size,memHandle) describe one real allocation
};

enum mcclDevrRegisterCapability {
  mcclDevrRegisterGin = 1 << 0,
  mcclDevrRegisterLsa = 1 << 1,
  mcclDevrRegisterRma = 1 << 2,
  mcclDevrRegisterCft = 1 << 3
};

static int mcclDevrRegisterMaskFromWinFlags(int winFlags) {
  if (winFlags & MCCL_WIN_GIN_ONLY) return mcclDevrRegisterGin;
  return mcclDevrRegisterGin | mcclDevrRegisterLsa |
         mcclDevrRegisterRma | mcclDevrRegisterCft;
}

static bool mcclDevrWinRegEnabled(int winFlags, mcclDevrRegisterCapability capability) {
  return (mcclDevrRegisterMaskFromWinFlags(winFlags) & capability) != 0;
}

static void symMemoryFreeSegmentMetadata(struct mcclDevrMemory* mem) {
  if (mem == nullptr) return;
  free(mem->segmentSizes);
  free(mem->ginSegmentInfos);
  mem->segmentSizes = nullptr;
  mem->ginSegmentInfos = nullptr;
  mem->numSegments = 0;
  mem->numGinSegments = 0;
}

static mcclResult_t symMemoryInitSegmentMetadata(struct mcclDevrMemory* mem, int numSegments,
                                                 bool hasSysmemSegment, size_t deviceSegmentSize) {
  if (mem == nullptr) return mcclInternalError;
  // This compatibility helper only describes the historical device[/host]
  // shape.  Three-segment (device/host/device) layouts must come from the
  // discovered metadata path, otherwise the suffix would be silently lost.
  if (numSegments < 1 || numSegments > 2) return mcclInvalidArgument;
  if (hasSysmemSegment && numSegments < 2) return mcclInvalidArgument;
  if (deviceSegmentSize == 0 || deviceSegmentSize > mem->size) return mcclInvalidArgument;
  symMemoryFreeSegmentMetadata(mem);

  mem->segmentSizes = (size_t*)calloc(numSegments, sizeof(size_t));
  mem->ginSegmentInfos = (struct multiSegmentGinInfo*)calloc(numSegments, sizeof(struct multiSegmentGinInfo));
  if (mem->segmentSizes == nullptr || mem->ginSegmentInfos == nullptr) {
    symMemoryFreeSegmentMetadata(mem);
    return mcclInternalError;
  }

  mem->numSegments = numSegments;
  mem->segmentSizes[0] = deviceSegmentSize;
  mem->numGinSegments = numSegments;
  mem->ginSegmentInfos[0].segmentSize = mem->size;
  mem->ginSegmentInfos[0].memType = MU_MEM_LOCATION_TYPE_DEVICE;
  for (int i = 0; i < MCCL_GIN_MAX_CONTEXTS; i++) {
    mem->ginSegmentInfos[0].ginHostWins[i] = mem->ginHostWins[i];
    mem->ginSegmentInfos[0].ginDevWins[i] = mem->ginDevWins[i];
  }
  if (numSegments == 2) {
    mem->segmentSizes[1] = mem->size - deviceSegmentSize;
    mem->ginSegmentInfos[0].segmentSize = deviceSegmentSize;
    mem->ginSegmentInfos[1].segmentSize = mem->size - deviceSegmentSize;
    mem->ginSegmentInfos[1].memType = MU_MEM_LOCATION_TYPE_HOST_NUMA;
  }
  return mcclSuccess;
}

static mcclResult_t symMemoryInitDiscoveredSegmentMetadata(
    struct mcclDevrMemory* mem, int numSegments, const size_t* sizes,
    const int* memTypes) {
  if (mem == nullptr || sizes == nullptr || memTypes == nullptr ||
      numSegments < 1 || numSegments > 3) return mcclInvalidArgument;
  symMemoryFreeSegmentMetadata(mem);
  mem->segmentSizes = (size_t*)calloc(numSegments, sizeof(size_t));
  mem->ginSegmentInfos = (struct multiSegmentGinInfo*)calloc(
      numSegments, sizeof(struct multiSegmentGinInfo));
  if (mem->segmentSizes == nullptr || mem->ginSegmentInfos == nullptr) {
    symMemoryFreeSegmentMetadata(mem);
    return mcclInternalError;
  }
  mem->numSegments = numSegments;
  mem->numGinSegments = numSegments;
  size_t total = 0;
  for (int i = 0; i < numSegments; i++) {
    if (sizes[i] == 0 || sizes[i] > mem->size - total ||
        (memTypes[i] != MU_MEM_LOCATION_TYPE_DEVICE &&
         memTypes[i] != MU_MEM_LOCATION_TYPE_HOST_NUMA)) {
      symMemoryFreeSegmentMetadata(mem);
      return mcclInvalidArgument;
    }
    mem->segmentSizes[i] = sizes[i];
    mem->ginSegmentInfos[i].segmentSize = sizes[i];
    mem->ginSegmentInfos[i].memType = (MUmemLocationType)memTypes[i];
    total += sizes[i];
  }
  if (total != mem->size) {
    symMemoryFreeSegmentMetadata(mem);
    return mcclInvalidArgument;
  }
  return mcclSuccess;
}

// The overlay compatibility path deliberately uses a device VMM prefix and a
// normal Linux mapping for the suffix.  MUSA reports the prefix through
// muMemGetAddressRange. Validate the compatibility overlay's Linux VMA
// attributes and residency before classifying it as a host range.
static bool mcclHostOverlaySuffixMapped(void* base, size_t offset, size_t size) {
  return mcclHostOverlayRangeValid(base, offset, size);
}

// Probe the exact VMM query contract once per communicator.  A successful
// return code alone is insufficient: some driver paths return success but an
// empty or over-wide range.  The fallback granule scanner is selected when
// this probe cannot recover the known mapping range.
static bool mcclProbeAddressRange(struct mcclComm* comm, size_t granularity) {
  if (comm == nullptr || granularity == 0) return false;
  MUmemAllocationProp prop = {};
  prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = comm->musaDev;
  prop.requestedHandleTypes = MU_MEM_HANDLE_TYPE_NONE;
  MUmemGenericAllocationHandle handle = 0;
  MUdeviceptr base = 0, queriedBase = 0;
  size_t queriedSize = 0;
  bool ok = false;
  if (pfn_muMemCreate(&handle, granularity, &prop, 0) != MUSA_SUCCESS) goto done;
  if (pfn_muMemAddressReserve(&base, granularity, 0, 0, 0) != MUSA_SUCCESS) goto done;
  if (pfn_muMemMap(base, granularity, 0, handle, 0) != MUSA_SUCCESS) goto done;
  {
    MUmemAccessDesc access = {};
    access.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = comm->musaDev;
    access.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (pfn_muMemSetAccess(base, granularity, &access, 1) != MUSA_SUCCESS) goto done;
  }
  if (pfn_muMemGetAddressRange(&queriedBase, &queriedSize, base) == MUSA_SUCCESS &&
      queriedBase == base && queriedSize == granularity) {
    ok = true;
  }
done:
  if (base != 0) {
    (void)pfn_muMemUnmap(base, granularity);
    (void)pfn_muMemAddressFree(base, granularity);
  }
  if (handle != 0) (void)pfn_muMemRelease(handle);
  INFO(MCCL_INIT, "VMM address-range capability: %s (granularity=%zu, queriedBase=%p, queriedSize=%zu)",
       ok ? "native" : "fallback-scan", granularity, (void*)queriedBase, queriedSize);
  return ok;
}

// Compatibility discovery for drivers where muMemGetAddressRange cannot
// report a mapped VMM allocation.  The producer must keep every segment
// granularity-aligned.  Failed retain calls are accepted only for mapped host
// pages; an unmapped hole is rejected instead of being silently registered.
static mcclResult_t mcclDiscoverSegmentsByGranule(
    struct mcclComm* comm, void* userPtr, size_t userSize, size_t granularity,
    size_t* segmentSizes, int* segmentTypes, int maxSegments, int* numSegments,
    MUmemGenericAllocationHandle* firstHandle) {
  if (comm == nullptr || userPtr == nullptr || userSize == 0 ||
      granularity == 0 || segmentSizes == nullptr || segmentTypes == nullptr ||
      numSegments == nullptr || firstHandle == nullptr ||
      userSize % granularity != 0) return mcclInvalidArgument;
  *numSegments = 0;
  *firstHandle = 0;
  auto failScan = [&]() {
    if (*firstHandle != 0) (void)pfn_muMemRelease(*firstHandle);
    *firstHandle = 0;
    return mcclInvalidArgument;
  };
  const uintptr_t base = reinterpret_cast<uintptr_t>(userPtr);
  int currentType = -1;
  size_t currentSize = 0;
  for (size_t offset = 0; offset < userSize; offset += granularity) {
    MUmemGenericAllocationHandle handle = 0;
    int type = MU_MEM_LOCATION_TYPE_HOST_NUMA;
    MUresult r = pfn_muMemRetainAllocationHandle(&handle,
        reinterpret_cast<void*>(base + offset));
    if (r == MUSA_SUCCESS) {
      MUmemAllocationProp prop = {};
      MUresult pr = pfn_muMemGetAllocationPropertiesFromHandle(&prop, handle);
      if (pr != MUSA_SUCCESS || prop.location.type != MU_MEM_LOCATION_TYPE_DEVICE) {
        (void)pfn_muMemRelease(handle);
        return failScan();
      }
      type = MU_MEM_LOCATION_TYPE_DEVICE;
      if (*firstHandle == 0 && offset == 0) *firstHandle = handle;
      else (void)pfn_muMemRelease(handle);
    } else if (!mcclHostOverlaySuffixMapped(userPtr, offset, granularity)) {
      return failScan();
    }
    if (currentType != type && currentSize != 0) {
      if (*numSegments >= maxSegments) return failScan();
      segmentSizes[*numSegments] = currentSize;
      segmentTypes[*numSegments] = currentType;
      *numSegments += 1;
      currentSize = 0;
    }
    currentType = type;
    currentSize += granularity;
  }
  if (currentSize == 0 || *numSegments >= maxSegments) return failScan();
  segmentSizes[*numSegments] = currentSize;
  segmentTypes[*numSegments] = currentType;
  *numSegments += 1;
  if (*firstHandle == 0) {
    return failScan();
  }
  return mcclSuccess;
}

static mcclResult_t symMemoryInitSegmentMetadata(struct mcclDevrMemory* mem, int numSegments,
                                                 bool hasSysmemSegment) {
  return symMemoryInitSegmentMetadata(mem, numSegments, hasSysmemSegment, mem ? mem->size : 0);
}

struct mcclDevrWindowSorted {
  uintptr_t userAddr;
  size_t size;
  struct mcclDevrWindow* win;
};

struct mcclDevrTeam {
  struct mcclDevrTeam* next;
  struct mcclTeam team;
  MUmemGenericAllocationHandle mcHandle;
  void* mcBasePtr;
  int worldRankList[];
};

static void mcclTrackWindowPersistBestEffort(struct mcclComm* comm,
                                             struct mcclDevrWindow* win) {
  if (comm == nullptr || win == nullptr || win->memory == nullptr ||
      win->trackedMemAddr == nullptr || win->trackedMemSize == 0) {
    return;
  }

  mcclResult_t ret = mcclMemManagerEnsureInit(comm);
  if (ret != mcclSuccess || comm->memManager == nullptr) {
    WARN("MemManager: best-effort persist track skipped for window mem=%p "
         "size=%zu ret=%d",
         win->trackedMemAddr, win->trackedMemSize, ret);
    return;
  }

  ret = mcclMemTrack(comm->memManager, win->trackedMemAddr,
                     win->trackedMemSize, win->memory->memHandle,
                     mcclMuMemHandleType, mcclMemPersist);
  if (ret != mcclSuccess) {
    WARN("MemManager: best-effort persist track skipped for window mem=%p "
         "size=%zu ret=%d",
         win->trackedMemAddr, win->trackedMemSize, ret);
  } else {
    win->trackedPersist = true;
  }
}

static void mcclUntrackWindowPersistBestEffort(struct mcclComm* comm,
                                               struct mcclDevrWindow* win) {
  if (comm == nullptr || win == nullptr || comm->memManager == nullptr ||
      win->trackedMemAddr == nullptr || win->trackedMemSize == 0 ||
      !win->trackedPersist) {
    return;
  }
  win->trackedPersist = false;

  mcclResult_t ret =
      mcclMemUntrack(comm->memManager, win->trackedMemAddr,
                     win->trackedMemSize);
  if (ret != mcclSuccess) {
    INFO(MCCL_ALLOC,
         "MemManager: skip persist untrack for window mem=%p size=%zu ret=%d",
         win->trackedMemAddr, win->trackedMemSize, ret);
  }
}

////////////////////////////////////////////////////////////////////////////////
// Helpers at the bottom:

// Find least index such that `arg < sorted[i].key` (least upper bound)
template<typename Obj, typename Key>
static int listFindSortedLub(Key Obj::*key, Obj* sorted, int count, Key arg);

template<typename Obj>
static void listInsert(Obj** list, int* capacity, int* count, int index, Obj val);

template<typename Obj>
static void listRemove(Obj* list, int* count, int index);

////////////////////////////////////////////////////////////////////////////////

mcclResult_t mcclDevrInitOnce(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  struct mcclDevrState* devr = &comm->devrState;
  if (devr->bigSize != 0) return mcclSuccess;

  // LSA needs to be the same size for all ranks, and it needs to represent
  // a consecutive set of ranks.
  int lsaSize = computeLsaSize(comm);
  devr->lsaSize = lsaSize;
  devr->lsaSelf = comm->rank % lsaSize;
  devr->lsaRankList = (int*)malloc(devr->lsaSize*sizeof(int));
  for (int i=0; i < devr->lsaSize; i++) {
    devr->lsaRankList[i] = comm->rank + (i - devr->lsaSelf);
  }
  devr->nLsaTeams = comm->nRanks / devr->lsaSize;

  MUmemAllocationProp memProp = {};
  memProp.type = MU_MEM_ALLOCATION_TYPE_PINNED;
  memProp.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  memProp.requestedHandleTypes = mcclMuMemHandleType;
  memProp.location.id = comm->musaDev;
  MUCHECKGOTO(muMemGetAllocationGranularity(&devr->granularity, &memProp, MU_MEM_ALLOC_GRANULARITY_RECOMMENDED), ret, fail_lsaRankList);
  devr->addressRangeSupported = mcclProbeAddressRange(comm, devr->granularity);
  if (getenv("MCCL_FORCE_VMM_GRANULE_SCAN") != nullptr) {
    devr->addressRangeSupported = false;
    INFO(MCCL_INIT, "VMM address-range capability forced to fallback-scan by MCCL_FORCE_VMM_GRANULE_SCAN");
  }

  devr->bigSize = mcclParamWinStride();
  if (-devr->bigSize <= 1) {
    devr->bigSize = 1;
    for (int r=0; r < comm->nRanks; ++r) {
      devr->bigSize = std::max<size_t>(devr->bigSize, comm->peerInfo[r].totalGlobalMem);
    }
  }
  devr->bigSize = alignUp(devr->bigSize, size_t(1)<<32);
  INFO(MCCL_INIT, "Symmetric VA size=%ldGB", (long)devr->bigSize>>30);

  mcclSpaceConstruct(&devr->bigSpace);
  mcclShadowPoolConstruct(&devr->shadows);
  return mcclSuccess;

fail_lsaRankList:
  free(devr->lsaRankList);
  return ret;
}

static void symTeamDestroyAll(struct mcclComm* comm); // Further down

mcclResult_t mcclDevrFinalize(struct mcclComm* comm) {
  struct mcclDevrState* devr = &comm->devrState;
  if (devr->bigSize == 0) return mcclSuccess;

  while (!mcclIntruQueueEmpty(&devr->regTaskQueue)) {
    struct mcclDevrRegTask* task = mcclIntruQueueDequeue(&devr->regTaskQueue);
    free(task);
  }

  symTeamDestroyAll(comm);
  { // delete windowTable
    musaStream_t stream;
    if (musaSuccess == musaStreamCreateWithFlags(&stream, musaStreamNonBlocking)) {
      struct mcclDevCommWindowTable* tableDev = devr->windowTable;
      while (tableDev != nullptr) {
        struct mcclDevCommWindowTable* tableHost;
        if (mcclSuccess != mcclShadowPoolToHost(&devr->shadows, tableDev, &tableHost)) break;
        struct mcclDevCommWindowTable* next = tableHost->next;
        mcclShadowPoolFree(&devr->shadows, tableDev, stream);
        tableDev = next;
      }
      musaStreamSynchronize(stream);
      musaStreamDestroy(stream);
    }
  }
  // Like NCCL, release the lazily reserved LSA arena only if it exists.
  // GIN-only windows can initialize devr without ever allocating this arena.
  if (devr->lsaFlatBase != nullptr) {
    MUdeviceptr flatAddr = reinterpret_cast<MUdeviceptr>(devr->lsaFlatBase);
    MUCHECKIGNORE(muMemUnmap(flatAddr, devr->lsaSize*devr->bigSize));
    MUCHECKIGNORE(muMemAddressFree(flatAddr, devr->lsaSize*devr->bigSize));
  }
  mcclShadowPoolDestruct(&devr->shadows);
  mcclSpaceDestruct(&devr->bigSpace);
  free(devr->lsaRankList);
  free(devr->winSorted);
  return mcclSuccess;
}

////////////////////////////////////////////////////////////////////////////////

static mcclResult_t symMemoryMapLsaTeam(
    struct mcclComm* comm, MUmemGenericAllocationHandle memHandle, size_t size, size_t bigOffset,
    int winFlags
  ) {
  if (!mcclDevrWinRegEnabled(winFlags, mcclDevrRegisterLsa)) return mcclSuccess;
  mcclResult_t ret = mcclSuccess;
  struct mcclDevrState* devr = &comm->devrState;
  MUmemAccessDesc accessDesc = {};
  union Message {
    MUmemGenericAllocationHandle memHandle;
    MUmemFabricHandle fabricHandle;
  };

  Message* messages = (Message*)calloc(devr->lsaSize, sizeof(Message));
  if (mcclMuMemHandleType == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    messages[devr->lsaSelf].memHandle = memHandle;
  } else {
    MUCHECKGOTO(muMemExportToShareableHandle(&messages[devr->lsaSelf].fabricHandle, memHandle, mcclMuMemHandleType, 0), ret, fail);
  }

  MCCLCHECKGOTO(bootstrapIntraNodeAllGather(comm->bootstrap, devr->lsaRankList, devr->lsaSelf, devr->lsaSize, messages, sizeof(Message)), ret, fail);

  if (devr->lsaFlatBase == nullptr) { // Create on first need.
    MUdeviceptr addr;
    MUCHECKGOTO(muMemAddressReserve(&addr, devr->lsaSize*devr->bigSize, MCCL_MAX_PAGE_SIZE, 0, 0), ret, fail);
    devr->lsaFlatBase = reinterpret_cast<void*>(addr);
  }
  accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = comm->musaDev;
  accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  for (int r = 0; r < devr->lsaSize; r++) {
    MUmemGenericAllocationHandle impHandle;
    if (r == devr->lsaSelf) {
      impHandle = memHandle;
    } else {
      if (mcclMuMemHandleType == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        int fd = -1;
        MCCLCHECKGOTO(mcclProxyClientGetFdBlocking(comm, devr->lsaRankList[r], &messages[r], &fd), ret, fail);
        MUCHECKGOTO(muMemImportFromShareableHandle(&impHandle, reinterpret_cast<void*>((uintptr_t)fd), mcclMuMemHandleType), ret, fail);
        SYSCHECKGOTO(close(fd), "close", ret, fail);
      } else {
        MUCHECKGOTO(muMemImportFromShareableHandle(&impHandle, (void*)&messages[r].fabricHandle, mcclMuMemHandleType), ret, fail);
      }
    }
    MUdeviceptr addr = reinterpret_cast<uintptr_t>((char*)devr->lsaFlatBase + r*devr->bigSize + bigOffset);
    MUCHECKGOTO(muMemMap(addr, size, 0, impHandle, 0), ret, fail);
    MUCHECKGOTO(muMemSetAccess(addr, size, &accessDesc, 1), ret, fail);
    if (r != devr->lsaSelf) {
      MUCHECKGOTO(muMemRelease(impHandle), ret, fail);
    }
  }
  // Ensure everyone has imported my mem handle.
  MCCLCHECKGOTO(bootstrapIntraNodeBarrier(comm->bootstrap, devr->lsaRankList, devr->lsaSelf, devr->lsaSize, 0xbeef), ret, fail);
leave:
  free(messages);
  return ret;
fail:
  goto leave;
}

static mcclResult_t symBindTeamMemory(
    struct mcclComm* comm, struct mcclDevrTeam* tm, struct mcclDevrMemory* mem
  ) {
  if (comm->mtlsSupport && tm->mcBasePtr != nullptr) {
  #if MUSART_VERSION >= 40310
    INFO(MCCL_MTLS, "Binding multicast memory at big=%lx to team {%d x %d}", mem->bigOffset, tm->team.nRanks, tm->team.stride);
    MUCHECKNOPFN(muMulticastBindMem(tm->mcHandle, mem->bigOffset, mem->memHandle, 0, mem->size, 0));
  #endif
  }
  return mcclSuccess;
}

static mcclResult_t symUnbindTeamMemory(
    struct mcclComm* comm, struct mcclDevrTeam* tm, struct mcclDevrMemory* mem
  ) {
  if (comm->mtlsSupport && tm->mcBasePtr != nullptr) {
  #if MUSART_VERSION >= 40310
    MUCHECKNOPFN(muMulticastUnbind(tm->mcHandle, comm->musaDev, mem->bigOffset, mem->size));
  #endif
  }
  return mcclSuccess;
}

// Caller must barrier the team afterward.
static mcclResult_t symTeamObtain(
    struct mcclComm* comm, struct mcclTeam team, bool multimem,
    struct mcclDevrTeam** outTeam
  ) {
  mcclResult_t ret = mcclSuccess;
  struct mcclDevrState* devr = &comm->devrState;
  struct mcclDevrTeam* t = devr->teamHead;
  bool teamIsNew = false;
  while (true) {
    if (t == nullptr) {
      teamIsNew = true;
      t = (struct mcclDevrTeam*)malloc(sizeof(struct mcclDevrTeam) + team.nRanks*sizeof(int));
      t->team = team;
      t->mcHandle = 0x0;
      t->mcBasePtr = nullptr;
      for (int i=0; i < team.nRanks; i++) {
        t->worldRankList[i] = comm->rank + (i - team.rank)*team.stride;
      }
      break;
    } else if (t->team.rank == team.rank && t->team.nRanks == team.nRanks && t->team.stride == team.stride) {
      if (!multimem || t->mcBasePtr != nullptr) {
        // Matching team is sufficient
        if (outTeam) *outTeam = t;
        return mcclSuccess;
      }
      break; // Need to enable multimem
    }
  }

  if (multimem) {
    if (!comm->mtlsSupport) {
      WARN("Multicast support requested for team but none available on system.");
      ret = mcclInvalidArgument;
      goto fail;
    } else {
    #if MUSART_VERSION >= 40310
      MUmemGenericAllocationHandle mcHandle = 0;
      MUdeviceptr mcAddr = 0;
      MUmulticastObjectProp mcProp = {};
      char shareableHandle[MTLS_HANDLE_SIZE];

      mcProp.numDevices = team.nRanks;
      mcProp.handleTypes = mcclMuMemHandleType;
      mcProp.flags = 0;
      mcProp.size = devr->bigSize;
      if (team.rank == 0) {
        MCCLCHECKGOTO(mcclMtlsGroupCreate(comm, &mcProp, team.rank, team.nRanks, &mcHandle, shareableHandle), ret, fail);
        MCCLCHECKGOTO(bootstrapIntraNodeBroadcast(comm->bootstrap, t->worldRankList, team.rank, team.nRanks, 0, shareableHandle, MTLS_HANDLE_SIZE), ret, fail_mcHandle);
      } else {
        MCCLCHECKGOTO(bootstrapIntraNodeBroadcast(comm->bootstrap, t->worldRankList, team.rank, team.nRanks, 0, shareableHandle, MTLS_HANDLE_SIZE), ret, fail);
        MCCLCHECKGOTO(mcclMtlsGroupConnect(comm, shareableHandle, t->worldRankList[0], &mcHandle), ret, fail);
      }

      MUCHECKGOTONOPFN(muMulticastAddDevice(mcHandle, comm->musaDev), ret, fail_mcHandle);
      MUCHECKGOTO(muMemAddressReserve(&mcAddr, devr->bigSize, MCCL_MAX_PAGE_SIZE, 0, 0), ret, fail_mcHandle);
      MUCHECKGOTO(muMemMap(mcAddr, devr->bigSize, 0, mcHandle, 0), ret, fail_mcHandle_mcAddr);
      { MUmemAccessDesc accessDesc = {};
        accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
        accessDesc.location.id = comm->musaDev;
        accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        MUCHECKGOTO(muMemSetAccess(mcAddr, devr->bigSize, &accessDesc, 1), ret, fail_mcHandle_mcAddr_unmap);
      }
      t->mcHandle = mcHandle;
      t->mcBasePtr = reinterpret_cast<void*>(mcAddr);

      // Bind new team with all existing memories.
      for (struct mcclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
        MCCLCHECKGOTO(symBindTeamMemory(comm, t, mem), ret, fail_mcHandle_mcAddr_unmap_mems);
      }

      if (false) { // Error labels:
      fail_mcHandle_mcAddr_unmap_mems:
        for (struct mcclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
          symUnbindTeamMemory(comm, t, mem);
        }
      fail_mcHandle_mcAddr_unmap:
        MUCHECKIGNORE(muMemUnmap(mcAddr, devr->bigSize));
        goto fail_mcHandle_mcAddr; // silence unused label warning
      fail_mcHandle_mcAddr:
        MUCHECKIGNORE(muMemAddressFree(mcAddr, devr->bigSize));
        goto fail_mcHandle; // silence unused label warning
      fail_mcHandle:
        MUCHECKIGNORE(muMemRelease(mcHandle));
        goto fail; // silence unused label warning
      }
    #else
      goto fail; // silence unused label warning
    #endif
    }
  }

  if (teamIsNew) {
     // Add to list
    t->next = devr->teamHead;
    devr->teamHead = t;
  }
  if (outTeam) *outTeam = t;
  return ret;

fail:
  if (teamIsNew) free(t);
  return ret;
}

static void symTeamDestroyAll(struct mcclComm* comm) {
  struct mcclDevrState* devr = &comm->devrState;
  while (devr->teamHead != nullptr) {
    struct mcclDevrTeam* t = devr->teamHead;
    devr->teamHead = t->next;
    if (t->mcBasePtr != nullptr) {
      for (struct mcclDevrMemory* m = devr->memHead; m != nullptr; m = m->next) {
        symUnbindTeamMemory(comm, t, m);
      }
      MUdeviceptr mcAddr = reinterpret_cast<MUdeviceptr>(t->mcBasePtr);
      MUCHECKIGNORE(muMemUnmap(mcAddr, devr->bigSize));
      MUCHECKIGNORE(muMemAddressFree(mcAddr, devr->bigSize));
      MUCHECKIGNORE(muMemRelease(t->mcHandle));
    }
    free(t);
  }
}

static bool symMemoryNeedsRmaProxy(struct mcclComm* comm) {
  return comm->config.numRmaCtx > 0 &&
      (mcclRmaPluginRequested() ||
       comm->sharedRes->ginState.ginType == MCCL_NET_DEVICE_GIN_PROXY ||
       comm->nNodes > 1);
}

static mcclResult_t symMemoryRegisterRma(struct mcclComm* comm, struct mcclDevrMemory* mem) {
  if (!mcclDevrWinRegEnabled(mem->winFlags, mcclDevrRegisterRma)) return mcclSuccess;
  MCCLCHECK(mcclRmaProxyConnectOnce(comm));
  MCCLCHECK(mcclRmaProxyRegister(comm, mem->primaryAddr, mem->size, mem->rmaHostWins));
  return mcclSuccess;
}

static mcclResult_t symMemoryRefreshGinSegmentWindows(struct mcclDevrMemory* mem) {
  if (mem == nullptr) return mcclInternalError;
  if (mem->numGinSegments == 0 || mem->ginSegmentInfos == nullptr) return mcclInternalError;
  for (int i = 0; i < mem->numGinSegments; i++) {
    for (int c = 0; c < MCCL_GIN_MAX_CONTEXTS; c++) {
      // Single-segment fast-path handles are copied below.  Multi-segment
      // windows keep their own per-segment registration handles.
      if (mem->numGinSegments == 1) {
        mem->ginSegmentInfos[i].ginHostWins[c] = mem->ginHostWins[c];
        mem->ginSegmentInfos[i].ginDevWins[c] = mem->ginDevWins[c];
      }
    }
  }
  return mcclSuccess;
}

static mcclResult_t symMemoryRegisterGin(struct mcclComm* comm, struct mcclDevrMemory* mem) {
  mcclResult_t ret = mcclSuccess;
  struct mcclDevrState* devr = &comm->devrState;
  if (mem->ginRegistered) return mcclSuccess;
  if (!mcclDevrWinRegEnabled(mem->winFlags, mcclDevrRegisterGin)) return mcclSuccess;
  MCCLCHECK(mcclGinConnectOnce(comm));
  int registered = 0;
  size_t offset = 0;
  for (int segment = 0; segment < mem->numGinSegments; segment++) {
    int ptrType = mem->ginSegmentInfos[segment].memType == MU_MEM_LOCATION_TYPE_HOST_NUMA
        ? MCCL_PTR_HOST : MCCL_PTR_MUSA;
    MCCLCHECKGOTO(mcclGinRegister(comm, (char*)mem->primaryAddr + offset,
                                  mem->ginSegmentInfos[segment].segmentSize,
                                  ptrType,
                                  mem->ginSegmentInfos[segment].ginHostWins,
                                  mem->ginSegmentInfos[segment].ginDevWins), ret, fail);
    registered++;
    offset += mem->ginSegmentInfos[segment].segmentSize;
  }
  if (mem->numGinSegments == 1) {
    for (int c = 0; c < MCCL_GIN_MAX_CONTEXTS; c++) {
      mem->ginHostWins[c] = mem->ginSegmentInfos[0].ginHostWins[c];
      mem->ginDevWins[c] = mem->ginSegmentInfos[0].ginDevWins[c];
    }
  }
  MCCLCHECK(symMemoryRefreshGinSegmentWindows(mem));
  for (int i = 0; i < devr->winSortedCount; i++) {
    struct mcclDevrWindow* win = devr->winSorted[i].win;
    if (win != nullptr && win->memory == mem) {
      for (int c = 0; c < MCCL_GIN_MAX_CONTEXTS; c++) {
        win->ginHostWins[c] = mem->ginHostWins[c];
      }
    }
  }
  mem->ginRegistered = true;
  return mcclSuccess;
fail:
  for (int i = 0; i < registered; i++)
    (void)mcclGinDeregister(comm, mem->ginSegmentInfos[i].ginHostWins);
  mem->ginRegistered = false;
  return ret;
}

static void symMemoryDeregisterGin(struct mcclComm* comm, struct mcclDevrMemory* mem) {
  if (mem == nullptr || !mem->ginRegistered) return;
  if (mem->ginSegmentInfos != nullptr && mem->numGinSegments > 0) {
    for (int i = 0; i < mem->numGinSegments; i++)
      (void)mcclGinDeregister(comm, mem->ginSegmentInfos[i].ginHostWins);
  } else {
    (void)mcclGinDeregister(comm, mem->ginHostWins);
  }
  memset(mem->ginHostWins, 0, sizeof(mem->ginHostWins));
  memset(mem->ginDevWins, 0, sizeof(mem->ginDevWins));
  mem->ginRegistered = false;
}

// On success we take caller's reference on memHandle.
// Due to multicast binds for each pre-exiting team, this function requires
// caller do a world barrier before returning to user.
static mcclResult_t symMemoryObtain(
    struct mcclComm* comm, MUmemGenericAllocationHandle memHandle, void* memAddr, size_t size,
    int winFlags, int numSegments, bool hasSysmemSegment, size_t deviceSegmentSize,
    struct mcclDevrMemory** outMem, const size_t* discoveredSizes = nullptr,
    const int* discoveredTypes = nullptr, bool singleAllocation = true
  ) {
  mcclResult_t ret = mcclSuccess;
  struct mcclDevrState* devr = &comm->devrState;
  int64_t bigOffset = 0;

  struct mcclDevrMemory* mem = devr->memHead;
  while (mem != nullptr) {
    // Match by VA address when available: muMemRetainAllocationHandle returns a new
    // handle object each call (different value), so handle comparison alone is unreliable.
    if ((memAddr != nullptr && mem->primaryAddr == memAddr) ||
        mem->memHandle == memHandle) {
      // A memory first obtained as GIN-only cannot later satisfy an LSA window
      // without rebuilding its flat mapping.  Keep this boundary explicit.
      if (mcclDevrWinRegEnabled(winFlags, mcclDevrRegisterLsa) &&
          !mcclDevrWinRegEnabled(mem->winFlags, mcclDevrRegisterLsa))
        return mcclInvalidUsage;
      mem->singleAllocation = mem->singleAllocation && singleAllocation &&
                              numSegments == 1 && !hasSysmemSegment;
      MUCHECKIGNORE(muMemRelease(memHandle));
      goto leave;
    }
    mem = mem->next;
  }

  // New memory.
  MCCLCHECKGOTO(mcclCalloc(&mem, 1), ret, fail_mem);
  mem->refCount = 0;
  mem->memHandle = memHandle;
  mem->primaryAddr = memAddr;
  mem->size = size;
  mem->winFlags = winFlags;
  mem->singleAllocation = singleAllocation && numSegments == 1 && !hasSysmemSegment;

  // Grab offset in the big space.
  MCCLCHECKGOTO(mcclSpaceAlloc(&devr->bigSpace, devr->bigSize, size, devr->granularity, &bigOffset), ret, fail_mem);
  mem->bigOffset = bigOffset;

  // Map unicast addresses into flat VA space for lsa team.
  MCCLCHECKGOTO(symMemoryMapLsaTeam(comm, memHandle, size, bigOffset, winFlags), ret, fail_mem_space);

  // If our caller doesn't have a VA then we'll use the LSA mapping.
  if (mem->primaryAddr == nullptr && mcclDevrWinRegEnabled(winFlags, mcclDevrRegisterLsa)) {
    mem->primaryAddr = (char*)devr->lsaFlatBase + devr->lsaSelf*devr->bigSize + mem->bigOffset;
  }

  // TODO: Pass discovered segment count and sysmem presence from address-range probing.
  if (discoveredSizes != nullptr && discoveredTypes != nullptr) {
    MCCLCHECKGOTO(symMemoryInitDiscoveredSegmentMetadata(mem, numSegments,
                                                         discoveredSizes, discoveredTypes), ret, fail_mem_space);
  } else {
    MCCLCHECKGOTO(symMemoryInitSegmentMetadata(mem, numSegments, hasSysmemSegment, deviceSegmentSize), ret, fail_mem_space);
  }

  // GIN-only overlay memory has no LSA/multimem mapping to bind.
  if (mcclDevrWinRegEnabled(winFlags, mcclDevrRegisterLsa)) {
    for (struct mcclDevrTeam* t = devr->teamHead; t != nullptr; t = t->next) {
      MCCLCHECKGOTO(symBindTeamMemory(comm, t, mem), ret, fail_mem_space_teams);
    }
  }
  if (devr->ginEnabled) {
    MCCLCHECKGOTO(symMemoryRegisterGin(comm, mem), ret, fail_mem_space_teams);
  }
  if (symMemoryNeedsRmaProxy(comm) && mcclDevrWinRegEnabled(winFlags, mcclDevrRegisterRma)) {
    MCCLCHECKGOTO(symMemoryRegisterRma(comm, mem), ret, fail_mem_space_teams_rma);
  }

  // Add to list of mems.
  mem->next = devr->memHead;
  devr->memHead = mem;

leave:
  mem->refCount += 1;
  *outMem = mem;
  return ret;

fail_mem_space_teams_rma:
  if (symMemoryNeedsRmaProxy(comm)) {
    mcclRmaProxyDeregister(comm, mem->rmaHostWins);
  }
fail_mem_space_teams:
  for (struct mcclDevrTeam* t = devr->teamHead; t != nullptr; t = t->next) {
    symUnbindTeamMemory(comm, t, mem);
  }
fail_mem_space:
  symMemoryFreeSegmentMetadata(mem);
  mcclSpaceFree(&devr->bigSpace, bigOffset, size);
fail_mem:
  free(mem);
//fail:
  return ret;
}

static mcclResult_t symMemoryObtain(
    struct mcclComm* comm, MUmemGenericAllocationHandle memHandle, void* memAddr, size_t size,
    struct mcclDevrMemory** outMem) {
  return symMemoryObtain(comm, memHandle, memAddr, size, 0, 1, false, size, outMem);
}

static void symMemoryDropRef(
    struct mcclComm* comm, struct mcclDevrMemory* mem
  ) {
  if (mem != nullptr && 0 == --mem->refCount) {
    struct mcclDevrState* devr = &comm->devrState;
    if (devr->ginEnabled) {
      symMemoryDeregisterGin(comm, mem);
    }
    if (symMemoryNeedsRmaProxy(comm) && mcclDevrWinRegEnabled(mem->winFlags, mcclDevrRegisterRma)) {
      mcclRmaProxyDeregister(comm, mem->rmaHostWins);
    }
    if (mcclDevrWinRegEnabled(mem->winFlags, mcclDevrRegisterLsa)) {
      for (struct mcclDevrTeam* t = devr->teamHead; t != nullptr; t = t->next)
        symUnbindTeamMemory(comm, t, mem);
    }
    if (mcclDevrWinRegEnabled(mem->winFlags, mcclDevrRegisterLsa)) {
      for (int r = 0; r < devr->lsaSize; r++) {
        MUdeviceptr addr = reinterpret_cast<uintptr_t>((char*)devr->lsaFlatBase + r*devr->bigSize + mem->bigOffset);
        MUCHECKIGNORE(muMemUnmap(addr, mem->size));
      }
    }
    mcclSpaceFree(&devr->bigSpace, mem->bigOffset, mem->size);
    MUCHECKIGNORE(muMemRelease(mem->memHandle));
    symMemoryFreeSegmentMetadata(mem);

    struct mcclDevrMemory** ptr = &devr->memHead;
    while (*ptr != mem) ptr = &(*ptr)->next;
    *ptr = mem->next; // Remove from list.

    free(mem);
  }
}

void* mcclDevrWindowGetRmaHostWin(struct mcclDevrWindow* winHost, int ctx) {
  if (winHost == nullptr || winHost->memory == nullptr || ctx < 0 || ctx >= MCCL_GIN_MAX_CONTEXTS) return nullptr;
  return winHost->memory->rmaHostWins[ctx];
}

static mcclResult_t symWindowTableInitOnce(struct mcclComm* comm, musaStream_t stream) {
  struct mcclDevrState* devr = &comm->devrState;
  struct mcclDevCommWindowTable* tableDev = devr->windowTable;
  if (tableDev == nullptr) { // Create on first need.
    MCCLCHECK(mcclShadowPoolAlloc<mcclDevCommWindowTable>(&devr->shadows, &tableDev, nullptr, stream));
    devr->windowTable = tableDev;
  }
  return mcclSuccess;
}

static mcclResult_t symWindowUpdateGinSegments(
    struct mcclComm* comm, struct mcclDevrWindow* win, struct mcclWindow_vidmem* winDevHost,
    musaStream_t stream
  ) {
  mcclResult_t ret = mcclSuccess;
  struct mcclDevrState* devr = &comm->devrState;
  struct mcclDevrMemory* mem = win->memory;
  struct mcclSegmentWindow* oldSegmentDev = winDevHost->ginMultiSegmentWins;
  struct mcclSegmentWindow* segmentDev = nullptr;
  struct mcclSegmentWindow* segmentHost = nullptr;
  int numSegments = mem->numGinSegments;

  if (numSegments == 0 || mem->ginSegmentInfos == nullptr) return mcclInternalError;

  size_t tableSize = numSegments * sizeof(struct mcclSegmentWindow);
  MCCLCHECKGOTO(mcclShadowPoolAlloc(&devr->shadows, tableSize, (void**)&segmentDev, (void**)&segmentHost, stream), ret, fail);
  for (int i = 0; i < numSegments; i++) {
    segmentHost[i].segmentSize = mem->ginSegmentInfos[i].segmentSize;
    segmentHost[i].memType = mem->ginSegmentInfos[i].memType;
    for (int c = 0; c < MCCL_GIN_MAX_CONTEXTS; c++) {
      segmentHost[i].ginWins[c] = mem->ginSegmentInfos[i].ginDevWins[c];
    }
  }
  MUSACHECKGOTO(musaMemcpyAsync(segmentDev, segmentHost, tableSize, musaMemcpyHostToDevice, stream), ret, fail_new_table);

  winDevHost->ginMultiSegmentWins = segmentDev;
  winDevHost->numSegments = numSegments;
  if (oldSegmentDev != nullptr) {
    MCCLCHECKGOTO(mcclShadowPoolFree(&devr->shadows, oldSegmentDev, stream), ret, fail);
  }
  return mcclSuccess;

fail_new_table:
  if (segmentDev != nullptr) {
    (void)mcclShadowPoolFree(&devr->shadows, segmentDev, stream);
  }
fail:
  return ret;
}

// On success we take callers reference on `mem`.
static mcclResult_t symWindowCreate(
    struct mcclComm* comm, struct mcclDevrMemory* mem,
    size_t memOffset, void* userPtr, size_t userSize, int winFlags, void* localReg,
    struct mcclWindow_vidmem** outWinDev, struct mcclDevrWindow** outWin,
    musaStream_t stream
  ) {
  uintptr_t userAddr = reinterpret_cast<uintptr_t>(userPtr);
  struct mcclDevrState* devr = &comm->devrState;
  struct mcclDevrWindow* win;

  win = (struct mcclDevrWindow*)malloc(sizeof(struct mcclDevrWindow));
  memset(win, 0, sizeof(*win));
  win->comm = comm;
  win->memory = mem;
  win->size = userSize;
  win->bigOffset = mem->bigOffset + memOffset;
  // The synthetic mixed/scanned VA is not represented by its first handle.
  // Its per-segment GIN registrations have their own lifetime; do not publish
  // a false (whole range, first allocation handle) into the memory manager.
  win->trackedMemAddr = mem->singleAllocation ? mem->primaryAddr : nullptr;
  win->trackedMemSize = mem->singleAllocation ? mem->size : 0;
  win->winFlags = winFlags;
  win->localRegHandle = localReg;
  win->ginOffset = memOffset;
  for (int i = 0; i < MCCL_GIN_MAX_CONTEXTS; i++) {
    win->ginHostWins[i] = mem->ginHostWins[i];
  }
  if (userPtr == nullptr) {
    // Null means caller has no VA and will use the lsa team flat VA address.
    win->userPtr = (char*)devr->lsaFlatBase + (devr->lsaSelf*devr->bigSize) + mem->bigOffset;
  } else {
    win->userPtr = userPtr;
  }

  struct mcclWindow_vidmem* winDev;
  struct mcclWindow_vidmem* winDevHost;
  MCCLCHECK(mcclShadowPoolAlloc(&devr->shadows, &winDev, &winDevHost, stream));
  win->vidmem = winDev;
  winDevHost->lsaFlatBase = mcclDevrWinRegEnabled(winFlags, mcclDevrRegisterLsa)
      ? (char*)devr->lsaFlatBase + win->bigOffset : nullptr;
  winDevHost->mcOffset4K = win->bigOffset>>12;
  winDevHost->stride4G = devr->bigSize>>32;
  winDevHost->lsaRank = devr->lsaSelf;
  winDevHost->worldRank = comm->rank;
  winDevHost->winHost = (void*)win;
  winDevHost->winFlags = winFlags;
  winDevHost->localBase = (char*)win->userPtr;
  winDevHost->ginOffset4K = memOffset>>12;
  for (int i=0; i < MCCL_GIN_MAX_CONTEXTS; i++) {
    winDevHost->ginWins[i] = mem->ginDevWins[i];
  }
  mcclResult_t segmentRet = symWindowUpdateGinSegments(comm, win, winDevHost, stream);
  if (segmentRet != mcclSuccess) {
    (void)mcclShadowPoolFree(&devr->shadows, winDev, stream);
    free(win);
    return segmentRet;
  }
  MUSACHECK(musaMemcpyAsync(winDev, winDevHost, sizeof(struct mcclWindow_vidmem), musaMemcpyHostToDevice, stream));

  MCCLCHECK(symWindowTableInitOnce(comm, stream)); // ensure devr->windowTable exists
  struct mcclDevCommWindowTable* tableDev = devr->windowTable;
  while (true) {
    struct mcclDevCommWindowTable* tableHost;
    MCCLCHECK(mcclShadowPoolToHost(&devr->shadows, tableDev, &tableHost));
    int i = 0;
    while (i < 32 && tableHost->entries[i].window != nullptr) i += 1;
    if (i < 32) {
      tableHost->entries[i].base = userAddr;
      tableHost->entries[i].size = userSize;
      tableHost->entries[i].window = winDev;
      MUSACHECK(musaMemcpyAsync(&tableDev->entries[i], &tableHost->entries[i], sizeof(tableHost->entries[i]), musaMemcpyHostToDevice, stream));
      break;
    }
    if (tableHost->next == nullptr) {
      MCCLCHECK(mcclShadowPoolAlloc<mcclDevCommWindowTable>(&devr->shadows, &tableHost->next, nullptr, stream));
      MUSACHECK(musaMemcpyAsync(&tableDev->next, &tableHost->next, sizeof(tableHost->next), musaMemcpyHostToDevice, stream));
    }
    tableDev = tableHost->next;
  }

  { // insert into winSorted[]
    int i = listFindSortedLub(&mcclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount, userAddr);
    struct mcclDevrWindowSorted winSort;
    winSort.userAddr = userAddr;
    winSort.size = userSize;
    winSort.win = win;
    listInsert(&devr->winSorted, &devr->winSortedCapacity, &devr->winSortedCount, i, winSort);
  }

  {
    std::lock_guard<std::mutex> lock(gWinDevToHostMutex);
    MCCLCHECK(mcclIntruAddressMapInsert(&gWinDevToHostMap, winDev, win));
  }

  if (outWinDev) *outWinDev = winDev;
  if (outWin) *outWin = win;
  return mcclSuccess;
}

mcclResult_t mcclDevrEnableGin(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  struct mcclDevrState* devr = &comm->devrState;
  musaStream_t stream = nullptr;
  int registeredMems = 0;

  if (devr->ginEnabled) return mcclSuccess;

  MCCLCHECKGOTO(mcclGinConnectOnce(comm), ret, fail);
  for (struct mcclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
    MCCLCHECKGOTO(symMemoryRegisterGin(comm, mem), ret, fail);
    registeredMems++;
  }

  if (devr->winSortedCount > 0) {
    MUSACHECKGOTO(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking), ret, fail);
    for (int i = 0; i < devr->winSortedCount; i++) {
      struct mcclDevrWindow* win = devr->winSorted[i].win;
      struct mcclWindow_vidmem* winHost;
      MCCLCHECKGOTO(mcclShadowPoolToHost(&devr->shadows, win->vidmem, &winHost), ret, fail_stream);
      winHost->ginOffset4K = (win->bigOffset - win->memory->bigOffset)>>12;
      for (int j = 0; j < MCCL_GIN_MAX_CONTEXTS; j++) {
        win->ginHostWins[j] = win->memory->ginHostWins[j];
        winHost->ginWins[j] = win->memory->ginDevWins[j];
      }
      MCCLCHECKGOTO(symWindowUpdateGinSegments(comm, win, winHost, stream), ret, fail_stream);
      MUSACHECKGOTO(musaMemcpyAsync(win->vidmem, winHost, sizeof(struct mcclWindow_vidmem),
                                    musaMemcpyHostToDevice, stream), ret, fail_stream);
    }
    MUSACHECKGOTO(musaStreamSynchronize(stream), ret, fail_stream);
  }
  devr->ginEnabled = true;

exit:
  if (stream != nullptr) MUSACHECK(musaStreamDestroy(stream));
  return ret;
fail_stream:
fail:
  for (struct mcclDevrMemory* mem = devr->memHead; mem != nullptr && registeredMems > 0;
       mem = mem->next, registeredMems--) {
    symMemoryDeregisterGin(comm, mem);
    symMemoryFreeSegmentMetadata(mem);
  }
  devr->ginEnabled = false;
  goto exit;
}

static mcclResult_t symWindowDestroy(struct mcclComm* comm, struct mcclWindow_vidmem* winDev, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  struct mcclDevrState* devr = &comm->devrState;
  struct mcclWindow_vidmem* winDevHost;
  struct mcclDevrWindow* winHost;

  {
    std::lock_guard<std::mutex> lock(gWinDevToHostMutex);
    MCCLCHECKGOTO(mcclIntruAddressMapRemove(&gWinDevToHostMap, winDev), ret, fail);
  }

  MCCLCHECKGOTO(mcclShadowPoolToHost(&devr->shadows, winDev, &winDevHost), ret, fail);
  winHost = (struct mcclDevrWindow*)winDevHost->winHost;

  mcclUntrackWindowPersistBestEffort(comm, winHost);
  symMemoryDropRef(comm, winHost->memory);

  { struct mcclDevCommWindowTable* tableDev = devr->windowTable;
    while (true) {
      struct mcclDevCommWindowTable* tableHost;
      MCCLCHECKGOTO(mcclShadowPoolToHost(&devr->shadows, tableDev, &tableHost), ret, remove_winSorted);
      int i = 0;
      while (i < 32 && tableHost->entries[i].window != winDev) i += 1;
      if (i < 32) {
        memset(&tableHost->entries[i], 0, sizeof(tableHost->entries[i]));
        MUSACHECKGOTO(musaMemsetAsync(&tableDev->entries[i], 0, sizeof(tableDev->entries[i]), stream), ret, remove_winSorted);
        break;
      }
      if (tableHost->next == nullptr) break; // Error didn't find window in table
      tableDev = tableHost->next;
    }
  }
  if (winDevHost->ginMultiSegmentWins != nullptr) {
    MCCLCHECKGOTO(mcclShadowPoolFree(&devr->shadows, winDevHost->ginMultiSegmentWins, stream), ret, remove_winSorted);
    winDevHost->ginMultiSegmentWins = nullptr;
    winDevHost->numSegments = 0;
  }
  MCCLCHECKGOTO(mcclShadowPoolFree(&devr->shadows, winDev, stream), ret, remove_winSorted);

  MCCLCHECKGOTO(mcclCommDeregister(comm, winHost->localRegHandle), ret, remove_winSorted);

remove_winSorted:
  { int i = listFindSortedLub(&mcclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount, reinterpret_cast<uintptr_t>(winHost->userPtr));
    i -= 1; // least upper bound is just after ours.
    listRemove(devr->winSorted, &devr->winSortedCount, i);
  }
  free(winHost);
fail:
  return ret;
}

mcclResult_t mcclDevrWindowRegisterInGroup(
    struct mcclComm* comm,
    void* userPtr, size_t userSize, int winFlags, mcclWindow_t* outWinDev
  ) {
  mcclResult_t ret = mcclSuccess;
  MUdeviceptr memAddr = 0;
  size_t memSize = 0;
  MUmemGenericAllocationHandle memHandle = 0x0;
  size_t memOffset;
  struct mcclDevrMemory* mem = nullptr;
  struct mcclDevrWindow* winHost = nullptr;
  musaStream_t stream = nullptr;
  void* localRegHandle = nullptr;
  bool hostOverlay = false;
  size_t deviceSegmentSize = 0;
  size_t discoveredSizes[3] = {};
  int discoveredTypes[3] = {};
  int discoveredNumSegments = 0;
  bool usingGranuleScan = false;

  // GIN-only windows are registered segment-by-segment by symMemoryRegisterGin.
  // Registering the complete mixed VA through the generic local-registration
  // cache would treat the device+host overlay as one allocation and reject it
  // before segment discovery.
  if (!(winFlags & MCCL_WIN_GIN_ONLY)) {
    MCCLCHECKGOTO(mcclCommRegister(comm, userPtr, userSize, &localRegHandle), ret, fail);
  }

  if (!comm->symmetricSupport) {
    // We just return the local registration handle directly in this case, as there's no reason to allocate the
    // mcclWindow_vidmem structure on the device, etc.
    *outWinDev = reinterpret_cast<struct mcclWindow_vidmem*>(localRegHandle);
    return mcclSuccess;
  }
  if (winFlags & MCCL_WIN_COLL_SYMMETRIC) {
    // Defer symmetric kernel init until at least one window with that flag exists.
    MCCLCHECKGOTO(mcclSymkInitOnce(comm), ret, fail_locReg);
  }

  // Prefer the native range query.  Only GIN-only mixed windows use the
  // compatibility scanner when the one-time capability probe rejected it.
  if ((winFlags & MCCL_WIN_GIN_ONLY) && !comm->devrState.addressRangeSupported) {
    usingGranuleScan = true;
    MCCLCHECKGOTO(mcclDiscoverSegmentsByGranule(
        comm, userPtr, userSize, comm->devrState.granularity,
        discoveredSizes, discoveredTypes, 3, &discoveredNumSegments, &memHandle),
        ret, fail_locReg);
    memAddr = reinterpret_cast<MUdeviceptr>(userPtr);
    memSize = userSize;
    deviceSegmentSize = discoveredSizes[0];
    for (int i = 0; i < discoveredNumSegments; i++)
      hostOverlay = hostOverlay || discoveredTypes[i] == MU_MEM_LOCATION_TYPE_HOST_NUMA;
  } else {
    // Get the device VMM prefix.  In the explicit GIN-only compatibility path,
    // a mapped Linux suffix is accepted as the HOST_NUMA segment.
    MUCHECKGOTO(muMemGetAddressRange(&memAddr, &memSize, reinterpret_cast<MUdeviceptr>(userPtr)), ret, fail_locReg);
  }
  WARN("mixed-window range user=%p size=%zu base=%p range=%zu flags=0x%x", userPtr, userSize,
       (void*)memAddr, memSize, winFlags);
  if (!usingGranuleScan) deviceSegmentSize = memSize;
  if ((winFlags & MCCL_WIN_GIN_ONLY) && !usingGranuleScan &&
      userPtr == (void*)memAddr && userSize > memSize) {
    // A suffix can contain host AND a second device allocation. Validate and
    // discover it instead of labelling the entire suffix as host memory.
    usingGranuleScan = true;
    MCCLCHECKGOTO(mcclDiscoverSegmentsByGranule(
        comm, userPtr, userSize, comm->devrState.granularity,
        discoveredSizes, discoveredTypes, 3, &discoveredNumSegments, &memHandle),
        ret, fail_locReg);
    for (int i = 0; i < discoveredNumSegments; ++i)
      hostOverlay = hostOverlay || discoveredTypes[i] == MU_MEM_LOCATION_TYPE_HOST_NUMA;
    deviceSegmentSize = discoveredSizes[0];
    memSize = userSize;
  }
  if (!hostOverlay && userSize > memSize) {
    ret = mcclInvalidArgument;
    goto fail_locReg;
  }
  memOffset = reinterpret_cast<MUdeviceptr>(userPtr) - memAddr;
  if (memOffset%MCCL_WIN_REQUIRED_ALIGNMENT != 0) {
    WARN("Window address must be suitably aligned.");
    ret = mcclInvalidArgument;
    goto fail_locReg;
  }

  if (!usingGranuleScan)
    MUCHECKGOTO(muMemRetainAllocationHandle(&memHandle, reinterpret_cast<void*>(memAddr)), ret, fail_locReg);
  WARN("mixed-window retained handle=%llu", (unsigned long long)memHandle);

  // Trade cumem handle for mcclDevrMemory*
  MCCLCHECKGOTO(symMemoryObtain(comm, memHandle, (void*)memAddr, memSize, winFlags,
                                usingGranuleScan ? discoveredNumSegments : (hostOverlay ? 2 : 1),
                                hostOverlay, deviceSegmentSize,
                                &mem, usingGranuleScan ? discoveredSizes : nullptr,
                                usingGranuleScan ? discoveredTypes : nullptr,
                                !usingGranuleScan && !hostOverlay), ret, fail_locReg_memHandle);
  WARN("mixed-window memory obtained mem=%p", (void*)mem);
  memHandle = 0x0; // symMemoryObtain took our reference

  // RMA setup may enable GIN after symMemoryObtain; keep registration and
  // deregistration paired for this memory before creating the window.
  if (comm->devrState.ginEnabled && !mem->ginRegistered) {
    MCCLCHECKGOTO(symMemoryRegisterGin(comm, mem), ret, fail_locReg_memHandle_mem);
    WARN("mixed-window gin registered segments=%d", mem->numGinSegments);
  }

  MUSACHECKGOTO(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking), ret, fail_locReg_memHandle_mem);

  MCCLCHECKGOTO(symWindowCreate(
      comm, mem, memOffset, userPtr, userSize, winFlags, localRegHandle,
      outWinDev, &winHost, stream
    ), ret, fail_locReg_memHandle_mem_stream);
  WARN("mixed-window device window created");
  mem = nullptr; // symWindowCreate took our reference

  MUSACHECKGOTO(musaStreamSynchronize(stream), ret, fail_locReg_memHandle_mem_stream_win);

  // symWindowCreate needs barrier.
  MCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xbeef), ret, fail_locReg_memHandle_mem_stream_win);

  mcclTrackWindowPersistBestEffort(comm, winHost);

  musaStreamDestroy(stream);
  return ret;

fail_locReg_memHandle_mem_stream_win:
  symWindowDestroy(comm, *outWinDev, stream);
  *outWinDev = nullptr;
  musaStreamSynchronize(stream);
fail_locReg_memHandle_mem_stream:
  musaStreamDestroy(stream);
fail_locReg_memHandle_mem:
  symMemoryDropRef(comm, mem);
fail_locReg_memHandle:
  if (memHandle != 0x0) { MUCHECKIGNORE(muMemRelease(memHandle)); }
fail_locReg:
  mcclCommDeregister(comm, localRegHandle);
fail:
  *outWinDev = nullptr;
  return ret;
}

static mcclResult_t deepCopyDevCommRequirements(
    struct mcclDevCommRequirements const* src,
    struct mcclDevCommRequirements** dst
) {
  mcclResult_t ret = mcclSuccess;
  struct mcclDevResourceRequirements **dstRes;
  struct mcclTeamRequirements **dstTeam;

  MCCLCHECK(mcclCalloc(dst, 1));
  **dst = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;

  // Copy the entire struct now and clone linked lists below. The source may
  // be smaller than the current type if it came from an older header.
  size_t copySize = mcclRequirementsUseLegacyDeviceLayout(src->size)
    ? offsetof(mcclDevCommRequirements, worldGinBarrierCount) + sizeof(int) : src->size;
  memcpy(*dst, src, copySize);
  if (mcclRequirementsUseLegacyDeviceLayout(src->size)) {
    (*dst)->ginVaSignalsRequired = false;
    (*dst)->ginCustomStride = 0;
  }
  if (src->size == sizeof(mcclDevCommRequirementsCapabilitiesLegacy)) {
    const auto* legacy = reinterpret_cast<const mcclDevCommRequirementsCapabilitiesLegacy*>(src);
    (*dst)->ginStrongSignalsRequired = legacy->ginStrongSignalsRequired;
    (*dst)->ginVaSignalsRequired = legacy->ginVASignalsRequired;
    (*dst)->ginCustomStride = legacy->ginCustomStride;
    (*dst)->cftCaps = legacy->ginCFTRequired ? MCCL_CFT : MCCL_CFT_NONE;
  }

  // Only owned nodes may be freed if a later allocation fails.
  (*dst)->resourceRequirementsList = nullptr;
  (*dst)->teamRequirementsList = nullptr;

  dstRes = &(*dst)->resourceRequirementsList;
  for (struct mcclDevResourceRequirements* rr = src->resourceRequirementsList; rr != nullptr; rr = rr->next) {
    MCCLCHECKGOTO(mcclCalloc(dstRes, 1), ret, fail);
    **dstRes = *rr;
    (*dstRes)->next = nullptr;
    dstRes = &(*dstRes)->next;
  }

  dstTeam = &(*dst)->teamRequirementsList;
  for (struct mcclTeamRequirements* tr = src->teamRequirementsList; tr != nullptr; tr = tr->next) {
    MCCLCHECKGOTO(mcclCalloc(dstTeam, 1), ret, fail);
    (*dstTeam)->team = tr->team;
    (*dstTeam)->multimem = tr->multimem;
    (*dstTeam)->outMultimemHandle = tr->outMultimemHandle;
    dstTeam = &(*dstTeam)->next;
  }

exit:
  return ret;
fail:
  freeDevCommRequirements(*dst);
  *dst = nullptr;
  goto exit;
}

void freeDevCommRequirements(
    struct mcclDevCommRequirements* reqs
) {
  if (reqs) {
    while (reqs->resourceRequirementsList) {
      struct mcclDevResourceRequirements* rr_next = reqs->resourceRequirementsList->next;
      free(reqs->resourceRequirementsList);
      reqs->resourceRequirementsList = rr_next;
    }

    while (reqs->teamRequirementsList) {
      struct mcclTeamRequirements* tr_next = reqs->teamRequirementsList->next;
      free(reqs->teamRequirementsList);
      reqs->teamRequirementsList = tr_next;
    }

    free(reqs);
  }
}

static bool mcclGinResourcesRequested(struct mcclDevCommRequirements const* reqs) {
  bool requestedGinResources = reqs->ginSignalCount > 0 || reqs->ginCounterCount > 0 ||
                               reqs->barrierCount > 0 || reqs->railGinBarrierCount > 0 ||
                               reqs->worldGinBarrierCount > 0;

  struct mcclDevResourceRequirements* node = reqs->resourceRequirementsList;
  while (!requestedGinResources && node != nullptr) {
    requestedGinResources = node->ginSignalCount > 0 || node->ginCounterCount > 0;
    node = node->next;
  }

  return requestedGinResources;
}

static bool mcclGinConnectionTypeIsValid(mcclGinConnectionType_t type) {
  return type == MCCL_GIN_CONNECTION_NONE || type == MCCL_GIN_CONNECTION_FULL ||
         type == MCCL_GIN_CONNECTION_RAIL || type == MCCL_GIN_CONNECTION_CUSTOM_STRIDE;
}

static mcclResult_t validateNonNegativeRequirement(int value, const char* name) {
  if (value < 0) {
    WARN("Cannot create device communicator: %s must be non-negative", name);
    return mcclInvalidArgument;
  }
  return mcclSuccess;
}

static mcclResult_t validateDevCommRequirements(
    struct mcclDevCommRequirements const* reqs
  ) {
  MCCLCHECK(validateNonNegativeRequirement(reqs->barrierCount, "barrierCount"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->lsaBarrierCount, "lsaBarrierCount"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->railGinBarrierCount, "railGinBarrierCount"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->lsaLLA2ABlockCount, "lsaLLA2ABlockCount"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->lsaLLA2ASlotCount, "lsaLLA2ASlotCount"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->ginContextCount, "ginContextCount"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->ginSignalCount, "ginSignalCount"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->ginCounterCount, "ginCounterCount"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->ginQueueDepth, "ginQueueDepth"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->worldGinBarrierCount, "worldGinBarrierCount"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->ginCustomStride, "ginCustomStride"));
  MCCLCHECK(validateNonNegativeRequirement(reqs->cftBarrierCount, "cftBarrierCount"));
  if (reqs->cftCaps != MCCL_CFT_NONE || reqs->cftBarrierCount != 0) {
    WARN("CFT device resources are not supported on this platform");
    return mcclInvalidUsage;
  }
  if (reqs->ginType != MCCL_GIN_TYPE_NONE && reqs->ginType != MCCL_GIN_TYPE_PROXY &&
      reqs->ginType != MCCL_GIN_TYPE_GDAKI) return mcclInvalidUsage;

  if (!mcclGinConnectionTypeIsValid(reqs->ginConnectionType)) {
    WARN("Cannot create device communicator: ginConnectionType is invalid");
    return mcclInvalidArgument;
  }

  for (struct mcclDevResourceRequirements* rr = reqs->resourceRequirementsList; rr != nullptr; rr = rr->next) {
    MCCLCHECK(validateNonNegativeRequirement(rr->ginSignalCount, "resourceRequirementsList.ginSignalCount"));
    MCCLCHECK(validateNonNegativeRequirement(rr->ginCounterCount, "resourceRequirementsList.ginCounterCount"));
  }

  return mcclSuccess;
}

static void freeDevCommCreateTask(
    struct mcclDevrCommCreateTask* task
  ) {
  if (task != nullptr) {
    freeDevCommRequirements(task->reqs);
    free(task);
  }
}

mcclResult_t mcclDevrCommCreateInternal(
    struct mcclComm* comm,
    struct mcclDevCommRequirements const* reqs, struct mcclDevComm* userDevComm
  ) {
  // Build in the runtime layout, then copy exactly the caller's device ABI.
  // Older headers built from the 2.32.3 development line share the version number but have a shorter reqs.
  mcclDevComm currentDevComm{};
  mcclDevComm* outDevComm = &currentDevComm;
  mcclResult_t ret = mcclSuccess;
  struct mcclDevrState* devr = &comm->devrState;
  struct mcclTeam world = mcclTeamWorld(comm);
  struct mcclTeam lsa = mcclTeamInnerFactor(world, devr->lsaSize);
  bool ginActivated = false;
  struct mcclDevrTeam* tmLsa;
  size_t bufSizeTotal;
  int nGinContexts = 0;
  int ginSignalTotal = 0, ginCounterTotal = 0;
  struct mcclDevResourceRequirements* resReqsHead;
  struct mcclDevResourceRequirements lsaBarReq;
  musaStream_t stream = nullptr;
  struct mcclDevResourceRequirements railGinBarrierReq;
  struct mcclDevResourceRequirements worldGinBarrierReq;
  MUmemGenericAllocationHandle memHandle = 0x0;
  struct mcclDevrMemory* mem = nullptr;
  struct mcclDevrWindow* win = nullptr;
  struct mcclWindow_vidmem* winHost = nullptr;
  size_t ginSignalShadowsOffset = 0;

  mcclGinConnectionType_t requestedConnectionType = reqs->ginConnectionType;
  if (reqs->ginForceEnable) requestedConnectionType = MCCL_GIN_CONNECTION_FULL;

  MCCLCHECK(validateDevCommRequirements(reqs));
  if (reqs->ginType != MCCL_GIN_TYPE_NONE) {
    mcclGinType_t available;
    MCCLCHECK(getGlobalGinType(comm, &available));
    if (available != reqs->ginType) {
      WARN("Requested GIN backend %d is unavailable", int(reqs->ginType));
      return mcclInvalidUsage;
    }
  }

  bool requestedGinResources = mcclGinResourcesRequested(reqs);
  if (requestedGinResources && requestedConnectionType == MCCL_GIN_CONNECTION_NONE) {
    WARN("User requested GIN resources but did not request GIN to be enabled!");
    return mcclInvalidArgument;
  }
  if (requestedConnectionType != MCCL_GIN_CONNECTION_NONE) {
    if (comm->globalGinSupport == MCCL_GIN_CONNECTION_NONE) {
      WARN("User requested GIN connection type but the communicator does not support GIN");
      return mcclInvalidUsage;
    }
    if (requestedConnectionType == MCCL_GIN_CONNECTION_FULL &&
        comm->globalGinSupport == MCCL_GIN_CONNECTION_RAIL) {
      WARN("User requested GIN connection type MCCL_GIN_CONNECTION_FULL but the communicator supports only MCCL_GIN_CONNECTION_RAIL");
      return mcclInvalidArgument;
    }
    if (requestedConnectionType == MCCL_GIN_CONNECTION_CUSTOM_STRIDE) {
      int physicalStride = comm->globalGinSupport == MCCL_GIN_CONNECTION_RAIL
          ? (devr->lsaSize > 0 ? devr->lsaSize : 1) : 1;
      if (reqs->ginCustomStride <= 0 || reqs->ginCustomStride > comm->nRanks ||
          comm->nRanks % reqs->ginCustomStride != 0 ||
          reqs->ginCustomStride % physicalStride != 0) {
        WARN("Invalid custom GIN stride %d (physical stride=%d, nRanks=%d)",
             reqs->ginCustomStride, physicalStride, comm->nRanks);
        return mcclInvalidArgument;
      }
    }
    if (comm->sharedRes->ginState.connected &&
        comm->sharedRes->ginState.ginConnectionType == MCCL_GIN_CONNECTION_RAIL &&
        requestedConnectionType == MCCL_GIN_CONNECTION_FULL) {
      WARN("User requested GIN connection type MCCL_GIN_CONNECTION_FULL but the communicator is already connected with MCCL_GIN_CONNECTION_RAIL");
      return mcclInvalidArgument;
    }
  }

  if (requestedConnectionType == MCCL_GIN_CONNECTION_CUSTOM_STRIDE)
    comm->sharedRes->ginState.requestedGinStride = reqs->ginCustomStride;
  else if (requestedConnectionType == MCCL_GIN_CONNECTION_RAIL)
    comm->sharedRes->ginState.requestedGinStride = devr->lsaSize;
  else if (requestedConnectionType == MCCL_GIN_CONNECTION_FULL)
    comm->sharedRes->ginState.requestedGinStride = 1;

  // GIN_CONNECTION_NONE keeps LSA-only creation independent of NIC resources.
  if (requestedConnectionType != MCCL_GIN_CONNECTION_NONE) {
    ginActivated = !devr->ginEnabled;
    devr->ginEnabled = true;
  }

  if (ginActivated) {
    comm->sharedRes->ginState.queueDepth = reqs->ginQueueDepth;
    comm->sharedRes->ginState.trafficClass = reqs->ginTrafficClass;
    comm->sharedRes->ginState.requestedContextCount = reqs->ginContextCount;
    MCCLCHECKGOTO(mcclGinConnectOnce(comm), ret, fail);
    // Register all preexisting memories with GIN. Update the windows later when
    // we have a stream.
    for (struct mcclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
      MCCLCHECKGOTO(symMemoryRegisterGin(comm, mem), ret, fail);
    }
  }
  if (requestedConnectionType != MCCL_GIN_CONNECTION_NONE) {
    mcclGinRuntimeProperties ginCapabilities;
    MCCLCHECKGOTO(mcclGinGetCommCapabilities(comm, &ginCapabilities), ret, fail);
    mcclGinRequirements ginRequirements = {};
    // GIN barriers use an explicit strong signal even when user kernels only
    // request weak signals. Include that internal requirement in capability
    // validation instead of relying on the public initializer default.
    const bool ginBarrierStrongSignalsRequired =
        reqs->barrierCount > 0 || reqs->railGinBarrierCount > 0 ||
        reqs->worldGinBarrierCount > 0;
    ginRequirements.strongSignalsRequired =
        reqs->ginStrongSignalsRequired || ginBarrierStrongSignalsRequired;
    ginRequirements.vaSignalsRequired = reqs->ginVASignalsRequired;
    ginRequirements.customStride = mcclRequirementsUseLegacyDeviceLayout(reqs->size) ||
      reqs->ginConnectionType == MCCL_GIN_CONNECTION_CUSTOM_STRIDE ? reqs->ginCustomStride : 0;
    ginRequirements.cftRequired = reqs->cftCaps != MCCL_CFT_NONE;
    ret = mcclGinValidateRequirements(&ginRequirements, &ginCapabilities);
    if (ret != mcclSuccess) {
      WARN("Cannot create device communicator: requested GIN capability is unsupported "
           "(strong=%d required=%d, va=%d required=%d, cft=%d required=%d, "
           "customStride=%d supported=%d stride=%d)",
           ginCapabilities.supportsStrongSignals, ginRequirements.strongSignalsRequired,
           ginCapabilities.supportsVASignals, reqs->ginVASignalsRequired,
           ginCapabilities.supportsCFT, reqs->ginCFTRequired,
           reqs->ginCustomStride, ginCapabilities.supportsCustomStride,
           ginCapabilities.rankStride);
      goto fail;
    }
  }
  if (devr->ginEnabled) {
    // Context pools are rounded independently from physical connections.
    // Keep the logical context count here; connection metadata is published
    // separately below.
    nGinContexts = comm->sharedRes->ginState.ginContextCount;
  }

  memset(outDevComm, 0, sizeof(*outDevComm));
  outDevComm->magic = MCCL_API_MAGIC;
  outDevComm->version = MCCL_VERSION_CODE;
  outDevComm->rank = comm->rank;
  outDevComm->nRanks = comm->nRanks;
  outDevComm->nRanks_rcp32 = idivRcp32(comm->nRanks);
  outDevComm->lsaRank = devr->lsaSelf;
  outDevComm->lsaSize = devr->lsaSize;
  outDevComm->lsaSize_rcp32 = idivRcp32(devr->lsaSize);
  outDevComm->ginStrongLegacySignals = reqs->ginStrongSignalsRequired;
  outDevComm->abortFlag = comm->abortFlagDev;
  outDevComm->ucLeId = outDevComm->mcLeId = uint32_t(-1);

  MCCLCHECKGOTO(symTeamObtain(comm, lsa, /*multicast=*/reqs->lsaMultimem, &tmLsa), ret, fail);
  outDevComm->lsaMultimem.mcBasePtr = tmLsa->mcBasePtr;

  { struct mcclTeamRequirements* tr = reqs->teamRequirementsList;
    while (tr != nullptr) {
      if (tr->multimem) {
        struct mcclDevrTeam* tm;
        MCCLCHECKGOTO(symTeamObtain(comm, tr->team, tr->multimem, &tm), ret, fail);
        if (tr->outMultimemHandle != nullptr) tr->outMultimemHandle->mcBasePtr = tm->mcBasePtr;
      }
      tr = tr->next;
    }
  }

  resReqsHead = reqs->resourceRequirementsList;

  mcclLsaBarrierCreateRequirement(lsa, std::max(reqs->barrierCount, reqs->lsaBarrierCount), &outDevComm->lsaBarrier, &lsaBarReq);
  lsaBarReq.next = resReqsHead;
  resReqsHead = &lsaBarReq;

  mcclGinBarrierCreateRequirement(comm, mcclTeamRail(comm), std::max(reqs->barrierCount, reqs->railGinBarrierCount), &outDevComm->railGinBarrier, &railGinBarrierReq);
  railGinBarrierReq.next = resReqsHead;
  resReqsHead = &railGinBarrierReq;

  mcclGinBarrierCreateRequirement(comm, world, std::max(reqs->barrierCount, reqs->worldGinBarrierCount), &outDevComm->worldGinBarrier, &worldGinBarrierReq);
  worldGinBarrierReq.next = resReqsHead;
  resReqsHead = &worldGinBarrierReq;

  { struct mcclDevResourceRequirements* rr = resReqsHead;
    bufSizeTotal = 0;
    ginSignalTotal = reqs->ginSignalCount;
    ginCounterTotal = reqs->ginCounterCount;
    while (rr != nullptr) {
      bufSizeTotal = alignUp(bufSizeTotal, std::max<size_t>(128, rr->bufferAlign));
      if (rr->outBufferHandle != nullptr) *rr->outBufferHandle = bufSizeTotal/128;
      if (rr->outGinSignalStart != nullptr) *rr->outGinSignalStart = ginSignalTotal;
      if (rr->outGinCounterStart != nullptr) *rr->outGinCounterStart = ginCounterTotal;
      bufSizeTotal += rr->bufferSize;
      ginSignalTotal += rr->ginSignalCount;
      ginCounterTotal += rr->ginCounterCount;
      rr = rr->next;
    }
    bufSizeTotal= alignUp(bufSizeTotal, 128);
    ginSignalShadowsOffset = bufSizeTotal;
    bufSizeTotal += nGinContexts*ginSignalTotal*sizeof(uint64_t); // include signal shadows
    // A counter-only communicator still needs a window that owns its pool
    // allocation, including when an old-layout DevComm is copied by value.
    if (bufSizeTotal == 0 && ginCounterTotal != 0) bufSizeTotal = sizeof(uint64_t);
    bufSizeTotal = alignUp(bufSizeTotal, devr->granularity);
  }
  // Copy the handles after resource offsets and signal IDs have been assigned.
  outDevComm->hybridLsaBarrier = outDevComm->lsaBarrier;
  outDevComm->hybridRailGinBarrier = outDevComm->railGinBarrier;
  outDevComm->hybridDenseGinBarrier = outDevComm->worldGinBarrier;

  MUSACHECKGOTO(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking), ret, fail);
  if (ginActivated) {
    // Now update the GIN handles in all existing windows. Registration of memories happened above.
    for (int i=0; i < devr->winSortedCount; i++) {
      struct mcclDevrWindow* win = devr->winSorted[i].win;
      struct mcclWindow_vidmem* winHost;
      MCCLCHECKGOTO(mcclShadowPoolToHost(&devr->shadows, win->vidmem, &winHost), ret, fail_stream);
      winHost->ginOffset4K = (win->bigOffset - win->memory->bigOffset)>>12;
      for (int i=0; i < MCCL_GIN_MAX_CONTEXTS; i++) {
        win->ginHostWins[i] = win->memory->ginHostWins[i];
        winHost->ginWins[i] = win->memory->ginDevWins[i];
      }
      MCCLCHECKGOTO(symWindowUpdateGinSegments(comm, win, winHost, stream), ret, fail_stream);
      MUSACHECKGOTO(musaMemcpyAsync(win->vidmem, winHost, sizeof(struct mcclWindow_vidmem), musaMemcpyHostToDevice, stream), ret, fail_stream);
    }
  }

  MCCLCHECKGOTO(symWindowTableInitOnce(comm, stream), ret, fail_stream); // ensure devr->windowTable exists
  outDevComm->windowTable = devr->windowTable;

  if (bufSizeTotal == 0) {
    outDevComm->resourceWindow = nullptr;
    outDevComm->resourceWindow_inlined = {};
  } else {
    MUmemAllocationProp memProp = {};
    memProp.type = MU_MEM_ALLOCATION_TYPE_PINNED;
    memProp.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    memProp.requestedHandleTypes = mcclMuMemHandleType;
    // We have to assume that if GIN is possible it might be requested in the future,
    // even on single node.
    memProp.allocFlags.gpuDirectRDMACapable = comm->sharedRes->ginState.mcclGin != nullptr ? 1 : 0;
    memProp.location.id = comm->musaDev;

    MUCHECKGOTO(muMemCreate(&memHandle, bufSizeTotal, &memProp, 0), ret, fail_stream);
    MCCLCHECKGOTO(symMemoryObtain(comm, memHandle, NULL, bufSizeTotal, 0,
                                  1, false, bufSizeTotal, &mem), ret, fail_stream_mem);
    memHandle = 0x0; // Reference given to symMemoryObtain

    MCCLCHECKGOTO(symWindowCreate( // Requires world barrier afterward.
      comm, mem, /*memOffset=*/0, nullptr, bufSizeTotal, /*winFlags=*/0,
      /*localReg=*/nullptr, &outDevComm->resourceWindow, &win,
      stream), ret, fail_stream_mem);
    mem = nullptr; // Reference given to symWindowCreate
    MCCLCHECKGOTO(mcclShadowPoolToHost(&devr->shadows, win->vidmem, &winHost), ret, fail_stream_mem_win);
    outDevComm->resourceWindow_inlined.lsaFlatBase = winHost->lsaFlatBase;
    outDevComm->resourceWindow_inlined.stride4G = winHost->stride4G;
    outDevComm->resourceWindow_inlined.mcOffset4K = winHost->mcOffset4K;
    outDevComm->ginSignalShadows = (uint64_t*)add4G((char*)winHost->lsaFlatBase + ginSignalShadowsOffset, winHost->lsaRank*winHost->stride4G);

    MUSACHECKGOTO(musaMemsetAsync(win->userPtr, 0, bufSizeTotal, stream), ret, fail_stream_mem_win);
  }
  if (devr->ginEnabled) {
    int nDevCommContexts = reqs->ginContextCount > 0 ? reqs->ginContextCount : nGinContexts;
    const int ginConnections = comm->sharedRes->ginState.ginCommCount;
    nDevCommContexts = ((nDevCommContexts + ginConnections - 1) / ginConnections) * ginConnections;
    nDevCommContexts = std::min(nDevCommContexts, nGinContexts);
    outDevComm->ginConnectionCount = ginConnections;
    outDevComm->ginContextCount = nDevCommContexts;
    outDevComm->ginConnectionRank = comm->sharedRes->ginState.ginConnectionRank;
    outDevComm->ginConnectionSize = comm->sharedRes->ginState.ginConnectionSize;
    outDevComm->ginConnectionStride = comm->sharedRes->ginState.ginConnectionStride;
    outDevComm->ginConnectionBase = comm->sharedRes->ginState.ginConnectionBase;
    outDevComm->ginContextStride = comm->sharedRes->ginState.ginContextStride;
    outDevComm->ginIsRailed = comm->sharedRes->ginState.ginConnectionType == MCCL_GIN_CONNECTION_RAIL;
    outDevComm->ginConnectionStride_rcp32 = idivRcp32(outDevComm->ginConnectionStride);
    outDevComm->ginSignalCount = ginSignalTotal;
    outDevComm->ginCounterCount = ginCounterTotal;
    MCCLCHECKGOTO(mcclGinAllocSignalsCounters(comm,
      ginSignalTotal, &outDevComm->ginSignalBase,
      ginCounterTotal, &outDevComm->ginCounterBase
    ), ret, fail_stream_mem_win);

    for (int connection=0;
         connection < comm->sharedRes->ginState.ginCommCount; connection++) {
      uint8_t ginType = (uint8_t)comm->sharedRes->ginState.ginDevHandles[connection]->netDeviceType;
      outDevComm->ginNetDeviceTypes[connection] = ginType;
      outDevComm->ginHandles[connection] = comm->sharedRes->ginState.ginDevHandles[connection]->handle;
    }
  }

  MUSACHECKGOTO(musaStreamSynchronize(stream), ret, fail_stream_mem_win_signals);

  MCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xbeef), ret, fail_stream_mem_win_signals);
  MUSACHECKGOTO(musaStreamDestroy(stream), ret, fail_stream_mem_win_signals);
  if (win != nullptr) {
    win->devCommGinSignalBase = outDevComm->ginSignalBase;
    win->devCommGinSignalCount = outDevComm->ginSignalCount;
    win->devCommGinCounterBase = outDevComm->ginCounterBase;
    win->devCommGinCounterCount = outDevComm->ginCounterCount;
  }
  // Legacy headers have no useRuntimeVersion field. An environment hint must
  // never change the layout expected by their already compiled device kernels.
  if (mcclRequirementsUseLegacyDeviceLayout(reqs->size)) {
    mcclDevCommCopyToLegacy(reinterpret_cast<mcclDevCommLegacy*>(userDevComm), *outDevComm);
  } else {
    *userDevComm = *outDevComm;
  }
  return ret;

fail_stream_mem_win_signals:
  if (devr->ginEnabled) {
    mcclGinFreeSignalsCounters(comm,
      outDevComm->ginSignalBase, outDevComm->ginSignalCount,
      outDevComm->ginCounterBase, outDevComm->ginCounterCount
    );
  }
fail_stream_mem_win:
  if (win != nullptr) symWindowDestroy(comm, win->vidmem, stream);
  musaStreamSynchronize(stream);
fail_stream_mem:
  if (memHandle != 0x0) { MUCHECKIGNORE(muMemRelease(memHandle)); }
  symMemoryDropRef(comm, mem);
fail_stream:
  musaStreamDestroy(stream);
fail:
  if (ginActivated && !comm->sharedRes->ginState.connected) {
    // GIN enablement is tentative until the connection exists. Roll it back so
    // a caller may retry without GIN instead of dereferencing a partially
    // connected context set.
    devr->ginEnabled = false;
  }
  return ret;
}

////////////////////////////////////////////////////////////////////////////////

MCCL_API(mcclResult_t, mcclCommWindowRegister, mcclComm_t comm, void* ptr, size_t size, mcclWindow_t* win, int winFlags);
mcclResult_t mcclCommWindowRegister(
    struct mcclComm* comm, void* userPtr, size_t userSize,
    struct mcclWindow_vidmem** outWinDev, int winFlags
  ) {
  mcclResult_t ret = mcclSuccess;
  int saveDev;
  struct mcclDevrRegTask* task;

  MCCLCHECK(mcclWindowCheckFlags(winFlags));
  MUSACHECK(musaGetDevice(&saveDev));
  MCCLCHECK(mcclGroupStartInternal());

  if (userPtr == nullptr || userSize == 0 || !(comm->symmetricSupport || mcclParamLocalRegister())) goto exit;

  MCCLCHECKGOTO(mcclCommEnsureReady(comm), ret, fail);
  MUSACHECKGOTO(musaSetDevice(comm->musaDev), ret, fail);

  MCCLCHECKGOTO(mcclDevrInitOnce(comm), ret, fail);

  MCCLCHECKGOTO(mcclCalloc(&task, 1), ret, fail);
  task->userPtr = userPtr;
  task->userSize = userSize;
  task->winFlags = winFlags;
  task->outWinDev = outWinDev;
  mcclIntruQueueEnqueue(&comm->devrState.regTaskQueue, task);
  mcclGroupCommJoin(comm, mcclGroupTaskTypeSymRegister);

exit:
  mcclGroupErrCheck(ret);
  MCCLCHECK(mcclGroupEndInternal());
  musaSetDevice(saveDev);
  return ret;
fail:
  goto exit;
}

MCCL_API(mcclResult_t, mcclCommWindowDeregister, mcclComm_t comm, mcclWindow_t win);
mcclResult_t mcclCommWindowDeregister(struct mcclComm* comm, struct mcclWindow_vidmem* winDev) {
  mcclResult_t ret = mcclSuccess;
  int saveDev;
  musaStream_t stream;

  if (comm == nullptr || winDev == nullptr) {
    ret = mcclInvalidArgument;
    goto exit;
  }

  if (!comm->symmetricSupport) {
    MCCLCHECKGOTO(mcclCommDeregister(comm, winDev), ret, fail);
    goto exit;
  }
  MUSACHECKGOTO(musaGetDevice(&saveDev), ret, fail);
  MUSACHECKGOTO(musaSetDevice(comm->musaDev), ret, fail);
  MUSACHECKGOTO(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking), ret, fail_dev);
  MCCLCHECKGOTO(symWindowDestroy(comm, winDev, stream), ret, fail_dev_stream);
fail_dev_stream:
  musaStreamSynchronize(stream);
  musaStreamDestroy(stream);
fail_dev:
  musaSetDevice(saveDev);
fail:
exit:
  return ret;
}

MCCL_API(mcclResult_t, mcclWinGetUserPtr, mcclComm_t comm, mcclWindow_t win, void** outUserPtr);
mcclResult_t mcclWinGetUserPtr(struct mcclComm* comm, struct mcclWindow_vidmem* win, void** outUserPtr) {
  MCCLCHECK(CommCheck(comm, __func__, "comm"));
  MCCLCHECK(PtrCheck(outUserPtr, __func__, "outUserPtr"));

  if (!comm->symmetricSupport) {
    if (win != nullptr) {
      WARN("mcclWinGetUserPtr: win must be NULL when symmetric registration "
           "is unsupported");
      return mcclInvalidArgument;
    }
    INFO(MCCL_INIT,
         "Rank %d: symmetric registration is not supported in this communicator.",
         comm->rank);
    *outUserPtr = nullptr;
    return mcclSuccess;
  }

  MCCLCHECK(PtrCheck(win, __func__, "win"));

  struct mcclDevrWindow* winHost = nullptr;
  struct mcclWindow_vidmem* winDevHost = nullptr;
  MCCLCHECK(mcclShadowPoolToHost(&comm->devrState.shadows, win, &winDevHost));
  if (winDevHost == nullptr) {
    WARN("window %p does not resolve to a host shadow object", win);
    return mcclInvalidArgument;
  }

  winHost = (struct mcclDevrWindow*)winDevHost->winHost;
  if (winHost == nullptr) {
    WARN("window has a NULL host window");
    return mcclInvalidArgument;
  }
  if (winHost->comm != comm) {
    WARN("window %p does not belong to communicator %p", win, comm);
    return mcclInvalidArgument;
  }

  *outUserPtr = winHost->userPtr;
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommQueryProperties, mcclComm_t, mcclCommProperties*);
mcclResult_t mcclCommQueryProperties(mcclComm_t comm, mcclCommProperties* props) {
  MCCLCHECK(CommCheck(comm, __func__, "comm"));
  MCCLCHECK(PtrCheck((void*)props, __func__, "props"));

  MCCLCHECK(mcclCommEnsureReady(comm));

  if (props->magic != MCCL_API_MAGIC) {
    WARN("mcclCommQueryProperties: props must be initialized with MCCL_COMM_PROPERTIES_INITIALIZER");
    return mcclInvalidUsage;
  }

  struct mcclDevCommCompat* devCompat = nullptr;
  MCCLCHECK(getMcclVersionCompat(props->version, &devCompat));

  const size_t callerSize = props->size;
  if (mcclCommPropertiesLayoutVersion(callerSize, props->version) == MCCL_API_LAYOUT_INVALID)
    return mcclInvalidUsage;
  mcclCommProperties result = MCCL_COMM_PROPERTIES_INITIALIZER;
  result.version = props->version;
  result.rank = comm->rank; result.nRanks = comm->nRanks;
  result.musaDev = comm->musaDev; result.nvmlDev = comm->mtmlDev;
  result.deviceApiSupport = comm->symmetricSupport;
  result.multimemSupport = false;
  result.hostRmaSupport = comm->symmetricSupport;
  MCCLCHECK(getGlobalGinType(comm, &result.ginType));
  MCCLCHECK(getGlobalRailedGinType(comm, &result.railedGinType));
  mcclGinRuntimeProperties capabilities;
  MCCLCHECK(mcclGinGetCommCapabilities(comm, &capabilities));
  mcclGinPopulateCommProperties(&capabilities, &result);
  MCCLCHECK(mcclDevrInitOnce(comm));
  result.nLsaTeams = comm->devrState.nLsaTeams;
  result.commHash = comm->commHash;
  result.ginConnectionType = comm->globalGinSupport;
  result.ginMinStride = comm->globalGinSupport == MCCL_GIN_CONNECTION_RAIL ? comm->devrState.lsaSize : 1;
  if (result.ginType != MCCL_GIN_TYPE_NONE) result.ginSupport[result.ginType] = true;
  if (result.railedGinType != MCCL_GIN_TYPE_NONE) result.ginSupport[result.railedGinType] = true;
  result.devCommRuntimeVersionSize = sizeof(mcclDevComm);
  result.size = callerSize;
  if (devCompat && devCompat->commPropertiesFilter)
    MCCLCHECK(devCompat->commPropertiesFilter(comm, &result));
  if (callerSize == sizeof(mcclCommPropertiesLegacy) || callerSize == sizeof(mcclCommPropertiesCapabilitiesLegacy)) {
    mcclCommPropertiesCapabilitiesLegacy old = {};
    old.size = result.size;
    old.magic = result.magic;
    old.version = result.version;
    old.rank = result.rank;
    old.nRanks = result.nRanks;
    old.musaDev = result.musaDev;
    old.nvmlDev = result.nvmlDev;
    old.deviceApiSupport = result.deviceApiSupport;
    old.multimemSupport = result.multimemSupport;
    old.ginType = result.ginType;
    old.nLsaTeams = result.nLsaTeams;
    old.hostRmaSupport = result.hostRmaSupport;
    old.railedGinType = result.railedGinType;
    old.ginSupportsStrongSignals = result.ginSupportsStrongSignals;
    old.ginSupportsVASignals = result.ginSupportsVASignals;
    old.ginSupportsCustomStride = result.ginSupportsCustomStride;
    old.ginBackendVersion = result.ginBackendVersion;
    old.ginRankStride = result.ginRankStride;
    old.ginFlushesAllPutsOnAnySignal = result.ginFlushesAllPutsOnAnySignal;
    old.ginSupportsCFT = result.ginSupportsCFT;
    memcpy(props, &old, callerSize);
  } else {
    memcpy(props, &result, callerSize);
  }
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclGetLsaDevicePointer, mcclWindow_t, size_t, int, void**);
mcclResult_t mcclGetLsaDevicePointer(mcclWindow_t window, size_t offset, int lsaRank, void** outPtr) {
  MCCLCHECK(PtrCheck((void*)window, __func__, "window"));
  MCCLCHECK(PtrCheck((void*)outPtr, __func__, "outPtr"));

  struct mcclDevrWindow* winHost = nullptr;
  {
    std::lock_guard<std::mutex> lock(gWinDevToHostMutex);
    MCCLCHECK(mcclIntruAddressMapFind(&gWinDevToHostMap, window, &winHost));
    if (winHost == nullptr) {
      return mcclInvalidUsage;
    }
  }
  if (winHost == nullptr || winHost->comm == nullptr) {
    return mcclInternalError;
  }
  if (!mcclDevrWinRegEnabled(winHost->winFlags, mcclDevrRegisterLsa))
    return mcclInvalidUsage;
  return mcclDevrGetLsaRankPtr(winHost->comm, winHost, offset, lsaRank, outPtr);
}

mcclResult_t mcclDevrWorldToLsaRank(struct mcclComm* comm, int peerWorldRank, int* peerLsaRank) {
  mcclTeam_t worldTeam = mcclTeamWorld(comm);
  mcclTeam_t lsaTeam = mcclTeamLsa(comm);
  if (!mcclTeamRankIsMember(lsaTeam, worldTeam, peerWorldRank)) {
    return mcclInternalError;
  }
  *peerLsaRank = mcclTeamRankToTeam(lsaTeam, worldTeam, peerWorldRank);
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclGetPeerDevicePointer, mcclWindow_t, size_t, int, void**);
mcclResult_t mcclGetPeerDevicePointer(mcclWindow_t window, size_t offset, int peer, void** outPtr) {
  MCCLCHECK(PtrCheck((void*)window, __func__, "window"));
  MCCLCHECK(PtrCheck((void*)outPtr, __func__, "outPtr"));

  struct mcclDevrWindow* winHost = nullptr;
  {
    std::lock_guard<std::mutex> lock(gWinDevToHostMutex);
    MCCLCHECK(mcclIntruAddressMapFind(&gWinDevToHostMap, window, &winHost));
    if (winHost == nullptr) {
      return mcclInvalidUsage;
    }
  }
  if (winHost == nullptr || winHost->comm == nullptr) {
    return mcclInternalError;
  }
  if (!mcclDevrWinRegEnabled(winHost->winFlags, mcclDevrRegisterLsa))
    return mcclInvalidUsage;

  if (peer < 0 || peer >= winHost->comm->nRanks) {
    return mcclInvalidArgument;
  }
  int lsaRank;
  if (mcclSuccess != mcclDevrWorldToLsaRank(winHost->comm, peer, &lsaRank)) {
    *outPtr = nullptr;
    return mcclSuccess;
  }
  return mcclDevrGetLsaRankPtr(winHost->comm, winHost, offset, lsaRank, outPtr);
}

MCCL_API(mcclResult_t, mcclGetMultimemDevicePointer, mcclWindow_t, size_t, mcclMultimemHandle_t, void**);
mcclResult_t mcclGetMultimemDevicePointer(mcclWindow_t window, size_t offset, mcclMultimemHandle_t multimem, void** outPtr) {
  MCCLCHECK(PtrCheck((void*)window, __func__, "window"));
  MCCLCHECK(PtrCheck((void*)outPtr, __func__, "outPtr"));
  if (multimem.mcBasePtr == nullptr) {
    return mcclInvalidArgument;
  }

  struct mcclDevrWindow* winHost = nullptr;
  {
    std::lock_guard<std::mutex> lock(gWinDevToHostMutex);
    MCCLCHECK(mcclIntruAddressMapFind(&gWinDevToHostMap, window, &winHost));
    if (winHost == nullptr) {
      return mcclInvalidUsage;
    }
  }
  if (winHost == nullptr || winHost->comm == nullptr) {
    return mcclInternalError;
  }
  if (!mcclDevrWinRegEnabled(winHost->winFlags, mcclDevrRegisterLsa))
    return mcclInvalidUsage;

  *outPtr = nullptr;
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclGetLsaMultimemDevicePointer, mcclWindow_t, size_t, void**);
mcclResult_t mcclGetLsaMultimemDevicePointer(mcclWindow_t window, size_t offset, void** outPtr) {
  MCCLCHECK(PtrCheck((void*)window, __func__, "window"));
  MCCLCHECK(PtrCheck((void*)outPtr, __func__, "outPtr"));

  struct mcclDevrWindow* winHost = nullptr;
  {
    std::lock_guard<std::mutex> lock(gWinDevToHostMutex);
    MCCLCHECK(mcclIntruAddressMapFind(&gWinDevToHostMap, window, &winHost));
    if (winHost == nullptr) {
      return mcclInvalidUsage;
    }
  }
  if (winHost == nullptr || winHost->comm == nullptr) {
    return mcclInternalError;
  }
  if (!mcclDevrWinRegEnabled(winHost->winFlags, mcclDevrRegisterLsa))
    return mcclInvalidUsage;

  *outPtr = nullptr;
  return mcclSuccess;
}

mcclResult_t mcclDevrFindWindow(
    struct mcclComm* comm, void const* userPtr, struct mcclDevrWindow** outWin
  ) {
  struct mcclDevrState* devr = &comm->devrState;
  uintptr_t userAddr = reinterpret_cast<uintptr_t>(userPtr);
  int i = listFindSortedLub(&mcclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount, userAddr);
  if (0 < i && (userAddr - devr->winSorted[i-1].userAddr < devr->winSorted[i-1].size)) {
    *outWin = devr->winSorted[i-1].win;
  } else {
    *outWin = nullptr;
  }
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclDevCommCreate, mcclComm_t comm, mcclDevCommRequirements_t const* reqs, mcclDevComm_t* outDevComm);
mcclResult_t mcclDevCommCreate(
    mcclComm_t comm, struct mcclDevCommRequirements const* reqs,
    struct mcclDevComm* outDevComm
  ) {
  MCCLCHECK(CommCheck(comm, __func__, "comm"));
  MCCLCHECK(PtrCheck((void*)reqs, __func__, "reqs"));
  MCCLCHECK(PtrCheck((void*)outDevComm, __func__, "outDevComm"));
  if (reqs->magic != MCCL_API_MAGIC) {
    WARN("Cannot create device communicator: mcclDevCommRequirements_t argument must be initialized via MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER");
    return mcclInvalidUsage;
  }
  if (mcclDevCommRequirementsLayoutVersion(reqs->size, reqs->version) == MCCL_API_LAYOUT_INVALID) {
    WARN("Cannot create device communicator: unsupported requirements size/version");
    return mcclInvalidUsage;
  }
  struct mcclDevCommCompat* compat = nullptr;
  MCCLCHECK(getMcclVersionCompat(reqs->version, &compat));
  const bool legacyCft = reqs->size == sizeof(mcclDevCommRequirementsCapabilitiesLegacy) &&
    reinterpret_cast<const mcclDevCommRequirementsCapabilitiesLegacy*>(reqs)->ginCFTRequired;
  const bool currentCft = reqs->size == sizeof(mcclDevCommRequirements) &&
    (reqs->cftCaps != MCCL_CFT_NONE || reqs->cftBarrierCount != 0);
  if (legacyCft || currentCft) return mcclInvalidUsage;

  mcclResult_t ret = mcclSuccess;
  int saveDev;
  struct mcclDevrCommCreateTask* task = nullptr;

  MUSACHECK(musaGetDevice(&saveDev));
  MCCLCHECK(mcclGroupStartInternal());

  if (!comm->symmetricSupport) {
    WARN("Communicator does not support symmetric memory!");
    ret = mcclInvalidUsage;
    goto fail;
  }

  MCCLCHECKGOTO(mcclCommEnsureReady(comm), ret, fail);
  MUSACHECKGOTO(musaSetDevice(comm->musaDev), ret, fail);

  MCCLCHECKGOTO(mcclDevrInitOnce(comm), ret, fail);

  MCCLCHECKGOTO(mcclCalloc(&task, 1), ret, fail);
  // reqs must be deep copied to the task so background threads can safely access it
  MCCLCHECKGOTO(deepCopyDevCommRequirements(reqs, &task->reqs), ret, fail);
  MCCLCHECKGOTO(validateDevCommRequirements(task->reqs), ret, fail);
  task->outDevComm = outDevComm;
  mcclIntruQueueEnqueue(&comm->devrState.commCreateTaskQueue, task);
  mcclGroupCommJoin(comm, mcclGroupTaskTypeSymRegister);

exit:
  mcclGroupErrCheck(ret);
  MCCLCHECK(mcclGroupEndInternal());
  musaSetDevice(saveDev);
  return ret;
fail:
  freeDevCommCreateTask(task);
  goto exit;
}

MCCL_API(mcclResult_t, mcclDevCommDestroy, mcclComm_t comm, mcclDevComm_t const* devComm);
mcclResult_t mcclDevCommDestroy(
    struct mcclComm* comm, struct mcclDevComm const* devComm
  ) {
  MCCLCHECK(CommCheck(comm, __func__, "comm"));
  MCCLCHECK(PtrCheck((void*)devComm, __func__, "devComm"));
  if (devComm->magic != MCCL_API_MAGIC) return mcclInvalidUsage;
  // resourceWindow is in the shared prefix of both device layouts. Resource
  // ownership is recorded in the host window, so destruction never reads past
  // an old application's object (which may also have been copied by value).
  if (devComm->resourceWindow != nullptr) {
    mcclWindow_vidmem* window = nullptr;
    MCCLCHECK(mcclShadowPoolToHost(&comm->devrState.shadows, devComm->resourceWindow, &window));
    auto* owner = static_cast<mcclDevrWindow*>(window->winHost);
    if (owner == nullptr || owner->comm != comm) return mcclInvalidArgument;
    mcclGinFreeSignalsCounters(comm,
      owner->devCommGinSignalBase, owner->devCommGinSignalCount,
      owner->devCommGinCounterBase, owner->devCommGinCounterCount);
    MCCLCHECK(mcclCommWindowDeregister(comm, devComm->resourceWindow));
  }
  return mcclSuccess;
}


// Get the corresponding pointer in another lsa rank's symmetric memory window
mcclResult_t mcclDevrGetLsaRankPtr(struct mcclComm* comm, struct mcclDevrWindow* winHost, size_t offset, int lsaRank, void** outPtr) {
  if (winHost == nullptr || outPtr == nullptr) {
    return mcclInvalidArgument;
  }
  if (!mcclDevrWinRegEnabled(winHost->winFlags, mcclDevrRegisterLsa))
    return mcclInvalidUsage;

  struct mcclDevrState* devr = &comm->devrState;

  // Validate lsaRank is within bounds
  if (lsaRank < 0 || lsaRank >= devr->lsaSize) {
    return mcclInvalidArgument;
  }

  // Validate offset is within bounds
  if (offset < 0 || offset >= winHost->size) {
    return mcclInvalidArgument;
  }

  // Calculate the address with offset for the specified lsa rank
  *outPtr = (void*)((uintptr_t)devr->lsaFlatBase + lsaRank * devr->bigSize + winHost->bigOffset + offset);
  return mcclSuccess;
}

// Get the multicast address for a given team
mcclResult_t mcclDevrGetLsaTeamPtrMC(struct mcclComm* comm, struct mcclDevrWindow* winHost, size_t offset, struct mcclTeam lsaTeam, void** outPtr){
  if (winHost == nullptr || outPtr == nullptr) {
    return mcclInvalidArgument;
  }

  if (!comm->mtlsSupport) {
    return mcclInvalidUsage;
  }

  bool multimem = true;
  struct mcclDevrTeam* tm;
  MCCLCHECK(symTeamObtain(comm, lsaTeam, multimem, &tm));

  // Return the base multicast address for this team with offset
  *outPtr = (void*)((uintptr_t)tm->mcBasePtr + winHost->bigOffset + offset);
  return mcclSuccess;
}

////////////////////////////////////////////////////////////////////////////////

// Find the least index strictly greater than arg.
template<typename Obj, typename Key>
static int listFindSortedLub(Key Obj::*key, Obj* sorted, int count, Key arg) {
  int lo = 0, hi = count;
  while (lo + 16 < hi) {
    int i = (lo + hi)/2;
    if (sorted[i].*key <= arg) lo = i+1;
    else hi = i;
  }
  int i = lo;
  while (i < hi && sorted[i].*key <= arg) i++;
  return i;
}

template<typename Obj>
static void listInsert(Obj** list, int* capacity, int* count, int index, Obj val) {
  if (*capacity < *count + 1) {
    *capacity *= 2;
    if (*capacity == 0) *capacity = 16;
    *list = (Obj*)realloc(*list, (*capacity)*sizeof(Obj));
  }
  for (int j = *count; j != index; j--) {
    (*list)[j] = (*list)[j-1];
  }
  (*list)[index] = val;
  *count += 1;
}

template<typename Obj>
static void listRemove(Obj* list, int* count, int index) {
  for (int i = index; i+1 < *count; i++) {
    list[i] = list[i+1];
  }
  *count -= 1;
}
