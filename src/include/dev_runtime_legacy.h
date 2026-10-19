/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
// Frozen MCCL 2.32.3 device layout (develop 2bcab267).
// Only used to serve applications compiled before the runtime-version API.
#ifndef MCCL_DEV_RUNTIME_LEGACY_H_
#define MCCL_DEV_RUNTIME_LEGACY_H_
#include "mccl_device.h"
struct mcclDevCommLegacy {
  // Internal MCCL structure versioning metadata. Do not modify.
  unsigned int magic;
  unsigned int version;

  int rank, nRanks;
  uint32_t nRanks_rcp32;
  int lsaRank, lsaSize;
  uint32_t lsaSize_rcp32;

  mcclDevCommWindowTable_t windowTable;

  mcclWindow_t resourceWindow;
  struct {
    char reserved1[8]; char* lsaFlatBase; char reserved2[8];
    uint32_t stride4G, mcOffset4K; char reserved3[40];
  } resourceWindow_inlined;

  mcclMultimemHandle_t lsaMultimem;
  mcclLsaBarrierHandle_t lsaBarrier;
  mcclGinBarrierHandle_t railGinBarrier;

  uint8_t ginConnectionCount;
  uint8_t ginNetDeviceTypes[MCCL_GIN_MAX_CONNECTIONS];
  void* ginHandles[MCCL_GIN_MAX_CONNECTIONS];
  int ginSignalCount;
  int ginCounterCount;
  uint64_t* ginSignalShadows;
  uint32_t ginContextCount;
  bool ginIsRailed; // Whether the GIN connections are railed.
  bool ginStrongLegacySignals; // Added by develop without changing the legacy layout.

  // FT related.
  uint32_t* abortFlag;

  mcclLsaBarrierHandle_t hybridLsaBarrier;
  mcclGinBarrierHandle_t hybridRailGinBarrier;

  mcclGinBarrierHandle_t worldGinBarrier;

  // Transitional MCCL fields used by the current runtime until SW-82636 moves
  // signal/counter allocation and GIN context setup to the NCCL 2.30.4 model.
  uint8_t ginTypes[MCCL_GIN_MAX_CONTEXTS];
  uint32_t ginSignalBase;
  uint32_t ginCounterBase;
};


struct mcclCommPropertiesLegacy {
  size_t size;
  unsigned magic, version;
  int rank, nRanks, musaDev, nvmlDev, deviceApiSupport, multimemSupport;
  mcclGinType_t ginType;
  int nLsaTeams, hostRmaSupport;
  mcclGinType_t railedGinType;
};
struct mcclDevCommRequirementsLegacy {
  size_t size;
  unsigned int magic, version;
  mcclDevResourceRequirements_t* resourceRequirementsList;
  mcclTeamRequirements_t* teamRequirementsList;
  bool lsaMultimem;
  int barrierCount, lsaBarrierCount, railGinBarrierCount;
  int lsaLLA2ABlockCount, lsaLLA2ASlotCount;
  bool ginForceEnable;
  int ginContextCount, ginSignalCount, ginCounterCount;
  mcclGinConnectionType_t ginConnectionType;
  bool ginExclusiveContexts;
  int ginQueueDepth, ginTrafficClass, worldGinBarrierCount;
};

// Frozen capability-negotiation layouts from develop before the NCCL layout port.
struct mcclCommPropertiesCapabilitiesLegacy {
  size_t size;
  unsigned magic, version;
  int rank, nRanks, musaDev, nvmlDev, deviceApiSupport, multimemSupport;
  mcclGinType_t ginType;
  int nLsaTeams, hostRmaSupport;
  mcclGinType_t railedGinType;
  int ginSupportsStrongSignals, ginSupportsVASignals, ginSupportsCustomStride;
  int ginBackendVersion, ginRankStride, ginFlushesAllPutsOnAnySignal, ginSupportsCFT;
};
struct mcclDevCommRequirementsCapabilitiesLegacy {
  size_t size;
  unsigned int magic, version;
  mcclDevResourceRequirements_t* resourceRequirementsList;
  mcclTeamRequirements_t* teamRequirementsList;
  bool lsaMultimem;
  int barrierCount, lsaBarrierCount, railGinBarrierCount;
  int lsaLLA2ABlockCount, lsaLLA2ASlotCount;
  bool ginForceEnable;
  int ginContextCount, ginSignalCount, ginCounterCount;
  mcclGinConnectionType_t ginConnectionType;
  bool ginExclusiveContexts;
  int ginQueueDepth, ginTrafficClass, worldGinBarrierCount;
  bool ginStrongSignalsRequired, ginVASignalsRequired;
  int ginCustomStride;
  bool ginCFTRequired;
};
static_assert(sizeof(mcclCommPropertiesCapabilitiesLegacy) == 88, "Frozen capability properties ABI");
static_assert(sizeof(mcclDevCommRequirementsCapabilitiesLegacy) == 104, "Frozen capability requirements ABI");
inline bool mcclRequirementsUseLegacyDeviceLayout(size_t size) {
  return size == MCCL_DEV_COMM_REQUIREMENTS_V1_SIZE ||
         size == sizeof(mcclDevCommRequirementsLegacy) ||
         size == sizeof(mcclDevCommRequirementsCapabilitiesLegacy);
}

constexpr size_t mcclLegacyRequirementsSize = sizeof(mcclDevCommRequirementsLegacy);
static_assert(mcclLegacyRequirementsSize == 96, "Frozen MCCL 2.32.3 requirements ABI");
static_assert(offsetof(mcclDevCommRequirementsLegacy, worldGinBarrierCount) ==
              offsetof(mcclDevCommRequirements, worldGinBarrierCount), "Legacy requirements prefix");
static_assert(offsetof(mcclDevCommRequirementsLegacy, worldGinBarrierCount) + sizeof(int) ==
              offsetof(mcclDevCommRequirements, ginStrongSignalsRequired), "Exclude legacy tail padding");

inline void mcclDevCommCopyToLegacy(mcclDevCommLegacy* old, mcclDevComm const& cur) {
  *old = {};
  old->magic = cur.magic;
  old->version = cur.version;
  old->rank = cur.rank;
  old->nRanks = cur.nRanks;
  old->nRanks_rcp32 = cur.nRanks_rcp32;
  old->lsaRank = cur.lsaRank;
  old->lsaSize = cur.lsaSize;
  old->lsaSize_rcp32 = cur.lsaSize_rcp32;
  old->windowTable = cur.windowTable;
  old->resourceWindow = cur.resourceWindow;
  old->lsaMultimem = cur.lsaMultimem;
  old->lsaBarrier = cur.lsaBarrier;
  old->railGinBarrier = cur.railGinBarrier;
  old->ginConnectionCount = cur.ginConnectionCount;
  old->ginSignalCount = cur.ginSignalCount;
  old->ginCounterCount = cur.ginCounterCount;
  old->ginSignalShadows = cur.ginSignalShadows;
  old->ginContextCount = cur.ginContextCount;
  old->abortFlag = cur.abortFlag;
  old->hybridLsaBarrier = cur.hybridLsaBarrier;
  old->hybridRailGinBarrier = cur.hybridRailGinBarrier;
  old->worldGinBarrier = cur.worldGinBarrier;
  old->ginSignalBase = cur.ginSignalBase;
  old->ginCounterBase = cur.ginCounterBase;
  old->resourceWindow_inlined.lsaFlatBase = cur.resourceWindow_inlined.lsaFlatBase;
  old->resourceWindow_inlined.stride4G = cur.resourceWindow_inlined.stride4G;
  old->resourceWindow_inlined.mcOffset4K = cur.resourceWindow_inlined.mcOffset4K;
  old->ginIsRailed = cur.ginConnectionStride > 1;
  old->ginStrongLegacySignals = cur.ginStrongLegacySignals;
  for (int i = 0; i < MCCL_GIN_MAX_CONNECTIONS; ++i) {
    old->ginTypes[i] = old->ginNetDeviceTypes[i] = cur.ginNetDeviceTypes[i];
    old->ginHandles[i] = cur.ginHandles[i];
  }
}
#endif
