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

#include "comm.h"
#include "param.h"
#include "graph.h"
#include "transport.h"
#include "register_inline.h"
#include "gin/gin_host.h"
#include "gin/gin_host_proxy.h"
#include "rma/rma_properties.h"
#include "transport/gdaki/gin_host_gdaki.h"
#include <algorithm>
#include <string>

MCCL_PARAM(GinEnable, "GIN_ENABLE", 1);
MCCL_PARAM(GinType, "GIN_TYPE", -1);
MCCL_PARAM(GinSignalPoolSize, "GIN_SIGNAL_POOL_SIZE", 64 << 10);
MCCL_PARAM(GinCounterPoolSize, "GIN_COUNTER_POOL_SIZE", 64 << 10);
int64_t mcclParamGinNcontexts();

int mcclGinSignalPoolCapacity() {
  int64_t size = mcclParamGinSignalPoolSize();
  if (size < 0 || size >= (1 << 30)) {
    WARN("MCCL_GIN_SIGNAL_POOL_SIZE has invalid value.");
    return 64 << 10;
  }
  return size;
}

int mcclGinCounterPoolCapacity() {
  int64_t size = mcclParamGinCounterPoolSize();
  if (size < 0 || size >= (1 << 30)) {
    WARN("MCCL_GIN_COUNTER_POOL_SIZE has invalid value.");
    return 64 << 10;
  }
  return size;
}

mcclResult_t getGlobalGinType(struct mcclComm* comm, mcclGinType_t* ginType) {
  if (comm == nullptr || ginType == nullptr) {
    return mcclInternalError;
  }

  if (comm->globalGinSupport != MCCL_GIN_CONNECTION_FULL) {
    *ginType = MCCL_GIN_TYPE_NONE;
    return mcclSuccess;
  }

  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  // Values are aligned with MCCL_NET_DEVICE_GIN_* (2/3) for compatibility.
  if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
    *ginType = MCCL_GIN_TYPE_PROXY;
  } else if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI) {
    *ginType = MCCL_GIN_TYPE_GDAKI;
  } else {
    *ginType = MCCL_GIN_TYPE_NONE;
  }
  return mcclSuccess;
}

mcclResult_t getGlobalRailedGinType(struct mcclComm* comm, mcclGinType_t* ginType) {
  if (comm == nullptr || ginType == nullptr) {
    return mcclInternalError;
  }

  if (comm->globalGinSupport == MCCL_GIN_CONNECTION_NONE) {
    *ginType = MCCL_GIN_TYPE_NONE;
    return mcclSuccess;
  }

  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
    *ginType = MCCL_GIN_TYPE_PROXY;
  } else if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI) {
    *ginType = MCCL_GIN_TYPE_GDAKI;
  } else {
    *ginType = MCCL_GIN_TYPE_NONE;
  }
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclGinQuerySubmissionMode, mcclComm_t, int,
         mcclGinSubmissionMode_t*);
mcclResult_t mcclGinQuerySubmissionMode(mcclComm_t comm, int contextIndex,
                                        mcclGinSubmissionMode_t* outMode) {
  if (comm == nullptr || outMode == nullptr || contextIndex < 0) return mcclInvalidArgument;
  MCCLCHECK(mcclGinConnectOnce(comm));

  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  if (contextIndex >= ginState->ginContextCount || ginState->ginCommCount <= 0)
    return mcclInvalidArgument;
  const int connectionId = contextIndex % ginState->ginCommCount;
  *outMode = MCCL_GIN_SUBMISSION_MODE_AUTO;
  if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI) {
    bool ringOnly = false;
    MCCLCHECK(mcclGinGdakiGetSubmissionMode(ginState->ginCtx[connectionId], &ringOnly));
    if (ringOnly) *outMode = MCCL_GIN_SUBMISSION_MODE_RING_ONLY;
  }
  return mcclSuccess;
}

mcclResult_t setLocalGinType(struct mcclComm* comm) {
  if (comm == nullptr || comm->sharedRes->ginState.mcclGin == nullptr) {
    return mcclInternalError;
  }

  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  ginState->ginType = MCCL_GIN_TYPE_NONE;

  if (!mcclParamGinEnable()) return mcclSuccess;

  mcclNetProperties_t props;
  MCCLCHECK(ginState->mcclGin->getProperties(0, &props));
  if (props.netDeviceType == MCCL_NET_DEVICE_GIN_PROXY ||
      props.netDeviceType == MCCL_NET_DEVICE_GIN_GDAKI) {
    ginState->ginType = props.netDeviceType;
    if ((mcclParamGinType() != -1) && (ginState->ginType != mcclParamGinType())) {
      WARN("GIN-capable device type mismatch.");
      ginState->ginType = MCCL_GIN_TYPE_NONE;
      return mcclInternalError;
    }
    return mcclSuccess;
  }

  WARN("Cannot get gin type: mcclGin is not null but net device type (%d) is not a gin type",
       props.netDeviceType);
  return mcclInternalError;
}

static void ginRuntimePropertiesFromBackendCapabilities(
    const mcclGinBackendCapabilities* capabilities,
    mcclGinRuntimeProperties* properties) {
  mcclGinRuntimePropertiesInit(properties);
  properties->supportsStrongSignals = capabilities->supportsStrongSignals;
  properties->supportsVASignals = capabilities->supportsVASignals;
  properties->supportsCustomStride = capabilities->supportsCustomStride;
  properties->backendVersion = capabilities->backendVersion;
  properties->rankStride = capabilities->rankStride;
  // v12 and all current in-tree RMA adapters have no collComm-level auto-flush
  // guarantee. Only an RMA v16 query may promote this property.
  properties->flushesAllPutsOnAnySignal = false;
}

static bool ginBackendSupportsVASignals(
    const struct mcclComm* comm, const struct mcclGinState* ginState) {
  if (comm == nullptr || ginState == nullptr) return false;

  switch (ginState->ginType) {
    case MCCL_NET_DEVICE_GIN_PROXY:
      // Proxy VA signals are signal-only RMA operations. RMA v13 introduced
      // iputSignal, and a backend without that callback cannot submit them.
      return comm->rmaState.rmaVersion >= 13 &&
             comm->rmaState.rmaBackend != nullptr &&
             comm->rmaState.rmaBackend->iputSignal != nullptr;
    case MCCL_NET_DEVICE_GIN_GDAKI:
      // MCCL's GDAKI device path implements VA signals directly in the GPU
      // submission path; the frozen v12 host table therefore has no matching
      // callback from which to infer this capability.
      return true;
    default:
      return false;
  }
}

mcclResult_t mcclGinGetCommCapabilities(
    struct mcclComm* comm, mcclGinRuntimeProperties* properties) {
  if (comm == nullptr || comm->sharedRes == nullptr || properties == nullptr) {
    return mcclInvalidArgument;
  }

  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  if (ginState->connected && ginState->runtimeProperties.backendVersion >= 0 &&
      ginState->runtimeProperties.rankStride > 0) {
    *properties = ginState->runtimeProperties;
    return mcclSuccess;
  }

  mcclGinRuntimePropertiesInit(properties);
  if (ginState->mcclGin == nullptr || ginState->ginType == MCCL_GIN_TYPE_NONE) {
    return mcclSuccess;
  }

  mcclGinBackendCapabilities capabilities = mcclGinBackendCapabilitiesUnknown();
  if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
    int rmaVersion = comm->rmaState.rmaVersion;
    capabilities.backendVersion = rmaVersion > 0 ? rmaVersion : -1;
    capabilities.rankStride = 1;
    // RMA v13's adapter inherits the v13 all-signals-are-strong contract;
    // v14+ carries isStrongSignal explicitly through the MCCL adapter. No
    // corresponding VA or custom-stride contract is represented here yet.
    capabilities.supportsStrongSignals = rmaVersion >= 13;
  } else {
    capabilities.backendVersion = MCCL_GIN_BACKEND_VERSION_LEGACY_V12;
    capabilities.rankStride = 1;
    // The direct GDAKI path posts the payload and signal on the same ordered
    // queue. It currently gives weak requests the same strong guarantee.
    capabilities.supportsStrongSignals =
        ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI;
  }
  capabilities.supportsVASignals = ginBackendSupportsVASignals(comm, ginState);
  ginRuntimePropertiesFromBackendCapabilities(&capabilities, properties);
  return mcclSuccess;
}

static mcclResult_t refreshGinBackendCapabilities(struct mcclComm* comm) {
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  if (ginState->mcclGin == nullptr) return mcclInvalidArgument;

  if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
    if (ginState->signalSpaceSize > MCCL_GIN_PROXY_MAX_COMPLETION_INDICES) {
      WARN("MCCL_GIN_SIGNAL_POOL_SIZE=%d exceeds GIN Proxy completion index capacity %d; "
           "clamping the Proxy signal pool",
           ginState->signalSpaceSize, MCCL_GIN_PROXY_MAX_COMPLETION_INDICES);
      ginState->signalSpaceSize = MCCL_GIN_PROXY_MAX_COMPLETION_INDICES;
    }
    if (ginState->counterSpaceSize > MCCL_GIN_PROXY_MAX_COMPLETION_INDICES) {
      WARN("MCCL_GIN_COUNTER_POOL_SIZE=%d exceeds GIN Proxy completion index capacity %d; "
           "clamping the Proxy counter pool",
           ginState->counterSpaceSize, MCCL_GIN_PROXY_MAX_COMPLETION_INDICES);
      ginState->counterSpaceSize = MCCL_GIN_PROXY_MAX_COMPLETION_INDICES;
    }
  }

  ginState->contextConfig = mcclGinContextConfig MCCL_GIN_CONTEXT_CONFIG_INITIALIZER;
  ginState->contextConfig.nSignals = ginState->signalSpaceSize;
  ginState->contextConfig.nCounters = ginState->counterSpaceSize;
  ginState->contextConfig.nContexts = ginState->contextsPerConnection;
  ginState->contextConfig.queueDepth = ginState->queueDepth;
  ginState->contextConfig.trafficClass = ginState->trafficClass;
  ginState->contextConfig.backendVersion = MCCL_GIN_BACKEND_VERSION_LEGACY_V12;
  int physicalStride = ginState->ginConnectionStride > 0 ? ginState->ginConnectionStride : 1;
  int logicalStride = ginState->requestedGinStride > 0 ? ginState->requestedGinStride : physicalStride;
  ginState->contextConfig.rankStride = logicalStride / physicalStride;

  mcclGinLegacyV12AdapterInit(&ginState->legacyBackend, ginState->mcclGin);
  ginState->backend = &ginState->legacyBackend.backend;
  MCCLCHECK(mcclGinBackendGetCapabilities(ginState->backend,
                                          &ginState->backendCapabilities));

  if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
    int rmaVersion = comm->rmaState.rmaVersion;
    if (comm->rmaState.rmaBackend == nullptr || rmaVersion <= 0) {
      WARN("GIN proxy requires an initialized RMA backend before capability negotiation");
      return mcclInvalidUsage;
    }
    ginState->backendCapabilities.backendVersion = rmaVersion;
    ginState->contextConfig.backendVersion = rmaVersion;
    ginState->backendCapabilities.supportsStrongSignals = rmaVersion >= 13;
    ginState->backendCapabilities.supportsCustomStride = true;
    ginState->backendCapabilities.supportsCFT = false;
  } else if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI) {
    // The frozen v12 plugin ABI cannot report this capability, but the in-tree
    // GDAKI implementation supplies strong ordering for every signal.
    ginState->backendCapabilities.supportsStrongSignals = true;
  }
  ginState->backendCapabilities.supportsVASignals =
      ginBackendSupportsVASignals(comm, ginState);
  ginState->backendCapabilities.rankStride = ginState->contextConfig.rankStride;

  INFO(MCCL_INIT,
       "GIN capability backend=%s version=%d stride=%d strong=%d va=%d "
       "custom_stride=%d cft=%d",
       mcclGinBackendName(ginState->backend), ginState->backendCapabilities.backendVersion,
       ginState->backendCapabilities.rankStride,
       ginState->backendCapabilities.supportsStrongSignals,
       ginState->backendCapabilities.supportsVASignals,
       ginState->backendCapabilities.supportsCustomStride,
       ginState->backendCapabilities.supportsCFT);
  return mcclSuccess;
}

static mcclResult_t collectGinConnectionProperties(
    struct mcclComm* comm, int connection, mcclGinRuntimeProperties* properties) {
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  MCCLCHECK(mcclGinBackendGetRuntimeProperties(
      ginState->backend, ginState->ginComms[connection], &ginState->contextConfig,
      properties));

  // The frozen v12 adapter cannot query these capabilities per context. Use
  // the source-backed backend declaration for the in-tree GIN backends, then
  // layer the genuinely per-collComm RMA property below.
  if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY ||
      ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI) {
    properties->supportsStrongSignals = ginState->backendCapabilities.supportsStrongSignals;
    properties->supportsVASignals = ginState->backendCapabilities.supportsVASignals;
    properties->supportsCustomStride = ginState->backendCapabilities.supportsCustomStride;
    properties->supportsCFT = false;
    properties->backendVersion = ginState->backendCapabilities.backendVersion;
    properties->rankStride = ginState->backendCapabilities.rankStride;
  }

  if (ginState->ginType != MCCL_NET_DEVICE_GIN_PROXY) return mcclSuccess;

  // The v16 property is scoped to one collComm (which is one NIC here), so the
  // communicator aggregate below ANDs it across every connection.
  if (comm->rmaState.rmaVersion >= 16) {
    if (comm->rmaState.rmaBackend == nullptr ||
        comm->rmaState.rmaBackend->getRmaProperties == nullptr) {
      return mcclInvalidUsage;
    }
    mcclRmaProperties_t rmaProperties = {};
    MCCLCHECK(comm->rmaState.rmaBackend->getRmaProperties(
        ginState->ginComms[connection], &rmaProperties));
    properties->flushesAllPutsOnAnySignal =
        rmaProperties.flushesAllPutsOnAnySignal;
  }
  return mcclSuccess;
}

void* mcclGinProgress(void* ginState_) {
  struct mcclGinState* ginState = (struct mcclGinState*)ginState_;
  while (1) {
    pthread_mutex_lock(&ginState->threadLock);
    if (ginState->ginProgress == 1) {
      pthread_mutex_unlock(&ginState->threadLock);
      for (int n=0; n<ginState->ginCommCount; n++) {
        mcclResult_t ret;
        if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
          ret = mcclGinProxyProgressRma(ginState->ginCtx[n]);
        } else {
          ret = ginState->mcclGin->ginProgress(ginState->ginComms[n]);
        }
        if (ret != mcclSuccess) {
          __atomic_store_n(&ginState->asyncResult, ret, __ATOMIC_RELEASE);
          INFO(MCCL_ALL,"%s:%d -> %d [GIN Progress Thread]", __FILE__, __LINE__, ret);
          ginState->ginProgress = -2;
          return NULL;
        }
      }
      sched_yield();
    } else if (ginState->ginProgress == -1) {
      pthread_mutex_unlock(&ginState->threadLock);
      return NULL;
    } else if (ginState->ginProgress == 0) {
      pthread_cond_wait(&ginState->threadCond, &ginState->threadLock);
      pthread_mutex_unlock(&ginState->threadLock);
    } else {
      pthread_mutex_unlock(&ginState->threadLock);
      INFO(MCCL_ALL,"%s:%d -> [GIN Progress Thread] state unknown %d", __FILE__, __LINE__, ginState->ginProgress);
      ginState->ginProgress = -2;
      return NULL;
    }
  }
}

MCCL_PARAM(GinNcontexts, "GIN_NCONTEXTS", MCCL_GIN_DEFAULT_CONTEXTS);
MCCL_PARAM(GinNconnections, "GIN_NCONNECTIONS", -2);

static int sanitizeGinConnectionCount(int requested) {
  if (requested <= 0) return MCCL_GIN_MAX_CONNECTIONS;
  return std::min<int>(MCCL_GIN_MAX_CONNECTIONS, requested);
}

struct mcclGinRankGroup {
  int rank;
  int size;
  int stride;
  int base;
};

static mcclResult_t buildGinRankGroup(
    struct mcclComm* comm, mcclGinConnectionType_t connectionType,
    struct mcclGinRankGroup* group
  ) {
  if (comm == nullptr || group == nullptr || comm->nRanks <= 0 ||
      comm->rank < 0 || comm->rank >= comm->nRanks) {
    WARN("Cannot build GIN rank group from an invalid communicator layout");
    return mcclInvalidUsage;
  }

  if (connectionType == MCCL_GIN_CONNECTION_FULL) {
    group->rank = comm->rank;
    group->size = comm->nRanks;
    group->stride = 1;
    group->base = 0;
    return mcclSuccess;
  }
  if (connectionType != MCCL_GIN_CONNECTION_RAIL) {
    WARN("Cannot build GIN rank group for connection type %d", connectionType);
    return mcclInvalidUsage;
  }

  int lsaSize = comm->devrState.lsaSize;
  if (lsaSize <= 0 || lsaSize > comm->nRanks || comm->nRanks % lsaSize != 0) {
    WARN("Invalid RAIL GIN layout: nRanks=%d lsaSize=%d", comm->nRanks, lsaSize);
    return mcclInvalidUsage;
  }

  // An LSA team must be a consecutive world-rank block contained in one
  // node. computeLsaSize establishes this invariant; verify it again at the
  // physical GIN connection boundary before creating any plugin resources.
  if (comm->rankToNode != nullptr) {
    for (int first = 0; first < comm->nRanks; first += lsaSize) {
      int node = comm->rankToNode[first];
      for (int r = first + 1; r < first + lsaSize; r++) {
        if (comm->rankToNode[r] != node) {
          WARN("Invalid RAIL GIN layout: LSA block [%d,%d) spans nodes %d and %d",
               first, first + lsaSize, node, comm->rankToNode[r]);
          return mcclInvalidUsage;
        }
      }
    }
  }

  group->rank = comm->rank / lsaSize;
  group->size = comm->nRanks / lsaSize;
  group->stride = lsaSize;
  group->base = comm->rank % lsaSize;
  return mcclSuccess;
}

static void logGinRankGroup(
    struct mcclComm* comm, mcclGinConnectionType_t connectionType,
    struct mcclGinRankGroup const& group
  ) {
  std::string ranks;
  for (int r = 0; r < group.size; r++) {
    if (!ranks.empty()) ranks += ",";
    ranks += std::to_string(group.base + r * group.stride);
  }
  INFO(MCCL_INIT,
       "GIN physical group: rank=%d type=%s groupRank=%d size=%d connectionStride=%d contextStride=%d base=%d worldRanks=[%s]",
       comm->rank,
       connectionType == MCCL_GIN_CONNECTION_RAIL ? "RAIL" : "FULL",
       group.rank, group.size, group.stride,
       comm->sharedRes->ginState.requestedGinStride > 0
           ? comm->sharedRes->ginState.requestedGinStride : group.stride,
       group.base,
       ranks.c_str());
}

static void setupGinRankMapping(
    struct mcclGinRankGroup const& group, char* allHandles, void** handles
  ) {
  for (int r = 0; r < group.size; r++) {
    int worldRank = group.base + r * group.stride;
    handles[r] = allHandles + worldRank * MCCL_NET_HANDLE_MAXSIZE;
  }
}

mcclResult_t mcclGinConnectOnce(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  void* listenComm = NULL;
  if (ginState->mcclGin == NULL) {
    WARN("GIN not supported.");
    return mcclInvalidUsage;
  }
  if (mcclParamGinEnable() == 0) {
    WARN("GIN is disabled.");
    return mcclInternalError;
  }
  if (ginState->connected) return mcclSuccess;

  ginState->ginConnectionType = comm->globalGinSupport;
  struct mcclGinRankGroup ginGroup = {};
  MCCLCHECK(buildGinRankGroup(comm, ginState->ginConnectionType, &ginGroup));
  ginState->ginConnectionRank = ginGroup.rank;
  ginState->ginConnectionSize = ginGroup.size;
  ginState->ginConnectionStride = ginGroup.stride;
  ginState->ginConnectionBase = ginGroup.base;
  // Start from the physical group stride. A custom logical stride is applied
  // separately through requestedGinStride during capability negotiation.
  ginState->ginContextStride = ginGroup.stride;
  logGinRankGroup(comm, ginState->ginConnectionType, ginGroup);

  MCCLCHECK(ginState->mcclGin->init(&ginState->ginInstance, comm->commHash, mcclDebugLog));

  int ndev = 0;
  MCCLCHECK(ginState->mcclGin->devices(&ndev));
  if (ndev <= 0) {
    WARN("No GIN-capable devices found.");
    return mcclInternalError;
  }

  mcclNetProperties_t props;
  MCCLCHECK(ginState->mcclGin->getProperties(0, &props));
  ginState->ginType = props.netDeviceType;
  if ((mcclParamGinType() != -1) && (ginState->ginType != mcclParamGinType())) {
    WARN("GIN-capable device type mismatch.");
    return mcclInternalError;
  }

  int nLocalGinDevs = 0;
  int localGinDevs[MCCL_TOPO_MAX_NODES];
  MCCLCHECK(mcclTopoGetLocalGinDevs(comm, localGinDevs, &nLocalGinDevs));
  if (nLocalGinDevs <= 0) {
    WARN("Could not find a local GIN device for rank %d", comm->rank);
    return mcclInternalError;
  }
  for (int n=0; n<nLocalGinDevs; n++) {
    mcclNetProperties_t ginProps = {};
    MCCLCHECK(ginState->mcclGin->getProperties(localGinDevs[n], &ginProps));
    INFO(MCCL_GRAPH,
         "TOPO/GIN : rank %d selected pluginDev=%d name=%s pciPath=%s guid=%llx physicalMembers=%d backend=%d",
         comm->rank, localGinDevs[n], ginProps.name ? ginProps.name : "unknown",
         ginProps.pciPath ? ginProps.pciPath : "none", (unsigned long long)ginProps.guid,
         ginProps.vProps.ndevs, ginState->ginType);
    for (int m=0; m<ginProps.vProps.ndevs; m++) {
      int memberDev = ginProps.vProps.devs[m];
      mcclNetProperties_t memberProps = {};
      MCCLCHECK(ginState->mcclGin->getProperties(memberDev, &memberProps));
      const char* memberPciPath = memberProps.pciPath ? memberProps.pciPath : "none";
      const char* memberBdf = strrchr(memberPciPath, '/');
      memberBdf = memberBdf ? memberBdf + 1 : memberPciPath;
      INFO(MCCL_GRAPH,
           "TOPO/GIN MEMBER : rank %d selectedDev=%d member=%d pluginDev=%d name=%s port=%d bdf=%s pciPath=%s guid=%llx",
           comm->rank, localGinDevs[n], m, memberDev,
           memberProps.name ? memberProps.name : "unknown", memberProps.port,
           memberBdf, memberPciPath, (unsigned long long)memberProps.guid);
    }
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI && ginProps.vProps.ndevs > 1) {
      WARN("GIN GDAKI does not support merged device %d with %d physical members",
           localGinDevs[n], ginProps.vProps.ndevs);
      return mcclInvalidUsage;
    }
  }

  void** handles = NULL;
  char* allHandles = NULL;
  int* ginCommCountHandles = NULL;
  int requestedContexts = 0;

  int requestedConnections = mcclParamGinNconnections();
  if (requestedConnections == -2) requestedConnections = nLocalGinDevs;
  ginState->ginCommCount = sanitizeGinConnectionCount(requestedConnections);

  MCCLCHECKGOTO(mcclCalloc(&ginCommCountHandles, comm->nRanks), ret, fail);
  ginCommCountHandles[comm->rank] = ginState->ginCommCount;
  MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, ginCommCountHandles, sizeof(int)), ret, fail);
  for (int r = 0; r < comm->nRanks; r++) {
    if (ginCommCountHandles[r] > 0) {
      ginState->ginCommCount = std::min(ginState->ginCommCount, ginCommCountHandles[r]);
    }
  }
  requestedContexts = ginState->requestedContextCount > 0
                        ? ginState->requestedContextCount
                        : (int)mcclParamGinNcontexts();
  if (requestedContexts <= 0) requestedContexts = MCCL_GIN_DEFAULT_CONTEXTS;
  ginState->ginContextCount =
      ((requestedContexts + ginState->ginCommCount - 1) / ginState->ginCommCount) *
      ginState->ginCommCount;
  ginState->contextsPerConnection =
      ginState->ginContextCount / ginState->ginCommCount;
  INFO(MCCL_INIT,
       "GIN contexts: requested=%d connections=%d contextsPerConnection=%d total=%d",
       requestedContexts, ginState->ginCommCount, ginState->contextsPerConnection,
       ginState->ginContextCount);

  MCCLCHECKGOTO(mcclCalloc(&allHandles, (size_t)comm->nRanks * MCCL_NET_HANDLE_MAXSIZE), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&handles, comm->nRanks), ret, fail);

  setupGinRankMapping(ginGroup, allHandles, handles);

  ginState->signalSpaceSize = mcclGinSignalPoolCapacity();
  ginState->counterSpaceSize = mcclGinCounterPoolCapacity();

  MCCLCHECKGOTO(refreshGinBackendCapabilities(comm), ret, fail);

  for (int n = 0; n < ginState->ginCommCount; n++) {
    MCCLCHECKGOTO(
      ginState->mcclGin->listen(ginState->ginInstance, localGinDevs[n%nLocalGinDevs],
                                allHandles + MCCL_NET_HANDLE_MAXSIZE * comm->rank, &listenComm),
      ret, fail);
    MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allHandles, MCCL_NET_HANDLE_MAXSIZE), ret,
                  fail);
    MCCLCHECKGOTO(ginState->mcclGin->connect(ginState->ginInstance, handles,
                                             ginGroup.size, ginGroup.rank,
                                             listenComm, ginState->ginComms + n),
                  ret, fail);
    int resolvedTc = ginState->trafficClass;
    if (resolvedTc == MCCL_CONFIG_UNDEF_INT) resolvedTc = comm->config.trafficClass;
    if (resolvedTc == MCCL_CONFIG_UNDEF_INT) resolvedTc = MCCL_NET_TRAFFIC_CLASS_UNDEF;
    ginState->contextConfig.trafficClass = resolvedTc;
    MCCLCHECKGOTO(collectGinConnectionProperties(
                      comm, n, &ginState->connectionProperties[n]),
                  ret, fail);
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
      MCCLCHECKGOTO(mcclGinProxyCreateRmaContext(
                      comm, comm->rmaState.rmaBackend, ginState->ginComms[n],
                      localGinDevs[n%nLocalGinDevs], ginState->signalSpaceSize,
                      ginState->counterSpaceSize, ginState->contextsPerConnection,
                      &ginState->connectionProperties[n], resolvedTc,
                      &ginState->ginCtx[n], &ginState->ginDevHandles[n]),
                    ret, fail);
    } else {
/* 
  reqs->ginTrafficClass  →  comm->config.trafficClass  →  env var  →  0 (hardware default)
        (UNDEF)                  (UNDEF)                   (IB_SL/IB_TC)
*/
      ginState->contextConfig.nSignals = ginState->signalSpaceSize;
      ginState->contextConfig.nCounters = ginState->counterSpaceSize;
      ginState->contextConfig.queueDepth = ginState->queueDepth;
      if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI) {
        MCCLCHECKGOTO(mcclGinGdakiCreateContext(
                        ginState->ginComms[n], ginState->signalSpaceSize,
                        ginState->counterSpaceSize, ginState->contextsPerConnection,
                        ginState->queueDepth, resolvedTc, &ginState->ginCtx[n],
                        &ginState->ginDevHandles[n]),
                      ret, fail);
      } else {
        MCCLCHECKGOTO(mcclGinBackendCreateContext(
                        ginState->backend, ginState->ginComms[n], &ginState->contextConfig,
                        &ginState->connectionProperties[n], &ginState->ginCtx[n],
                        &ginState->ginDevHandles[n]),
                      ret, fail);
      }
    }
    MCCLCHECKGOTO(ginState->mcclGin->closeListen(listenComm), ret, fail);
    listenComm = NULL;
  }
  MCCLCHECKGOTO(mcclGinAggregateRuntimeProperties(
                    ginState->connectionProperties, ginState->ginCommCount,
                    &ginState->runtimeProperties),
                ret, fail);
  free(handles);
  handles = NULL;
  free(allHandles);
  allHandles = NULL;
  free(ginCommCountHandles);
  ginCommCountHandles = NULL;

  // Check whether we need proxy progress and if so, start / wake up the progress thread.
  ginState->needsProxyProgress = 0;
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginDevHandles[n]->needsProxyProgress) ginState->needsProxyProgress = 1;
  }
  if (ginState->needsProxyProgress) {
    ginState->ginProgress = 1;
    pthread_mutex_init(&ginState->threadLock, NULL);
    pthread_cond_init(&ginState->threadCond, NULL);
    PTHREADCHECK(pthread_create(&ginState->thread, NULL, mcclGinProgress, ginState), "pthread_create");
    mcclSetThreadName(ginState->thread, "MCCL GIN Progress%2d", comm->musaDev);
  }

  mcclSpaceConstruct(&ginState->counterSpace);
  mcclSpaceConstruct(&ginState->signalSpace);

exit:
  if (ret == mcclSuccess) ginState->connected = true;
  return ret;
fail:
  if (listenComm != NULL) {
    (void)ginState->mcclGin->closeListen(listenComm);
  }
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginCtx[n] != NULL) {
      if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
        (void)mcclGinProxyDestroyRmaContext(ginState->ginCtx[n]);
      } else {
        (void)mcclGinBackendDestroyContext(ginState->backend, ginState->ginCtx[n]);
      }
      ginState->ginCtx[n] = NULL;
      ginState->ginDevHandles[n] = NULL;
    }
    if (ginState->ginComms[n] != NULL) {
      (void)ginState->mcclGin->closeColl(ginState->ginComms[n]);
      ginState->ginComms[n] = NULL;
    }
  }
  // The failed connection owns no live contexts for async error queries.
  ginState->ginCommCount = 0;
  ginState->ginContextCount = 0;
  ginState->contextsPerConnection = 0;
  if (ginState->ginInstance != NULL) {
    (void)ginState->mcclGin->finalize(ginState->ginInstance);
    ginState->ginInstance = NULL;
  }
  free(ginCommCountHandles);
  free(allHandles);
  free(handles);
  goto exit;
}

mcclResult_t mcclGinFinalize(struct mcclComm* comm) {
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  if (!ginState->connected) return mcclSuccess;

  if (ginState->needsProxyProgress) {
    pthread_mutex_lock(&ginState->threadLock);
    comm->sharedRes->ginState.ginProgress = -1;
    pthread_cond_signal(&ginState->threadCond);
    pthread_mutex_unlock(&ginState->threadLock);
    PTHREADCHECK(pthread_join(ginState->thread, NULL), "pthread_join");
  }

  if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
    for (int n = 0; n < ginState->ginCommCount; n++) {
      if (ginState->ginCtx[n] != NULL) {
        MCCLCHECK(mcclGinProxyDestroyRmaContext(ginState->ginCtx[n]));
        ginState->ginCtx[n] = NULL;
      }
    }
  }

  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginCtx[n] != NULL) {
      if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
        MCCLCHECK(mcclGinProxyDestroyRmaContext(ginState->ginCtx[n]));
      } else {
        MCCLCHECK(mcclGinBackendDestroyContext(ginState->backend, ginState->ginCtx[n]));
      }
      ginState->ginCtx[n] = NULL;
    }
    if (ginState->ginComms[n] != NULL) {
      MCCLCHECK(ginState->mcclGin->closeColl(ginState->ginComms[n]));
      ginState->ginComms[n] = NULL;
    }
  }
  MCCLCHECK(ginState->mcclGin->finalize(ginState->ginInstance));
  memset(ginState, 0, sizeof(*ginState));
  return mcclSuccess;
}

mcclResult_t mcclGinRegister(struct mcclComm* comm, void* address, size_t size, int ptrType,
                             void* ginHostWins[MCCL_GIN_MAX_CONNECTIONS],
                             mcclGinWindow_t ginDevWins[MCCL_GIN_MAX_CONNECTIONS]) {
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  /* TODO (align to nccl):
   * 1. MOVE RMA REGISTER to GIN backend
   * 2. MULTI SEGMENT SUPPORT CHECK & SUPPORT
   * e.g.
   * for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
      int slot = backendIdx * NCCL_GIN_MAX_CONNECTIONS + commIdx;
      NCCLCHECK(backend->ncclGin->regMrSym(backend->ginComms[commIdx], address, size, memType, mrFlags,
                                           &ginHostWins[slot], &ginDevWins[slot]));
   */
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
      MCCLCHECK(mcclGinProxyRegisterRma(ginState->ginCtx[n], address, size,
                                        ptrType, 0, &ginHostWins[n],
                                        &ginDevWins[n]));
    } else {
      MCCLCHECK(ginState->mcclGin->regMrSym(ginState->ginComms[n], address, size, ptrType, 0,
                                            &ginHostWins[n], &ginDevWins[n]));
    }
    if (ginHostWins[n] == NULL) {
      MCCL_ERROR_EVENT(MCCL_DOMAIN_RDMA_PROVIDER,
                       "GIN symmetric registration failed rank=%d type=%d context=%d index=%d address=%p size=%zu",
                       comm->rank, ginState->ginType, ginState->ginCommCount, n, address, size);
      return mcclSystemError;
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclGinDeregister(
    struct mcclComm* comm, void* ginHostWins[MCCL_GIN_MAX_CONNECTIONS]) {
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginHostWins[n] == nullptr) continue;
    /* TODO: MOVE deregister to GIN BACKEND */
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
      MCCLCHECK(mcclGinProxyDeregisterRma(ginState->ginCtx[n], ginHostWins[n]));
    } else {
      MCCLCHECK(ginState->mcclGin->deregMrSym(ginState->ginComms[n], ginHostWins[n]));
    }
    ginHostWins[n] = nullptr;
  }
  return mcclSuccess;
}

mcclResult_t mcclGinAllocSignalsCounters(struct mcclComm* comm, int nSignals, uint32_t* outSignal0,
                                         int nCounters, uint32_t* outCounter0) {
  mcclResult_t ret = mcclSuccess;
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  int64_t start;
  bool signalsAllocated = false;
  bool countersAllocated = false;
  if (nSignals != 0) {
    MCCLCHECKGOTO(
      mcclSpaceAlloc(&ginState->signalSpace, ginState->signalSpaceSize, nSignals, 1, &start), ret,
      fail);
    *outSignal0 = (uint32_t)start;
    signalsAllocated = true;
  }
  if (nCounters != 0) {
    MCCLCHECKGOTO(
      mcclSpaceAlloc(&ginState->counterSpace, ginState->counterSpaceSize, nCounters, 1, &start),
      ret, fail_signals);
    *outCounter0 = (uint32_t)start;
    countersAllocated = true;
  }

  // Device GIN contexts share communicator-level pools. A freed range can
  // therefore be reused by a new devComm; restore NCCL's fresh-context
  // invariant before publishing the new signal/counter offsets.
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
      MCCLCHECKGOTO(mcclGinProxyResetSignalsCounters(
        ginState->ginCtx[n], nSignals ? *outSignal0 : 0, nSignals,
        nCounters ? *outCounter0 : 0, nCounters), ret, fail_alloc);
    } else if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI) {
      MCCLCHECKGOTO(mcclGinGdakiResetSignalsCounters(
        ginState->ginCtx[n], nSignals ? *outSignal0 : 0, nSignals,
        nCounters ? *outCounter0 : 0, nCounters), ret, fail_alloc);
    } else {
      ret = mcclInvalidUsage;
      goto fail_alloc;
    }
  }
  return mcclSuccess;
fail_alloc:
  if (countersAllocated)
    mcclSpaceFree(&ginState->counterSpace, *outCounter0, nCounters);
fail_signals:
  if (signalsAllocated)
    mcclSpaceFree(&ginState->signalSpace, *outSignal0, nSignals);
fail:
  return ret;
}

mcclResult_t mcclGinFreeSignalsCounters(struct mcclComm* comm, uint32_t signal0, int nSignals,
                                        uint32_t counter0, int nCounters) {
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  if (nSignals != 0) mcclSpaceFree(&ginState->signalSpace, signal0, nSignals);
  if (nCounters != 0) mcclSpaceFree(&ginState->counterSpace, counter0, nCounters);
  return mcclSuccess;
}

mcclResult_t mcclGinQueryLastError(struct mcclGinState* ginState, bool* hasError) {
  if (ginState == nullptr || hasError == nullptr) return mcclInternalError;
  *hasError = false;
  mcclResult_t asyncResult = __atomic_load_n(&ginState->asyncResult, __ATOMIC_ACQUIRE);
  if (asyncResult != mcclSuccess) {
    *hasError = true;
    return mcclSuccess;
  }
  bool hasError_ = false;
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY)
      MCCLCHECK(mcclGinProxyQueryLastErrorRma(ginState->ginCtx[n], &hasError_));
    else if (ginState->mcclGin != nullptr && ginState->mcclGin->queryLastError != nullptr)
      MCCLCHECK(ginState->mcclGin->queryLastError(ginState->ginCtx[n], &hasError_));
    if (hasError_) break;
  }
  *hasError = hasError_;
  return mcclSuccess;
}
