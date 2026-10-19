/*************************************************************************
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd. All rights reserved.
 ************************************************************************/

#include "gin/gin_capability.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

mcclGinBackendCapabilities mcclGinBackendCapabilitiesUnknown() {
  mcclGinBackendCapabilities capabilities = {};
  capabilities.backendVersion = -1;
  return capabilities;
}

void mcclGinRuntimePropertiesInit(mcclGinRuntimeProperties* properties) {
  if (properties == nullptr) return;
  *properties = {};
  properties->backendVersion = -1;
}

bool mcclGinContextConfigIsValid(const mcclGinContextConfig* config) {
  return config != nullptr && config->size >= sizeof(*config) &&
         config->magic == MCCL_API_MAGIC &&
         config->version == MCCL_GIN_CONTEXT_CONFIG_VERSION &&
         config->nSignals >= 0 && config->nCounters >= 0 &&
         config->nContexts > 0 && config->queueDepth >= 0 &&
         config->backendVersion >= 0 && config->rankStride > 0;
}

const char* mcclGinBackendName(const mcclGinBackend* backend) {
  if (backend == nullptr || backend->ops == nullptr ||
      backend->ops->name == nullptr) {
    return "unknown";
  }
  const char* name = backend->ops->name(backend);
  return name == nullptr ? "unknown" : name;
}

mcclResult_t mcclGinBackendGetCapabilities(
    const mcclGinBackend* backend, mcclGinBackendCapabilities* capabilities) {
  if (backend == nullptr || backend->ops == nullptr ||
      backend->ops->getCapabilities == nullptr || capabilities == nullptr) {
    return mcclInvalidArgument;
  }
  *capabilities = mcclGinBackendCapabilitiesUnknown();
  mcclResult_t result = backend->ops->getCapabilities(backend, capabilities);
  // CFT is a policy-level non-capability in this MCCL contract version.  Do
  // not let a backend or stub accidentally advertise support.
  capabilities->supportsCFT = false;
  return result;
}

mcclResult_t mcclGinBackendCreateContext(
    const mcclGinBackend* backend, void* collComm,
    const mcclGinContextConfig* config,
    const mcclGinRuntimeProperties* properties, void** ginCtx,
    mcclNetDeviceHandle_v11_t** devHandle) {
  if (backend == nullptr || backend->ops == nullptr ||
      backend->ops->createContext == nullptr || collComm == nullptr ||
      ginCtx == nullptr || devHandle == nullptr ||
      !mcclGinContextConfigIsValid(config) || properties == nullptr ||
      properties->backendVersion != config->backendVersion ||
      properties->rankStride != config->rankStride ||
      properties->supportsCFT ||
      (properties->rankStride != 1 && !properties->supportsCustomStride)) {
    return mcclInvalidArgument;
  }
  *ginCtx = nullptr;
  *devHandle = nullptr;
  return backend->ops->createContext(backend, collComm, config, properties,
                                     ginCtx, devHandle);
}

mcclResult_t mcclGinBackendDestroyContext(
    const mcclGinBackend* backend, void* ginCtx) {
  if (backend == nullptr || backend->ops == nullptr ||
      backend->ops->destroyContext == nullptr) {
    return mcclInvalidArgument;
  }
  if (ginCtx == nullptr) return mcclSuccess;
  return backend->ops->destroyContext(backend, ginCtx);
}

mcclResult_t mcclGinBackendGetRuntimeProperties(
    const mcclGinBackend* backend, void* collComm,
    const mcclGinContextConfig* config,
    mcclGinRuntimeProperties* properties) {
  if (backend == nullptr || backend->ops == nullptr ||
      backend->ops->getRuntimeProperties == nullptr || collComm == nullptr ||
      !mcclGinContextConfigIsValid(config) || properties == nullptr) {
    return mcclInvalidArgument;
  }
  mcclGinRuntimePropertiesInit(properties);
  mcclResult_t result = backend->ops->getRuntimeProperties(
      backend, collComm, config, properties);
  // CFT remains unsupported even if a future backend reports it by mistake.
  properties->supportsCFT = false;
  return result;
}

mcclResult_t mcclGinAggregateRuntimeProperties(
    const mcclGinRuntimeProperties* properties, int count,
    mcclGinRuntimeProperties* aggregate) {
  if (properties == nullptr || aggregate == nullptr || count <= 0 ||
      properties[0].backendVersion < 0 || properties[0].rankStride <= 0) {
    return mcclInvalidArgument;
  }

  mcclGinRuntimeProperties result = properties[0];
  for (int i = 1; i < count; ++i) {
    if (properties[i].backendVersion < 0 || properties[i].rankStride <= 0) {
      return mcclInvalidArgument;
    }
    result.supportsStrongSignals &= properties[i].supportsStrongSignals;
    result.supportsVASignals &= properties[i].supportsVASignals;
    result.supportsCustomStride &= properties[i].supportsCustomStride;
    result.supportsCFT &= properties[i].supportsCFT;
    result.flushesAllPutsOnAnySignal &=
        properties[i].flushesAllPutsOnAnySignal;
    result.backendVersion =
        std::min(result.backendVersion, properties[i].backendVersion);
    if (result.rankStride != properties[i].rankStride) {
      return mcclInvalidUsage;
    }
  }
  result.supportsCFT = false;
  *aggregate = result;
  return mcclSuccess;
}

mcclResult_t mcclGinValidateRequirements(
    const mcclGinRequirements* requirements,
    const mcclGinRuntimeProperties* properties) {
  if (requirements == nullptr || properties == nullptr ||
      properties->backendVersion < 0 || properties->rankStride <= 0 ||
      requirements->customStride < 0) {
    return mcclInvalidArgument;
  }
  if (requirements->strongSignalsRequired &&
      !properties->supportsStrongSignals) {
    return mcclInvalidUsage;
  }
  if (requirements->vaSignalsRequired && !properties->supportsVASignals) {
    return mcclInvalidUsage;
  }
  // CFT is a fixed non-capability in this MCCL API, independent of what any
  // current or future backend reports.
  if (requirements->cftRequired) {
    return mcclInvalidUsage;
  }
  if (requirements->customStride != 0 &&
      (!properties->supportsCustomStride ||
       requirements->customStride != properties->rankStride)) {
    return mcclInvalidUsage;
  }
  return mcclSuccess;
}

void mcclGinPopulateCommProperties(
    const mcclGinRuntimeProperties* properties,
    mcclCommProperties* commProperties) {
  if (properties == nullptr || commProperties == nullptr) return;
  const size_t requiredSize =
      offsetof(mcclCommProperties, ginSupportsCFT) +
      sizeof(commProperties->ginSupportsCFT);
  if (commProperties->size < requiredSize) return;
  commProperties->ginSupportsStrongSignals = properties->supportsStrongSignals ? 1 : 0;
  commProperties->ginSupportsVASignals = properties->supportsVASignals ? 1 : 0;
  commProperties->ginSupportsCustomStride = properties->supportsCustomStride ? 1 : 0;
  commProperties->ginBackendVersion = properties->backendVersion;
  commProperties->ginRankStride = properties->rankStride;
  commProperties->ginFlushesAllPutsOnAnySignal =
      properties->flushesAllPutsOnAnySignal ? 1 : 0;
  commProperties->ginSupportsCFT = 0;
}

bool mcclGinProxyNeedsExplicitFlush(bool flushesAllPutsOnAnySignal) {
  return !flushesAllPutsOnAnySignal;
}

namespace {

const mcclGinLegacyV12Adapter* legacyV12Adapter(
    const mcclGinBackend* backend) {
  return backend == nullptr
             ? nullptr
             : static_cast<const mcclGinLegacyV12Adapter*>(backend->impl);
}

const char* legacyV12Name(const mcclGinBackend* backend) {
  const auto* adapter = legacyV12Adapter(backend);
  if (adapter == nullptr || adapter->gin == nullptr ||
      adapter->gin->name == nullptr) return "legacy-gin-v12";
  return adapter->gin->name;
}

mcclResult_t legacyV12GetCapabilities(
    const mcclGinBackend* backend, mcclGinBackendCapabilities* capabilities) {
  const auto* adapter = legacyV12Adapter(backend);
  if (adapter == nullptr || adapter->gin == nullptr) return mcclInvalidArgument;
  *capabilities = mcclGinBackendCapabilitiesUnknown();
  capabilities->backendVersion = MCCL_GIN_BACKEND_VERSION_LEGACY_V12;
  capabilities->rankStride = 1;
  return mcclSuccess;
}

mcclResult_t legacyV12CreateContext(
    const mcclGinBackend* backend, void* collComm,
    const mcclGinContextConfig* config,
    const mcclGinRuntimeProperties* properties, void** ginCtx,
    mcclNetDeviceHandle_v11_t** devHandle) {
  const auto* adapter = legacyV12Adapter(backend);
  if (adapter == nullptr || adapter->gin == nullptr ||
      adapter->gin->createContext == nullptr ||
      config->rankStride != 1 ||
      config->backendVersion != MCCL_GIN_BACKEND_VERSION_LEGACY_V12 ||
      properties->supportsCustomStride || properties->supportsCFT) {
    return mcclInvalidUsage;
  }
  // Strong and VA support are source-backed properties of the in-tree v12
  // implementations. They require no additional argument in the frozen
  // createContext ABI, so they are validated by policy and ignored here.
  return adapter->gin->createContext(
      collComm, config->nSignals, config->nCounters, config->queueDepth,
      config->trafficClass, ginCtx, devHandle);
}

mcclResult_t legacyV12DestroyContext(
    const mcclGinBackend* backend, void* ginCtx) {
  const auto* adapter = legacyV12Adapter(backend);
  if (adapter == nullptr || adapter->gin == nullptr ||
      adapter->gin->destroyContext == nullptr) {
    return mcclInvalidArgument;
  }
  return adapter->gin->destroyContext(ginCtx);
}

mcclResult_t legacyV12GetRuntimeProperties(
    const mcclGinBackend* backend, void* collComm,
    const mcclGinContextConfig* config,
    mcclGinRuntimeProperties* properties) {
  (void)collComm;
  (void)config;
  const auto* adapter = legacyV12Adapter(backend);
  if (adapter == nullptr || adapter->gin == nullptr) return mcclInvalidArgument;
  mcclGinRuntimePropertiesInit(properties);
  // The v12 ABI exposes neither capability queries nor a per-collComm
  // flush-property query.  Keep every unknown capability disabled.
  properties->backendVersion = MCCL_GIN_BACKEND_VERSION_LEGACY_V12;
  properties->rankStride = 1;
  return mcclSuccess;
}

const mcclGinBackendOps legacyV12Ops = {
    legacyV12Name,
    legacyV12GetCapabilities,
    legacyV12CreateContext,
    legacyV12DestroyContext,
    legacyV12GetRuntimeProperties,
};

}  // namespace

void mcclGinLegacyV12AdapterInit(mcclGinLegacyV12Adapter* adapter,
                                mcclGin_t* gin) {
  if (adapter == nullptr) return;
  adapter->backend.ops = &legacyV12Ops;
  adapter->backend.impl = adapter;
  adapter->gin = gin;
}
