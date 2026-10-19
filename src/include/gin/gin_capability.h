/*************************************************************************
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd. All rights reserved.
 ************************************************************************/

#ifndef MCCL_GIN_CAPABILITY_H_
#define MCCL_GIN_CAPABILITY_H_

#include "mccl.h"
#include "plugin/mccl_net.h"

// MCCL-owned GIN capability surface.  This is intentionally independent of
// the plugin ABI: mcclGin_v12_t remains frozen and is adapted behind these
// types.

#define MCCL_GIN_CONTEXT_CONFIG_VERSION 1

// Version of the legacy plugin ABI.  This is deliberately not a NCCL GIN
// plugin-version claim: MCCL owns this capability contract and adapts v12
// behind it.
#define MCCL_GIN_BACKEND_VERSION_LEGACY_V12 12

struct mcclGinContextConfig {
  size_t size;
  unsigned int magic;
  unsigned int version;

  int nSignals;
  int nCounters;
  int nContexts;
  int queueDepth;
  int trafficClass;

  // Version of the backend data-plane contract, not the plugin ABI version.
  int backendVersion;
  // Stride between ranks connected by this context.  Legacy v12 supports 1.
  int rankStride;
};

#define MCCL_GIN_CONTEXT_CONFIG_INITIALIZER {                                   \
    sizeof(mcclGinContextConfig), MCCL_API_MAGIC,                              \
    MCCL_GIN_CONTEXT_CONFIG_VERSION, 0, 0, 1, 0, MCCL_CONFIG_UNDEF_INT, 0, 1   \
}

struct mcclGinBackendCapabilities {
  bool supportsStrongSignals;
  bool supportsVASignals;
  bool supportsCustomStride;
  // CFT is intentionally unsupported by the current MCCL contract.  The
  // field keeps the capability query explicit for NCCL 2.32-aware callers,
  // but MCCL always clears it at the backend boundary.
  bool supportsCFT;
  int backendVersion;
  int rankStride;
};

struct mcclGinRuntimeProperties {
  bool supportsStrongSignals;
  bool supportsVASignals;
  bool supportsCustomStride;
  bool supportsCFT;
  int backendVersion;
  int rankStride;
  // True only when every connection/NIC for the collComm satisfies the
  // property.  Unknown or partially supported configurations must be false.
  bool flushesAllPutsOnAnySignal;
};

struct mcclGinRequirements {
  bool strongSignalsRequired;
  bool vaSignalsRequired;
  // Reserved for NCCL 2.32-style callers.  This MCCL API version never
  // implements CFT, so any true request is rejected explicitly.
  bool cftRequired;
  // 0 means no custom stride requirement.
  int customStride;
};

struct mcclGinBackend;

struct mcclGinBackendOps {
  const char* (*name)(const struct mcclGinBackend* backend);
  mcclResult_t (*getCapabilities)(const struct mcclGinBackend* backend,
                                  struct mcclGinBackendCapabilities* capabilities);
  mcclResult_t (*createContext)(const struct mcclGinBackend* backend, void* collComm,
                                const struct mcclGinContextConfig* config,
                                const struct mcclGinRuntimeProperties* properties,
                                void** ginCtx, mcclNetDeviceHandle_v11_t** devHandle);
  mcclResult_t (*destroyContext)(const struct mcclGinBackend* backend, void* ginCtx);
  mcclResult_t (*getRuntimeProperties)(const struct mcclGinBackend* backend, void* collComm,
                                       const struct mcclGinContextConfig* config,
                                       struct mcclGinRuntimeProperties* properties);
};

struct mcclGinBackend {
  const struct mcclGinBackendOps* ops;
  void* impl;
};

// Adapter for the frozen mcclGin_v12_t table.  It translates MCCL's context
// config into the legacy createContext signature.  The adapter is conservative:
// the v12 table has no capability or per-collComm property query, so every
// unknown capability defaults to false and rankStride defaults to one.  CFT is
// not merely unknown: MCCL's current capability contract hard-codes it false.
struct mcclGinLegacyV12Adapter {
  struct mcclGinBackend backend;
  mcclGin_t* gin;
};

mcclGinBackendCapabilities mcclGinBackendCapabilitiesUnknown();

void mcclGinRuntimePropertiesInit(struct mcclGinRuntimeProperties* properties);

bool mcclGinContextConfigIsValid(const struct mcclGinContextConfig* config);

const char* mcclGinBackendName(const struct mcclGinBackend* backend);

mcclResult_t mcclGinBackendGetCapabilities(
    const struct mcclGinBackend* backend,
    struct mcclGinBackendCapabilities* capabilities);

mcclResult_t mcclGinBackendCreateContext(
    const struct mcclGinBackend* backend, void* collComm,
    const struct mcclGinContextConfig* config,
    const struct mcclGinRuntimeProperties* properties,
    void** ginCtx, mcclNetDeviceHandle_v11_t** devHandle);

mcclResult_t mcclGinBackendDestroyContext(
    const struct mcclGinBackend* backend, void* ginCtx);

mcclResult_t mcclGinBackendGetRuntimeProperties(
    const struct mcclGinBackend* backend, void* collComm,
    const struct mcclGinContextConfig* config,
    struct mcclGinRuntimeProperties* properties);

// Conservative aggregation for multiple backends, contexts, or NICs.  Boolean
// capabilities are ANDed, backendVersion is the minimum safe version, and a
// rank-stride mismatch is rejected because it cannot be represented as one
// runtime property.
mcclResult_t mcclGinAggregateRuntimeProperties(
    const struct mcclGinRuntimeProperties* properties, int count,
    struct mcclGinRuntimeProperties* aggregate);

// Requirement validation consumes the same aggregated properties reported by
// mcclCommQueryProperties.  A backend may satisfy a weaker requirement with a
// semantically safe stronger capability, but a missing required capability is
// always rejected.
mcclResult_t mcclGinValidateRequirements(
    const struct mcclGinRequirements* requirements,
    const struct mcclGinRuntimeProperties* properties);

// Publish the same effective properties used by requirement validation through
// the public communicator capability struct. The size check keeps compatibility
// with callers that pass an older, shorter mcclCommProperties layout.
void mcclGinPopulateCommProperties(
    const struct mcclGinRuntimeProperties* properties,
    struct mcclCommProperties* commProperties);

void mcclGinLegacyV12AdapterInit(struct mcclGinLegacyV12Adapter* adapter,
                                mcclGin_t* gin);

// Barrier policy shared with the device-side Proxy implementation.  When the
// backend auto-flushes every prior put on any received signal, the producer
// side may skip its explicit flush before a full GIN barrier.
bool mcclGinProxyNeedsExplicitFlush(bool flushesAllPutsOnAnySignal);

#endif
