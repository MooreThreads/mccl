/*************************************************************************
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 ************************************************************************/
#ifndef MCCL_CONFIG_COMPAT_H_
#define MCCL_CONFIG_COMPAT_H_

#include "mccl.h"
#include <stddef.h>
#include <string.h>

/* MCCL <= 2.30 uses a different order for numRmaCtx/graphUsageMode.
 * Never prefix-copy this layout into the NCCL 2.32-compatible config. */
struct mcclConfigLegacy {
  /* attributes that users should never touch. */
  size_t size;
  unsigned int magic;
  unsigned int version;
  /* attributes that users are able to customize. */
  int blocking;
  int cgaClusterSize;
  int minCTAs;
  int maxCTAs;
  const char *netName;
  int splitShare;
  int trafficClass;
  const char *commName;
  int collnetEnable;
  int CTAPolicy;
  int shrinkShare;
  int mtlsCTAs;
  int nChannelsPerNetPeer;
  int mtlinkCentricSched;
  int numRmaCtx;
  int graphUsageMode;
  int maxP2pPeers;
};

template<typename T>
static inline void mcclConfigReadField(const void* src, size_t size, size_t offset, T* out) {
  if (offset <= size && sizeof(T) <= size - offset)
    memcpy(out, static_cast<const char*>(src) + offset, sizeof(T));
}

static inline mcclResult_t mcclConfigDecode(const void* src, mcclConfig_t* out) {
  const mcclConfig_t defaults = MCCL_CONFIG_INITIALIZER;
  *out = defaults;
  if (src == nullptr) return mcclSuccess;
  size_t size;
  memcpy(&size, src, sizeof(size));
  if (size < offsetof(mcclConfig_t, blocking)) return mcclInvalidArgument;
  unsigned int magic, version;
  mcclConfigReadField(src, size, offsetof(mcclConfig_t, magic), &magic);
  mcclConfigReadField(src, size, offsetof(mcclConfig_t, version), &version);
  if (magic != MCCL_API_MAGIC || version == 0) return mcclInvalidArgument;

#define MCCL_READ_CONFIG_FIELD(type, field) \
  mcclConfigReadField(src, size, offsetof(type, field), &out->field)
  if (version < MCCL_VERSION(2, 31, 0)) {
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, blocking);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, cgaClusterSize);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, minCTAs);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, maxCTAs);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, netName);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, splitShare);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, trafficClass);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, commName);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, collnetEnable);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, CTAPolicy);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, shrinkShare);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, mtlsCTAs);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, nChannelsPerNetPeer);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, mtlinkCentricSched);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, graphUsageMode);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, numRmaCtx);
    MCCL_READ_CONFIG_FIELD(mcclConfigLegacy, maxP2pPeers);
    // Preserve the historical <=88-byte caller behavior.
    if (size <= 88) {
      out->graphUsageMode = defaults.graphUsageMode;
      out->maxP2pPeers = defaults.maxP2pPeers;
    }
  } else {
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, blocking);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, cgaClusterSize);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, minCTAs);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, maxCTAs);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, netName);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, splitShare);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, trafficClass);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, commName);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, collnetEnable);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, CTAPolicy);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, shrinkShare);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, mtlsCTAs);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, nChannelsPerNetPeer);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, mtlinkCentricSched);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, graphUsageMode);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, numRmaCtx);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, maxP2pPeers);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, graphStreamOrdering);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, launchOrderImplicit);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, numRmaSig);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, rmaEagerInit);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, hostCftMode);
    MCCL_READ_CONFIG_FIELD(mcclConfig_t, mtlsHostMode);
  }
#undef MCCL_READ_CONFIG_FIELD

  if (version < MCCL_VERSION(2, 14, 0)) out->blocking = defaults.blocking;
  if (version < MCCL_VERSION(2, 17, 0)) {
    out->cgaClusterSize = defaults.cgaClusterSize;
    out->minCTAs = defaults.minCTAs;
    out->maxCTAs = defaults.maxCTAs;
    out->netName = defaults.netName;
  }
  if (version < MCCL_VERSION(2, 25, 0)) out->trafficClass = defaults.trafficClass;
  if (version < MCCL_VERSION(2, 27, 0)) {
    out->collnetEnable = defaults.collnetEnable;
    out->CTAPolicy = defaults.CTAPolicy;
    out->shrinkShare = defaults.shrinkShare;
    out->mtlsCTAs = defaults.mtlsCTAs;
  }
  if (version < MCCL_VERSION(2, 28, 0)) {
    out->nChannelsPerNetPeer = defaults.nChannelsPerNetPeer;
    out->mtlinkCentricSched = defaults.mtlinkCentricSched;
  }
  if (version < MCCL_VERSION(2, 29, 0)) {
    out->graphUsageMode = defaults.graphUsageMode;
    out->maxP2pPeers = defaults.maxP2pPeers;
  }
  return mcclSuccess;
}

/* MR-1 exposes the schema; MR-2 connects these controls to the runtime.
 * Reject explicit settings until that implementation is present. */
static inline mcclResult_t mcclConfigCheckExtensions(const mcclConfig_t* config) {
  if (config->graphStreamOrdering != MCCL_CONFIG_UNDEF_INT ||
      config->launchOrderImplicit != MCCL_CONFIG_UNDEF_INT ||
      config->numRmaSig != MCCL_CONFIG_UNDEF_INT ||
      config->rmaEagerInit != MCCL_CONFIG_UNDEF_INT ||
      config->hostCftMode != MCCL_CONFIG_UNDEF_INT ||
      config->mtlsHostMode != MCCL_CONFIG_UNDEF_INT)
    return mcclInvalidUsage;
  return mcclSuccess;
}

static inline mcclResult_t mcclWindowCheckFlags(int flags) {
  const int known = MCCL_WIN_COLL_SYMMETRIC | MCCL_WIN_STRICT_ORDERING |
                    MCCL_WIN_GIN_ONLY | MCCL_WIN_CFT_COUNTED;
  if (flags & ~known) return mcclInvalidArgument;
  // GIN_ONLY is a supported capability restriction.  CFT_COUNTED is still
  // not implemented by MCCL, so keep rejecting that extension explicitly.
  if ((flags & MCCL_WIN_GIN_ONLY) && (flags & MCCL_WIN_COLL_SYMMETRIC))
    return mcclInvalidArgument;
  if (flags & MCCL_WIN_CFT_COUNTED) return mcclInvalidUsage;
  return mcclSuccess;
}
#endif
