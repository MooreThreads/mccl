/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "checks.h"
#include "debug.h"
#include "mccl_rma.h"
#include "param.h"
#include "plugin.h"
#include "rma_plugin.h"

#include <mutex>
#include <string.h>

typedef mcclRma_t* getMcclRma_t(void* pluginLib);

extern getMcclRma_t getMcclRma_v16;
extern getMcclRma_t getMcclRma_v15;
extern getMcclRma_t getMcclRma_v14;
extern getMcclRma_t getMcclRma_v13;

static constexpr int rmaVersions[] = {16, 15, 14, 13};
static getMcclRma_t* getRma[] = {
    getMcclRma_v16, getMcclRma_v15, getMcclRma_v14, getMcclRma_v13};
static constexpr int rmaVersionCount = sizeof(rmaVersions) / sizeof(rmaVersions[0]);
static constexpr int maxNameLength = 255;
// One slot for the NET fallback and one for the in-tree IB provider.
static constexpr int reservedPluginSlots = 2;

enum mcclRmaPluginState {
  mcclRmaPluginStateDisabled = -2,
  mcclRmaPluginStateLoadFailed = -1,
  mcclRmaPluginStateLoadReady = 0,
  mcclRmaPluginStateInitReady = 1,
  mcclRmaPluginStateEnabled = 2,
};

struct mcclRmaPluginLib {
  char name[maxNameLength];
  void* dlHandle;
  mcclRma_t* rma;
  int version;
  mcclRmaPluginState state;
  int refCount;
  int physDevs;
  bool fromNet;
};

static mcclRmaPluginLib pluginLibs[MCCL_RMA_MAX_PLUGINS] = {};
static int pluginCount;
static std::once_flag pluginListOnce;
static std::mutex pluginMutex;

bool mcclRmaPluginRequested() {
  const char* name = mcclGetEnv("MCCL_RMA_PLUGIN");
  return name != nullptr && name[0] != '\0' && strcasecmp(name, "none") != 0;
}

static void addPluginName(int* count, const char* name) {
  if (*count >= MCCL_RMA_MAX_PLUGINS - reservedPluginSlots) return;
  if (name == nullptr || name[0] == '\0' || strlen(name) >= maxNameLength) return;
  mcclRmaPluginLib* plugin = &pluginLibs[*count];
  snprintf(plugin->name, sizeof(plugin->name), "%s", name);
  plugin->state = mcclRmaPluginStateLoadReady;
  (*count)++;
}

static void initPluginList() {
  int count = 0;
  const char* configured = mcclGetEnv("MCCL_RMA_PLUGIN");
  if (configured == nullptr) {
    addPluginName(&count, "libmccl-rma.so");
  } else if (strcasecmp(configured, "none") != 0) {
    char* names = strdup(configured);
    char* save = nullptr;
    for (char* name = strtok_r(names, ",", &save); name != nullptr;
         name = strtok_r(nullptr, ",", &save)) {
      addPluginName(&count, name);
    }
    free(names);
  }

  // Resolve the NET fallback lazily, after standalone RMA candidates have been tried.
  // openPluginLib stores one handle per plugin type, so resolving it here would let a
  // later failed standalone open overwrite the borrowed NET handle.
  if (count < MCCL_RMA_MAX_PLUGINS) {
    mcclRmaPluginLib* plugin = &pluginLibs[count++];
    plugin->state = mcclRmaPluginStateLoadReady;
    plugin->fromNet = true;
    snprintf(plugin->name, sizeof(plugin->name), "%s", "NET plugin");
  }

  // The in-tree IB provider is the final fallback. Keep it after standalone
  // and NET-provided RMA plugins so deployments can override it explicitly.
  if (count < MCCL_RMA_MAX_PLUGINS) {
    mcclRmaPluginLib* plugin = &pluginLibs[count++];
    plugin->rma = &mcclRmaIbProxy;
    plugin->version = rmaVersions[0];
    plugin->state = mcclRmaPluginStateInitReady;
    snprintf(plugin->name, sizeof(plugin->name), "%s", "internal IB RMA");
  }
  pluginCount = count;
}

static mcclResult_t loadPlugin(mcclRmaPluginLib* plugin) {
  if (plugin->dlHandle == nullptr) {
    plugin->dlHandle = plugin->fromNet ? mcclGetNetPluginLib(mcclPluginTypeRma)
                                       : mcclOpenRmaPluginLib(plugin->name);
    if (plugin->dlHandle == nullptr) goto fail;
  }
  for (int i = 0; i < rmaVersionCount; i++) {
    plugin->rma = getRma[i](plugin->dlHandle);
    if (plugin->rma != nullptr) {
      plugin->version = rmaVersions[i];
      plugin->state = mcclRmaPluginStateInitReady;
      return mcclSuccess;
    }
  }

fail:
  if (plugin->dlHandle != nullptr) {
    MCCLCHECK(mcclClosePluginLib(plugin->dlHandle, mcclPluginTypeRma));
  }
  plugin->dlHandle = nullptr;
  plugin->rma = nullptr;
  plugin->version = 0;
  plugin->state = mcclRmaPluginStateLoadFailed;
  return mcclSuccess;
}

static mcclResult_t unloadPlugin(mcclRmaPluginLib* plugin) {
  if (plugin->dlHandle != nullptr && plugin->refCount == 0) {
    MCCLCHECK(mcclClosePluginLib(plugin->dlHandle, mcclPluginTypeRma));
    plugin->dlHandle = nullptr;
    plugin->rma = nullptr;
    plugin->version = 0;
    plugin->physDevs = 0;
    plugin->state = mcclRmaPluginStateLoadReady;
  }
  return mcclSuccess;
}

mcclResult_t mcclRmaPluginAcquire(uint64_t commId, void** rmaContext,
                                  mcclRma_t** rma, int* version, int* pluginIndex) {
  if (rmaContext == nullptr || rma == nullptr || version == nullptr || pluginIndex == nullptr) {
    return mcclInvalidArgument;
  }
  *rmaContext = nullptr;
  *rma = nullptr;
  *version = 0;
  *pluginIndex = -1;

  std::call_once(pluginListOnce, initPluginList);
  std::lock_guard<std::mutex> lock(pluginMutex);
  for (int index = 0; index < pluginCount; index++) {
    mcclRmaPluginLib* plugin = &pluginLibs[index];
    // NET may not have been opened when the process-wide list was created.
    // Unlike a standalone load failure, that ordering is retryable.
    if (plugin->fromNet && plugin->state == mcclRmaPluginStateLoadFailed) {
      plugin->state = mcclRmaPluginStateLoadReady;
    }
    if (plugin->state == mcclRmaPluginStateLoadReady) MCCLCHECK(loadPlugin(plugin));
    if (plugin->state < mcclRmaPluginStateInitReady || plugin->rma == nullptr) continue;

    void* context = nullptr;
    if (plugin->rma->init(&context, commId, mcclDebugLog) != mcclSuccess) {
      plugin->state = mcclRmaPluginStateDisabled;
      continue;
    }
    int ndev = plugin->physDevs;
    if (plugin->state == mcclRmaPluginStateInitReady &&
        (plugin->rma->devices(&ndev) != mcclSuccess || ndev <= 0)) {
      plugin->rma->finalize(context);
      // Version adapters hold version-global dispatch state. Do not revisit a
      // failed candidate after another library of the same ABI has been loaded.
      plugin->state = mcclRmaPluginStateDisabled;
      continue;
    }

    plugin->state = mcclRmaPluginStateEnabled;
    plugin->physDevs = ndev;
    plugin->refCount++;
    *rmaContext = context;
    *rma = plugin->rma;
    *version = plugin->version;
    *pluginIndex = index;
    INFO(MCCL_INIT|MCCL_NET, "RMA/Plugin: Acquired %s (v%d)", plugin->rma->name,
         plugin->version);
    return mcclSuccess;
  }

  INFO(MCCL_INIT|MCCL_NET, "RMA/Plugin: No usable plugin found");
  return mcclSuccess;
}

mcclResult_t mcclRmaPluginRelease(int pluginIndex, void* rmaContext) {
  if (pluginIndex < 0) return mcclSuccess;
  std::lock_guard<std::mutex> lock(pluginMutex);
  if (pluginIndex >= pluginCount) return mcclInvalidArgument;
  mcclRmaPluginLib* plugin = &pluginLibs[pluginIndex];
  if (plugin->rma != nullptr && rmaContext != nullptr) {
    MCCLCHECK(plugin->rma->finalize(rmaContext));
  }
  if (plugin->refCount <= 0) return mcclInternalError;
  plugin->refCount--;
  if (plugin->refCount == 0) MCCLCHECK(unloadPlugin(plugin));
  return mcclSuccess;
}

mcclResult_t mcclRmaPluginGetDevCount(int pluginIndex, int* nPhysDevs) {
  if (nPhysDevs == nullptr) return mcclInvalidArgument;
  std::lock_guard<std::mutex> lock(pluginMutex);
  if (pluginIndex < 0 || pluginIndex >= pluginCount ||
      pluginLibs[pluginIndex].state != mcclRmaPluginStateEnabled) {
    return mcclInvalidArgument;
  }
  *nPhysDevs = pluginLibs[pluginIndex].physDevs;
  return mcclSuccess;
}
