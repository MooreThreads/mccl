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

#include <errno.h>
#include <stdlib.h>
#include <mutex>
#include <atomic>

#include "checks.h"
#include "debug.h"
#include "env.h"
#include "param.h"
#include "plugin.h"

extern mcclEnv_t* getMcclEnv_v1(void* lib);

static void* envPluginLib = nullptr;
static mcclEnv_t* mcclEnvPlugin = nullptr;
extern mcclEnv_v1_t mcclIntEnv_v1;

#define EXT_ENV_PLUGIN 0
#define INT_ENV_PLUGIN 1
#define NUM_ENV_PLUGIN 2
static mcclEnv_t *mcclEnvPlugins[NUM_ENV_PLUGIN] = { nullptr, &mcclIntEnv_v1 };

enum {
  envPluginLoadFailed  = -1,
  envPluginLoadReady   =  0,
  envPluginLoadSuccess =  1,
};
static int envPluginStatus = envPluginLoadReady;

static mcclResult_t mcclEnvPluginLoad(void) {
  const char* envName;
  if (envPluginStatus != envPluginLoadReady) goto exit;

  if ((envName = getenv("MCCL_ENV_PLUGIN")) != nullptr) {
    INFO(MCCL_ENV, "MCCL_ENV_PLUGIN set by environment to %s", envName);
    if (strcasecmp(envName, "none") == 0) {
      goto fail;
    }
  }
  envPluginLib = mcclOpenEnvPluginLib(envName);
  if (nullptr == envPluginLib) {
    goto fail;
  } else if (mcclPluginLibPaths[mcclPluginTypeEnv]) {
    envName = mcclPluginLibPaths[mcclPluginTypeEnv];
  }

  mcclEnvPlugins[EXT_ENV_PLUGIN] = getMcclEnv_v1(envPluginLib);
  if (nullptr == mcclEnvPlugins[EXT_ENV_PLUGIN]) {
    INFO(MCCL_INIT, "External env plugin %s is unsupported", envName);
    goto fail;
  }
  INFO(MCCL_INIT, "Successfully loaded external env plugin %s", envName);

  envPluginStatus = envPluginLoadSuccess;

exit:
  return mcclSuccess;
fail:
  // Fallback to internal/default plugin
  if (envPluginLib) MCCLCHECK(mcclClosePluginLib(envPluginLib, mcclPluginTypeEnv));
  envPluginLib = nullptr;
  envPluginStatus = envPluginLoadFailed;
  goto exit;
}

static mcclResult_t mcclEnvPluginUnload(void) {
  if (mcclEnvPlugin) {
    INFO(MCCL_INIT, "ENV/Plugin: Closing env plugin %s", mcclEnvPlugin->name);
  }
  if (mcclEnvPlugins[EXT_ENV_PLUGIN]) {
    mcclEnvPlugin = mcclEnvPlugins[INT_ENV_PLUGIN];
    mcclEnvPlugins[EXT_ENV_PLUGIN] = nullptr;
  }
  MCCLCHECK(mcclClosePluginLib(envPluginLib, mcclPluginTypeEnv));
  return mcclSuccess;
}

void mcclEnvPluginFinalize(void);

static bool initialized;

mcclResult_t mcclEnvPluginInit(void) {
  initEnv();
  MCCLCHECK(mcclEnvPluginLoad());
  mcclEnvPlugin = (envPluginLoadSuccess == envPluginStatus) ? mcclEnvPlugins[EXT_ENV_PLUGIN] : mcclEnvPlugins[INT_ENV_PLUGIN];
  MCCLCHECK(mcclEnvPlugin->init(MCCL_MAJOR, MCCL_MINOR, MCCL_PATCH, MCCL_SUFFIX));
  atexit(mcclEnvPluginFinalize);
  __atomic_store_n(&initialized, true, __ATOMIC_RELEASE);
  return mcclSuccess;
}

void mcclEnvPluginFinalize(void) {
  // 用于避免 finalize 的时候调用 musa api
  env_plugin_finalize = true;
  if (mcclEnvPlugin && mcclEnvPlugin->finalize) {
    mcclEnvPlugin->finalize();
    mcclEnvPluginUnload();
  }
  env_plugin_finalize = false;
}

const char* mcclEnvPluginGetEnv(const char* name) {
  return mcclEnvPlugin->getEnv(name);
}

bool mcclEnvPluginInitialized(void) {
  return __atomic_load_n(&initialized, __ATOMIC_ACQUIRE);
}
