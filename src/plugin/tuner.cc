/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <errno.h>
#include <stdlib.h>
#include <mutex>

#include "checks.h"
#include "debug.h"
#include "tuner.h"
#include "plugin.h"

extern mcclTuner_t* getTuner_v2(void* lib);
extern mcclTuner_t* getTuner_v3(void* lib);
extern mcclTuner_t* getTuner_v4(void* lib);
extern mcclTuner_t* getTuner_v5(void* lib);

static std::mutex tunerPluginMutex;
static int tunerPluginRefCount;
static void* tunerPluginLib = nullptr;
static mcclTuner_t* tunerSymbol = nullptr;

enum {
  tunerPluginLoadFailed  = -1,
  tunerPluginLoadReady   =  0,
  tunerPluginLoadSuccess =  1,
};

#define MAX_PLUGIN_LOAD 4

static int status = tunerPluginLoadReady;

mcclResult_t mcclTunerPluginLoad(struct mcclComm* comm) {
  const char* tunerName;
  // Initialize to nullptr by default if plugin tuner cannot be loaded.
  comm->tuner = nullptr;
  if (tunerPluginLoadFailed == status) {
    return mcclSuccess;
  }

  std::lock_guard<std::mutex> lock(tunerPluginMutex);
  if (tunerPluginLoadFailed == status) {
    goto exit;
  }

  if (tunerPluginLoadSuccess == status) {
    comm->tuner = tunerSymbol;
    ++tunerPluginRefCount;
    goto exit;
  }

  if ((tunerName = mcclGetEnv("MCCL_TUNER_PLUGIN")) != nullptr) {
    INFO(MCCL_ENV|MCCL_TUNING, "MCCL_TUNER_PLUGIN set by environment to %s", tunerName);
    if (strcasecmp(tunerName, "none") == 0)
      goto fail;
  }
  tunerPluginLib = mcclOpenTunerPluginLib(tunerName);
  if (nullptr == tunerPluginLib) {
    tunerPluginLib = mcclGetNetPluginLib(mcclPluginTypeTuner);
    if (nullptr == tunerPluginLib) {
      goto fail;
    }
    tunerName = nullptr;
  } else if (mcclPluginLibPaths[mcclPluginTypeTuner]) {
    tunerName = mcclPluginLibPaths[mcclPluginTypeTuner];
  }

  tunerSymbol = getTuner_v5(tunerPluginLib);
  if (tunerSymbol == NULL) {
    tunerSymbol = getTuner_v4(tunerPluginLib);
  }
  if (tunerSymbol == NULL) {
    tunerSymbol = getTuner_v3(tunerPluginLib);
  }
  if (tunerSymbol == NULL) {
    tunerSymbol = getTuner_v2(tunerPluginLib);
  }
  if (tunerSymbol == NULL) {
    if (tunerName) INFO(MCCL_INIT|MCCL_TUNING, "External tuner plugin %s is unsupported", tunerName);
    goto fail;
  }
  if (tunerName) INFO(MCCL_INIT|MCCL_TUNING, "Successfully loaded external tuner plugin %s", tunerName);

  comm->tuner = tunerSymbol;
  ++tunerPluginRefCount;
  status = tunerPluginLoadSuccess;
  comm->tunerPluginLoaded = 1;

exit:
  return mcclSuccess;
fail:
  if (tunerPluginLib) MCCLCHECK(mcclClosePluginLib(tunerPluginLib, mcclPluginTypeTuner));
  tunerPluginLib = nullptr;
  status = tunerPluginLoadFailed;
  goto exit;
}

mcclResult_t mcclTunerPluginUnload(struct mcclComm* comm) {
  std::lock_guard<std::mutex> lock(tunerPluginMutex);
  if (comm->tunerPluginLoaded && 0 == (--tunerPluginRefCount)) {
    INFO(MCCL_INIT|MCCL_TUNING, "TUNER/Plugin: Closing tuner: '%s'", tunerSymbol->name);
    MCCLCHECK(mcclClosePluginLib(tunerPluginLib, mcclPluginTypeTuner));
    tunerPluginLib = nullptr;
    tunerSymbol = nullptr;
    comm->tuner = nullptr;
    status = tunerPluginLoadReady;
    comm->tunerPluginLoaded = 0;
  }
  return mcclSuccess;
}
