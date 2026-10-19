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

#include <stdlib.h>
#include <dlfcn.h>
#include "debug.h"
#include "mccl_env.h"

static mcclEnv_v1_t* mcclEnv_v1;

mcclEnv_t* getMcclEnv_v1(void* lib) {
  mcclEnv_v1 = (mcclEnv_v1_t*)dlsym(lib, "mcclEnvPlugin_v1");
  if (mcclEnv_v1) {
    INFO(MCCL_INIT|MCCL_ENV, "ENV/Plugin: Using %s (v1)", mcclEnv_v1->name);
    return mcclEnv_v1;
  }
  return nullptr;
}

static mcclResult_t mcclEnvInit(uint8_t mcclMajor, uint8_t mcclMinor, uint8_t mcclPatch, const char* suffix) {
  return mcclSuccess;
}

static mcclResult_t mcclEnvFinalize(void) {
  return mcclSuccess;
}

static const char* mcclEnvGetEnv(const char* name) {
  return getenv(name);
}

mcclEnv_v1_t mcclIntEnv_v1 = {
  .name = "mcclEnvDefault",
  .init = mcclEnvInit,
  .finalize = mcclEnvFinalize,
  .getEnv = mcclEnvGetEnv,
};
