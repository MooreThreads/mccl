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

#include <dlfcn.h>
#include "debug.h"
#include "checks.h"
#include "mccl_tuner.h"

static mcclTuner_v4_t* mcclTuner_v4;
static mcclTuner_t mcclTuner;

static mcclResult_t mcclTuner_finalize(void* ctx) {
  return mcclTuner_v4->destroy(ctx);
}

static mcclResult_t mcclTuner_init(void** context, uint64_t commId, size_t nRanks, size_t nNodes, mcclDebugLogger_t logfn,
                                   mcclMtlDomainInfo_v5_t* mtlDomainInfo, mcclTunerConstants_t* /*constants*/) {
  MCCLCHECK(mcclTuner_v4->init(nRanks, nNodes, logfn, context));
  mcclTuner.getCollInfo = mcclTuner_v4->getCollInfo;
  mcclTuner.finalize = mcclTuner_finalize;
  return mcclSuccess;
}

mcclTuner_t* getTuner_v4(void* lib) {
  mcclTuner_v4 = (mcclTuner_v4_t*)dlsym(lib, "mcclTunerPlugin_v4");
  if (mcclTuner_v4) {
    mcclTuner.name = mcclTuner_v4->name;
    mcclTuner.init = mcclTuner_init;

    INFO(MCCL_INIT|MCCL_TUNING, "TUNER/Plugin: Using %s (v4)", mcclTuner_v4->name);
    return &mcclTuner;
  }
  return NULL;
}
