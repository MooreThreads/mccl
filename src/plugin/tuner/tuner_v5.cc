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
#include "mccl_tuner.h"

static mcclTuner_v5_t* mcclTuner_v5;

mcclTuner_t* getTuner_v5(void* lib) {
  mcclTuner_v5 = (mcclTuner_v5_t*)dlsym(lib, "mcclTunerPlugin_v5");
  if (mcclTuner_v5) {
    INFO(MCCL_INIT|MCCL_TUNING, "TUNER/Plugin: Using %s (v5)", mcclTuner_v5->name);
    return mcclTuner_v5;
  }
  return NULL;
}
