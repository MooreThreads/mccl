/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "mccl_profiler.h"
#include "checks.h"
#include <dlfcn.h>

static mcclProfiler_v5_t* mcclProfiler_v5;

mcclProfiler_t* getProfiler_v5(void* lib) {
  mcclProfiler_v5 = (mcclProfiler_v5_t*)dlsym(lib, "mcclProfiler_v5");
  if (mcclProfiler_v5) {
    INFO(MCCL_INIT, "PROFILER/Plugin: Loaded %s (v5)", mcclProfiler_v5->name);
    return mcclProfiler_v5;
  }
  return NULL;
}
