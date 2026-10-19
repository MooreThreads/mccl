/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "mccl_rma.h"
#include "checks.h"
#include <dlfcn.h>

static mcclRma_v16_t* mcclRma_v16;

mcclRma_t* getMcclRma_v16(void* lib) {
  mcclRma_v16 = (mcclRma_v16_t*)dlsym(lib, "mcclRmaPlugin_v16");
  if (mcclRma_v16) {
    INFO(MCCL_INIT | MCCL_NET, "RMA/Plugin: Loaded rma plugin %s (v16)", mcclRma_v16->name);
    return mcclRma_v16;
  }
  return nullptr;
}
