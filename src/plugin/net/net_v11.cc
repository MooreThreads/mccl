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

#include "mccl_net.h"
#include "proxy.h"
#include <dlfcn.h>

static mcclNet_v11_t* mcclNet_v11;
static mcclCollNet_v11_t* mcclCollNet_v11;
static mcclGin_v11_t* mcclGin_v11;
static mcclGin_v12_t* mcclGin_v12;
static mcclGin_v12_t mcclGin_v11_adapter;

static mcclResult_t mcclGin_v11_iget(void*, uint64_t, void*, size_t, uint64_t, void*, uint32_t, void** request) {
  if (request) *request = nullptr;
  WARN("GIN v11 plugin does not support iget");
  return mcclInternalError;
}

static mcclResult_t mcclGin_v11_iflush(void*, void*, uint32_t, void** request) {
  if (request) *request = nullptr;
  WARN("GIN v11 plugin does not support iflush");
  return mcclInternalError;
}

static mcclGin_v12_t* adaptMcclGin_v11(mcclGin_v11_t* gin) {
  mcclGin_v11_adapter = {};
  mcclGin_v11_adapter.name = gin->name;
  mcclGin_v11_adapter.init = gin->init;
  mcclGin_v11_adapter.devices = gin->devices;
  mcclGin_v11_adapter.getProperties = gin->getProperties;
  mcclGin_v11_adapter.listen = gin->listen;
  mcclGin_v11_adapter.connect = gin->connect;
  mcclGin_v11_adapter.createContext = gin->createContext;
  mcclGin_v11_adapter.regMrSym = gin->regMrSym;
  mcclGin_v11_adapter.regMrSymDmaBuf = gin->regMrSymDmaBuf;
  mcclGin_v11_adapter.deregMrSym = gin->deregMrSym;
  mcclGin_v11_adapter.destroyContext = gin->destroyContext;
  mcclGin_v11_adapter.closeColl = gin->closeColl;
  mcclGin_v11_adapter.closeListen = gin->closeListen;
  mcclGin_v11_adapter.iput = gin->iput;
  mcclGin_v11_adapter.iputSignal = gin->iputSignal;
  mcclGin_v11_adapter.test = gin->test;
  mcclGin_v11_adapter.ginProgress = gin->ginProgress;
  mcclGin_v11_adapter.queryLastError = gin->queryLastError;
  mcclGin_v11_adapter.finalize = gin->finalize;
  mcclGin_v11_adapter.iget = mcclGin_v11_iget;
  mcclGin_v11_adapter.iflush = mcclGin_v11_iflush;
  return &mcclGin_v11_adapter;
}

mcclNet_t* getMcclNet_v11(void* lib) {
  mcclNet_v11 = (mcclNet_v11_t*)dlsym(lib, "mcclNetPlugin_v11");
  if (mcclNet_v11) {
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded net plugin %s (v11)", mcclNet_v11->name);
    return mcclNet_v11;
  }
  return nullptr;
}

mcclCollNet_t* getMcclCollNet_v11(void* lib) {
  mcclCollNet_v11 = (mcclCollNet_v11_t*)dlsym(lib, "mcclCollNetPlugin_v11");
  if (mcclCollNet_v11) {
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded collnet plugin %s (v11)", mcclCollNet_v11->name);
    return mcclCollNet_v11;
  }
  return nullptr;
}

mcclGin_t* getMcclGin_v12(void* lib) {
  mcclGin_v12 = (mcclGin_v12_t*)dlsym(lib, "mcclGinPlugin_v12");
  if (mcclGin_v12) {
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded gin plugin %s (v12)", mcclGin_v12->name);
    return mcclGin_v12;
  }
  return nullptr;
}

mcclGin_t* getMcclGin_v11(void* lib) {
  mcclGin_v11 = (mcclGin_v11_t*)dlsym(lib, "mcclGinPlugin_v11");
  if (mcclGin_v11) {
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded gin plugin %s (v11)", mcclGin_v11->name);
    return adaptMcclGin_v11(mcclGin_v11);
  }
  return nullptr;
}
