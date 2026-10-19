/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "mccl_rma.h"
#include "checks.h"
#include <dlfcn.h>

static mcclRma_v15_t* mcclRma_v15;
static mcclRma_t mcclRma;

static mcclResult_t mcclRma_v15_getRmaProperties(void* collComm, mcclRmaProperties_t* rmaProps) {
  (void)collComm;
  rmaProps->flushesAllPutsOnAnySignal = false;
  return mcclSuccess;
}

mcclRma_t* getMcclRma_v15(void* lib) {
  mcclRma_v15 = (mcclRma_v15_t*)dlsym(lib, "mcclRmaPlugin_v15");
  if (mcclRma_v15) {
    INFO(MCCL_INIT | MCCL_NET, "RMA/Plugin: Loaded rma plugin %s (v15)", mcclRma_v15->name);
    mcclRma.name = mcclRma_v15->name;
    mcclRma.init = mcclRma_v15->init;
    mcclRma.devices = mcclRma_v15->devices;
    mcclRma.getRmaProperties = mcclRma_v15_getRmaProperties;
    mcclRma.getProperties = mcclRma_v15->getProperties;
    mcclRma.listen = mcclRma_v15->listen;
    mcclRma.connect = mcclRma_v15->connect;
    mcclRma.createContext = mcclRma_v15->createContext;
    mcclRma.regMrSym = mcclRma_v15->regMrSym;
    mcclRma.regMrSymDmaBuf = mcclRma_v15->regMrSymDmaBuf;
    mcclRma.deregMrSym = mcclRma_v15->deregMrSym;
    mcclRma.destroyContext = mcclRma_v15->destroyContext;
    mcclRma.closeColl = mcclRma_v15->closeColl;
    mcclRma.closeListen = mcclRma_v15->closeListen;
    mcclRma.iput = mcclRma_v15->iput;
    mcclRma.iputSignal = mcclRma_v15->iputSignal;
    mcclRma.iget = mcclRma_v15->iget;
    mcclRma.iflush = mcclRma_v15->iflush;
    mcclRma.test = mcclRma_v15->test;
    mcclRma.rmaProgress = mcclRma_v15->rmaProgress;
    mcclRma.queryLastError = mcclRma_v15->queryLastError;
    mcclRma.finalize = mcclRma_v15->finalize;
    return &mcclRma;
  }
  return nullptr;
}
