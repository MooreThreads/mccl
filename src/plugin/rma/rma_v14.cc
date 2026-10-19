/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "mccl_rma.h"
#include "checks.h"
#include <dlfcn.h>

static mcclRma_v14_t* mcclRma_v14;
static mcclRma_t mcclRma;

static mcclResult_t mcclRma_v14_getRmaProperties(void* collComm, mcclRmaProperties_t* rmaProps) {
  (void)collComm;
  rmaProps->flushesAllPutsOnAnySignal = false;
  return mcclSuccess;
}

static mcclResult_t mcclRma_v14_iput(void* rmaCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                     uint64_t dstOff, void* dstMhandle, uint32_t rank, uint32_t optFlags,
                                     void** request) {
  (void)optFlags;
  return mcclRma_v14->iput(rmaCtx, context, srcOff, srcMhandle, size, dstOff, dstMhandle, rank, request);
}

// Drop optFlags (v14 has no aggregate hint); isStrongSignal is passed through.
static mcclResult_t mcclRma_v14_iputSignal(void* rmaCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                           uint64_t dstOff, void* dstMhandle, uint32_t rank, uint64_t signalOff,
                                           void* signalMhandle, uint64_t signalValue, uint32_t signalOp,
                                           bool isStrongSignal, uint32_t optFlags, void** request) {
  (void)optFlags;
  return mcclRma_v14->iputSignal(rmaCtx, context, srcOff, srcMhandle, size, dstOff, dstMhandle, rank, signalOff,
                                 signalMhandle, signalValue, signalOp, isStrongSignal, request);
}

static mcclResult_t mcclRma_v14_iget(void* rmaCtx, int context, uint64_t remoteOff, void* remoteMhandle, size_t size,
                                     uint64_t localOff, void* localMhandle, uint32_t rank, uint32_t optFlags,
                                     void** request) {
  (void)optFlags;
  return mcclRma_v14->iget(rmaCtx, context, remoteOff, remoteMhandle, size, localOff, localMhandle, rank, request);
}

mcclRma_t* getMcclRma_v14(void* lib) {
  mcclRma_v14 = (mcclRma_v14_t*)dlsym(lib, "mcclRmaPlugin_v14");
  if (mcclRma_v14) {
    INFO(MCCL_INIT | MCCL_NET, "RMA/Plugin: Loaded rma plugin %s (v14)", mcclRma_v14->name);
    mcclRma.name = mcclRma_v14->name;
    mcclRma.init = mcclRma_v14->init;
    mcclRma.devices = mcclRma_v14->devices;
    mcclRma.getRmaProperties = mcclRma_v14_getRmaProperties;
    mcclRma.getProperties = mcclRma_v14->getProperties;
    mcclRma.listen = mcclRma_v14->listen;
    mcclRma.connect = mcclRma_v14->connect;
    mcclRma.createContext = mcclRma_v14->createContext;
    mcclRma.regMrSym = mcclRma_v14->regMrSym;
    mcclRma.regMrSymDmaBuf = mcclRma_v14->regMrSymDmaBuf;
    mcclRma.deregMrSym = mcclRma_v14->deregMrSym;
    mcclRma.destroyContext = mcclRma_v14->destroyContext;
    mcclRma.closeColl = mcclRma_v14->closeColl;
    mcclRma.closeListen = mcclRma_v14->closeListen;
    mcclRma.iput = mcclRma_v14_iput;
    mcclRma.iputSignal = mcclRma_v14_iputSignal;
    mcclRma.iget = mcclRma_v14_iget;
    mcclRma.iflush = mcclRma_v14->iflush;
    mcclRma.test = mcclRma_v14->test;
    mcclRma.rmaProgress = mcclRma_v14->rmaProgress;
    mcclRma.queryLastError = mcclRma_v14->queryLastError;
    mcclRma.finalize = mcclRma_v14->finalize;
    return &mcclRma;
  }
  return nullptr;
}
