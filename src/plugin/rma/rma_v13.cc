/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "rma/rma_v13.h"
#include "mccl_rma.h"
#include "checks.h"
#include <dlfcn.h>
#include <string.h>

static mcclRma_v13_t* mcclRma_v13;
static mcclRma_t mcclRma;

static mcclResult_t mcclRma_init(void** ctx, uint64_t commId, mcclDebugLogger_t logFunction) {
  MCCLCHECK(mcclRma_v13->init(ctx, commId, logFunction));

  // RMA plugin must report GIN proxy type
  mcclNetProperties_v12_t props;
  mcclResult_t result = mcclRma_v13->getProperties(0, &props);
  if (result != mcclSuccess) {
    mcclRma_v13->finalize(*ctx);
    *ctx = nullptr;
    return result;
  }
  if (props.netDeviceType != MCCL_NET_DEVICE_GIN_PROXY) {
    WARN("RMA v13 (%s) requires GIN PROXY type, got netDeviceType %d", mcclRma_v13->name, props.netDeviceType);
    mcclRma_v13->finalize(*ctx);
    *ctx = nullptr;
    return mcclInternalError;
  }
  return mcclSuccess;
}

static mcclResult_t mcclRma_createContext(void* collComm, mcclRmaConfig_v15_t* config, void** rmaCtx) {
  mcclNetDeviceHandle_v11_t* devHandle;
  mcclGinConfig_v13_t config_v13;
  memset(&config_v13, 0, sizeof(config_v13));
  config_v13.nContexts = config->nContexts;
  config_v13.trafficClass = config->trafficClass;
  // ignore config.rankStride
  MCCLCHECK(mcclRma_v13->createContext(collComm, &config_v13, rmaCtx, &devHandle));
  return mcclSuccess;
}

static mcclResult_t mcclRma_regMrSym(void* collComm, void* data, size_t size, int type, uint64_t mrFlags,
                                     void** mhandle) {
  void* unusedGinHandle;
  MCCLCHECK(mcclRma_v13->regMrSym(collComm, data, size, type, mrFlags, mhandle, &unusedGinHandle));
  return mcclSuccess;
}

static mcclResult_t mcclRma_regMrSymDmaBuf(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd,
                                           uint64_t mrFlags, void** mhandle) {
  void* unusedGinHandle;
  MCCLCHECK(mcclRma_v13->regMrSymDmaBuf(collComm, data, size, type, offset, fd, mrFlags, mhandle, &unusedGinHandle));
  return mcclSuccess;
}

static mcclResult_t mcclRma_getRmaProperties(void* collComm, mcclRmaProperties_t* rmaProps) {
  (void)collComm;
  rmaProps->flushesAllPutsOnAnySignal = false;
  return mcclSuccess;
}

// Drop isStrongSignal. All signals in v13 are strong signals.
static mcclResult_t mcclRma_iputSignal(void* rmaCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                       uint64_t dstOff, void* dstMhandle, uint32_t rank, uint64_t signalOff,
                                       void* signalMhandle, uint64_t signalValue, uint32_t signalOp,
                                       bool isStrongSignal, uint32_t optFlags, void** request) {
  (void)isStrongSignal;
  (void)optFlags;
  return mcclRma_v13->iputSignal(rmaCtx, context, srcOff, srcMhandle, size, dstOff, dstMhandle, rank, signalOff,
                                 signalMhandle, signalValue, signalOp, request);
}

static mcclResult_t mcclRma_iput(void* rmaCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                 uint64_t dstOff, void* dstMhandle, uint32_t rank, uint32_t optFlags, void** request) {
  (void)optFlags;
  return mcclRma_v13->iput(rmaCtx, context, srcOff, srcMhandle, size, dstOff, dstMhandle, rank, request);
}

static mcclResult_t mcclRma_iget(void* rmaCtx, int context, uint64_t remoteOff, void* remoteMhandle, size_t size,
                                 uint64_t localOff, void* localMhandle, uint32_t rank, uint32_t optFlags,
                                 void** request) {
  (void)optFlags;
  return mcclRma_v13->iget(rmaCtx, context, remoteOff, remoteMhandle, size, localOff, localMhandle, rank, request);
}

mcclRma_t* getMcclRma_v13(void* lib) {
  mcclRma_v13 = (mcclRma_v13_t*)dlsym(lib, "mcclRmaPlugin_v13");
  // Also try the GIN symbol, as the two should have an equal signature.
  if (!mcclRma_v13) {
    mcclRma_v13 = (mcclRma_v13_t*)dlsym(lib, "mcclGinPlugin_v13");
  }
  if (mcclRma_v13) {
    INFO(MCCL_INIT | MCCL_NET, "RMA/Plugin: Loaded rma plugin %s (v13)", mcclRma_v13->name);
    mcclRma.name = mcclRma_v13->name;
    mcclRma.init = mcclRma_init;
    mcclRma.devices = mcclRma_v13->devices;
    mcclRma.getRmaProperties = mcclRma_getRmaProperties;
    mcclRma.getProperties = mcclRma_v13->getProperties;
    mcclRma.listen = mcclRma_v13->listen;
    mcclRma.connect = mcclRma_v13->connect;
    mcclRma.createContext = mcclRma_createContext;
    mcclRma.regMrSym = mcclRma_regMrSym;
    mcclRma.regMrSymDmaBuf = mcclRma_regMrSymDmaBuf;
    mcclRma.deregMrSym = mcclRma_v13->deregMrSym;
    mcclRma.destroyContext = mcclRma_v13->destroyContext;
    mcclRma.closeColl = mcclRma_v13->closeColl;
    mcclRma.closeListen = mcclRma_v13->closeListen;
    mcclRma.iput = mcclRma_iput;
    mcclRma.iputSignal = mcclRma_iputSignal;
    mcclRma.iget = mcclRma_iget;
    mcclRma.iflush = mcclRma_v13->iflush;
    mcclRma.test = mcclRma_v13->test;
    mcclRma.rmaProgress = mcclRma_v13->ginProgress;
    mcclRma.queryLastError = mcclRma_v13->queryLastError;
    mcclRma.finalize = mcclRma_v13->finalize;
    return &mcclRma;
  }
  return nullptr;
}
