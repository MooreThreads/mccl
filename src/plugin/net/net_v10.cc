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
#include "checks.h"
#include <dlfcn.h>

static mcclNet_t mcclNet;
static mcclCollNet_t mcclCollNet;
static mcclNet_v10_t* mcclNet_v10;
static mcclCollNet_v10_t* mcclCollNet_v10;

#define NET_INDEX 0
#define COLLNET_INDEX 1
#define INDEX_NUMS 2
static int refCount[INDEX_NUMS];

static mcclResult_t mcclNet_getProperties(int dev, mcclNetProperties_t* props) {
  mcclNetProperties_v10_t props_v10;
  MCCLCHECK(mcclNet_v10->getProperties(dev, &props_v10));
  props->name = props_v10.name;
  props->pciPath = props_v10.pciPath;
  props->guid = props_v10.guid;
  props->ptrSupport = props_v10.ptrSupport;
  props->regIsGlobal = props_v10.regIsGlobal;
  props->forceFlush = props_v10.forceFlush;
  props->speed = props_v10.speed;
  props->port = props_v10.port;
  props->latency = props_v10.latency;
  props->maxComms = props_v10.maxComms;
  props->maxRecvs = props_v10.maxRecvs;
  props->netDeviceType = props_v10.netDeviceType;
  props->netDeviceVersion = props_v10.netDeviceVersion;
  props->vProps.ndevs = props_v10.vProps.ndevs;
  for (int i = 0; i < props->vProps.ndevs; i++) {
    props->vProps.devs[i] = props_v10.vProps.devs[i];
  }
  props->maxP2pBytes = props_v10.maxP2pBytes;
  props->maxCollBytes = props_v10.maxCollBytes;
  props->maxMultiRequestSize = 1;
  return mcclSuccess;
}

static mcclResult_t mcclNet_listen(void* ctx __attribute__((unused)),
    int dev, void* handle, void** listenComm) {
  return mcclNet_v10->listen(dev, handle, listenComm);
}

static mcclResult_t mcclNet_connect(void* ctx, int dev, void* handle, void** sendComm, mcclNetDeviceHandle_t** sendDevComm) {
  return mcclNet_v10->connect(dev, (mcclNetCommConfig_v10_t *)ctx, handle, sendComm, sendDevComm);
}

static mcclResult_t mcclNet_makeVDevice(int* d, mcclNetVDeviceProps_v11_t* props) {
  return mcclNet_v10->makeVDevice(d, (mcclNetVDeviceProps_v10_t *)props);
}

static mcclResult_t mcclNet_finalize(void* ctx) {
  refCount[NET_INDEX]--;
  free(ctx);
  return mcclSuccess;
}

static mcclResult_t mcclNet_init(void** ctx, uint64_t commId __attribute__((unused)),
    mcclNetCommConfig_t* config, mcclDebugLogger_t logfn, mcclProfilerCallback_t proffn) {
  // since mcclNet_v11, the mcclNetCommConfig_t has been moved from connect to init. Since the config is per comm,
  // this allows the config to be passed only once, instead of multiple times (once per connect). To preserve the
  // mcclNet_v10 behavior, in the compat layer, we store the config in the context pointer and pass it to the connect
  // function.
  mcclNetCommConfig_v10_t* config_v10 = nullptr;
  MCCLCHECK(mcclCalloc(&config_v10, 1));
  config_v10->trafficClass = config->trafficClass;
  *ctx = config_v10;
  // before mcclNet_v11 the net plugin was initialized only once. With mcclNet_v11 this is no longer the case.
  // The compat layer preserves the mcclNet_v10 behavior using a refCount to track the number of times the plugin
  // is initialized, and avoid initializing it multiple times.
  if (refCount[NET_INDEX]++) return mcclSuccess;
  MCCLCHECK(mcclNet_v10->init(logfn, proffn));
  mcclNet.devices = mcclNet_v10->devices;
  mcclNet.getProperties = mcclNet_getProperties;
  mcclNet.listen = mcclNet_listen;
  mcclNet.connect = mcclNet_connect;
  mcclNet.accept = mcclNet_v10->accept;
  mcclNet.regMr = mcclNet_v10->regMr;
  mcclNet.regMrDmaBuf = mcclNet_v10->regMrDmaBuf;
  mcclNet.deregMr = mcclNet_v10->deregMr;
  mcclNet.isend = mcclNet_v10->isend;
  mcclNet.irecv = mcclNet_v10->irecv;
  mcclNet.iflush = mcclNet_v10->iflush;
  mcclNet.test = mcclNet_v10->test;
  mcclNet.closeSend = mcclNet_v10->closeSend;
  mcclNet.closeRecv = mcclNet_v10->closeRecv;
  mcclNet.closeListen = mcclNet_v10->closeListen;
  mcclNet.getDeviceMr = mcclNet_v10->getDeviceMr;
  mcclNet.irecvConsumed = mcclNet_v10->irecvConsumed;
  mcclNet.makeVDevice = (mcclNet_v10->makeVDevice) ? mcclNet_makeVDevice : nullptr;
  mcclNet.finalize = mcclNet_finalize;
  mcclNet.setNetAttr = nullptr;
  return mcclSuccess;
}

mcclNet_t* getMcclNet_v10(void* lib) {
  mcclNet_v10 = (mcclNet_v10_t*)dlsym(lib, "mcclNetPlugin_v10");
  if (mcclNet_v10) {
    mcclNet.name = mcclNet_v10->name;
    mcclNet.init = mcclNet_init;
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded net plugin %s (v10)", mcclNet_v10->name);
    return &mcclNet;
  }
  return nullptr;
}

static mcclResult_t mcclCollNet_getProperties(int dev, mcclNetProperties_t* props) {
  mcclNetProperties_v10_t props_v10;
  MCCLCHECK(mcclCollNet_v10->getProperties(dev, &props_v10));
  props->name = props_v10.name;
  props->pciPath = props_v10.pciPath;
  props->guid = props_v10.guid;
  props->ptrSupport = props_v10.ptrSupport;
  props->regIsGlobal = props_v10.regIsGlobal;
  props->forceFlush = props_v10.forceFlush;
  props->speed = props_v10.speed;
  props->port = props_v10.port;
  props->latency = props_v10.latency;
  props->maxComms = props_v10.maxComms;
  props->maxRecvs = props_v10.maxRecvs;
  props->netDeviceType = props_v10.netDeviceType;
  props->netDeviceVersion = props_v10.netDeviceVersion;
  props->vProps.ndevs = props_v10.vProps.ndevs;
  for (int i = 0; i < props->vProps.ndevs; i++) {
    props->vProps.devs[i] = props_v10.vProps.devs[i];
  }
  props->maxP2pBytes = props_v10.maxP2pBytes;
  props->maxCollBytes = props_v10.maxCollBytes;
  props->maxMultiRequestSize = 1;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_listen(void* ctx __attribute__((unused)),
    int dev, void* handle , void** listenComm) {
  return mcclCollNet_v10->listen(dev, handle, listenComm);
}

static mcclResult_t mcclCollNet_iallgather(void* collComm, void* sendData, int nRecvParts, mcclNetSGE_t* recvParts,
                             size_t bytesPerRank, size_t windowOffset, size_t windowBytes,
                             void* sendMhandle, void** request) {
  return mcclCollNet_v10->iallgather(collComm, sendData, nRecvParts, (mcclNetSGE_v10_t*)recvParts, bytesPerRank,
                             windowOffset, windowBytes, sendMhandle, request);
}

static mcclResult_t mcclCollNet_ireducescatter(void* collComm, int nSendParts, mcclNetSGE_t* sendParts, void* recvData,
                                 size_t bytesPerRank, size_t windowOffset, size_t windowBytes,
                                 mcclDataType_t dataType, mcclRedOp_t redOp,
                                 void* recvMhandle, void** request) {
  return mcclCollNet_v10->ireducescatter(collComm, nSendParts, (mcclNetSGE_v10_t*)sendParts, recvData, bytesPerRank,
                                 windowOffset, windowBytes, dataType, redOp, recvMhandle, request);
}

static mcclResult_t mcclCollNet_makeVDevice(int* d, mcclNetVDeviceProps_t* props) {
  return mcclCollNet_v10->makeVDevice(d, (mcclNetVDeviceProps_v10_t *)props);
}

static mcclResult_t mcclCollNet_finalize(void* ctx __attribute__((unused))) {
  refCount[COLLNET_INDEX]--;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_init(void** ctx __attribute__((unused)),
    uint64_t commId __attribute__((unused)),
    mcclDebugLogger_t logfn) {
  // before mcclCollNet_v11 the collnet plugin was initialized only once. With mcclCollNet_v11 this is no longer the case.
  // The compat layer preserves the mcclCollNet_v10 behavior using a refCount to track the number of times the plugin
  // is initialized, and avoid initializing it multiple times.
  if (refCount[COLLNET_INDEX]++) return mcclSuccess;
  MCCLCHECK(mcclCollNet_v10->init(logfn));
  mcclCollNet.devices = mcclCollNet_v10->devices;
  mcclCollNet.getProperties = mcclCollNet_getProperties;
  mcclCollNet.listen = mcclCollNet_listen;
  mcclCollNet.connect = mcclCollNet_v10->connect;
  mcclCollNet.reduceSupport = mcclCollNet_v10->reduceSupport;
  mcclCollNet.regMr = mcclCollNet_v10->regMr;
  mcclCollNet.regMrDmaBuf = mcclCollNet_v10->regMrDmaBuf;
  mcclCollNet.deregMr = mcclCollNet_v10->deregMr;
  mcclCollNet.iallreduce = mcclCollNet_v10->iallreduce;
  mcclCollNet.iallgather = mcclCollNet_iallgather;
  mcclCollNet.ireducescatter = mcclCollNet_ireducescatter;
  mcclCollNet.iflush = mcclCollNet_v10->iflush;
  mcclCollNet.test = mcclCollNet_v10->test;
  mcclCollNet.closeColl = mcclCollNet_v10->closeColl;
  mcclCollNet.closeListen = mcclCollNet_v10->closeListen;
  mcclCollNet.makeVDevice = (mcclCollNet_v10->makeVDevice) ? mcclCollNet_makeVDevice : nullptr;
  mcclCollNet.finalize = mcclCollNet_finalize;
  return mcclSuccess;
}

mcclCollNet_t* getMcclCollNet_v10(void* lib) {
  mcclCollNet_v10 = (mcclCollNet_v10_t*)dlsym(lib, "mcclCollNetPlugin_v10");
  if (mcclCollNet_v10) {
    mcclCollNet.name = mcclCollNet_v10->name;
    mcclCollNet.init = mcclCollNet_init;
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded collnet plugin %s (v10)", mcclCollNet_v10->name);
    return &mcclCollNet;
  }
  return nullptr;
}
