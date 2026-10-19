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
static mcclNet_v9_t* mcclNet_v9;
static mcclCollNet_v9_t* mcclCollNet_v9;

#define NET_INDEX 0
#define COLLNET_INDEX 1
#define INDEX_NUMS 2
static int refCount[INDEX_NUMS];

static mcclResult_t mcclNet_getProperties(int dev, mcclNetProperties_t* props) {
  mcclNetProperties_v9_t props_v9;
  MCCLCHECK(mcclNet_v9->getProperties(dev, &props_v9));
  props->name = props_v9.name;
  props->pciPath = props_v9.pciPath;
  props->guid = props_v9.guid;
  props->ptrSupport = props_v9.ptrSupport;
  props->regIsGlobal = props_v9.regIsGlobal;
  props->forceFlush = props_v9.forceFlush;
  props->speed = props_v9.speed;
  props->port = props_v9.port;
  props->latency = props_v9.latency;
  props->maxComms = props_v9.maxComms;
  props->maxRecvs = props_v9.maxRecvs;
  props->netDeviceType = props_v9.netDeviceType;
  props->netDeviceVersion = props_v9.netDeviceVersion;
  props->vProps.ndevs = props_v9.vProps.ndevs;
  for (int i = 0; i < props->vProps.ndevs; i++) {
    props->vProps.devs[i] = props_v9.vProps.devs[i];
  }
  props->maxP2pBytes = props_v9.maxP2pBytes;
  props->maxCollBytes = props_v9.maxCollBytes;
  props->maxMultiRequestSize = 1;
  return mcclSuccess;
}

static mcclResult_t mcclNet_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle,
    void* pHandle __attribute__((unused)),
    void** request) {
  return mcclNet_v9->isend(sendComm, data, size, tag, mhandle, request);
}

static mcclResult_t mcclNet_irecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
    void** pHandles __attribute__((unused)),
    void** request) {
  return mcclNet_v9->irecv(recvComm, n, data, sizes, tags, mhandles, request);
}

static mcclResult_t mcclNet_listen(void* ctx __attribute__((unused)),
    int dev, void* handle, void** listenComm) {
  return mcclNet_v9->listen(dev, handle, listenComm);
}

static mcclResult_t mcclNet_connect(void* ctx __attribute__((unused)),
    int dev,
    void* handle, void** sendComm, mcclNetDeviceHandle_t** sendDevComm) {
  return mcclNet_v9->connect(dev, handle, sendComm, sendDevComm);
}

static mcclResult_t mcclNet_makeVDevice(int* d, mcclNetVDeviceProps_t* props) {
  return mcclNet_v9->makeVDevice(d, (mcclNetVDeviceProps_v9_t*)props);
}

static mcclResult_t mcclNet_finalize(void* ctx __attribute__((unused))) {
  refCount[NET_INDEX]--;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_getProperties(int dev, mcclNetProperties_t* props) {
  mcclNetProperties_v9_t props_v9;
  MCCLCHECK(mcclCollNet_v9->getProperties(dev, &props_v9));
  props->name = props_v9.name;
  props->pciPath = props_v9.pciPath;
  props->guid = props_v9.guid;
  props->ptrSupport = props_v9.ptrSupport;
  props->regIsGlobal = props_v9.regIsGlobal;
  props->forceFlush = props_v9.forceFlush;
  props->speed = props_v9.speed;
  props->port = props_v9.port;
  props->latency = props_v9.latency;
  props->maxComms = props_v9.maxComms;
  props->maxRecvs = props_v9.maxRecvs;
  props->netDeviceType = props_v9.netDeviceType;
  props->netDeviceVersion = props_v9.netDeviceVersion;
  props->vProps.ndevs = props_v9.vProps.ndevs;
  for (int i = 0; i < props->vProps.ndevs; i++) {
    props->vProps.devs[i] = props_v9.vProps.devs[i];
  }
  props->maxP2pBytes = props_v9.maxP2pBytes;
  props->maxCollBytes = props_v9.maxCollBytes;
  props->maxMultiRequestSize = 1;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_listen(void* ctx __attribute__((unused)),
    int d, void* handle, void** listenComm) {
  return mcclCollNet_v9->listen(d, handle, listenComm);
}

static mcclResult_t mcclCollNet_iallgather(void* collComm, void* sendData, int nRecvParts, mcclNetSGE_t* recvParts,
                             size_t bytesPerRank, size_t windowOffset, size_t windowBytes,
                             void* sendMhandle, void** request) {
  return mcclCollNet_v9->iallgather(collComm, sendData, nRecvParts, (mcclNetSGE_v9_t*)recvParts, bytesPerRank,
                             windowOffset, windowBytes, sendMhandle, request);
}

static mcclResult_t mcclCollNet_ireducescatter(void* collComm, int nSendParts, mcclNetSGE_t* sendParts, void* recvData,
                                 size_t bytesPerRank, size_t windowOffset, size_t windowBytes,
                                 mcclDataType_t dataType, mcclRedOp_t redOp,
                                 void* recvMhandle, void** request) {
  return mcclCollNet_v9->ireducescatter(collComm, nSendParts, (mcclNetSGE_v9_t*)sendParts, recvData, bytesPerRank,
                                 windowOffset, windowBytes, dataType, redOp, recvMhandle, request);
}

static mcclResult_t mcclCollNet_makeVDevice(int* d, mcclNetVDeviceProps_t* props) {
  return mcclCollNet_v9->makeVDevice(d, (mcclNetVDeviceProps_v9_t *)props);
}

static mcclResult_t mcclCollNet_finalize(void* ctx __attribute__((unused))) {
  refCount[COLLNET_INDEX]--;
  return mcclSuccess;
}

static mcclResult_t mcclNet_init(void** ctx __attribute__((unused)),
    uint64_t commId __attribute__((unused)),
    mcclNetCommConfig_t* config __attribute__((unused)),
    mcclDebugLogger_t logfn, mcclProfilerCallback_t proffn) {
  // before mcclNet_v11 the net plugin was initialized only once. With mcclNet_v11 this is no longer the case.
  // The compat layer preserves the mcclNet_v9 behavior using a refCount to track the number of times the plugin
  // is initialized, and avoid initializing it multiple times.
  if (refCount[NET_INDEX]++) return mcclSuccess;
  MCCLCHECK(mcclNet_v9->init(logfn));
  mcclNet.devices = mcclNet_v9->devices;
  mcclNet.getProperties = mcclNet_getProperties;
  mcclNet.listen = mcclNet_listen;
  mcclNet.connect = mcclNet_connect;
  mcclNet.accept = mcclNet_v9->accept;
  mcclNet.regMr = mcclNet_v9->regMr;
  mcclNet.regMrDmaBuf = mcclNet_v9->regMrDmaBuf;
  mcclNet.deregMr = mcclNet_v9->deregMr;
  mcclNet.isend = mcclNet_isend;
  mcclNet.irecv = mcclNet_irecv;
  mcclNet.iflush = mcclNet_v9->iflush;
  mcclNet.test = mcclNet_v9->test;
  mcclNet.closeSend = mcclNet_v9->closeSend;
  mcclNet.closeRecv = mcclNet_v9->closeRecv;
  mcclNet.closeListen = mcclNet_v9->closeListen;
  mcclNet.getDeviceMr = mcclNet_v9->getDeviceMr;
  mcclNet.irecvConsumed = mcclNet_v9->irecvConsumed;
  mcclNet.makeVDevice = (mcclNet_v9->makeVDevice) ? mcclNet_makeVDevice : nullptr;
  mcclNet.finalize = mcclNet_finalize;
  mcclNet.setNetAttr = nullptr;
  return mcclSuccess;
}

mcclNet_t* getMcclNet_v9(void* lib) {
  mcclNet_v9 = (mcclNet_v9_t*)dlsym(lib, "mcclNetPlugin_v9");
  if (mcclNet_v9) {
    mcclNet.name = mcclNet_v9->name;
    mcclNet.init = mcclNet_init;
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded net plugin %s (v9)", mcclNet_v9->name);
    return &mcclNet;
  }
  return nullptr;
}

static mcclResult_t mcclCollNet_init(void** ctx __attribute__((unused)),
    uint64_t commId __attribute__((unused)),
    mcclDebugLogger_t logfn) {
  // before mcclCollNet_v11 the collnet plugin was initialized only once. With mcclCollNet_v11 this is no longer the case.
  // The compat layer preserves the mcclCollNet_v9 behavior using a refCount to track the number of times the plugin
  // is initialized, and avoid initializing it multiple times.
  if (refCount[COLLNET_INDEX]++) return mcclSuccess;
  MCCLCHECK(mcclCollNet_v9->init(logfn));
  mcclCollNet.devices = mcclCollNet_v9->devices;
  mcclCollNet.getProperties = mcclCollNet_getProperties;
  mcclCollNet.listen = mcclCollNet_listen;
  mcclCollNet.connect = mcclCollNet_v9->connect;
  mcclCollNet.reduceSupport = mcclCollNet_v9->reduceSupport;
  mcclCollNet.regMr = mcclCollNet_v9->regMr;
  mcclCollNet.regMrDmaBuf = mcclCollNet_v9->regMrDmaBuf;
  mcclCollNet.deregMr = mcclCollNet_v9->deregMr;
  mcclCollNet.iallreduce = mcclCollNet_v9->iallreduce;
  mcclCollNet.iallgather = mcclCollNet_iallgather;
  mcclCollNet.ireducescatter = mcclCollNet_ireducescatter;
  mcclCollNet.iflush = mcclCollNet_v9->iflush;
  mcclCollNet.test = mcclCollNet_v9->test;
  mcclCollNet.closeColl = mcclCollNet_v9->closeColl;
  mcclCollNet.closeListen = mcclCollNet_v9->closeListen;
  mcclCollNet.makeVDevice = (mcclCollNet_v9->makeVDevice) ? mcclCollNet_makeVDevice : nullptr;
  mcclCollNet.finalize = mcclCollNet_finalize;
  return mcclSuccess;
}

mcclCollNet_t* getMcclCollNet_v9(void* lib) {
  mcclCollNet_v9 = (mcclCollNet_v9_t*)dlsym(lib, "mcclCollNetPlugin_v9");
  if (mcclCollNet_v9) {
    mcclCollNet.name = mcclCollNet_v9->name;
    mcclCollNet.init = mcclCollNet_init;
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded collnet plugin %s (v9)", mcclCollNet_v9->name);
    return &mcclCollNet;
  }
  return nullptr;
}
