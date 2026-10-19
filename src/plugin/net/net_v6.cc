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
static mcclNet_v6_t* mcclNet_v6;
static mcclCollNet_v6_t* mcclCollNet_v6;

#define NET_INDEX 0
#define COLLNET_INDEX 1
#define INDEX_NUMS 2
static int refCount[INDEX_NUMS];

static mcclResult_t mcclNet_getProperties(int dev, mcclNetProperties_t* props) {
  mcclNetProperties_v6_t p6;
  mcclResult_t ans = mcclNet_v6->getProperties(dev, &p6);
  if (ans != mcclSuccess) return ans;
  props->name = p6.name;
  props->pciPath = p6.pciPath;
  props->guid = p6.guid;
  props->ptrSupport = p6.ptrSupport;
  props->regIsGlobal = 0;
  props->forceFlush = 0;
  props->speed = p6.speed;
  props->port = p6.port;
  props->maxComms = p6.maxComms;
  props->maxRecvs = p6.maxRecvs;
  props->latency = p6.latency;
  props->netDeviceType = MCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = MCCL_NET_DEVICE_INVALID_VERSION;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  props->maxP2pBytes = MAX_NET_SIZE;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  return mcclSuccess;
}

static mcclResult_t mcclNet_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1UL<<31) return mcclInternalError;
  return mcclNet_v6->regMr(comm, data, (int) size, type, mhandle);
}

static mcclResult_t mcclNet_listen(void* ctx __attribute__((unused)),
    int d, void* handle, void** listenComm) {
  return mcclNet_v6->listen(d, handle, listenComm);
}

static mcclResult_t mcclNet_connect(void* ctx __attribute__((unused)),
    int dev,
    void* handle, void** sendComm, mcclNetDeviceHandle_t** /*sendDevComm*/) {
  return mcclNet_v6->connect(dev, handle, sendComm);
}

static mcclResult_t mcclNet_accept(void* listenComm, void** recvComm, mcclNetDeviceHandle_t** /*recvDevComm*/) {
  return mcclNet_v6->accept(listenComm, recvComm);
}

static mcclResult_t mcclNet_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle,
    void* pHandle __attribute__((unused)),
    void** request) {
  int sizeInt;
  if (size > MAX_NET_SIZE) return mcclInternalError;
  sizeInt = (int)size;
  mcclResult_t ans = mcclNet_v6->isend(sendComm, data, sizeInt, tag, mhandle, request);
  return ans;
}

static mcclResult_t mcclNet_irecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
    void** pHandles __attribute__((unused)),
    void** request) {
  int sizesInt[MCCL_PROXY_MAX_SUBS];
  //reset to nullptr if optional receive completion is set
  if (*request == (void *)MCCL_NET_OPTIONAL_RECV_COMPLETION) *request = nullptr;
  for (int i=0; i<n; i++) {
    if (sizes[i] > MAX_NET_SIZE) return mcclInternalError;
    sizesInt[i] = (int) sizes[i];
  }
  mcclResult_t ans = mcclNet_v6->irecv(recvComm, n, data, sizesInt, tags, mhandles, request);
  return ans;
}

static mcclResult_t mcclNet_finalize(void* ctx __attribute__((unused))) {
  refCount[NET_INDEX]--;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_getProperties(int dev, mcclNetProperties_t* props) {
  mcclNetProperties_v6_t p6;
  mcclResult_t ans = mcclCollNet_v6->getProperties(dev, &p6);
  if (ans != mcclSuccess) return ans;
  props->name = p6.name;
  props->pciPath = p6.pciPath;
  props->guid = p6.guid;
  props->ptrSupport = p6.ptrSupport;
  props->regIsGlobal = 0;
  props->forceFlush = 0;
  props->speed = p6.speed;
  props->port = p6.port;
  props->maxComms = p6.maxComms;
  props->maxRecvs = p6.maxRecvs;
  props->latency = p6.latency;
  props->netDeviceType    = MCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = MCCL_NET_DEVICE_INVALID_VERSION;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  props->maxP2pBytes = MAX_NET_SIZE;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_listen(void* ctx __attribute__((unused)),
    int d, void* handle, void** listenComm) {
  return mcclCollNet_v6->listen(d, handle, listenComm);
}

static mcclResult_t mcclCollNet_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1UL<<31) return mcclInternalError;
  return mcclCollNet_v6->regMr(comm, data, (int) size, type, mhandle);
}

static mcclResult_t mcclCollNet_iallreduce(void* collComm, void* sendData, void* recvData, size_t count,
     mcclDataType_t dataType, mcclRedOp_t redOp, void* sendMhandle, void* recvMhandle, void** request) {
  int countInt;
  if (count > MAX_NET_SIZE) return mcclInternalError;
  countInt = (int)count;
  mcclResult_t ans = mcclCollNet_v6->iallreduce(collComm, sendData, recvData, countInt, dataType, redOp,
                 sendMhandle, recvMhandle, request);
  return ans;
}

static mcclResult_t mcclCollNet_finalize(void* ctx __attribute__((unused))) {
  refCount[COLLNET_INDEX]--;
  return mcclSuccess;
}

static mcclResult_t mcclNet_init(void** ctx __attribute__((unused)),
    uint64_t commId __attribute__((unused)),
    mcclNetCommConfig_t* config __attribute__((unused)),
    mcclDebugLogger_t logfn,
    mcclProfilerCallback_t proffn __attribute__((unused))) {
  // before mcclNet_v11 the net plugin was initialized only once. With mcclNet_v11 this is no longer the case.
  // The compat layer preserves the mcclNet_v6 behavior using a refCount to track the number of times the plugin
  // is initialized, and avoid initializing it multiple times.
  if (refCount[NET_INDEX]++) return mcclSuccess;
  MCCLCHECK(mcclNet_v6->init(logfn));
  mcclNet.devices = mcclNet_v6->devices;
  mcclNet.getProperties = mcclNet_getProperties;
  mcclNet.listen = mcclNet_listen;
  mcclNet.connect = mcclNet_connect;
  mcclNet.accept =  mcclNet_accept;
  mcclNet.regMr = mcclNet_regMr;
  mcclNet.regMrDmaBuf = mcclNet_v6->regMrDmaBuf;
  mcclNet.deregMr = mcclNet_v6->deregMr;
  mcclNet.isend = mcclNet_isend;
  mcclNet.irecv = mcclNet_irecv;
  mcclNet.iflush = mcclNet_v6->iflush;
  mcclNet.test = mcclNet_v6->test;
  mcclNet.closeSend = mcclNet_v6->closeSend;
  mcclNet.closeRecv = mcclNet_v6->closeRecv;
  mcclNet.closeListen = mcclNet_v6->closeListen;
  mcclNet.getDeviceMr = NULL;
  mcclNet.irecvConsumed = NULL;
  mcclNet.makeVDevice  = NULL;
  mcclNet.finalize = mcclNet_finalize;
  mcclNet.setNetAttr = nullptr;
  return mcclSuccess;
}

mcclNet_t* getMcclNet_v6(void* lib) {
  mcclNet_v6 = (mcclNet_v6_t*)dlsym(lib, "mcclNetPlugin_v6");
  if (mcclNet_v6) {
    mcclNet.name = mcclNet_v6->name;
    mcclNet.init = mcclNet_init;
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded net plugin %s (v6)", mcclNet_v6->name);
    return &mcclNet;
  }
  return nullptr;
}

static mcclResult_t mcclCollNet_init(void** ctx __attribute__((unused)),
    uint64_t commId __attribute__((unused)),
    mcclDebugLogger_t logfn) {
  // before mcclCollNet_v11 the collnet plugin was initialized only once. With mcclCollNet_v11 this is no longer the case.
  // The compat layer preserves the mcclCollNet_v6 behavior using a refCount to track the number of times the plugin
  // is initialized, and avoid initializing it multiple times.
  if (refCount[COLLNET_INDEX]++) return mcclSuccess;
  MCCLCHECK(mcclCollNet_v6->init(logfn));
  mcclCollNet.devices = mcclCollNet_v6->devices;
  mcclCollNet.getProperties = mcclCollNet_getProperties;
  mcclCollNet.listen = mcclCollNet_listen;
  mcclCollNet.connect = mcclCollNet_v6->connect;
  mcclCollNet.reduceSupport = mcclCollNet_v6->reduceSupport;
  mcclCollNet.regMr = mcclCollNet_regMr;
  mcclCollNet.regMrDmaBuf = mcclCollNet_v6->regMrDmaBuf;
  mcclCollNet.deregMr = mcclCollNet_v6->deregMr;
  mcclCollNet.iallreduce = mcclCollNet_iallreduce;
  mcclCollNet.iallgather = nullptr;
  mcclCollNet.ireducescatter = nullptr;
  mcclCollNet.iflush = mcclCollNet_v6->iflush;
  mcclCollNet.test = mcclCollNet_v6->test;
  mcclCollNet.closeColl = mcclCollNet_v6->closeColl;
  mcclCollNet.closeListen = mcclCollNet_v6->closeListen;
  mcclCollNet.makeVDevice  = NULL;
  mcclCollNet.finalize = mcclCollNet_finalize;
  return mcclSuccess;
}

mcclCollNet_t* getMcclCollNet_v6(void* lib) {
  mcclCollNet_v6 = (mcclCollNet_v6_t*)dlsym(lib, "mcclCollNetPlugin_v6");
  if (mcclCollNet_v6) {
    mcclCollNet.name = mcclCollNet_v6->name;
    mcclCollNet.init = mcclCollNet_init;
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded collnet plugin %s (v6)", mcclCollNet_v6->name);
    return &mcclCollNet;
  }
  return nullptr;
}
