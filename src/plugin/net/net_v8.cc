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
static mcclNet_v8_t* mcclNet_v8;
static mcclCollNet_v8_t* mcclCollNet_v8;

#define NET_INDEX 0
#define COLLNET_INDEX 1
#define INDEX_NUMS 2
static int refCount[INDEX_NUMS];

static mcclResult_t mcclNet_getProperties(int dev, mcclNetProperties_t* props) {
  mcclNetProperties_v8_t p8;
  mcclResult_t ans = mcclNet_v8->getProperties(dev, &p8);
  if (ans != mcclSuccess) return ans;
  props->name = p8.name;
  props->pciPath = p8.pciPath;
  props->guid = p8.guid;
  props->ptrSupport = p8.ptrSupport;
  props->regIsGlobal = p8.regIsGlobal;
  props->forceFlush = 0;
  props->speed = p8.speed;
  props->port = p8.port;
  props->maxComms = p8.maxComms;
  props->maxRecvs = p8.maxRecvs;
  props->latency = p8.latency;
  props->netDeviceType = p8.netDeviceType;
  props->netDeviceVersion = p8.netDeviceVersion;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  props->maxP2pBytes = MAX_NET_SIZE;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  return mcclSuccess;
}

static mcclResult_t mcclNet_listen(void* ctx __attribute__((unused)),
    int dev, void* handle, void** listenComm) {
  return mcclNet_v8->listen(dev, handle, listenComm);
}

static mcclResult_t mcclNet_connect(void* ctx __attribute__((unused)),
    int dev,
    void* handle, void** sendComm, mcclNetDeviceHandle_t** sendDevComm) {
  return mcclNet_v8->connect(dev, handle, sendComm, sendDevComm);
}

static mcclResult_t mcclNet_isend(void* sendComm, void* data, size_t size, int tag, void* mhandle,
    void* pHandle __attribute__((unused)),
    void** request) {
  int sizeInt;
  if (size > MAX_NET_SIZE) return mcclInternalError;
  sizeInt = (int)size;
  mcclResult_t ans = mcclNet_v8->isend(sendComm, data, sizeInt, tag, mhandle, request);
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
  mcclResult_t ans = mcclNet_v8->irecv(recvComm, n, data, sizesInt, tags, mhandles, request);
  return ans;
}

static mcclResult_t mcclNet_finalize(void* ctx __attribute__((unused))) {
  refCount[NET_INDEX]--;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_getProperties(int dev, mcclNetProperties_t* props) {
  mcclNetProperties_v8_t p8;
  mcclResult_t ans = mcclCollNet_v8->getProperties(dev, &p8);
  if (ans != mcclSuccess) return ans;
  props->name = p8.name;
  props->pciPath = p8.pciPath;
  props->guid = p8.guid;
  props->ptrSupport = p8.ptrSupport;
  props->regIsGlobal = p8.regIsGlobal;
  props->forceFlush = 0;
  props->speed = p8.speed;
  props->port = p8.port;
  props->maxComms = p8.maxComms;
  props->maxRecvs = p8.maxRecvs;
  props->latency = p8.latency;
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
    int dev, void* handle, void** listenComm) {
  return mcclCollNet_v8->listen(dev, handle, listenComm);
}

static mcclResult_t mcclCollNet_iallreduce(void* collComm, void* sendData, void* recvData, size_t count,
      mcclDataType_t dataType, mcclRedOp_t redOp, void* sendMhandle, void* recvMhandle, void** request) {
  int countInt;
  if (count > MAX_NET_SIZE) return mcclInternalError;
  countInt = (int)count;
  mcclResult_t ans = mcclCollNet_v8->iallreduce(collComm, sendData, recvData, countInt, dataType, redOp,
                 sendMhandle, recvMhandle, request);
  return ans;
}

static mcclResult_t mcclCollNet_iallgather (void* collComm, void* sendData, int nRecvParts, mcclNetSGE_t* recvParts,
                           size_t bytesPerRank, size_t windowOffset, size_t windowBytes,
                           void* sendMhandle, void** request) {
  mcclNetSGE_v8_t recvPartsInt;
  if (nRecvParts > 1) return mcclInternalError;
  if (recvParts->size > MAX_COLLNET_SIZE) return mcclInternalError;
  recvPartsInt.mhandle = recvParts->mhandle;
  recvPartsInt.address = recvParts->address;
  recvPartsInt.size = (int)recvParts->size;
  mcclResult_t ans = mcclCollNet_v8->iallgather(collComm, sendData, nRecvParts, &recvPartsInt,
                  bytesPerRank, windowOffset, windowBytes,
                  sendMhandle, request);
  return ans;
}

static mcclResult_t mcclCollNet_ireducescatter(void* collComm, int nSendParts, mcclNetSGE_t* sendParts, void* recvData,
                               size_t bytesPerRank, size_t windowOffset, size_t windowBytes,
                               mcclDataType_t dataType, mcclRedOp_t redOp,
                               void* recvMhandle, void** request) {
  mcclNetSGE_v8_t sendPartsInt;
  if (nSendParts > 1) return mcclInternalError;
  if (sendParts->size > MAX_COLLNET_SIZE) return mcclInternalError;
  sendPartsInt.mhandle = sendParts->mhandle;
  sendPartsInt.address = sendParts->address;
  sendPartsInt.size = (int)sendParts->size;
  mcclResult_t ans = mcclCollNet_v8->ireducescatter(collComm, nSendParts, &sendPartsInt,
                  recvData, bytesPerRank, windowOffset, windowBytes,
                  dataType, redOp,
                  recvMhandle, request);
  return ans;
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
  // The compat layer preserves the mcclNet_v8 behavior using a refCount to track the number of times the plugin
  // is initialized, and avoid initializing it multiple times.
  if (refCount[NET_INDEX]++) return mcclSuccess;
  MCCLCHECK(mcclNet_v8->init(logfn));
  mcclNet.devices = mcclNet_v8->devices;
  mcclNet.getProperties = mcclNet_getProperties;
  mcclNet.listen = mcclNet_listen;
  mcclNet.connect = mcclNet_connect;
  mcclNet.accept =  mcclNet_v8->accept;
  mcclNet.regMr = mcclNet_v8->regMr;
  mcclNet.regMrDmaBuf = mcclNet_v8->regMrDmaBuf;
  mcclNet.deregMr = mcclNet_v8->deregMr;
  mcclNet.isend = mcclNet_isend;
  mcclNet.irecv = mcclNet_irecv;
  mcclNet.iflush = mcclNet_v8->iflush;
  mcclNet.test = mcclNet_v8->test;
  mcclNet.closeSend = mcclNet_v8->closeSend;
  mcclNet.closeRecv = mcclNet_v8->closeRecv;
  mcclNet.closeListen = mcclNet_v8->closeListen;
  mcclNet.getDeviceMr = mcclNet_v8->getDeviceMr;
  mcclNet.irecvConsumed = mcclNet_v8->irecvConsumed;
  mcclNet.makeVDevice   = NULL;
  mcclNet.finalize = mcclNet_finalize;
  mcclNet.setNetAttr = nullptr;
  return mcclSuccess;
}

mcclNet_t* getMcclNet_v8(void* lib) {
  mcclNet_v8 = (mcclNet_v8_t*)dlsym(lib, "mcclNetPlugin_v8");
  if (mcclNet_v8) {
    mcclNet.name = mcclNet_v8->name;
    mcclNet.init = mcclNet_init;
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded net plugin %s (v8)", mcclNet_v8->name);
    return &mcclNet;
  }
  return nullptr;
}

static mcclResult_t mcclCollNet_init(void** ctx __attribute__((unused)),
    uint64_t commId __attribute__((unused)),
    mcclDebugLogger_t logfn) {
  // before mcclCollNet_v11 the collnet plugin was initialized only once. With mcclCollNet_v11 this is no longer the case.
  // The compat layer preserves the mcclCollNet_v8 behavior using a refCount to track the number of times the plugin
  // is initialized, and avoid initializing it multiple times.
  if (refCount[COLLNET_INDEX]++) return mcclSuccess;
  MCCLCHECK(mcclCollNet_v8->init(logfn));
  mcclCollNet.devices = mcclCollNet_v8->devices;
  mcclCollNet.getProperties = mcclCollNet_getProperties;
  mcclCollNet.listen = mcclCollNet_listen;
  mcclCollNet.connect = mcclCollNet_v8->connect;
  mcclCollNet.reduceSupport = mcclCollNet_v8->reduceSupport;
  mcclCollNet.regMr = mcclCollNet_v8->regMr;
  mcclCollNet.regMrDmaBuf = mcclCollNet_v8->regMrDmaBuf;
  mcclCollNet.deregMr = mcclCollNet_v8->deregMr;
  mcclCollNet.iallreduce = mcclCollNet_iallreduce;
  mcclCollNet.iallgather = mcclCollNet_iallgather;
  mcclCollNet.ireducescatter = mcclCollNet_ireducescatter;
  mcclCollNet.iflush = mcclCollNet_v8->iflush;
  mcclCollNet.test = mcclCollNet_v8->test;
  mcclCollNet.closeColl = mcclCollNet_v8->closeColl;
  mcclCollNet.closeListen = mcclCollNet_v8->closeListen;
  mcclCollNet.makeVDevice = nullptr;
  mcclCollNet.finalize = mcclCollNet_finalize;
  return mcclSuccess;
}

mcclCollNet_t* getMcclCollNet_v8(void* lib) {
  mcclCollNet_v8 = (mcclCollNet_v8_t*)dlsym(lib, "mcclCollNetPlugin_v8");
  if (mcclCollNet_v8) {
    mcclCollNet.name = mcclCollNet_v8->name;
    mcclCollNet.init = mcclCollNet_init;
    INFO(MCCL_INIT|MCCL_NET, "NET/Plugin: Loaded collnet plugin %s (v8)", mcclCollNet_v8->name);
    return &mcclCollNet;
  }
  return nullptr;
}
