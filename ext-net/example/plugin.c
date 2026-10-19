/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "net.h"

#define __hidden __attribute__ ((visibility("hidden")))
#define MCCL_PLUGIN_MAX_RECVS 1

int max_requests = MCCL_NET_MAX_REQUESTS;

__hidden mcclResult_t pluginInit(void** ctx, uint64_t commId, mcclNetCommConfig_t* config, mcclDebugLogger_t logFunction, mcclProfilerCallback_t profFunction) { return mcclSuccess; }
__hidden mcclResult_t pluginDevices(int* ndev) { *ndev = 0; return mcclSuccess; }
__hidden mcclResult_t pluginPciPath(int dev, char** path) { return mcclInternalError; }
__hidden mcclResult_t pluginPtrSupport(int dev, int* supportedTypes) { return mcclInternalError; }
__hidden mcclResult_t pluginGetProperties(int dev, mcclNetProperties_t* props) {
  // Below are default values, if unsure don't change.

  props->name = "Example";
  // Fill for proper topology detection, e.g. /sys/devices/pci0000:00/0000:00:10.0/0000:0b:00.0
  props->pciPath = NULL;
  // Only used to detect NICs with multiple PCI attachments.
  props->guid = 0;
  // Add MCCL_PTR_MUSA if GPU Direct RDMA is supported and regMr can take MUSA pointers.
  props->ptrSupport = MCCL_PTR_HOST;
  // If you regMr has a fast registration cache, set to 1. If set to 0, user buffer registration may be disabled.
  props->regIsGlobal = 0;
  // Force flush after receive. Needed if the control path and data path use a different path to the GPU
  props->forceFlush = 0;
  // Speed in *Mbps*. 100000 means 100G
  props->speed = 100000;
  // Port number, used in conjunction with guid
  props->port = 0;
  // Custom latency (used to help tuning if latency is high. If set to 0, use default MCCL values.
  props->latency = 0;
  // Maximum number of comm objects we can create.
  props->maxComms = 1024*1024;
  // Maximum number of receive operations taken by irecv().
  props->maxRecvs = MCCL_PLUGIN_MAX_RECVS;
  // Coupling with MCCL network device-side code.
  props->netDeviceType = MCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = MCCL_NET_DEVICE_INVALID_VERSION;
  // Used to tell MCCL core whether this is a virtual device fusing multiple physical devices.
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  // maximum transfer sizes the plugin can handle
  props->maxP2pBytes = MCCL_MAX_NET_SIZE_BYTES;
  props->maxCollBytes = MCCL_MAX_NET_SIZE_BYTES;
  return mcclSuccess;
}

__hidden mcclResult_t pluginListen(void* ctx, int dev, void* handle, void** listenComm) { return mcclInternalError; }
__hidden mcclResult_t pluginConnect(void* ctx, int dev, void* handle, void** sendComm, mcclNetDeviceHandle_t** sendDevComm) { return mcclInternalError; }
__hidden mcclResult_t pluginAccept(void* listenComm, void** recvComm, mcclNetDeviceHandle_t** recvDevComm) { return mcclInternalError; }
__hidden mcclResult_t pluginRegMr(void* collComm, void* data, size_t size, int type, void** mhandle) { return mcclInternalError; }
__hidden mcclResult_t pluginRegMrDmaBuf(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle) { return mcclInternalError; }
__hidden mcclResult_t pluginDeregMr(void* collComm, void* mhandle) { return mcclInternalError;}
__hidden mcclResult_t pluginIsend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request) { return mcclInternalError; }
__hidden mcclResult_t pluginIrecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** phandles, void** request) { return mcclInternalError; }
__hidden mcclResult_t pluginIflush(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request) { return mcclInternalError; }
__hidden mcclResult_t pluginTest(void* request, int* done, int* size) { return mcclInternalError; }
__hidden mcclResult_t pluginCloseSend(void* sendComm) { return mcclInternalError; }
__hidden mcclResult_t pluginCloseRecv(void* recvComm) { return mcclInternalError; }
__hidden mcclResult_t pluginCloseListen(void* listenComm) { return mcclInternalError; }
__hidden mcclResult_t pluginIrecvConsumed(void* recvComm, int n, void* request) { return mcclInternalError; }
__hidden mcclResult_t pluginGetDeviceMr(void* comm, void* mhandle, void** dptr_mhandle) { return mcclInternalError; }
__hidden mcclResult_t pluginMakeVDevice(int* d, mcclNetVDeviceProps_t* props) { return mcclInternalError; }
__hidden mcclResult_t pluginFinalize(void* ctx) { return mcclSuccess; }

#define PLUGIN_NAME "Plugin"

const mcclNet_v11_t mcclNetPlugin_v11 = {
  .name = PLUGIN_NAME,
  .init = pluginInit,
  .devices = pluginDevices,
  .getProperties = pluginGetProperties,
  .listen = pluginListen,
  .connect = pluginConnect,
  .accept = pluginAccept,
  .regMr = pluginRegMr,
  .regMrDmaBuf = pluginRegMrDmaBuf,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend,
  .irecv = pluginIrecv,
  .iflush = pluginIflush,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen,
  .getDeviceMr = pluginGetDeviceMr,
  .irecvConsumed = pluginIrecvConsumed,
  .makeVDevice   = pluginMakeVDevice,
  .finalize = pluginFinalize,
};

__hidden mcclResult_t pluginInit_v10(mcclDebugLogger_t logFunction, mcclProfilerCallback_t profFunction) { return mcclSuccess; }
__hidden mcclResult_t pluginGetProperties_v10(int dev, mcclNetProperties_v10_t* props) {
  // Below are default values, if unsure don't change.

  props->name = "Example";
  // Fill for proper topology detection, e.g. /sys/devices/pci0000:00/0000:00:10.0/0000:0b:00.0
  props->pciPath = NULL;
  // Only used to detect NICs with multiple PCI attachments.
  props->guid = 0;
  // Add MCCL_PTR_MUSA if GPU Direct RDMA is supported and regMr can take MUSA pointers.
  props->ptrSupport = MCCL_PTR_HOST;
  // If you regMr has a fast registration cache, set to 1. If set to 0, user buffer registration may be disabled.
  props->regIsGlobal = 0;
  // Force flush after receive. Needed if the control path and data path use a different path to the GPU
  props->forceFlush = 0;
  // Speed in *Mbps*. 100000 means 100G
  props->speed = 100000;
  // Port number, used in conjunction with guid
  props->port = 0;
  // Custom latency (used to help tuning if latency is high. If set to 0, use default MCCL values.
  props->latency = 0;
  // Maximum number of comm objects we can create.
  props->maxComms = 1024*1024;
  // Maximum number of receive operations taken by irecv().
  props->maxRecvs = MCCL_PLUGIN_MAX_RECVS;
  // Coupling with MCCL network device-side code.
  props->netDeviceType = MCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = MCCL_NET_DEVICE_INVALID_VERSION;
  // Used to tell MCCL core whether this is a virtual device fusing multiple physical devices.
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  // maximum transfer sizes the plugin can handle
  props->maxP2pBytes = MCCL_MAX_NET_SIZE_BYTES;
  props->maxCollBytes = MCCL_MAX_NET_SIZE_BYTES;
  return mcclSuccess;
}

__hidden mcclResult_t pluginListen_v10(int d, void* handle, void** listenComm) { return mcclInternalError; }
__hidden mcclResult_t pluginConnect_v10(int dev, mcclNetCommConfig_v10_t* config, void* handle, void** sendComm, mcclNetDeviceHandle_v10_t** sendDevComm) { return mcclInternalError; }
__hidden mcclResult_t pluginMakeVDevice_v10(int* d, mcclNetVDeviceProps_v10_t* props) { return mcclInternalError; }

const mcclNet_v10_t mcclNetPlugin_v10 = {
  .name = PLUGIN_NAME,
  .init = pluginInit_v10,
  .devices = pluginDevices,
  .getProperties = pluginGetProperties_v10,
  .listen = pluginListen_v10,
  .connect = pluginConnect_v10,
  .accept = pluginAccept,
  .regMr = pluginRegMr,
  .regMrDmaBuf = pluginRegMrDmaBuf,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend,
  .irecv = pluginIrecv,
  .iflush = pluginIflush,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen,
  .getDeviceMr = pluginGetDeviceMr,
  .irecvConsumed = pluginIrecvConsumed,
  .makeVDevice   = pluginMakeVDevice_v10,
};


__hidden mcclResult_t pluginInit_v9(mcclDebugLogger_t logFunction) {
  return pluginInit_v10(logFunction, NULL);
}

__hidden mcclResult_t pluginGetProperties_v9(int dev, mcclNetProperties_v9_t* props) {
  return pluginGetProperties_v10(dev, (mcclNetProperties_v10_t*)props);
}

__hidden mcclResult_t pluginConnect_v9(int dev, void* handle, void** sendComm, mcclNetDeviceHandle_t** sendDevComm){
  return pluginConnect_v10(dev, NULL, handle, sendComm, sendDevComm);
}

__hidden mcclResult_t pluginIsend_v9(void* sendComm, void* data, size_t size, int tag, void* mhandle, void** request) {
  return pluginIsend(sendComm, data, size, tag, mhandle, NULL, request);
}

__hidden mcclResult_t pluginIrecv_v9(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** request) {
  return pluginIrecv(recvComm, n, data, sizes, tags, mhandles, NULL, request);
}

__hidden mcclResult_t pluginMakeVDevice_v9(int* d, mcclNetVDeviceProps_v9_t* props) { return mcclInternalError; }

const mcclNet_v9_t mcclNetPlugin_v9 = {
  .name = PLUGIN_NAME,
  .init = pluginInit_v9,
  .devices = pluginDevices,
  .getProperties = pluginGetProperties_v9,
  .listen = pluginListen_v10,
  .connect = pluginConnect_v9,
  .accept = pluginAccept,
  .regMr = pluginRegMr,
  .regMrDmaBuf = pluginRegMrDmaBuf,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend_v9,
  .irecv = pluginIrecv_v9,
  .iflush = pluginIflush,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen,
  .getDeviceMr = pluginGetDeviceMr,
  .irecvConsumed = pluginIrecvConsumed,
  .makeVDevice   = pluginMakeVDevice_v9,
};

__hidden mcclResult_t pluginGetProperties_v8(int dev, mcclNetProperties_v8_t* props_v8) {
  mcclNetProperties_t props;
  mcclResult_t ret = pluginGetProperties(dev, &props);
  if (ret != mcclSuccess) return ret;
  props_v8->name = props.name;
  props_v8->pciPath = props.pciPath;
  props_v8->guid = props.guid;
  props_v8->ptrSupport = props.ptrSupport;
  props_v8->regIsGlobal = props.regIsGlobal;
  props_v8->speed = props.speed;
  props_v8->latency = props.latency;
  props_v8->port = props.port;
  props_v8->maxComms = props.maxComms;
  props_v8->maxRecvs = props.maxRecvs;
  props_v8->netDeviceType = props.netDeviceType;
  props_v8->netDeviceVersion = props.netDeviceVersion;
  return mcclSuccess;
}

__hidden mcclResult_t pluginIsend_v8(void* sendComm, void* data, int size, int tag, void* mhandle, void** request) {
  return pluginIsend(sendComm, data, (int)size, tag, mhandle, NULL, request);
}

__hidden mcclResult_t pluginIrecv_v8(void* recvComm, int n, void** data, int* sizes, int* tags, void** mhandles, void** request) {
  size_t sizesOut[MCCL_PLUGIN_MAX_RECVS];
  for (int i=0; i<n; i++) sizesOut[i] = sizes[i];
  return pluginIrecv(recvComm, 1, data, sizesOut, tags, mhandles, NULL, request);
}

const mcclNet_v8_t mcclNetPlugin_v8 = {
  .name = PLUGIN_NAME,
  .init = pluginInit_v9,
  .devices = pluginDevices,
  .getProperties = pluginGetProperties_v8,
  .listen = pluginListen_v10,
  .connect = pluginConnect_v9,
  .accept = pluginAccept,
  .regMr = pluginRegMr,
  .regMrDmaBuf = pluginRegMrDmaBuf,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend_v8,
  .irecv = pluginIrecv_v8,
  .iflush = pluginIflush,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen,
  .getDeviceMr = pluginGetDeviceMr,
  .irecvConsumed = pluginIrecvConsumed,
 };

__hidden mcclResult_t pluginGetProperties_v7(int dev, mcclNetProperties_v7_t* props_v7) {
  mcclNetProperties_t props;
  mcclResult_t ret = pluginGetProperties(dev, &props);
  if (ret != mcclSuccess) return ret;
  props_v7->name = props.name;
  props_v7->pciPath = props.pciPath;
  props_v7->guid = props.guid;
  props_v7->ptrSupport = props.ptrSupport;
  props_v7->speed = props.speed;
  props_v7->latency = props.latency;
  props_v7->port = props.port;
  props_v7->maxComms = props.maxComms;
  props_v7->maxRecvs = props.maxRecvs;
  props_v7->netDeviceType = props.netDeviceType;
  props_v7->netDeviceVersion = props.netDeviceVersion;
  return mcclSuccess;
}

__hidden mcclResult_t pluginRegMr_v7(void* collComm, void* data, int size, int type, void** mhandle) {
  return pluginRegMr(collComm, data, size, type, mhandle);
}

const mcclNet_v7_t mcclNetPlugin_v7 = {
  .name = PLUGIN_NAME,
  .init = pluginInit_v9,
  .devices = pluginDevices,
  .getProperties = pluginGetProperties_v7,
  .listen = pluginListen_v10,
  .connect = pluginConnect_v9,
  .accept = pluginAccept,
  .regMr = pluginRegMr_v7,
  .regMrDmaBuf = pluginRegMrDmaBuf,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend_v8,
  .irecv = pluginIrecv_v8,
  .iflush = pluginIflush,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen,
  .getDeviceMr = pluginGetDeviceMr,
  .irecvConsumed = pluginIrecvConsumed,
};

__hidden mcclResult_t pluginGetProperties_v6(int dev, mcclNetProperties_v6_t* props_v6) {
  mcclNetProperties_t props;
  mcclResult_t ret = pluginGetProperties(dev, &props);
  if (ret != mcclSuccess) return ret;
  props_v6->name = props.name;
  props_v6->pciPath = props.pciPath;
  props_v6->guid = props.guid;
  props_v6->ptrSupport = props.ptrSupport;
  props_v6->speed = props.speed;
  props_v6->latency = props.latency;
  props_v6->port = props.port;
  props_v6->maxComms = props.maxComms;
  props_v6->maxRecvs = props.maxRecvs;
  return mcclSuccess;
}

__hidden mcclResult_t pluginConnect_v6(int dev, void* handle, void** sendComm) { return mcclInternalError; }
__hidden mcclResult_t pluginAccept_v6(void* listenComm, void** recvComm) { return mcclInternalError; }

const mcclNet_v6_t mcclNetPlugin_v6 = {
  .name = PLUGIN_NAME,
  .init = pluginInit_v9,
  .devices = pluginDevices,
  .getProperties = pluginGetProperties_v6,
  .listen = pluginListen_v10,
  .connect = pluginConnect_v6,
  .accept = pluginAccept_v6,
  .regMr = pluginRegMr_v7,
  .regMrDmaBuf = pluginRegMrDmaBuf,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend_v8,
  .irecv = pluginIrecv_v8,
  .iflush = pluginIflush,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen
};

/* v5 Compat */
const mcclNet_v5_t mcclNetPlugin_v5 = {
  .name = PLUGIN_NAME,
  .init = pluginInit_v9,
  .devices = pluginDevices,
  .getProperties = pluginGetProperties_v6,
  .listen = pluginListen_v10,
  .connect = pluginConnect_v6,
  .accept = pluginAccept_v6,
  .regMr = pluginRegMr_v7,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend_v8,
  .irecv = pluginIrecv_v8,
  .iflush = pluginIflush,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen,
};

/* v4 Compat */
static mcclResult_t pluginGetProperties_v4(int dev, mcclNetProperties_v4_t* props_v4) {
  mcclNetProperties_t props;
  mcclResult_t ret = pluginGetProperties(dev, &props);
  if (ret != mcclSuccess) return ret;
  props_v4->name = props.name;
  props_v4->pciPath = props.pciPath;
  props_v4->guid = props.guid;
  props_v4->ptrSupport = props.ptrSupport;
  props_v4->speed = props.speed;
  props_v4->port = props.port;
  props_v4->maxComms = props.maxComms;
  return mcclSuccess;
}
static mcclResult_t pluginIsend_v4(void *sendComm, void* data, int size, void *mhandle, void** request) {
  return pluginIsend_v8(sendComm, data, size, 0, mhandle, request);
}
static mcclResult_t pluginIrecv_v4(void* recvComm, void* data, int size, void* mhandle, void** request) {
  int tag = 0;
  return pluginIrecv_v8(recvComm, 1, &data, &size, &tag, &mhandle, request);
}
static mcclResult_t pluginIflush_v4(void* recvComm, void* data, int size, void* mhandle, void** request) {
  return pluginIflush(recvComm, 1, &data, &size, &mhandle, request);
}
static mcclResult_t pluginConnect_v4(int dev, void* handle, void** sendComm) {
  mcclResult_t ret;
  do {
    mcclNetDeviceHandle_v7_t* handle = NULL;
    ret = pluginConnect_v10(dev, NULL, handle, sendComm, &handle);
  } while (ret == mcclSuccess && *sendComm == NULL);
  return ret;
}
static mcclResult_t pluginAccept_v4(void* listenComm, void** recvComm) {
  mcclResult_t ret;
  do {
    mcclNetDeviceHandle_v7_t* handle = NULL;
    ret = pluginAccept(listenComm, recvComm, &handle);
  } while (ret == mcclSuccess && *recvComm == NULL);
  return ret;
}
const mcclNet_v4_t mcclNetPlugin_v4 = {
  .name = PLUGIN_NAME,
  .init = pluginInit_v9,
  .devices = pluginDevices,
  .getProperties = pluginGetProperties_v4,
  .listen = pluginListen_v10,
  .connect = pluginConnect_v4,
  .accept = pluginAccept_v4,
  .regMr = pluginRegMr_v7,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend_v4,
  .irecv = pluginIrecv_v4,
  .iflush = pluginIflush_v4,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen,
};

/* v3 Compat */
static mcclResult_t pluginFlush(void* recvComm, void* data, int size, void* mhandle) {
  void* req;
  mcclResult_t ret = pluginIflush_v4(recvComm, data, size, mhandle, &req);
  int done = 0;
  while (ret == mcclSuccess && done == 0) {
    ret = pluginTest(req, &done, NULL);
  }
  return ret;
}
static mcclResult_t pluginInit_v3(mcclDebugLogger_t logFunction) {
  max_requests = MCCL_NET_MAX_REQUESTS_V3;
  return pluginInit_v10(logFunction, NULL);
}
#include <string.h>
static mcclResult_t pluginListen_v3(int dev, void* handle, void** listenComm) {
  char pluginHandle[MCCL_NET_HANDLE_MAXSIZE];
  mcclResult_t ret = pluginListen_v10(dev, &pluginHandle, listenComm);
  memcpy(handle, &pluginHandle, MCCL_NET_HANDLE_MAXSIZE_V4);
  return ret;
}
static mcclResult_t pluginConnect_v3(int dev, void* handle, void** sendComm) {
  char pluginHandle[MCCL_NET_HANDLE_MAXSIZE];
  memcpy(&pluginHandle, handle, MCCL_NET_HANDLE_MAXSIZE_V4);
  return pluginConnect_v4(dev, &pluginHandle, sendComm);
}
const mcclNet_v3_t mcclNetPlugin_v3 = {
  .name = PLUGIN_NAME,
  .init = pluginInit_v3,
  .devices = pluginDevices,
  .getProperties = pluginGetProperties_v4,
  .listen = pluginListen_v3,
  .connect = pluginConnect_v3,
  .accept = pluginAccept_v4,
  .regMr = pluginRegMr_v7,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend_v4,
  .irecv = pluginIrecv_v4,
  .flush = pluginFlush,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen,
};

/* v2 Compat */
const mcclNet_v2_t mcclNetPlugin_v2 = {
  .name = PLUGIN_NAME,
  .init = pluginInit_v3,
  .devices = pluginDevices,
  .pciPath = pluginPciPath,
  .ptrSupport = pluginPtrSupport,
  .listen = pluginListen_v3,
  .connect = pluginConnect_v4,
  .accept = pluginAccept_v4,
  .regMr = pluginRegMr_v7,
  .deregMr = pluginDeregMr,
  .isend = pluginIsend_v4,
  .irecv = pluginIrecv_v4,
  .flush = pluginFlush,
  .test = pluginTest,
  .closeSend = pluginCloseSend,
  .closeRecv = pluginCloseRecv,
  .closeListen = pluginCloseListen,
};
