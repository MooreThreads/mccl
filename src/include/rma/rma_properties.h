// Copyright (c) 2026 Moore Threads Technology Co., Ltd. All rights reserved.
#ifndef MCCL_RMA_PROPERTIES_H_
#define MCCL_RMA_PROPERTIES_H_
#include "plugin/mccl_rma.h"

// GIN v11/v12 retain Net v11 properties, including its four-device vNIC.
// Copy fields instead of casting: v12 enlarged vProps before the size limits.
template <class Src, class Dst>
inline mcclResult_t mcclNetCopyProperties(const Src& src, Dst* dst) {
  if (src.vProps.ndevs < 0 ||
      src.vProps.ndevs > (int)(sizeof(src.vProps.devs) / sizeof(int)) ||
      src.vProps.ndevs > (int)(sizeof(dst->vProps.devs) / sizeof(int)))
    return mcclInvalidArgument;
  *dst = {};
  dst->name = src.name;
  dst->pciPath = src.pciPath;
  dst->guid = src.guid;
  dst->ptrSupport = src.ptrSupport;
  dst->regIsGlobal = src.regIsGlobal;
  dst->forceFlush = src.forceFlush;
  dst->speed = src.speed;
  dst->port = src.port;
  dst->latency = src.latency;
  dst->maxComms = src.maxComms;
  dst->maxRecvs = src.maxRecvs;
  dst->netDeviceType = src.netDeviceType;
  dst->netDeviceVersion = src.netDeviceVersion;
  dst->maxP2pBytes = src.maxP2pBytes;
  dst->maxCollBytes = src.maxCollBytes;
  dst->maxMultiRequestSize = src.maxMultiRequestSize;
  dst->vProps.ndevs = src.vProps.ndevs;
  for (int i = 0; i < src.vProps.ndevs; i++) dst->vProps.devs[i] = src.vProps.devs[i];
  return mcclSuccess;
}

inline mcclResult_t mcclGinGetNetProperties(mcclGin_t* gin, int dev, mcclNetProperties_v12_t* props) {
  mcclNetProperties_v11_t legacy = {};
  mcclResult_t ret = gin->getProperties(dev, &legacy);
  if (ret != mcclSuccess) return ret;
  ret = mcclNetCopyProperties(legacy, props);
  props->railId = props->planeId = MCCL_NET_ID_UNDEF;
  return ret;
}
#endif
