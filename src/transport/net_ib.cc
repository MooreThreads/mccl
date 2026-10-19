/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "mccl.h"
#include "core.h"
#include "socket.h"
#include "net.h"
#include "graph.h"
#include "utils.h"
#include "param.h"
#include "profiler/net_ib.h"

#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <poll.h>
#include <sys/types.h>
#include <unistd.h>
#include <mutex>
#define ENABLE_TIMER 0
#include "timer.h"

#include "ibvwrap.h"
#include "mlx5/mlx5dvwrap.h"
#include "net_ib/common.h"

char mcclIbIfName[MAX_IF_NAME_SIZE+1];
union mcclSocketAddress mcclIbIfAddr;
int mcclNMergedIbDevs = -1;

const char* ibProviderName[] = {
  "None",
  "Mlx5",
};

int mcclNIbDevs = -1;
struct mcclIbMergedDev mcclIbMergedDevs[MAX_IB_VDEVS];
struct mcclIbDev mcclIbDevs[MAX_IB_DEVS];
std::mutex mcclIbMutex;
int mcclIbRelaxedOrderingEnabled = 0;

// With mcclNet_v11_t the MCCL core initializes the network plugin per-communicator
// rather than once for all communicators. However, the internal plugin implementation
// still assumes the plugin is initialized only once across all communicators. The ref
// counter makes sure the plugin internally initializes only once. When per communicator
// context support is added to the plugin the ref counter can be removed.
int netRefCount;

MCCL_PARAM(IbGidIndex, "IB_GID_INDEX", -1);
MCCL_PARAM(IbRoutableFlidIbGidIndex, "IB_ROUTABLE_FLID_GID_INDEX", 1);
MCCL_PARAM(IbRoceVersionNum, "IB_ROCE_VERSION_NUM", 2);
MCCL_PARAM(IbTimeout, "IB_TIMEOUT", 20);
MCCL_PARAM(IbRetryCnt, "IB_RETRY_CNT", 7);
MCCL_PARAM(IbPkey, "IB_PKEY", 0);
MCCL_PARAM(IbUseInline, "IB_USE_INLINE", 0);
MCCL_PARAM(IbSl, "IB_SL", -1);
MCCL_PARAM(IbTc, "IB_TC", -1);
MCCL_PARAM(IbArThreshold, "IB_AR_THRESHOLD", 8192);
MCCL_PARAM(IbPciRelaxedOrdering, "IB_PCI_RELAXED_ORDERING", 2);
MCCL_PARAM(IbAdaptiveRouting, "IB_ADAPTIVE_ROUTING", -2);
MCCL_PARAM(IbFifoTc, "IB_FIFO_TC", -1);
MCCL_PARAM(IbAsyncEvents,"IB_RETURN_ASYNC_EVENTS",1);
// Dense alltoall traffic can trigger aggressive RoCE ECE congestion control on
// this fabric and reduce large-message bandwidth. Keep ECE opt-in by default.
MCCL_PARAM(IbEceEnable,"IB_ECE_ENABLE",0);
MCCL_PARAM(IbDataDirect,"IB_DATA_DIRECT",1);


// Helper function to convert IB work completion status to string

// Helper function to convert IB work completion opcode to string
pthread_t mcclIbAsyncThread;










// GID Format
// global:  |              64b  - subnet-prefix                |                 64b - EUI                          |
// raw   :  | 10b fixed | 22b 0 | 16b FLID | 16b subnet-prefix |                 64b - EUI                          |



MCCL_PARAM(IbDisable, "IB_DISABLE", 0);
MCCL_PARAM(IbMergeVfs, "IB_MERGE_VFS", 1);
MCCL_PARAM(IbMergeNics, "IB_MERGE_NICS", 1);

// Returns 0 if this is the path of two VFs of the same physical device


int ibvWidths[] = { 1, 4, 8, 12, 2 };
int ibvSpeeds[] = {
  2500,  /* SDR */
  5000,  /* DDR */
  10000, /* QDR */
  10000, /* QDR */
  14000, /* FDR */
  25000, /* EDR */
  50000, /* HDR */
  100000, /* NDR */
  200000  /* XDR */
};


// Determine whether RELAXED_ORDERING is enabled and possible





mcclProfilerCallback_t mcclProfilerFunction;





// Detect whether GDR can work on a given NIC with the current MUSA device
// Returns :
// mcclSuccess : GDR works
// mcclSystemError : no module or module loaded but not supported by GPU
int mcclIbGdrModuleLoaded = 0; // 1 = true, 0 = false

__thread int ibDmaSupportInitDev; // which device to init, must be thread local
// Detect whether DMA-BUF support is present in the kernel
// Returns :
// mcclSuccess : DMA-BUF support is available
// mcclSystemError : DMA-BUF is not supported by the kernel



const char* reqTypeStr[] = { "Unused", "Send", "Recv", "Flush", "IPut", "IGet" };

MCCL_PARAM(IbQpsPerConn, "IB_QPS_PER_CONNECTION", 1);
MCCL_PARAM(IbENLBMode, "IB_ENLB_MODE", -2);
MCCL_PARAM(IbGroupSplitNum, "IB_GROUP_SPLIT_NUM", 1);
MCCL_PARAM(IbBondMode, "IB_BOND_MODE", 0);
MCCL_PARAM(IbEnlb2RandomBias, "IB_ENLB_2_RANDOM_BIAS", 1);








MCCL_PARAM(IbWarnRailLocal, "IB_WARN_RAIL_LOCAL", 0);


MCCL_PARAM(IbGdrFlushDisable, "GDR_FLUSH_DISABLE", 0);




/* DMA-BUF support */




MCCL_PARAM(IbSplitDataOnQps, "IB_SPLIT_DATA_ON_QPS", 0);






mcclNet_t mcclNetIb = {
  "IB",
  mcclIbInit,
  mcclIbDevices,
  mcclIbGetProperties,
  mcclIbListen,
  mcclIbConnect,
  mcclIbAccept,
  mcclIbRegMr,
  mcclIbRegMrDmaBuf,
  mcclIbDeregMr,
  mcclIbIsend,
  mcclIbIrecv,
  mcclIbIflush,
  mcclIbTest,
  mcclIbCloseSend,
  mcclIbCloseRecv,
  mcclIbCloseListen,
  NULL /* getDeviceMr */,
  NULL /* irecvConsumed */,
  mcclIbMakeVDevice,
  mcclIbFinalize,
  mcclIbSetNetAttr,
};



/// GIN IB Plugin

#include "gin/gin_host.h"
#include "net_ib_gin.h"

const int MCCL_GIN_IB_ALLGATHER_TAG = 0xa0;
// const int MCCL_GIN_IB_ALLTOALL_TAG = 0xa1;

mcclResult_t mcclGinIbInit(void** ctx, uint64_t commId, mcclDebugLogger_t logFunction) {
  mcclNetCommConfig_t* netCommConfig = nullptr;
  MCCLCHECK(mcclIbInitDevices(logFunction, nullptr));
  MCCLCHECK(mcclCalloc(&netCommConfig, 1));
  *ctx = netCommConfig;
  return mcclSuccess;
}

mcclResult_t mcclGinIbFinalize(void *ctx) {
  if (ctx) free(ctx);
  return mcclIbFinalizeDevices();
}

mcclResult_t mcclGinIbAllGather(struct mcclGinIbCollComm *cComm, void *srcBuf, void *recvBuf, size_t len) {
  mcclResult_t status = mcclSuccess;
  void *rMhandle = NULL, *sMhandle = NULL;
  void *srequest = NULL, *rrequest = NULL;
  int speer;
  int rpeer;
  void *rbuf;
  int tag;
  int done;

  MCCLCHECKGOTO(mcclNetIb.regMr(cComm->recvComm, recvBuf,
                                cComm->nranks * len, MCCL_PTR_HOST,
                                &rMhandle),
                status, out);
  MCCLCHECKGOTO(mcclNetIb.regMr(cComm->sendComm, recvBuf,
                                cComm->nranks * len, MCCL_PTR_HOST,
                                &sMhandle),
                status, out);

  speer = cComm->rank;
  memcpy((void *)((uintptr_t)recvBuf + speer * len), srcBuf, len);
  for (int i = 0; i < cComm->nranks - 1; i++) {
    rpeer = (speer - 1 + cComm->nranks) % cComm->nranks;
    while (srequest == NULL || rrequest == NULL) {
      rbuf = (void *)((uintptr_t)recvBuf + rpeer * len);
      tag = MCCL_GIN_IB_ALLGATHER_TAG;
      if (srequest == NULL)
        MCCLCHECKGOTO(mcclNetIb.isend(cComm->sendComm,
                                      (void *)((uintptr_t)recvBuf + speer * len),
                                      len, tag, sMhandle, NULL, &srequest),
                      status, out);
      if (rrequest == NULL)
        MCCLCHECKGOTO(mcclNetIb.irecv(cComm->recvComm, 1, &rbuf, &len,
                                      &tag, &rMhandle, NULL, &rrequest),
                      status, out);
    }
    while (srequest || rrequest) {
      if (rrequest)
        MCCLCHECKGOTO(mcclNetIb.test(rrequest, &done, NULL),
                      status, out);
      if (done)
        rrequest = NULL;
      if (srequest)
        MCCLCHECKGOTO(mcclNetIb.test(srequest, &done, NULL),
                      status, out);
      if (done)
        srequest = NULL;
    }
    speer = rpeer;
  }

out:
  if (rMhandle)
    mcclNetIb.deregMr(cComm->recvComm, rMhandle);

  if (sMhandle)
    mcclNetIb.deregMr(cComm->sendComm, sMhandle);

  return status;
}

mcclResult_t mcclGinIbAllToAll(struct mcclGinIbCollComm *cComm, void *src_buf, void *recv_buf, size_t len) {
  mcclResult_t status = mcclSuccess;

  void *tmp_buf = nullptr;
  MCCLCHECK(mcclIbMalloc((void **)&tmp_buf, cComm->nranks * cComm->nranks * len));
  MCCLCHECKGOTO(cComm->allGather(cComm, src_buf, tmp_buf, cComm->nranks * len), status, out);

  for (int i = 0; i < cComm->nranks; i++) {
    memcpy((void *)((uintptr_t)recv_buf + i * len), (void *)((uintptr_t)tmp_buf + i * cComm->nranks * len + cComm->rank * len), len);
  }

out:
  if (tmp_buf)
    free(tmp_buf);

  return status;
}

mcclResult_t mcclGinIbP2PBarrier(struct mcclGinIbCollComm *cComm) {
  // TODO: move allocation to init or use zero-byte allgather
  int *dummy;
  MCCLCHECK(mcclIbMalloc((void **)&dummy, cComm->nranks * sizeof(int)));
  MCCLCHECK(mcclGinIbAllGather(cComm, dummy + cComm->rank,
                               dummy, sizeof(int)));
  free(dummy);
  return mcclSuccess;
}

// GDAKI opens a specific verbs device. Its port is local to that device,
// while network properties expose a topology port shared across PCI functions.
static mcclResult_t mcclGinIbGetVerbsProperties(int dev, void* out) {
  auto* props = static_cast<mcclNetProperties_t*>(out);
  MCCLCHECK(mcclIbGetProperties(dev, props));
  auto& ibDev = mcclIbDevs[props->vProps.devs[0]];
  INFO(MCCL_NET, "GIN/GDAKI : device %s topology port %d verbs port %d",
       ibDev.devName, props->port, ibDev.portNum);
  props->name = ibDev.devName;
  props->port = ibDev.portNum;
  return mcclSuccess;
}

mcclResult_t mcclGinIbConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm) {
  struct mcclIbListenComm *lComm = (struct mcclIbListenComm *)listenComm;
  struct mcclGinIbCollComm *cComm = nullptr;
  int next;

  MCCLCHECK(mcclIbMalloc((void **)&cComm, sizeof(*cComm)));
  MCCLCHECK(mcclIbMalloc((void**)&cComm->fullSendComm, sizeof(void *) * nranks));
  MCCLCHECK(mcclIbMalloc((void**)&cComm->fullRecvComm, sizeof(void *) * nranks));

  cComm->nranks = nranks;
  cComm->rank = rank;
  cComm->ctx = ctx;

  next = (cComm->rank + 1) % nranks;
  do
  {
    if (cComm->sendComm == NULL) {
      MCCLCHECK(mcclNetIb.connect(ctx, lComm->dev, handles[next], &cComm->sendComm, NULL));
    }
    if (cComm->recvComm == NULL)
      MCCLCHECK(mcclNetIb.accept(lComm, &cComm->recvComm, NULL));
  } while (cComm->sendComm == NULL || cComm->recvComm == NULL);

  cComm->getProperties = mcclGinIbGetVerbsProperties;
  cComm->allGather = mcclGinIbAllGather;
  cComm->allToAll = mcclGinIbAllToAll;
  cComm->getGidIndex = mcclIbGetGidIndex;
  cComm->dev = lComm->dev;

  for (int i = 0; i < nranks; i++)
  {
    int connectPeer = (cComm->rank + i) % nranks;
    int acceptPeer = (cComm->rank - i + nranks) % nranks;
    do
    {
      if (cComm->fullSendComm[connectPeer] == NULL)
        MCCLCHECK(mcclNetIb.connect(ctx, lComm->dev, handles[connectPeer], &cComm->fullSendComm[connectPeer], NULL));
      if (cComm->fullRecvComm[acceptPeer] == NULL)
        MCCLCHECK(mcclNetIb.accept(lComm, &cComm->fullRecvComm[acceptPeer], NULL));
    } while ((cComm->fullSendComm[connectPeer] == NULL) || (cComm->fullRecvComm[acceptPeer] == NULL));
    MCCLCHECK(mcclGinIbP2PBarrier(cComm));
  }

  *collComm = cComm;
  return mcclSuccess;
}

mcclResult_t mcclGinIbCloseColl(void* collComm) {
  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;
  if (!cComm) return mcclSuccess;

  if (cComm->fullRecvComm) {
    for (int i=0; i<cComm->nranks; i++) {
      MCCLCHECK(mcclNetIb.closeRecv(cComm->fullRecvComm[i]));
    }
    free(cComm->fullRecvComm);
    cComm->fullRecvComm = NULL;
  }

  if (cComm->fullSendComm) {
    for (int i=0; i<cComm->nranks; i++) {
      MCCLCHECK(mcclNetIb.closeSend(cComm->fullSendComm[i]));
    }
    free(cComm->fullSendComm);
    cComm->fullSendComm = NULL;
  }

  if (cComm->recvComm) {
    MCCLCHECK(mcclNetIb.closeRecv(cComm->recvComm));
    cComm->recvComm = NULL;
  }

  if (cComm->sendComm) {
    MCCLCHECK(mcclNetIb.closeSend(cComm->sendComm));
    cComm->sendComm = NULL;
  }

  memset(cComm, 0, sizeof(*cComm));

  free(cComm);
  return mcclSuccess;
}

#include "gdaki/gin_host_gdaki.h"

static std::mutex mcclGinIbGdakiLockMutex;
static int mcclGinIbGdakiNDevs = -1;
int mcclGinIbGdakiDevIndexes[MAX_IB_DEVS];

mcclResult_t mcclGinIbGdakiInit(void** ctx, uint64_t commId, mcclDebugLogger_t logFunction) {
  MCCLCHECK(mcclGinIbInit(ctx, commId, logFunction));
  std::lock_guard<std::mutex> lock(mcclGinIbGdakiLockMutex);
  if (mcclGinIbGdakiNDevs == -1) {
    int ndevs = 0;
    for (int i = 0; i < mcclNIbDevs; i++) {
      if (mcclIbDevs[i].ibProvider == IB_PROVIDER_MLX5) {
        mcclGinIbGdakiDevIndexes[ndevs] = i;
        ++ndevs;
      }
    }
    mcclGinIbGdakiNDevs = ndevs;
  }
  return mcclSuccess;
}

mcclResult_t mcclGinIbGdakiDevices(int* ndev) {
  std::lock_guard<std::mutex> lock(mcclGinIbGdakiLockMutex);
  *ndev = mcclGinIbGdakiNDevs;
  return mcclSuccess;
}

mcclResult_t mcclGinIbGdakiGetProperties(int dev, mcclNetProperties_t* props) {
  std::lock_guard<std::mutex> lock(mcclGinIbGdakiLockMutex);
  MCCLCHECK(mcclIbGetPhysProperties(mcclGinIbGdakiDevIndexes[dev], props));
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = mcclGinIbGdakiDevIndexes[dev];
  props->netDeviceType = MCCL_NET_DEVICE_GIN_GDAKI;
  return mcclSuccess;
}

mcclResult_t mcclGinIbGdakiListen(void* ctx, int dev, void* opaqueHandle, void** listenComm) {
  std::lock_guard<std::mutex> lock(mcclGinIbGdakiLockMutex);
  int physicalDev = mcclGinIbGdakiDevIndexes[dev];
  MCCLCHECK(mcclIbLogPhysicalDevice(dev, physicalDev, "GIN_GDAKI_LISTEN"));
  return mcclNetIb.listen(ctx, physicalDev, opaqueHandle, listenComm);
}

mcclResult_t mcclGinIbGdakiCreateContext(void* collComm, int nSignals, int nCounters,
                                         int queueDepth, int trafficClass,
                                         void **ginCtx, mcclNetDeviceHandle_v11_t** devHandle) {
  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;
  MCCLCHECK(mcclGinGdakiCreateContext(cComm, nSignals, nCounters, 1, queueDepth,
                                      trafficClass, ginCtx, devHandle));
  return mcclSuccess;
}

mcclResult_t mcclGinIbGdakiRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mr_flags, void** mhandle, void **ginHandle) {
  return mcclGinGdakiRegMrSym((struct mcclGinIbCollComm *)collComm, data, size, type, mhandle, ginHandle);
}

mcclResult_t mcclGinIbGdakiDeregMrSym(void* collComm, void* mhandle) {
  return mcclGinGdakiDeregMrSym((struct mcclGinIbCollComm *)collComm, mhandle);
}

mcclResult_t mcclGinIbGdakiDestroyContext(void* ginCtx) {
  return mcclGinGdakiDestroyContext(ginCtx);
}

mcclResult_t mcclGinIbGdakiProgress(void *collComm)
{
  return mcclGinGdakiProgress(collComm);
}

mcclResult_t mcclGinIbGdakiQueryLastError(void *ginCtx, bool *hasError) {
  return mcclGinGdakiQueryLastError(ginCtx, hasError);
}

mcclResult_t mcclGinIbGdakiIGet(void*, uint64_t, void*, size_t, uint64_t, void*, uint32_t, void** request) {
  if (request) *request = NULL;
  WARN("GIN GDAKI iget is unsupported");
  return mcclInternalError;
}

mcclResult_t mcclGinIbGdakiIFlush(void*, void*, uint32_t, void** request) {
  if (request) *request = NULL;
  WARN("GIN GDAKI iflush is unsupported");
  return mcclInternalError;
}

mcclGin_t mcclGinIbGdaki = {
  "GIN_IB_GDAKI",
  mcclGinIbGdakiInit,
  mcclGinIbGdakiDevices,
  mcclGinIbGdakiGetProperties,
  mcclGinIbGdakiListen,
  mcclGinIbConnect,
  mcclGinIbGdakiCreateContext,
  mcclGinIbGdakiRegMrSym,
  NULL, // regMrSymDmaBuf
  mcclGinIbGdakiDeregMrSym,
  mcclGinIbGdakiDestroyContext,
  mcclGinIbCloseColl,
  mcclIbCloseListen,
  NULL,
  NULL,
  NULL,
  mcclGinIbGdakiProgress,
  mcclGinIbGdakiQueryLastError,
  mcclGinIbFinalize,
  mcclGinIbGdakiIGet,
  mcclGinIbGdakiIFlush
};
