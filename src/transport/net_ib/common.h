/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 ************************************************************************/

#ifndef MCCL_NET_IB_COMMON_H_
#define MCCL_NET_IB_COMMON_H_

#include "mccl.h"
#include "alloc.h"
#include "checks.h"
#include "core.h"
#include "graph.h"
#include "net.h"
#include "param.h"
#include "profiler/net_ib.h"
#include "socket.h"
#include "utils.h"
#include "ibvwrap.h"
#include "mlx5/mlx5dvwrap.h"

#ifndef ENABLE_TIMER
#define ENABLE_TIMER 0
#endif
#include "timer.h"

#include <mutex>
#include <pthread.h>

#define MAXSUFFIXSIZE 16
#define MAXNAMESIZE (64 + MAXSUFFIXSIZE)
#define MCCL_IB_LLSTR(ll) (((ll) == IBV_LINK_LAYER_INFINIBAND) ? "IB" : (((ll) == IBV_LINK_LAYER_ETHERNET) ? "RoCE" : "UNSPECIFIED"))
#define MCCL_IB_SL_DEFAULT 0
#define MCCL_IB_TC_DEFAULT 0
#define KNL_MODULE_LOADED(path) ((access((path), F_OK) == -1) ? 0 : 1)
struct mcclIbStats {
  int fatalErrorCount;
};

struct mcclIbMr {
  uintptr_t addr;
  size_t pages;
  int refs;
  ibv_mr* mr;
};

struct mcclIbMrCache {
  struct mcclIbMr* slots;
  int capacity, population;
};

#define MCCL_IB_MAX_DEVS_PER_NIC 4
#define MAX_MERGED_DEV_NAME \
  (MAXNAMESIZE * MCCL_IB_MAX_DEVS_PER_NIC + MCCL_IB_MAX_DEVS_PER_NIC)
struct alignas(64) mcclIbMergedDev {
  mcclNetVDeviceProps_t vProps;
  int speed;
  char devName[MAX_MERGED_DEV_NAME];
};

enum mcclIbProvider {
  IB_PROVIDER_NONE = 0,
  IB_PROVIDER_MLX5 = 1,
  IB_PROVIDER_MAX = 2,
};

struct alignas(64) mcclIbDev {
  std::mutex mutex;
  int device;
  uint64_t guid;
  uint8_t portNum;
  uint8_t link;
  int speed;
  ibv_context* context;
  int pdRefs;
  ibv_pd* pd;
  char devName[MAXNAMESIZE];
  char* pciPath;
  char* virtualPciPath;
  int realPort;
  int maxQp;
  float latency;
  struct mcclIbMrCache mrCache;
  int ar;
  struct ibv_port_attr portAttr;
  struct mcclIbStats stats;
  int dmaBufSupported;
  enum mcclIbProvider ibProvider;
  union {
    struct {
      int dataDirect;
    } mlx5;
  } capsProvider;
};

#define MAX_IB_DEVS 32
#define MAX_IB_VDEVS (MAX_IB_DEVS * 8)
extern char mcclIbIfName[MAX_IF_NAME_SIZE + 1];
extern union mcclSocketAddress mcclIbIfAddr;
extern int mcclNMergedIbDevs;
extern int mcclNIbDevs;
extern struct mcclIbMergedDev mcclIbMergedDevs[MAX_IB_VDEVS];
extern struct mcclIbDev mcclIbDevs[MAX_IB_DEVS];
extern std::mutex mcclIbMutex;
extern int mcclIbRelaxedOrderingEnabled;
extern int netRefCount;
extern mcclProfilerCallback_t mcclProfilerFunction;
extern pthread_t mcclIbAsyncThread;
extern const char* ibProviderName[];
extern int ibvWidths[5];
extern int ibvSpeeds[9];
extern int mcclIbGdrModuleLoaded;
extern __thread int ibDmaSupportInitDev;

#define MCCL_NET_IB_MAX_RECVS 8
#define MCCL_NET_IB_REQ_UNUSED 0
#define MCCL_NET_IB_REQ_SEND 1
#define MCCL_NET_IB_REQ_RECV 2
#define MCCL_NET_IB_REQ_FLUSH 3
#define MCCL_NET_IB_REQ_GIN_IPUT 4
#define MCCL_NET_IB_REQ_GIN_IGET 5

extern const char* reqTypeStr[];

// We need to support MCCL_NET_MAX_REQUESTS for each concurrent receive
#define MAX_REQUESTS (MCCL_NET_MAX_REQUESTS*MCCL_NET_IB_MAX_RECVS)
static_assert(MAX_REQUESTS <= 256, "request id are encoded in wr_id and we need up to 8 requests ids per completion");

#define MCCL_IB_MAX_QPS 128

// Per-QP connection metatdata
struct mcclIbQpInfo {
  uint32_t qpn;

  // Fields needed for ece (enhanced connection establishment)
  struct ibv_ece ece;
  int ece_supported;
  int devIndex;
};

// Per-Dev connection metadata
struct mcclIbDevInfo {
  uint32_t lid;
  uint8_t ib_port;
  enum ibv_mtu mtu;
  uint8_t link_layer;

  // For RoCE and IB Rounter
  union ibv_gid gid;

  // FIFO RDMA info
  uint32_t fifoRkey;

  //remote dev info
  union ibv_gid remoteGid;
};

// Struct containing everything needed to establish connections
struct mcclIbConnectionMetadata {
  struct mcclIbQpInfo qpInfo[MCCL_IB_MAX_QPS];
  struct mcclIbDevInfo devs[MCCL_IB_MAX_DEVS_PER_NIC];
  char devName[MAX_MERGED_DEV_NAME];
  uint64_t fifoAddr;
  int ndevs;
  int tc;
  int sl;
};

enum mcclIbCommState {
  mcclIbCommStateStart = 0,
  mcclIbCommStateConnect = 1,
  mcclIbCommStateAccept = 3,
  mcclIbCommStateSend = 4,
  mcclIbCommStateRecv = 5,
  mcclIbCommStateConnecting = 6,
  mcclIbCommStateConnected = 7,
  mcclIbCommStatePendingReady = 8,
  mcclIbCommStateSendDevList = 9,
  mcclIbCommStateRecvDevList = 10,
};

struct mcclIbCommStage {
  enum mcclIbCommState state;
  int offset;
  void* buffer;
  void* comm;
};

struct mcclIbHandle {
  union mcclSocketAddress connectAddr; // Filled by the target
  uint64_t magic; // random number to help debugging
  struct mcclIbCommStage stage; // Used by the other side when connecting
};

// Retain local RoCE address for error logging
struct mcclIbGidInfo {
  uint8_t link_layer;
  union ibv_gid localGid;
  int32_t localGidIndex;
};

#define MAX_QPS_PER_REQ 8
struct mcclProfilerInfo {
  void* qpEventHandles[MAX_QPS_PER_REQ];
  int qpIndex[MAX_QPS_PER_REQ];
  int nEventHandles;
  mcclProfilerNetIbDescr_v1_t data;
  void* pHandle;
};

struct mcclIbRequest {
  struct mcclIbNetCommBase* base;
  void* rmaProxyCtx;
  int type;
  struct mcclSocket* sock;
  int events[MCCL_IB_MAX_DEVS_PER_NIC];
  struct mcclIbNetCommDevBase* devBases[MCCL_IB_MAX_DEVS_PER_NIC];
#ifdef MCCL_ENABLE_NET_PROFILING
  struct mcclProfilerInfo pInfo[MCCL_NET_IB_MAX_RECVS];
#endif
  int nreqs;
  union {
    struct {
      int size;
      void* data;
      uint32_t lkeys[MCCL_IB_MAX_DEVS_PER_NIC];
      int offset;
    } send;
    struct {
      int* sizes;
    } recv;
    struct {
      int rank;
    } iput;
    struct {
      int rank;
    } iget;
  };
};

struct mcclIbNetCommDevBase {
  int ibDevN;
  struct ibv_pd* pd;
  struct ibv_cq* cq;
  uint64_t pad[2];
  struct mcclIbGidInfo gidInfo;
};

struct mcclIbListenComm {
  int dev;
  struct mcclSocket sock;
  struct mcclIbCommStage stage;
};

struct mcclIbSendFifo {
  uint64_t addr;
  uint64_t size;
  uint32_t rkeys[MCCL_IB_MAX_DEVS_PER_NIC];
  uint32_t nreqs;
  uint32_t tag;
  uint64_t idx;
  char padding[16];
};

struct mcclIbQp {
  struct ibv_qp* qp;
  int devIndex;
  int remDevIdx;
};

struct mcclIbRemSizesFifo {
  int elems[MAX_REQUESTS][MCCL_NET_IB_MAX_RECVS];
  uint64_t fifoTail;
  uint64_t addr;
  uint32_t rkeys[MCCL_IB_MAX_DEVS_PER_NIC];
  uint32_t flags;
  struct ibv_mr* mrs[MCCL_IB_MAX_DEVS_PER_NIC];
  struct ibv_sge sge;
};

// A per-dev struct for netIbSendComm
struct alignas(8) mcclIbSendCommDev {
  struct mcclIbNetCommDevBase base;
  struct ibv_mr* fifoMr;
  struct ibv_mr* putSignalScratchpadMr;
};


// Wrapper to track an MR per-device, if needed
struct mcclIbMrHandle {
  ibv_mr* mrs[MCCL_IB_MAX_DEVS_PER_NIC];
};

struct alignas(32) mcclIbNetCommBase {
  mcclNetVDeviceProps_t vProps;
  bool isSend;
  struct mcclIbRequest reqs[MAX_REQUESTS];
  struct mcclIbQp qps[MCCL_IB_MAX_QPS];
  int nqps;
  int qpIndex;
  int devIndex;
  struct mcclSocket sock;
  int ready;
  // Track necessary remDevInfo here
  int nRemDevs;
  int nDataQps;
  struct mcclIbDevInfo remDevs[MCCL_IB_MAX_DEVS_PER_NIC];
  // statistics about the comm
  struct mcclIbStats stats;
};

struct mcclIbSendComm {
  struct mcclIbNetCommBase base;
  // Start with fifo and ibv structs as they have alignment restrictions
  struct mcclIbSendFifo fifo[MAX_REQUESTS][MCCL_NET_IB_MAX_RECVS];
  struct ibv_sge sges[MCCL_NET_IB_MAX_RECVS];
  struct ibv_send_wr wrs[MCCL_NET_IB_MAX_RECVS + 1];
  // Each dev correlates to a mergedIbDev
  struct mcclIbSendCommDev devs[MCCL_IB_MAX_DEVS_PER_NIC];
  struct mcclIbRequest* fifoReqs[MAX_REQUESTS][MCCL_NET_IB_MAX_RECVS];
  struct mcclIbRemSizesFifo remSizesFifo;
  uint64_t fifoHead;
  int ar; // Use adaptive routing when all merged devices have it enabled
  uint64_t putSignalScratchpad;
};
// The SendFifo needs to be 32-byte aligned and each element needs
// to be a 32-byte multiple, so that an entry does not get split and
// written out of order when IB Relaxed Ordering is enabled
static_assert((sizeof(struct mcclIbNetCommBase) % 32) == 0, "mcclIbNetCommBase size must be 32-byte multiple to ensure fifo is at proper offset");
static_assert((offsetof(struct mcclIbSendComm, fifo) % 32) == 0, "mcclIbSendComm fifo must be 32-byte aligned");
static_assert((sizeof(struct mcclIbSendFifo) % 32) == 0, "mcclIbSendFifo element size must be 32-byte multiples");
static_assert((offsetof(struct mcclIbSendComm, sges) % 32) == 0, "sges must be 32-byte aligned");
static_assert((offsetof(struct mcclIbSendComm, wrs) % 32) == 0, "wrs must be 32-byte aligned");

struct mcclIbGpuFlush {
  struct ibv_mr* hostMr;
  struct ibv_sge sge;
  struct mcclIbQp qp;
};

struct mcclIbRemFifo {
  struct mcclIbSendFifo elems[MAX_REQUESTS][MCCL_NET_IB_MAX_RECVS];
  uint64_t fifoTail;
  uint64_t addr;
  uint32_t flags;
};

struct alignas(16) mcclIbRecvCommDev {
  struct mcclIbNetCommDevBase base;
  struct mcclIbGpuFlush gpuFlush;
  struct ibv_mr* fifoMr;
  struct ibv_sge fifoSge;
  struct ibv_mr* sizesFifoMr;
};

struct mcclIbRecvComm {
  struct mcclIbNetCommBase base;
  struct mcclIbRecvCommDev devs[MCCL_IB_MAX_DEVS_PER_NIC];
  struct mcclIbRemFifo remFifo;
  int sizesFifo[MAX_REQUESTS][MCCL_NET_IB_MAX_RECVS];
  int gpuFlushHostMem;
  int flushEnabled;
};
static_assert((offsetof(struct mcclIbRecvComm, remFifo) % 32) == 0, "mcclIbRecvComm fifo must be 32-byte aligned");


mcclResult_t mcclIbStatsInit(struct mcclIbStats* stat);
void mcclIbStatsFatalError(struct mcclIbStats* stat);
mcclResult_t mcclIbStatsCheckFatalCount(struct mcclIbStats* stat,
                                        const char* funcName);
void* mcclIbAsyncThreadMain(void* args);
const char* ibvWcStatusStr(enum ibv_wc_status status);
const char* ibvWcOpcodeStr(enum ibv_wc_opcode opcode);
mcclResult_t mcclIbFinalizeDevices(void);
mcclResult_t mcclIbInitDevices(mcclDebugLogger_t logFunction,
                               mcclProfilerCallback_t profFunction);
mcclResult_t mcclIbGetGidIndex(struct ibv_context* context, uint8_t portNum,
                               struct ibv_port_attr* portAttr, int* gidIndex);
void mcclIbAddEvent(struct mcclIbRequest* req, int devIndex,
                    struct mcclIbNetCommDevBase* base);
mcclResult_t mcclIbGetRequest(struct mcclIbNetCommBase* base,
                              struct mcclIbRequest** req);
mcclResult_t mcclIbFreeRequest(struct mcclIbRequest* request);
mcclResult_t mcclIbRegMrDmaBufInternal(void* comm, void* data, size_t size,
                                       int type, uint64_t offset, int fd,
                                       uint64_t mrFlags, void** mhandle);
mcclResult_t mcclIbDeregMr(void* comm, void* mhandle);
mcclResult_t mcclIbDevices(int* ndev);
mcclResult_t mcclIbGdrSupport();
mcclResult_t mcclIbLogDevice(int dev, const char* role);
mcclResult_t mcclIbLogPhysicalDevice(int logicalDev, int physicalDev, const char* role);
mcclResult_t mcclIbGetPhysProperties(int dev, mcclNetProperties_t* props);
mcclResult_t mcclIbGetProperties(int dev, mcclNetProperties_t* props);
mcclResult_t mcclIbListen(void* ctx, int dev, void* opaqueHandle,
                          void** listenComm);
mcclResult_t mcclIbCloseListen(void* listenComm);
mcclResult_t mcclIbInit(void** ctx, uint64_t commId,
                        mcclNetCommConfig_t* config,
                        mcclDebugLogger_t logFunction,
                        mcclProfilerCallback_t profFunction);
mcclResult_t mcclIbConnect(void* ctx, int dev, void* opaqueHandle,
                           void** sendComm,
                           mcclNetDeviceHandle_t** sendDevComm);
mcclResult_t mcclIbAccept(void* listenComm, void** recvComm,
                          mcclNetDeviceHandle_t** recvDevComm);
mcclResult_t mcclIbRegMr(void* comm, void* data, size_t size, int type,
                         void** mhandle);
mcclResult_t mcclIbRegMrDmaBuf(void* comm, void* data, size_t size, int type,
                               uint64_t offset, int fd, void** mhandle);
mcclResult_t mcclIbIsend(void* sendComm, void* data, size_t size, int tag,
                         void* mhandle, void* phandle, void** request);
mcclResult_t mcclIbIrecv(void* recvComm, int n, void** data, size_t* sizes,
                         int* tags, void** mhandles, void** phandles,
                         void** request);
mcclResult_t mcclIbIflush(void* recvComm, int n, void** data, int* sizes,
                          void** mhandles, void** request);
mcclResult_t mcclIbTest(void* request, int* done, int* sizes);
mcclResult_t mcclIbCloseSend(void* sendComm);
mcclResult_t mcclIbCloseRecv(void* recvComm);
mcclResult_t mcclIbMakeVDevice(int* d, mcclNetVDeviceProps_t* props);
mcclResult_t mcclIbFinalize(void* ctx);
mcclResult_t mcclIbSetNetAttr(void* ctx, mcclNetAttr_t* netAttr);
mcclResult_t mcclIbDmaBufSupport(int dev);
mcclResult_t mcclIbEnlbSetup();

int64_t mcclParamIbGidIndex();
int64_t mcclParamIbRoutableFlidIbGidIndex();
int64_t mcclParamIbRoceVersionNum();
int64_t mcclParamIbTimeout();
int64_t mcclParamIbRetryCnt();
int64_t mcclParamIbPkey();
int64_t mcclParamIbUseInline();
int64_t mcclParamIbSl();
int64_t mcclParamIbTc();
int64_t mcclParamIbArThreshold();
int64_t mcclParamIbPciRelaxedOrdering();
int64_t mcclParamIbAdaptiveRouting();
int64_t mcclParamIbFifoTc();
int64_t mcclParamIbAsyncEvents();
int64_t mcclParamIbEceEnable();
int64_t mcclParamIbDataDirect();
int64_t mcclParamIbDisable();
int64_t mcclParamIbMergeVfs();
int64_t mcclParamIbMergeNics();
int64_t mcclParamIbQpsPerConn();
int64_t mcclParamIbENLBMode();
int64_t mcclParamIbGroupSplitNum();
int64_t mcclParamIbBondMode();
int64_t mcclParamIbEnlb2RandomBias();
int64_t mcclParamIbWarnRailLocal();
int64_t mcclParamIbGdrFlushDisable();
int64_t mcclParamIbSplitDataOnQps();

#endif
