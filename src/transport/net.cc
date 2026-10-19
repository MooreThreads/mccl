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

#include "comm.h"
#include "net.h"
#include "graph.h"
#include "proxy.h"
#include "collectives.h"
#include "gdrwrap.h"
#include "shmutils.h"
#include "p2p.h"
#include "profiler.h"
#include "transport.h"
#include "shm.h"
#include <assert.h>
#include <inttypes.h>
#include "register_inline.h"

static_assert(sizeof(mcclNetHandle_t) <= CONNECT_SIZE, "NET Connect info is too large");

#define MCCL_NET_MAP_HOSTMEM 0
#define MCCL_NET_MAP_DEVMEM 1
#define MCCL_NET_MAP_SHARED_HOSTMEM 2
#define MCCL_NET_MAP_SHARED_DEVMEM 3
#define MCCL_NET_MAP_GDCMEM 4
#define MCCL_NET_MAP_MEMS 5

#define MCCL_NET_MAP_MASK_DEVMEM 0x40000000
#define MCCL_NET_MAP_MASK_SHARED 0x80000000
#define MCCL_NET_MAP_MASK_USED   0x20000000
#define MCCL_NET_MAP_MASK_OFFSET 0x1fffffff

#define MCCL_NET_MAP_OFFSET_BANK(mapStruct, offsetName) \
  ((mapStruct)->offsets.offsetName >> 30)

#define MCCL_NET_MAP_OFFSET_NULL(mapStruct, offsetName) \
  (((mapStruct)->offsets.offsetName >> 29) == 0)

#define MCCL_NET_MAP_GET_POINTER(mapStruct, cpuOrGpu, offsetName) \
  (MCCL_NET_MAP_OFFSET_NULL(mapStruct, offsetName) ? NULL : \
   (mapStruct)->mems[MCCL_NET_MAP_OFFSET_BANK(mapStruct, offsetName)].cpuOrGpu##Ptr + ((mapStruct)->offsets.offsetName & MCCL_NET_MAP_MASK_OFFSET))

#define MCCL_NET_MAP_DEV_MEM(mapStruct, offsetName) \
  (((mapStruct)->offsets.offsetName & MCCL_NET_MAP_MASK_DEVMEM) != 0)

#define MCCL_NET_MAP_ADD_POINTER(mapStruct, shared, dev, memSize, offsetName) do { \
    int bank = MCCL_NET_MAP_MASK_USED + (dev)*MCCL_NET_MAP_MASK_DEVMEM + (shared)*MCCL_NET_MAP_MASK_SHARED; \
    if ((shared) == 0) { \
      if (dev) { \
        (mapStruct)->offsets.offsetName = bank + (mapStruct)->mems[MCCL_NET_MAP_DEVMEM].size; \
        (mapStruct)->mems[MCCL_NET_MAP_DEVMEM].size += memSize; \
      } else { \
        (mapStruct)->offsets.offsetName = bank + (mapStruct)->mems[MCCL_NET_MAP_HOSTMEM].size; \
        (mapStruct)->mems[MCCL_NET_MAP_HOSTMEM].size += memSize; \
      } \
    } else { \
      (mapStruct)->offsets.offsetName = bank; \
    } \
} while (0);

struct connectMapMem{
  char* gpuPtr;
  char* cpuPtr;
  int size;
  mcclIpcDesc ipcDesc;
  mcclShmIpcDesc_t attachDesc;
  mcclShmIpcDesc_t createDesc;
};

struct connectMap {
  int sameProcess;
  int shared;
  int musaDev;
  // First 3 bits of offsets determine the mem bank. 001 is host mem, 011 is dev mem, 101 is shared host mem and 111 is shared dev mem.
  struct connectMapMem mems[MCCL_NET_MAP_MEMS];
  // Offsets. 3 MSBs indicate mem bank, 111 indicates NULL.
  struct {
    uint32_t sendMem;
    uint32_t recvMem;
    uint32_t buffs[MCCL_NUM_PROTOCOLS];
  } offsets;
};

struct sendNetResources {
  struct connectMap map;
  void* netSendComm;
  struct mcclSendMem* sendMem;
  struct mcclRecvMem* recvMem;

  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  bool sameNode;
  int netDev;
  enum mcclTopoGdrMode useGdr;
  int useDmaBuf;
  int maxRecvs;
  uint64_t* gdcSync;
  void* gdrDesc;
  int shared;
  int channelId;
  int connIndex;
  char* buffers[MCCL_NUM_PROTOCOLS];
  int buffSizes[MCCL_NUM_PROTOCOLS];
  void* mhandles[MCCL_NUM_PROTOCOLS];
  uint64_t step;
  uint64_t llLastCleaning;
  int netDeviceVersion;
  mcclNetDeviceType netDeviceType;
  mcclNetDeviceHandle_t* netDeviceHandle;
  size_t maxP2pBytes;
};

struct recvNetResources {
  struct connectMap map;
  void* netListenComm;
  void* netRecvComm;
  struct mcclSendMem* sendMem;
  struct mcclRecvMem* recvMem;

  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  int tpRemoteProxyRank;
  int netDev;
  enum mcclTopoGdrMode useGdr;
  int useDmaBuf;
  int needFlush;
  int maxRecvs;
  uint64_t* gdcSync;
  uint64_t* gdcFlush;
  void* gdrDesc;
  int shared;
  int channelId;
  int connIndex;
  char* buffers[MCCL_NUM_PROTOCOLS];
  int buffSizes[MCCL_NUM_PROTOCOLS];
  void* mhandles[MCCL_NUM_PROTOCOLS];
  uint64_t step;
  uint64_t llLastCleaning;
  int netDeviceVersion;
  mcclNetDeviceType netDeviceType;
  mcclNetDeviceHandle_t* netDeviceHandle;
  size_t maxP2pBytes;
};

struct netRegInfo {
  uintptr_t buffer;
  size_t size;
};

/* Determine if two peers can communicate with NET */
static mcclResult_t canConnect(int* ret, struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo* info1, struct mcclPeerInfo* info2) {
  *ret = 1;
  if (info1->hostHash == info2->hostHash) {
    // If on the same host, check intra-node net is not disabled.
    MCCLCHECK(mcclTopoCheckNet(comm->topo, info1->rank, info2->rank, ret));
  }
  return mcclSuccess;
}

MCCL_PARAM(NetSharedBuffers, "NET_SHARED_BUFFERS", 0);
MCCL_PARAM(NetSharedComms, "NET_SHARED_COMMS", 0);
// Gather fans remote senders into one root NET endpoint. Limit in-flight
// SIMPLE sends per inter-node connection; the FIFO still has MCCL_STEPS slots.
static constexpr int kGatherNetTxWindow = 1;

struct setupReq {
  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  bool sameNode;
  int shared;
  int netDev;
  enum mcclTopoGdrMode useGdr;
  int needFlush;
  int channelId;
  int connIndex;
};

MCCL_PARAM(NetOptionalRecvCompletion, "NET_OPTIONAL_RECV_COMPLETION", 1);

static_assert(sizeof(mcclNetHandle_t) + sizeof(int) <= CONNECT_SIZE, "Not large enough mcclConnect to hold mcclNetHandle_t and useGdr flag");

// Common function to initialize network attributes from a mcclComm
static void populateCommNetAttrs(struct mcclComm* comm, struct mcclConnector* conn, mcclNetAttr_t* netAttr) {
  *netAttr = MCCL_NET_ATTR_INIT;
  netAttr->sendCommAttr.minConcurrentPeers = 1;
  netAttr->sendCommAttr.minFlowsPerPeer = 1;

  netAttr->recvCommAttr.minConcurrentPeers = 1;
  netAttr->recvCommAttr.minFlowsPerPeer = 1;

  if (conn->p2pOnly) {
    size_t maxConcPeers = comm->p2pnChannels * MCCL_MAX_DEV_WORK_P2P_PER_BATCH;
    if (comm->nRanks < maxConcPeers) maxConcPeers = comm->nRanks;

    netAttr->sendCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->sendCommAttr.maxFlowsPerPeer = comm->p2pnChannelsPerPeer;
    netAttr->recvCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->recvCommAttr.maxFlowsPerPeer = comm->p2pnChannelsPerPeer;
    netAttr->op = BIT(mcclFuncSend) | BIT(mcclFuncRecv) |
                  BIT(mcclFuncAlltoAll) | BIT(mcclFuncScatter) | BIT(mcclFuncGather);
  } else {
    size_t maxConcPeers = (MCCL_MAX_TREE_ARITY - 1) * 2;
    if (comm->nRanks < maxConcPeers) maxConcPeers = comm->nRanks;
    netAttr->sendCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->sendCommAttr.maxFlowsPerPeer = comm->nChannels;
    netAttr->recvCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->recvCommAttr.maxFlowsPerPeer = comm->nChannels;
  }
}

// Apply the netAttr to the netComm
void setNetAttrs(struct mcclProxyState* proxyState, mcclNetAttr_t* netAttr)
{
  if (proxyState->mcclNet->setNetAttr) {
    proxyState->mcclNet->setNetAttr(proxyState->netContext, netAttr);
    proxyState->netAttr = *netAttr;
  }
}

void printNetAttrs(mcclNetAttr_t* netAttr, const char *task)
{
  const int opBufLen = mcclNumFuncs*32;
  char opBuf[opBufLen] = "";
  const int algoBufLen = MCCL_NUM_ALGORITHMS*32;
  char algoBuf[algoBufLen] = "";
  const int protoBufLen = MCCL_NUM_PROTOCOLS*32;
  char protoBuf[protoBufLen] = "";

  mcclBitsToString(netAttr->op, MASK(mcclNumFuncs), (const char* (*)(int))mcclFuncToString, opBuf, opBufLen, "*");
  mcclBitsToString(netAttr->algo, MASK(MCCL_NUM_ALGORITHMS), mcclAlgoToString, algoBuf, algoBufLen, "*");
  mcclBitsToString(netAttr->proto, MASK(MCCL_NUM_PROTOCOLS), mcclProtoToString, protoBuf, protoBufLen, "*");

  TRACE(MCCL_NET, "%s hints, send peers/flows: [%d-%d][%d-%d] recv peers/flows: [%d-%d][%d-%d] op: %s algo: %s proto: %s",
        task, netAttr->sendCommAttr.minConcurrentPeers, netAttr->sendCommAttr.maxConcurrentPeers,
        netAttr->sendCommAttr.minFlowsPerPeer, netAttr->sendCommAttr.maxFlowsPerPeer,
        netAttr->recvCommAttr.minConcurrentPeers, netAttr->recvCommAttr.maxConcurrentPeers,
        netAttr->recvCommAttr.minFlowsPerPeer, netAttr->recvCommAttr.maxFlowsPerPeer,
        opBuf, algoBuf, protoBuf);
}

// Set the netAttr for a transfer operation
void setXferNetAttrs(struct mcclProxyState* proxyState, struct mcclProxyArgs* args, int send)
{
  mcclNetAttr_t netAttr;

  if (!proxyState->mcclNet->setNetAttr)
    return;

  netAttr = proxyState->netAttr;

  if (send) {
    netAttr.sendCommAttr.maxConcurrentPeers = args->nPeers;
    netAttr.sendCommAttr.minConcurrentPeers = args->nPeers;
    netAttr.sendCommAttr.maxFlowsPerPeer = args->nChannels;
    netAttr.sendCommAttr.minFlowsPerPeer = args->nChannels;
  } else {
    netAttr.recvCommAttr.maxConcurrentPeers = args->nPeers;
    netAttr.recvCommAttr.minConcurrentPeers = args->nPeers;
    netAttr.recvCommAttr.maxFlowsPerPeer = args->nChannels;
    netAttr.recvCommAttr.minFlowsPerPeer = args->nChannels;
  }

  netAttr.op = BIT(args->collAPI);
  // algo/proto are undefined for p2p
  if (args->collAPI < MCCL_NUM_FUNCTIONS) {
    netAttr.algo = BIT(args->algorithm);
    netAttr.proto = BIT(args->protocol);
  }

  if (memcmp(&proxyState->netAttr, &netAttr, sizeof(netAttr))) {
    setNetAttrs(proxyState, &netAttr);
    printNetAttrs(&netAttr, send ? "send" : "recv");
  }
}

// Forward declaration
static mcclResult_t sendProxyProgress(struct mcclProxyState* proxyState, struct mcclProxyArgs* args);

// Returns the flags to be used by a call to muMemGetHandleForAddressRange.
static inline int getHandleForAddressRangeFlags(mcclTopoGdrMode useGdr) {
  int flags = 0;
#if MUSA_VERSION >= 40380
  // Force mapping on PCIe on systems with both PCI and C2C attachments.
  if (useGdr == mcclTopoGdrModePci) flags = MU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE;
#endif
  return flags;
}

/* Determine if we will use this transport for this peer and return connect
 * information for this peer */
static mcclResult_t sendSetup(struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo* myInfo, struct mcclPeerInfo* peerInfo, struct mcclConnect* connectInfo, struct mcclConnector* send, int channelId, int connIndex) {
  struct setupReq req = { 0 };

  send->conn.shared = req.shared = graph || connIndex == 0 ? 0 : mcclParamNetSharedBuffers();
  req.channelId = channelId;
  req.connIndex = connIndex;

  int proxyRank;
  int64_t netId;
  MCCLCHECK(mcclTopoGetNetDev(comm, myInfo->rank, graph, channelId, peerInfo->rank, &netId, &req.netDev, &proxyRank));
  MCCLCHECK(mcclTopoCheckGdr(comm->topo, myInfo->rank, netId, 1, &req.useGdr));
  send->conn.flags |= req.useGdr ? MCCL_DIRECT_NIC : 0;
  if (!req.useGdr && connIndex == 0) comm->useGdr = 0;
  if (proxyRank != myInfo->rank && connIndex == 0) comm->useNetPXN = true;

  MCCLCHECK(mcclProxyConnect(comm, TRANSPORT_NET, 1, proxyRank, &send->proxyConn));
  req.tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  req.tpRank = comm->topParentRanks[myInfo->rank];
  req.tpRemoteRank = comm->topParentRanks[peerInfo->rank];
  req.sameNode = myInfo->hostHash == peerInfo->hostHash;
  MCCLCHECK(mcclProxyCallBlocking(comm, &send->proxyConn, mcclProxyMsgSetup, &req, sizeof(req), NULL, 0));

  if (proxyRank == myInfo->rank) {
    INFO(MCCL_INIT|MCCL_NET,"Channel %02d/%d : %d[%d] -> %d[%d] [send] via NET/%s/%d%s%s%s", channelId, connIndex, myInfo->rank, myInfo->mtmlDev, peerInfo->rank, peerInfo->mtmlDev, comm->mcclNet->name, req.netDev,
        req.useGdr ? "/GDRDMA" : "", req.useGdr==mcclTopoGdrModePci ? "(PCI)" : "",
        req.shared ? "/Shared" : "");
  } else {
    INFO(MCCL_INIT|MCCL_NET,"Channel %02d/%d : %d[%d] -> %d[%d] [send] via NET/%s/%d(%d)%s%s%s", channelId, connIndex, myInfo->rank, myInfo->mtmlDev, peerInfo->rank, peerInfo->mtmlDev, comm->mcclNet->name, req.netDev,
        proxyRank,
        req.useGdr ? "/GDRDMA" : "", req.useGdr==mcclTopoGdrModePci ? "(PCI)" : "",
        req.shared ? "/Shared" : "");
  }
  *((int*)connectInfo) = comm->topParentRanks[proxyRank];
  memcpy((uint8_t*)connectInfo + sizeof(mcclNetHandle_t), &req.useGdr, sizeof(int));
  return mcclSuccess;
}

// GDRCOPY support: TAIL_ENABLE When enabled locates the RX proxy tail in MUSA memory
MCCL_PARAM(GdrCopySyncEnable, "GDRCOPY_SYNC_ENABLE", 1);
// GDRCOPY support: FLUSH_ENABLE When enabled uses a PCI-E read to flush GDRDMA buffers
MCCL_PARAM(GdrCopyFlushEnable, "GDRCOPY_FLUSH_ENABLE", 0);

/* Setup recv connector */
static mcclResult_t recvSetup(struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo* myInfo, struct mcclPeerInfo* peerInfo, struct mcclConnect* connectInfo, struct mcclConnector* recv, int channelId, int connIndex) {
  struct setupReq req = { 0 };

  recv->conn.shared = req.shared = graph || connIndex == 0 ? 0 : mcclParamNetSharedBuffers();
  req.channelId = channelId;
  req.connIndex = connIndex;

  // Use myInfo->rank as the receiver uses its own NIC
  int proxyRank;
  int64_t netId;
  MCCLCHECK(mcclTopoGetNetDev(comm, myInfo->rank, graph, channelId, myInfo->rank, &netId, &req.netDev, &proxyRank));
  MCCLCHECK(mcclTopoCheckGdr(comm->topo, myInfo->rank, netId, 0, &req.useGdr));
  recv->conn.flags |= req.useGdr ? MCCL_DIRECT_NIC : 0;
  if (!req.useGdr && connIndex == 0) comm->useGdr = 0;

  // Determine whether we need to flush the GDR buffer on recv or not
  if (req.useGdr) MCCLCHECK(mcclTopoNeedFlush(comm, netId, req.netDev, myInfo->rank, &req.needFlush));

  // We don't support PXN on receive yet
  MCCLCHECK(mcclProxyConnect(comm, TRANSPORT_NET, 0, myInfo->rank, &recv->proxyConn));

  req.tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  req.tpRank = comm->topParentRanks[myInfo->rank];
  req.tpRemoteRank = comm->topParentRanks[peerInfo->rank];
  MCCLCHECK(mcclProxyCallBlocking(comm, &recv->proxyConn, mcclProxyMsgSetup, &req, sizeof(req), connectInfo, sizeof(mcclNetHandle_t)));
  memcpy((uint8_t*)connectInfo + sizeof(mcclNetHandle_t), &req.useGdr, sizeof(int));
  INFO(MCCL_INIT|MCCL_NET,"Channel %02d/%d : %d[%d] -> %d[%d] [receive] via NET/%s/%d%s%s%s", channelId, connIndex, peerInfo->rank, peerInfo->mtmlDev, myInfo->rank, myInfo->mtmlDev, comm->mcclNet->name, req.netDev,
      req.useGdr ? "/GDRDMA" : "", req.useGdr==mcclTopoGdrModePci ? "(PCI)" : "",
      req.shared ? "/Shared" : "");
  return mcclSuccess;
}

static mcclResult_t netMapShm(struct mcclComm *comm, struct mcclProxyConnector* proxyConn, struct connectMapMem* mem) {
  MCCLCHECK(mcclShmImportShareableBuffer(comm, proxyConn->rank, &mem->createDesc, (void**)&mem->cpuPtr, (void**)&mem->gpuPtr, &mem->attachDesc));
  return mcclSuccess;
}

static mcclResult_t netCreateShm(struct mcclProxyState* proxyState, struct connectMapMem* mem) {
  MCCLCHECK(mcclShmAllocateShareableBuffer(mem->size, false, &mem->createDesc, (void**)&mem->cpuPtr, (void**)&mem->gpuPtr));
  return mcclSuccess;
}

static mcclResult_t netDumpMap(struct connectMap* map) {
  printf("Dump map same process %d shared %d\n", map->sameProcess, map->shared);
  struct connectMapMem *mem = map->mems+MCCL_NET_MAP_HOSTMEM;
  printf("Mem 0: Host mem (%x B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems+MCCL_NET_MAP_DEVMEM;
  printf("Mem 1: Vid  mem (%x B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems+MCCL_NET_MAP_SHARED_HOSTMEM;
  printf("Mem 2: Shared Host mem (%x B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems+MCCL_NET_MAP_SHARED_DEVMEM;
  printf("Mem 3: Shared Vid mem (%x B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  printf("SendMem -> Used %d Bank %d Offset %x, cpu %p gpu %p\n",
      map->offsets.sendMem & MCCL_NET_MAP_MASK_USED ? 1 : 0,
      MCCL_NET_MAP_OFFSET_BANK(map, sendMem), map->offsets.sendMem & MCCL_NET_MAP_MASK_OFFSET,
      MCCL_NET_MAP_GET_POINTER(map, cpu, sendMem), MCCL_NET_MAP_GET_POINTER(map, gpu, sendMem));
  printf("RecvMem -> Used %d Bank %d Offset %x, cpu %p gpu %p\n",
      map->offsets.recvMem & MCCL_NET_MAP_MASK_USED ? 1 : 0,
      MCCL_NET_MAP_OFFSET_BANK(map, recvMem), map->offsets.recvMem & MCCL_NET_MAP_MASK_OFFSET,
      MCCL_NET_MAP_GET_POINTER(map, cpu, recvMem), MCCL_NET_MAP_GET_POINTER(map, gpu, recvMem));
  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
    printf("Proto %d -> Used %d Bank %d Offset %x, cpu %p, gpu %p\n", p,
        map->offsets.buffs[p] & MCCL_NET_MAP_MASK_USED ? 1 : 0,
        MCCL_NET_MAP_OFFSET_BANK(map, buffs[p]), map->offsets.buffs[p] & MCCL_NET_MAP_MASK_OFFSET,
        MCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]), MCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]));
  }
  printf("End of dump\n");
  return mcclSuccess;
}

struct netSendConnectArgs {
  mcclNetHandle_t handle;
  mcclNetAttr_t netAttr;
};

struct netRecvConnectArgs {
  int proxyRank;
  mcclNetAttr_t netAttr;
};

static mcclResult_t sendConnect(struct mcclComm* comm, struct mcclConnect* connectInfo, int nranks, int rank, struct mcclConnector* send) {
  struct connectMap* map = (connectMap*) send->transportResources;
  void* opId;
  int recvUseGdr;

  memcpy(&recvUseGdr, (uint8_t*)connectInfo + sizeof(mcclNetHandle_t), sizeof(int));
  if (!recvUseGdr) send->conn.flags &= ~MCCL_DIRECT_NIC;

  // map isn't allocated thus this op hasn't been submitted yet
  if (!map) {
    // Setup device pointers
    MCCLCHECK(mcclCalloc(&map, 1));
    send->transportResources = map;
    opId = send;
    INFO(MCCL_PROXY, "sendConnect mcclProxyCallAsync opId=%p", opId);
    netSendConnectArgs args = { };
    memcpy(&args.handle, connectInfo, sizeof(mcclNetHandle_t));

    populateCommNetAttrs(comm, send, &args.netAttr);

    MCCLCHECK(mcclProxyCallAsync(comm, &send->proxyConn, mcclProxyMsgConnect, &args, sizeof(netSendConnectArgs), sizeof(struct connectMap), opId));
  } else {
    opId =  send;
  }

  mcclResult_t ret;
  ret = mcclPollProxyResponse(comm, &send->proxyConn, map, opId);
  if (ret != mcclSuccess) {
    if (ret != mcclInProgress) {
      free(map);
      send->transportResources = NULL;
    }
    return ret;
  }
  INFO(MCCL_PROXY, "sendConnect mcclPollProxyResponse opId=%p", opId);

  if (map->sameProcess && !mcclMuMemEnable()) {
    if (map->musaDev != comm->musaDev) {
      // Enable P2P access for Legacy IPC
      musaError_t err = musaDeviceEnablePeerAccess(map->musaDev, 0);
      if (err == musaErrorPeerAccessAlreadyEnabled) {
        musaGetLastError();
      } else if (err != musaSuccess) {
        WARN("failed to peer with device %d: %d %s", map->musaDev, err, musaGetErrorString(err));
        return mcclInternalError;
      }
    }
  } else if (!(map->sameProcess && map->musaDev == comm->musaDev)) {
    if (!map->sameProcess) MCCLCHECK(netMapShm(comm, &send->proxyConn, map->mems + MCCL_NET_MAP_HOSTMEM));
    if (map->mems[MCCL_NET_MAP_DEVMEM].size) {
      map->mems[MCCL_NET_MAP_DEVMEM].gpuPtr = NULL;
      MCCLCHECK(mcclP2pImportShareableBuffer(comm, send->proxyConn.rank,
                                             map->mems[MCCL_NET_MAP_DEVMEM].size,
                                             &map->mems[MCCL_NET_MAP_DEVMEM].ipcDesc,
                                             (void**)&map->mems[MCCL_NET_MAP_DEVMEM].gpuPtr));
      map->mems[MCCL_NET_MAP_DEVMEM].cpuPtr = NULL;
    }
    if (map->mems[MCCL_NET_MAP_SHARED_DEVMEM].size) {
      void** sharedDevMemPtr = comm->proxyState->sharedDevMems + send->proxyConn.tpLocalRank;
      if (*sharedDevMemPtr == NULL) {
        map->mems[MCCL_NET_MAP_SHARED_DEVMEM].gpuPtr = NULL;
        MCCLCHECK(mcclP2pImportShareableBuffer(comm, send->proxyConn.rank,
                                               map->mems[MCCL_NET_MAP_SHARED_DEVMEM].size,
                                               &map->mems[MCCL_NET_MAP_SHARED_DEVMEM].ipcDesc,
                                               sharedDevMemPtr));
      }
      map->mems[MCCL_NET_MAP_SHARED_DEVMEM].gpuPtr = (char*)(*sharedDevMemPtr);
      map->mems[MCCL_NET_MAP_SHARED_DEVMEM].cpuPtr = NULL;
    }
  }
  //MCCLCHECK(netDumpMap(map));

  struct mcclSendMem *sendMem = (struct mcclSendMem*) MCCL_NET_MAP_GET_POINTER(map, gpu, sendMem);
  void* gdcMem = map->mems[MCCL_NET_MAP_GDCMEM].gpuPtr;
  send->conn.head = gdcMem ? (uint64_t*)gdcMem : &sendMem->head;

  struct mcclRecvMem *recvMem = (struct mcclRecvMem*) MCCL_NET_MAP_GET_POINTER(map, gpu, recvMem);
  struct mcclRecvMem *recvMemCpu = (struct mcclRecvMem*) MCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
  // Use CPU pointer for initialization; fall back to GPU pointer if CPU pointer is NULL (sameProcess case)
  struct mcclRecvMem *recvMemInit = recvMemCpu ? recvMemCpu : recvMem;
  INFO(MCCL_NET, "sendConnect: sameProcess=%d recvMem=%p recvMemCpu=%p recvMemInit=%p cpuPtr=%p gpuPtr=%p",
       map->sameProcess, recvMem, recvMemCpu, recvMemInit,
       map->mems[MCCL_NET_MAP_HOSTMEM].cpuPtr, map->mems[MCCL_NET_MAP_HOSTMEM].gpuPtr);
  send->conn.tail = &recvMem->tail;
  send->conn.stepSize = comm->buffSizes[MCCL_PROTO_SIMPLE]/MCCL_STEPS;
  send->conn.connFifo = recvMem->connFifo;
  // Only fuse P2P buffers, continue to allocate dedicated buffers for ring/tree
  for (int i=0; i<MCCL_STEPS; i++) {
    recvMemInit->connFifo[i].offset = -1;
    recvMemInit->connFifo[i].mode = map->shared ? MCCL_MODE_OFFSET : MCCL_MODE_NORMAL;
  }

  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++)
    send->conn.buffs[p] = MCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]);

  if (send->proxyConn.sameProcess) {
    if (send->proxyConn.connection->netDeviceHandle) {
      send->conn.netDeviceHandle = *send->proxyConn.connection->netDeviceHandle;

      for (int p=0; p<MCCL_NUM_PROTOCOLS; p++)
        send->conn.mhandles[p] = send->proxyConn.connection->mhandles[p];
    }

    if (send->proxyConn.connection->needsProxyProgress) {
      send->proxyConn.proxyProgress = sendProxyProgress;
    } else {
      send->proxyConn.proxyProgress = NULL;
    }
  } else {
    send->proxyConn.proxyProgress = sendProxyProgress;
  }

  return mcclSuccess;
}

// Forward declare
static mcclResult_t recvProxyProgress(struct mcclProxyState* proxyState, struct mcclProxyArgs* args);

/* Connect to this peer */
static mcclResult_t recvConnect(struct mcclComm* comm, struct mcclConnect* connectInfo, int nranks, int rank, struct mcclConnector* recv) {
  struct connectMap* map = (connectMap*) recv->transportResources;
  void* opId;
  int sendUseGdr;

  memcpy(&sendUseGdr, (uint8_t*)connectInfo + sizeof(mcclNetHandle_t), sizeof(int));
  if (!sendUseGdr) recv->conn.flags &= ~MCCL_DIRECT_NIC;

  if (!map) {
    MCCLCHECK(mcclCalloc(&map, 1));
    recv->transportResources = map;
    // Use recv connector as unique identifier
    opId = recv;
    INFO(MCCL_PROXY, "recvConnect mcclProxyCallAsync opId=%p &recv->proxyConn=%p connectInfo=%p",
       opId, &recv->proxyConn, connectInfo);
    netRecvConnectArgs args = {0};
    args.proxyRank = *((int*)connectInfo);

    populateCommNetAttrs(comm, recv, &args.netAttr);

    MCCLCHECK(mcclProxyCallAsync(comm, &recv->proxyConn, mcclProxyMsgConnect, &args, sizeof(netRecvConnectArgs), sizeof(struct connectMap), opId));
  } else {
    opId = recv;
  }

  mcclResult_t ret;
  MCCLCHECK(ret = mcclPollProxyResponse(comm, &recv->proxyConn, map, opId));
  if (ret != mcclSuccess) {
    if (ret != mcclInProgress) {
      free(map);
      recv->transportResources = NULL;
    }
    return ret;
  }
  INFO(MCCL_PROXY, "recvConnect mcclPollProxyResponse opId=%p", opId);
  //MCCLCHECK(netDumpMap(map));

  struct mcclSendMem *sendMem = (struct mcclSendMem*) MCCL_NET_MAP_GET_POINTER(map, gpu, sendMem);
  recv->conn.head = &sendMem->head;

  struct mcclRecvMem *recvMem = (struct mcclRecvMem*) MCCL_NET_MAP_GET_POINTER(map, gpu, recvMem);
  struct mcclRecvMem *recvMemCpu = (struct mcclRecvMem*) MCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
  // Use CPU pointer for initialization; fall back to GPU pointer if CPU pointer is NULL (sameProcess case)
  struct mcclRecvMem *recvMemInit = recvMemCpu ? recvMemCpu : recvMem;
  void* gdcMem = map->mems[MCCL_NET_MAP_GDCMEM].gpuPtr;
  recv->conn.tail = gdcMem ? (uint64_t*)gdcMem : &recvMem->tail;
  recv->conn.stepSize = comm->buffSizes[MCCL_PROTO_SIMPLE]/MCCL_STEPS;
  recv->conn.connFifo = recvMem->connFifo;
  // Only fuse P2P buffers, continue to allocate dedicated buffers for ring/tree
  for (int i=0; i<MCCL_STEPS; i++) {
    recvMemInit->connFifo[i].mode = map->shared ? MCCL_MODE_OFFSET : MCCL_MODE_NORMAL;
  }

  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++)
    recv->conn.buffs[p] = MCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]);

  if (recv->proxyConn.sameProcess) {
    if (recv->proxyConn.connection->netDeviceHandle) {
      recv->conn.netDeviceHandle = *recv->proxyConn.connection->netDeviceHandle;

      for (int p=0; p<MCCL_NUM_PROTOCOLS; p++)
        recv->conn.mhandles[p] = recv->proxyConn.connection->mhandles[p];
    }

    if (recv->proxyConn.connection->needsProxyProgress) {
      recv->proxyConn.proxyProgress = recvProxyProgress;
    } else {
      recv->proxyConn.proxyProgress = NULL;
    }
  } else {
    recv->proxyConn.proxyProgress = recvProxyProgress;
  }

  return mcclSuccess;
}

static mcclResult_t sendFree(struct mcclConnector* send) {
  struct connectMap* map = (struct connectMap*)(send->transportResources);
  if (map) {
    int musaDev;
    MUSACHECK(musaGetDevice(&musaDev));
    if (map->musaDev != musaDev && map->mems[MCCL_NET_MAP_DEVMEM].size) {
      if (mcclMuMemEnable()) {
        // muMem API support
        MCCLCHECK(mcclP2pFreeShareableBuffer(&map->mems[MCCL_NET_MAP_DEVMEM].ipcDesc));
        MCCLCHECK(mcclMuMemFree(map->mems[MCCL_NET_MAP_DEVMEM].gpuPtr));
      } else {
        // Legacy MUSA IPC support
        MUSACHECK(musaIpcCloseMemHandle(map->mems[MCCL_NET_MAP_DEVMEM].gpuPtr));
      }
    }
    if (!map->sameProcess) {
      MCCLCHECK(mcclShmIpcClose(&map->mems[MCCL_NET_MAP_HOSTMEM].attachDesc));
    }
    free(map);
  }

  return mcclSuccess;
}

static mcclResult_t recvFree(struct mcclConnector* recv) {
  if (recv->transportResources) free(recv->transportResources);
  return mcclSuccess;
}

#define MCCL_SHARED_STEPS 16
static mcclResult_t sharedNetBuffersInit(struct mcclProxyState* proxyState, int musa, int tpLocalRank, int type, int sameProcess,
    int nChannels, char** gpuPtr, char** cpuPtr, int* size, mcclIpcDesc *ipcDesc) {
  if (musa == 0 && sameProcess == 0) {
      WARN("PXN should not use host buffers for data");
      return mcclInternalError;
  }
  struct mcclProxyProgressState* progressState = &proxyState->progressState;
  if (progressState->localPeers == NULL) {
    MCCLCHECK(mcclCalloc(&progressState->localPeers, proxyState->tpLocalnRanks));
  }
  struct mcclProxyPeer** localPeers = progressState->localPeers;
  if (localPeers[tpLocalRank] == NULL) {
    MCCLCHECK(mcclCalloc(localPeers + tpLocalRank, 1));
  }
  struct mcclProxyPeer* peer = localPeers[tpLocalRank];
  struct mcclProxySharedP2p* state = type == 0 ? &peer->send : &peer->recv;
  state->refcount++;
  if (state->size == 0) {
    state->size = nChannels * MCCL_SHARED_STEPS * proxyState->p2pChunkSize;
  }

  if (size) *size = state->size;

  if (musa && state->musaBuff == NULL) {
    if (sameProcess == 0 || mcclMuMemEnable()) {
      MCCLCHECK(mcclP2pAllocateShareableBuffer(state->size, 0, &state->ipcDesc, (void**)&state->musaBuff));
    } else {
      MCCLCHECK(mcclMusaCalloc(&state->musaBuff, state->size));
    }
  }
  if (!musa && state->hostBuff == NULL) {
    MCCLCHECK(mcclMusaHostCalloc(&state->hostBuff, state->size));
  }
  if (cpuPtr) *cpuPtr = musa ? state->musaBuff : state->hostBuff;
  if (gpuPtr) *gpuPtr = (cpuPtr && sameProcess) ? *cpuPtr : NULL;
  if (ipcDesc) memcpy(ipcDesc, &state->ipcDesc, sizeof(state->ipcDesc));
  return mcclSuccess;
}

static mcclResult_t sharedBuffersGet(struct mcclProxyState* proxyState, int channel, int slot, int* offset, size_t* size) {
  // Use different pools for different channels and also separate send/recv.
  int globalSlot = (channel*MCCL_SHARED_STEPS)+slot;
  *offset = proxyState->p2pChunkSize * globalSlot;
  if (size) *size = proxyState->p2pChunkSize;
  return mcclSuccess;
}

static mcclResult_t sharedNetBuffersDestroy(struct mcclProxyState* proxyState, int tpLocalRank, int type, struct mcclProxyConnection* connection) {
  if (proxyState->progressState.localPeers == NULL) MCCLCHECK(mcclInternalError);
  struct mcclProxyPeer* peer = proxyState->progressState.localPeers[tpLocalRank];
  if (peer == NULL) MCCLCHECK(mcclInternalError);
  struct mcclProxySharedP2p* state = type == 0 ? &peer->send : &peer->recv;
  if (state->size == 0) MCCLCHECK(mcclInternalError);
  if (mcclAtomicRefCountDecrement(&state->refcount) == 0) {
    if (state->musaBuff) {
      if (!connection->sameProcess || mcclMuMemEnable()) {
        MCCLCHECK(mcclP2pFreeShareableBuffer(&state->ipcDesc));
      }
      MCCLCHECK(mcclMusaFree(state->musaBuff));
    }
    if (state->hostBuff) MCCLCHECK(mcclMusaHostFree(state->hostBuff));
  }

  if (peer->send.refcount || peer->recv.refcount) return mcclSuccess;

  free(peer);
  proxyState->progressState.localPeers[tpLocalRank] = NULL;
  for (int r = 0; r < proxyState->tpLocalnRanks; r++) {
    if (proxyState->progressState.localPeers[r]) return mcclSuccess;
  }
  // All peers are freed, free array
  free(proxyState->progressState.localPeers);
  proxyState->progressState.localPeers = NULL;
  return mcclSuccess;
}

static mcclResult_t proxySharedInit(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, int nChannels) {
  MCCLCHECK(sharedNetBuffersInit(proxyState, 1, connection->tpLocalRank, 0, connection->sameProcess, nChannels, NULL, NULL, NULL, NULL));
  return mcclSuccess;
}

static mcclResult_t sendProxySetup(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct setupReq* req = (struct setupReq*) reqBuff;
  if (reqSize != sizeof(struct setupReq)) return mcclInternalError;

  struct sendNetResources* resources;
  MCCLCHECK(mcclCalloc(&resources, 1));
  connection->transportResources = resources;

  resources->tpRank = req->tpRank;
  resources->tpLocalRank = req->tpLocalRank;
  resources->tpRemoteRank = req->tpRemoteRank;
  resources->sameNode = req->sameNode;
  resources->netDev = req->netDev;
  resources->shared = connection->shared = req->shared;
  resources->useGdr = req->useGdr;
  resources->channelId = req->channelId;
  resources->connIndex = req->connIndex;
  mcclNetProperties_t props;
  MCCLCHECK(proxyState->mcclNet->getProperties(req->netDev, &props));
  /* DMA-BUF support */
  resources->useDmaBuf = resources->useGdr && proxyState->dmaBufSupport && (props.ptrSupport & MCCL_PTR_DMABUF);
  resources->maxRecvs = props.maxRecvs;
  resources->netDeviceVersion = props.netDeviceVersion;
  resources->netDeviceType = props.netDeviceType;

  /* point-to-point size limits*/
  resources->maxP2pBytes = props.maxP2pBytes;
  if((resources->maxP2pBytes <= 0) || (resources->maxP2pBytes > MCCL_MAX_NET_SIZE_BYTES)) {
    WARN("sendProxySetup: net plugin returned invalid value for maxP2pBytes %ld \
      [allowed range: %ld - %ld] \n", resources->maxP2pBytes, 0L, MCCL_MAX_NET_SIZE_BYTES);
    return mcclInternalError;
  }

  // We don't return any data
  if (respSize != 0) return mcclInternalError;
  *done = 1;
  return mcclSuccess;
}

static mcclResult_t recvProxySetup(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct setupReq* req = (struct setupReq*) reqBuff;
  if (reqSize != sizeof(struct setupReq)) return mcclInternalError;

  struct recvNetResources* resources;
  MCCLCHECK(mcclCalloc(&resources, 1));
  connection->transportResources = resources;

  resources->tpRank = req->tpRank;
  resources->tpLocalRank = req->tpLocalRank;
  resources->tpRemoteRank = req->tpRemoteRank;
  resources->netDev = req->netDev;
  resources->shared = connection->shared = req->shared;
  resources->useGdr = req->useGdr;
  resources->needFlush = req->needFlush;
  resources->channelId = req->channelId;
  resources->connIndex = req->connIndex;
  mcclNetProperties_t props;
  MCCLCHECK(proxyState->mcclNet->getProperties(req->netDev, &props));
  /* DMA-BUF support */
  resources->useDmaBuf = resources->useGdr && proxyState->dmaBufSupport && (props.ptrSupport & MCCL_PTR_DMABUF);
  resources->maxRecvs = props.maxRecvs;
  resources->netDeviceVersion = props.netDeviceVersion;
  resources->netDeviceType = props.netDeviceType;
  /* point-to-point size limits*/
  resources->maxP2pBytes = props.maxP2pBytes;
  if((resources->maxP2pBytes <= 0) || (resources->maxP2pBytes > MCCL_MAX_NET_SIZE_BYTES)) {
    WARN("recvProxySetup: net plugin returned invalid value for maxP2pBytes %ld \
      [allowed range: %ld - %ld] \n", resources->maxP2pBytes, 0L, MCCL_MAX_NET_SIZE_BYTES);
    return mcclInternalError;
  }

  if (respSize != sizeof(mcclNetHandle_t)) return mcclInternalError;
  MCCLCHECK(proxyState->mcclNet->listen(proxyState->netContext, req->netDev, respBuff, &resources->netListenComm));
  *done = 1;

  return mcclSuccess;
}

// This function embeds plugin-specific rules given the current versions
static mcclResult_t mcclNetGetDeviceHandle(mcclNetDeviceType type, int version, bool isRecv, mcclNetDeviceHandle_t** handle) {
  bool needsDeviceHandle  = false;

  if (type == MCCL_NET_DEVICE_UNPACK) {
    if (version == MCCL_NET_DEVICE_UNPACK_VERSION && isRecv) {
      needsDeviceHandle  = true;
    }
  }

  // Don't re-alloc netDeviceHandles
  if (needsDeviceHandle && (*handle == NULL)) {
    MCCLCHECK(mcclCalloc(handle, 1));
    (*handle)->netDeviceType = type;
    (*handle)->netDeviceVersion = version;
  } else if (!needsDeviceHandle) {
    *handle = NULL;
  }

  return mcclSuccess;
}

static mcclResult_t sendProxyConnect(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  if (reqSize != sizeof(netSendConnectArgs)) return mcclInternalError;
  mcclResult_t ret = mcclSuccess;
  netSendConnectArgs* req = (netSendConnectArgs*) reqBuff;

  setNetAttrs(proxyState, &req->netAttr);

  MCCLCHECK(mcclNetGetDeviceHandle(resources->netDeviceType, resources->netDeviceVersion, false /*isRecv*/, &resources->netDeviceHandle));
  if (resources->shared) {
    // Shared buffers
    struct mcclProxyProgressState* progressState = &proxyState->progressState;
    if (progressState->localPeers == NULL) {
      MCCLCHECK(mcclCalloc(&progressState->localPeers, proxyState->tpLocalnRanks));
    }
    struct mcclProxyPeer** localPeers = progressState->localPeers;
    if (localPeers[resources->tpLocalRank] == NULL) {
      MCCLCHECK(mcclCalloc(localPeers + resources->tpLocalRank, 1));
    }
    connection->proxyAppendPtr = localPeers[resources->tpLocalRank]->send.proxyAppend + resources->channelId;

    if (resources->maxRecvs > 1 && mcclParamNetSharedComms()) {
      // Connect or reuse connection for a netdev/remote rank.
      if (progressState->netComms[resources->netDev] == NULL) {
        MCCLCHECK(mcclCalloc(progressState->netComms + resources->netDev, proxyState->tpnRanks));
      }
      struct mcclSharedNetComms* comms = progressState->netComms[resources->netDev] + resources->tpRemoteRank;
      // let only one localrank connect to a tpRemoteRank to avoid duplicate connections
      if (comms->activeConnect[resources->channelId] == 0)
        comms->activeConnect[resources->channelId] = (resources->tpLocalRank + 1);
      if (comms->sendComm[resources->channelId] == NULL
          && comms->activeConnect[resources->channelId] == (resources->tpLocalRank + 1)) {
        ret = proxyState->mcclNet->connect(proxyState->netContext, resources->netDev, req->handle,
            comms->sendComm + resources->channelId, &resources->netDeviceHandle);
      }
      resources->netSendComm = comms->sendComm[resources->channelId];
      if (comms->sendComm[resources->channelId]) comms->sendRefCount[resources->channelId]++;
    } else {
      ret = proxyState->mcclNet->connect(proxyState->netContext, resources->netDev, req->handle, &resources->netSendComm, &resources->netDeviceHandle);
    }
  } else {
    // Connect to remote peer
    ret = proxyState->mcclNet->connect(proxyState->netContext, resources->netDev, req->handle, &resources->netSendComm, &resources->netDeviceHandle);
    connection->proxyAppendPtr = &connection->proxyAppend;
  }

  if (ret != mcclSuccess) {
    if (resources->netSendComm) proxyState->mcclNet->closeSend(resources->netSendComm);
    MCCLCHECK(ret);
  }
  if (resources->netSendComm == NULL) {
    *done = 0;
    return mcclInProgress;
  }
  printNetAttrs(&req->netAttr, "send connect");
  *done = 1;

  if (resources->netDeviceHandle) {
    connection->netDeviceHandle = resources->netDeviceHandle;
    connection->needsProxyProgress = connection->netDeviceHandle->needsProxyProgress;
  } else {
    connection->needsProxyProgress = 1;
  }

  // Create structures
  struct connectMap* map = &resources->map;
  map->sameProcess = connection->sameProcess;
  map->shared = resources->shared;
  MUSACHECK(musaGetDevice(&map->musaDev));

  if (resources->shared == 0) { // Only allocate dedicated buffers for ring/tree, not for p2p
    for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
      MCCL_NET_MAP_ADD_POINTER(map, 0, p!= MCCL_PROTO_LL && resources->useGdr ? 1 : 0, proxyState->buffSizes[p], buffs[p]);
      resources->buffSizes[p] = proxyState->buffSizes[p];
    }
  } else {
    // Get shared buffers
    int bank = resources->useGdr ? MCCL_NET_MAP_SHARED_DEVMEM : MCCL_NET_MAP_SHARED_HOSTMEM;
    struct connectMapMem* mapMem = map->mems+bank;
    MCCLCHECK(sharedNetBuffersInit(
          proxyState, resources->useGdr, resources->tpLocalRank, 0, map->sameProcess, proxyState->p2pnChannels,
          &mapMem->gpuPtr, &mapMem->cpuPtr, &mapMem->size, &mapMem->ipcDesc));
    resources->buffSizes[MCCL_PROTO_SIMPLE] = mapMem->size;

    if (proxyState->allocP2pNetLLBuffers) {
      MCCL_NET_MAP_ADD_POINTER(map, 0, 0 /*p == MCCL_PROTO_LL*/, proxyState->buffSizes[MCCL_PROTO_LL], buffs[MCCL_PROTO_LL]);
      resources->buffSizes[MCCL_PROTO_LL] = proxyState->buffSizes[MCCL_PROTO_LL];
    }

    MCCL_NET_MAP_ADD_POINTER(map, 1, resources->useGdr ? 1 : 0, mapMem->size, buffs[MCCL_PROTO_SIMPLE]);
  }

  MCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct mcclSendMem), sendMem);
  MCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct mcclRecvMem), recvMem);

  if (map->mems[MCCL_NET_MAP_DEVMEM].size) {
    if (resources->shared == 0) {
      if (!map->sameProcess || mcclMuMemEnable()) {
        ALIGN_SIZE(map->mems[MCCL_NET_MAP_DEVMEM].size, MUSA_IPC_MIN);
        MCCLCHECK(mcclP2pAllocateShareableBuffer(map->mems[MCCL_NET_MAP_DEVMEM].size, 0, &map->mems[MCCL_NET_MAP_DEVMEM].ipcDesc,
                                                 (void**)&map->mems[MCCL_NET_MAP_DEVMEM].gpuPtr));
      } else {
        MCCLCHECK(mcclMusaCalloc(&map->mems[MCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[MCCL_NET_MAP_DEVMEM].size));
      }
      map->mems[MCCL_NET_MAP_DEVMEM].cpuPtr = map->mems[MCCL_NET_MAP_DEVMEM].gpuPtr;
    }
  }
  if (map->sameProcess) {
    MCCLCHECK(mcclMusaHostCalloc(&map->mems[MCCL_NET_MAP_HOSTMEM].cpuPtr, map->mems[MCCL_NET_MAP_HOSTMEM].size));
    map->mems[MCCL_NET_MAP_HOSTMEM].gpuPtr = map->mems[MCCL_NET_MAP_HOSTMEM].cpuPtr;
  } else {
    MCCLCHECK(netCreateShm(proxyState, map->mems+MCCL_NET_MAP_HOSTMEM));
    void* sendMem = (void*)MCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
    void* recvMem = (void*)MCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
    memset(sendMem, 0, sizeof(struct mcclSendMem));
    memset(recvMem, 0, sizeof(struct mcclRecvMem));
  }
  if (mcclGdrCopy && map->sameProcess && mcclParamGdrCopySyncEnable()) {
    uint64_t *cpuPtr, *gpuPtr;
    MCCLCHECK(mcclGdrMusaCalloc(&cpuPtr, &gpuPtr, 1, &resources->gdrDesc));

    resources->gdcSync = cpuPtr;
    struct connectMapMem* gdcMem = map->mems+MCCL_NET_MAP_GDCMEM;
    gdcMem->cpuPtr = (char*)cpuPtr;
    gdcMem->gpuPtr = (char*)gpuPtr;
    gdcMem->size = sizeof(uint64_t); // sendMem->head
  }

  resources->sendMem = (struct mcclSendMem*) MCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
  resources->recvMem = (struct mcclRecvMem*) MCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);

  // Don't give credits yet in shared mode.
  (resources->gdcSync ? *resources->gdcSync : resources->sendMem->head) =
    (map->shared ? -MCCL_STEPS : 0);
  for (int i=0; i<MCCL_STEPS; i++) resources->recvMem->connFifo[i].size = -1;

  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
    resources->buffers[p] = MCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]);
    if (resources->buffers[p] == NULL || resources->buffSizes[p] == 0) {
      resources->mhandles[p] = NULL;
      connection->mhandles[p] = NULL;
      continue;
    }
#if MUSA_VERSION >= 39370
    /* DMA-BUF support */
    int type = MCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? MCCL_PTR_MUSA : MCCL_PTR_HOST;
    if (type == MCCL_PTR_MUSA && resources->useDmaBuf) {
      int dmabuf_fd = 0;
      MUCHECK(muMemGetHandleForAddressRange((void *)&dmabuf_fd, (MUdeviceptr)resources->buffers[p], resources->buffSizes[p], MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, getHandleForAddressRangeFlags(resources->useGdr)));
      MCCLCHECK(proxyState->mcclNet->regMrDmaBuf(resources->netSendComm, resources->buffers[p], resources->buffSizes[p], type, 0ULL, dmabuf_fd, &resources->mhandles[p]));
      (void)close(dmabuf_fd);
    } else // FALL-THROUGH to nv_peermem GDR path
#endif
    {
      MCCLCHECK(proxyState->mcclNet->regMr(resources->netSendComm, resources->buffers[p], resources->buffSizes[p], MCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? MCCL_PTR_MUSA : MCCL_PTR_HOST, &resources->mhandles[p]));
    }

    // Copy the mhandle dptr, if implemented
    if (resources->netDeviceHandle && proxyState->mcclNet->getDeviceMr)
      MCCLCHECK(proxyState->mcclNet->getDeviceMr(resources->netSendComm, resources->mhandles[p], &connection->mhandles[p]));
  }

  //MCCLCHECK(netDumpMap(map));
  if (respSize != sizeof(struct connectMap)) return mcclInternalError;
  memcpy(respBuff, map, sizeof(struct connectMap));
  return mcclSuccess;
}

static mcclResult_t recvProxyConnect(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  if (reqSize != sizeof(netRecvConnectArgs)) return mcclInternalError;
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  netRecvConnectArgs* req = (netRecvConnectArgs*) reqBuff;
  resources->tpRemoteProxyRank = req->proxyRank;
  mcclResult_t ret = mcclSuccess;

  setNetAttrs(proxyState, &req->netAttr);

  MCCLCHECK(mcclNetGetDeviceHandle(resources->netDeviceType, resources->netDeviceVersion, true /*isRecv*/, &resources->netDeviceHandle));
  // Finish connection establishment from remote peer
  if (resources->shared) {
    // Shared buffers
    struct mcclProxyProgressState* progressState = &proxyState->progressState;
    if (progressState->localPeers == NULL) {
      MCCLCHECK(mcclCalloc(&progressState->localPeers, proxyState->tpLocalnRanks));
    }
    struct mcclProxyPeer** localPeers = progressState->localPeers;
    if (localPeers[resources->tpLocalRank] == NULL) {
      MCCLCHECK(mcclCalloc(localPeers + resources->tpLocalRank, 1));
    }
    connection->proxyAppendPtr = localPeers[resources->tpLocalRank]->recv.proxyAppend + resources->channelId;

    if (resources->maxRecvs > 1 && mcclParamNetSharedComms()) {
      // Connect or reuse connection for a netdev/remote rank.
      if (progressState->netComms[resources->netDev] == NULL) {
        MCCLCHECK(mcclCalloc(progressState->netComms + resources->netDev, proxyState->tpnRanks));
      }
      struct mcclSharedNetComms* comms = progressState->netComms[resources->netDev] + resources->tpRemoteProxyRank;
      // reuse handle to for netdev/remote rank to avoid duplicate connections
      if (comms->activeAccept[resources->channelId] == 0)
        comms->activeAccept[resources->channelId] = (resources->tpLocalRank + 1);
      //try connecting while comm is null
      if (comms->recvComm[resources->channelId] == NULL
         && comms->activeAccept[resources->channelId] == (resources->tpLocalRank + 1)) {
        ret = proxyState->mcclNet->accept(resources->netListenComm,
            comms->recvComm+resources->channelId, &resources->netDeviceHandle);
      }
      resources->netRecvComm = comms->recvComm[resources->channelId];
      if (comms->recvComm[resources->channelId]) comms->recvRefCount[resources->channelId]++;
    } else {
      ret = proxyState->mcclNet->accept(resources->netListenComm, &resources->netRecvComm, &resources->netDeviceHandle);
    }
  } else {
    // Connect to remote peer
    ret = proxyState->mcclNet->accept(resources->netListenComm, &resources->netRecvComm, &resources->netDeviceHandle);
    connection->proxyAppendPtr = &connection->proxyAppend;
  }

  MCCLCHECK(ret);
  if (resources->netRecvComm == NULL) {
    *done = 0;
    return mcclInProgress;
  }
  printNetAttrs(&req->netAttr, "recv connect");
  *done = 1;

  if (resources->netDeviceHandle) {
    connection->netDeviceHandle = resources->netDeviceHandle;
    connection->needsProxyProgress = connection->netDeviceHandle->needsProxyProgress;
  } else {
    connection->needsProxyProgress = 1;
  }

  MCCLCHECK(proxyState->mcclNet->closeListen(resources->netListenComm));

  // Create structures
  struct connectMap* map = &resources->map;
  map->sameProcess = connection->sameProcess;
  if (map->sameProcess == 0) return mcclInternalError; // We don't support remote proxy for recv
  map->shared = resources->shared;

  if (resources->shared == 0) { // Only allocate dedicated buffers for ring/tree, not for p2p
    for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
      MCCL_NET_MAP_ADD_POINTER(map, 0, resources->useGdr ? 1 : 0, proxyState->buffSizes[p], buffs[p]);
      resources->buffSizes[p] = proxyState->buffSizes[p];
    }
  } else {
    // Get shared buffers
    int bank = resources->useGdr ? MCCL_NET_MAP_SHARED_DEVMEM : MCCL_NET_MAP_SHARED_HOSTMEM;
    struct connectMapMem* mapMem = map->mems+bank;
    MCCLCHECK(sharedNetBuffersInit(
          proxyState, resources->useGdr, resources->tpLocalRank, 1, 1, proxyState->p2pnChannels,
          &mapMem->gpuPtr, &mapMem->cpuPtr, &mapMem->size, NULL));
    resources->buffSizes[MCCL_PROTO_SIMPLE] = mapMem->size;
    MCCL_NET_MAP_ADD_POINTER(map, 1, resources->useGdr ? 1 : 0, mapMem->size, buffs[MCCL_PROTO_SIMPLE]);
  }

  MCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct mcclSendMem), sendMem);
  MCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct mcclRecvMem), recvMem);

  if (proxyState->allocP2pNetLLBuffers) {
    MCCL_NET_MAP_ADD_POINTER(map, 0, 0 /*devMem*/, proxyState->buffSizes[MCCL_PROTO_LL], buffs[MCCL_PROTO_LL]);
    resources->buffSizes[MCCL_PROTO_LL] = proxyState->buffSizes[MCCL_PROTO_LL];
  }

  if (map->mems[MCCL_NET_MAP_DEVMEM].size) {
    if (resources->shared == 0) {
      if (mcclMuMemEnable()) {
        MCCLCHECK(mcclP2pAllocateShareableBuffer(map->mems[MCCL_NET_MAP_DEVMEM].size, 0, &map->mems[MCCL_NET_MAP_DEVMEM].ipcDesc,
                                                 (void**)&map->mems[MCCL_NET_MAP_DEVMEM].gpuPtr));
      } else {
        MCCLCHECK(mcclMusaCalloc(&map->mems[MCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[MCCL_NET_MAP_DEVMEM].size));
      }
      map->mems[MCCL_NET_MAP_DEVMEM].cpuPtr = map->mems[MCCL_NET_MAP_DEVMEM].gpuPtr;
    }
  }
  MCCLCHECK(mcclMusaHostCalloc(&map->mems[MCCL_NET_MAP_HOSTMEM].cpuPtr, map->mems[MCCL_NET_MAP_HOSTMEM].size));
  map->mems[MCCL_NET_MAP_HOSTMEM].gpuPtr = map->mems[MCCL_NET_MAP_HOSTMEM].cpuPtr;
  if (mcclGdrCopy && map->sameProcess) {
    uint64_t *cpuPtr, *gpuPtr;
    MCCLCHECK(mcclGdrMusaCalloc(&cpuPtr, &gpuPtr, 2, &resources->gdrDesc));

    if (mcclParamGdrCopySyncEnable()) {
      resources->gdcSync = cpuPtr;
      struct connectMapMem* gdcMem = map->mems+MCCL_NET_MAP_GDCMEM;
      gdcMem->cpuPtr = (char*)cpuPtr;
      gdcMem->gpuPtr = (char*)gpuPtr;
      gdcMem->size = sizeof(uint64_t);
    }
    if (mcclParamGdrCopyFlushEnable()) resources->gdcFlush = cpuPtr + 1;
  }

  resources->sendMem = (struct mcclSendMem*) MCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
  resources->recvMem = (struct mcclRecvMem*) MCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
  for (int i = 0; i < MCCL_STEPS; i++) resources->recvMem->connFifo[i].size = -1;
  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
    resources->buffers[p] = MCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]);
    if (resources->buffers[p] == NULL || resources->buffSizes[p] == 0) {
      resources->mhandles[p] = NULL;
      connection->mhandles[p] = NULL;
      continue;
    }
#if MUSA_VERSION >= 39370
    /* DMA-BUF support */
    int type = MCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? MCCL_PTR_MUSA : MCCL_PTR_HOST;
    if (type == MCCL_PTR_MUSA && resources->useDmaBuf) {
      int dmabuf_fd = 0;
      MUCHECK(muMemGetHandleForAddressRange((void *)&dmabuf_fd, (MUdeviceptr)resources->buffers[p], resources->buffSizes[p], MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, getHandleForAddressRangeFlags(resources->useGdr)));
      MCCLCHECK(proxyState->mcclNet->regMrDmaBuf(resources->netRecvComm, resources->buffers[p], resources->buffSizes[p], type, 0ULL, dmabuf_fd, &resources->mhandles[p]));
      (void)close(dmabuf_fd);
    } else // FALL-THROUGH to nv_peermem GDR path
#endif
    {
      MCCLCHECK(proxyState->mcclNet->regMr(resources->netRecvComm, resources->buffers[p], resources->buffSizes[p], MCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? MCCL_PTR_MUSA : MCCL_PTR_HOST, &resources->mhandles[p]));
    }

    // Copy the mhandle dptr
    if (resources->netDeviceType != MCCL_NET_DEVICE_HOST && proxyState->mcclNet->getDeviceMr)
      MCCLCHECK(proxyState->mcclNet->getDeviceMr(resources->netRecvComm, resources->mhandles[p], &connection->mhandles[p]));
  }

  //MCCLCHECK(netDumpMap(map));
  if (respSize != sizeof(struct connectMap)) return mcclInternalError;
  memcpy(respBuff, map, sizeof(struct connectMap));
  return mcclSuccess;
}

static mcclResult_t sendProxyFree(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState) {
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  if (connection->state == connSharedInitialized) { // NVB Preconnect
    MCCLCHECK(sharedNetBuffersDestroy(proxyState, connection->tpLocalRank, 0, connection));
    return mcclSuccess;
  }

  if (connection->state == connConnected) {
    for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
      if (resources->buffers[p]) {
        MCCLCHECK(proxyState->mcclNet->deregMr(resources->netSendComm, resources->mhandles[p]));
      }
    }
    struct connectMapMem* mems = resources->map.mems;
    if (resources->map.sameProcess) {
      MCCLCHECK(mcclMusaHostFree(mems[MCCL_NET_MAP_HOSTMEM].cpuPtr));
    } else {
      MCCLCHECK(mcclShmIpcClose(&mems[MCCL_NET_MAP_HOSTMEM].createDesc));
    }
    MCCLCHECK(mcclMusaFree(mems[MCCL_NET_MAP_DEVMEM].cpuPtr));
    if (!resources->map.sameProcess || mcclMuMemEnable()) {
      // muMem API support
      if (mems[MCCL_NET_MAP_DEVMEM].size) {
        MCCLCHECK(mcclP2pFreeShareableBuffer(&mems[MCCL_NET_MAP_DEVMEM].ipcDesc));
      }
    }
    if (mems[MCCL_NET_MAP_GDCMEM].cpuPtr) MCCLCHECK(mcclGdrMusaFree(resources->gdrDesc));
    if (resources->shared) {
      MCCLCHECK(sharedNetBuffersDestroy(proxyState, resources->tpLocalRank, 0, connection));
      if (resources->maxRecvs > 1 && mcclParamNetSharedComms()) {
        struct mcclSharedNetComms* comms = proxyState->progressState.netComms[resources->netDev]+resources->tpRemoteRank;
        comms->sendRefCount[resources->channelId]--;
        if (comms->sendRefCount[resources->channelId] == 0) MCCLCHECK(proxyState->mcclNet->closeSend(comms->sendComm[resources->channelId]));
      } else {
        MCCLCHECK(proxyState->mcclNet->closeSend(resources->netSendComm));
      }
    } else {
      MCCLCHECK(proxyState->mcclNet->closeSend(resources->netSendComm));
    }
  }

  if (resources) free(resources);
  return mcclSuccess;
}

static mcclResult_t recvProxyFree(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState) {
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  if (connection->state == connSharedInitialized) { // NVB Preconnect
    MCCLCHECK(sharedNetBuffersDestroy(proxyState, connection->tpLocalRank, 1, connection));
    return mcclSuccess;
  }

  if (connection->state == connConnected) {
    for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
      if (resources->buffers[p]) {
        MCCLCHECK(proxyState->mcclNet->deregMr(resources->netRecvComm, resources->mhandles[p]));
      }
    }
    struct connectMapMem* mems = resources->map.mems;
    MCCLCHECK(mcclMusaHostFree(mems[MCCL_NET_MAP_HOSTMEM].cpuPtr));
    MCCLCHECK(mcclMusaFree(mems[MCCL_NET_MAP_DEVMEM].cpuPtr));
    if (!resources->map.sameProcess || mcclMuMemEnable()) {
      // muMem API support
      if (mems[MCCL_NET_MAP_DEVMEM].size) {
        MCCLCHECK(mcclP2pFreeShareableBuffer(&mems[MCCL_NET_MAP_DEVMEM].ipcDesc));
      }
    }
    if (mems[MCCL_NET_MAP_GDCMEM].cpuPtr) MCCLCHECK(mcclGdrMusaFree(resources->gdrDesc));
    if (resources->shared) {
      MCCLCHECK(sharedNetBuffersDestroy(proxyState, resources->tpLocalRank, 1, connection));
      if (resources->maxRecvs > 1 && mcclParamNetSharedComms()) {
        struct mcclSharedNetComms* comms = proxyState->progressState.netComms[resources->netDev] + resources->tpRemoteProxyRank;
        comms->recvRefCount[resources->channelId]--;
        if (comms->recvRefCount[resources->channelId] == 0) MCCLCHECK(proxyState->mcclNet->closeRecv(comms->recvComm[resources->channelId]));
      } else {
        MCCLCHECK(proxyState->mcclNet->closeRecv(resources->netRecvComm));
      }
    } else {
      MCCLCHECK(proxyState->mcclNet->closeRecv(resources->netRecvComm));
    }
  }

  if (resources) free(resources);
  return mcclSuccess;
}

static_assert(MCCL_STEPS <= MCCL_NET_MAX_REQUESTS, "Not enough net requests to cover for steps");

static mcclResult_t getRegisteredSendAddr(struct mcclProxySubArgs* sub, struct mcclProxyArgs* args, uint64_t step, int fifoSize, void** buff, size_t* sendSize) {
  if (sub->regAddrMode == mcclProxyRegAddrRing) {
    if (sub->ringAlgo == nullptr) {
      WARN("NET: registered ring send has no address algorithm (pattern %d, coll %d)", args->pattern, args->coll);
      return mcclInternalError;
    }
    sub->ringAlgo->getNextSendAddr(step, (uint8_t**)buff, sendSize, &sub->sendMhandle);
  } else if (sub->regAddrMode == mcclProxyRegAddrLinearP2p) {
    // Registered P2P buffers are linearized in MCCL_MAX_NET_SIZE chunks.
    if (args->pattern != mcclPatternSend || sub->sendbuff == nullptr || sub->nbytes <= 0) {
      WARN("NET: registered P2P send has invalid pattern/address/size (pattern %d, sendbuff %p, nbytes %zd)", args->pattern, sub->sendbuff, sub->nbytes);
      return mcclInternalError;
    }
    if (step > SIZE_MAX / MCCL_MAX_NET_SIZE) {
      WARN("NET: registered P2P send step %" PRIu64 " overflows address computation", step);
      return mcclInternalError;
    }
    size_t offset = (size_t)step * MCCL_MAX_NET_SIZE;
    if (offset >= (size_t)sub->nbytes) {
      WARN("NET: registered P2P send step %" PRIu64 " exceeds buffer size %zd", step, sub->nbytes);
      return mcclInternalError;
    }
    *buff = (char*)sub->sendbuff + offset;
    *sendSize = std::min<size_t>(MCCL_MAX_NET_SIZE, (size_t)sub->nbytes - offset);
  } else {
    WARN("NET: registered send has no address mode (mode %d, pattern %d, coll %d)", sub->regAddrMode, args->pattern, args->coll);
    return mcclInternalError;
  }

  if (fifoSize < 0) {
    WARN("NET: registered send has invalid fifo size %d", fifoSize);
    return mcclInternalError;
  }
  if (*sendSize != (size_t)fifoSize) {
    WARN("NET: registered send size mismatch: calculated %zu, fifo %d", *sendSize, fifoSize);
    return mcclInternalError;
  }
  return mcclSuccess;
}

static mcclResult_t getRegisteredRecvAddr(struct mcclProxySubArgs* sub, struct mcclProxyArgs* args, uint64_t step, void** ptr, size_t* size) {
  if (sub->regAddrMode == mcclProxyRegAddrRing) {
    if (sub->ringAlgo == nullptr) {
      WARN("NET: registered ring receive has no address algorithm (pattern %d, coll %d)", args->pattern, args->coll);
      return mcclInternalError;
    }
    size_t recvSize;
    size_t* recvSizePtr = size ? &recvSize : nullptr;
    sub->ringAlgo->getNextRecvAddr(step, (uint8_t**)ptr, recvSizePtr, &sub->recvMhandle);
    if (size) *size = recvSize;
  } else if (sub->regAddrMode == mcclProxyRegAddrLinearP2p) {
    // Registered P2P buffers are linearized in MCCL_MAX_NET_SIZE chunks.
    if (args->pattern != mcclPatternRecv || sub->recvbuff == nullptr || sub->nbytes <= 0) {
      WARN("NET: registered P2P receive has invalid pattern/address/size (pattern %d, recvbuff %p, nbytes %zd)", args->pattern, sub->recvbuff, sub->nbytes);
      return mcclInternalError;
    }
    if (step > SIZE_MAX / MCCL_MAX_NET_SIZE) {
      WARN("NET: registered P2P receive step %" PRIu64 " overflows address computation", step);
      return mcclInternalError;
    }
    size_t offset = (size_t)step * MCCL_MAX_NET_SIZE;
    if (offset >= (size_t)sub->nbytes) {
      WARN("NET: registered P2P receive step %" PRIu64 " exceeds buffer size %zd", step, sub->nbytes);
      return mcclInternalError;
    }
    *ptr = (char*)sub->recvbuff + offset;
    if (size) *size = std::min<size_t>(MCCL_MAX_NET_SIZE, (size_t)sub->nbytes - offset);
  } else {
    WARN("NET: registered receive has no address mode (mode %d, pattern %d, coll %d)", sub->regAddrMode, args->pattern, args->coll);
    return mcclInternalError;
  }
  return mcclSuccess;
}

static mcclResult_t sendProxyProgress(struct mcclProxyState* proxyState, struct mcclProxyArgs* args) {
  int checkedNetAttr = 0;
  if (args->state == mcclProxyOpReady) {
    for (int s=0; s<args->nsubs; s++) {
      struct mcclProxySubArgs* sub = args->subs+s;
      struct sendNetResources* resources = (struct sendNetResources*) (sub->connection->transportResources);
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      // Set step base for next op
      resources->step = sub->base + sub->nsteps;
      sub->posted = sub->transmitted = sub->done = 0;
      mcclProfilerRecordProxyOpEventState(s, args, mcclProfilerProxyOpInProgress_v4);
      if (!sub->reg)
        sub->sendMhandle = resources->mhandles[args->protocol];
    }
    args->state = mcclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == mcclProxyOpProgress) {
    int p = args->protocol;
    int maxDepth = std::min(MCCL_STEPS, MCCL_SHARED_STEPS/args->nsubs);
    for (int s=0; s<args->nsubs; s++) {
      struct mcclProxySubArgs* sub = args->subs+s;
      int postedStepId = sub->posted;
      int transmittedStepId = sub->transmitted;
      int doneStepId = sub->done;
      if (sub->done == sub->nsteps) continue;
      struct sendNetResources* resources = (struct sendNetResources*) (sub->connection->transportResources);
      volatile struct mcclConnFifo* connFifo = (volatile struct mcclConnFifo*)resources->recvMem->connFifo;
      int stepSize = resources->buffSizes[p] / MCCL_STEPS;
      char* localBuff = MCCL_NET_MAP_GET_POINTER(&resources->map, cpu, buffs[p]);
      // Post buffers to the GPU
      if (sub->posted < sub->nsteps && sub->posted < sub->done + maxDepth) {
        mcclProfilerStartSendProxyStepEvent(s, args, postedStepId);
        int buffSlot = (sub->base+sub->posted)%MCCL_STEPS;
        if (resources->shared) {
          if (!sub->reg) {
            int sharedBuffSlot = sub->posted%maxDepth;
            int offset;
            MCCLCHECK(sharedBuffersGet(proxyState, sub->channelId, sharedBuffSlot*args->nsubs+s, &offset, NULL));
            resources->recvMem->connFifo[buffSlot].offset = offset;
            __sync_synchronize();
          }
          volatile uint64_t* sendHead = resources->gdcSync ? resources->gdcSync : &resources->sendMem->head;
          sub->posted += args->sliceSteps;
          *sendHead = sub->base + sub->posted - MCCL_STEPS;
          if (resources->gdcSync) wc_store_fence(); // Flush out WC write
        } else {
          sub->posted += args->sliceSteps;
        }
        mcclProfilerRecordProxyStepEventState(s, args, postedStepId, mcclProfilerProxyStepSendGPUWait);
        args->idle = 0;
        continue;
      }
      // Check whether we received data from the GPU and send it to the network
      int sendWindow = MCCL_STEPS;
      if (!resources->sameNode && sub->collAPI == mcclFuncGather && p == MCCL_PROTO_SIMPLE) {
        sendWindow = std::min(kGatherNetTxWindow, MCCL_STEPS);
      }
      if (sub->transmitted < sub->posted && sub->transmitted < sub->done + sendWindow) {
        int buffSlot = (sub->base+sub->transmitted)%MCCL_STEPS;
        volatile uint64_t* recvTail = &resources->recvMem->tail;
        uint64_t tail = sub->base + sub->transmitted;
        if (connFifo[buffSlot].size != -1 && (*recvTail > tail || p == MCCL_PROTO_LL)) {
          // We have something to receive, let's check if it's completely ready.
          int size = connFifo[buffSlot].size;
          bool shared = (p == MCCL_PROTO_SIMPLE) && resources->shared;
          char* buff = shared ? localBuff+connFifo[buffSlot].offset : localBuff+buffSlot*stepSize;
          int ready = 1;
          if (p == MCCL_PROTO_LL128) {
            ready = resources->useGdr;
            if (!ready) {
              // When data is in sysmem, we need to wait until all flags are correct since the GPU only
              // called threadfence()
              uint64_t flag = sub->base+sub->transmitted+1;
              int nFifoLines = DIVUP(connFifo[buffSlot].size, sizeof(uint64_t)*MCCL_LL128_LINEELEMS);
              volatile uint64_t* lines = (volatile uint64_t*)buff;
              ready = 1;
              for (int i=0; i<nFifoLines; i++) {
                if (lines[i*MCCL_LL128_LINEELEMS+MCCL_LL128_DATAELEMS] != flag) { ready = 0; break; }
              }
            }
          } else if (p == MCCL_PROTO_LL) {
            uint32_t flag = MCCL_LL_FLAG(sub->base+sub->transmitted+1);
            int nFifoLines = DIVUP(size, sizeof(union mcclLLFifoLine));
            union mcclLLFifoLine* lines = (union mcclLLFifoLine*)buff;
            for (int i=0; i<nFifoLines; i++) {
              volatile uint32_t *f1 = &lines[i].flag1;
              volatile uint32_t *f2 = &lines[i].flag2;
              if (f1[0] != flag || f2[0] != flag) { ready = 0; break; }
            }
          } else if (p == MCCL_PROTO_SIMPLE) {
            if (resources->shared) {
              if (sub->reg) {
                size_t sendSize;
                MCCLCHECK(getRegisteredSendAddr(sub, args, sub->transmitted, size, (void**)&buff, &sendSize));
              } else {
                buff = localBuff + resources->recvMem->connFifo[buffSlot].offset;
              }
            } else if (sub->reg) {
              size_t sendSize;
              MCCLCHECK(getRegisteredSendAddr(sub, args, sub->transmitted, size, (void**)&buff, &sendSize));
            }
          }
          if (ready) {
            mcclProfilerRecordProxyStepEventState(s, args, transmittedStepId, mcclProfilerProxyStepSendPeerWait_v4);
            // Data is ready, try to send.
            // Coverity complains about the size here as pointing to an out-of-scope temporary.  Which is nonsense,
            // since size is a plain integer.
            // coverity[use_invalid:FALSE]
            void* phandle = &sub->pHandles[DIVUP(transmittedStepId, args->sliceSteps)%MCCL_STEPS];
            if (!checkedNetAttr++)
              setXferNetAttrs(proxyState, args, 1);
            MCCLCHECK(proxyState->mcclNet->isend(resources->netSendComm, buff, size, resources->tpRank, sub->sendMhandle, phandle, sub->requests+buffSlot));
            if (sub->requests[buffSlot] != NULL) {
              TRACE(MCCL_NET, "sendProxy [%ld/%d/%d] Isend posted, req %p, buff %p, size %d, proto %d, myRank %d, channelId %d, mhandle %p", sub->transmitted, buffSlot, sub->nsteps, sub->requests[buffSlot], buff, size, p, proxyState->tpRank, sub->channelId, sub->sendMhandle);
              sub->transSize = size;
              sub->transmitted += args->sliceSteps;
              mcclProfilerRecordProxyStepEventState(s, args, transmittedStepId, mcclProfilerProxyStepSendWait);
              args->idle = 0;
              continue;
            }
          }
        }
      }
      // Check whether the network has completed some send operations.
      if (sub->done < sub->transmitted) {
        int done;
        int size;
        int buffSlot = (sub->base+sub->done)%MCCL_STEPS;
        mcclResult_t testResult = proxyState->mcclNet->test(sub->requests[buffSlot], &done, &size);
        if (testResult != mcclSuccess) {
          __atomic_store_n(&sub->connection->asyncResult, testResult, __ATOMIC_RELEASE);
          return testResult;
        }
        if (done) {
          // Make sure size is reset to -1 before we update the head.
          connFifo[buffSlot].size = -1;
          __sync_synchronize();
          TRACE(MCCL_NET, "sendProxy [%ld/%d/%d] request %p done", sub->done, buffSlot, sub->nsteps, sub->requests[buffSlot]);
          sub->done += args->sliceSteps;
          mcclProfilerStopProxyStepEvent(s, args, doneStepId);

          if (resources->shared == 0) {
            volatile uint64_t* sendHead = resources->gdcSync ? resources->gdcSync : &resources->sendMem->head;
            *sendHead = sub->base + sub->done;
            if (resources->gdcSync) wc_store_fence(); // Flush out WC write
          }
          args->idle = 0;
          if (sub->done == sub->nsteps) {
            args->done++;
            if (sub->ringAlgo && sub->ringAlgo->decRefCount() == 0) delete sub->ringAlgo;
            sub->ringAlgo = NULL;
          }
        }
      }
    }
    if (args->done == args->nsubs) {
      for (int s=0; s<args->nsubs; s++) {
        mcclProfilerStopProxyOpEvent(s, args);
      }
      args->state = mcclProxyOpNone;
    }
  }
  return mcclSuccess;
}

static mcclResult_t recvProxyProgress(struct mcclProxyState* proxyState, struct mcclProxyArgs* args) {
  int checkedNetAttr = 0;
  if (args->state == mcclProxyOpReady) {
    // Initialize subs and group them by same recvComm.
    void* recvComm;
    int groupSize = 0;
    int maxRecvs = 1;
    for (int s=0; s<args->nsubs; s++) {
      struct mcclProxySubArgs* sub = args->subs+s;
      if (groupSize == maxRecvs) {
        groupSize = 0;
      } else if (s>0) { // Find next sub with the same recvComm
        int next;
        for (next=s; next<args->nsubs; next++) {
          struct recvNetResources* nextRes = (struct recvNetResources*) (args->subs[next].connection->transportResources);
          if (nextRes->netRecvComm == recvComm) break;
        }
        if (next == args->nsubs) { // Not found
          groupSize = 0;
        } else if (s != next) { // We found a sub later with the same recvComm ; swap subs
          struct mcclProxySubArgs temp;
          memcpy(&temp, sub, sizeof(struct mcclProxySubArgs));
          memcpy(sub, args->subs+next, sizeof(struct mcclProxySubArgs));
          memcpy(args->subs+next, &temp, sizeof(struct mcclProxySubArgs));
        }
      }
      groupSize++;
      struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
      maxRecvs = resources->maxRecvs;
      recvComm = resources->netRecvComm;
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      // Set step base for next op
      resources->step = sub->base + sub->nsteps;
      sub->posted = sub->received = sub->transmitted = sub->done = 0;
      sub->regBufferReady = 0;
      for (int i=0; i<groupSize; i++) sub[-i].groupSize = groupSize;
      mcclProfilerRecordProxyOpEventState(s, args, mcclProfilerProxyOpInProgress_v4);
      if (!sub->reg)
        sub->recvMhandle = resources->mhandles[args->protocol];
    }
    args->state = mcclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == mcclProxyOpProgress) {
    int p = args->protocol;
    int maxDepth = std::min(MCCL_STEPS, MCCL_SHARED_STEPS/args->nsubs);
    for (int s=0; s<args->nsubs; s+=args->subs[s].groupSize) {
      struct mcclProxySubArgs* subGroup = args->subs+s;
      int subCount = 0;
      void* ptrs[MCCL_PROXY_MAX_SUBS];
      size_t sizes[MCCL_PROXY_MAX_SUBS];
      int tags[MCCL_PROXY_MAX_SUBS];
      void* mhandles[MCCL_PROXY_MAX_SUBS];
      void* phandles[MCCL_PROXY_MAX_SUBS];
      for (int i=0; i<subGroup->groupSize; i++) {
        struct mcclProxySubArgs* sub = subGroup + i;
        int postedStepId = sub->posted;
        if (sub->posted < sub->nsteps) {
          if (sub->posted >= sub->done + maxDepth) { subCount = 0; break; }
          mcclProfilerStartRecvProxyStepEvent(s+i, args, postedStepId);
          struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
          int stepSize = resources->buffSizes[p] / MCCL_STEPS;
          char* localBuff = MCCL_NET_MAP_GET_POINTER(&resources->map, cpu, buffs[p]);
          int buffSlot = (sub->base+sub->posted)%MCCL_STEPS;
          volatile struct mcclConnFifo* connFifo = (volatile struct mcclConnFifo*)resources->recvMem->connFifo;
          if (p == MCCL_PROTO_SIMPLE) {
            if (resources->shared) {
              if (sub->reg) {
                // Wait until MUSA kernel has started before we access the user buffer directly.
                if (!sub->regBufferReady && connFifo[sub->base % MCCL_STEPS].size == -1) continue;
                sub->regBufferReady = 1;
                MCCLCHECK(getRegisteredRecvAddr(sub, args, sub->posted, &ptrs[subCount], &sizes[subCount]));
              } else {
                int sharedBuffSlot = sub->posted % maxDepth;
                int offset;
                MCCLCHECK(sharedBuffersGet(proxyState, sub->channelId, sharedBuffSlot * args->nsubs + s + i, &offset, sizes + subCount));
                connFifo[buffSlot].offset = offset;
                ptrs[subCount] = localBuff + offset;
              }
            } else {
              if (sub->reg) {
                if (!sub->regBufferReady && connFifo[sub->base % MCCL_STEPS].size == -1) continue;
                sub->regBufferReady = 1;
                MCCLCHECK(getRegisteredRecvAddr(sub, args, sub->posted, &ptrs[subCount], &sizes[subCount]));
              } else {
                ptrs[subCount] = localBuff + buffSlot * stepSize;
                sizes[subCount] = stepSize * args->sliceSteps;
              }
            }
          } else {
            ptrs[subCount] = localBuff+buffSlot*stepSize;
            sizes[subCount] = stepSize*args->sliceSteps;
          }
          if (sub->nbytes < sizes[subCount]) sizes[subCount] = sub->nbytes;
          tags[subCount] = resources->tpRemoteRank;
          mhandles[subCount] = sub->recvMhandle;
          phandles[subCount] = &sub->pHandles[DIVUP(postedStepId, args->sliceSteps)%MCCL_STEPS];
          subCount++;
        }
      }
      if (subCount) {
        uint64_t step = subGroup->posted;
        struct recvNetResources* resources = (struct recvNetResources*) (subGroup->connection->transportResources);
        void** requestPtr = subGroup->requests+(step%MCCL_STEPS);
        bool ignoreCompletion = mcclParamNetOptionalRecvCompletion() && ((args->protocol == MCCL_PROTO_LL128) || (args->protocol == MCCL_PROTO_LL)) && (subCount == 1);
        if (!checkedNetAttr++)
          setXferNetAttrs(proxyState, args, 0);
        if (ignoreCompletion) *requestPtr = (void *)MCCL_NET_OPTIONAL_RECV_COMPLETION;
        MCCLCHECK(proxyState->mcclNet->irecv(resources->netRecvComm, subCount, ptrs, sizes, tags, mhandles, phandles, requestPtr));
        if (*requestPtr) {
          subGroup->recvRequestsCache[step%MCCL_STEPS] = *requestPtr;
          subGroup->recvRequestsSubCount = subCount;
          for (int i=0; i<subGroup->groupSize; i++) {
            struct mcclProxySubArgs* sub = subGroup+i;
            int postedStepId = sub->posted;
            TRACE(MCCL_NET, "recvProxy [%ld/%ld/%d] Irecv posted, buff %p, size %ld, myRank %d, channelId %d, mhandle %p", sub->posted, (sub->base + sub->posted) % MCCL_STEPS, sub->nsteps, ptrs[i], sizes[i], proxyState->tpRank, sub->channelId, mhandles[i]);
            sub->posted += args->sliceSteps;
            mcclProfilerRecordProxyStepEventState(s+i, args, postedStepId, mcclProfilerProxyStepRecvWait);
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0) return mcclSuccess;

    for (int s=0; s<args->nsubs; s+=args->subs[s].groupSize) {
      struct mcclProxySubArgs* subGroup = args->subs+s;
      if (subGroup->posted > subGroup->received) {
        uint64_t step = subGroup->received;
        int done;
        void* ptrs[MCCL_PROXY_MAX_SUBS];
        int sizes[MCCL_PROXY_MAX_SUBS];
        void* mhandles[MCCL_PROXY_MAX_SUBS];
        for (int i=0; i<MCCL_PROXY_MAX_SUBS; i++) sizes[i] = 0;
        mcclResult_t testResult = proxyState->mcclNet->test(subGroup->requests[step%MCCL_STEPS], &done, sizes);
        if (testResult != mcclSuccess) {
          for (int i = 0; i < subGroup->groupSize; i++) {
            __atomic_store_n(&(subGroup+i)->connection->asyncResult, testResult, __ATOMIC_RELEASE);
          }
          return testResult;
        }
        if (done) {
          int needFlush = 0;
          int totalSize = 0;
          for (int i=0; i<MCCL_PROXY_MAX_SUBS; i++) totalSize += sizes[i];
          for (int i=0; i<subGroup->groupSize; i++) {
            struct mcclProxySubArgs* sub = subGroup + i;
            int receivedStepId = sub->received;
            int buffSlot = (sub->base + sub->received) % MCCL_STEPS;
            struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
            volatile struct mcclConnFifo* connFifo = (volatile struct mcclConnFifo*)resources->recvMem->connFifo;
            connFifo[buffSlot].size = -1;
            sub->transSize = sizes[i];
            sub->received += args->sliceSteps;
            mcclProfilerRecordProxyStepEventState(s+i, args, receivedStepId, mcclProfilerProxyStepRecvFlushWait);
            if (step < sub->nsteps) {
              struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
              if (resources->useGdr) needFlush |= resources->needFlush;
            }
          }
          subGroup->requests[step%MCCL_STEPS] = NULL;
          if (totalSize > 0 && p == MCCL_PROTO_SIMPLE && needFlush) {
            // GDRCOPY support
            struct recvNetResources* resources = (struct recvNetResources*) (subGroup->connection->transportResources);
            if (resources->gdcFlush) {
#if defined (__x86_64__)
              // Force a PCI-E read from GPU memory
              asm volatile ("mov (%0), %%eax" :: "l"(resources->gdcFlush) : "%eax");
#else
              WARN("NET: GDR Flush only supported on x86_64");
              return mcclInternalError;
#endif
            } else {
              int subCount = 0;
              for (int i=0; i<subGroup->groupSize; i++) {
                struct mcclProxySubArgs* sub = subGroup + i;
                if (step < sub->nsteps) {
                  struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
                  int stepSize = resources->buffSizes[p] / MCCL_STEPS;
                  char* localBuff = MCCL_NET_MAP_GET_POINTER(&resources->map, cpu, buffs[p]);
                  int buffSlot = (sub->base+sub->received-args->sliceSteps)%MCCL_STEPS;
                  if (resources->shared) {
                    if (sub->reg) {
                      MCCLCHECK(getRegisteredRecvAddr(sub, args, step, &ptrs[subCount], NULL));
                    } else {
                      ptrs[subCount] = localBuff + resources->recvMem->connFifo[buffSlot].offset;
                    }
                  } else {
                    if (sub->reg) {
                      MCCLCHECK(getRegisteredRecvAddr(sub, args, step, &ptrs[subCount], NULL));
                    } else {
                      ptrs[subCount] = localBuff + buffSlot * stepSize;
                    }
                  }
                  mhandles[subCount] = sub->recvMhandle;
                  subCount++;
                }
              }
              struct recvNetResources* resources = (struct recvNetResources*) (subGroup->connection->transportResources);
              MCCLCHECK(proxyState->mcclNet->iflush(resources->netRecvComm, subCount, ptrs, sizes, mhandles, subGroup->requests+(step%MCCL_STEPS)));
            }
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0) return mcclSuccess;

    for (int s=0; s<args->nsubs; s+=args->subs[s].groupSize) {
      struct mcclProxySubArgs* subGroup = args->subs+s;
      if (subGroup->received > subGroup->transmitted) {
        uint64_t step = subGroup->transmitted;
        int done = 1;
        void* request = subGroup->requests[step%MCCL_STEPS];
        if (request) {
          mcclResult_t testResult = proxyState->mcclNet->test(request, &done, NULL);
          if (testResult != mcclSuccess) {
            for (int i = 0; i < subGroup->groupSize; i++) {
              __atomic_store_n(&(subGroup+i)->connection->asyncResult, testResult, __ATOMIC_RELEASE);
            }
            return testResult;
          }
        }
        if (done) {
          for (int i=0; i<subGroup->groupSize; i++) {
            struct mcclProxySubArgs* sub = subGroup + i;
            int transmittedStepId = sub->transmitted;

            sub->transmitted += args->sliceSteps;
            mcclProfilerRecordProxyStepEventState(s+i, args, transmittedStepId, mcclProfilerProxyStepRecvGPUWait);
            if (step < sub->nsteps) {
              __sync_synchronize();
              struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
              volatile uint64_t* recvTail = resources->gdcSync ? resources->gdcSync : &resources->recvMem->tail;
              *recvTail = sub->base + sub->transmitted;
              if (resources->gdcSync) wc_store_fence(); // Flush out WC write
            }
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0) return mcclSuccess;

    for (int s=0; s<args->nsubs; s+=args->subs[s].groupSize) {
      struct mcclProxySubArgs* subGroup = args->subs+s;
      for (int i=0; i<subGroup->groupSize; i++) {
        struct mcclProxySubArgs* sub = subGroup + i;
        if (sub->done == sub->nsteps) continue;
        if (sub->transmitted > sub->done) {
          struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
          volatile uint64_t* sendHead = &resources->sendMem->head;
          uint64_t done = *sendHead;
          while (done > sub->base + sub->done &&
              // LL and LL128 can acknowledge 0-bytes send before they even happen. Don't go past what we transmitted.
              sub->transmitted > sub->done) {
            if (subGroup->recvRequestsCache[sub->done%MCCL_STEPS]) {
              // the multirecv requests are only cached in the first sub.
              if (proxyState->mcclNet->irecvConsumed)
                MCCLCHECK(proxyState->mcclNet->irecvConsumed(resources->netRecvComm, subGroup->recvRequestsSubCount, subGroup->recvRequestsCache[sub->done%MCCL_STEPS]));
              subGroup->recvRequestsCache[sub->done%MCCL_STEPS] = NULL;
            }
            int doneStepId = sub->done;
            sub->done += args->sliceSteps;
            mcclProfilerStopProxyStepEvent(s+i, args, doneStepId);
            args->idle = 0;
            if (sub->done == sub->nsteps) {
              args->done++;
              if (sub->ringAlgo && sub->ringAlgo->decRefCount() == 0) delete sub->ringAlgo;
              sub->ringAlgo = NULL;
              break;
            }
          }
        }
      }
    }
    if (args->done == args->nsubs) {
      args->state = mcclProxyOpNone;
      for (int s=0; s<args->nsubs; s++) {
        mcclProfilerStopProxyOpEvent(s, args);
      }
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclNetDeregBuffer(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, void* handle) {
  MCCLCHECK(mcclProxyCallBlocking(comm, proxyConn, mcclProxyMsgDeregister, &handle, sizeof(void*), NULL, 0));
  INFO(MCCL_REG, "rank %d - deregistered net buffer handle %p", comm->rank, handle);
  return mcclSuccess;
}

static mcclResult_t netRegisterBuffer(mcclComm* comm, const void* userbuff, size_t buffSize, struct mcclConnector** peerConns, int nPeers, struct mcclReg* regRecord, int* outRegBufFlag, void** outHandle) {
  mcclResult_t ret = mcclSuccess;
  int gdrFlag = 1;

  if (regRecord) {
    for (int p = 0; p < nPeers; ++p) {
      struct mcclConnector* peerConn = peerConns[p];
      struct mcclProxyConnector* peerProxyConn = NULL;
      struct mcclRegNetHandles* netHandle = NULL;
      bool found = false;
      if (peerConn == NULL) continue;
      peerProxyConn = &peerConn->proxyConn;
      netHandle = regRecord->netHandleHead;
      while (netHandle) {
        if (netHandle->proxyConn == peerProxyConn) {
          found = true;
          break;
        }
        netHandle = netHandle->next;
      }
      if (found) {
        *outRegBufFlag = 1;
        outHandle[p] = netHandle->handle;
        INFO(MCCL_REG, "rank %d - NET reuse buffer %p size %ld (baseAddr %p size %ld) handle %p", comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, regRecord->endAddr - regRecord->begAddr, netHandle->handle);
      } else {
        struct netRegInfo info = { regRecord->begAddr, regRecord->endAddr - regRecord->begAddr };
        void* handle = NULL;

        if (peerConn->conn.flags & MCCL_DIRECT_NIC) {
          MCCLCHECKGOTO(mcclProxyCallBlocking(comm, peerProxyConn, mcclProxyMsgRegister, &info, sizeof(struct netRegInfo), &handle, sizeof(void*)), ret, fail);
          if (handle) {
            struct mcclRegNetHandles* netHandle;
            regRecord->state |= NET_REG_COMPLETE;
            MCCLCHECK(mcclCalloc(&netHandle, 1));
            netHandle->handle = handle;
            netHandle->proxyConn = peerProxyConn;
            netHandle->next = regRecord->netHandleHead;
            regRecord->netHandleHead = netHandle;
            outHandle[p] = handle;
            *outRegBufFlag = 1;
            INFO(MCCL_REG, "rank %d - NET register userbuff %p (handle %p), buffSize %ld", comm->rank, userbuff, handle, buffSize);
          } else {
            goto fail;
          }
        } else {
          gdrFlag = 0;
          goto fail;
        }
      }
    }
  }

exit:
  return ret;
fail:
  *outRegBufFlag = 0;
  INFO(MCCL_REG, "rank %d failed to NET register userbuff %p buffSize %ld GDR flag %d", comm->rank, userbuff, buffSize, gdrFlag);
  goto exit;
}

mcclResult_t mcclNetLocalRegisterBuffer(mcclComm* comm, const void* userbuff, size_t buffSize, struct mcclConnector** peerConns, int nPeers, int* outRegBufFlag, void** outHandle) {
  mcclResult_t ret = mcclSuccess;
  struct mcclReg *regRecord = NULL;
  bool isValid = false;
  void *base = NULL;
  size_t baseSize = 0;

  *outRegBufFlag = 0;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    MCCLCHECKGOTO(mcclRegFind(comm, userbuff, buffSize, &regRecord), ret, fail);
    MCCLCHECKGOTO(mcclRegLocalIsValid(regRecord, &isValid), ret, fail);
    if (isValid) {
      MUCHECKGOTO(muMemGetAddressRange((MUdeviceptr *)&base, &baseSize, (MUdeviceptr)userbuff), ret, fail);
      if ((uint64_t)base + baseSize < (uint64_t)userbuff + buffSize) goto exit;
      MCCLCHECKGOTO(netRegisterBuffer(comm, userbuff, buffSize, peerConns, nPeers, regRecord, outRegBufFlag, outHandle), ret, fail);
    }
  }

exit:
  return ret;
fail:
  *outRegBufFlag = 0;
  goto exit;
}

struct mcclNetCleanupCallback {
  struct mcclCommCallback base;
  struct mcclComm *comm;
  struct mcclReg *reg;
};

static mcclResult_t cleanupNet(struct mcclComm* comm, struct mcclCommCallback* cb) {
  struct mcclNetCleanupCallback* obj = (struct mcclNetCleanupCallback*)cb;
  MCCLCHECK(mcclCommGraphDeregister(obj->comm, obj->reg));
  free(obj);
  return mcclSuccess;
}

mcclResult_t mcclNetGraphRegisterBuffer(mcclComm* comm, const void* userbuff, size_t buffSize, struct mcclConnector** peerConns, int nPeers, int* outRegBufFlag, void** outHandle, struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue, int* nCleanupQueueElts) {
  mcclResult_t ret = mcclSuccess;
  struct mcclNetCleanupCallback *record = NULL;
  struct mcclReg *regRecord = NULL;
  void *base = NULL;
  size_t baseSize = 0;

  *outRegBufFlag = 0;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    MUCHECKGOTO(muMemGetAddressRange((MUdeviceptr *)&base, &baseSize, (MUdeviceptr)userbuff), ret, fail);
    if ((uint64_t)base + baseSize < (uint64_t)userbuff + buffSize) goto exit;
    MCCLCHECKGOTO(mcclCommGraphRegister(comm, base, baseSize, (void**)&regRecord), ret, fail);
    MCCLCHECKGOTO(netRegisterBuffer(comm, userbuff, buffSize, peerConns, nPeers, regRecord, outRegBufFlag, outHandle), ret, fail);
    if (*outRegBufFlag) {
      MCCLCHECKGOTO(mcclCalloc(&record, 1), ret, fail);
      record->base.fn = cleanupNet;
      record->comm = comm;
      record->reg = regRecord;
      mcclIntruQueueEnqueue(cleanupQueue, (struct mcclCommCallback*)record);
      if (nCleanupQueueElts) *nCleanupQueueElts += 1;
    } else {
      MCCLCHECKGOTO(mcclCommGraphDeregister(comm, regRecord), ret, fail);
    }
  }
exit:
  return ret;
fail:
  *outRegBufFlag = 0;
  goto exit;
}

static mcclResult_t sendProxyRegBuffer(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  void* handle;
  struct netRegInfo* info = (struct netRegInfo*)reqBuff;
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  mcclResult_t ret = mcclSuccess;
  bool needReg = true;

  assert(reqSize == sizeof(struct netRegInfo));
  assert(respSize == sizeof(void*));

#if MUSART_VERSION >= 39370
  /* DMA-BUF support */
  if (resources->useDmaBuf) {
    int dmabuf_fd = 0;
    MUCHECKGOTO(muMemGetHandleForAddressRange((void*)&dmabuf_fd, (MUdeviceptr)info->buffer, info->size, MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, getHandleForAddressRangeFlags(resources->useGdr)), ret, peermem);
    MCCLCHECKGOTO(proxyState->mcclNet->regMrDmaBuf(resources->netSendComm, (void*)info->buffer, info->size, MCCL_PTR_MUSA, 0ULL, dmabuf_fd, &handle), ret, peermem);
    (void)close(dmabuf_fd);
    needReg = false;
  }
peermem:
#endif
  if (needReg) {
    MCCLCHECKGOTO(proxyState->mcclNet->regMr(resources->netSendComm, (void*)info->buffer, info->size, MCCL_PTR_MUSA, &handle), ret, fail);
  }

exit:
  memcpy(respBuff, (void*)&handle, sizeof(void*));
  *done = 1;
  return mcclSuccess;
fail:
  handle = NULL;
  goto exit;
}

static mcclResult_t recvProxyRegBuffer(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  void* handle;
  struct netRegInfo* info = (struct netRegInfo*)reqBuff;
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  mcclResult_t ret = mcclSuccess;
  bool needReg = true;

  assert(reqSize == sizeof(struct netRegInfo));
  assert(respSize == sizeof(void*));

#if MUSART_VERSION >= 39370
  /* DMA-BUF support */
  if (resources->useDmaBuf) {
    int dmabuf_fd = 0;
    MUCHECKGOTO(muMemGetHandleForAddressRange((void*)&dmabuf_fd, (MUdeviceptr)info->buffer, info->size, MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, getHandleForAddressRangeFlags(resources->useGdr)), ret, peermem);
    MCCLCHECKGOTO(proxyState->mcclNet->regMrDmaBuf(resources->netRecvComm, (void*)info->buffer, info->size, MCCL_PTR_MUSA, 0ULL, dmabuf_fd, &handle), ret, peermem);
    (void)close(dmabuf_fd);
    needReg = false;
  }
peermem:
#endif
  if (needReg) {
    MCCLCHECKGOTO(proxyState->mcclNet->regMr(resources->netRecvComm, (void*)info->buffer, info->size, MCCL_PTR_MUSA, &handle), ret, fail);
  }

exit:
  memcpy(respBuff, (void*)&handle, sizeof(void*));
  *done = 1;
  return mcclSuccess;
fail:
  handle = NULL;
  goto exit;
}

static mcclResult_t sendProxyDeregBuffer(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, int* done) {
  void* handle;
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);

  assert(reqSize == sizeof(void*));
  memcpy(&handle, reqBuff, sizeof(void*));
  MCCLCHECK(proxyState->mcclNet->deregMr(resources->netSendComm, handle));
  *done = 1;
  return mcclSuccess;
}

static mcclResult_t recvProxyDeregBuffer(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, int* done) {
  void* handle;
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);

  assert(reqSize == sizeof(void*));
  memcpy(&handle, reqBuff, sizeof(void*));
  MCCLCHECK(proxyState->mcclNet->deregMr(resources->netRecvComm, handle));
  *done = 1;
  return mcclSuccess;
}

struct mcclTransport netTransport = {
  "NET",
  canConnect,
  { sendSetup, sendConnect, sendFree, proxySharedInit, sendProxySetup, sendProxyConnect, sendProxyFree, sendProxyProgress, sendProxyRegBuffer, sendProxyDeregBuffer },
  { recvSetup, recvConnect, recvFree, proxySharedInit, recvProxySetup, recvProxyConnect, recvProxyFree, recvProxyProgress, recvProxyRegBuffer, recvProxyDeregBuffer }
};
