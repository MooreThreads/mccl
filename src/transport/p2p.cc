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
#include "channel.h"
#include "graph.h"
#include "utils.h"
#include "shmutils.h"
#include "p2p.h"
#include "transport.h"
#include <assert.h>
#include "shm.h"
#include "register_inline.h"

enum p2pType { P2P_DIRECT, P2P_INTERMEDIATE, P2P_IPC, P2P_MUMEM };

// Use muMem APIs for P2P ring buffers only when MCCL_MUMEM_ENABLE is explicitly
// set to 1. Auto-detect (-2) intentionally falls back to legacy musaIpc so that
// CE symmetric-memory support (which needs muMem for its sync windows) does not
// inadvertently switch P2P transport to the muMem path.
static inline bool p2pUseMuMem() { return mcclMuMemExplicitEnable(); }

struct mcclP2pBuff {
  void* directPtr;
  size_t size;
  mcclIpcDesc ipcDesc;
};

struct mcclP2pRequest {
  size_t size;
  int refcount;
};

struct p2pConnectInfo {
  int rank;
  int read;
  struct mcclP2pBuff p2pBuff;
  // Used by CE memcpy
  mcclShmIpcDesc_t desc;
};
static_assert(sizeof(struct p2pConnectInfo) <= CONNECT_SIZE, "p2pConnectInfo is too large");

struct p2pIpcExpInfo {
  mcclIpcDesc ipcDesc;
  bool legacyIpcCap;
  int impFd;
  size_t size;
  uintptr_t offset;
};

struct p2pShm {
  struct mcclSendMem sendMem;
  struct mcclRecvMem recvMem;
};
struct p2pShmProxyInfo {
  // Shared memory between proxy and receiving GPU
  struct p2pShm* shm;
  struct p2pShm* devShm;
  mcclShmIpcDesc_t desc;

  // Intermediate step for sender
  struct mcclRecvMem* ceRecvMem;
  char* ceDevBuff;

  // Receiver buffer
  char* recvFifo;

  // Used by CE memcpy progress only
  uint64_t step;
  musaStream_t stream;
  musaEvent_t events[MCCL_STEPS];
};
static_assert(sizeof(p2pConnectInfo) <= CONNECT_SIZE, "P2P Connect info is too large");

struct p2pResources {
  int simpleBufferSize;
  enum p2pType type;
  union {
    struct mcclSendMem* sendDevMem;
    struct mcclRecvMem* recvDevMem;
  };
  void* sendMemIpc;
  int sendMemSameProc;
  void* recvMemIpc;
  int recvMemSameProc;
  // CE memcpy support
  struct p2pShmProxyInfo proxyInfo;
  struct p2pShm* shm;
  struct p2pShm* devShm;
  mcclShmIpcDesc_t desc;
};

// muMem API support
struct p2pMuMemProxyInfo {
  struct mcclP2pBuff p2pBuff;
};

#include <sys/types.h>

MCCL_PARAM(LegacyMusaRegister, "LEGACY_MUSA_REGISTER", 0);

/* Convert a PCI busId string into a local musaDev device index (cf. MUSA_VISIBLE_DEVICES) */
static int busIdToMusaDev(int64_t busId) {
  int ndev;
  if (musaGetDeviceCount(&ndev) != musaSuccess)
    return -1;
  for (int i = 0; i < ndev; i++) {
    char devBusIdStr[MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
    if (musaDeviceGetPCIBusId(devBusIdStr, MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE, i) != musaSuccess)
      return -1;
    int64_t devBusId;
    MCCLCHECK(busIdToInt64(devBusIdStr, &devBusId));
    if (busId == devBusId) return i;
  }
  // BusId was not found in our locally visible MUSA devices
  return -1;
}

// CE memcpy support
MCCL_PARAM(P2pUseMusaMemcpy, "P2P_USE_MUSA_MEMCPY", 0);
static int useMemcpy = 0;
static void initCeOperation();


extern int64_t mcclParamMNMTLEnable();

/* Determine if two peers can communicate through p2p */
mcclResult_t p2pCanConnect(int* ret, struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo* info1, struct mcclPeerInfo* info2) {
  initCeOperation();

  // Check topology / p2p level.
  int intermediateRank;
  MCCLCHECK(mcclTopoCheckP2p(comm, comm->topo, info1->rank, info2->rank, ret, NULL, &intermediateRank, NULL));
  if (*ret == 0) return mcclSuccess;
  if (intermediateRank != -1) {
    if (useMemcpy) *ret = 0;
    return mcclSuccess;
  }

  // Check if NET would work better
  int useNet = 0;
  MCCLCHECK(mcclTopoCheckNet(comm->topo, info1->rank, info2->rank, &useNet));
  if (useNet) {
    *ret = 0;
    return mcclSuccess;
  }

  if (info1->hostHash != comm->peerInfo[comm->rank].hostHash ||
      info1->hostHash != info2->hostHash) {
    // If either peer is non-local then we are done.
    return mcclSuccess;
  }

  // Convert the peer's busId into a local musaDev index (cf. MUSA_VISIBLE_DEVICES)
  int musaDev1 = busIdToMusaDev(info1->busId);
  int musaDev2 = busIdToMusaDev(info2->busId);
  if (musaDev1 == -1 || musaDev2 == -1) {
#if MUSART_VERSION >= 38310
    // MUSA 10.1 and later can use P2P with invisible devices.
    return mcclSuccess;
#else
    // Peer's MUSA device is not visible in this process : we can't communicate with it.
    *ret = 0;
    return mcclSuccess;
#endif
  }

  // Check that MUSA can do P2P
  int p2p;
  if (musaDeviceCanAccessPeer(&p2p, musaDev1, musaDev2) != musaSuccess) {
    INFO(MCCL_INIT|MCCL_P2P,"peer query failed between dev %d(=%lx) and dev %d(=%lx)",
         musaDev1, info1->busId, musaDev2, info2->busId);
    *ret = 0;
    return mcclSuccess;
  }

  // This will always fail when using MCCL_MUMEM_ENABLE=1
  if (p2p != 0 && !p2pUseMuMem()) {
    // Cached result of the legacyIPC detection
    static int legacyIPC = -1;
    if (legacyIPC >= 0) {
      *ret = legacyIPC;
      return mcclSuccess;
    }
    // Check that legacy IPC support is available (WSL WAR)
    char *dummy;
    musaIpcMemHandle_t ipc;
    MCCLCHECK(mcclMusaMalloc(&dummy, MUSA_IPC_MIN));
    if (musaIpcGetMemHandle(&ipc, dummy) != musaSuccess) {
      INFO(MCCL_INIT|MCCL_P2P,"Legacy IPC not supported");
      *ret = 0;
    }
    MCCLCHECK(mcclMusaFree(dummy));
    legacyIPC = *ret;
    return mcclSuccess;
  }

  if (p2p == 0) {
    INFO(MCCL_INIT|MCCL_P2P,"Could not enable P2P between dev %d(=%lx) and dev %d(=%lx)",
         musaDev1, info1->busId, musaDev2, info2->busId);
    *ret = 0;
    return mcclSuccess;
  }
  return mcclSuccess;
}

#define TRACE_DUMP_IPC(DEVIPC)                                                             \
  do {                                                                                     \
    unsigned long *devIpc = (unsigned long *) (DEVIPC);                                    \
    TRACE(P2P,"IPC: %016lx %016lx %016lx %016lx", devIpc[0], devIpc[1], devIpc[2], devIpc[3]); \
    TRACE(P2P,"IPC: %016lx %016lx %016lx %016lx", devIpc[4], devIpc[5], devIpc[6], devIpc[7]); \
  } while (0)

// muMem API support
mcclResult_t mcclP2pAllocateShareableBuffer(size_t size, int refcount, mcclIpcDesc *ipcDesc, void **ptr) {
  if (p2pUseMuMem()) {
#if MUSART_VERSION >= 39330
    MUmemAllocationHandleType type = mcclMuMemHandleType;

    // muMem API support
    MUmemGenericAllocationHandle handle;
    MCCLCHECK(mcclMuMemAlloc(ptr, &handle, type, size));
    // Peers poll counters in this buffer. Initialize them before sharing it.
    musaStream_t stream;
    mcclResult_t ret = mcclSuccess;
    MUSACHECKGOTO(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking), ret, failZero);
    MUSACHECKGOTO(musaMemsetAsync(*ptr, 0, size, stream), ret, destroyZeroStream);
    MUSACHECKGOTO(musaStreamSynchronize(stream), ret, destroyZeroStream);
  destroyZeroStream:
    MUSACHECKGOTO(musaStreamDestroy(stream), ret, failZero);
  failZero:
    if (ret != mcclSuccess) {
      mcclMuMemFree(*ptr);
      *ptr = nullptr;
      return ret;
    }

    if (type == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      // Return the native muMem handle for later Export/Import via UDS
      memcpy(&ipcDesc->muDesc.data, &handle, sizeof(handle));
    } else {
      MUCHECK(muMemExportToShareableHandle(&ipcDesc->muDesc, handle, type, 0));
    }
    if (refcount) {
      memcpy(&ipcDesc->memHandle, &handle, sizeof(handle));
      for (int r = 0; r < refcount; ++r) MUCHECK(muMemRetainAllocationHandle(&handle, *ptr));
    }
#else
    return mcclInternalError;
#endif
  } else {
    // Allocate a MUSA buffer and generate an IPC handle for it
    MCCLCHECK(mcclMusaCalloc((char **)ptr, size));
    musaError_t res = musaIpcGetMemHandle(&ipcDesc->devIpc, *ptr);
    if (res != musaSuccess) {
      WARN("musaIpcGetMemHandle failed : %s", musaGetErrorString(res));
      mcclMusaFree(*ptr);
      MUSACHECK(res);
    }
  }
  INFO(MCCL_P2P|MCCL_ALLOC, "Allocated shareable buffer %p size %zu ipcDesc %p", *ptr, size, ipcDesc);

  return mcclSuccess;
}

mcclResult_t mcclP2pFreeShareableBuffer(mcclIpcDesc *ipcDesc) {
  return mcclSuccess;
}

mcclResult_t mcclP2pImportShareableBuffer(struct mcclComm *comm, int peer, size_t size, mcclIpcDesc *ipcDesc, void **devMemPtr) {
  if (p2pUseMuMem()) {
#if MUSART_VERSION >= 39330
    // muMem API support
    MUdeviceptr dptr = 0;
    MUmemAllocationHandleType type = mcclMuMemHandleType;
    MUmemGenericAllocationHandle handle;
    mcclMuDesc *muDesc = &ipcDesc->muDesc;
    MUmemAllocationProp prop = {};
    size_t granularity = 0;

    prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    prop.requestedHandleTypes = type;
    prop.location.id = comm->musaDev;
    MUCHECK(muMemGetAllocationGranularity(&granularity, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM));
    ALIGN_SIZE(size, granularity);

    // Import and map the remote memory descriptor to the local GPU
    if (type == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      // UDS fd support
      int fd = -1;
      // Send muMem handle to remote for conversion to an fd
      MCCLCHECK(mcclProxyClientGetFdBlocking(comm, peer, &muDesc->data, &fd));
      INFO(MCCL_P2P, "UDS converted handle 0x%lx to fd %d on remote peer %d", *(uint64_t*)&muDesc->data, fd, peer);
      MUCHECK(muMemImportFromShareableHandle(&handle, (void *)(uintptr_t)fd, type));
      SYSCHECK(close(fd), "close");
    } else {
      MUCHECK(muMemImportFromShareableHandle(&handle, muDesc, type));
    }
    MUCHECK(muMemAddressReserve(&dptr, size, /* alignment */ 0, /* addr */ 0, /* flags */ 0));
    MUCHECK(muMemMap(dptr, size, /* offset */ 0, handle, /* flags */ 0));

    TRACE(MCCL_P2P, "Imported shareable buffer size %zu handle 0x%llx dptr %p", size, handle, (void*)dptr);

    // Allow access by the local GPU
    MUmemAccessDesc accessDesc = {};
    accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = comm->musaDev;
    accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    MUCHECK(muMemSetAccess(dptr, size, &accessDesc, 1));
    TRACE(MCCL_P2P, "Set Access for %p size %zu on dev %d", (void*)dptr, size, accessDesc.location.id);

    *devMemPtr = (void *)dptr;
#else
    return mcclInternalError;
#endif
  } else {
    // Legacy MUSA IPC
    MUSACHECK(musaIpcOpenMemHandle(devMemPtr, ipcDesc->devIpc, musaIpcMemLazyEnablePeerAccess));
  }

  INFO(MCCL_P2P, "Imported shareable buffer device %d size %zu ptr %p", comm->musaDev, size, *devMemPtr);

  return mcclSuccess;
}

// Setting this to non zero causes P2P to use Reads rather than Writes
MCCL_PARAM(P2pReadEnable, "P2P_READ_ENABLE", 1);
MCCL_PARAM(P2pDirectDisable, "P2P_DIRECT_DISABLE", 0);

#define P2P_SAME_PID(MYINFO, PEERINFO) ((MYINFO->hostHash == PEERINFO->hostHash) && (MYINFO->pidHash == PEERINFO->pidHash))

static mcclResult_t p2pGetInfo(struct mcclComm* comm, struct mcclPeerInfo* info1, struct mcclPeerInfo* info2, int* read, int* intermediateRank) {
  int p2p;
  // Queries the topology to see if the GPUs are Ampere and
  // connected via MTLink, if so we enable P2P Read by default
  MCCLCHECK(mcclTopoCheckP2p(comm, comm->topo, info1->rank, info2->rank, &p2p, read, intermediateRank, NULL));

  int readEnable = mcclParamP2pReadEnable();
  if (readEnable != -2) *read = readEnable;
  return mcclSuccess;
}

static mcclResult_t p2pMap(struct mcclComm *comm, struct mcclProxyConnector* proxyConn, struct mcclPeerInfo* myInfo, struct mcclPeerInfo* peerInfo, struct mcclP2pBuff* p2pBuff, void** devMem, void** ipcPtr) {
  if (P2P_SAME_PID(myInfo, peerInfo)) {
    if (peerInfo->musaDev != myInfo->musaDev) {
      // Same PID different GPUs, enable P2P access
      // Legacy MUSA IPC
      musaError_t err = musaDeviceEnablePeerAccess(peerInfo->musaDev, 0);
      if (err == musaErrorPeerAccessAlreadyEnabled) {
        musaGetLastError();
      } else if (err != musaSuccess) {
        WARN("failed to peer with device %d(=%lx): %d %s",
            peerInfo->musaDev, peerInfo->busId, err, musaGetErrorString(err));
        return mcclInternalError;
      }
      if (p2pUseMuMem()) {
        // for intra-process ranks, we should map memHandle of the peers to increase refcount.
        // Otherwise, if peers abort and free the buffer, the rank can suffer invalid access.
        MCCLCHECK(mcclMuMemAllocAddr(devMem, &p2pBuff->ipcDesc.memHandle, p2pBuff->size));
        MUCHECK(muMemRelease(p2pBuff->ipcDesc.memHandle));
        *ipcPtr = *devMem;
      } else {
        *devMem = p2pBuff->directPtr;
        *ipcPtr = NULL;
      }
    } else {
      *devMem = p2pBuff->directPtr;
      *ipcPtr = NULL;
    }
  } else {
    // Different PID
    MCCLCHECK(mcclP2pImportShareableBuffer(comm, peerInfo->rank, p2pBuff->size, &p2pBuff->ipcDesc, devMem));
    *ipcPtr = *devMem;
  }
  return mcclSuccess;
}

/* Send: Create and return connect structures for this peer to connect to me */
// Dense AllToAll reserves its larger FIFO only on the first four parts of each
// peer. Other P2P primitives and extra parts keep the normal SIMPLE buffer.
static int p2pSimpleFifoSize(struct mcclComm* comm, int channelId, int peer, bool send) {
  int size = comm->buffSizes[MCCL_PROTO_SIMPLE];
  // Connector storage is owned by sharedRes and may be created by any split
  // comm. Read the owner's geometry so the first operation after a split uses
  // the same FIFO size as the owner's AllToAll work chunk.
  int alltoallFifoSize = comm->sharedRes->tpP2pAlltoallBufferSize;
  if (alltoallFifoSize <= size) return size;
  for (int round = 0; round < comm->nRanks; round++) {
    int rank = send ? comm->p2pSchedule[round].sendRank : comm->p2pSchedule[round].recvRank;
    if (rank != peer) continue;
    int base = mcclP2pChannelBaseForRound(comm, round);
    for (int part = 0; part < std::min(4, comm->p2pnChannelsPerPeer); part++) {
      if (mcclP2pChannelForPart(comm->p2pnChannels, base, part) == channelId)
        return alltoallFifoSize;
    }
    break;
  }
  return size;
}

mcclResult_t p2pSendSetup(struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo* myInfo, struct mcclPeerInfo* peerInfo,
    struct mcclConnect* connectInfo, struct mcclConnector* send, int channelId, int connIndex) {
  struct p2pResources* resources;
  struct mcclP2pRequest req;
  MCCLCHECK(mcclCalloc(&resources, 1));
  send->transportResources = resources;
  resources->simpleBufferSize = comm->buffSizes[MCCL_PROTO_SIMPLE];
  if (connIndex == 1 && graph == nullptr && !useMemcpy) {
    resources->simpleBufferSize = p2pSimpleFifoSize(comm, channelId, peerInfo->rank, true);
  }
  int useRead, intermediateRank;
  MCCLCHECK(p2pGetInfo(comm, myInfo, peerInfo, &useRead, &intermediateRank));
  if (useMemcpy) useRead = 0;

  static_assert(sizeof(struct p2pConnectInfo) <= sizeof(struct mcclConnect), "p2p Connect Info is too big");
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;
  info->read = useRead;
  // For CollNet, use write for scatter-reduce (conn 1), read for broadcast-gather (conn 0)
  if (graph && connIndex == 1) info->read = 0;
  const char* useReadStr = info->read ? "/read" : "";

  int sendSize = sizeof(struct mcclSendMem);
  // For P2P Read the SIMPLE buffer is tagged on the end of the mcclSendMem structure
  // Use the per-connection size so the AllToAll FIFO override is reflected in
  // the shared send-memory allocation and connector layout.
  if (info->read) sendSize += resources->simpleBufferSize;
  ALIGN_SIZE(sendSize, MUSA_IPC_MIN);

  if (intermediateRank == -1) {
    info->rank = myInfo->rank;
    if (P2P_SAME_PID(myInfo, peerInfo) && mcclParamP2pDirectDisable() == 0 && useMemcpy == 0) {
      resources->type = P2P_DIRECT;
      INFO(MCCL_INIT|MCCL_P2P, "Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/direct pointer%s",
          channelId, connIndex, myInfo->rank, myInfo->mtmlDev, peerInfo->rank, peerInfo->mtmlDev, useReadStr);
    } else {
      // muMem API support
      if (p2pUseMuMem()) {
        resources->type = P2P_MUMEM;
        const char *MNMTL = comm->MNMTL ? "MNMTL" : "MUMEM";
        INFO(MCCL_INIT|MCCL_P2P,"Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/%s%s%s",
             channelId, connIndex, myInfo->rank, myInfo->mtmlDev, peerInfo->rank, peerInfo->mtmlDev, MNMTL, useReadStr, useMemcpy ? "/CE" : "");;
      } else {
        // Legacy MUSA IPC
        resources->type = P2P_IPC;
        INFO(MCCL_INIT|MCCL_P2P,"Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/IPC%s%s",
             channelId, connIndex, myInfo->rank, myInfo->mtmlDev, peerInfo->rank, peerInfo->mtmlDev, useReadStr, useMemcpy ? "/CE" : "");
      }
    }
    send->conn.flags |= info->read ? MCCL_P2P_READ : MCCL_P2P_WRITE;
  } else {
    resources->type = P2P_INTERMEDIATE;
    info->rank = intermediateRank;
    INFO(MCCL_INIT|MCCL_P2P, "Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/indirect/%d[%d]%s",
        channelId, connIndex, myInfo->rank, myInfo->mtmlDev, peerInfo->rank, peerInfo->mtmlDev, intermediateRank,
	  comm->peerInfo[intermediateRank].mtmlDev, useReadStr);
  }

  memset(&req, '\0', sizeof(req));
  req.size = sendSize;
  req.refcount = 0;
  if (P2P_SAME_PID((comm->peerInfo + info->rank), peerInfo) && (comm->peerInfo[info->rank].musaDev != peerInfo->musaDev)) req.refcount++;
  if (P2P_SAME_PID((comm->peerInfo + info->rank), myInfo) && (comm->peerInfo[info->rank].musaDev != myInfo->musaDev)) req.refcount++;
  MCCLCHECK(mcclProxyConnect(comm, TRANSPORT_P2P, 1, info->rank, &send->proxyConn));
  if (useMemcpy) {
    MCCLCHECK(mcclProxyCallBlocking(comm, &send->proxyConn, mcclProxyMsgSetup, NULL, 0, &resources->proxyInfo, sizeof(struct p2pShmProxyInfo)));
    memcpy(&info->desc, &resources->proxyInfo.desc, sizeof(mcclShmIpcDesc_t));
  } else {
    MCCLCHECK(mcclProxyCallBlocking(comm, &send->proxyConn, mcclProxyMsgSetup, &req, sizeof(struct mcclP2pRequest), &info->p2pBuff, sizeof(struct mcclP2pBuff)));
    MCCLCHECK(p2pMap(comm, &send->proxyConn, myInfo, comm->peerInfo+info->rank, &info->p2pBuff, (void**)&resources->sendDevMem, &resources->sendMemIpc));
    resources->sendMemSameProc = P2P_SAME_PID(myInfo, (comm->peerInfo + info->rank));
  }

  return mcclSuccess;
}

/* Create and return connect structures for this peer to connect to me */
mcclResult_t p2pRecvSetup(struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo* myInfo, struct mcclPeerInfo* peerInfo,
    struct mcclConnect* connectInfo, struct mcclConnector * recv, int channelId, int connIndex) {
  struct p2pResources* resources;
  struct mcclP2pRequest req;
  MCCLCHECK(mcclCalloc(&resources, 1));
  recv->transportResources = resources;
  resources->simpleBufferSize = comm->buffSizes[MCCL_PROTO_SIMPLE];
  if (connIndex == 1 && graph == nullptr && !useMemcpy) {
    resources->simpleBufferSize = p2pSimpleFifoSize(comm, channelId, peerInfo->rank, false);
  }
  int useRead, intermediateRank;
  MCCLCHECK(p2pGetInfo(comm, myInfo, peerInfo, &useRead, &intermediateRank));

  static_assert(sizeof(struct p2pConnectInfo) <= sizeof(struct mcclConnect), "p2p Connect Info is too big");
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;
  info->read = useRead;
  // For CollNet, use write for scatter-reduce (conn 1), read for broadcast-gather (conn 0)
  if (graph && connIndex == 1) info->read = 0;

  int recvSize = sizeof(struct mcclRecvMem);
  // For P2P Read the SIMPLE buffer is tagged on the end of the mcclSendMem structure
  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) if (!(info->read && p == MCCL_PROTO_SIMPLE)) recvSize += p == MCCL_PROTO_SIMPLE ? resources->simpleBufferSize : comm->buffSizes[p];
  ALIGN_SIZE(recvSize, MUSA_IPC_MIN);

  if (intermediateRank == -1) {
    info->rank = myInfo->rank;
    if (P2P_SAME_PID(myInfo, peerInfo) && mcclParamP2pDirectDisable() == 0 && useMemcpy == 0) {
      resources->type = P2P_DIRECT;
    } else {
      if (p2pUseMuMem()) {
        // muMem API support
        resources->type = P2P_MUMEM;
        TRACE(MCCL_INIT|MCCL_P2P,"Ring %02d : %d[%d] <- %d[%d] via P2P/MUMEM",
              channelId, myInfo->rank, myInfo->mtmlDev, peerInfo->rank, peerInfo->mtmlDev);
      } else {
        // Legacy MUSA IPC
        resources->type = P2P_IPC;
      }
    }
    recv->conn.flags |= info->read ? MCCL_P2P_READ : MCCL_P2P_WRITE;
  } else {
    resources->type = P2P_INTERMEDIATE;
    info->rank = intermediateRank;
  }

  memset(&req, '\0', sizeof(req));
  req.size = recvSize;
  req.refcount = 0;
  if (P2P_SAME_PID((comm->peerInfo + info->rank), peerInfo) && (comm->peerInfo[info->rank].musaDev != peerInfo->musaDev)) req.refcount++;
  if (P2P_SAME_PID((comm->peerInfo + info->rank), myInfo) && (comm->peerInfo[info->rank].musaDev != myInfo->musaDev)) req.refcount++;
  MCCLCHECK(mcclProxyConnect(comm, TRANSPORT_P2P, 0, info->rank, &recv->proxyConn));
  MCCLCHECK(mcclProxyCallBlocking(comm, &recv->proxyConn, mcclProxyMsgSetup, &req, sizeof(struct mcclP2pRequest), &info->p2pBuff, sizeof(struct mcclP2pBuff)));

  MCCLCHECK(p2pMap(comm, &recv->proxyConn, myInfo, comm->peerInfo+info->rank, &info->p2pBuff, (void**)&resources->recvDevMem, &resources->recvMemIpc));
  resources->recvMemSameProc = P2P_SAME_PID(myInfo, (comm->peerInfo + info->rank));
  return mcclSuccess;
}

/* Connect/Send to this peer */
static mcclResult_t p2pSendConnect(struct mcclComm* comm, struct mcclConnect* connectInfo, int nranks, int rank, struct mcclConnector* send) {
  struct p2pResources* resources = (struct p2pResources*)send->transportResources;
  struct mcclRecvMem* remDevMem = NULL;
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;

  MCCLCHECK(p2pMap(comm, &send->proxyConn, comm->peerInfo+rank, comm->peerInfo+info->rank, &info->p2pBuff, (void**)&remDevMem, &resources->recvMemIpc));
  resources->recvMemSameProc = P2P_SAME_PID((comm->peerInfo + rank), (comm->peerInfo + info->rank));

  char* buff = (char*)(remDevMem+1);
  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
    if (info->read && p == MCCL_PROTO_SIMPLE) {
      /* For P2P Read the SIMPLE buffer is local (mcclSendMem) */
      if (resources->sendDevMem == NULL) return mcclInternalError; // We should not use read + memcpy
      send->conn.buffs[p] = (char*)(resources->sendDevMem+1);
    } else {
      send->conn.buffs[p] = buff;
      buff += p == MCCL_PROTO_SIMPLE ? resources->simpleBufferSize : comm->buffSizes[p];
    }
  }
  send->conn.stepSize = resources->simpleBufferSize/MCCL_STEPS;

  if (useMemcpy) {
    send->conn.tail = &resources->proxyInfo.ceRecvMem->tail;
    send->conn.connFifo = resources->proxyInfo.ceRecvMem->connFifo;
    send->conn.head = &resources->proxyInfo.devShm->sendMem.head;
    // Send SIMPLE buff to proxy, and replace it by local buffer
    MCCLCHECK(mcclProxyCallBlocking(comm, &send->proxyConn, mcclProxyMsgConnect, &send->conn.buffs[MCCL_PROTO_SIMPLE], sizeof(void*), NULL, 0));
    send->conn.buffs[MCCL_PROTO_SIMPLE] = resources->proxyInfo.ceDevBuff;
  } else {
    send->conn.tail = &remDevMem->tail;
    send->conn.head = &resources->sendDevMem->head;
    send->conn.ptrExchange = &resources->sendDevMem->ptrExchange;
    send->conn.redOpArgExchange = resources->sendDevMem->redOpArgExchange;
  }
  // We must assign the proxyConn's proxyProgress property for proper checking at enqueue-time
  send->proxyConn.proxyProgress = p2pTransport.send.proxyProgress;
  return mcclSuccess;
}

/* Connect/Recv from this peer */
mcclResult_t p2pRecvConnect(struct mcclComm* comm, struct mcclConnect* connectInfo, int nranks, int rank, struct mcclConnector* recv) {
  struct p2pResources* resources = (struct p2pResources*)recv->transportResources;
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;

  struct mcclSendMem* remDevMem = NULL;

  if (useMemcpy) {
    // Attach to peer's SHM segment
    MCCLCHECK(mcclShmImportShareableBuffer(comm, info->rank, &info->desc, (void**)&resources->shm, (void**)&resources->devShm, &resources->desc));

    recv->conn.tail = &resources->devShm->recvMem.tail;
    recv->conn.head = &resources->devShm->sendMem.head;
  } else {
    MCCLCHECK(p2pMap(comm, &recv->proxyConn, comm->peerInfo+rank, comm->peerInfo+info->rank, &info->p2pBuff, (void**)&remDevMem, &resources->sendMemIpc));
    resources->sendMemSameProc = P2P_SAME_PID((comm->peerInfo + rank), (comm->peerInfo + info->rank));

    struct mcclRecvMem* devMem = resources->recvDevMem;
    recv->conn.tail = &devMem->tail;
    recv->conn.head = &remDevMem->head;
    recv->conn.ptrExchange = &remDevMem->ptrExchange;
    recv->conn.redOpArgExchange = remDevMem->redOpArgExchange;
  }
  recv->conn.stepSize = resources->simpleBufferSize/MCCL_STEPS;

  char* buff = (char*)(resources->recvDevMem+1);
  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
    if (info->read && p == MCCL_PROTO_SIMPLE) {
      if (remDevMem == NULL) return mcclInternalError; // We should not use read + memcpy
      /* For P2P Read the SIMPLE buffer is remote (mcclSendMem) */
      recv->conn.buffs[p] = (char*)(remDevMem+1);
    } else {
      recv->conn.buffs[p] = buff;
      buff += p == MCCL_PROTO_SIMPLE ? resources->simpleBufferSize : comm->buffSizes[p];
    }
  }
  return mcclSuccess;
}

mcclResult_t p2pSendFree(struct mcclConnector* send) {
  struct p2pResources* resources = (struct p2pResources*)send->transportResources;
  if (resources) {
    if (p2pUseMuMem()) {
      // muMem API support
      if (resources->sendMemIpc) {
        if (resources->sendMemSameProc) {
          MCCLCHECK(mcclMuMemFreeAddr(resources->sendMemIpc));
        } else {
          MCCLCHECK(mcclMuMemFree(resources->sendMemIpc));
        }
      }

      if (resources->recvMemIpc) {
        if (resources->recvMemSameProc) {
          MCCLCHECK(mcclMuMemFreeAddr(resources->recvMemIpc));
        } else {
          MCCLCHECK(mcclMuMemFree(resources->recvMemIpc));
        }
      }
    }
    else {
      if (resources->sendMemIpc) MUSACHECK(musaIpcCloseMemHandle(resources->sendMemIpc));
      if (resources->recvMemIpc) MUSACHECK(musaIpcCloseMemHandle(resources->recvMemIpc));
    }
    free(resources);
  }
  return mcclSuccess;
}

mcclResult_t p2pRecvFree(struct mcclConnector* recv) {
  struct p2pResources* resources = (struct p2pResources*)recv->transportResources;
  if (resources) {
    if (p2pUseMuMem()) {
      // muMem API support
      if (resources->sendMemIpc) {
        if (resources->sendMemSameProc) {
          MCCLCHECK(mcclMuMemFreeAddr(resources->sendMemIpc));
        } else {
          MCCLCHECK(mcclMuMemFree(resources->sendMemIpc));
        }
      }

      if (resources->recvMemIpc) {
        if (resources->recvMemSameProc) {
          MCCLCHECK(mcclMuMemFreeAddr(resources->recvMemIpc));
        } else {
          MCCLCHECK(mcclMuMemFree(resources->recvMemIpc));
        }
      }
    }
    else {
      if (resources->sendMemIpc) MUSACHECK(musaIpcCloseMemHandle(resources->sendMemIpc));
      if (resources->recvMemIpc) MUSACHECK(musaIpcCloseMemHandle(resources->recvMemIpc));
      if (useMemcpy) {
        MCCLCHECK(mcclShmIpcClose(&resources->desc));
      }
    }
    free(resources);
  }
  return mcclSuccess;
}

static mcclResult_t p2pSendProxySetup(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  if (useMemcpy) {
    // CE memcpy support
    struct p2pShmProxyInfo* proxyInfo;
    size_t shmSize;

    if (respSize != sizeof(struct p2pShmProxyInfo)) return mcclInternalError;
    MCCLCHECK(mcclCalloc(&proxyInfo, 1));
    connection->transportResources = proxyInfo;

    MCCLCHECK(mcclMusaCalloc(&proxyInfo->ceDevBuff, proxyState->buffSizes[MCCL_PROTO_SIMPLE]));

    // Create a SHM segment for the peer to attach to
    shmSize = sizeof(struct mcclSendMem) + sizeof(struct mcclRecvMem);
    MCCLCHECK(mcclShmAllocateShareableBuffer(shmSize, false, &proxyInfo->desc, (void**)&proxyInfo->shm, (void**)&proxyInfo->devShm));

    MCCLCHECK(mcclMusaHostCalloc(&proxyInfo->ceRecvMem, 1));
    memcpy(respBuff, proxyInfo, sizeof(struct p2pShmProxyInfo));
  } else {
    struct mcclP2pRequest* req = (struct mcclP2pRequest*)reqBuff;
    if (reqSize != sizeof(struct mcclP2pRequest)) return mcclInternalError;
    int size = req->size;
    if (respSize != sizeof(struct mcclP2pBuff)) return mcclInternalError;
    struct mcclP2pBuff* p2pBuff = (struct mcclP2pBuff*)respBuff;
    MCCLCHECK(mcclP2pAllocateShareableBuffer(size, req->refcount, &p2pBuff->ipcDesc, &p2pBuff->directPtr));
    p2pBuff->size = size;
    if (p2pUseMuMem()) {
      // muMem API support
      struct p2pMuMemProxyInfo* proxyInfo;
      MCCLCHECK(mcclCalloc(&proxyInfo, 1));
      memcpy(&proxyInfo->p2pBuff, p2pBuff, sizeof(*p2pBuff));
      connection->transportResources = proxyInfo;
    } else {
      connection->transportResources = p2pBuff->directPtr;
    }
  }
  *done = 1;
  return mcclSuccess;
}

static mcclResult_t p2pRecvProxySetup(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct mcclP2pRequest* req = (struct mcclP2pRequest*)reqBuff;
  if (reqSize != sizeof(struct mcclP2pRequest)) return mcclInternalError;
  int size = req->size;
  if (respSize != sizeof(struct mcclP2pBuff)) return mcclInternalError;
  struct mcclP2pBuff* p2pBuff = (struct mcclP2pBuff*)respBuff;
  MCCLCHECK(mcclP2pAllocateShareableBuffer(size, req->refcount, &p2pBuff->ipcDesc, &p2pBuff->directPtr));
  p2pBuff->size = size;
  if (p2pUseMuMem()) {
    // muMem API support
    struct p2pMuMemProxyInfo* proxyInfo;
    MCCLCHECK(mcclCalloc(&proxyInfo, 1));
    memcpy(&proxyInfo->p2pBuff, p2pBuff, sizeof(*p2pBuff));
    connection->transportResources = proxyInfo;
  } else {
    connection->transportResources = p2pBuff->directPtr;
  }
  *done = 1;
  return mcclSuccess;
}

static mcclResult_t p2pSendProxyConnect(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct p2pShmProxyInfo* proxyInfo = (struct p2pShmProxyInfo*)connection->transportResources;

  if (reqSize != sizeof(void*)) return mcclInternalError;
  proxyInfo->recvFifo = *((char**)reqBuff);

  MUSACHECK(musaStreamCreateWithFlags(&proxyInfo->stream, musaStreamNonBlocking));
  for (int i=0; i<MCCL_STEPS; i++) {
    MUSACHECK(musaEventCreate(proxyInfo->events+i));
  }
  connection->proxyAppendPtr = &connection->proxyAppend;
  return mcclSuccess;
}

static mcclResult_t p2pSendProxyFree(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState) {
  // CE memcpy support
  if (useMemcpy) {
    struct p2pShmProxyInfo* proxyInfo = (struct p2pShmProxyInfo*)connection->transportResources;
    if (proxyInfo) {
      MCCLCHECK(mcclShmIpcClose(&proxyInfo->desc));
      MCCLCHECK(mcclMusaHostFree(proxyInfo->ceRecvMem));
      MCCLCHECK(mcclMusaFree(proxyInfo->ceDevBuff));
      MUSACHECK(musaStreamDestroy(proxyInfo->stream));
      for (int i=0; i<MCCL_STEPS; i++) {
        MUSACHECK(musaEventDestroy(proxyInfo->events[i]));
      }
      free(proxyInfo);
    }
  } else {
    if (p2pUseMuMem()) {
      // muMem API support
      struct p2pMuMemProxyInfo *proxyInfo = (struct p2pMuMemProxyInfo *) connection->transportResources;
      if (proxyInfo) {
        struct mcclP2pBuff *p2pBuff = &proxyInfo->p2pBuff;
        mcclP2pFreeShareableBuffer(&p2pBuff->ipcDesc);
        mcclMuMemFree(p2pBuff->directPtr);
        free(proxyInfo);
      }
    } else {
      // Do not check return code as MUSA may have already shut down
      mcclMusaFree(connection->transportResources);
    }
  }
  return mcclSuccess;
}

static mcclResult_t p2pRecvProxyFree(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState) {
  if (p2pUseMuMem()) {
    struct p2pMuMemProxyInfo *proxyInfo = (struct p2pMuMemProxyInfo *) connection->transportResources;
    if (proxyInfo) {
      struct mcclP2pBuff *p2pBuff = &proxyInfo->p2pBuff;
      mcclP2pFreeShareableBuffer(&p2pBuff->ipcDesc);
      mcclMuMemFree(p2pBuff->directPtr);
      free(proxyInfo);
    }
  } else {
    // Do not check return code as MUSA may have already shut down
    mcclMusaFree(connection->transportResources);
  }
  return mcclSuccess;
}

// CE memcpy support
static mcclResult_t p2pSendProxyProgress(struct mcclProxyState* proxyState, struct mcclProxyArgs* args) {
  if (args->state == mcclProxyOpReady) {
    for (int s=0; s<args->nsubs; s++) {
      struct mcclProxySubArgs* sub = args->subs+s;
      struct p2pShmProxyInfo* resources = (struct p2pShmProxyInfo*) (sub->connection->transportResources);
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      sub->posted = sub->transmitted = sub->done = 0;
    }
    args->state = mcclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == mcclProxyOpProgress) {
    int p = args->protocol;
    int stepSize = proxyState->buffSizes[p] / MCCL_STEPS;
    for (int s=0; s<args->nsubs; s++) {
      struct mcclProxySubArgs* sub = args->subs+s;
      struct p2pShmProxyInfo* resources = (struct p2pShmProxyInfo*) (sub->connection->transportResources);
      if (p != MCCL_PROTO_SIMPLE) { // Only Simple uses musaMemcpy
          resources->step = sub->base + sub->nsteps;
          args->done++;
          continue;
      }
      if (sub->transmitted < sub->done + MCCL_STEPS && sub->transmitted < sub->nsteps) {
        int buffSlot = (sub->base+sub->transmitted)%MCCL_STEPS;
        volatile struct mcclConnFifo* connFifo = resources->ceRecvMem->connFifo;
        volatile uint64_t* recvTail = &resources->ceRecvMem->tail;
        // Check GPU has sent everything
        if ((*recvTail > sub->base+sub->transmitted)) {
          int size = connFifo[buffSlot].size;
          MUSACHECK(musaMemcpyAsync(resources->recvFifo+buffSlot*stepSize, resources->ceDevBuff+buffSlot*stepSize, size, musaMemcpyDeviceToDevice, resources->stream));
          MUSACHECK(musaEventRecord(resources->events[buffSlot], resources->stream));
          sub->transmitted += args->sliceSteps;
        }
      }
      if (sub->done < sub->transmitted) {
        int buffSlot = (sub->base+sub->done)%MCCL_STEPS;
        musaError_t res = musaEventQuery(resources->events[buffSlot]);
        if (res != musaErrorNotReady) MUSACHECK(res);
        if (res == musaSuccess) {
          sub->done += args->sliceSteps;
          // Notify SHM
          resources->shm->recvMem.tail = sub->base + sub->done;
        }
        if (sub->done == sub->nsteps) {
          resources->step = sub->base + sub->nsteps;
          args->done++;
        }
      }
    }
    if (args->done == args->nsubs) {
      args->state = mcclProxyOpNone;
    }
  }
  return mcclSuccess;
}

static mcclResult_t ipcRegisterBuffer(mcclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks, int nPeers, mcclIpcRegType type, struct mcclReg* regRecord, int* regBufFlag, uintptr_t* offsetOut, uintptr_t** peerRmtAddrsOut, bool* isLegacyIpc) {
mcclResult_t ret = mcclSuccess;
  struct mcclIpcRegInfo* newInfo = NULL;
  uintptr_t* peerRmtAddrs = NULL;
  int legacyIpcCap = 0;
  size_t baseSize = 0;
  void* baseAddr = NULL;
  bool needUpdate = false;

  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (isLegacyIpc) *isLegacyIpc = false;
  if (regRecord) {
    // buffer was registered by by users, we need to start to register or reuse it
    int peerLocalRank = -1;
    for (int p = 0; p < nPeers; p++) {
      int peerRank = peerRanks[p];
      peerLocalRank = comm->rankToLocalRank[peerRank];
      if (regRecord->ipcInfos[peerLocalRank]) {
        // We already have IPC info for peerLocalRank, no need to register it, we can reuse it
        *regBufFlag = 1;
        if (isLegacyIpc) *isLegacyIpc = regRecord->ipcInfos[peerLocalRank]->impInfo.legacyIpcCap;
        INFO(MCCL_REG, "rank %d - IPC reuse buffer %p size %ld (baseAddr %p size %ld) to peer %d regAddr %p", comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, regRecord->endAddr - regRecord->begAddr, peerRank, regRecord->ipcInfos[peerLocalRank]->impInfo.rmtRegAddr);
      } else {
        // Register buffer with peerLocalRank
        struct mcclProxyConnector* proxyConn = NULL;
        struct p2pIpcExpInfo ipcInfo;

        if (baseAddr == NULL) {
          MUCHECKGOTO(muMemGetAddressRange((MUdeviceptr*)&baseAddr, &baseSize, (MUdeviceptr)userbuff), ret, fail);
          MUCHECKGOTO(muPointerGetAttribute((void*)&legacyIpcCap, MU_POINTER_ATTRIBUTE_IS_LEGACY_MUSA_IPC_CAPABLE, (MUdeviceptr)baseAddr), ret, fail);
        }
        if (comm->gproxyConn[peerRank].initialized == false)
          MCCLCHECKGOTO(mcclProxyConnect(comm, TRANSPORT_P2P, 1, peerRank, &comm->gproxyConn[peerRank]), ret, fail);
        proxyConn = &comm->gproxyConn[peerRank];

        // Get the mem handle for that buffer. It may have been allocated through musaMalloc in which case we'll
        // get the MUSA legacy mem handle, or through muMem*.
        if (p2pUseMuMem()) {
          MUmemGenericAllocationHandle handle;
          if (MUPFN(muMemRetainAllocationHandle(&handle, baseAddr)) != MUSA_SUCCESS) {
            // if muMem* export fails, retry legacy export
            if (comm->directMode || !mcclParamLegacyMusaRegister()) goto fail;
            MUSACHECKGOTO(musaIpcGetMemHandle(&ipcInfo.ipcDesc.devIpc, baseAddr), ret, fail);
            ipcInfo.legacyIpcCap = true;
            if (isLegacyIpc) *isLegacyIpc = true;
          } else {
            ipcInfo.legacyIpcCap = false;
            if (isLegacyIpc) *isLegacyIpc = false;
            // muMem* export to file descriptor or fabric handle
            if (proxyConn->sameProcess) {
              memcpy(&ipcInfo.ipcDesc.memHandle, &handle, sizeof(MUmemGenericAllocationHandle));
            } else {
              if (mcclMuMemHandleType == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
                int expFd = -1;
                MUCHECKGOTO(muMemExportToShareableHandle(&expFd, handle, mcclMuMemHandleType, 0), ret, fail);
                MCCLCHECKGOTO(mcclProxyClientQueryFdBlocking(comm, proxyConn, expFd, &ipcInfo.impFd), ret, fail);
                SYSCHECKGOTO(close(expFd), "close", ret, fail);
              } else {
                // Allow this to silently fail for cases where the user buff cannot be registered
                if (MUPFN(muMemExportToShareableHandle(&ipcInfo.ipcDesc.muDesc.handle, handle, mcclMuMemHandleType, 0)) != MUSA_SUCCESS) {
                  MUCHECKGOTO(muMemRelease(handle), ret, fail);
                  goto fail;
                }
              }
            }
            MUCHECKGOTO(muMemRelease(handle), ret, fail);
          }
        } else if (legacyIpcCap) {
          // legacy export
          if (comm->directMode || !mcclParamLegacyMusaRegister()) goto fail;
          MUSACHECKGOTO(musaIpcGetMemHandle(&ipcInfo.ipcDesc.devIpc, baseAddr), ret, fail);
          ipcInfo.legacyIpcCap = true;
          if (isLegacyIpc) *isLegacyIpc = true;
        } else {
          // nothing works, just return
          goto fail;
        }

        void* rmtRegAddr = NULL;
        ipcInfo.size = baseSize;
        ipcInfo.offset = regRecord->begAddr - (uintptr_t)baseAddr;
        // Now ipcInfo contains all necessary registration info. Start to register buffer on proxy side
        // and get the remote register address back.
        if (proxyConn) {
          INFO(MCCL_REG, "rank %d - IPC registering buffer %p size %ld (baseAddr %p size %ld) to peer %d", comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, ipcInfo.size, peerRank);
          MCCLCHECKGOTO(mcclProxyCallBlocking(comm, proxyConn, mcclProxyMsgRegister, &ipcInfo, sizeof(p2pIpcExpInfo), &rmtRegAddr, sizeof(void*)), ret, fail);
        }
        if (rmtRegAddr) {
          MCCLCHECKGOTO(mcclCalloc(&newInfo, 1), ret, fail);
          assert(regRecord->ipcInfos[peerLocalRank] == NULL);
          regRecord->state |= IPC_REG_COMPLETE;
          newInfo->peerRank = peerRank;
          newInfo->baseAddr = baseAddr;
          newInfo->impInfo.rmtRegAddr = rmtRegAddr;
          newInfo->impInfo.offset = ipcInfo.offset;
          newInfo->impInfo.legacyIpcCap = ipcInfo.legacyIpcCap;
          newInfo->ipcProxyconn = proxyConn;
          regRecord->ipcInfos[peerLocalRank] = newInfo;
          if (regRecord->regIpcAddrs.hostPeerRmtAddrs == NULL) {
            MCCLCHECKGOTO(mcclCalloc(&regRecord->regIpcAddrs.hostPeerRmtAddrs, comm->localRanks), ret, fail);
          }
          regRecord->regIpcAddrs.hostPeerRmtAddrs[peerLocalRank] = (uintptr_t)rmtRegAddr;
          needUpdate = true;
          *regBufFlag = 1;
          INFO(MCCL_REG, "rank %d - IPC register buffer %p size %ld (baseAddr %p size %ld) to peer %d regAddr %p offsetOut %ld", comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, ipcInfo.size, peerRank, rmtRegAddr, (uintptr_t)userbuff - regRecord->begAddr);
        }
      }
    }

    if (*regBufFlag) {
      if (type == MCCL_IPC_COLLECTIVE) {
        // for collective, store registered remote buffers into dev memory for future reference
        if (regRecord->regIpcAddrs.devPeerRmtAddrs == NULL || needUpdate) {
          musaStream_t hostStream, deviceStream;
          MCCLCHECKGOTO(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->hostStream, /*concurrent=*/false, &hostStream), ret, fail);
          MCCLCHECKGOTO(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream), ret, fail);
          if (regRecord->regIpcAddrs.devPeerRmtAddrs == NULL)
            MCCLCHECKGOTO(mcclMusaCallocAsync(&regRecord->regIpcAddrs.devPeerRmtAddrs, comm->localRanks, hostStream), ret, fail);
          if (needUpdate)
            MCCLCHECKGOTO(mcclMusaMemcpyAsync(regRecord->regIpcAddrs.devPeerRmtAddrs, regRecord->regIpcAddrs.hostPeerRmtAddrs, comm->localRanks, hostStream), ret, fail);
          MCCLCHECKGOTO(mcclStreamWaitStream(deviceStream, hostStream, comm->sharedRes->scratchEvent), ret, fail);
          MCCLCHECKGOTO(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->hostStream, /*concurrent=*/false), ret, fail);
          MCCLCHECKGOTO(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false), ret, fail);
        }
        peerRmtAddrs = regRecord->regIpcAddrs.devPeerRmtAddrs;
      } else {
        assert(nPeers == 1);
        // p2p always returns remote addr here since remote buffer addr is passed in mcclDevWorkP2p struct
        peerRmtAddrs = (uintptr_t*)regRecord->regIpcAddrs.hostPeerRmtAddrs[peerLocalRank];
      }
      *offsetOut = (uintptr_t)userbuff - regRecord->begAddr;
      *peerRmtAddrsOut = peerRmtAddrs;
    }
  }
exit:
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (newInfo) free(newInfo);
  INFO(MCCL_REG, "rank %d failed to IPC register userbuff %p buffSize %ld nPeers %d isLegacyIpc %d type %s", comm->rank, userbuff, buffSize, nPeers, isLegacyIpc ? *isLegacyIpc : -1, mcclMuMemHandleType == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR ? "POSIX_FD" : "FABRIC");
  goto exit;
}

mcclResult_t mcclIpcLocalRegisterBuffer(mcclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks, int nPeers, mcclIpcRegType type, int* regBufFlag, uintptr_t* offsetOut, uintptr_t** peerRmtAddrsOut) {
  mcclResult_t ret = mcclSuccess;
  struct mcclReg *regRecord = NULL;
  bool isValid = false;
  void *baseAddr = NULL;
  size_t baseSize = 0;

  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    MCCLCHECKGOTO(mcclRegFind(comm, userbuff, buffSize, &regRecord), ret, fail);
    MCCLCHECKGOTO(mcclRegLocalIsValid(regRecord, &isValid), ret, fail);
    if (isValid) {
      MUCHECKGOTO(muMemGetAddressRange((MUdeviceptr *)&baseAddr, &baseSize, (MUdeviceptr)userbuff), ret, fail);
      if ((uint64_t)baseAddr + baseSize < (uint64_t)userbuff + buffSize) goto exit;
      MCCLCHECKGOTO(ipcRegisterBuffer(comm, userbuff, buffSize, peerRanks, nPeers, type, regRecord, regBufFlag, offsetOut, peerRmtAddrsOut, NULL), ret, fail);
    }
  }

exit:
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  goto exit;
}

struct mcclIpcCleanupCallback {
  struct mcclCommCallback base;
  struct mcclComm *comm;
  struct mcclReg *reg;
};

static mcclResult_t cleanupIpc(struct mcclComm* comm, struct mcclCommCallback* cb) {
  struct mcclIpcCleanupCallback* obj = (struct mcclIpcCleanupCallback*)cb;
  MCCLCHECK(mcclCommGraphDeregister(obj->comm, obj->reg));
  free(obj);
  return mcclSuccess;
}

mcclResult_t mcclIpcGraphRegisterBuffer(mcclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks, int nPeers, mcclIpcRegType type, int* regBufFlag, uintptr_t* offsetOut, uintptr_t** peerRmtAddrsOut, void* cleanupQueuePtr, int* nCleanupQueueElts) {
  mcclResult_t ret = mcclSuccess;
  void* baseAddr;
  size_t baseSize;
  struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue = reinterpret_cast<struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>*>(cleanupQueuePtr);
  bool isLegacyIpc = false;
  struct mcclReg *regRecord = NULL;

  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    MUCHECKGOTO(muMemGetAddressRange((MUdeviceptr*)&baseAddr, &baseSize, (MUdeviceptr)userbuff), ret, fail);
    if ((uint64_t)baseAddr + baseSize < (uint64_t)userbuff + buffSize) goto exit;
    MCCLCHECKGOTO(mcclCommGraphRegister(comm, baseAddr, baseSize, (void**)&regRecord), ret, fail);
    MCCLCHECKGOTO(ipcRegisterBuffer(comm, userbuff, buffSize, peerRanks, nPeers, type, regRecord, regBufFlag, offsetOut, peerRmtAddrsOut, &isLegacyIpc), ret, fail);
    if (*regBufFlag) {
      struct mcclIpcCleanupCallback* record;
      MCCLCHECKGOTO(mcclCalloc(&record, 1), ret, fail);
      record->base.fn = cleanupIpc;
      record->comm = comm;
      record->reg = regRecord;
      if (isLegacyIpc) {
        mcclIntruQueueEnqueue(&comm->legacyRegCleanupQueue, (struct mcclCommCallback*)record);
      } else {
        mcclIntruQueueEnqueue(cleanupQueue, (struct mcclCommCallback*)record);
        if (nCleanupQueueElts) *nCleanupQueueElts += 1;
      }
    } else {
      MCCLCHECKGOTO(mcclCommGraphDeregister(comm, regRecord), ret, fail);
    }
  }

exit:
  // coverity[leaked_storage:FALSE] => normally, addrsRecord is added to the cleanupQueue
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  goto exit;
}

mcclResult_t mcclIpcDeregBuffer(struct mcclComm* comm, struct mcclIpcRegInfo* regInfo) {
  MCCLCHECK(mcclProxyCallBlocking(comm, regInfo->ipcProxyconn, mcclProxyMsgDeregister, &regInfo->impInfo, sizeof(struct mcclIpcImpInfo), NULL, 0));
  INFO(MCCL_REG, "rank %d - IPC deregistered buffer %p peer %d ipc remote buffer %p", comm->rank, regInfo->baseAddr, regInfo->peerRank, regInfo->impInfo.rmtRegAddr);
  return mcclSuccess;
}

static mcclResult_t p2pProxyRegister(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct p2pIpcExpInfo* ipcExpInfo = (struct p2pIpcExpInfo*)reqBuff;
  void* regAddr = NULL;
  mcclResult_t ret = mcclSuccess;
  bool mapped = false;
  bool imported = false;
  MUmemGenericAllocationHandle handle;

  assert(sizeof(struct p2pIpcExpInfo) == reqSize);
  assert(sizeof(void*) == respSize);

  INFO(MCCL_REG, "Proxy rank %d register reqBuff %p size %ld offset %ld legacyIpcCap %d sameProcess %d", proxyState->tpRank, reqBuff, ipcExpInfo->size, ipcExpInfo->offset, ipcExpInfo->legacyIpcCap, connection->sameProcess);

  // request peer passes all necessary buffer info to import. The proxy thread would register
  // the buffer locally and return register addr back
  if (ipcExpInfo->legacyIpcCap) {
    // legacy import
    MUSACHECKGOTO(musaIpcOpenMemHandle(&regAddr, ipcExpInfo->ipcDesc.devIpc, musaIpcMemLazyEnablePeerAccess), ret, fail);
    regAddr = (void*)((uintptr_t)regAddr + ipcExpInfo->offset);
  } else {
    // muMem import
    if (connection->sameProcess) {
      // if proxy is same process as request peer, we just need to map the handle.
      memcpy(&handle, &ipcExpInfo->ipcDesc.memHandle, sizeof(MUmemGenericAllocationHandle));
    } else {
      if (mcclMuMemHandleType == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        MUCHECKGOTO(muMemImportFromShareableHandle(&handle, (void*)(uintptr_t)ipcExpInfo->impFd, mcclMuMemHandleType), ret, fail);
        SYSCHECKGOTO(close(ipcExpInfo->impFd), "close", ret, fail);
      } else {
        MUCHECKGOTO(muMemImportFromShareableHandle(&handle, (void*)&ipcExpInfo->ipcDesc.muDesc, mcclMuMemHandleType), ret, fail);
      }
    }
    imported = true;
    MUCHECKGOTO(muMemAddressReserve((MUdeviceptr*)&regAddr, ipcExpInfo->size, /* alignment */ 0, /* addr */ 0, /* flags */ 0), ret, fail);
    MUCHECKGOTO(muMemMap((MUdeviceptr)regAddr, ipcExpInfo->size, /* offset */ 0, handle, /* flags */ 0), ret, fail);
    mapped = true;
    // Allow access by the local GPU
    MUmemAccessDesc accessDesc = {};
    accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = proxyState->musaDev;
    accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    MUCHECKGOTO(muMemSetAccess((MUdeviceptr)regAddr, ipcExpInfo->size, &accessDesc, 1), ret, fail);
    regAddr = (void*)((uintptr_t)regAddr + ipcExpInfo->offset);
  }
  INFO(MCCL_REG, "Proxy rank %d register success regAddr %p size %ld offset %ld legacyIpcCap %d sameProcess %d", proxyState->tpRank, regAddr, ipcExpInfo->size, ipcExpInfo->offset, ipcExpInfo->legacyIpcCap, connection->sameProcess);

exit:
  memcpy(respBuff, (void*)&regAddr, sizeof(void*));
  *done = 1;
  return ret;
fail:
  if (!ipcExpInfo->legacyIpcCap) {
    if (mapped) MUCHECK(muMemUnmap((MUdeviceptr)regAddr, ipcExpInfo->size));
    if (regAddr) MUCHECK(muMemAddressFree((MUdeviceptr)regAddr, ipcExpInfo->size));
    if (imported) MUCHECK(muMemRelease(handle));
  }
  regAddr = NULL;
  goto exit;
}

static mcclResult_t p2pProxyDeregister(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, int* done) {
  mcclResult_t ret = mcclSuccess;
  struct mcclIpcImpInfo* ipcInfo = (struct mcclIpcImpInfo*)reqBuff;
  assert(sizeof(struct mcclIpcImpInfo) == reqSize);

  if (ipcInfo->legacyIpcCap) {
    MUSACHECKGOTO(musaIpcCloseMemHandle((void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset)), ret, fail);
  } else {
    if (connection->sameProcess) {
      MCCLCHECKGOTO(mcclMuMemFreeAddr((void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset)), ret, fail);
    } else {
      MCCLCHECKGOTO(mcclMusaFree((void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset)), ret, fail);
    }
  }

exit:
  *done = 1;
  return ret;
fail:
  goto exit;
}

struct mcclTransport p2pTransport = {
  "P2P",
  p2pCanConnect,
  { p2pSendSetup, p2pSendConnect, p2pSendFree, NULL, p2pSendProxySetup, NULL, p2pSendProxyFree, NULL, p2pProxyRegister, p2pProxyDeregister },
  { p2pRecvSetup, p2pRecvConnect, p2pRecvFree, NULL, p2pRecvProxySetup, NULL, p2pRecvProxyFree, NULL, p2pProxyRegister, p2pProxyDeregister }
};

static void initCeOperation() {
  static int init = 0;
  if (!init) {
    useMemcpy = mcclParamP2pUseMusaMemcpy();
    if (useMemcpy) {
      p2pTransport.send.proxyConnect = p2pSendProxyConnect;
      p2pTransport.send.proxyProgress = p2pSendProxyProgress;
    }
    init = 1;
  }
}

// Function to check if P2P is using memcpy (for registration optimization)
bool mcclP2pUsesMemcpy() {
  initCeOperation(); // Ensure initialization
  return useMemcpy != 0;
}
