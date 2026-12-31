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

#ifndef MCCL_TRANSPORT_H_
#define MCCL_TRANSPORT_H_

#include "device.h"
#include "graph.h"
#include "mtmlwrap.h"
#include "core.h"

#define NTRANSPORTS 4
#define TRANSPORT_UNDEFINED -1
#define TRANSPORT_P2P 0
#define TRANSPORT_SHM 1
#define TRANSPORT_NET 2
#define TRANSPORT_COLLNET 3
#define TRANSPORT_PROFILER 4

#include "proxy.h"
#include "comm.h"
#include "bootstrap.h"

extern struct mcclTransport p2pTransport;
extern struct mcclTransport shmTransport;
extern struct mcclTransport netTransport;
extern struct mcclTransport collNetTransport;
extern struct mcclTransport profilerTransport;

extern struct mcclTransport* mcclTransports[];
// Forward declarations
struct mcclRing;
struct mcclConnector;
struct mcclComm;

struct mcclPeerInfo {
  int rank;
  int musaDev;
  int mtmlDev;
  int gdrSupport;
  uint64_t hostHash;
  uint64_t pidHash;
  dev_t shmDev;
  int64_t busId;
  struct mcclComm* comm;
  int musaCompCap;
  size_t totalGlobalMem;
  // MNMTL support
  mtmlGpuFabricInfoV_t fabricInfo;
  int muMemSupport;
  int version;
  mcclGinType_t supportedGinType;
  bool crossNicSupport;
};

#define CONNECT_SIZE 512
#define MCCL_MAX_PAGE_SIZE (512L * 1024L * 1024L)
#define MCCL_REC_PAGE_SIZE (2L * 1024L * 1024L)
struct mcclConnect {
  char data[CONNECT_SIZE];
};

#if MUSART_VERSION >= 40310

#define MTLS_HANDLE_SIZE 64
struct mcclMtlsSharedRes {
  int refCount;
  bool inited;
  MUmulticastObjectProp bufProp;
  MUmulticastObjectProp signalProp;
  MUmemAccessDesc accessDesc;
  int dev;
  size_t creditUCSize;
  size_t creditMCSize;
  size_t buffUCSize;
  size_t buffMCSize;
  MUmemGenericAllocationHandle mcBuffHandle; // Multicast handle for MTLS buffer
  MUmemGenericAllocationHandle mcCreditHandle; // Multicast handle for MTLS credit buffer
  char* mcBuff; // Multicast MTLS buffer address
  char* mcCredit; // Multicast MTLS credit address
  MUmemGenericAllocationHandle ucBuffHandle; // Unicast Handle for MTLS buffer
  MUmemGenericAllocationHandle ucCreditHandle; // Unicast Handle for MTLS credit buffer
  char* ucBuff; // Unicast MTLS buffer address
  char* ucCredit; // Unicast MTLS credit address
  int nChannels;
  int nHeads;
  struct mcclShmemCollBuff mtlsShmem;
  void *mtlsShmemHandle;
};

#endif /* MUSART_VERSION >= 40310 */

struct mcclCollNetSharedRes {
  int refCount;
  int size;
  char* musaBuff;
  char* hostBuff;
  struct mcclProxyArgs* proxyAppend[2*MCCL_MAX_NETDEVS];
  void* resources;
  int nChannels;
  size_t buffSize;
};

struct mcclTransportComm {
  mcclResult_t (*setup)(struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo*, struct mcclPeerInfo*, struct mcclConnect*, struct mcclConnector*, int channelId, int connIndex);
  mcclResult_t (*connect)(struct mcclComm* comm, struct mcclConnect*, int nranks, int rank, struct mcclConnector*);
  mcclResult_t (*free)(struct mcclConnector*);
  mcclResult_t (*proxySharedInit)(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, int nChannels);
  mcclResult_t (*proxySetup)(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done);
  mcclResult_t (*proxyConnect)(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done);
  mcclResult_t (*proxyFree)(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState);
  mcclResult_t (*proxyProgress)(struct mcclProxyState* proxyState, struct mcclProxyArgs*);
  mcclResult_t (*proxyRegister)(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done);
  mcclResult_t (*proxyDeregister)(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, int* done);
};

struct mcclTransport {
  const char name[8];
  mcclResult_t (*canConnect)(int*, struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo*, struct mcclPeerInfo*);
  struct mcclTransportComm send;
  struct mcclTransportComm recv;
};

mcclResult_t mcclTransportP2pConnect(struct mcclComm* comm, int channelId, int nrecv, int* peerRecv, int nsend, int* peerSend, int connIndex);
mcclResult_t mcclTransportP2pSetup(struct mcclComm* comm, struct mcclTopoGraph* graph, int connIndex);
mcclResult_t mcclTransportCheckP2pType(struct mcclComm* comm, bool* isAllDirectP2p, bool* directMode, bool* isAllMusaP2p);
bool mcclP2pUsesMemcpy();

mcclResult_t mcclMtlsInit(struct mcclComm* comm);
mcclResult_t mcclMtlsSetup(struct mcclComm* comm, struct mcclComm* parent);
mcclResult_t mcclMtlsBufferSetup(struct mcclComm* comm);
mcclResult_t mcclMtlsTreeConnect(struct mcclComm* comm);
mcclResult_t mcclMtlsGraphRegisterBuffer(struct mcclComm *comm, const void *sendbuff, void *recvbuff, size_t sendbuffSize, size_t recvbuffSize, int *outRegBufUsed, void **outRegBufSend, void **outRegBufRecv, struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue, int* nCleanupQueueElts);
mcclResult_t mcclMtlsLocalRegisterBuffer(struct mcclComm *comm, const void *sendbuff, void *recvbuff, size_t sendbuffSize, size_t recvbuffSize, int *outRegBufUsed, void **outRegBufSend, void **outRegBufRecv);
mcclResult_t mcclMtlsDeregBuffer(struct mcclComm* comm, MUmemGenericAllocationHandle *mcHandler, MUdeviceptr ptr, int dev, size_t ucsize, size_t mcsize);
mcclResult_t mcclMtlsFree(struct mcclComm* comm);

enum { collNetRecv=0, collNetSend=1 };
bool mcclTransportCollNetSetup(struct mcclComm* comm, struct mcclTopoGraph* collNetGraph, struct mcclChannel* channel, int masterRank, int masterPeer, int collNetGraphChannelId, int type, mcclConnect* connect);
mcclResult_t mcclTransportCollNetCheck(struct mcclComm* comm, int collNetSetupFail);
mcclResult_t mcclTransportCollNetFree(struct mcclComm* comm);
mcclResult_t mcclCollnetLocalRegisterBuffer(struct mcclComm* comm, const void* userbuff, size_t buffSize, int type, int* outRegBufUsed, void** outHandle);
mcclResult_t mcclCollnetGraphRegisterBuffer(struct mcclComm* comm, const void* userbuff, size_t buffSize, int type, int* outRegBufFlag, void** outHandle, struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue, int* nCleanupQueueElts);
mcclResult_t mcclCollnetDeregBuffer(struct mcclComm* comm, struct mcclProxyConnector* proxyconn, void* handle);

mcclResult_t mcclTransportRingConnect(struct mcclComm* comm);
mcclResult_t mcclTransportTreeConnect(struct mcclComm* comm);
mcclResult_t mcclTransportPatConnect(struct mcclComm* comm);

mcclResult_t mcclCollNetSetup(mcclComm_t comm, mcclComm_t parent, struct mcclTopoGraph* graphs[]);
mcclResult_t mcclCollNetChainBufferSetup(mcclComm_t comm);
mcclResult_t mcclCollNetDirectBufferSetup(mcclComm_t comm);

mcclResult_t mcclNetDeregBuffer(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, void* handle);
mcclResult_t mcclNetLocalRegisterBuffer(mcclComm* comm, const void* userbuff, size_t buffSize, struct mcclConnector** peerConns, int nPeers, int* outRegBufFlag, void** outHandle);
mcclResult_t mcclNetGraphRegisterBuffer(mcclComm* comm, const void* userbuff, size_t buffSize, struct mcclConnector** peerConns, int nPeers, int* outRegBufFlag, void** outHandle, struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue, int* nCleanupQueueElts);

mcclResult_t mcclRegisterP2pIpcBuffer(struct mcclComm* comm, void* userbuff, size_t size, int peerRank, int* regFlag, void** regAddr, struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue);
mcclResult_t mcclRegisterP2pNetBuffer(struct mcclComm* comm, void* userbuff, size_t size, struct mcclConnector* conn, int* regFlag, void** handle, struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue);
mcclResult_t mcclRegisterCollBuffers(struct mcclComm* comm, struct mcclTaskColl* info, void* outRegBufSend[MCCL_MAX_LOCAL_RANKS], void* outRegBufRecv[MCCL_MAX_LOCAL_RANKS], struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue, bool* regNeedConnect);
mcclResult_t mcclRegisterCollMtlsBuffers(struct mcclComm* comm, struct mcclTaskColl* info, void* outRegBufSend[MCCL_MAX_LOCAL_RANKS], void* outRegBufRecv[MCCL_MAX_LOCAL_RANKS], struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue, bool* regNeedConnect);
mcclResult_t mcclMtlsRegResourcesQuery(struct mcclComm* comm, struct mcclTaskColl* info, int* recChannels);

#if MUSART_VERSION >= 40310
mcclResult_t mcclMtlsGroupCreate(struct mcclComm *comm, MUmulticastObjectProp *prop, int rank, unsigned int nranks, MUmemGenericAllocationHandle *mcHandle, char *shareableHandle);
mcclResult_t mcclMtlsGroupConnect(struct mcclComm *comm, char *shareableHandle, int rank, MUmemGenericAllocationHandle *mcHandle);
#endif

mcclResult_t mcclIpcSymmetricInit(struct mcclComm* comm);
mcclResult_t mcclIpcMapSymmetric(struct mcclComm* comm, size_t offset, size_t size, MUmemGenericAllocationHandle memHandle, void** symPtr);
mcclResult_t mcclIpcFreeSymmetric(struct mcclComm* comm, size_t size, void* symPtr);
mcclResult_t mcclIpcSymmetricFinalize(struct mcclComm* comm);
mcclResult_t mcclMtlsSymmetricInit(struct mcclComm* comm);
mcclResult_t mcclMtlsMapSymmetric(struct mcclComm* comm, size_t offset, size_t ucsize, void* ucaddr);
mcclResult_t mcclMtlsFreeSymmetric(struct mcclComm* comm, size_t ucsize, void* ucaddr);
mcclResult_t mcclMtlsSymmetricFinalize(struct mcclComm* comm);

#endif
