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

#ifndef MCCL_PROXY_H_
#define MCCL_PROXY_H_

#include "device.h"
#include "info.h"
#include "socket.h"
#include "ipcsocket.h"
#include "mccl_net.h"
#include <pthread.h>
#include "shmutils.h"
#include "p2p.h"
#include "collectives.h"
#include "gin/gin_host.h"

typedef enum : uint8_t {
  mcclPatternRing,
  mcclPatternRingTwice,
  mcclPatternPipelineFrom,
  mcclPatternPipelineTo,
  mcclPatternTreeUp,
  mcclPatternTreeDown,
  mcclPatternTreeUpDown,
  mcclPatternCollnetChain,
  mcclPatternCollnetDirect,
  mcclPatternMtls,
  mcclPatternMtlsTree,
  mcclPatternPatUp,
  mcclPatternPatDown,
  mcclPatternSend,
  mcclPatternRecv,
  mcclPatternProfiler,
} mcclPattern_t;

enum mcclProxyOpState { mcclProxyOpNone, mcclProxyOpReady, mcclProxyOpProgress };

typedef enum : uint8_t {
  mcclProxyRegAddrNone = 0,
  mcclProxyRegAddrRing = 1,
  mcclProxyRegAddrLinearP2p = 2,
} mcclProxyRegAddrMode_t;

struct mcclProxyArgs;
typedef mcclResult_t (*proxyProgressFunc_t)(struct mcclProxyState*, struct mcclProxyArgs*);

#define MCCL_PROXY_MAX_SUBS MAXCHANNELS
static_assert(2*MCCL_MAX_DEV_WORK_P2P_PER_BATCH <= MAXCHANNELS, "Not enough sub space for max work elements");

union mcclProxyOpSpecifics {
  struct {
    size_t sizePerRank;
    int nNodes, node;
  } collnetDirect;
};

struct mcclProxyOp {
  struct mcclProxyConnection* connection;
  ssize_t nbytes;
  uint64_t opCount;
  int root;
  int next;
  int nsteps;
  size_t chunkSize;
  size_t sliceSize;
  size_t loopSize;
  size_t loopOffset;
  size_t channelSize;
  uint8_t sliceSteps;
  uint8_t chunkSteps;
  uint8_t channelId;
  uint8_t /*mcclDataType_t*/ dtype;
  uint8_t /*mcclDevRedOp_t*/ redOp;
  uint8_t /*mcclFunc_t*/ coll;
  uint8_t /*mcclFunc_t*/ collAPI;
  uint8_t /*mcclPattern_t*/ pattern;
  uint8_t protocol;
  uint8_t algorithm;
  uint8_t reg;
  mcclProxyRegAddrMode_t regAddrMode;
  // collnet/p2p/coll buffer reg handles
  void* sendMhandle;
  void* recvMhandle;
  uint8_t* sendbuff;
  uint8_t* recvbuff;
  int isOneRPN;
  RingAlgorithm *ringAlgo;
  union mcclProxyOpSpecifics specifics;
  int nChannels;
  int nPeers;

  // Profiler plugin
  union {
    struct mcclTaskColl* coll;
    struct mcclTaskP2p* p2p;
  } task;

  // Profiler work counter increment flag. Set to 'true' if the profiler work counter for this channel needs increment.
  // Always 'true' for collective operations. Grouped p2p operations are fused into one <send, recv> pair in the GPU kernel,
  // meaning the GPU profiler code increments the work counter for the pair rather than the individual p2p. For this
  // reason, the incWorkCounter flag is used to avoid incrementing the work counter twice in the host code. This is done
  // by setting incWorkCounter to 'true' only for one of the p2ps in the pair during enqueue.
  bool incWorkCounter;
  int eActivationMask;
  void* taskEventHandle;
  int rank;
  int peer;
  pid_t pid;
  void* profilerContext;
  uint64_t workCounter;

  struct mcclProxyOp *enqNext;
};

struct mcclProxySubArgs;

struct mcclProxyEventHandle {
  void* stepEventHandle;
  struct mcclProxySubArgs* subArgPtr;
};

struct mcclProxySubArgs {
  struct mcclProxyConnection* connection;
  int reg;
  mcclProxyRegAddrMode_t regAddrMode;
  // collnet handles
  void* sendMhandle;
  void* recvMhandle;
  uint8_t* sendbuff;
  uint8_t* recvbuff;
  size_t offset;
  ssize_t loopSize;
  ssize_t loopOffset;
  int channelId;
  int nsteps;
  ssize_t nbytes;
  ssize_t chunkSize;
  int peer;
  int isOneRPN;
  RingAlgorithm *ringAlgo;
  int groupSize; // Number of consecutive sub operations sharing the same recvComm
  uint64_t base;
  uint64_t posted;
  uint64_t received;
  uint64_t flushed;
  uint64_t transmitted;
  uint64_t done;
  uint64_t end;
  int regBufferReady;
  uint8_t /*mcclFunc_t*/ collAPI; // Keep the API tag for each merged sub-operation.
  void* requests[MCCL_STEPS];

  // Profiler plugin
  int eActivationMask;
  int rank;
  pid_t pid;
  void* profilerContext;
  void* taskEventHandle;
  void* opEventHandle;
  void* kernelEventHandle;
  struct mcclProxyEventHandle pHandles[MCCL_STEPS];
  size_t transSize;
  uint64_t workCounter;

  void* recvRequestsCache[MCCL_STEPS];
  int recvRequestsSubCount;
};

struct mcclProxyArgs {
  struct mcclProxySubArgs subs[MCCL_PROXY_MAX_SUBS];
  proxyProgressFunc_t progress;
  int nsubs;
  int done;
  int onePPN;
  uint64_t opCount;
  int sliceSteps;
  int chunkSteps;
  size_t chunkSize;
  size_t totalSendSize;
  size_t totalRecvSize;
  size_t sendSizePerRound;
  size_t recvSizePerRound;
  uint8_t /*mcclDataType_t*/ dtype;
  uint8_t /*mcclDevRedOp_t*/ redOp;
  uint8_t /*mcclPattern_t*/ pattern;
  uint8_t /*mcclFunc_t*/ coll;
  uint8_t /*mcclFunc_t*/ collAPI;
  uint8_t protocol;
  uint8_t algorithm;
  int state;
  char* sharedBuff[MCCL_STEPS];
  int sharedSize[MCCL_STEPS];
  int nChannels;
  int nPeers;

  int idle;

  // Element linking
  struct mcclProxyArgs* next;
  struct mcclProxyArgs* nextPeer;
  struct mcclProxyArgs** proxyAppendPtr;

  union mcclProxyOpSpecifics specifics;
};
#define MCCL_MAX_NETDEVS 128

// ProxyOps are used to communicate between main thread and service thread
// Make sure we have enough to store two full rounds of operations on all channels.
// Otherwise we'd be unable to post half of them to free new elements. Each
// p2p work contains a send and recv proxy op hence the 2x before it.
#define MAX_OPS_PER_PEER (2*MAXCHANNELS*2*MCCL_MAX_DEV_WORK_P2P_PER_BATCH)
#define MCCL_PROXY_CONNECTION_ERROR_CAPACITY 1024

struct mcclProxyOpsPool {
  struct mcclProxyOp ops[MAX_OPS_PER_PEER*MCCL_MAX_LOCAL_RANKS];
  volatile int nextOps;
  volatile int nextOpsEnd;
  volatile int freeOps[MCCL_MAX_LOCAL_RANKS];
  // Fatal progress errors are published by physical proxy connection.  The
  // client compares the opaque connection token with the connectors referenced
  // by its communicator, so split communicators sharing that connection see
  // the error while unrelated connections remain healthy.
  struct {
    uintptr_t connection;
    mcclResult_t result;
  } connectionErrors[MCCL_PROXY_CONNECTION_ERROR_CAPACITY];
  volatile int connectionErrorCount;
  pthread_mutex_t mutex;
  pthread_cond_t cond;
};

struct mcclProxyOps {
  mcclProxyOpsPool* pool;
  mcclShmHandle_t handle;
  int count;
  int freeOp;
  int nextOps;
  int nextOpsEnd;
};

struct mcclProxySharedP2p {
  int refcount;
  int size;
  char* musaBuff;
  char* hostBuff;
  // MUSA IPC
  mcclIpcDesc ipcDesc;
  struct mcclProxyArgs* proxyAppend[MAXCHANNELS]; // Separate send and recv
};

struct mcclProxyPeer {
  struct mcclProxySharedP2p send;
  struct mcclProxySharedP2p recv;
};

struct mcclSharedNetComms {
  int activeConnect[MAXCHANNELS];
  int activeAccept[MAXCHANNELS];
  void* sendComm[MAXCHANNELS];
  void* recvComm[MAXCHANNELS];
  int sendRefCount[MAXCHANNELS];
  int recvRefCount[MAXCHANNELS];
};

struct mcclProxyPool;
struct mcclProxyProgressState {
  // Used by main threads to send work to progress thread
  struct mcclProxyOpsPool* opsPool;
  mcclShmHandle_t handle;
  char opsPoolShmSuffix[6];

  pthread_t thread;
  volatile int stop;
  struct mcclProxyPeer** localPeers;
  struct mcclSharedNetComms* netComms[MCCL_MAX_NETDEVS];
  struct mcclProxyArgs* active;
  struct mcclProxyArgs* pool;
  struct mcclProxyPool* pools;
  int nextOps;
};

// Expected proxy response fifo
struct mcclExpectedProxyResponse {
  void*                             opId;
  int                               respSize;
  bool                              done;
  void*                             respBuff;
  mcclResult_t                      res;
  struct mcclExpectedProxyResponse* next;
};

struct mcclProxyAsyncOp {
  int type;
  struct mcclProxyConnection* connection;
  int reqSize, respSize;
  char *reqBuff, *respBuff;
  void* opId;
  mcclProxyAsyncOp* next;
};

struct mcclProxyLocalPeer {
  struct mcclSocket sock;
  int tpRank;
  int tpLocalRank;
  mcclProxyAsyncOp* asyncOps;
  int asyncOpCounter;
};

// Common response header for all proxyOps
// We pack this into a struct to reduce the number of blocking send and recv calls
struct mcclProxyRpcResponseHeader {
  void* opId;
  mcclResult_t res;
  int respSize;
};

// UDS support
struct mcclIpcHdr {
  int type;
  int rank;
  int reqSize;
  int respSize;
  void *opId;
  uint64_t data[16]; // 128-bytes
};

struct mcclProxyState {
  int refCount;
  int tpRank;
  int tpnRanks;
  int tpLocalnRanks;
  int musaDev;
  int p2pnChannels;
  int p2pChunkSize;
  int nChannels;
  int buffSizes[MCCL_NUM_PROTOCOLS];
  bool allocP2pNetLLBuffers;
  bool dmaBufSupport;
  mcclNet_t* mcclNet;
  mcclCollNet_t* mcclCollNet;
  struct mcclGinState* ginState;

  uint32_t* abortFlag;
  // Host-mapped allocation shared with device code. The proxy progress thread
  // may publish a fatal transport error here so a blocked kernel can exit.
  uint32_t* abortFlagDev;
  bool directMode;
  // Service threads
  pthread_t thread;
  pthread_t threadUDS;
  struct mcclSocket* listenSock;
  struct mcclIpcSocket ipcSock;
  int stop;
  MUcontext musaCtx;
  mcclResult_t asyncResult;

  // Used by main thread
  union mcclSocketAddress* peerAddresses;
  struct mcclSocket* peerSocks;
  struct mcclProxyOps* proxyOps;
  void** sharedDevMems;
  struct mcclIpcSocket peerIpcSock; // muMEM API support (UDS)
  uint64_t *peerAddressesUDS; // muMem API support (UDS)

  // Progress thread
  struct mcclProxyProgressState progressState;

  // Network plugin
  void* netContext;
  mcclNetAttr_t netAttr;
  void* collNetContext;

  // Profiler plugin
  void* profilerContext;
  uint64_t ebpfCommHash;

  // Queue of expected responses from the proxy
  struct mcclExpectedProxyResponse* expectedResponses;
};

enum proxyConnectState {
  connUninitialized     = 0,
  connInitialized       = 1,
  connSharedInitialized = 2,
  connSetupDone         = 3,
  connConnected         = 4,
  numConnStates         = 5
};

struct mcclProxyConnection {
  int send, transport, shared;
  int tpLocalRank, sameProcess;
  mcclResult_t asyncResult;
  int errorPublished;
  struct mcclSocket* sock;
  struct mcclTransportComm* tcomm;
  struct mcclProxyArgs *proxyAppend;
  struct mcclProxyArgs **proxyAppendPtr;
  void* transportResources;
  mcclNetDeviceHandle_t* netDeviceHandle;
  void* mhandles[MCCL_NUM_PROTOCOLS];
  proxyConnectState state;
  struct mcclCollNetSharedRes* collNet;
  int needsProxyProgress;
};

typedef mcclResult_t (*threadFunc_t)(struct mcclProxyArgs*);

enum proxyMode {
  proxyRing = 0,
  proxyFrom = 1,
  proxyTo = 2
};

mcclResult_t mcclProxySaveOp(struct mcclComm* comm, struct mcclProxyOp* proxyOp, bool *justInquire);
mcclResult_t mcclProxyStart(struct mcclComm* comm);
mcclResult_t mcclProxyInit(struct mcclComm* comm, struct mcclSocket* sock, union mcclSocketAddress* peerAddresses, uint64_t *peerAddressesUDS);
mcclResult_t mcclProxyCreate(struct mcclComm* comm);
mcclResult_t mcclProxyConnect(struct mcclComm* comm, int transport, int send, int proxyRank, struct mcclProxyConnector* proxyConn);
mcclResult_t mcclProxyGetAsyncError(struct mcclComm* comm, mcclResult_t* asyncError);

// NB: mcclProxyMsgTypeStr[] in proxy.cc needs to match
enum mcclProxyMsgType {
  mcclProxyMsgInit = 1,
  mcclProxyMsgSharedInit = 2,
  mcclProxyMsgSetup = 3,
  mcclProxyMsgConnect = 4,
  mcclProxyMsgStart = 5,
  mcclProxyMsgClose = 6,
  mcclProxyMsgAbort = 7,
  mcclProxyMsgStop = 8,
  mcclProxyMsgGetFd = 9, // muMem API support (UDS)
  mcclProxyMsgQueryFd = 10,
  mcclProxyMsgRegister = 11,
  mcclProxyMsgDeregister = 12
};

// This function is called by a client of the proxy that needs to invoke any of the non-progress proxyOp types
// Call this function on the client, supplying a locally unique opId. Then, poll on the return value of
// mcclPollProxyResponse(), supplying the same opId to confirm the operation has completed
mcclResult_t mcclProxyCallAsync(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, int type, void* reqBuff, int reqSize, int respSize, void* opId);

// This function will internally call mcclProxyCallAsync() and spin until mcclPollProxyResponse() confirms the result is received
mcclResult_t mcclProxyCallBlocking(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, int type, void* reqBuff, int reqSize, void* respBuff, int respSize);
mcclResult_t mcclPollProxyResponse(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, void* respBuff, void* opId);

// UDS support
mcclResult_t mcclProxyClientGetFdBlocking(struct mcclComm* comm, int rank, void *handle, int* convertedFd);
mcclResult_t mcclProxyClientQueryFdBlocking(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, int localFd, int* rmtFd);

mcclResult_t mcclProxyStop(struct mcclComm* comm);
mcclResult_t mcclProxyShmUnlink(struct mcclComm* comm);
mcclResult_t mcclProxyDestroy(struct mcclComm* comm);
#endif
