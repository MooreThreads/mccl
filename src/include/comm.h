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

#ifndef MCCL_COMM_H_
#define MCCL_COMM_H_

//#include "transport.h"
#include "p2p.h"
#include "collectives.h"
#include "mccl_tuner.h"
#include "proxy.h"
#include "strongstream.h"
#include "mccl_net.h"
#include "register.h"
#include "graph.h"
#include "profiler.h"
#include "allocator.h"
#include "dev_runtime.h"
#include "sym_kernels.h"
#include "ce_coll.h"
#include "rma/rma.h"

#if MUSART_VERSION < 37300
struct musaLaunchParams {
  void *func;
  dim3 gridDim;
  dim3 blockDim;
  void **args;
  size_t sharedMem;
  musaStream_t stream;
};
#endif

#define CACHE_LINE_SIZE 128
#define MEM_ALIGN 4096
#define MUSA_IPC_MIN 2097152UL

// Channels / LL tuning
#define MCCL_LL_THREAD_THRESHOLD 8
#define MCCL_LL128_THREAD_THRESHOLD 8
#define MCCL_SIMPLE_THREAD_THRESHOLD 64

struct mcclSendMem {
  union {
    struct {
      uint64_t head;
      char pad1[CACHE_LINE_SIZE-sizeof(uint64_t)];
      void* ptrExchange;
      uint64_t redOpArgExchange[2];
      char pad2[CACHE_LINE_SIZE-sizeof(void*)-2*sizeof(uint64_t)];
      int offsFifo[MCCL_STEPS];
    };
    char pad3[MEM_ALIGN];
  };
};

struct mcclRecvMem {
  union {
    struct {
      uint64_t tail;
      char pad1[CACHE_LINE_SIZE-sizeof(uint64_t)];
      struct mcclConnFifo connFifo[MCCL_STEPS];
      int flush; // For GDRCopy-based flush
    };
    char pad4[MEM_ALIGN];
  };
};

enum helperThreadState {ThreadStart, ThreadStop};

#define MCCL_IPC_POOL_SIZE (2*MCCL_MAX_LOCAL_RANKS*MCCL_MAX_OPS)

struct mcclGraphHelperResources {
  mcclComm* comm;
  pthread_mutex_t threadLock;
  pthread_cond_t  threadCond;
  enum helperThreadState threadState;
  void* ipcBases[MCCL_IPC_POOL_SIZE];
  int ipcTail;
  int ipcHead;
};

struct mcclUserRedOp {
  int freeNext; // -1=allocated, otherwise index of next free entry in array
  mcclDataType_t datatype;
  mcclDevRedOpFull opFull;
};

struct mcclNodeRanks {
  int localRanks;
  int* localRankToRank;
};

struct cliqueInfo {
  int id;
  int size;
  int *ranks;
};

struct mcclDestructor {
  struct mcclDestructor* next;
  void* obj;
  mcclResult_t(*fn)(struct mcclDestructor* me);
};

struct mcclCommCallback {
  struct mcclCommCallback* next;
  mcclResult_t(*fn)(struct mcclComm* comm, struct mcclCommCallback* cb);
};
struct mcclCommEventCallback {
  struct mcclCommEventCallback* next;
  musaEvent_t event;
  mcclResult_t(*fn)(struct mcclComm* comm, struct mcclCommEventCallback* cb);
};

struct mcclSharedResources {
  int refCount;
  struct mcclComm* owner; /* comm which creates this shared res. */
  struct mcclChannelPeer* peers[MAXCHANNELS];
  struct mcclDevChannelPeer* devPeers[MAXCHANNELS];
  /* P2P operation counter, one per channel */
  uint64_t p2pOpCount[MAXCHANNELS];
  /* Collective operation counter */
  uint64_t collOpCount;
  int tpNRanks;
  int tpNLocalRanks;
  int tpNChannels;
  int tpP2pNChannels;
  int tpP2pChunkSize;
  bool tpP2pChunkSizeExplicit;
  // Physical SIMPLE storage/stride must be inherited by resource-sharing comms.
  int tpSimpleBuffSize;
  bool tpAutoTuning;
  // Dense-AllToAll FIFO geometry belongs to the shared P2P connectors. A
  // split comm may create those connectors first, so it must inherit the
  // owner's geometry instead of falling back to the generic SIMPLE FIFO.
  int tpP2pAlltoallBufferSize;
  int tpP2pAlltoallChunkSize;
  uint64_t magic;

  // top parent rank to localRank translation table
  int* tpRankToLocalRank;
  // Internal streams
  struct mcclStrongStream deviceStream, hostStream;
  int persistentRefs;
  musaEvent_t launchEvent, scratchEvent;

  /* proxy related shared res */
  struct mcclProxyState* proxyState;

  // GIN state
  struct mcclGinState ginState;
};

struct mcclChannel {
  struct mcclChannelPeer** peers;
  struct mcclDevChannelPeer** devPeers;
  /* devPeer pointer array used for host side access */
  struct mcclDevChannelPeer** devPeersHostPtr;
  struct mcclRing ring;
  int* devRingUserRanks;
  struct mcclTree tree;

  struct mcclTree collnetChain;
  struct mcclDirect collnetDirect;

  struct mcclMtls mtls;

  int id; // index of this channel
  uint32_t workFifoProduced; // +1 successor of last used work fifo byte

  /* comm split sharable resources */
  struct mcclChannelPeer* collnetPeers;
  struct mcclDevChannelPeer* collnetDevPeers;
  struct mcclChannelPeer* mtlsPeers;
  struct mcclDevChannelPeer* mtlsDevPeers;
};

struct mcclWorkBatchList {
  struct mcclWorkBatchList* next;
  struct mcclDevWorkBatch batch;
};
struct alignas(16) mcclWorkList {
  struct mcclWorkList* next;
  enum mcclDevWorkType workType;
  int size; // Size of struct following this node
  // mcclDevWorkColl, mcclDevWorkColLReg, mcclDevWorkP2p[]...
};

struct mcclCollnetHandleList {
  struct mcclCollnetHandleList *next;
  void* collnetHandle;
  size_t size;
  const void* buffer;
  struct mcclProxyConnector* proxyconn;
};

struct mcclTaskColl {
  struct mcclTaskColl* next;
  mcclFunc_t func;
  void const* sendbuff;
  void* recvbuff;
  size_t count;
  int root;
  mcclDataType_t datatype;
  mcclRedOp_t opHost;
  struct mcclDevRedOpFull opDev;
  int chunkSteps, sliceSteps;
  mcclCollConfig_t collConfig; // resolved values, no caller-owned string/list
  uint64_t algMask;
  bool aggIsolate;
  // Computed later:
  size_t trafficBytes;
  int32_t nMaxChannels:8;
  int32_t nWarps:8;
  int32_t algorithm:8, protocol:8;
  uint32_t isCollnet:1, isMtls:1, isSymLast:1;
  uint32_t devFuncId:29;
  int regBufType;
  // number of elements in planner->ipcMemQueue associated with this collective
  int nCleanupQueueElts;

  struct mcclDevrWindow* sendWin;
  struct mcclDevrWindow* recvWin;
  void* sendMhandle;
  void* recvMhandle;
  void** sendNetHandles;
  void** recvNetHandles;
  void** srecvNetHandles;
  // index for IPC record lookup
  uintptr_t sendbuffOffset;
  uintptr_t recvbuffOffset;
  uintptr_t* sendbuffRmtAddrs;
  uintptr_t* recvbuffRmtAddrs;

  // AllToAllv-specific (nullptr for other collectives)
  const size_t* sendcounts;
  const size_t* recvcounts;
  const size_t* global_sdispls;
  const size_t* rdispls;

  // Profiler plugin
  int eActivationMask;
  void* groupApiEventHandle;
  void* collApiEventHandle;
  void* eventHandle;
  uint8_t nChannels;
};

struct mcclTaskP2p {
  struct mcclTaskP2p* next;
  mcclFunc_t func;
  mcclFunc_t collAPI;
  void* buff;
  size_t count;
  mcclDataType_t datatype;
  int root;
  size_t bytes;
  size_t tuningBytes; // original per-peer payload before Scatter segmentation
  musaEvent_t launchCompletionEvent;
  uint64_t profilerTag;

  // Profiler plugin
  int eActivationMask;
  void* groupApiEventHandle;
  void* p2pApiEventHandle;
  void* eventHandle;
  uint8_t nChannels;
};

struct mcclTaskRma {
  struct mcclTaskRma* next;
  mcclFunc_t func;
  int ctx;
  const void* srcBuff;
  size_t srcWinOffset;
  struct mcclDevrWindow* srcWinHost;
  size_t count;
  mcclDataType_t datatype;
  size_t bytes;
  int peer;
  int signalIdx;
  size_t peerWinOffset;
  struct mcclDevrWindow* peerWinHost;
  mcclSignalMode_t signalMode;
  int npeers;
  int* peers;
  int* nsignals;
  int* signalIdxs;

  int eActivationMask;
};

struct mcclKernelPlan {
  // A kernel plan is also a callback that reclaims itself. Hence this must
  // be the first member.
  struct mcclCommCallback reclaimer;

  struct mcclComm* comm;
  struct mcclKernelPlan* next;

  bool persistent; // aka captured in a graph
  bool isHostCbEnq;
  bool isSymColl;
  bool isCeColl;
  bool isRma;
  enum mcclDevWorkStorageType workStorageType;
  bool kernelSpecialized;
  void* kernelFn;
  union {
    struct mcclDevKernelArgs* kernelArgs;
    void* kernelSymArgs;
    struct mcclCeCollArgs* ceCollArgs;
    struct mcclRmaArgs* rmaArgs;
  };
  size_t kernelArgsSize;
  uint64_t channelMask; // bitset of which channels are present
  bool hasProxyOps; // does any channel have a non-empty proxyOpQueue
  int threadPerBlock;
  int cgaClusterSize;
  musaEvent_t launchCompletionEvent;

  int collOpCount; // Number of collectives in this plan.
  int nWorkBatches; // Number of work batches.
  size_t workBytes; // Sum size of all work (in the fifo) in bytes.
  struct mcclIntruQueue<struct mcclWorkList, &mcclWorkList::next> workQueue;
  struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next> cleanupQueue;
  void* workBufPersistent;

  struct mcclIntruQueue<struct mcclTaskP2p, &mcclTaskP2p::next> p2pTaskQueue;
  struct mcclIntruQueue<struct mcclTaskColl, &mcclTaskColl::next> collTaskQueue;
  struct mcclIntruQueue<struct mcclTaskRma, &mcclTaskRma::next> rmaTaskQueueProxy;
  struct mcclIntruQueue<struct mcclTaskRma, &mcclTaskRma::next> rmaTaskQueueCe;
  struct mcclIntruQueue<struct mcclProxyOp, &mcclProxyOp::enqNext> proxyOpQueue;

  // Profiler plugin
  void* groupApiEventHandle;
  void* kernelLaunchEventHandle;
  void* groupEventHandle;
};

////////////////////////////////////////////////////////////////////////////////
// Roughly sorts mcclTaskColl's by their size descending. This structure is
// self-referential, meaning that pointers it contains internally may point
// into the structure itself. This means that it is NOT memcpy-moveable:

struct mcclTaskCollSorter {
  static constexpr int UnitLog2 = 10; // 1K
  static constexpr size_t UnitSize = 1<<UnitLog2;
  static constexpr int MaxLog2 = 30; // 1GB
  static constexpr size_t MaxSize = 1ull<<MaxLog2;
  // Number of bins between powers of 2. For 4 bins, the worst case out-of-order
  // relative magnitude is (5/4)-1 = 25%
  static constexpr int BitsPerPow2 = 2;
  static constexpr int BinsPerPow2 = 1<<BitsPerPow2;
  static constexpr int BinCount = 1 + (MaxLog2-UnitLog2)*BinsPerPow2;

  struct mcclTaskColl* head;
  struct mcclTaskColl* tail;
  // Least bin such that it and all above are empty.
  int binEdge;
  // Pointer to the pointer to this bin's head node which is either the
  // previous node's `next` field or `head`.
  struct mcclTaskColl** bins[BinCount];
};

inline void mcclTaskCollSorterInsert(
    struct mcclTaskCollSorter* me, struct mcclTaskColl* x, size_t size
  ) {
  constexpr int UnitLog2 = mcclTaskCollSorter::UnitLog2;
  constexpr size_t MaxSize = mcclTaskCollSorter::MaxSize;
  constexpr int BitsPerPow2 = mcclTaskCollSorter::BitsPerPow2;
  constexpr int BinCount = mcclTaskCollSorter::BinCount;
  int bin = u32fpEncode(std::min(MaxSize, size)>>UnitLog2, BitsPerPow2);
  bin = BinCount-1 - bin; // descending bin

  if (me->bins[bin] == nullptr) {
    if (me->binEdge <= bin) {
      me->binEdge = bin+1;
      me->bins[bin] = me->tail ? &me->tail->next : &me->head;
      me->tail = x;
    } else {
      // Find successor non-empty bin after this one.
      int succ = bin+1;
      while (me->bins[succ] == nullptr) succ++;
      // What was our successor's head's previous is now our head's previous.
      me->bins[bin] = me->bins[succ];
      // The first node we insert is our tail, so that becomes our successor's
      // head's new previous.
      me->bins[succ] = &x->next;
    }
  }
  // Push a new head for this bin.
  x->next = *me->bins[bin];
  *me->bins[bin] = x;
}

inline bool mcclTaskCollSorterEmpty(struct mcclTaskCollSorter* me) {
  return me->head == nullptr;
}

// Reset sorter and return sorted linked list of its coll tasks.
inline struct mcclTaskColl* mcclTaskCollSorterDequeueAll(struct mcclTaskCollSorter* me) {
  struct mcclTaskColl* head = me->head;
  if (head != nullptr) memset(me, 0, sizeof(*me));
  return head;
}

////////////////////////////////////////////////////////////////////////////////

struct mcclMusaStreamList {
  struct mcclMusaStreamList *next;
  musaStream_t stream;
};

struct mcclKernelPlanner {
  //////////////////////////////////////////////////////////////////////////////
  // State for accumulating tasks between mcclGroupStart/End()
  //////////////////////////////////////////////////////////////////////////////

  struct Peer {
    bool sendSeen, recvSeen;
    struct mcclIntruQueue<struct mcclTaskP2p, &mcclTaskP2p::next> sendQueue;
    struct mcclIntruQueue<struct mcclTaskP2p, &mcclTaskP2p::next> recvQueue;
  };
  struct mcclTaskCollSorter collSorter;
  struct Peer* peers/*[nRanks]*/;
  int nTasksColl, nTasksP2p, nTasksRma;
  int nTasksP2pSend, nTasksP2pRecv;
  musaEvent_t userLaunchEvent;
  musaEvent_t lastKernelLaunchEvent;
  bool persistent;
  int funcId;
  // The list of user streams aggregated over all tasks present.
  struct mcclMusaStreamList* streams;
  // The most recent user stream. Ignored if streams==nullptr
  musaStream_t streamRecent;
  // The graph capturing all user streams or invalid if none. Thus we restrict the
  // user that all streams must be captured in the same graph or not captured
  // at all. Technically we could probably relax this, but that would mean
  // collecting a different `mcclTasks` per graph and one for non-graph.
  struct mcclMusaGraph capturingGraph;

  //////////////////////////////////////////////////////////////////////////////
  // Lists of tasks to be assembled into plans.
  //////////////////////////////////////////////////////////////////////////////

  struct mcclIntruQueue<struct mcclTaskColl, &mcclTaskColl::next> collTaskQueue;
  struct mcclIntruQueue<struct mcclTaskColl, &mcclTaskColl::next> collCeTaskQueue;
  struct mcclIntruQueue<struct mcclTaskColl, &mcclTaskColl::next> collSymTaskQueue;
  struct mcclIntruQueue<struct mcclTaskRma, &mcclTaskRma::next>* rmaTaskQueues;
  struct mcclIntruQueue<struct mcclWorkList, &mcclWorkList::next> collWorkQueue;
  struct mcclIntruQueue<struct mcclWorkList, &mcclWorkList::next> tmpCollWorkQueue;
  struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next> collCleanupQueue;

  //////////////////////////////////////////////////////////////////////////////
  // State for building current (Work-In-Progress) plan:
  //////////////////////////////////////////////////////////////////////////////

  struct WipPlan {
    struct Channel {
      struct {
        int workBytes; // Sum size of work metadata referenced by this batch.
        int nP2ps; // Number of p2p works in this batch
        int p2pRounds[MCCL_MAX_DEV_WORK_P2P_PER_BATCH]; // which rounds are present in this batch.
      } wipBatch; // work-in-progress batch which will be next tail of workBatchQueue
      int nWorkBatchesP2p; // number of p2p batches for this channel.
      struct mcclIntruQueue<struct mcclWorkBatchList, &mcclWorkBatchList::next> workBatchQueue;
      struct mcclIntruQueue<struct mcclProxyOp, &mcclProxyOp::enqNext> proxyOpQueue;
    } channels[MAXCHANNELS];
  } wipPlan;

  //////////////////////////////////////////////////////////////////////////////
  // State for launching built plans:
  //////////////////////////////////////////////////////////////////////////////

  // List of kernel plans built form tasks.
  struct mcclIntruQueue<struct mcclKernelPlan, &mcclKernelPlan::next> planQueue;
  // First of the unlaunched kernels in `planQueue`
  struct mcclKernelPlan* unlaunchedPlansHead;
};

#define MCCL_MAGIC 0x0280028002800280 // Miko; 0x28 retained as the historical magic value.

typedef enum mcclGroupTaskType {
  mcclGroupTaskTypeCollective = 0,
  mcclGroupTaskTypeSymRegister = 1,
  mcclGroupTaskTypeNum = 2,
} mcclGroupTaskType_t;

struct mcclCommSymTeams;

struct mcclComm {
  uint64_t startMagic;
  struct mcclMemoryStack memPermanent, memScoped;
  // List of destructors to run when comm is destructed
  struct mcclDestructor* destructorHead;

  struct mcclMusaContext* context;
  struct mcclSharedResources* sharedRes;
  /* map to top parent ranks. */
  int* topParentRanks;
  int* topParentLocalRanks;
  struct mcclChannel channels[MAXCHANNELS];
  struct mcclPeerInfo* peerInfo;
  struct mcclTopoSystem* topo;
  float maxNetBw;  // max single-NIC bandwidth in GB/s, set after topo init
  struct mcclProxyConnector* gproxyConn;
  struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next> legacyRegCleanupQueue;
  bool peerInfoValid;

  mcclNet_t* mcclNet;
  void* netContext;
  void* ginContext;
  int netPluginIndex;
  int mcclNetVer;
  mcclNetDeviceType netDeviceType;
  mcclCollNet_t* mcclCollNet;
  void* collNetContext;
  void* bootstrap;
  bool isGrow; // true if this comm is created via mcclCommGrow
  // Bitmasks for mcclTransportP2pSetup
  uint64_t* connectSend;
  uint64_t* connectRecv;
  struct mcclTopoGraph graphs[MCCL_NUM_ALGORITHMS];
  int maxTreePattern;
  bool initAlgoChannels[MCCL_NUM_ALGORITHMS];
  bool runtimeConn; // if dynamic connection is supported
  bool directMode; // if any process manages more than one local rank
  int muMemSupport;

  uint64_t magic; // Magic number for all network communication. Not a security key -- only goal is to detect mismatches.

  uint64_t commHash;
  int rank;    // my rank in the communicator
  int nRanks;  // number of GPUs in communicator
  int musaDev; // my musa device index
  int mtmlDev; // my mtml device index
  int compCap; // compute capability of the GPU
  int minCompCap, maxCompCap; // min/max compute capability in the communicator
  int64_t busId;   // my PCI bus ID in int format
  cpu_set_t cpuAffinity; // CPU affinity of the GPU
  int musaArch; // matches __MUSA_ARCH__ of device

  int cpuArch;   // architecture - As defined in src/include/graph.h, e.g. x86/arm/ppc/mixed
  int cpuVendor; // vendor - As defined in src/include/graph.h

  int node;
  int nNodes;
  int localRank;
  int localRanks;
  int maxLocalRanks;
  int minLocalRanks;
  int* rankToNode;
  int* rankToLocalRank;
  int* localRankToRank;
  // localRanks and localRanktoRank for all nodes
  struct mcclNodeRanks* nodeRanks;
  // MNMTL: Multi-Node MTLink
  int MNMTL; // true when MNMTL is available
  struct cliqueInfo clique; // Our MNMTL clique information
  int cliqueRank; // Our rank within the MNMTL clique

  // MTL Domain info
  mcclMtlDomainInfo_v5_t mtlDomainInfo;

  bool checkPointers;
  bool dmaBufSupport;

  // Counter for tracking MUSA launches (P2P and collectives included)
  uint64_t opCount;
  // Collective operation counter
  uint64_t collOpCount;

  // Channels for collectives
  int nChannels; // connection nChannels
  int collChannels; // original topology/user channel budget before automatic growth
  int autoCollChannelTarget; // MP-bounded native-collective target; 0 disables
  int mtlsChannels; // enqueue nChannels
  // all mtls heads stored to check if we can splitShare
  int mtlsHeads[MAXCHANNELS];
  // Channels (per peer) for p2p
  int p2pnChannels;
  int p2pnChannelsPerPeer;
  int p2pMaxPeers;
  int p2pSchedGroupSize;

  // Should this comm allocate LL buffers for network P2P connections?
  bool allocP2pNetLLBuffers;

  // Buffer sizes
  int buffSizes[MCCL_NUM_PROTOCOLS];
  int p2pChunkSize;
  bool p2pChunkSizeExplicit;
  bool autoTuning; // enable existing per-op work-granularity heuristics
  bool autoTuningP2p; // enable the same heuristics for P2P work selection
  // Dense-AllToAll-only chunk/FIFO sizing. Kept separate from p2pChunkSize so
  // an explicit MCCL_BUFFSIZE does not disable the larger AllToAll pipeline.
  int p2pAlltoallBufferSize;
  int p2pAlltoallChunkSize;
  int mtlsChunkSize;

  // Tuner values
  mcclTunerConstants_t tunerConstants;
  ssize_t threadThresholds[MCCL_NUM_ALGORITHMS][MCCL_NUM_PROTOCOLS];
  float latencies[MCCL_NUM_FUNCTIONS][MCCL_NUM_ALGORITHMS][MCCL_NUM_PROTOCOLS];
  float bandwidths[MCCL_NUM_FUNCTIONS][MCCL_NUM_ALGORITHMS][MCCL_NUM_PROTOCOLS];
  int maxThreads[MCCL_NUM_ALGORITHMS][MCCL_NUM_PROTOCOLS];

  /* This attribute can indicate the states of communicators and return code of
   * asynchronous MCCL operations. */
  mcclResult_t asyncResult;

  // Flag to ask MCCL kernels to abort
  uint32_t* abortFlag;
  uint32_t* abortFlagDev;
  int* abortFlagRefCount;
  uint32_t* childAbortFlag;
  uint32_t* childAbortFlagDev;
  uint32_t destroyFlag;
  uint32_t revokedFlag;

  // Device side of the communicator (for musaFree's)
  struct mcclKernelComm* devComm; // actually = &mcclKernelCommAndChannels::comm

  uint32_t workArgsBytes; // max size of kernel args
  uint32_t workFifoBytes; // size of workFifoBuf, power of 2
  void* workFifoBuf;
  void* workFifoBufDev;
  void* workFifoBufGdrHandle;

  // Monotonic number of bytes (mod 1<<32) sent to fifo.
  uint32_t workFifoProduced;
  uint32_t workFifoProducedLastRecorded;
  uint32_t workFifoConsumed;

  // Intra-process sync
  struct mcclComm* intraComm0; // leader of intra-process comms (self possible)
  struct mcclComm* intraNext; // next of intra-process comms, intraComm0 is head
  int intraRank;
  int intraRanks;
  uint32_t intraBarrierPhase;
  char intraPad1[64 - sizeof(uint64_t)];
  uint64_t intraBarrierCounter; // only used if this is intraComm0
  char intraPad2[64 - sizeof(uint64_t)];
  uint64_t intraBarrierGate; // only used if this is intraComm0

  struct mcclProxyState* proxyState;
  int proxyRefCountOld; /* store proxy post-atomic-sub refcount */
  // Whether this communicator uses collNet
  bool isOneRPN;
  uint8_t collNetSupportMatrix[4/*sum,prod,max,min*/][mcclNumTypes];
  int* collNetHeads;
  int collNetHeadsNum;
  int* collNetDenseToUserRank;
  int* collNetUserToDenseRank;
  /* sharable collNet proxy progress resource. */
  struct mcclCollNetSharedRes* collNetSharedRes;

  // MTLink SHARP (MTLS) support
  int mtlsSupport;
  int mtlsRegSupport;
  /* sharable MTLS resource. */
  struct mcclMtlsSharedRes* mtlsResources;

  // pools backed by comm->memPermanent
  struct mcclMemoryPool memPool_mcclTaskColl;
  struct mcclMemoryPool memPool_mcclTaskP2p;
  struct mcclMemoryPool memPool_mcclTaskRma;
  struct mcclMemoryPool memPool_mcclProxyOp;
  struct mcclMemoryPool memPool_mcclKernelPlan;

  // Next comm in this thread's active mcclGroup[Start|End](). Holds "0x1" when
  // this comm is not yet in a group.
  struct mcclComm* groupNext[mcclGroupTaskTypeNum];
  // Subset of those in groupNext list. Holds 0x1 if not needing preconnect.
  struct mcclComm* preconnectNext;
  int localPersistentRefs; // number of persistent plan-lists capturing this comm
  struct P2pSchedulePair { int sendRank; int recvRank; } *p2pSchedule;

  struct mcclKernelPlanner planner;

  musaMemPool_t memPool;
  // Queue of events and associated callbacks for cleaning up asynchronous work.
  // Using this is preferable to using MUSA host callbacks because host callbacks
  // won't allow the work following the callback to run until the callback completes,
  // which comes at expense to perf.
  struct mcclIntruQueue<struct mcclCommEventCallback, &mcclCommEventCallback::next> eventCallbackQueue;

  // user-created reduction ops
  int userRedOpCapacity, userRedOpFreeHead;
  mcclUserRedOp *userRedOps;

  // Queue of things for the main thread to do
  int reclaimSteps;
  struct mcclIntruQueueMpsc<struct mcclCommCallback, &mcclCommCallback::next> callbackQueue;

  mcclConfig_t config;
  // initState is to more conveniently reclaim resources when errors happen.
  mcclResult_t initState;
  // flag to indicate if mcclCommFinalize() is called
  bool finalizeCalled;
  // shared structures for finalization
  int finalizeRankCnt;
  // group job to support multi-thread FT
  struct mcclGroupJob *groupJob;

  // Flag indicating if this communicator shares resources with parent or children
  bool shareResources;

  // Tuning plugin
  int tunerPluginLoaded;
  mcclTuner_t* tuner;
  void *tunerContext;

  // Profiler plugin
  void* profilerContext;
  uint64_t seqNumber[MCCL_NUM_FUNCTIONS];
  struct mcclProfilerProxy profiler;

  // CE Collective
  struct mcclCeColl ceColl;
  struct mcclIntruQueue<struct mcclCeInitTask, &mcclCeInitTask::next> ceInitTaskQueue;
  struct mcclCeReduceColl ceAllreduceColl;
  struct mcclCeReduceColl ceReduceScatterColl;
  struct mcclCeAllGatherColl ceAllgatherColl;
  struct mcclCeAllGatherColl ceAllgatherInplaceColl;
  struct mcclCeAlltoAllColl ceAlltoallColl;
  struct mcclRmaState rmaState;
  struct mcclIntruQueue<struct mcclRmaCeInitTask, &mcclRmaCeInitTask::next> rmaCeInitTaskQueue;

  struct mcclMemManager* memManager;

  // buffer registration cache
  struct mcclRegCache regCache;
  int isAllMtlink;
  bool isAllDirectP2p; // Subject to MCCL_P2P_LEVEL (for local ranks only).
  bool isAllMusaP2p; // Raw MUSA capability (for local ranks only).
  int symmetricSupport;
  bool useNetPXN;
  bool useGdr;
  mcclGinConnectionType_t globalGinSupport;
  int splitCount;
  bool hasUnconsumedUniqueId;
  uint64_t unconsumedUniqueIdMagic;

  struct mcclDevrState devrState; // The symmetric runtime state
  struct mcclSymkState symkState; // The symmetric kernels state (built on previous)

  uint64_t endMagic;
};

inline struct mcclMusaGraph mcclMusaGraphNoneForComm(const struct mcclComm* comm) {
  return mcclMusaGraphNone(comm->config.graphUsageMode);
}

static_assert(offsetof(struct mcclComm, startMagic) == 0, "startMagic must be the first field of mcclComm");
static_assert(offsetof(struct mcclComm, endMagic) == sizeof(struct mcclComm) - sizeof(uint64_t), "endMagic must be the last field of mcclComm");

enum mcclLaunchMode {
  mcclLaunchModeInvalid=0,
  mcclLaunchModeParallel,
  mcclLaunchModeGroup
};
extern enum mcclLaunchMode mcclParamLaunchMode;

void mcclCommPushFree(struct mcclComm* comm, void* buf);
void mcclCommPushMusaFree(struct mcclComm* comm, void* buf);
void mcclCommPushMusaHostFree(struct mcclComm* comm, void* buf);
void mcclCommPushMusaGdrFree(struct mcclComm* comm, void* handle);

inline mcclResult_t mcclCommPollCallbacks(struct mcclComm* comm, bool waitSome) {
  mcclResult_t result = mcclSuccess;
  struct mcclCommCallback* cb = mcclIntruQueueMpscDequeueAll(&comm->callbackQueue, waitSome);
  while (cb != nullptr) {
    struct mcclCommCallback* next = cb->next;
    mcclResult_t res1 = cb->fn(comm, cb); // may reclaim memory of cb
    if (res1 != mcclSuccess) result = res1;
    cb = next;
  }
  MCCLCHECK(result);
  return mcclSuccess;
}

inline mcclResult_t mcclCommPollEventCallbacks(struct mcclComm *comm, bool waitSome) {
  mcclResult_t result = mcclSuccess;
  musaStreamCaptureMode mode = musaStreamCaptureModeRelaxed;
  MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
  while (true) {
    struct mcclCommEventCallback* cb = mcclIntruQueueHead(&comm->eventCallbackQueue);
    if (cb == nullptr) break;
    musaError_t ok;
    if (waitSome) {
      ok = musaEventSynchronize(cb->event);
      waitSome = false;
    } else {
      ok = musaEventQuery(cb->event);
      if (ok == musaErrorNotReady) break;
    }
    mcclIntruQueueDequeue(&comm->eventCallbackQueue);
    if (ok == musaSuccess) {
      MCCLCHECKGOTO(cb->fn(comm, cb), result, finish);
    } else {
      MUSACHECKGOTO(ok, result, finish);
    }
  }
finish:
  MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
  return mcclSuccess;
}

inline void mcclCommIntraBarrierIn(struct mcclComm* comm, uint32_t x) {
  int phase = comm->intraBarrierPhase;
  if (comm->intraRanks == 1) {
    // Release everyone (just me).
    comm->intraBarrierGate = (uint64_t(x)<<32) | (phase^1);
  } else {
    struct mcclComm* comm0 = comm->intraComm0;
    uint64_t count = __atomic_add_fetch(&comm0->intraBarrierCounter, (uint64_t(x)<<32) + 1, __ATOMIC_RELEASE);
    if (uint32_t(count) == uint32_t(comm->intraRanks)) {
      // Reset.
      __atomic_store_n(&comm0->intraBarrierCounter, 0, __ATOMIC_RELAXED);
      // Release everyone.
      __atomic_store_n(&comm0->intraBarrierGate, (count>>32<<32) | (phase^1), __ATOMIC_RELEASE);
    }
  }
}

// returns sum of x values contributed to mcclCommIntraBarrierIn(comm, x)
inline uint32_t mcclCommIntraBarrierOut(struct mcclComm* comm) {
  struct mcclComm* comm0 = comm->intraComm0;
  comm->intraBarrierPhase ^= 1;
  uint32_t phase = comm->intraBarrierPhase;
  uint64_t gate = __atomic_load_n(&comm0->intraBarrierGate, __ATOMIC_RELAXED);
  if ((gate & 1) != phase) {
    uint64_t t0 = clockNano();
    do {
      // Spin vigorously for first 5us.
      if (clockNano()-t0 >= 5*1000) sched_yield();
      gate = __atomic_load_n(&comm0->intraBarrierGate, __ATOMIC_RELAXED);
    } while ((gate & 1) != phase);
  }
  if (comm->intraRanks != 1) __atomic_thread_fence(__ATOMIC_ACQUIRE);
  return gate>>32;
}

// Scrambles the bits of non-builtin values of mcclRedOp_t according to the
// communicator memory address. Used to catch bugs so that integer handles
// associated with this communicator won't collide with handles of other
// communicatrs. This function is its own inverse.
static inline mcclRedOp_t mcclUserRedOpMangle(mcclComm *comm, mcclRedOp_t op) {
  // Preserve the built-in values.
  if(int(op) < int(mcclNumOps))
    return op;
  uint64_t h = reinterpret_cast<uint64_t>(comm);
  h ^= h >> 32;
  h *= 0x9e3779b97f4a7c13u; // Knuth's 64-bit magical hash constant
  h >>= 32; // h is now an excellent 32-bit hash of the comm pointer
  h &= int(mcclMaxRedOp); // mcclMaxRedOp is a power of 2 minus 1
  int op1 = int(h) ^ int(op);
  // Since builtin values are preserved, we also have to preserve their preimage.
  return op1 < int(mcclNumOps) ? op : mcclRedOp_t(op1);
}

mcclResult_t mcclCommEnsureReady(mcclComm_t comm);
mcclResult_t mcclCommSetAsyncError(mcclComm_t comm, mcclResult_t nextState);

#endif
