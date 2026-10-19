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

#ifndef MCCL_DEVICE_H_
#define MCCL_DEVICE_H_

#include "mccl.h"
#include "mccl_tuner.h"
#include "bitops.h"
#include <algorithm>
#include <stdint.h>
#include <sys/types.h>

extern const char* mcclFuncStr[MCCL_NUM_FUNCTIONS];

extern const char* mcclAlgoStr[MCCL_NUM_ALGORITHMS];

extern const char* mcclProtoStr[MCCL_NUM_PROTOCOLS];

#define MCCL_MAX_OPS 2048
#define MCCL_STEPS 8

#ifdef __MUSA_ARCH__
  #define MCCL_MUSA_ARCH __MUSA_ARCH__
#else
  #define MCCL_MUSA_ARCH 0
#endif

#ifdef __MUSA_ARCH_SPECIFIC__
  #define MCCL_MUSA_ARCH_SPECIFIC __MUSA_ARCH_SPECIFIC__
#elif defined(__MUSA_ARCH_HAS_FEATURE__)
  #if __MUSA_ARCH_HAS_FEATURE__(SM90_ALL)
    #define MCCL_MUSA_ARCH_SPECIFIC 900
  #elif __MUSA_ARCH_HAS_FEATURE__(SM100_ALL)
    #define MCCL_MUSA_ARCH_SPECIFIC 1000
  #elif __MUSA_ARCH_HAS_FEATURE__(SM101_ALL)
    #define MCCL_MUSA_ARCH_SPECIFIC 1010
  #elif __MUSA_ARCH_HAS_FEATURE__(SM120_ALL)
    #define MCCL_MUSA_ARCH_SPECIFIC 1200
  #else
    #define MCCL_MUSA_ARCH_SPECIFIC 0
  #endif
#else
  #define MCCL_MUSA_ARCH_SPECIFIC 0
#endif

#ifdef __MUSA_ARCH_FAMILY_SPECIFIC__
  #define MCCL_MUSA_ARCH_FAMILY_SPECIFIC __MUSA_ARCH_FAMILY_SPECIFIC__
#else
  #define MCCL_MUSA_ARCH_FAMILY_SPECIFIC 0
#endif

#include "mccl_device/net_device.h"

enum mcclDevRedOp_t {
  mcclDevSum, mcclDevProd, mcclDevMinMax,
  mcclDevPreMulSum, mcclDevSumPostDiv,
  mcclNumDevRedOps
};
struct mcclDevRedOpFull {
  mcclDevRedOp_t op;
  mcclRedOp_t proxyOp;
  bool scalarArgIsPtr;
  uint64_t scalarArg;
};

union mcclLLFifoLine {
  /* Flags have to be *after* data, because otherwise, an incomplete receive
     from the network may receive the flag but not the data.
     Note this is assuming that either we receive contiguous chunks of data
     (sockets) or data is written with an atomicity of 8 bytes (IB/RDMA). */
  struct {
    uint32_t data1;
    uint32_t flag1;
    uint32_t data2;
    uint32_t flag2;
  };
  uint64_t v[2];
  int4 i4;
};

#define WARP_SIZE 32
#define MAXCHANNELS 64
#define MCCL_MAX_LOCAL_RANKS 144
#define MCCL_MAX_NTHREADS 640
#define MCCL_MAX_WARPS (MCCL_MAX_NTHREADS / WARP_SIZE)
#define MCCL_MIN_NTHREADS (4*WARP_SIZE)
#define MCCL_SIMPLE_MAX_NTHREADS 512
#define MCCL_SIMPLE_EXTRA_GROUP_IF_NTHREADS_GE (3*WARP_SIZE)
#define MCCL_LL_MAX_NTHREADS 512
#define MCCL_LL_LINES_PER_THREAD 8
#ifdef TEST_LL_CLEANUP
#define MCCL_LL_CLEAN_MASK 0x078 // Set to 0x100 to disable cleanup
#define MCCL_LL_FLAG_MAX   0x100
#define MCCL_LL_FLAG(a) ((uint32_t)((a) % MCCL_LL_FLAG_MAX))
#else
#define MCCL_LL_CLEAN_MASK 0x7ffffff8
#define MCCL_LL_FLAG(a) ((uint32_t)(a))
#endif
// Make sure the clean mask will last for at least MCCL_NSTEPS
static_assert(MCCL_LL_CLEAN_MASK % MCCL_STEPS == 0, "Invalid MCCL_LL_CLEAN_MASK value");

#define MCCL_LL128_LINESIZE 128
#define MCCL_LL128_LINEELEMS (MCCL_LL128_LINESIZE/sizeof(uint64_t))
#define MCCL_LL128_DATAELEMS (MCCL_LL128_LINEELEMS-1)

#define MCCL_LL128_MAX_NTHREADS 640
#define MCCL_LL128_ELEMS_PER_THREAD 120

#define MCCL_LL128_SHMEM_ELEMS_PER_THREAD 8
#define MCCL_LL128_SHMEM_SIZE (MCCL_LL128_SHMEM_ELEMS_PER_THREAD*MCCL_LL128_MAX_NTHREADS)

#define MCCL_P2P_WRITE 0x01
#define MCCL_P2P_READ  0x02
#define MCCL_DIRECT_NIC   0x04
#define MCCL_MTLS_MIN_POLL 0x80

// Number of named barriers supported by MUSA
#define MCCL_MAX_GROUPS 16

#define MCCL_REGULAR_BUFFER 0x00
#define MCCL_IPC_REG_BUFFER 0x01
#define MCCL_MTLS_REG_BUFFER 0x02
#define MCCL_NET_REG_BUFFER 0x04

struct mcclConnInfo {
  // Regular comm mechanism
  char *buffs[MCCL_NUM_PROTOCOLS]; // Local for recv, remote for send
  void* mhandles[MCCL_NUM_PROTOCOLS];
  uint64_t *tail;     // Local for recv, remote for send
  uint64_t *head;     // Local for send, remote for recv

  int flags;          // Direct communication / other flags
  int shared;         // Buffers are shared
  int stepSize;       // Step size for the SIMPLE buffer
  void **ptrExchange; // Pointer exchange for direct communication
  uint64_t* redOpArgExchange; // PreOp scaler exchange for direct pull case

  struct mcclConnFifo* connFifo; // Used for GPU - Proxy communication

  uint64_t step;      // Keep where we are
  uint64_t llLastCleaning;
  mcclNetDeviceHandle_t netDeviceHandle;
};

struct mcclProxyConnector {
  bool initialized;
  int rank;
  int tpRank;
  int tpLocalRank;
  int sameProcess;
  struct mcclProxyConnection* connection;
  mcclResult_t (*proxyProgress)(struct mcclProxyState* proxyState, struct mcclProxyArgs*); // Copied from transport if necessary
  mcclResult_t (*proxyGinProgress)(struct mcclProxyState* proxyState);
};

struct mcclConnector {
  int connected;
  int hasSeen;
  int p2pOnly;
  struct mcclProxyConnector proxyConn;
  struct mcclTransportComm* transportComm;
  void* transportResources;
  struct mcclConnInfo conn;
};

struct mcclRing {
  // Shortcuts for userRanks[1] and userRanks[n-1]
  int prev;
  int next;

  // Maps an internal mccl index to user-specified rank order. This is necessary
  // since we need to know how the user expects data to be ordered across
  // devices. Ordered from current device.
  int* userRanks;

  int index; // This rank's index in the ring
};


// The root of each tree only has one node down (+1 intra-node).
#define MCCL_MAX_TREE_ARITY_TOP 2
// Nodes inside the binary tree can have to two nodes down (+1 intra-node).
#define MCCL_MAX_TREE_ARITY 3
struct mcclTree {
  int depth;
  int up;
  int down[MCCL_MAX_TREE_ARITY];
};

#define MCCL_MAX_DIRECT_ARITY 7
struct mcclDirect {
  int depth;
  int out;
  int nHeads;   // Number of parallel N<->1<->net operations we'll do in parallel; size of up/down
  int headRank; // Index in 0..nHeads-1 I am the head rank of. -1 if I'm not a head rank (no local NIC)
  int shift;    // Shuffling of send/recv for scatter/gather operations, basically localRank%nHeads
  // The heads[...] are guaranteed to be in rotated order start with self:
  //   headRank, (headRank+1)%nHeads, (headRank+2)%nHeads, ...
  int heads[MCCL_MAX_DIRECT_ARITY+1];
  int up[MCCL_MAX_DIRECT_ARITY];
  int down[MCCL_MAX_DIRECT_ARITY];
};

#define MCCL_MAX_MTLS_ARITY 32
#define MCCL_MAX_MTLS_TREE_ARITY 3
struct mcclMtls {
  int out;
  int nHeads;   // Number of parallel N<->1<->net operations we'll do in parallel; size of up/down
  int headRank; // Index in 0..nHeads-1 I am the head rank of. -1 if I'm not a head rank (no local NIC)
  int up[MCCL_MAX_MTLS_ARITY];
  int down;
  int treeUp;
  int treeDown[MCCL_MAX_MTLS_TREE_ARITY];
};

#if __MUSA_ARCH__ >= 610
#define MCCL_MAX_ARITY MCCL_MAX_MTLS_ARITY
#else
#define MCCL_MAX_ARITY MCCL_MAX_DIRECT_ARITY
#endif

#define MCCL_MAX_CONNS 2
struct mcclChannelPeer {
  struct mcclConnector send[MCCL_MAX_CONNS];
  struct mcclConnector recv[MCCL_MAX_CONNS];
  int refCount;
};

struct mcclKernelComm;

// Preserve at least two independently progressing chunks in the physical FIFO.
static constexpr int mcclP2pCoalescedSteps = 4;
static_assert(MCCL_STEPS % mcclP2pCoalescedSteps == 0 &&
              MCCL_STEPS / mcclP2pCoalescedSteps >= 2, "Invalid P2P coalescing geometry");
static constexpr uint8_t mcclP2pSendCoalesced = 0x40;
static constexpr uint8_t mcclP2pRecvCoalesced = 0x80;
static_assert(MAXCHANNELS <= mcclP2pSendCoalesced, "P2P channel tags overlap channel IDs");

struct alignas(16) mcclDevWorkP2p {
  void *sendAddr, *recvAddr;
  size_t sendBytes, recvBytes;
  int sendRank, recvRank;
  // From the part index, nP2pChannels, and channelBase the device code can
  // calculate which part of the transfer a channel is responsible for.
  uint8_t nP2pChannels; // Always equal to comm->p2pnChannels
  // Channel owning first part; the two upper bits tag coalesced directions.
  // Channel mapping below masks them out with nP2pChannels-1.
  uint8_t channelBase;
  // Zero channels indicates no work in that direction.
  uint8_t nSendChannels, nRecvChannels;
  // Chunk size stored in 8 bits via u32fp8Encode/Decode.
  uint8_t sendChunkSize_u32fp8, recvChunkSize_u32fp8;

  uint8_t sendProtoLL:1, recvProtoLL:1, scatterFanout:1;
  uint8_t sendNetReg:1, recvNetReg:1;
  uint8_t sendIpcReg:1, recvIpcReg:1;
  uint8_t profilerEnabled:1;
  // Send-warp share for the unregistered single-peer SIMPLE AllToAll path.
  // Zero keeps the generic 50/50 send/recv split.
  uint8_t p2pSendPercent;
  __host__ __device__ bool sendCoalesced() const {
    return channelBase & mcclP2pSendCoalesced;
  }
  __host__ __device__ bool recvCoalesced() const {
    return channelBase & mcclP2pRecvCoalesced;
  }
};
static_assert(sizeof(mcclDevWorkP2p) == 48, "Preserve P2P work layout for MP31 and MP32");

// Compute the subset of the data transfer corresponding to the given part index.
inline __host__ __device__ void mcclP2pPartBounds(int nParts, int part, size_t bytes, size_t* partBeg, size_t* partEnd) {
  size_t partBytes = alignUp(divUp(bytes, nParts), 4<<10);
  #if __MUSA_ARCH__
    *partBeg = min((part+0)*partBytes, bytes);
    *partEnd = min((part+1)*partBytes, bytes);
  #else
    *partBeg = std::min<size_t>((part+0)*partBytes, bytes);
    *partEnd = std::min<size_t>((part+1)*partBytes, bytes);
  #endif
}

// implemented in channel.h
inline __host__ uint8_t mcclP2pChannelBaseForRound(struct mcclComm* comm, int p2pRound);

// mcclP2pChannelToPart and mcclP2pChannelForPart are inverses. The device code
// uses mcclP2pChannelToPart to determine which part "this" channel is responsible for.
inline __host__ int mcclP2pChannelForPart(int nP2pChannels, int base, int part) {
  return (base + part) & (nP2pChannels-1);
}
inline __device__ int mcclP2pChannelToPart(int nP2pChannels, int base, int channel) {
  return (channel - base) & (nP2pChannels-1);
}

struct alignas(16) mcclDevWorkColl {
  // Running on channels [channelLo..channelHi], hi is inclusive.
  //   nChannels == (channelHi - channelLo) + 1
  uint32_t channelLo:8, channelHi:8;
  uint32_t nWarps:8;
  uint32_t redOpArgIsPtr:1, regUsed:1, netRegUsed:1, oneNode:1, direct:2, isOneRPN:1;
  uint32_t profilerEnabled:1;
  uint32_t root;
  void* recvbuff;
  void* sendbuff;
  uintptr_t sendbuffOffset;
  uintptr_t recvbuffOffset;
  uintptr_t* sendbuffRmtAddrs;
  uintptr_t* recvbuffRmtAddrs;
  union {
    // Continuous-byte-distribution scheduling. The lo and hi channels are of
    // different size than the channels in the middle.
    struct {
      size_t countLo, countMid, countHi;
      // Chunk counts where units are mcclProtoGrainSize(protocol) bytes
      uint64_t chunkGrainsLo:21, chunkGrainsMid:21, chunkGrainsHi:21;
    } cbd;
    // Collnet scheduling. All channels divide work evenly.
    struct {
      size_t count; // Total size, not divided per channel.
      uint32_t chunkCount;
    } collnet;
  };
  uint64_t redOpArg;
};


__host__ __device__ constexpr int mcclProtoGrainSize(int proto) {
  return proto == MCCL_PROTO_LL ? 16 :
         proto == MCCL_PROTO_LL128 ? WARP_SIZE*MCCL_LL128_SHMEM_ELEMS_PER_THREAD/MCCL_LL128_LINEELEMS*MCCL_LL128_DATAELEMS*sizeof(uint64_t) :
         proto == MCCL_PROTO_SIMPLE ? 512 :
         -1;
}

template<typename Int>
__host__ __device__ inline void mcclCollCbdPart(
    struct mcclDevWorkColl* work, uint32_t channelId, int proto, int eltSize,
    Int* count, Int* partOffset, Int* partCount, Int* chunkCount
  ) {
  int eltPerGrain = mcclProtoGrainSize(proto)/eltSize;
  int nMidChannels = work->channelHi - work->channelLo - 1;
  // We can assum that nMidChannels<0 implies countMid==0, which let's us assume
  // that countMid*nMidChannels == 0.
  if (count != nullptr) {
    *count = work->cbd.countLo + work->cbd.countMid*nMidChannels + work->cbd.countHi;
  }
  if (channelId == work->channelLo) {
    *partOffset = 0;
    *partCount = work->cbd.countLo;
    *chunkCount = work->cbd.chunkGrainsLo*eltPerGrain;
  } else if (channelId == work->channelHi) {
    *partOffset = work->cbd.countLo + nMidChannels*work->cbd.countMid;
    *partCount = work->cbd.countHi;
    *chunkCount = work->cbd.chunkGrainsHi*eltPerGrain;
  } else {
    int mid = channelId - work->channelLo - 1;
    *partOffset = work->cbd.countLo + mid*work->cbd.countMid;
    *partCount = work->cbd.countMid;
    *chunkCount = work->cbd.chunkGrainsMid*eltPerGrain;
  }
}

struct alignas(16) mcclDevWorkCollReg {
  struct mcclDevWorkColl coll;
  void* dnInputs[MCCL_MAX_DIRECT_ARITY+1];
  void* dnOutputs[MCCL_MAX_DIRECT_ARITY+1];
  void* upOutputs[MCCL_MAX_DIRECT_ARITY+1];
};

enum mcclDevWorkType: uint8_t {
  mcclDevWorkTypeP2p,
  mcclDevWorkTypeColl,
  mcclDevWorkTypeCollReg
};

constexpr size_t mcclDevWorkSize(enum mcclDevWorkType type) {
  return type == mcclDevWorkTypeP2p ? sizeof(mcclDevWorkP2p) :
         type == mcclDevWorkTypeColl ? sizeof(mcclDevWorkColl) : sizeof(mcclDevWorkCollReg);
}

#define MCCL_MAX_DEV_WORK_BATCH_BYTES 1024
#define MCCL_MAX_DEV_WORK_BATCH_COLLS (MCCL_MAX_DEV_WORK_BATCH_BYTES/sizeof(mcclDevWorkColl))
#define MCCL_MAX_DEV_WORK_P2P_PER_BATCH 8
struct alignas(16) mcclDevWorkBatch {
  union {
    struct {
      // nextExtends: should next one be merged into this one.
      // nextJump=0: end of this channel's batch list
      // nextJump>0: batches[thisIndex+nextJump] is next batch in this list
      uint32_t nextJump:14, nextExtends:1;
      uint32_t workType:2, funcId:15;
    };
    // Unioning bitfields with underlying type hints compiler to emit the best
    // SASS LD/ST accesses.
    uint32_t flags;
  };
  // Rolling offset in fifo where this batch's work structs begin
  uint32_t offsetBase;
  // Set of relative offsets from offsetBase for this channel's subset of the batch:
  // For each bit index i in offsetMask, find work at fifo offset: offsetBase + i*sizeof(WorkStructType)
  uint64_t offsetBitset;
};

struct mcclDevChannelPeer {
  // Stripped version of mcclChannelPeer where we only keep the mcclConnInfo
  // instead of the full mcclConnector.
  struct mcclConnInfo send[MCCL_MAX_CONNS];
  struct mcclConnInfo recv[MCCL_MAX_CONNS];
};

struct alignas(16) mcclDevChannel {
  struct mcclDevChannelPeer** peers;
  struct mcclRing ring;
  struct mcclTree tree;
  struct mcclTree collnetChain;
  struct mcclDirect collnetDirect;
  struct mcclMtls mtls;
  uint32_t* workFifoDone; // Location of done counter, device writes index+1 of last work processed
  uint64_t workCounter;
};

#define MAX_PROFILER_EVENTS_PER_CHANNEL 64
struct mcclDevProfiler {
  struct {
    uint64_t counter;
    uint64_t timestamp;
  } data[MAX_PROFILER_EVENTS_PER_CHANNEL];
};

struct mcclKernelComm {
  int rank;
  int nRanks;
  int node;
  int nNodes;
  int buffSizes[MCCL_NUM_PROTOCOLS];
  int p2pChunkSize;
  int isAllMtlink;

  int* collNetDenseToUserRank;

  // Flag to ask MCCL kernels to abort
  volatile uint32_t* abortFlag;

  // Channels, device side
  struct mcclDevChannel* channels/*[MAXCHANNELS]*/;
  int* rankToLocalRank;

  // Profiler counters
  struct mcclDevProfiler* workStarted/*[MAXCHANNELS]*/;
  struct mcclDevProfiler* workCompleted/*[MAXCHANNELS]*/;
};

struct alignas(16) mcclKernelCommAndChannels {
  struct mcclKernelComm comm;
  struct mcclDevChannel channels[MAXCHANNELS];
};

enum mcclDevWorkStorageType: uint8_t {
  mcclDevWorkStorageTypeArgs=0,
  mcclDevWorkStorageTypeFifo=1,
  mcclDevWorkStorageTypePersistent=2
};

struct alignas(16) mcclDevKernelArgs {
  struct mcclKernelComm* comm;
  uint64_t channelMask;
  enum mcclDevWorkStorageType workStorageType;
  uint32_t workMask;
  void* workBuf;
  // A channel's first batch is at `blockIdx.x`. Use `nextJump` to follow rest of list.
  // struct mcclDevWorkBatch batches[];
};

__host__ __device__ constexpr int mcclMaxKernelArgsSize(/*int musaDriver, */int musaArch=MCCL_MUSA_ARCH) {
  //return (musaArch < 700 || musaDriver < 12010) ? 4<<10 : (32<<10)-4;
  return 4<<10;
}

template<size_t capacity>
struct alignas(16) mcclDevKernelArgsStorage {
  union {
    struct {
      struct mcclDevKernelArgs args;
      mcclDevWorkBatch batches[(capacity - sizeof(mcclDevKernelArgs)) / sizeof(mcclDevWorkBatch)];
    };
    ulong2 storage[capacity/sizeof(ulong2)];
  };
};

typedef mcclDevKernelArgsStorage<(4<<10)> mcclDevKernelArgs4K;
//typedef mcclDevKernelArgsStorage<(32<<10)-4> mcclDevKernelArgs31K;

template<typename T>
__host__ __device__ constexpr T min_constexpr(T a) { return a; }
template<typename T, typename ...Ts>
__host__ __device__ constexpr T min_constexpr(T a, T b, Ts ...c) {
  return min_constexpr<T>((a < b ? a : b), c...);
}

template<typename T>
__host__ __device__ constexpr T max_constexpr(T a) { return a; }
template<typename T, typename ...Ts>
__host__ __device__ constexpr T max_constexpr(T a, T b, Ts ...c) {
  return max_constexpr<T>((a > b ? a : b), c...);
}

constexpr int mcclDevMaxChannelsForArgsBytes(size_t argsBytes) {
  return min_constexpr<size_t>(MAXCHANNELS, (argsBytes - sizeof(struct mcclDevKernelArgs))/sizeof(struct mcclDevWorkBatch));
}

// Calculate the unroll factor given:
// * bytePerPack: number of bytes accessed per instruction
// * insns: max permissible unroll value
// * bytes: desired number of in-flight bytes per iteration ( = unroll*bytePerPack)
__host__ __device__ constexpr int mcclCalcUnroll(int bytePerPack, int insns, int bytes) {
  return min_constexpr(insns, (bytes + bytePerPack-1)/bytePerPack);
}

// Note that all unroll value logic should depend on a given musaArch argument
// and not __MUSA_ARCH__ since these need to be host-side executable where the
// arch value is strictly runtime only. By defaulting to MCCL_MUSA_ARCH, device
// side code can elide passing the arch for brevity.

__host__ __device__ constexpr int mcclCollUnroll(int musaArch = MCCL_MUSA_ARCH) {
  // Our collective unroll should move to the same bytes&insns model as MTLS.
  // return musaArch >= 800 ? (musaArch / 100 == 12 ? 6 : 8) : 4;
  return musaArch >= 320 ? 4 : 2;
}

__host__ __device__ constexpr int mcclMtlsUnrollBytes(int musaArch = MCCL_MUSA_ARCH) { return 4*16; }
__host__ __device__ constexpr int mcclMtlsUnrollInsns(int musaArch = MCCL_MUSA_ARCH) { return 16; }

__host__ __device__ constexpr int mcclMtlsUnroll(int bytePerPack, int musaArch = MCCL_MUSA_ARCH) {
  return mcclCalcUnroll(bytePerPack, mcclMtlsUnrollInsns(musaArch), mcclMtlsUnrollBytes(musaArch));
}

// The amount of dynamic shmem per warp
__host__ __device__ constexpr int mcclShmemScratchWarpSize(int musaArch = MCCL_MUSA_ARCH) {
  return (max_constexpr<int>(
      /*LL    */0,
      /*LL128 */(MCCL_LL128_SHMEM_ELEMS_PER_THREAD*WARP_SIZE)*sizeof(uint64_t),
      /*SIMPLE*/(mcclCollUnroll(musaArch)*WARP_SIZE + 1)*16,
      // MTLS needs an extra 16B to read unaligned data.
      /*MTLS  */WARP_SIZE*(musaArch >= 900 ? mcclMtlsUnrollBytes(musaArch) : 0) + 16
    ) + 15) & -16; // pad to 16 bytes
}

// The amount of dynamic shmem per block
__host__ __device__ constexpr int mcclShmemDynamicSize(int musaArch = MCCL_MUSA_ARCH) {
  // return musaArch < 700 ? 0 : mcclShmemScratchWarpSize(musaArch)*(MCCL_MAX_NTHREADS/WARP_SIZE);
  return mcclShmemScratchWarpSize(musaArch)*(MCCL_MAX_NTHREADS/WARP_SIZE);
}

// Host-side table of kernel function pointers.
// Deeper-unroll copy kernel for mp32 unregistered P2P; the generic P2P kernel
// remains in use for registered, LL, and Scatter plans.
extern void* const mcclDevKernelP2pCopy8;
extern void* const mcclDevKernelP2pGather6;
extern int const mcclDevKernelCount;
extern void* mcclDevKernelList[/*mcclDevKernelCount*/];
extern int mcclDevKernelRequirements[/*mcclDevKernelCount*/];

// Table of most specialized kernel function to run given func index.
extern int const mcclDevFuncRowToId[];
extern void* const mcclDevKernelForFunc[/*funcIndex*/];
extern bool const mcclDevKernelForFuncIsSpecialized[/*funcIndex*/];

// Launch a one-rank reduction on stream.
mcclResult_t mcclLaunchOneRank(void* dst, void const* src, size_t nElts, struct mcclDevRedOpFull redOp, mcclDataType_t type, musaStream_t stream);

// `mcclMtlsSupported()` needs to be in sync with "func_valid" in "src/device/generate.py"
inline bool mcclMtlsSupported(int devRedOp, int type) {
  switch (type) {
  case mcclInt32:
  case mcclUint32:
  case mcclInt64:
  case mcclUint64:
  case mcclFloat16:
  case mcclBfloat16:
    return devRedOp == mcclDevSum || devRedOp == mcclDevMinMax;
  case mcclFloat:
  case mcclDouble:
    return devRedOp == mcclDevSum;
  default:
    return false;
  }
}

// `mcclDevFuncIndex()` needs to be in sync with "all_functions()" in "src/device/generate.py"
inline int mcclDevFuncId(int coll, int devRedOp, int type, int algo, int proto) {
  constexpr int NumTypes = mcclNumTypes;
  int row;
  do {
    row = 0; // mcclDevFuncIndex_P2p
    if (coll == mcclFuncSendRecv) break;
    row += 1;

    int nAlgos = 4;
    if (coll == mcclFuncAllGather) {
      int algo1 = algo == MCCL_ALGO_RING ? 0 :
                  algo == MCCL_ALGO_COLLNET_DIRECT ? 1 :
                  algo == MCCL_ALGO_MTLS ? 2 :
                /*algo == MCCL_ALGO_PAT*/ 3;
      row += algo1*MCCL_NUM_PROTOCOLS + proto;
      break;
    }
    row += nAlgos*MCCL_NUM_PROTOCOLS;

    nAlgos = 1;
    if (coll == mcclFuncBroadcast) {
      row += proto;
      break;
    }
    row += nAlgos*MCCL_NUM_PROTOCOLS;

    nAlgos = 6; // TREE RING COLLNET_DIRECT COLLNET_CHAIN MTLS MTLS_TREE
    if (coll == mcclFuncAllReduce) {
      row += ((devRedOp*NumTypes + type)*nAlgos + algo)*MCCL_NUM_PROTOCOLS + proto;
      break;
    }
    row += mcclNumDevRedOps*NumTypes*nAlgos*MCCL_NUM_PROTOCOLS;

    nAlgos = 1;
    if (coll == mcclFuncReduce) {
      row += (devRedOp*NumTypes + type)*MCCL_NUM_PROTOCOLS + proto;
      break;
    }
    row += mcclNumDevRedOps*NumTypes*nAlgos*MCCL_NUM_PROTOCOLS;

    nAlgos = 4;
    if (coll == mcclFuncReduceScatter) {
      int algo1 = algo == MCCL_ALGO_RING ? 0 :
                  algo == MCCL_ALGO_COLLNET_DIRECT ? 1 :
                  algo == MCCL_ALGO_MTLS ? 2 :
                /*algo == MCCL_ALGO_PAT*/ 3;
      row += ((devRedOp*NumTypes + type)*nAlgos + algo1)*MCCL_NUM_PROTOCOLS + proto;
      break;
    }
    row += mcclNumDevRedOps*NumTypes*nAlgos*MCCL_NUM_PROTOCOLS;
  } while (false);

  return mcclDevFuncRowToId[row];
}

inline int mcclDevFuncId_P2p() { return mcclDevFuncRowToId[0]; }

#endif
