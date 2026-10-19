/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "sym_kernels.h"
#include "comm.h"
#include "device.h"
#include "transport.h"
#include <cmath>

constexpr char const* kernelName[] = {
  // Must align with enum mcclSymkKernelId definition in src/include/sym_kernels.h
  "AllReduce_AGxLL_R",
  "AllReduce_AGxLLMC_R",
  "AllReduce_RSxLD_AGxST",
  "AllReduce_RSxLDMC_AGxSTMC",
  "AllReduce_RSxNet_ARxMC_AGxNet",
  "AllGather_LL",
  "AllGather_LLMC",
  "AllGather_ST",
  "AllGather_STMC",
  "AllGather_RailRing_LsaSTMC",
  "ReduceScatter_LL",
  "ReduceScatter_LD",
  "ReduceScatter_LDMC",
  "ReduceScatter_RailA2A_LsaLD",
  "ReduceScatter_RailA2A_LsaLDMC"
};

constexpr uint32_t kernelMask_STMC = 1<<mcclSymkKernelId_AllGather_LLMC |
                                     1<<mcclSymkKernelId_AllGather_STMC |
                                     1<<mcclSymkKernelId_AllGather_RailRing_LsaSTMC |
                                     1<<mcclSymkKernelId_AllReduce_AGxLLMC_R |
                                     1<<mcclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC |
                                     1<<mcclSymkKernelId_ReduceScatter_LDMC |
                                     1<<mcclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC;

constexpr uint32_t kernelMask_LDMC = 1<<mcclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC |
                                     1<<mcclSymkKernelId_ReduceScatter_LDMC |
                                     1<<mcclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC;

constexpr uint32_t kernelMask_LL = 1<<mcclSymkKernelId_AllReduce_AGxLL_R |
                                   1<<mcclSymkKernelId_AllReduce_AGxLLMC_R |
                                   1<<mcclSymkKernelId_AllGather_LL |
                                   1<<mcclSymkKernelId_AllGather_LLMC |
                                   1<<mcclSymkKernelId_ReduceScatter_LL;

constexpr uint32_t kernelMask_AG = 1<<mcclSymkKernelId_AllGather_LL |
                                   1<<mcclSymkKernelId_AllGather_LLMC |
                                   1<<mcclSymkKernelId_AllGather_ST |
                                   1<<mcclSymkKernelId_AllGather_STMC |
                                   1<<mcclSymkKernelId_AllGather_RailRing_LsaSTMC;

constexpr uint32_t kernelMask_AR = 1<<mcclSymkKernelId_AllReduce_AGxLLMC_R |
                                   1<<mcclSymkKernelId_AllReduce_AGxLL_R |
                                   1<<mcclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC |
                                   1<<mcclSymkKernelId_AllReduce_RSxLD_AGxST;

constexpr uint32_t kernelMask_RS = 1<<mcclSymkKernelId_ReduceScatter_LD |
                                   1<<mcclSymkKernelId_ReduceScatter_LDMC |
                                   1<<mcclSymkKernelId_ReduceScatter_RailA2A_LsaLD |
                                   1<<mcclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC |
                                   1<<mcclSymkKernelId_ReduceScatter_LL;

constexpr uint32_t kernelMask_GIN = 1<<mcclSymkKernelId_AllGather_RailRing_LsaSTMC |
                                    1<<mcclSymkKernelId_ReduceScatter_RailA2A_LsaLD |
                                    1<<mcclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC;

constexpr uint32_t kernelMask_LSA = 1<<mcclSymkKernelId_AllReduce_AGxLL_R |
                                    1<<mcclSymkKernelId_AllReduce_AGxLLMC_R |
                                    1<<mcclSymkKernelId_AllReduce_RSxLD_AGxST |
                                    1<<mcclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC |
                                    1<<mcclSymkKernelId_AllGather_LL |
                                    1<<mcclSymkKernelId_AllGather_LLMC |
                                    1<<mcclSymkKernelId_AllGather_ST |
                                    1<<mcclSymkKernelId_AllGather_STMC |
                                    1<<mcclSymkKernelId_ReduceScatter_LL |
                                    1<<mcclSymkKernelId_ReduceScatter_LD |
                                    1<<mcclSymkKernelId_ReduceScatter_LDMC;

static uint32_t kernelMask_coll(mcclFunc_t coll) {
  switch (coll) {
  case mcclFuncAllGather: return kernelMask_AG;
  case mcclFuncAllReduce: return kernelMask_AR;
  case mcclFuncReduceScatter: return kernelMask_RS;
  default: return 0;
  }
}

static uint32_t kernelMask_user() {
  static uint32_t cache = -1u;
  uint32_t got = __atomic_load_n(&cache, __ATOMIC_RELAXED);
  if (got == -1u) {
    // TODO: Enhance this to be a pattern match. I like regex's but we also have
    // the parseList() used by MCCL_ALGO/PROTO.
    char const* name = mcclGetEnv("MCCL_SYM_KERNEL");
    if (name == nullptr || strcmp(name, "^") == 0) {
      static_assert((int)mcclSymkKernelId_Count < 32, "Use more than 32 bits");
      got = (1<<(int)mcclSymkKernelId_Count)-1;
    } else {
      got = 0;
      for (int k=0; k < (int)mcclSymkKernelId_Count; k++) {
        if (strcmp(kernelName[k], name) == 0) {
          __atomic_store_n(&cache, 1<<k, __ATOMIC_RELAXED);
          got = 1<<k;
          break;
        }
      }
    }
    __atomic_store_n(&cache, got, __ATOMIC_RELAXED);
  }
  return got;
}

MCCL_PARAM(SymCTAs, "SYM_CTAS", 0)
MCCL_PARAM(SymGinKernelsEnable, "SYM_GIN_KERNELS_ENABLE", 0)

static double softmin(double x, double ceiling, double softness) {
  // looks like a smooth version of: min(x, ceiling)
  return ceiling - softness*std::log1p((std::exp(ceiling/softness) - 1)*std::exp(-x/softness));
}

static double softplus(double x, double softness) {
  // looks like a smooth version of: max(0, x)
  double z = x/softness;
  return 100.0 <= z ? x : softness*std::log1p(std::exp(z));
}

static double model(double busBytes, double baseLat, int nSMs, double smBw, double busMultiplier, double peakBw) {
  double bw = softmin(nSMs*smBw*busMultiplier, peakBw, smBw);
  return baseLat + softplus(busBytes/bw - 1, 1);
}

// Given the kernel and bytes, return the minimum number of blocks to run on such that
// perf is 99% of running at max blocks, and return the estimate runtime for that
// block count.
static void queryModel(struct mcclComm* comm, mcclSymkKernelId k, size_t nBytes, float* timeUs, int* nBlocks) {
  constexpr double LL_BusFactor = 9; // 2X the bytes, plus some processing, plus no unrolling

  int nRanks = comm->nRanks;
  int nMaxBlocks = mcclSymkMaxBlocks;
  int nMaxBlocksMtls = divUp((comm->musaArch < 1000 ? 16 : 32), nRanks);
  size_t busBytes; // max(bytes sent, bytes received)
  double busMultiplier = 1;

  switch (k) {
  default:
    busBytes = size_t(1)<<50;
    break;

  case mcclSymkKernelId_AllReduce_AGxLL_R:
    busBytes = nRanks*nBytes*LL_BusFactor;
    break;
  case mcclSymkKernelId_AllReduce_AGxLLMC_R:
    busBytes = nRanks*nBytes*LL_BusFactor;
    busMultiplier = 1.1; // To beat non-MC LL
    break;
  case mcclSymkKernelId_AllReduce_RSxLD_AGxST:
    busBytes = 2*nBytes*(nRanks-1)/nRanks;
    break;
  case mcclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC:
    busBytes = nBytes/nRanks + nBytes;
    busMultiplier = nRanks;
    nMaxBlocks = nMaxBlocksMtls;
    break;

  case mcclSymkKernelId_AllGather_LL:
    busBytes = nRanks*nBytes*LL_BusFactor;
    break;
  case mcclSymkKernelId_AllGather_LLMC:
    busBytes = nRanks*nBytes*LL_BusFactor;
    busMultiplier = 1.1; // To beat non-MC LL
    break;
  case mcclSymkKernelId_AllGather_ST:
    busBytes = (nRanks-1)*nBytes;
    break;
  case mcclSymkKernelId_AllGather_STMC:
  case mcclSymkKernelId_AllGather_RailRing_LsaSTMC:
    busBytes = (nRanks-1)*nBytes; // Wrong. Should be nRanks*nBytes but we want to beat non-MC.
    busMultiplier = 0.55*nRanks;
    nMaxBlocks = nMaxBlocksMtls;
    break;

  case mcclSymkKernelId_ReduceScatter_LL:
    busBytes = nRanks*nBytes*LL_BusFactor;
    break;
  case mcclSymkKernelId_ReduceScatter_LD:
  case mcclSymkKernelId_ReduceScatter_RailA2A_LsaLD:
    busBytes = (nRanks-1)*nBytes;
    break;
  case mcclSymkKernelId_ReduceScatter_LDMC:
  case mcclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC:
    busBytes = (nRanks-1)*nBytes; // Wrong. Should be nRanks*nBytes but we want to beat non-MC.
    busMultiplier = 0.55*nRanks;
    nMaxBlocks = nMaxBlocksMtls;
    break;
  }

  nMaxBlocks = std::min<int>(nMaxBlocks, comm->config.maxCTAs);
  int nMinBlocks = comm->config.minCTAs;

  int nUserCTAs = std::min<int>(mcclSymkMaxBlocks, mcclParamSymCTAs());
  if (nUserCTAs > 0) nMinBlocks = nMaxBlocks = nUserCTAs;

  bool isLL = kernelMask_LL>>k & 1;
  bool isAG = kernelMask_AG>>k & 1;
  bool isAR = kernelMask_AR>>k & 1;
  constexpr double GBps = (1<<30)/1.e6;
  double baseLat, smBw, peakBw;
  if (comm->musaArch < 1000) {
    baseLat = isLL ? 4.5 : 7.8;
    smBw = isAR ? 65*GBps : 44*GBps;
    peakBw = k == mcclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC ? 480*GBps : 320*GBps;
  } else {
    baseLat = isLL ? (isAG ? 8.5 : 11) : (isAR ? 19.5 : 13.0);
    smBw = 55*GBps;
    peakBw = k == mcclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC ? 1000*GBps : 600*GBps;
  }
  *nBlocks = nMaxBlocks;
  *timeUs = model(busBytes, baseLat, nMaxBlocks, smBw, busMultiplier, peakBw);
  // Use least number of blocks that puts us within a tolerance of peak performance.
  for (int bn = nMinBlocks; bn < nMaxBlocks; bn++) {
    double time = model(busBytes, baseLat, bn, smBw, busMultiplier, peakBw);
    if (time <= 1.025*(*timeUs)) {
      *nBlocks = bn;
      *timeUs = time;
      break;
    }
  }
}

static int ginBlockCapacity(int railRanks, int signalCapacity, int counterCapacity) {
  if (railRanks <= 1 || railRanks > (1 << mcclGinScratchMaxBufs_log2) + 1) return 0;
  mcclGinOutboxHandle outbox;
  mcclGinInboxA2AHandle inbox;
  mcclDevResourceRequirements outboxReq, inboxReq;
  mcclTeam rail = {};
  rail.nRanks = railRanks;
  mcclGinOutboxCreateRequirement(1, 16, &outbox, &outboxReq);
  mcclGinInboxA2ACreateRequirement(rail, 1, 16, &inbox, &inboxReq);
  // One rail signal per peer plus a rail barrier, in addition to inbox credits.
  int signalsPerBlock = inboxReq.ginSignalCount + 2 * railRanks;
  return std::min(signalCapacity / signalsPerBlock, counterCapacity / outboxReq.ginCounterCount);
}

mcclResult_t mcclSymkInitOnce(struct mcclComm* comm) {
  struct mcclSymkState* symk = &comm->symkState;
  if (!symk->initialized) {
    symk->ginNativeReady = false;
    symk->ginBlocks = 0;
    struct mcclDevCommRequirements reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.lsaMultimem = comm->mtlsSupport;
    reqs.lsaBarrierCount = mcclSymkMaxBlocks;
    // The default applies to caller-owned legacy GIN signals. This internal
    // LSA-only communicator does not request GIN unless the block below adds
    // native GIN resources.
    reqs.ginStrongSignalsRequired = false;
    reqs.ginVASignalsRequired = false;

    struct mcclDevResourceRequirements lla2aReq;
    mcclLLA2ACreateRequirement(
      mcclSymkMaxBlocks, mcclLLA2ACalcSlots(mcclTeamLsa(comm).nRanks*mcclSymkMaxThreads, mcclSymkLLMaxEltSize),
      &symk->kcomm.lsaLLA2A, &lla2aReq
    );
    lla2aReq.next = reqs.resourceRequirementsList;
    reqs.resourceRequirementsList = &lla2aReq;

    // Allocate GIN scratch and per-block rail signals only when the runtime
    // advertises a native connection. Unsupported systems retain the normal
    // LSA kernels and never request GIN resources.
    mcclDevResourceRequirements ginOutboxReq, ginInboxReq;
    int ginBlocks = std::min<int>(mcclSymkMaxBlocks, comm->config.maxCTAs);
    ginBlocks = std::min(ginBlocks, ginBlockCapacity(mcclTeamRail(comm).nRanks,
      mcclGinSignalPoolCapacity(), mcclGinCounterPoolCapacity()));
    uint32_t requestedMask = kernelMask_user();
    bool explicitGin = requestedMask != ((1u << mcclSymkKernelId_Count) - 1u) && (requestedMask & kernelMask_GIN);
    if (ginBlocks > 0 && (mcclParamSymGinKernelsEnable() != 0 || explicitGin) &&
        comm->globalGinSupport != MCCL_GIN_CONNECTION_NONE &&
        mcclTeamRail(comm).nRanks > 1 && mcclTeamRail(comm).nRanks <= (1 << mcclGinScratchMaxBufs_log2) + 1) {
      mcclGinOutboxCreateRequirement(ginBlocks, /*size_log2=*/16,
                                     &symk->kcomm.ginOutbox, &ginOutboxReq);
      mcclGinInboxA2ACreateRequirement(mcclTeamRail(comm), ginBlocks, /*size_log2=*/16,
                                       &symk->kcomm.ginInboxRail, &ginInboxReq);
      ginOutboxReq.next = reqs.resourceRequirementsList;
      reqs.resourceRequirementsList = &ginOutboxReq;
      ginInboxReq.next = reqs.resourceRequirementsList;
      reqs.resourceRequirementsList = &ginInboxReq;
      reqs.ginConnectionType = MCCL_GIN_CONNECTION_RAIL;
      reqs.ginStrongSignalsRequired = true;
      reqs.ginSignalCount = ginBlocks * mcclTeamRail(comm).nRanks;
      reqs.railGinBarrierCount = ginBlocks;
      symk->kcomm.ginSyncHandle.railSignals = 0;
      symk->ginNativeReady = true;
      symk->ginBlocks = ginBlocks;
    }

    mcclResult_t ret = mcclDevrCommCreateInternal(comm, &reqs, &symk->kcomm.devComm);
    if (ret != mcclSuccess && symk->ginNativeReady) {
      // GIN setup is an optional acceleration. Retry without those resources
      // so LSA correctness and communicator initialization are preserved.
      symk->ginNativeReady = false;
      symk->ginBlocks = 0;
      reqs.resourceRequirementsList = &lla2aReq;
      reqs.ginConnectionType = MCCL_GIN_CONNECTION_NONE;
      reqs.ginStrongSignalsRequired = false;
      reqs.ginSignalCount = reqs.ginCounterCount = 0;
      reqs.railGinBarrierCount = 0;
      ret = mcclDevrCommCreateInternal(comm, &reqs, &symk->kcomm.devComm);
    }
    if (ret != mcclSuccess) return ret;
    symk->initialized = true;
  }
  return mcclSuccess;
}

mcclResult_t mcclSymkFinalize(struct mcclComm* comm) {
  struct mcclSymkState* symk = &comm->symkState;
  if (symk->initialized) {
    MCCLCHECK(mcclDevCommDestroy(comm, &symk->kcomm.devComm));
  }
  return mcclSuccess;
}

static bool mcclSymkImplemented(mcclFunc_t coll, int/*mcclDevRedOp_t*/ red, mcclDataType_t ty) {
  bool isFloat;
  switch (ty) {
  case mcclFloat64:
  case mcclFloat32:
  case mcclFloat16:
  case mcclBfloat16:
  case mcclFloat8e4m3:
  case mcclFloat8e5m2:
    isFloat = true;
    break;
  default:
    isFloat = false;
    break;
  }

  switch (coll) {
  case mcclFuncAllGather:
    return true;
  case mcclFuncAllReduce:
  case mcclFuncReduceScatter:
    return red == mcclDevSum && isFloat && ty != mcclFloat64;
  default:
    return false;
  }
}

static uint32_t mcclSymkMask(struct mcclComm* comm, mcclFunc_t coll, int/*mcclDevRedOp_t*/ red, mcclDataType_t ty, size_t nElts) {
  uint32_t kmask = kernelMask_coll(coll);
  uint32_t userMask = kernelMask_user();
  kmask &= userMask;
  // The generated MUSA code intentionally excludes unported multicast/LL
  // entry points. Never select a non-null host stub whose device body is empty.
  kmask &= (1u << mcclSymkKernelId_AllReduce_RSxLD_AGxST) |
           (1u << mcclSymkKernelId_AllGather_ST) |
           (1u << mcclSymkKernelId_ReduceScatter_LD) |
           (1u << mcclSymkKernelId_AllGather_RailRing_LsaSTMC) |
           (1u << mcclSymkKernelId_ReduceScatter_RailA2A_LsaLD);
  if (comm->minCompCap < 31) kmask = 0;
  if (coll == mcclFuncReduceScatter && ty != mcclFloat32) kmask &= ~kernelMask_GIN;
  // The rail AllGather kernel consumes byte counts, not typed element counts.
  if (coll == mcclFuncAllGather && ty != mcclInt8) kmask &= ~kernelMask_GIN;

  bool hasSTMC = comm->mtlsSupport;
  bool hasLDMC = false;
  if (comm->mtlsSupport) {
    switch (ty) {
    case mcclInt32:
    case mcclUint32:
    case mcclInt64:
    case mcclUint64:
    case mcclFloat16:
    case mcclBfloat16:
      hasLDMC = red == mcclDevSum || red == mcclDevMinMax;
      break;
    case mcclFloat8e4m3:
    case mcclFloat8e5m2:
      hasLDMC = red == mcclDevSum || red == mcclDevMinMax;
      hasLDMC &= comm->compCap >= 71;
      break;
    case mcclFloat:
    case mcclDouble:
      hasLDMC = red == mcclDevSum;
      break;
    default: break;
    }
  }
  // The historical AG name is retained for compatibility; its MUSA body uses
  // P2P stores and does not require hardware multicast.
  if (!hasSTMC) kmask &= ~(kernelMask_STMC & ~(1u << mcclSymkKernelId_AllGather_RailRing_LsaSTMC));
  if (!hasLDMC) kmask &= ~kernelMask_LDMC;

  uint32_t allKernelMask = (1u<<(int)mcclSymkKernelId_Count)-1u;
  if (mcclParamSymGinKernelsEnable() == 0 && userMask == allKernelMask) kmask &= ~kernelMask_GIN;
  if (!comm->symkState.ginNativeReady) kmask &= ~kernelMask_GIN;

  size_t nBytes = nElts*mcclTypeSize(ty);
  size_t nBusBytes = (coll == mcclFuncAllReduce ? 1 : comm->nRanks)*nBytes;
  // LL kernels use 32-bit ints to track element counts and indices.
  if (nBusBytes >= (size_t(2)<<30)) kmask &= ~kernelMask_LL;
  // Any kernel might use 32-bit int to track unrolled loop chunks (which are going
  // to be at least 32 bytes per chunk)
  if (nBusBytes >= 32*(size_t(2)<<30)) kmask = 0;

  // Native GIN is the only symmetric path currently valid across nodes. Keep
  // the legacy LSA restriction for multi-node communicators.
  if (comm->nNodes > 1) kmask &= ~kernelMask_LSA;
  else kmask &= ~kernelMask_GIN;

  return kmask;
}

bool mcclSymkAvailable(struct mcclComm* comm, mcclFunc_t coll, int/*mcclDevRedOp_t*/ red,
                       mcclDataType_t ty, size_t nElts) {
  if (!comm->symmetricSupport) return false;
  if (!mcclSymkImplemented(coll, red, ty))
    return false;

  return (mcclSymkMask(comm, coll, red, ty, nElts) != 0);
}

mcclResult_t mcclSymkPickKernel(
    struct mcclComm* comm, mcclFunc_t coll, int/*mcclDevRedOp_t*/ red, mcclDataType_t ty,
    size_t nEltsTotal, size_t nEltsMax, int nWorks,
    float* estTimeUs, mcclSymkKernelId* kernelId, int* nBlocks, int* nWarps
  ) {
  uint32_t kmask = mcclSymkMask(comm, coll, red, ty, nEltsMax);

  // We currently don't support grouping for LL kernels.
  if (nWorks > 1)
    kmask &= ~kernelMask_LL;

  mcclSymkKernelId bestKernel = mcclSymkKernelId_Count;
  float bestTime = 1.e30f;
  int bestBlocks = 999;
  size_t nBytes = nEltsTotal*mcclTypeSize(ty);

  constexpr float smPenalty = .025f; // 2.5% percent increase in time per SM
  uint32_t kmaskRemain = kmask;
  while (kmaskRemain != 0) {
    mcclSymkKernelId k = (mcclSymkKernelId)popFirstOneBit(&kmaskRemain);
    float kTime;
    int kBlocks;
    queryModel(comm, k, nBytes, &kTime, &kBlocks);
    if ((1u << k) & kernelMask_GIN)
      kBlocks = std::min(kBlocks, comm->symkState.ginBlocks);
    if (kTime*(1.0f + smPenalty*kBlocks) < bestTime*(1.0f + smPenalty*bestBlocks)) {
      bestKernel = k;
      bestTime = kTime;
      bestBlocks = kBlocks;
    }
  }

  *kernelId = bestKernel;
  *estTimeUs = kmask==0 || kernelMask_user() == (1<<mcclSymkKernelId_Count)-1 ? bestTime : 0.0f;
  *nBlocks = bestBlocks;
  *nWarps = 16;
  return mcclSuccess;
}

const char* mcclSymkKernelIdToString(int kernelId) {
  if (kernelId < 0 || kernelId >= mcclSymkKernelId_Count) {
    return "Unknown";
  }
  return kernelName[kernelId];
}

/* this function fills in the devWork except nextWorkOffset */
mcclResult_t mcclSymkMakeDevWork(struct mcclComm* comm, struct mcclTaskColl* task, struct mcclSymkDevWork* outDevWork) {
  outDevWork->rootRank = task->root;
  outDevWork->redOpArg = task->opDev.scalarArg;
  outDevWork->nElts = task->count;
  outDevWork->inputWin = task->sendWin->vidmem;
  outDevWork->inputOff = (uint8_t*)task->sendbuff - (uint8_t*)task->sendWin->userPtr;
  outDevWork->outputWin = task->recvWin->vidmem;
  outDevWork->outputOff = (uint8_t*)task->recvbuff - (uint8_t*)task->recvWin->userPtr;
  outDevWork->sChannelId = 0xffff;
  outDevWork->nChannels = 0;
  return mcclSuccess;
}
