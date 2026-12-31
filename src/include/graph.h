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

#ifndef MCCL_GRAPH_H_
#define MCCL_GRAPH_H_

#include "mccl.h"
#include "device.h"
#include <limits.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdio.h>
#include <sched.h>

mcclResult_t mcclTopoMusaPath(int musaDev, char** path);

struct mcclTopoSystem;
// Build the topology
mcclResult_t mcclTopoGetSystem(struct mcclComm* comm, struct mcclTopoSystem** system, const char* dumpXmlFile=NULL);
mcclResult_t mcclTopoSortSystem(struct mcclTopoSystem* system);
mcclResult_t mcclTopoPrint(struct mcclTopoSystem* system);

mcclResult_t mcclTopoComputePaths(struct mcclTopoSystem* system, struct mcclComm* comm);
mcclResult_t mcclTopoCheckCrossNicSupport(bool* supported);
void mcclTopoFree(struct mcclTopoSystem* system);
mcclResult_t mcclTopoTrimSystem(struct mcclTopoSystem* system, struct mcclComm* comm);
mcclResult_t mcclTopoComputeP2pChannels(struct mcclComm* comm);
mcclResult_t mcclTopoGetNvbGpus(struct mcclTopoSystem* system, int rank, int* nranks, int** ranks);
mcclResult_t mcclTopoPathAllMTLink(struct mcclTopoSystem* system, int* allMtLink);
mcclResult_t mcclTopoGetMaxNetBw(struct mcclTopoSystem* system, float* maxBw);

mcclResult_t mcclTopoComputeCommCPU(struct mcclComm* comm);

// Query topology
mcclResult_t mcclTopoGetNetDev(struct mcclComm* comm, int rank, struct mcclTopoGraph* graph, int channelId, int peerRank, int64_t* id, int* dev, int* proxyRank);
mcclResult_t mcclTopoCheckP2p(struct mcclComm* comm, struct mcclTopoSystem* system, int rank1, int rank2, int* p2p, int *read, int* intermediateRank, int* musaP2p);
mcclResult_t mcclTopoCheckMNMTL(struct mcclTopoSystem* system, struct mcclPeerInfo* info1, struct mcclPeerInfo* info2, int* ret);
enum mcclTopoGdrMode {
  mcclTopoGdrModeDisable = 0,
  mcclTopoGdrModeDefault = 1,
  mcclTopoGdrModePci = 2,
  mcclTopoGdrModeNum = 3
};
mcclResult_t mcclTopoCheckGdr(struct mcclTopoSystem* topo, int rank, int64_t netId, int read, enum mcclTopoGdrMode* gdrMode);
mcclResult_t mcclTopoNeedFlush(struct mcclComm* comm, int64_t netId, int netDev, int rank, int* flush);
mcclResult_t mcclTopoIsGdrAvail(struct mcclTopoSystem* system, int rank, bool *avail);
mcclResult_t mcclTopoCheckNet(struct mcclTopoSystem* system, int rank1, int rank2, int* net);
int mcclPxnDisable(struct mcclComm* comm);
mcclResult_t mcclTopoGetPxnRanks(struct mcclComm* comm, int** intermediateRanks, int* nranks);
mcclResult_t mcclGetLocalCpu(struct mcclTopoSystem* system, int gpu, int* retCpu);

mcclResult_t mcclGetUserP2pLevel(int* level);

// Find CPU affinity
mcclResult_t mcclTopoGetCpuAffinity(struct mcclTopoSystem* system, int rank, cpu_set_t* affinity);

#define MCCL_TOPO_CPU_ARCH_X86 1
#define MCCL_TOPO_CPU_ARCH_POWER 2
#define MCCL_TOPO_CPU_ARCH_ARM 3
#define MCCL_TOPO_CPU_ARCH_MIXED 4
#define MCCL_TOPO_CPU_VENDOR_INTEL 1
#define MCCL_TOPO_CPU_VENDOR_AMD 2
#define MCCL_TOPO_CPU_VENDOR_ZHAOXIN 3
#define MCCL_TOPO_CPU_VENDOR_MIXED 4
#define MCCL_TOPO_CPU_MODEL_INTEL_BDW 1
#define MCCL_TOPO_CPU_MODEL_INTEL_SKL 2
#define MCCL_TOPO_CPU_MODEL_INTEL_SRP 3
#define MCCL_TOPO_CPU_MODEL_INTEL_ERP 4
#define MCCL_TOPO_CPU_MODEL_YONGFENG 1
mcclResult_t mcclTopoCpuType(struct mcclTopoSystem* system, int* arch, int* vendor, int* model);
mcclResult_t mcclTopoGetGpuCount(struct mcclTopoSystem* system, int* count);
mcclResult_t mcclTopoGetNetCount(struct mcclTopoSystem* system, int* count);
mcclResult_t mcclTopoGetNvsCount(struct mcclTopoSystem* system, int* count);
mcclResult_t mcclTopoGetLocalNet(struct mcclTopoSystem* system, int rank, int channelId, int64_t* id, int* dev);
mcclResult_t mcclTopoGetLocalNets(struct mcclTopoSystem* system, int rank, int64_t* localNets, int* localNetCount);
mcclResult_t mcclTopoGetLocalGinDev(struct mcclTopoSystem* system, int rank, int channelId, int* dev);
mcclResult_t mcclTopoGetLocalGinDevs(struct mcclComm* comm, int* localGinDevs, int* localGinCount);
mcclResult_t mcclTopoGetLocalGpu(struct mcclTopoSystem* system, int64_t netId, int* gpuIndex);
mcclResult_t getLocalNetCountByBw(struct mcclTopoSystem* system, int gpu, int *count);

enum netDevsPolicy {
  NETDEVS_POLICY_AUTO = 0x0,
  NETDEVS_POLICY_ALL = 0x1,
  NETDEVS_POLICY_MAX = 0x2,
  NETDEVS_POLICY_UNDEF = 0xffffffff
};
mcclResult_t mcclTopoGetNetDevsPolicy(enum netDevsPolicy* policy, int* policyNum);

// Allows for up to 32 NICs per node on GB200-MTL72
#define MCCL_TOPO_MAX_NODES 576
mcclResult_t mcclTopoGetLocal(struct mcclTopoSystem* system, int type, int index, int resultType, int locals[MCCL_TOPO_MAX_NODES], int* localCount, int* pathType);

// Init search. Needs to be done before calling mcclTopoCompute
mcclResult_t mcclTopoSearchInit(struct mcclTopoSystem* system);

#define MCCL_TOPO_PATTERN_BALANCED_TREE 1   // Spread NIC traffic between two GPUs (Tree parent + one child on first GPU, second child on second GPU)
#define MCCL_TOPO_PATTERN_SPLIT_TREE 2      // Spread NIC traffic between two GPUs (Tree parent on first GPU, tree children on the second GPU)
#define MCCL_TOPO_PATTERN_TREE 3            // All NIC traffic going to/from the same GPU
#define MCCL_TOPO_PATTERN_RING 4            // Ring
#define MCCL_TOPO_PATTERN_MTLS 5            // MTLS+SHARP and MTLS+Tree
#define MCCL_TOPO_PATTERN_COLLNET_DIRECT 6  // Collnet Direct
struct mcclTopoGraph {
  // Input / output
  int id; // ring : 0, tree : 1, collnet : 2, mtls : 3, collnetDirect : 4
  int pattern;
  int crossNic;
  int collNet;
  int minChannels;
  int maxChannels;
  // Output
  int nChannels;
  float bwIntra;
  float bwInter;
  float latencyInter;
  int typeIntra;
  int typeInter;
  int sameChannels;
  int nHops;
  int intra[MAXCHANNELS*MCCL_TOPO_MAX_NODES];
  int64_t inter[MAXCHANNELS*2];
};
mcclResult_t mcclTopoCompute(struct mcclTopoSystem* system, struct mcclTopoGraph* graph);

mcclResult_t mcclTopoPrintGraph(struct mcclTopoSystem* system, struct mcclTopoGraph* graph);
mcclResult_t mcclTopoDumpGraphs(struct mcclTopoSystem* system, int ngraphs, struct mcclTopoGraph** graphs);

struct mcclTopoRanks {
  int crossNicRing;
  int ringRecv[MAXCHANNELS];
  int ringSend[MAXCHANNELS];
  int ringPrev[MAXCHANNELS];
  int ringNext[MAXCHANNELS];
  int treeToParent[MAXCHANNELS];
  int treeToChild0[MAXCHANNELS];
  int treeToChild1[MAXCHANNELS];
  int mtlsHeads[MAXCHANNELS];
  int mtlsHeadNum;
};

mcclResult_t mcclTopoPreset(struct mcclComm* comm, struct mcclTopoGraph** graphs, struct mcclTopoRanks* topoRanks);

mcclResult_t mcclTopoPostset(struct mcclComm* comm, int* firstRanks, int* treePatterns,
    struct mcclTopoRanks** allTopoRanks, int* rings, struct mcclTopoGraph** graphs, struct mcclComm* parent);

mcclResult_t mcclTopoInitTunerConstants(struct mcclComm* comm);
mcclResult_t mcclTopoTuneModel(struct mcclComm* comm, int minCompCap, int maxCompCap, struct mcclTopoGraph** graphs);
mcclResult_t mcclTopoGetAlgoTime(struct mcclComm* comm, int coll, int algorithm, int protocol, size_t nBytes, int numPipeOps, float* time);

#endif
