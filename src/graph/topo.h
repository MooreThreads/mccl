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

#ifndef MCCL_TOPO_H_
#define MCCL_TOPO_H_

#include "graph.h"
#include "core.h"
#include "xml.h"
#include "net.h"

#define LOC_BW 5000.0
#define MP31_MTLINK_BW 27.0
#define SM60_MTLINK_BW 18.0
#define SM70_MTLINK_BW 20.0
#define SM80_MTLINK_BW 20.0
#define SM90_MTLINK_BW 20.6
#define SM86_MTLINK_BW 12.0
#define SM100_MTLINK_BW 40.1
#define PCI_BW 12.0           // PCI Gen3 x16
#define AMD_BW 16.0
#define BDW_QPI_BW 6.0
#define SKL_QPI_BW 10.0
#define SRP_QPI_BW 22.0
#define ERP_QPI_BW 40.0
#define ZPI_BW 6.0
#define YONGFENG_ZPI_BW 9.0
#define P9_BW 32.0
#define ARM_BW 6.0
#define NET_BW 12.0           // 100Gbit

// Intel CPU convert GPU P2P traffic into 64B PCI TLPs, so GPU
// to GPU traffic consumes more PCI bandwidth.
#define INTEL_P2P_OVERHEAD(bw) (bw*6/5)

#define MCCL_TOPO_NODE_TYPES 7
#define GPU 0
#define PCI 1
#define NVS 2
#define CPU 3 // Actually NUMA domains
#define NIC 4
#define NET 5
#define GIN 6
extern const char* topoNodeTypeStr[];

// We want link types and path types to match as much as possible
#define LINK_LOC 0
#define LINK_MTL 1
// Skipping 2 for PATH_NVB
#define LINK_C2C 3
#define LINK_PCI 4
// Skipping 5 for PATH_PXB
// Skipping 6 for PATH_PXN
// Skipping 7 for PATH_P2C
// Skipping 8 for PATH_PHB
#define LINK_SYS 9
#define LINK_NET 10
extern const char* topoLinkTypeStr[];

// Local (myself)
#define PATH_LOC 0

// Connection traversing MTLink
#define PATH_MTL 1

// Connection through MTLink using an intermediate GPU
#define PATH_NVB 2

// Connection through C2C
#define PATH_C2C 3

// Connection traversing at most a single PCIe bridge
#define PATH_PIX 4

// Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
#define PATH_PXB 5

// Connection between a GPU and a NIC using the C2C connection to the CPU and the PCIe connection to the NIC
#define PATH_P2C 6

// Connection between a GPU and a NIC using an intermediate GPU. Used to enable rail-local, aggregated network send/recv operations.
#define PATH_PXN 7

// Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
#define PATH_PHB 8

// Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
#define PATH_SYS 9

// Connection through the network
#define PATH_NET 10

// New type of path which should precede PATH_PIX
#define PATH_PORT PATH_MTL

// Disconnected
#define PATH_DIS 11
extern const char* topoPathTypeStr[];

extern int64_t mcclParamPxnC2c();

struct mcclTopoNode;
struct mcclTopoLink {
  int type;
  float bw;
  struct mcclTopoNode* remNode;
};
// Allows for up to 32 NICs per node on GB200-MTL72
#define MCCL_TOPO_MAX_LINKS 576
#define MCCL_TOPO_MAX_HOPS (MCCL_TOPO_MAX_NODES*MCCL_TOPO_NODE_TYPES)

struct mcclTopoLinkList {
  struct mcclTopoLink* list[MCCL_TOPO_MAX_HOPS];
  int count;
  float bw;
  int type;
};

#define MCCL_TOPO_UNDEF (-1)

#define MCCL_TOPO_ID_LOCAL_ID_MASK 0x00ffffffffffffff
#define MCCL_TOPO_ID_SYSTEM_ID(id) (id >> 56)
#define MCCL_TOPO_ID_LOCAL_ID(id) (id & MCCL_TOPO_ID_LOCAL_ID_MASK)
#define MCCL_TOPO_LOCAL_NIC_ID(numaid, busid) (((int64_t)numaid << 56) + busid)
#define MCCL_TOPO_ID(systemid, localid) (((int64_t)systemid << 56) + (localid & MCCL_TOPO_ID_LOCAL_ID_MASK))

struct mcclTopoNode {
  int type;
  int64_t id;
  // Type specific data
  union {
    struct {
      int dev; // MTML dev number
      int rank;
      int musaCompCap;
      int gdrSupport;
    }gpu;
    struct {
      int dev; // Plugin dev number
      uint64_t pciId;
      uint64_t asic;
      int port;
      float bw;
      float latency;
      int gdrSupport;
      int collSupport;
      int maxChannels;
      int localGpu;
    }net;
    struct {
      int arch;
      int vendor;
      int model;
      cpu_set_t affinity;
    }cpu;
    struct {
      uint64_t device;
    }pci;
  };
  int nlinks;
  struct mcclTopoLink links[MCCL_TOPO_MAX_LINKS];
  // Pre-computed paths to GPUs and NICs
  struct mcclTopoLinkList* paths[MCCL_TOPO_NODE_TYPES];
  // Used during search
  uint64_t used;
};

struct mcclTopoNodeSet {
  int count;
  struct mcclTopoNode nodes[MCCL_TOPO_MAX_NODES];
};

struct mcclTopoSystem {
  int systemId;
  uint64_t hostHashes[MCCL_TOPO_MAX_NODES];
  int nHosts;
  struct mcclTopoNodeSet nodes[MCCL_TOPO_NODE_TYPES];
  float maxBw;
  float totalBw;
  int inter;
};

mcclResult_t mcclTopoGetNode(struct mcclTopoSystem* system, struct mcclTopoNode** node, int type, uint64_t id);
mcclResult_t mcclTopoCreateNode(struct mcclTopoSystem* system, struct mcclTopoNode** node, int type, uint64_t id);
mcclResult_t mcclTopoRemoveNode(struct mcclTopoSystem* system, int type, int id);
mcclResult_t mcclTopoConnectNodes(struct mcclTopoNode* node, struct mcclTopoNode* remNode, int type, float bw);
mcclResult_t mcclTopoPrintPaths(struct mcclTopoSystem* system);
mcclResult_t mcclTopoLoadSystem(const char* xmlTopoFile, struct mcclTopoSystem* system);
mcclResult_t mcclTopoGetIntermediateRank(struct mcclTopoSystem* system, int rank, int64_t netId, int* intermediateRank);
mcclResult_t mcclTopoGetGpuMinPath(struct mcclTopoSystem* system, int type, int* min);
mcclResult_t mcclTopoGetGpuMaxPath(struct mcclTopoSystem* system, int type, int* max);
mcclResult_t mcclTopoSplitMtLink(struct mcclTopoSystem* system, int* splitMtLink);

struct mcclTopoNetInfo {
  bool coll;
  bool gin;
  // communicator-specific information
  int netPluginIndex;
  bool dmaBufSupport;
  // NIC fusion
  int mergeLevel;
  const char* forceMerge;
  // dev count tracking functions (not part of mcclNet)
  mcclResult_t (*getDevCount)(int, int*, int*);
  mcclResult_t (*setVirtDevCount)(int, int);
  // mcclNet API functions
  const char* name;
  mcclResult_t (*getProperties)(int, mcclNetProperties_t*);
  mcclResult_t (*makeVDevice)(int*, mcclNetVDeviceProps_t*);
  mcclResult_t (*devices)(int*);
};

mcclResult_t mcclTopoProcessNet(mcclXml* xml, const char* dumpXmlFile, struct mcclTopoNetInfo* net);
mcclResult_t mcclTopoProcessGin(mcclXml* xml, struct mcclTopoNetInfo* gin);
mcclResult_t mcclTopoGetFusionEnv(int* mergeLevel, const char** forceMerge);

#define MCCL_TOPO_XML_MAX_NODES 256
#define MCCL_GRAPH_XML_MAX_NODES 4096
mcclResult_t mcclTopoGetSystemFromXml(struct mcclXml* xml, struct mcclTopoSystem** topoSystem, uint64_t localHostHash);
mcclResult_t mcclTopoGetGraphFromXml(struct mcclXmlNode *xmlGraphs, struct mcclTopoSystem* system, struct mcclTopoGraph* graph, int* nChannels);
mcclResult_t mcclTopoGetXmlFromGraphs(int ngraphs, struct mcclTopoGraph** graphs, struct mcclTopoSystem* system, struct mcclXml *xml);

mcclResult_t mcclTopoGetCompCap(struct mcclTopoSystem* system, int* ccMin, int* ccMax);

static mcclResult_t mcclTopoIdToIndex(struct mcclTopoSystem* system, int type, int64_t id, int* index) {
  *index = -1;
  for (int i=0; i<system->nodes[type].count; i++) {
    if (system->nodes[type].nodes[i].id == id) {
      *index = i;
      return mcclSuccess;
    }
  }
  return mcclInternalError;
}

static mcclResult_t mcclTopoRankToIndex(struct mcclTopoSystem* system, int rank, int* index, bool showWarn) {
  *index = -1;
  for (int i=0; i<system->nodes[GPU].count; i++) {
    if (system->nodes[GPU].nodes[i].gpu.rank == rank) {
      *index = i;
      return mcclSuccess;
    }
  }
  if (showWarn) WARN("mcclTopoRankToIndex could not find rank %d", rank);
  return mcclInternalError;
}

static mcclResult_t mcclTopoDevToRank(struct mcclTopoSystem* system, int dev, int* rank) {
  *rank = -1;
  for (int i=0; i<system->nodes[GPU].count; i++) {
    if (MCCL_TOPO_ID_SYSTEM_ID(system->nodes[GPU].nodes[i].id) != system->systemId) continue; // Only consider GPUs on our node
    if (system->nodes[GPU].nodes[i].gpu.dev == dev) {
      *rank = system->nodes[GPU].nodes[i].gpu.rank;
      return mcclSuccess;
    }
  }
  return mcclInternalError;
}

extern struct kvDict nicPathKvList[];

static mcclResult_t mcclTopoIdToNetDev(struct mcclTopoSystem* system, int64_t id, int* netDev) {
  *netDev = -1;
  for (int i=0; i<system->nodes[NET].count; i++) {
    if (system->nodes[NET].nodes[i].id == id) {
      *netDev = system->nodes[NET].nodes[i].net.dev;
      return mcclSuccess;
    }
  }
  WARN("Could not find NET with id %lx", id);
  return mcclInternalError;
}

// Returns MTLink bw in GB/s
static float mcclTopoMTLinkBw(int musaCompCap) {
  return MP31_MTLINK_BW; 
    // musaCompCap >= 100 ? SM100_MTLINK_BW :
    // musaCompCap >= 90 ? SM90_MTLINK_BW :
    // musaCompCap == 86 ? SM86_MTLINK_BW :
    // musaCompCap >= 80 ? SM80_MTLINK_BW :
    // musaCompCap >= 70 ? SM70_MTLINK_BW :
    // musaCompCap >= 60 ? SM60_MTLINK_BW :
    // SM80_MTLINK_BW;
}

// Mirror bits
static bool isPow2(int val) {
  return (val & (val-1)) == 0;
}
static int mirrorBits(int val, int pow2) {
  int mirror = 0;
  for (int b=1, mb=(pow2>>1); b<pow2; b<<=1, mb>>=1) if (val & b) mirror |= mb;
  return mirror;
}
#endif
