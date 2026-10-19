/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "core.h"
#include "graph.h"
#include "topo.h"
#include "comm.h"
#include "net.h"
#include "channel.h"
#include "transport.h"
#include "device.h"
#include "auto_tuning.h"

// Pre-compute GPU->NIC, GPU->GPU and NIC->GPU paths

struct mcclTopoNodeList {
  struct mcclTopoNode* list[MCCL_TOPO_MAX_NODES];
  int count;
};

static mcclResult_t getPath(struct mcclTopoSystem* system, struct mcclTopoNode* node, int t, int64_t id, struct mcclTopoLinkList** path) {
  for (int i=0; i<system->nodes[t].count; i++) {
    if (system->nodes[t].nodes[i].id == id) {
      *path = node->paths[t]+i;
      return mcclSuccess;
    }
  }
  WARN("Could not find node of type %d id %lx", t, id);
  return mcclInternalError;
}

MCCL_PARAM(NvbDisable, "NVB_DISABLE", 0);

static mcclResult_t mcclTopoSetPaths(struct mcclTopoNode* baseNode, struct mcclTopoSystem* system) {
  if (baseNode->paths[baseNode->type] == NULL) {
    MCCLCHECK(mcclCalloc(baseNode->paths+baseNode->type, system->nodes[baseNode->type].count));
    for (int i=0; i<system->nodes[baseNode->type].count; i++) baseNode->paths[baseNode->type][i].type = PATH_DIS;
  }

  // breadth-first search to set all paths to that node in the system
  struct mcclTopoNodeList nodeList;
  struct mcclTopoNodeList nextNodeList = { { 0 }, 0 };
  nodeList.count = 1; nodeList.list[0] = baseNode;
  struct mcclTopoLinkList* basePath;
  MCCLCHECK(getPath(system, baseNode, baseNode->type, baseNode->id, &basePath));
  basePath->count = 0;
  basePath->bw = LOC_BW;
  basePath->type = PATH_LOC;

  while (nodeList.count) {
    nextNodeList.count = 0;
    for (int n=0; n<nodeList.count; n++) {
      struct mcclTopoNode* node = nodeList.list[n];
      struct mcclTopoLinkList* path;
      MCCLCHECK(getPath(system, node, baseNode->type, baseNode->id, &path));
      for (int l=0; l<node->nlinks; l++) {
        struct mcclTopoLink* link = node->links+l;
        struct mcclTopoNode* remNode = link->remNode;
        if (remNode->paths[baseNode->type] == NULL) {
          MCCLCHECK(mcclCalloc(remNode->paths+baseNode->type, system->nodes[baseNode->type].count));
          for (int i=0; i<system->nodes[baseNode->type].count; i++) remNode->paths[baseNode->type][i].type = PATH_DIS;
        }
        struct mcclTopoLinkList* remPath;
        MCCLCHECK(getPath(system, remNode, baseNode->type, baseNode->id, &remPath));
        float bw = std::min(path->bw, link->bw);

        // allow routing through a GPU only as 1 hop
        if (node != baseNode && node->type == GPU &&
            (mcclParamNvbDisable() || link->type != LINK_MTL || remNode->type != GPU || path->count > 1)) continue;

        if ((remPath->bw == 0 || remPath->count > path->count) && remPath->bw < bw) {
          // Find reverse link
          for (int l=0; l<remNode->nlinks; l++) {
            if (remNode->links[l].remNode == node && remNode->links[l].type == link->type) {
              remPath->list[0] = remNode->links+l;
              break;
            }
          }
          if (remPath->list[0] == NULL) {
            WARN("Failed to find reverse path from remNode %d/%lx nlinks %d to node %d/%lx",
                 remNode->type, remNode->id, remNode->nlinks, node->type, node->id);
            return mcclInternalError;
          }
          // Copy the rest of the path
          for (int i=0; i<path->count; i++) remPath->list[i+1] = path->list[i];
          remPath->count = path->count + 1;
          remPath->bw = bw;

          // Start with path type = link type. PATH and LINK types are supposed to match.
          // Don't consider LINK_NET as we only care about the NIC->GPU path.
          int type = link->type == LINK_NET ? LINK_LOC : link->type;
          // Differentiate between one and multiple PCI switches
          if (node->type == PCI && remNode->type == PCI) type = PATH_PXB;
          // Consider a path going through the CPU as PATH_PHB
          if (link->type == LINK_PCI && (node->type == CPU || link->remNode->type == CPU)) type = PATH_PHB;
          // Set 1 hop MTLink as NVB
          if (node->type == GPU && path->type == PATH_MTL && type == PATH_MTL && remPath->count > 1) type = PATH_NVB;

          remPath->type = std::max(path->type, type);

          // Add to the list for the next iteration if not already in the list
          int i;
          for (i=0; i<nextNodeList.count; i++) if (nextNodeList.list[i] == remNode) break;
          if (i == nextNodeList.count) nextNodeList.list[nextNodeList.count++] = remNode;
        }
      }
    }
    memcpy(&nodeList, &nextNodeList, sizeof(nodeList));
  }
  return mcclSuccess;
}

static void printNodePaths(struct mcclTopoSystem* system, struct mcclTopoNode* node) {
  const int linesize = 1024;
  char line[linesize];
#ifdef ENABLE_TRACE
  INFO(MCCL_GRAPH, "Paths from %s/%lx-%lx :", topoNodeTypeStr[node->type], MCCL_TOPO_ID_SYSTEM_ID(node->id), MCCL_TOPO_ID_LOCAL_ID(node->id));
#else
  snprintf(line, linesize, "%s/%lx-%lx :", topoNodeTypeStr[node->type], MCCL_TOPO_ID_SYSTEM_ID(node->id), MCCL_TOPO_ID_LOCAL_ID(node->id));
  int offset = strlen(line);
#endif
  for (int t=0; t<MCCL_TOPO_NODE_TYPES; t++) {
    if (node->paths[t] == NULL) continue;
    for (int n = 0; n<system->nodes[t].count; n++) {
#ifdef ENABLE_TRACE
      line[0] = 0;
      int offset = 0;
      for (int i=0; i<node->paths[t][n].count; i++) {
        struct mcclTopoLink* link = node->paths[t][n].list[i];
        struct mcclTopoNode* remNode = link->remNode;
        snprintf(line+offset, linesize-offset, "--%s(%g)->%s/%lx-%lx", topoLinkTypeStr[link->type], link->bw, topoNodeTypeStr[remNode->type], MCCL_TOPO_ID_SYSTEM_ID(remNode->id), MCCL_TOPO_ID_LOCAL_ID(remNode->id));
        offset = strlen(line);
      }
      INFO(MCCL_GRAPH, "%s (%f)", line, node->paths[t][n].bw);
#else
      snprintf(line+offset, linesize-offset, "%s/%lx-%lx (%d/%.1f/%s) ", topoNodeTypeStr[t], MCCL_TOPO_ID_SYSTEM_ID(system->nodes[t].nodes[n].id), MCCL_TOPO_ID_LOCAL_ID(system->nodes[t].nodes[n].id), node->paths[t][n].count, node->paths[t][n].bw, topoPathTypeStr[node->paths[t][n].type]);
      offset = strlen(line);
#endif
    }
  }
#ifndef ENABLE_TRACE
  INFO(MCCL_GRAPH, "%s", line);
#endif
}

mcclResult_t mcclTopoPrintPaths(struct mcclTopoSystem* system) {
  for (int i=0; i<system->nodes[GPU].count; i++) {
    printNodePaths(system, system->nodes[GPU].nodes+i);
  }
  for (int i=0; i<system->nodes[NET].count; i++) {
    printNodePaths(system, system->nodes[NET].nodes+i);
  }
  for (int i=0; i<system->nodes[GIN].count; i++) {
    printNodePaths(system, system->nodes[GIN].nodes+i);
  }
  return mcclSuccess;
}

mcclResult_t mcclGetLocalCpu(struct mcclTopoSystem* system, int gpu, int* retCpu) {
  // Find the closest CPU to a GPU
  int minHops = 0;
  int localCpu = -1;
  struct mcclTopoLinkList* paths = system->nodes[GPU].nodes[gpu].paths[CPU];
  for (int c=0; c<system->nodes[CPU].count; c++) {
    int hops = paths[c].count;
    if (hops > 0 && (minHops == 0 || hops < minHops)) {
      localCpu = c;
      minHops = hops;
    }
  }
  if (localCpu == -1) {
    WARN("Error : could not find CPU close to GPU %d", gpu);
    return mcclInternalError;
  }
  *retCpu = localCpu;
  return mcclSuccess;
}

static int mergePathType(int type0, int type1){
  int max = std::max(type0,type1);
  int min = std::min(type0,type1);
  if(max == PATH_PHB && min == PATH_C2C) return PATH_P2C;
  else return max;
}

static mcclResult_t addInterStep(struct mcclTopoSystem* system, int tx, int ix, int t1, int i1, int t2, int i2) {
  struct mcclTopoNode* cpuNode = system->nodes[tx].nodes+ix;
  struct mcclTopoNode* srcNode = system->nodes[t1].nodes+i1;

  int l=0;
  // Node 1 -> CPU
  for (int i=0; i<srcNode->paths[tx][ix].count; i++) srcNode->paths[t2][i2].list[l++] = srcNode->paths[tx][ix].list[i];
  // CPU -> Node 2
  for (int i=0; i<cpuNode->paths[t2][i2].count; i++) srcNode->paths[t2][i2].list[l++] = cpuNode->paths[t2][i2].list[i];

  // Update path characteristics
  srcNode->paths[t2][i2].count = l;
  srcNode->paths[t2][i2].type = mergePathType(srcNode->paths[tx][ix].type, cpuNode->paths[t2][i2].type);
  if (tx == GPU) srcNode->paths[t2][i2].type = PATH_PXN;
  srcNode->paths[t2][i2].bw = std::min(srcNode->paths[tx][ix].bw, cpuNode->paths[t2][i2].bw);
  return mcclSuccess;
}

// Remove/free all paths
static void mcclTopoRemovePaths(struct mcclTopoSystem* system) {
  for (int t1=0; t1<MCCL_TOPO_NODE_TYPES; t1++) {
    for (int n=0; n<system->nodes[t1].count; n++) {
      struct mcclTopoNode* node = system->nodes[t1].nodes+n;
      for (int t2=0; t2<MCCL_TOPO_NODE_TYPES; t2++) {
        if (node->paths[t2]) free(node->paths[t2]);
        node->paths[t2] = NULL;
      }
    }
  }
}

static const int levelsOldToNew[] = { PATH_LOC, PATH_PIX, PATH_PXB, PATH_PHB, PATH_SYS, PATH_SYS };
mcclResult_t mcclGetLevel(int* level, const char* disableEnv, const char* levelEnv) {
  if (*level == -1) {
    int l = -1;
    if (disableEnv) {
      const char* str = mcclGetEnv(disableEnv);
      if (str) {
        int disable = strtol(str, NULL, 0);
        if (disable == 1) l = PATH_LOC;
        if (l >= 0) INFO(MCCL_ALL, "%s set by environment to %d", disableEnv, disable);
      }
    }
    if (l == -1) {
      const char* str = mcclGetEnv(levelEnv);
      if (str) {
        for (int i=0; i<=PATH_SYS; i++) {
          if (strcmp(str, topoPathTypeStr[i]) == 0) {
            l = i;
            break;
          }
        }
        // Old style numbering
        // levelsOldToNew to is an array with each index corresponding to the
        // "old level" int, and each value mapping to the correct value defined in topo.h
        // maxOldLevel is a quick check to handle out of bounds (based on the length of levelsOldToNew)
        if (l == -1 && str[0] >= '0' && str[0] <= '9') {
          int oldLevel = strtol(str, NULL, 0);
          const int maxOldLevel = sizeof(levelsOldToNew)/sizeof(int) - 1;
          if (oldLevel > maxOldLevel) oldLevel = maxOldLevel;
          l = levelsOldToNew[oldLevel];
        }
        if (l >= 0) INFO(MCCL_ALL, "%s set by environment to %s", levelEnv, topoPathTypeStr[l]);
      }
    }
    *level = l >= 0 ? l : -2;
  }
  return mcclSuccess;
}

MCCL_PARAM(IgnoreDisabledP2p, "IGNORE_DISABLED_P2P", 0);

static int mcclTopoUserP2pLevel = -1; // Initially "uninitialized".  When initialized but unset, changes to -2.

// Gets the user-provided value of MCCL_P2P_LEVEL/MCCL_P2P_DISABLE.  If the user did not provide any, the value
// of the "level" argument is left unchanged.
mcclResult_t mcclGetUserP2pLevel(int* level) {
  if (mcclTopoUserP2pLevel == -1)
    MCCLCHECK(mcclGetLevel(&mcclTopoUserP2pLevel, "MCCL_P2P_DISABLE", "MCCL_P2P_LEVEL"));
  if (mcclTopoUserP2pLevel != -2)
    *level = mcclTopoUserP2pLevel;
  return mcclSuccess;
}

// Tests two ranks for MUSA P2P connectivity.
// *musaP2p returns 1 if MUSA P2P between the ranks is supported.
// *p2p returns 1 only if the distance between the ranks is no greater than MCCL_P2P_LEVEL.  The connection may go through an intermediate rank.
mcclResult_t mcclTopoCheckP2p(struct mcclComm* comm, struct mcclTopoSystem* system, int rank1, int rank2,
                              int* p2p, int *read, int* intermediateRank, int* musaP2p) {
  int mnmtl = 0;
  struct mcclPeerInfo* info1 = NULL;
  struct mcclPeerInfo* info2 = NULL;
  *p2p = 0;
  if (read) *read = 0;
  if (intermediateRank) *intermediateRank = -1;
  if (musaP2p) *musaP2p = 0;

  // Rule out different nodes / isolated containers
  if (comm) {
    info1 = comm->peerInfo+rank1;
    info2 = comm->peerInfo+rank2;
    if (info1->hostHash != info2->hostHash) {
      if (comm->MNMTL) {
        MCCLCHECK(mcclTopoCheckMNMTL(comm->topo, info1, info2, &mnmtl));
        if (!mnmtl) return mcclSuccess;
      } else {
        return mcclSuccess;
      }
    } else if (info1->shmDev != info2->shmDev) {
      return mcclSuccess;
    }
  }

  // Get GPUs from topology
  int g1, g2;
  MCCLCHECK(mcclTopoRankToIndex(system, rank1, &g1, /*showWarn=*/true));
  struct mcclTopoNode* gpu1 = system->nodes[GPU].nodes+g1;
  if (mcclTopoRankToIndex(system, rank2, &g2, /*showWarn=*/false) == mcclInternalError) {
    // GPU not found, we can't use p2p.
    return mcclSuccess;
  }

  int intermediateIndex = -1;
  // Set intermediate GPU rank, if routing through an intermediate GPU.
  struct mcclTopoLinkList* path = gpu1->paths[GPU]+g2;
  if (path->count == 2) {
    struct mcclTopoNode* intermediateNode = path->list[0]->remNode;
    if (intermediateNode->type == GPU) {
      intermediateIndex = intermediateNode - system->nodes[GPU].nodes;
      if (intermediateRank) *intermediateRank = intermediateNode->gpu.rank;
    }
  }

  // By default don't use P2P across CPU Host Bridges and further apart
  int p2pLevel = PATH_PXB;

  int arch, vendor, model;
  MCCLCHECK(mcclTopoCpuType(system, &arch, &vendor, &model));
  // Allow P2P between pairs of GPUs on AMD systems
  if ((arch == MCCL_TOPO_CPU_ARCH_X86 && vendor == MCCL_TOPO_CPU_VENDOR_AMD) && system->nodes[GPU].count <= 2) p2pLevel = PATH_SYS;

  // User override
  MCCLCHECK(mcclGetUserP2pLevel(&p2pLevel));

  // Compute the PCI distance and compare with the p2pLevel.
  if (path->type <= p2pLevel) *p2p = 1;

  // MCCL_IGNORE_DISABLED_P2P=2 is used by unit tests that don't want to
  // validate against MTML at all since they are pretending to be on other hw.
  bool checkMtml = (mcclParamIgnoreDisabledP2p() != 2 && g1 != g2 &&
                    (comm == NULL || (info1->hostHash == comm->peerInfo[comm->rank].hostHash &&
                                      info1->hostHash == info2->hostHash)));
  if (*p2p == 1) {
    if (checkMtml) {
      int indexes[3] = {-1,-1,-1};
      int verticeN = 0;
      MtmlLibrary* mtmlLib;
      MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));

      indexes[verticeN++] = system->nodes[GPU].nodes[g1].gpu.dev;
      if (intermediateIndex != -1) indexes[verticeN++] = system->nodes[GPU].nodes[intermediateIndex].gpu.dev;
      indexes[verticeN++] = system->nodes[GPU].nodes[g2].gpu.dev;

      for (int i=1; i < verticeN; i++) {
        mtmlGpuP2PStatus_t status;
        status = mcclMtmlDevicePairs[indexes[i-1]][indexes[i-0]].p2pStatusRead;
        bool good = status == MTML_P2P_STATUS_OK;
        status = mcclMtmlDevicePairs[indexes[i-1]][indexes[i-0]].p2pStatusWrite;
        good &= status == MTML_P2P_STATUS_OK;
        if (!good) {
          if (!mcclParamIgnoreDisabledP2p()) {
            if (path->type <= PATH_NVB) {
              WARN("P2P is disabled between MTLINK connected GPUs %d and %d. This should not be the case given their connectivity, and is probably due to a hardware issue. If you still want to proceed, you can set MCCL_IGNORE_DISABLED_P2P=1.", indexes[i-1], indexes[i-0]);
              return mcclUnhandledMusaError;
            } else if (path->type < PATH_SYS) {
              INFO(MCCL_INIT, "P2P is disabled between connected GPUs %d and %d. You can repress this message with MCCL_IGNORE_DISABLED_P2P=1.", indexes[i-1], indexes[i-0]);
            }
          }
          *p2p = 0;
        }
      }
    }
  }

  if (path->type == PATH_MTL) {
    struct mcclTopoNode* gpu2 = system->nodes[GPU].nodes+g2;
    // Enable P2P Read for Ampere/MTLink only
    if (read && (gpu1->gpu.musaCompCap == gpu2->gpu.musaCompCap) && (gpu1->gpu.musaCompCap == 80)) *read = 1;
  }

  if (musaP2p) {
    if (checkMtml) {
      int n1, n2;
      n1 = system->nodes[GPU].nodes[g1].gpu.dev;
      n2 = system->nodes[GPU].nodes[g2].gpu.dev;
      *musaP2p = (mcclMtmlDevicePairs[n1][n2].p2pStatusRead == MTML_P2P_STATUS_OK &&
                  mcclMtmlDevicePairs[n1][n2].p2pStatusWrite == MTML_P2P_STATUS_OK);
    } else {
      // We assume P2P connectivity in case the ranks are connected using MNMTL or are on the same host.
      *musaP2p = (mnmtl || comm == NULL || info1->hostHash == info2->hostHash);
    }
  }

  return mcclSuccess;
}

// MNMTL: Check whether peers are in the same fabric cluster and clique
mcclResult_t mcclTopoCheckMNMTL(struct mcclTopoSystem* system, struct mcclPeerInfo* info1, struct mcclPeerInfo* info2, int* ret) {
  *ret = 0;

  mtmlGpuFabricInfoV_t *fabricInfo1 = &info1->fabricInfo;
  mtmlGpuFabricInfoV_t *fabricInfo2 = &info2->fabricInfo;
  // A zero UUID means we don't have MNMTL fabric info
  unsigned long uuid0 = 0;
  unsigned long uuid1 = 0;
  memcpy(&uuid0, fabricInfo2->clusterUuid, sizeof(uuid0));
  memcpy(&uuid1, fabricInfo2->clusterUuid + sizeof(uuid0), sizeof(uuid1));
  if ((uuid0 | uuid1) == 0) return mcclSuccess;
  if ((memcmp(fabricInfo1->clusterUuid, fabricInfo2->clusterUuid, MTML_GPU_FABRIC_UUID_LEN) == 0) &&
      (fabricInfo1->cliqueId == fabricInfo2->cliqueId)) {
    TRACE(MCCL_NET, "MNMTL matching peer 0x%lx UUID %lx.%lx cliqueId 0x%x",
         info2->busId, uuid0, uuid1, fabricInfo2->cliqueId);
    *ret = 1;
  }
  return mcclSuccess;
}

MCCL_PARAM(NetGdrRead, "NET_GDR_READ", -2);
int mcclTopoUserGdrLevel = -1;
const char* mcclTopoGdrModeStr[mcclTopoGdrModeNum] = { "Disabled", "Default", "PCI" };

// On C2C platforms use GDRDMA on NICs which are connected to the CPUs
MCCL_PARAM(NetGdrC2c, "NET_GDR_C2C", 1);

mcclResult_t mcclTopoCheckGdr(struct mcclTopoSystem* system, int rank, int64_t netId, int read, enum mcclTopoGdrMode* gdrMode) {
  *gdrMode = mcclTopoGdrModeDisable;

  // Get GPU and NET
  int n, g;
  MCCLCHECK(mcclTopoIdToIndex(system, NET, netId, &n));
  struct mcclTopoNode* net = system->nodes[NET].nodes+n;
  MCCLCHECK(mcclTopoRankToIndex(system, rank, &g, /*showWarn=*/true));
  struct mcclTopoNode* gpu = system->nodes[GPU].nodes+g;

  // Check that both the NIC and GPUs support it
  if (net->net.gdrSupport == 0) return mcclSuccess;
  if (gpu->gpu.gdrSupport == 0) return mcclSuccess;

  if (read) { // For reads (sends) only enable under certain conditions
    int gdrReadParam = mcclParamNetGdrRead();
    if (gdrReadParam == 0) return mcclSuccess;
    // Disable GDR Reads pre-Ampere when we have other PCI flows
    if (gdrReadParam < 0 && gpu->gpu.musaCompCap < 80) {
      int mtlink = 0;
      // Since we don't know whether there are other communicators,
      // it's better to keep things local if we have a single GPU.
      if (system->nodes[GPU].count == 1) mtlink = 1;
      for (int i=0; i<system->nodes[GPU].count; i++) {
        if (i == g) continue;
        if (gpu->paths[GPU][i].type == PATH_MTL) {
          mtlink = 1;
          break;
        }
      }
      if (!mtlink) return mcclSuccess;
    }
  }

  // Check if we are close enough that it makes sense to enable GDR
  int netGdrLevel = PATH_PXB;
  MCCLCHECK(mcclGetLevel(&mcclTopoUserGdrLevel, NULL, "MCCL_NET_GDR_LEVEL"));
  if (mcclTopoUserGdrLevel != -2) netGdrLevel = mcclTopoUserGdrLevel;
  int distance = gpu->paths[NET][n].type;
  if (distance == PATH_PXN) {
    // In case of PXN, use the intermediate GPU distance instead
    int proxyRank;
    MCCLCHECK(mcclTopoGetIntermediateRank(system, gpu->gpu.rank, netId, &proxyRank));
    MCCLCHECK(mcclTopoRankToIndex(system, proxyRank, &g, /*showWarn=*/true));
    gpu = system->nodes[GPU].nodes+g;
    distance = gpu->paths[NET][n].type;
  }

  // On C2C platforms we can still use GDRDMA on NICs connected to the CPUs
  if (mcclParamNetGdrC2c() && distance == PATH_P2C) {
    INFO(MCCL_GRAPH | MCCL_NET, "GPU %d / HCA %lx connected via C2C link", rank, netId);
    distance = PATH_C2C;
  }

  if (distance > netGdrLevel) {
    INFO(MCCL_GRAPH|MCCL_NET,"GPU Direct RDMA Disabled for GPU %d / HCA %lx (distance %d > %d)", rank, netId, distance, netGdrLevel);
    return mcclSuccess;
  }

  // Force PCIe mapping if path goes through PCI on a C2C system
  int c;
  MCCLCHECK(mcclGetLocalCpu(system, g, &c));
  if (gpu->paths[CPU][c].type == PATH_C2C && distance != PATH_C2C) *gdrMode = mcclTopoGdrModePci;
  else *gdrMode = mcclTopoGdrModeDefault;

  INFO(MCCL_GRAPH|MCCL_NET,"GPU Direct RDMA Enabled for GPU %d / HCA %lx (distance %d <= %d), read %d mode %s", rank, netId, distance, netGdrLevel, read, mcclTopoGdrModeStr[*gdrMode]);
  return mcclSuccess;
}

mcclResult_t mcclTopoIsGdrAvail(struct mcclTopoSystem* system, int rank, bool *avail) {
  int netNum = system->nodes[NET].count;
  enum mcclTopoGdrMode useGdr = mcclTopoGdrModeDisable;
  *avail = false;
  for (int n = 0; n < netNum; n++) {
    int64_t netId = system->nodes[NET].nodes[n].id;
    MCCLCHECK(mcclTopoCheckGdr(system, rank, netId, 1, &useGdr));
    if (useGdr) {
      *avail = true;
      break;
    }
    MCCLCHECK(mcclTopoCheckGdr(system, rank, netId, 0, &useGdr));
    if (useGdr) {
      *avail = true;
      break;
    }
  }
  return mcclSuccess;
}

// Set to 0 to disable the flush on Hopper when using GDR
MCCL_PARAM(NetForceFlush, "NET_FORCE_FLUSH", 0);

// Determine whether we need to flush the GDR recv buffers
mcclResult_t mcclTopoNeedFlush(struct mcclComm* comm, int64_t netId, int netDev, int rank, int* flush) {
  *flush = 1;
  mcclNetProperties_t props;
  MCCLCHECK(comm->mcclNet->getProperties(netDev, &props));
  if (props.forceFlush == 1 || mcclParamNetForceFlush()) return mcclSuccess;
  int g;
  struct mcclTopoSystem* system = comm->topo;
  MCCLCHECK(mcclTopoRankToIndex(system, rank, &g, /*showWarn=*/true));
  struct mcclTopoNode* gpu = system->nodes[GPU].nodes+g;
  // Flush is required on Ampere and earlier
  if (gpu->gpu.musaCompCap >= 90) *flush = 0;
  // On C2C platforms, data could go through a PCI switch while completions and
  // flags would go through C2C. In that case, force a flush.
  int c, n;
  MCCLCHECK(mcclGetLocalCpu(system, g, &c));
  MCCLCHECK(mcclTopoIdToIndex(system, NET, netId, &n));
  if (gpu->paths[NET][n].type <= PATH_PXB && gpu->paths[CPU][c].type == PATH_C2C) {
    *flush = 1;
  }
  return mcclSuccess;
}

MCCL_PARAM(NetDisableIntra, "NET_DISABLE_INTRA", 1);

// Check whether going through the network would be faster than going through P2P/SHM.
mcclResult_t mcclTopoCheckNet(struct mcclTopoSystem* system, int rank1, int rank2, int* net) {
  if (mcclParamNetDisableIntra() == 1) {
    *net = 0;
    return mcclSuccess;
  }
  *net = 1;
  // First check the current GPU-to-GPU speed.
  int g1, g2;
  if (mcclTopoRankToIndex(system, rank1, &g1, /*showWarn=*/false) != mcclSuccess ||
      mcclTopoRankToIndex(system, rank2, &g2, /*showWarn=*/false) != mcclSuccess) {
    return mcclSuccess;
  }

  struct mcclTopoNode* gpu1 = system->nodes[GPU].nodes+g1;
  struct mcclTopoNode* gpu2 = system->nodes[GPU].nodes+g2;
  float speed = gpu1->paths[GPU][g2].bw;

  // Now check the speed each GPU can access the network through PXB or better
  float netSpeed1 = 0, netSpeed2 = 0;
  for (int n=0; n<system->nodes[NET].count; n++) {
    struct mcclTopoLinkList* path = gpu1->paths[NET]+n;
    if (path->type <= PATH_PXB && path->bw > netSpeed1) netSpeed1 = path->bw;
    path = gpu2->paths[NET]+n;
    if (path->type <= PATH_PXB && path->bw > netSpeed2) netSpeed2 = path->bw;
  }

  if (netSpeed1 > speed && netSpeed2 > speed) return mcclSuccess;
  *net = 0;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetIntermediateRank(struct mcclTopoSystem* system, int rank, int64_t netId, int* intermediateRank) {
  // Get GPU and NET
  int n, g;
  MCCLCHECK(mcclTopoIdToIndex(system, NET, netId, &n));
  MCCLCHECK(mcclTopoRankToIndex(system, rank, &g, /*showWarn=*/true));
  struct mcclTopoNode* gpu = system->nodes[GPU].nodes+g;
  struct mcclTopoLinkList* path = gpu->paths[NET]+n;
  if (path->type == PATH_PXN) {
    struct mcclTopoNode* node;
    int type = NVS;
    for (int i=0; i<path->count && type == NVS; i++) {
      node = path->list[i]->remNode;
      type = node->type;
    }
    if (type != GPU) {
      WARN("Could not find intermediate GPU between GPU rank %d and NIC %lx", rank, netId);
      return mcclInternalError;
    }
    *intermediateRank = node->gpu.rank;
  } else {
    *intermediateRank = rank;
  }
  return mcclSuccess;
}

MCCL_PARAM(PxnDisable, "PXN_DISABLE", 1);

// Net v4 plugins don't have non-blocking connect/accept. We can't therefore use
// remote proxies without risking deadlocks
int mcclPxnDisable(struct mcclComm* comm) {
  static int pxnDisable = -1;
  if (pxnDisable == -1) {
    if (comm && comm->mcclNetVer == 4) {
      INFO(MCCL_INIT, "PXN Disabled as plugin is v4");
      pxnDisable = 1;
    } else {
      pxnDisable = mcclParamPxnDisable();
    }
  }
  return pxnDisable;
}

mcclResult_t mcclTopoGetPxnRanks(struct mcclComm* comm, int** intermediateRanks, int* nranks) {
  struct mcclTopoSystem* system = comm->topo;
  *nranks = 0;
  *intermediateRanks = NULL;
  if (system->inter == 0) return mcclSuccess;

  int nr = 0;
  int* ranks = NULL;
  for (int rank=0; rank<comm->nRanks; rank++) {
    int64_t netId;
    int proxyRank;
    MCCLCHECK(mcclTopoGetNetDev(comm, comm->rank, NULL, 0, rank, &netId, NULL, &proxyRank));
    if (proxyRank == comm->rank) continue;
    enum mcclTopoGdrMode useGdr;
    MCCLCHECK(mcclTopoCheckGdr(comm->topo, comm->rank, netId, 1, &useGdr));
    if (useGdr == mcclTopoGdrModeDisable) continue;
    int found = 0;
    for (int r=0; r<nr; r++) {
      if (ranks[r] == proxyRank) found = 1;
    }
    if (!found) {
      MCCLCHECK(mcclRealloc(&ranks, nr, nr+1));
      ranks[nr++] = proxyRank;
    }
  }
  *nranks = nr;
  *intermediateRanks = ranks;
  return mcclSuccess;
}

MCCL_PARAM(PxnC2c, "PXN_C2C", 1);

mcclResult_t mcclTopoComputePaths(struct mcclTopoSystem* system, struct mcclComm* comm) {
  // Precompute paths between GPUs/NICs.

  // Remove everything in case we're re-computing
  mcclTopoRemovePaths(system);

  // Set direct paths to CPUs. We need them in many cases.
  for (int c=0; c<system->nodes[CPU].count; c++) {
    MCCLCHECK(mcclTopoSetPaths(system->nodes[CPU].nodes+c, system));
  }

  // Set direct paths to GPUs.
  for (int g=0; g<system->nodes[GPU].count; g++) {
    MCCLCHECK(mcclTopoSetPaths(system->nodes[GPU].nodes+g, system));
  }

  // Set direct paths to NICs.
  for (int n=0; n<system->nodes[NET].count; n++) {
    MCCLCHECK(mcclTopoSetPaths(system->nodes[NET].nodes+n, system));
  }

  // GIN devices have a plugin-owned device namespace and topology. Compute
  // their paths independently from ordinary NET devices.
  for (int n=0; n<system->nodes[GIN].count; n++) {
    MCCLCHECK(mcclTopoSetPaths(system->nodes[GIN].nodes+n, system));
  }

  // Set direct paths to MTSwitches.
  for (int n=0; n<system->nodes[NVS].count; n++) {
    MCCLCHECK(mcclTopoSetPaths(system->nodes[NVS].nodes+n, system));
  }

  // Update path for GPUs when we don't want to / can't use GPU Direct P2P
  for (int g=0; g<system->nodes[GPU].count; g++) {
    for (int p=0; p<system->nodes[GPU].count; p++) {
      int p2p;
      MCCLCHECK(mcclTopoCheckP2p(comm, system, system->nodes[GPU].nodes[p].gpu.rank,
                                 system->nodes[GPU].nodes[g].gpu.rank, &p2p, NULL, NULL, NULL));
      if (p2p == 0) {
        // Divert all traffic through the CPU
        int cpu;
        MCCLCHECK(mcclGetLocalCpu(system, g, &cpu));
        MCCLCHECK(addInterStep(system, CPU, cpu, GPU, p, GPU, g));
      }
    }

    if (comm == NULL) continue;
    // Remove GPUs we can't (or don't want to) communicate with through P2P or SHM
    struct mcclPeerInfo* dstInfo = comm->peerInfo+system->nodes[GPU].nodes[g].gpu.rank;
    for (int p=0; p<system->nodes[GPU].count; p++) {
      if (p == g) continue;
      struct mcclPeerInfo* srcInfo = comm->peerInfo+system->nodes[GPU].nodes[p].gpu.rank;
      int p2p;
      MCCLCHECK(mcclTransports[TRANSPORT_P2P]->canConnect(&p2p, comm, NULL, srcInfo, dstInfo));
      if (p2p == 0) {
        int shm;
        MCCLCHECK(mcclTransports[TRANSPORT_SHM]->canConnect(&shm, comm, NULL, srcInfo, dstInfo));
        if (shm == 0) {
          // Mark this peer as inaccessible. We'll trim it later.
          system->nodes[GPU].nodes[p].paths[GPU][g].type = PATH_NET;
        }
      }
    }
  }
  // update the GPU -> NIC path in the case of C2C + PHB
  for (int n = 0; n < system->nodes[NET].count; n++) {
    struct mcclTopoNode* netNode = system->nodes[NET].nodes + n;
    for (int g = 0; g < system->nodes[GPU].count; g++) {
      struct mcclTopoNode* gpuNode = system->nodes[GPU].nodes + g;
      int c;
      MCCLCHECK(mcclGetLocalCpu(system, g, &c));
      if (c == -1) continue;
      if (mergePathType(gpuNode->paths[CPU][c].type, netNode->paths[CPU][c].type) == PATH_P2C) {
        gpuNode->paths[NET][n].type = std::min(PATH_P2C, gpuNode->paths[NET][n].type);
        netNode->paths[GPU][g].type = std::min(PATH_P2C, netNode->paths[GPU][g].type);
      }
    }
  }

  // Update paths for NICs (no GPU Direct, PXN, ...)
  for (int n=0; n<system->nodes[NET].count; n++) {
    struct mcclTopoNode* netNode = system->nodes[NET].nodes+n;

    for (int g=0; g<system->nodes[GPU].count; g++) {
      // Check whether we can access the NIC through another MTLink-connected GPU (PXN)
      struct mcclTopoNode* gpu = system->nodes[GPU].nodes+g;
      if (mcclPxnDisable(comm) != 1) {
        int localGpuIndex;
        MCCLCHECK(mcclTopoGetLocalGpu(system, netNode->id, &localGpuIndex));
        if (localGpuIndex != g && localGpuIndex != -1) {
          // PXN = PCI + MTLink.
          struct mcclTopoNode* peerNode = system->nodes[GPU].nodes+localGpuIndex;
          // Only use PXN for NIC n if remote GPU p ...
          int pxnType = mcclParamPxnC2c() ? PATH_P2C : PATH_PXB;
          if (/* (1) is connected to the NIC with PxN type*/
              peerNode->paths[NET][n].type <= pxnType &&
              /* and (2) is connected to us through MTLink */
              peerNode->paths[GPU][g].type <= PATH_MTL &&
              /* and (3) is on the same node as us */
              MCCL_TOPO_ID_SYSTEM_ID(peerNode->id) == MCCL_TOPO_ID_SYSTEM_ID(gpu->id) &&
              /* and (4) has either higher bw to that NIC or avoid going through the CPU (path.type is > PATH_PXN)*/
              (peerNode->paths[NET][n].bw > gpu->paths[NET][n].bw || gpu->paths[NET][n].type > PATH_PXN))
            // We can use that GPU as relay to communicate with that NIC.
            // Only enabling it in the GPU->NIC direction for now to favor
            // receiving locally and sending remotely (consistent with net.cc)
            MCCLCHECK(addInterStep(system, GPU, localGpuIndex, GPU, g, NET, n));
        }
      }
      if (gpu->paths[NET][n].type < PATH_PHB) {
        // Update path when we dont want to / can't use GPU Direct RDMA.
        enum mcclTopoGdrMode gdr;
        MCCLCHECK(mcclTopoCheckGdr(system, system->nodes[GPU].nodes[g].gpu.rank, netNode->id, 0, &gdr));
        if (gdr == 0) {
          // We cannot use GPU Direct RDMA, divert all traffic through the CPU local to the GPU
          int localCpu;
          MCCLCHECK(mcclGetLocalCpu(system, g, &localCpu));
          MCCLCHECK(addInterStep(system, CPU, localCpu, NET, n, GPU, g));
          MCCLCHECK(addInterStep(system, CPU, localCpu, GPU, g, NET, n));
        }
      }
    }
  }

  // Pre-compute NET local gpus to accelerate search
  for (int n=0; n<system->nodes[NET].count; n++) {
    struct mcclTopoNode* net = system->nodes[NET].nodes+n;
    MCCLCHECK(mcclTopoGetLocalGpu(system, net->id, &net->net.localGpu));
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoTrimSystem(struct mcclTopoSystem* system, struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  int *domains;
  int64_t *ids = NULL;
  int myDomain = 0;
  int ngpus = system->nodes[GPU].count;
  MCCLCHECK(mcclCalloc(&domains, system->nodes[GPU].count));
  MCCLCHECKGOTO(mcclCalloc(&ids, system->nodes[GPU].count), ret, fail);
  for (int g=0; g<system->nodes[GPU].count; g++) {
    struct mcclTopoNode* gpu = system->nodes[GPU].nodes+g;
    domains[g] = g;
    ids[g] = gpu->id;
    for (int p=0; p<g; p++) {
      if (gpu->paths[GPU][p].type < PATH_NET) {
        domains[g] = std::min(domains[g], domains[p]);
      }
    }
    if (gpu->gpu.rank == comm->rank) myDomain = domains[g];
  }

  for (int i=0; i<ngpus; i++) {
    if (domains[i] == myDomain) continue;
    struct mcclTopoNode* gpu = NULL;
    int g;
    for (g=0; g<system->nodes[GPU].count /* This one varies over the loops */; g++) {
      gpu = system->nodes[GPU].nodes+g;
      if (gpu->id == ids[i]) break; else gpu=NULL;
    }
    if (gpu == NULL) {
      WARN("Could not find id %lx", ids[i]);
      ret = mcclInternalError;
      goto fail;
    }
    MCCLCHECKGOTO(mcclTopoRemoveNode(system, GPU, g), ret, fail);
  }

  system->inter = system->nodes[GPU].count == comm->nRanks ? 0 : 1;
exit:
  free(domains);
  if (ids) free(ids);
  return ret;
fail:
  goto exit;
}

void mcclTopoFree(struct mcclTopoSystem* system) {
  mcclTopoRemovePaths(system);
  free(system);
}


static mcclResult_t mcclTopoGetNchannels(struct mcclComm* comm, int g /*local gpu index*/, int peerRank, int* nChannels) {
  int peer;
  struct mcclTopoSystem* system = comm->topo;
  struct mcclTopoLinkList* path = NULL;
  if (mcclTopoRankToIndex(system, peerRank, &peer, /*showWarn=*/false) == mcclSuccess) {
    // Same rank
    if (g == peer) {
      *nChannels = -1;
      return mcclSuccess;
    }
    // Local rank
    path = system->nodes[GPU].nodes[peer].paths[GPU]+g;
    if (path->type == PATH_MTL) {
      float mtlBw = mcclTopoMTLinkBw(system->nodes[GPU].nodes[g].gpu.musaCompCap);
      *nChannels = 2*std::max(1, (int)(path->bw / mtlBw));
    } else {
      *nChannels = 2;
    }
  } else {
    // Remote rank, use network
    int nNetChannels = comm->config.nChannelsPerNetPeer;
    if (nNetChannels == MCCL_CONFIG_UNDEF_INT) {
       // check if we need to use more than one NIC, hence more than one channel
       int netCountByBw = 1;
       MCCLCHECK(getLocalNetCountByBw(system, g, &netCountByBw));
       // Avoid overloading channels with 8+ operations as we loose the sync warp, hence a bit of bandwidth.
       // allow up to channels required to drive the NICs
       nNetChannels = mcclTuning::netPeerChannels(
           comm->nRanks, comm->p2pMaxPeers, comm->p2pnChannels, netCountByBw);
    }
    *nChannels = nNetChannels;
  }
  return mcclSuccess;
}

MCCL_PARAM(MinP2pNChannels, "MIN_P2P_NCHANNELS", 1);
MCCL_PARAM(MaxP2pNChannels, "MAX_P2P_NCHANNELS", MAXCHANNELS);
extern int64_t mcclParamWorkArgsBytes();

mcclResult_t mcclTopoComputeP2pChannels(struct mcclComm* comm) {
  /* here we already honor comm->max/minCTAs for p2pnChannels. */
  const int baseChannels = comm->autoCollChannelTarget > 0 ? comm->collChannels : comm->nChannels;
  if (comm->sharedRes->owner != comm) {
    comm->p2pnChannels = std::min(baseChannels, (int)mcclParamMaxP2pNChannels());
    comm->p2pnChannels = std::min(std::max(comm->p2pnChannels, (int)mcclParamMinP2pNChannels()), comm->sharedRes->tpP2pNChannels);
  } else {
    comm->p2pnChannels = std::min(baseChannels, (int)mcclParamMaxP2pNChannels());
    comm->p2pnChannels = std::max(comm->p2pnChannels, (int)mcclParamMinP2pNChannels());
  }

  int minChannels = comm->p2pnChannels;
  // We need to loop through all local GPUs to have a global picture
  for (int g=0; g<comm->topo->nodes[GPU].count; g++) {
    for (int r=0; r<comm->nRanks; r++) {
      int nChannels;
      MCCLCHECK(mcclTopoGetNchannels(comm, g, r, &nChannels));
      if (nChannels >= 0) minChannels = std::min(minChannels, nChannels);
    }
  }

  int minChannelsPerPeer = mcclTuning::p2pPoolFloor(
      {comm->nNodes, comm->nRanks, comm->maxNetBw});
  if (mcclP2pAlltoallShape(comm)) minChannelsPerPeer = 32;
  if (minChannelsPerPeer > 1) {
    minChannels = std::max(minChannels, std::min(minChannelsPerPeer, comm->p2pnChannels));
    INFO(MCCL_GRAPH, "P2P channels per peer min raised to %d", minChannels);
  }

  // Make nChannelsPerPeer and nChannels powers of 2. This is relied on when
  // mapping p2p peers to channels.
  comm->p2pnChannelsPerPeer = pow2Up(minChannels);
  comm->p2pnChannels = pow2Up(comm->p2pnChannels);

  comm->p2pnChannels = std::min(comm->p2pnChannels, pow2Down(mcclDevMaxChannelsForArgsBytes(mcclParamWorkArgsBytes())));
  comm->p2pnChannelsPerPeer = std::min(comm->p2pnChannelsPerPeer, comm->p2pnChannels);

  // Init channels that weren't used so far
  for (int c=comm->nChannels; c<comm->p2pnChannels; c++) MCCLCHECK(initChannel(comm, c));

  const int effectiveMaxPeers =
      mcclTuning::resolveMaxP2pPeers(comm->nRanks, comm->p2pMaxPeers);
  const mcclTuning::Channels p2pBudget = mcclTuning::p2pChannels(
      {comm->nNodes, comm->nRanks, comm->maxNetBw}, comm->p2pnChannels,
      comm->p2pnChannelsPerPeer, /*gather=*/false, /*scatter=*/false,
      /*denseAllToAll=*/false, MCCL_MAX_NTHREADS, /*mp32Local=*/false,
      effectiveMaxPeers);
  INFO(MCCL_INIT,
       "P2P peer budget: maxPeers %d, ranks %d, nodes %d, channels min %d max %d",
       effectiveMaxPeers, comm->nRanks, comm->nNodes, p2pBudget.minimum,
       p2pBudget.maximum);

  return mcclSuccess;
}

mcclResult_t mcclTopoGetNvbGpus(struct mcclTopoSystem* system, int rank, int* nranks, int** ranks) {
  int ngpus = system->nodes[GPU].count;
  MCCLCHECK(mcclCalloc(ranks, ngpus));
  int nvbGpus = 0;
  for (int g=0; g<ngpus; g++) {
    struct mcclTopoNode* gpu = system->nodes[GPU].nodes+g;
    if (gpu->gpu.rank != rank) continue;
    for (int p=0; p<ngpus; p++) {
      if (gpu->paths[GPU][p].type == PATH_NVB) {
        (*ranks)[nvbGpus++] = system->nodes[GPU].nodes[p].gpu.rank;
      }
    }
  }
  *nranks = nvbGpus;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetGpuMinPath(struct mcclTopoSystem* system, int type, int* min) {
  int minPath = PATH_SYS;
  for (int i=0; i<system->nodes[GPU].count; i++) {
    struct mcclTopoLinkList* paths = system->nodes[GPU].nodes[i].paths[type];
    if (paths == NULL) continue;
    for (int j=0; j<system->nodes[type].count; j++) {
      if (type == GPU && i == j) continue;
      minPath = std::min(minPath, paths[j].type);
    }
  }
  *min = minPath;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetGpuMaxPath(struct mcclTopoSystem* system, int type, int* max) {
  int maxPath = PATH_LOC;
  for (int i=0; i<system->nodes[GPU].count; i++) {
    struct mcclTopoLinkList* paths = system->nodes[GPU].nodes[i].paths[type];
    if (paths == NULL) continue;
    for (int j=0; j<system->nodes[type].count; j++) {
      if (type == GPU && i == j) continue;
      maxPath = std::max(maxPath, paths[j].type);
    }
  }
  *max = maxPath;
  return mcclSuccess;
}

mcclResult_t mcclTopoPathAllMTLink(struct mcclTopoSystem* system, int* allMtLink) {
  int maxPath;
  MCCLCHECK(mcclTopoGetGpuMaxPath(system, GPU, &maxPath));
  *allMtLink = maxPath >= PATH_PIX ? 0 : 1;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetMaxNetBw(struct mcclTopoSystem* system, float* maxBw) {
  *maxBw = 0.0;
  for (int i = 0; i < system->nodes[NET].count; i++) {
    float bw = system->nodes[NET].nodes[i].net.bw;
    if (bw > *maxBw) *maxBw = bw;
  }
  return mcclSuccess;
}

// Check whether we are in a split MTLink situation, with two MTLink domains, not
// connected through MTLink (e.g. QPI).
mcclResult_t mcclTopoSplitMtLink(struct mcclTopoSystem* system, int* splitMtLink) {
  mcclResult_t res = mcclSuccess;
  int mtlDomains = 0;
  int *mtlDomain = NULL, *mtlDomainCount = NULL;
  // Compute MTLink domains
  MCCLCHECKGOTO(mcclCalloc(&mtlDomain, system->nodes[GPU].count), res, exit);
  for (int g=0; g<system->nodes[GPU].count; g++) mtlDomain[g] = g;
  for (int g=0; g<system->nodes[GPU].count; g++) {
    struct mcclTopoNode* gpu = system->nodes[GPU].nodes+g;
    int domain = mtlDomain[g];
    for (int p=g+1; p<system->nodes[GPU].count; p++) {
      if (gpu->paths[GPU][p].type == PATH_MTL) {
        mtlDomain[p] = domain;
      }
    }
  }
  // Compute number of GPUs per MTLink domain.
  MCCLCHECKGOTO(mcclCalloc(&mtlDomainCount, system->nodes[GPU].count), res, exit);
  for (int g=0; g<system->nodes[GPU].count; g++) {
    mtlDomainCount[mtlDomain[g]]++;
  }
  // Count the number of MTLink domains
  for (int g=0; g<system->nodes[GPU].count; g++) {
    if (mtlDomainCount[g] > 1) mtlDomains++;
  }
  *splitMtLink = mtlDomains == 2 ? 1 : 0;

exit:
  if(mtlDomain) free(mtlDomain);
  if(mtlDomainCount) free(mtlDomainCount);
  return res;
}
