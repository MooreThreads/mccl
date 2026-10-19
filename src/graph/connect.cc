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
#include "device.h"
#include "graph.h"
#include "transport.h"
#include "trees.h"
#include "rings.h"
#include "topo.h"
#include "auto_tuning.h"

/******************************************************************/
/********************* Internode connection ***********************/
/******************************************************************/

mcclResult_t mcclTopoPreset(struct mcclComm* comm, struct mcclTopoGraph** graphs, struct mcclTopoRanks* topoRanks) {
  int rank = comm->rank;
  int localRanks = comm->topo->nodes[GPU].count;
  int nChannels = comm->nChannels;

  topoRanks->crossNicRing = graphs[MCCL_ALGO_RING]->crossNic;
  topoRanks->mtlsHeadNum = 0;
  for (int c=0; c<nChannels; c++) {
    struct mcclChannel* channel = comm->channels+c;
    channel->ring.prev = channel->ring.next = -1;
    channel->tree.up = -1;
    channel->collnetChain.up = -1;
    for (int i=0; i<MCCL_MAX_TREE_ARITY; i++) channel->tree.down[i] = -1;
    for (int i=0; i<MCCL_MAX_TREE_ARITY; i++) channel->collnetChain.down[i] = -1;
    channel->collnetDirect.out = -1;
    channel->collnetDirect.headRank = -1;
    channel->collnetDirect.nHeads = 0;
    channel->collnetDirect.shift = 0;
    for (int i=0; i<MCCL_MAX_DIRECT_ARITY+1; i++) channel->collnetDirect.heads[i] = -1;
    for (int i=0; i<MCCL_MAX_DIRECT_ARITY; i++) channel->collnetDirect.up[i] = -1;
    for (int i=0; i<MCCL_MAX_DIRECT_ARITY; i++) channel->collnetDirect.down[i] = -1;

    int* ringIntra = graphs[MCCL_ALGO_RING]->intra+c*localRanks;
    int* treeIntra = graphs[MCCL_ALGO_TREE]->intra+c*localRanks;
    int* collNetIntra = graphs[MCCL_ALGO_COLLNET_CHAIN]->intra+c*localRanks;

    for (int i=0; i<localRanks; i++) {
      if (ringIntra[i] == rank) {
        topoRanks->ringRecv[c] = ringIntra[0];
        topoRanks->ringSend[c] = ringIntra[localRanks-1];
        topoRanks->ringPrev[c] = (i == 0) ? -1 : ringIntra[i-1];
        topoRanks->ringNext[c] = (i == localRanks-1) ? -1 : ringIntra[i+1];
      }
      if (treeIntra[i] == rank) {
        int parentIndex = 0;
        int child0Index = graphs[MCCL_ALGO_TREE]->pattern == MCCL_TOPO_PATTERN_TREE ? 0 : 1;
        int child1Index = graphs[MCCL_ALGO_TREE]->pattern == MCCL_TOPO_PATTERN_SPLIT_TREE ? 1 : 0;

        topoRanks->treeToParent[c] = treeIntra[parentIndex];
        topoRanks->treeToChild0[c] = treeIntra[child0Index];
        topoRanks->treeToChild1[c] = treeIntra[child1Index];
        channel->tree.up         = i == 0 ? -1 : treeIntra[i-1];
        channel->tree.down[0]    = i == localRanks-1 ? -1 : treeIntra[i+1];
      }
      if (collNetIntra[i] == rank) {
        channel->collnetChain.up      = i == 0 ? comm->nRanks : collNetIntra[i-1];
        channel->collnetChain.down[0] = i == localRanks-1 ? -1 : collNetIntra[i+1];
      }
    }
  }
  // Duplicate channels trees
  struct mcclChannel* channel0 = comm->channels;
  struct mcclChannel* channel1 = channel0+nChannels;
  memcpy(channel1, channel0, nChannels*sizeof(struct mcclChannel));

  // Get mtls heads and the number of heads. Duplicate head is not allowed.
  for (int c = 0; c < graphs[MCCL_ALGO_MTLS]->nChannels; ++c) {
    bool addHead = true;
    int* mtlsIntra = graphs[MCCL_ALGO_MTLS]->intra + c * localRanks;

    for (int dup = 0; dup < topoRanks->mtlsHeadNum; dup++) {
      if (topoRanks->mtlsHeads[dup] == mtlsIntra[0]) {
        addHead = false;
        break;
      }
    }
    if (addHead) {
      topoRanks->mtlsHeads[topoRanks->mtlsHeadNum++] = mtlsIntra[0];
    }
  }
  memcpy(comm->mtlsHeads, topoRanks->mtlsHeads, sizeof(int) * topoRanks->mtlsHeadNum);

  return mcclSuccess;
}

static mcclResult_t connectRings(struct mcclComm* comm, int* ringRecv, int* ringSend, int* ringPrev, int* ringNext) {
  int nChannels = comm->nChannels;
  int nNodes = comm->nNodes;
  for (int c=0; c<nChannels; c++) {
    int* recv = ringRecv+c*comm->nNodes;
    int* send = ringSend+c*comm->nNodes;
    int* prev = ringPrev+c*comm->nRanks;
    int* next = ringNext+c*comm->nRanks;
    for (int n=0; n<nNodes; n++) {
      int recvRank = recv[n];
      int prevSendRank = send[(n-1+nNodes)%nNodes];
      prev[recvRank] = prevSendRank;
      int sendRank = send[n];
      int nextRecvRank = recv[(n+1)%nNodes];
      next[sendRank] = nextRecvRank;
    }
  }
  return mcclSuccess;
}

static mcclResult_t getIndexes(int* ranks, int* indexes, int nNodes) {
 for (int n=0; n<nNodes; n++) indexes[n] = ranks[n];
 return mcclSuccess;
}

static mcclResult_t setTreeUp(struct mcclTree* tree, int* indexes, int u) {
  if (u == -1) return mcclSuccess;
  tree->up = indexes[u];
  return mcclSuccess;
}

static mcclResult_t setTreeDown(struct mcclTree* tree, int* indexes, int d) {
  if (d == -1) return mcclSuccess;
  int x = 0;
  while (x < MCCL_MAX_TREE_ARITY && tree->down[x] >= 0) x++;
  if (x == MCCL_MAX_TREE_ARITY) {
    WARN("Internal error : tree already has %d children (%d %d %d)", x, tree->down[0], tree->down[1], tree->down[2]);
    return mcclInternalError;
  }
  tree->down[x] = indexes[d];
  return mcclSuccess;
}

static mcclResult_t connectTrees(struct mcclComm* comm, int* treeToParent, int* treeToChild0, int* treeToChild1, int* treePatterns) {
  const int nChannels = comm->nChannels, nNodes = comm->nNodes, node = comm->node;

  // Compute tree depth. Not an exact value but a good approximation in most
  // cases
  int depth = comm->nRanks/nNodes - 1 + log2i(nNodes);

  int t0u, t0d0, t0d1, t0ChildType, t1u, t1d0, t1d1, t1ChildType;
  int* ttp, *ttc0, *ttc1;
  MCCLCHECK(mcclGetDtree(nNodes, node, &t0u, &t0d0, &t0d1, &t0ChildType, &t1u, &t1d0, &t1d1, &t1ChildType));
  for (int c=0; c<nChannels; c++) {
     struct mcclChannel* channel0 = comm->channels+c;
     struct mcclChannel* channel1 = channel0+nChannels;
     ttp = treeToParent+c*comm->nNodes;
     ttc0 = treeToChild0+c*comm->nNodes;
     ttc1 = treeToChild1+c*comm->nNodes;
     if (comm->rank == ttp[node]) {
       MCCLCHECK(setTreeUp(&channel0->tree, t0ChildType == 0 ? ttc0 : ttc1, t0u));
       MCCLCHECK(setTreeUp(&channel1->tree, t1ChildType == 0 ? ttc0 : ttc1, t1u));
     }
     if (comm->rank == ttc0[node]) {
       MCCLCHECK(setTreeDown(&channel0->tree, ttp, t0d0));
       MCCLCHECK(setTreeDown(&channel1->tree, ttp, t1d0));
     }
     if (comm->rank == ttc1[node]) {
       MCCLCHECK(setTreeDown(&channel0->tree, ttp, t0d1));
       MCCLCHECK(setTreeDown(&channel1->tree, ttp, t1d1));
     }
     if (comm->rank == ttp[node] ||
         comm->rank == ttc0[node] ||
         comm->rank == ttc1[node]) {
       INFO(MCCL_GRAPH, "Tree %d : %d -> %d -> %d/%d/%d", c,           channel0->tree.up, comm->rank, channel0->tree.down[0], channel0->tree.down[1], channel0->tree.down[2]);
       INFO(MCCL_GRAPH, "Tree %d : %d -> %d -> %d/%d/%d", c+nChannels, channel1->tree.up, comm->rank, channel1->tree.down[0], channel1->tree.down[1], channel1->tree.down[2]);
     }
     channel0->tree.depth = channel1->tree.depth = depth;
  }
  return mcclSuccess;
}

static mcclResult_t connectCollNet(struct mcclComm* comm, struct mcclTopoGraph* collNetGraph) {
  int rank = comm->rank;
  int localRanks = comm->localRanks;
  int nHeads = 0;
  int *heads;
  MCCLCHECK(mcclCalloc(&heads, localRanks));
  // Find all head ranks
  // Head index is always 0
  for (int c=0; c<collNetGraph->nChannels; c++) {
    int* collNetIntra = collNetGraph->intra+c*localRanks;
    int head = collNetIntra[0];
    for (int h=0; h<nHeads; h++) if (heads[h] == head) head = -1;
    if (head != -1) heads[nHeads++] = collNetIntra[0];
  }
  // For all channels
  for (int c=0; c<comm->nChannels; c++) {
    struct mcclChannel* channel = comm->channels+c;
    char line[1024];
    sprintf(line, "CollNetDirect channel %d rank %d ", c, rank);
    int nDown = 0;
    for (int i=0; i<nHeads; i++) {
      if (rank == heads[i]) { // is head
        channel->collnetDirect.headRank = i; // Mark the index for deciding offset in the MUSA kernel
        channel->collnetDirect.out = comm->nRanks; // Set root of collnetDirect to id nranks
        int* collNetIntra = collNetGraph->intra+i*localRanks;
        sprintf(line+strlen(line), "down ");
        for (int r=0; r<localRanks; r++) {
          if (collNetIntra[r] == rank) continue;
          channel->collnetDirect.down[nDown++] = collNetIntra[r];  // connect to all peers
          sprintf(line+strlen(line), " %d ", collNetIntra[r]);
        }
        sprintf(line+strlen(line), "nDown %d ", nDown);
        break;
      }
    }
    // Connect to all heads
    int nUp = 0;
    sprintf(line+strlen(line), "up ");
    for (int h=0; h<nHeads; h++) {
      if (rank == heads[h]) continue;
      channel->collnetDirect.up[nUp++] = heads[h];
      sprintf(line+strlen(line), " %d ", heads[h]);
    }
    sprintf(line+strlen(line), "heads ");
    { // heads[] is the list of heads ordered in head order startubg with self
      int h0 = (channel->collnetDirect.headRank == -1) ? 0 : channel->collnetDirect.headRank;
      for (int h1=0; h1 < nHeads; h1++) {
        int h = (h0+h1)%nHeads;
        channel->collnetDirect.heads[h1] = heads[h];
        sprintf(line+strlen(line), " %d ", heads[h]);
      }
    }
    channel->collnetDirect.nHeads = nHeads;
    // nHeads should always be greater than 0.
    // coverity[divide_by_zero]
    channel->collnetDirect.shift = (rank%localRanks)%nHeads; // Shift by intraRank so that leaves don't send to same head simultaneously
    channel->collnetDirect.depth = (nUp == 0 && nDown == 0) ? 1 : 2;
    sprintf(line+strlen(line), "nUp %d nHeads %d ", nUp, nHeads);
    sprintf(line+strlen(line), "headRank %d out %d shift %d", channel->collnetDirect.headRank, channel->collnetDirect.out, channel->collnetDirect.shift);
    INFO(MCCL_GRAPH, "%s", line);
  }
  free(heads);
  return mcclSuccess;
}

static mcclResult_t connectMtls(struct mcclComm* comm, int* mtlsHeads, int nHeads) {
  int headRank = -1;
  if (nHeads == 0) {
    comm->mtlsChannels = 0;
    return mcclSuccess;
  }

  for (int h = 0; h < nHeads; h++) {
    if (mtlsHeads[h * comm->nNodes + comm->node] == comm->rank) headRank = h;
  }

  for (int c=0; c<comm->mtlsChannels; c++) {
    struct mcclChannel* channel = comm->channels+c;
    channel->mtls.nHeads = nHeads;
    for (int h=0; h<nHeads; h++) channel->mtls.up[h] = comm->nRanks+1+h;
    for (int h=nHeads; h<MCCL_MAX_MTLS_ARITY; h++) channel->mtls.up[h] = -1;
    channel->mtls.down = comm->nRanks+1+headRank;
    channel->mtls.out = -1;       // MTLS+SHARP not yet implemented.
    channel->mtls.headRank = headRank;
    channel->mtls.treeUp = channel->mtls.treeDown[0] = channel->mtls.treeDown[1] = channel->mtls.treeDown[2] = -1;
    if (comm->config.collnetEnable && channel->mtls.headRank != -1) channel->mtls.out = comm->nRanks;
  }
  if (comm->nNodes == 1) return mcclSuccess;

  // Connect Trees
  int tree0Parent, tree0Child0, tree0Child1, tree1Parent, tree1Child0, tree1Child1;
  int pc0, pc1; // ignored
  MCCLCHECK(mcclGetDtree(comm->nNodes, comm->node,
        &tree0Parent, &tree0Child0, &tree0Child1, &pc0,
        &tree1Parent, &tree1Child0, &tree1Child1, &pc1));

  int* heads = NULL;
  int treeUp[2] = { -1, -1 };
  int treeDown0[2] = { -1, -1 };
  int treeDown1[2] = { -1, -1 };

  if (comm->node == 0) {
    for (int h=0; h<nHeads; h++) {
      char line[1024];
      sprintf(line, "MTLS Head %2d:", h);
      heads = mtlsHeads+h*comm->nNodes;
      for (int n=0; n<comm->nNodes && n<20; n++) {
        sprintf(line+strlen(line), " %2d", heads[n]);
      }
      INFO(MCCL_INIT, "%s", line);
    }
  }

  // Find the heads where I'm the head rank and retain tree up/down
  for (int h=0; h<nHeads; h++) {
    heads = mtlsHeads+h*comm->nNodes;
    if (heads[comm->node] == comm->rank) {
      treeUp[0] = tree0Parent == -1 ? -1: heads[tree0Parent];
      treeDown0[0] = tree0Child0 == -1 ? -1 : heads[tree0Child0];
      treeDown1[0] = tree0Child1 == -1 ? -1 : heads[tree0Child1];
      treeUp[1] = tree1Parent == -1 ? -1 : heads[tree1Parent];
      treeDown0[1] = tree1Child0 == -1 ? -1 : heads[tree1Child0];
      treeDown1[1] = tree1Child1 == -1 ? -1 : heads[tree1Child1];
      break;
    }
  }
  // Set prev/next in all channels (MTLS compute channels work
  // orthogonally to MTLS search channels).
  for (int c=0; c<comm->mtlsChannels; c++) {
    struct mcclChannel* channel = comm->channels+c;
    channel->mtls.treeUp = treeUp[c%2];
    channel->mtls.treeDown[0] = channel->mtls.down;
    int ix = 1;
    if (treeDown0[c%2] != -1) channel->mtls.treeDown[ix++] = treeDown0[c%2];
    if (treeDown1[c%2] != -1) channel->mtls.treeDown[ix] = treeDown1[c%2];
  }

  struct mcclMtls* mtls0 = &comm->channels[0].mtls;
  struct mcclMtls* mtls1 = &comm->channels[1].mtls;
  INFO(MCCL_GRAPH, "MTLS Trees : %d/%d/%d->%d->%d %d/%d/%d->%d->%d",
      mtls0->treeDown[0], mtls0->treeDown[1], mtls0->treeDown[2], comm->rank, mtls0->treeUp,
      mtls1->treeDown[0], mtls1->treeDown[1], mtls1->treeDown[2], comm->rank, mtls1->treeUp);
  return mcclSuccess;
}

// Legacy naming
MCCL_PARAM(MinNrings, "MIN_NRINGS", -2);
MCCL_PARAM(MaxNrings, "MAX_NRINGS", -2);
// New naming
MCCL_PARAM(MinNchannels, "MIN_NCHANNELS", -2);
MCCL_PARAM(MaxNchannels, "MAX_NCHANNELS", -2);

int mcclMinNchannels() {
  int minNchannels = 0;
  if (mcclParamMinNrings() != -2) minNchannels = mcclParamMinNrings();
  if (mcclParamMinNchannels() != -2) minNchannels = mcclParamMinNchannels();
  if (minNchannels > MAXCHANNELS) {
    INFO(MCCL_GRAPH|MCCL_ENV, "User asked for a minimum of %d channels, limiting to %d", minNchannels, MAXCHANNELS);
    minNchannels = MAXCHANNELS;
  }
  if (minNchannels < 0) minNchannels = 0;
  return minNchannels;
}

extern int64_t mcclParamWorkArgsBytes();

int mcclMaxNchannels() {
  int maxNchannels = MAXCHANNELS;
  if (mcclParamMaxNrings() != -2) maxNchannels = mcclParamMaxNrings();
  if (mcclParamMaxNchannels() != -2) maxNchannels = mcclParamMaxNchannels();
  maxNchannels = std::min(maxNchannels, mcclDevMaxChannelsForArgsBytes(mcclParamWorkArgsBytes()));
  if (maxNchannels > MAXCHANNELS) maxNchannels = MAXCHANNELS;
  if (maxNchannels < 1) {
    INFO(MCCL_GRAPH|MCCL_ENV, "User asked for a maximum of %d channels, setting it to 1", maxNchannels);
    maxNchannels = 1;
  }
  return maxNchannels;
}

static int copyChannels(struct mcclComm* comm, int start, int end, int* ringPrev, int* ringNext) {
  int nranks = comm->nRanks;
  int c;
  for (c=start; c<end; c++) {
    memcpy(ringPrev+c*nranks, ringPrev+(c-start)*nranks, nranks*sizeof(int));
    memcpy(ringNext+c*nranks, ringNext+(c-start)*nranks, nranks*sizeof(int));
    memcpy(comm->channels+c, comm->channels+c-start, sizeof(struct mcclChannel));
  }
  return c;
}

void exchangeValues(int* v0, int* v1) {
  int tmp = *v1;
  *v1 = *v0;
  *v0 = tmp;
}

MCCL_PARAM(UnpackDoubleNChannels, "UNPACK_DOUBLE_NCHANNELS", 1);

mcclResult_t mcclTopoPostset(struct mcclComm* comm, int* firstRanks, int* treePatterns, struct mcclTopoRanks** allTopoRanks, int* rings, struct mcclTopoGraph** graphs, struct mcclComm* parent) {
  // Gather data from all ranks
  mcclResult_t ret = mcclSuccess;
  int *ringRecv = NULL, *ringSend = NULL, *ringPrev = NULL, *ringNext = NULL, *treeToParent = NULL, *treeToChild0 = NULL, *treeToChild1 = NULL, *mtlsHeads = NULL;
  int nranks = comm->nRanks;
  int nNodes = comm->nNodes;
  int nChannels = comm->nChannels;
  int minHeadNum = INT_MAX;
  int shared = parent && parent->mtlsSupport  && parent->shareResources;
  MCCLCHECK(mcclCalloc(&ringRecv, nNodes*MAXCHANNELS));
  MCCLCHECKGOTO(mcclCalloc(&ringSend, nNodes*MAXCHANNELS), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&ringPrev, nranks*MAXCHANNELS), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&ringNext, nranks*MAXCHANNELS), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&treeToParent, nNodes*MAXCHANNELS), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&treeToChild0, nNodes*MAXCHANNELS), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&treeToChild1, nNodes*MAXCHANNELS), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&mtlsHeads, nNodes*MAXCHANNELS), ret, fail);

  // Alternate rings to avoid crossing rails.
  // CrossNic values could be not the same on all nodes as it depends on the number of net devs and the MTLink bandwidth.
  // Therefore, it's only done if the rank obtained a solution with crossNic=2.
  for (int r = 0; r < comm->nRanks; r++) {
    if (allTopoRanks[r]->crossNicRing == 2 && (nChannels % 2) == 0 && (comm->rankToNode[r] % 2) == 1) {
      // Exchange rings
      for (int c=0; c<nChannels; c+=2) {
        exchangeValues(allTopoRanks[r]->ringRecv+c, allTopoRanks[r]->ringRecv+(c^1));
        exchangeValues(allTopoRanks[r]->ringSend+c, allTopoRanks[r]->ringSend+(c^1));
        exchangeValues(allTopoRanks[r]->ringPrev+c, allTopoRanks[r]->ringPrev+(c^1));
        exchangeValues(allTopoRanks[r]->ringNext+c, allTopoRanks[r]->ringNext+(c^1));
      }
    }
  }

  for (int c=0; c<nChannels;c++) {
    for (int n=0; n<nNodes; n++) {
      int r = firstRanks[n];
      ringRecv[c*nNodes+n] = allTopoRanks[r]->ringRecv[c];
      ringSend[c*nNodes+n] = allTopoRanks[r]->ringSend[c];
      treeToParent[c*nNodes+n] = allTopoRanks[r]->treeToParent[c];
      treeToChild0[c*nNodes+n] = allTopoRanks[r]->treeToChild0[c];
      treeToChild1[c*nNodes+n] = allTopoRanks[r]->treeToChild1[c];
    }
    for (int r=0; r<nranks; r++) {
      ringPrev[c*nranks+r] = allTopoRanks[r]->ringPrev[c];
      ringNext[c*nranks+r] = allTopoRanks[r]->ringNext[c];
    }
  }

  for (int n = 0; n < nNodes; n++) {
    int r = firstRanks[n];
    if (minHeadNum > allTopoRanks[r]->mtlsHeadNum)
      minHeadNum = allTopoRanks[r]->mtlsHeadNum;
  }

  for (int c = 0; c < minHeadNum; c++) {
    for (int n = 0; n < nNodes; n++) {
      int r = firstRanks[n];
      mtlsHeads[c * nNodes + n] = allTopoRanks[r]->mtlsHeads[c];
    }
  }

  // Connect rings and trees. This should also duplicate the channels.
  MCCLCHECKGOTO(connectRings(comm, ringRecv, ringSend, ringPrev, ringNext), ret, fail);
  MCCLCHECKGOTO(connectTrees(comm, treeToParent, treeToChild0, treeToChild1, treePatterns), ret, fail);

  // Duplicate ringPrev/ringNext for mcclBuildRing
  memcpy(ringPrev+nChannels*nranks, ringPrev, nChannels*nranks*sizeof(int));
  memcpy(ringNext+nChannels*nranks, ringNext, nChannels*nranks*sizeof(int));

  // Set ring prev/next for my rank
  for (int c=0; c<nChannels; c++) {
    struct mcclChannel* channel0 = comm->channels+c;
    struct mcclChannel* channel1 = channel0+nChannels;
    channel0->ring.prev = channel1->ring.prev = ringPrev[c*nranks+comm->rank];
    channel0->ring.next = channel1->ring.next = ringNext[c*nranks+comm->rank];
  }

  // Duplication should be complete now
  nChannels = comm->nChannels = std::min(MAXCHANNELS,nChannels*2);

  // Setup CollNet
  if (comm->config.collnetEnable) {
    struct mcclTopoGraph* collNetChainGraph = graphs[MCCL_ALGO_COLLNET_CHAIN];
    // Add more channels to saturate intra-node bandwidth, except the 1 PPN case
    if (collNetChainGraph->bwIntra > collNetChainGraph->bwInter && comm->nRanks > comm->nNodes) {
      int collNetNchannels = std::min(MAXCHANNELS, nChannels+nChannels/2);
      nChannels = comm->nChannels = copyChannels(comm, nChannels, collNetNchannels, ringPrev, ringNext);
    }

    for (int c = 0; c < comm->nChannels; c++) {
      comm->channels[c].collnetChain.depth = comm->nRanks/comm->nNodes;
    }

    if (comm->maxLocalRanks <= MCCL_MAX_DIRECT_ARITY+1) {
      MCCLCHECKGOTO(connectCollNet(comm, graphs[MCCL_ALGO_COLLNET_DIRECT]), ret, fail);
    }
  }

  // Use 4 compute channels per search channel to reach peak BW on <8 PPN
  if (comm->minCompCap >= 90 && comm->nNodes > 1 && graphs[MCCL_ALGO_RING]->bwIntra > 45.0 && nChannels < 16) {
     nChannels = comm->nChannels = copyChannels(comm, nChannels, 2*nChannels, ringPrev, ringNext);
  }

  // Double the number of channels when using unpack networking (greater than 1 node)
  // We won't automatically double past 16 channels, users can specify 32 if they want
  if (comm->netDeviceType == MCCL_NET_DEVICE_UNPACK && comm->nNodes > 1 && nChannels < 16 && mcclParamUnpackDoubleNChannels()) {
     nChannels = comm->nChannels = copyChannels(comm, nChannels, 2*nChannels, ringPrev, ringNext);
  }

  // Honor MCCL_MIN_NRINGS/MCCL_MAX_NRINGS.
  // We permit combining max, then min, to only use the first channels, then duplicate them.
  if (comm->sharedRes->owner != comm) {
    /* child comm #channels cannot exceed top parent #channels. */
    nChannels = comm->nChannels = std::min(std::min(std::min(mcclMaxNchannels(), nChannels), comm->config.maxCTAs), comm->sharedRes->tpNChannels);
    nChannels = comm->nChannels = copyChannels(comm, nChannels, std::min(std::max(mcclMinNchannels(), comm->config.minCTAs), comm->sharedRes->tpNChannels), ringPrev, ringNext);
  } else {
    nChannels = comm->nChannels = std::min(std::min(mcclMaxNchannels(), nChannels), comm->config.maxCTAs);
    nChannels = comm->nChannels = copyChannels(comm, nChannels, std::max(mcclMinNchannels(), comm->config.minCTAs), ringPrev, ringNext);
  }

  comm->collChannels = comm->nChannels;
  if (comm->autoCollChannelTarget > 0) {
    int limit = std::min(mcclMaxNchannels(), comm->config.maxCTAs);
    limit = std::min(limit, mcclDevMaxChannelsForArgsBytes(comm->workArgsBytes));
    if (comm->sharedRes->owner != comm) limit = std::min(limit, comm->sharedRes->tpNChannels);
    int pool = mcclTuning::collectiveChannelPool(nChannels, comm->autoCollChannelTarget, limit);
    nChannels = comm->nChannels = copyChannels(comm, std::min(nChannels, pool), pool, ringPrev, ringNext);
    comm->collChannels = std::min(comm->collChannels, nChannels);
    INFO(MCCL_INIT, "Collective channel policy: baseline=%d pool=%d target=%d limit=%d",
         comm->collChannels, nChannels, comm->autoCollChannelTarget, limit);
  }
#if MUSART_VERSION >= 40310
  // Support maximal channel usage for aggregation
  if (shared && comm->mtlsChannels > parent->mtlsResources->nChannels) {
    comm->mtlsChannels = parent->mtlsResources->nChannels;
  }
  MCCLCHECKGOTO(connectMtls(comm, mtlsHeads, minHeadNum), ret, fail);
#endif
  if (shared && comm->nChannels > parent->sharedRes->tpNChannels) {
    nChannels = comm->nChannels = parent->sharedRes->tpNChannels;
    comm->collChannels = std::min(comm->collChannels, comm->nChannels);
  }

  // Create rings array and check all is fine
  MCCLCHECKGOTO(mcclBuildRings(nChannels, rings, comm->rank, comm->nRanks, ringPrev, ringNext), ret, fail);

exit:
  if (ringRecv) free(ringRecv);
  if (ringSend) free(ringSend);
  if (ringPrev) free(ringPrev);
  if (ringNext) free(ringNext);
  if (treeToParent) free(treeToParent);
  if (treeToChild0) free(treeToChild0);
  if (treeToChild1) free(treeToChild1);
  if (mtlsHeads) free(mtlsHeads);
  return ret;
fail:
  goto exit;
}
