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

#include "core.h"
#include "device.h"
#include "comm.h"
#include "topo.h"
#include "mccl_tuner.h"
#include <cstring>
#include <strings.h>

MCCL_PARAM(Nthreads, "NTHREADS", -2);
MCCL_PARAM(Ll128Nthreads, "LL128_NTHREADS", -2);

static int getNthreads(const char* name, int env, int min, int max, int def) {
  int nt = env;
  if (nt > 0) {
    if (nt % WARP_SIZE != 0) {
      INFO(MCCL_GRAPH|MCCL_ENV, "Invalid %s %d (must be a multiple of %d)", name, nt, WARP_SIZE);
      nt = max;
    } else if (nt > max) {
      INFO(MCCL_GRAPH|MCCL_ENV, "Invalid %s %d (maximum %d).", name, nt, max);
      nt = max;
    } else if (nt < min) {
      INFO(MCCL_GRAPH|MCCL_ENV, "Invalid %s %d (minimum %d).", name, nt, min);
      nt = min;
     }
  } else {
    nt = def;
  }
  return nt;
}

// Parse a map of prefixes to a list of elements. The first prefix is
// optional and, if not present, the list of elements will be applied
// to all prefixes. Only the first list of elements can lack a
// prefix. Prefixes (if present) are followed by a colon. Lists of
// elements are comma delimited. Mappings of prefix to the lists of
// elements are semi-colon delimited.
//
// For example:
//
//     MCCL_ALGO="ring,collnetdirect;allreduce:tree,collnetdirect;broadcast:ring"
// Enable ring and collnetdirect for all functions, then select tree
// and collnetdirect for allreduce and ring for broadcast.
//
//     MCCL_PROTO="LL,Simple;allreduce:^LL"
// Enable LL and Simple for all functions, but everything except LL
// for allreduce.
//
//     MCCL_PROTO="^LL128;allreduce:LL128"
// Enable everything but LL128, but only LL128 for allreduce.
mcclResult_t parseList(const char* str, const char* prefixElems[], int nprefixes, const char* elems[], int nelems, int* list) {
  mcclResult_t ret = mcclSuccess;
  char* fullStr = strdup(str);
  char* tmpFullStr;
  char* fullToken = strtok_r(fullStr, ";", &tmpFullStr);
  char* subToken = nullptr;
  char* tokStr = nullptr;
  while (fullToken) {
    subToken = strdup(fullToken);
    char* tmpSubStr;
    char* prefix = strtok_r(subToken, ":", &tmpSubStr);
    char* elemList = strtok_r(NULL, ":", &tmpSubStr);
    if (elemList == NULL) {
      if (fullToken != fullStr) {
        // It makes no sense for any entry other than the first to not have a prefix,
        // because then all the prefixes before the prefix-less entry would be
        // overwritten.
        WARN("All entries except the first must have a prefix: \"%s\"", str);
        ret = mcclInvalidUsage;
        goto fail;
      }
      elemList = prefix;
      prefix = NULL;
    }

    int unset, set;
    if (elemList[0] == '^') {
      unset = 1; set = 0; elemList++;
    } else {
      unset = 0; set = 1;
    }

    bool foundPrefix = false;
    for (int p=0; p<nprefixes; p++) {
      if (prefix && strcasecmp(prefix, prefixElems[p]) != 0) continue;
      foundPrefix = true;
      for (int e=0; e<nelems; e++) list[p*nelems+e] = unset;

      tokStr = strdup(elemList);
      char* tmpStr;
      char* elem = strtok_r(tokStr, ",", &tmpStr);
      while (elem) {
        int e;
        for (e=0; e<nelems; e++) {
          if (strcasecmp(elem, elems[e]) == 0) {
            list[p*nelems+e] = set;
            break;
          }
        }
        if (e==nelems) {
          WARN("Unrecognized element token \"%s\" when parsing \"%s\"", elem, str);
          ret = mcclInvalidUsage;
          goto fail;
        }
        elem = strtok_r(NULL, ",", &tmpStr);
      }
      free(tokStr);
      tokStr = nullptr;
    }
    if (!foundPrefix) {
      WARN("Unrecognized prefix token \"%s\" when parsing \"%s\"", prefix, str);
      ret = mcclInvalidUsage;
      goto fail;
    }
    free(subToken);
    subToken = nullptr;

    fullToken = strtok_r(NULL, ";", &tmpFullStr);
  }

exit:
  free(tokStr);
  free(subToken);
  free(fullStr);
  return ret;
fail:
  goto exit;
}

// MTLS efficiency factor.
static const float mtlsEfficiency[MCCL_NUM_COMPCAPS] = {
  0.0f, // Volta
  0.0f, // Ampere
  0.85f, // Hopper
  0.74f, // Blackwell
};

// Default tuner constants
static const mcclTunerConstants_t mcclTunerConstantsDefaults = {
  .baseLatencies = {
    {  6.8, 14.0,  8.4 }, {  6.6, 14.0,  8.4 },  // Tree, Ring
    {    0,    0,    0 }, {    0,    0,    0 },  // Collnet Direct, Chain
    {    0,    0,    0 }, {    0,    0,    0 },  // MTLS, MTLS Tree
    {  8.0,  8.0,  8.0 }                         // PAT
    },
  .hwLatencies = {
  /* MTLINK */
  { { .6, 1.25, 4.0 }, { .6, 1.9, 3.4 }, /* Tree (LL/LL128/Simple), Ring (LL/LL128/Simple)*/
    {  0,    0, 3.7 }, {  0,   0,  2.8 }, /* CollNetDirect (LL/LL128/Simple), CollNetChain (LL/LL128/Simple)*/
    {  0,    0,  25 }, {  0,   0,  25 }, /* MTLS (LL/LL128/Simple), MTLSTree (LL/LL128/Simple)*/
    {  0,    0, 4.0 } /* PAT (LL/LL128/Simple)*/
    },
  /* PCI */
  { { 1.0, 1.9, 4.0 }, { 1.0, 2.5, 5.7 }, /* Tree (LL/LL128/Simple), Ring (LL/LL128/Simple)*/
    {  0,    0, 3.7 }, {  0,   0,  2.8 }, /* CollNetDirect (LL/LL128/Simple), CollNetChain (LL/LL128/Simple)*/
    {  0,    0,   0 }, {  0,   0,    0 }, /* MTLS (LL/LL128/Simple), MTLSTree (LL/LL128/Simple)*/
    {  0,    0, 4.0 } /* PAT (LL/LL128/Simple)*/
    },
  /* NET */
  { { 5.0, 8.5, 14 }, { 2.7, 4.0, 14.0 }, /* Tree (LL/LL128/Simple), Ring (LL/LL128/Simple)*/
    {   0,   0, 31 }, {   0,   0,   30 }, /* CollNetDirect (LL/LL128/Simple), CollNetChain (LL/LL128/Simple)*/
    {   0,   0, 18 }, {   0,   0,   20.9 }, /* MTLS (LL/LL128/Simple), MTLSTree (LL/LL128/Simple)*/
    {   0,   0, 14 } /* PAT (LL/LL128/Simple)*/
    },
  },
  .llMaxBws = {
     {39.0, 39.0, 20.4}, /* Volta-N1/Intel-N2/Intel-N4) */
     {87.7, 22.5 /*avg of ring & tree*/, 19.0}, /* Ampere-N1/AMD-N2/AMD-N4) */
     {141.0, 45.0 /*avg of ring & tree*/, 35.0}, /* Hopper-N1/AMD-N2/AMD-N4) */
     {2*141.0, 2*45.0 /*avg of ring & tree*/, 2*35.0}, /* Blackwell-N1/AMD-N2/AMD-N4) */
  },
  .perChMaxRingLL128Bws = {
    {20.0, 20.0, 20.0}, /* Volta (N1/N2/N4) */
    {20.0, 20.0, 20.0}, /* Ampere (N1/N2/N4) */
    {36.7, 36.7, 36.7}, /* Hopper (N1/N2/N4) */
    {2*36.7, 34.6, 2*36.7}, /* Blackwell (N1/N2/N4) */
  },
  .perChMaxTreeLL128Bws = {
    {20.0, 20.0, 20.0}, /* Volta (N1/N2/N4) */
    {20.0, 20.0, 20.0}, /* Ampere (N1/N2/N4) */
    {36.7, 36.7, 29.0}, /* Hopper (N1/N2/N4) */
    {55.6, 31.67, 20.0}, /* Blackwell (N1/N2/N4) */
  },
  .perChMaxTreeBws = {
    {26.5, 18.5, 10.0}, /* Volta (N1/N2/N4) */
    {24.0, 23.6, 17.8}, /* Ampere (N1/N2/N4) */
    {38.7, 41.4, 36.0}, /* Hopper (N1/N2/N4) */
    {70.0, 42.8, 24.0}, /* Blackwell (N1/N2/N4) */
  },
  .perChMaxMTLSTreeBws = {
    {26.5, 18.5, 10.0}, /* Volta (N1/N2/N4) */
    {24.0, 23.6, 17.8}, /* Ampere (N1/N2/N4) */
    {0.0, 57.7, 45.5}, /* Hopper (N1/N2/N4) */
    {0.0, 96.0, 43.8} /* Blackwell (N1/N2/N4) */
  }
};

MCCL_PARAM(PatEnable, "PAT_ENABLE", 2);
static int mcclPatEnable(struct mcclComm* comm) {
  int patEnable = mcclParamPatEnable();
  if (comm->minCompCap < 60) return 0; // Need SM60 or higher for MUSA atomics
  if (patEnable != 2) return patEnable;
  if (comm->nNodes != comm->nRanks) return 0; // PAT only supports 1 GPU per node
  if (comm->netDeviceType != MCCL_NET_DEVICE_HOST) return 0;   // PAT doesn't support net device offload
  return 1;
}

// Network post overhead in ns (1000 = 1 us)
MCCL_PARAM(NetOverhead, "NET_OVERHEAD", -2);

static float getNetOverhead(struct mcclComm* comm) {
  if (mcclParamNetOverhead() != -2) return mcclParamNetOverhead() * .001;
  if (comm->cpuArch == MCCL_TOPO_CPU_ARCH_X86 && comm->cpuVendor == MCCL_TOPO_CPU_VENDOR_INTEL) return 1.0;
  if (comm->cpuArch == MCCL_TOPO_CPU_ARCH_X86 && comm->cpuVendor == MCCL_TOPO_CPU_VENDOR_AMD) return 2.0;
  return 1.0;
}

MCCL_PARAM(Ll128C2c, "LL128_C2C", 1);

// Helper function to remove "LL128" and surrounding commas from protoStr (case-insensitive)
static void removeElementFromStr(char* str, const char* elementStr) {
  char* pos = strcasestr(str, elementStr);
  if (pos == nullptr) return;

  size_t matchLen = strlen(elementStr);
  char* start = pos;
  char* end = pos + matchLen;

  // Remove leading comma if present
  if (start > str && *(start - 1) == ',') {
    start--;
  }
  // Remove trailing comma if present
  if (*end == ',') {
    end++;
  }

  // Shift remaining content
  memmove(start, end, strlen(end) + 1);

  // Remove trailing comma at the end if present (e.g., "LL,LL128," -> "LL,")
  size_t len = strlen(str);
  if (len > 0 && str[len - 1] == ',') {
    str[len - 1] = '\0';
  }
  // Remove leading comma if it's the first character (e.g., "LL128,LL" -> "LL")
  if (str[0] == ',') {
    memmove(str, str + 1, strlen(str));
  }
}

mcclResult_t mcclTopoInitTunerConstants(struct mcclComm* comm) {

  comm->tunerConstants = mcclTunerConstantsDefaults;

  return mcclSuccess;
}

mcclResult_t mcclTopoTuneModel(struct mcclComm* comm, int minCompCap, int maxCompCap, struct mcclTopoGraph** graphs) {
  int simpleDefaultThreads = (graphs[MCCL_ALGO_RING]->bwIntra*graphs[MCCL_ALGO_RING]->nChannels <= PCI_BW) ? 256 : MCCL_SIMPLE_MAX_NTHREADS;
  comm->maxThreads[MCCL_ALGO_RING][MCCL_PROTO_SIMPLE] =
    getNthreads("MCCL_NTHREADS", mcclParamNthreads(), 2*WARP_SIZE, MCCL_SIMPLE_MAX_NTHREADS, simpleDefaultThreads);
  comm->maxThreads[MCCL_ALGO_TREE][MCCL_PROTO_SIMPLE] =
    getNthreads("MCCL_NTHREADS", mcclParamNthreads(), 2*WARP_SIZE, MCCL_SIMPLE_MAX_NTHREADS, MCCL_SIMPLE_MAX_NTHREADS);
  comm->maxThreads[MCCL_ALGO_COLLNET_DIRECT][MCCL_PROTO_SIMPLE] =
    comm->maxThreads[MCCL_ALGO_COLLNET_CHAIN][MCCL_PROTO_SIMPLE] =
    comm->maxThreads[MCCL_ALGO_MTLS][MCCL_PROTO_SIMPLE] =
    comm->maxThreads[MCCL_ALGO_MTLS_TREE][MCCL_PROTO_SIMPLE] = MCCL_MAX_NTHREADS;
  comm->maxThreads[MCCL_ALGO_RING][MCCL_PROTO_LL] = comm->maxThreads[MCCL_ALGO_TREE][MCCL_PROTO_LL] =
    getNthreads("MCCL_NTHREADS", mcclParamNthreads(), 2*WARP_SIZE, MCCL_LL_MAX_NTHREADS, MCCL_LL_MAX_NTHREADS);
  comm->maxThreads[MCCL_ALGO_RING][MCCL_PROTO_LL128] = comm->maxThreads[MCCL_ALGO_TREE][MCCL_PROTO_LL128] =
    getNthreads("MCCL_LL128_NTHREADS", mcclParamLl128Nthreads(), MCCL_LL128_MAX_NTHREADS/4, MCCL_LL128_MAX_NTHREADS, MCCL_LL128_MAX_NTHREADS);

  int nNodes = comm->nNodes;
  int nRanks = comm->nRanks;
  if (nRanks <= 1) return mcclSuccess;

  int compCapIndex = minCompCap >= 100 ? MCCL_BLACKWELL_COMPCAP_IDX : (minCompCap >= 90 ? MCCL_HOPPER_COMPCAP_IDX : minCompCap >= 80 ? MCCL_AMPERE_COMPCAP_IDX : MCCL_VOLTA_COMPCAP_IDX);
  int index2 = nNodes <= 2 ? nNodes-1 : 2;
  // LL: for single node, we look at GPU type; for multi-node, we look at CPU type
  int index1 = nNodes == 1 ? compCapIndex :
               (comm->cpuVendor == MCCL_TOPO_CPU_VENDOR_AMD || comm->cpuVendor == MCCL_TOPO_CPU_VENDOR_MIXED) ? 1 : 0;
  double llMaxBw = comm->tunerConstants.llMaxBws[index1][index2];
  double perChMaxTreeBw = comm->tunerConstants.perChMaxTreeBws[compCapIndex][index2];
  double perChMaxRingLL128Bw = comm->tunerConstants.perChMaxRingLL128Bws[compCapIndex][index2];
  double perChMaxTreeLL128Bw = comm->tunerConstants.perChMaxTreeLL128Bws[compCapIndex][index2];
  double perChMaxMTLSTreeBw = comm->tunerConstants.perChMaxMTLSTreeBws[compCapIndex][index2];
  // De-penalize Tree/Simple latency on Power systems to favor Tree than Ring
  if (comm->cpuArch == MCCL_TOPO_CPU_ARCH_POWER) comm->tunerConstants.hwLatencies[MCCL_HW_PCI][MCCL_ALGO_TREE][MCCL_PROTO_SIMPLE] = comm->tunerConstants.hwLatencies[MCCL_HW_PCI][MCCL_ALGO_RING][MCCL_PROTO_SIMPLE];
  float ppn = (float)nRanks / nNodes;

  int intraHw[MCCL_NUM_ALGORITHMS], hw[MCCL_NUM_ALGORITHMS];
  for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) intraHw[a] = graphs[a]->typeIntra == LINK_MTL ? MCCL_HW_MTLINK : MCCL_HW_PCI;
  for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) hw[a] = nNodes == 1 ? intraHw[a] : MCCL_HW_NET;

  for (int coll=0; coll<MCCL_NUM_FUNCTIONS; coll++) {
    int nsteps = coll == mcclFuncAllReduce ? 2*(nRanks-1) :
      coll == mcclFuncReduceScatter || coll == mcclFuncAllGather ? nRanks-1 :
      nRanks;

    for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) {
      if ((coll == mcclFuncBroadcast || coll == mcclFuncReduce) && a != MCCL_ALGO_RING) continue;
      if ((coll == mcclFuncReduceScatter || coll == mcclFuncAllGather)
          && a != MCCL_ALGO_PAT && a != MCCL_ALGO_RING
          && a != MCCL_ALGO_MTLS && a != MCCL_ALGO_COLLNET_DIRECT) continue;
      if (coll == mcclFuncAllReduce && a == MCCL_ALGO_PAT) continue;

      for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
        if ((a == MCCL_ALGO_MTLS || a == MCCL_ALGO_MTLS_TREE) && p != MCCL_PROTO_SIMPLE) continue;
        if ((coll == mcclFuncReduceScatter || coll == mcclFuncAllGather)
            && a == MCCL_ALGO_PAT && (p != MCCL_PROTO_SIMPLE || mcclPatEnable(comm) == 0)) continue;
        int collnet = (a == MCCL_ALGO_COLLNET_DIRECT || a == MCCL_ALGO_COLLNET_CHAIN) ? 1 : 0;
        float bw = nNodes <= 2 || collnet ? graphs[a]->bwIntra : graphs[a]->bwInter;
        if (a == MCCL_ALGO_MTLS_TREE || a == MCCL_ALGO_MTLS)
        {
          // MTLS/MTLStree needs at least 2 channels
          if (graphs[a]->nChannels < 2 ) continue;
          // Convert to MTLS busBW/channel
          float intraBw = graphs[a]->bwIntra * mtlsEfficiency[compCapIndex] * (graphs[a]->nChannels - 1) / graphs[a]->nChannels;
	  // AllReduce pipelines two operations.
          if (coll == mcclFuncAllReduce) {
            intraBw *= 2.0f;
          } else {
            intraBw *= (ppn - 1) / ppn;
          }
          // Handle 2 node case of MTLSTree
          float interBw = graphs[a]->bwInter * ((nNodes <= 2 && a == MCCL_ALGO_MTLS_TREE) ? 2 : 1);
          bw = std::min( {intraBw, interBw, a == MCCL_ALGO_MTLS_TREE ? (float)perChMaxMTLSTreeBw : std::numeric_limits<float>::max()} );
        };
        float busBw = graphs[a]->nChannels * bw;

        // Various model refinements
        if (a == MCCL_ALGO_RING && p == MCCL_PROTO_LL) { busBw = std::min(llMaxBw, busBw * .5); }
        if (a == MCCL_ALGO_RING && p == MCCL_PROTO_LL128) busBw = std::min(busBw * (0.92 /*120.0/128.0*/), graphs[a]->nChannels*perChMaxRingLL128Bw);
        if (a == MCCL_ALGO_TREE && coll == mcclFuncAllReduce) busBw = std::min(busBw*.92, graphs[a]->nChannels*perChMaxTreeBw);
        if (a == MCCL_ALGO_TREE && p == MCCL_PROTO_LL) busBw = std::min(busBw*1.0/3.8, llMaxBw);
        if (a == MCCL_ALGO_TREE && p == MCCL_PROTO_LL128) busBw = std::min(busBw * (nNodes == 1 ? 7.0/9.0 : 120.0/128.0), graphs[a]->nChannels*perChMaxTreeLL128Bw);
        if (a == MCCL_ALGO_TREE && comm->maxTreePattern == MCCL_TOPO_PATTERN_TREE) busBw *= .85;
        if (a == MCCL_ALGO_PAT) busBw *= .75;
        if (a == MCCL_ALGO_COLLNET_DIRECT && p != MCCL_PROTO_SIMPLE) busBw = 0;  // Not used
        if (a == MCCL_ALGO_COLLNET_CHAIN && p != MCCL_PROTO_SIMPLE) busBw = 0;  // Not used
        if (a == MCCL_ALGO_COLLNET_DIRECT && p == MCCL_PROTO_SIMPLE) {
          if (coll == mcclFuncAllGather || coll == mcclFuncReduceScatter) {
            busBw = ppn * std::min(graphs[a]->bwIntra, graphs[a]->bwInter * 0.9f);
          } else {
            // Collnet+Direct requires all GPUs to have a local NIC to work at full speed
            float factor = ppn / (1.0*graphs[a]->nChannels); // GPU/NIC ratio
            factor -= (factor-1)/2;
            busBw /= factor;
            if (minCompCap >= 90) busBw *= .85;
          }
        }
        // disable collnet for allgather/reducescatter if #localranks > #heads
        // AllGather/ReduceScatter requires 1:1 GPU:NIC
        if ((a == MCCL_ALGO_MTLS || a == MCCL_ALGO_COLLNET_DIRECT) && p == MCCL_PROTO_SIMPLE && (coll == mcclFuncAllGather || coll == mcclFuncReduceScatter) && comm->nNodes > 1) {
          int nHeads = 0;
          if (coll == mcclFuncAllGather && comm->nNodes > 1 && (!comm->mcclCollNet || !comm->mcclCollNet->iallgather)) busBw = 0.0f;
          if (coll == mcclFuncReduceScatter && comm->nNodes > 1 && (!comm->mcclCollNet || !comm->mcclCollNet->ireducescatter)) busBw = 0.0f;
          if (comm->config.collnetEnable)
            nHeads = comm->collNetHeadsNum;
          else
            busBw = 0.0f;
          if (busBw > 0.0f) {
            for (int r = 0; r < comm->nRanks; r++) {
              int node = comm->rankToNode[r];
              if (comm->nodeRanks[node].localRanks > nHeads) {
                busBw = 0.0f;
                break;
              }
            }
          }
        }

        // Convert bus BW to algorithm BW
        if (!(a != MCCL_ALGO_RING && (coll == mcclFuncAllGather || coll == mcclFuncReduceScatter))) {
          float ratio = 1.0f;
          if (a == MCCL_ALGO_RING || a == MCCL_ALGO_MTLS || a == MCCL_ALGO_MTLS_TREE) ratio *= (1.0 * nRanks) / nsteps;
          else ratio *= .5;
          busBw *= ratio;
        }
        comm->bandwidths[coll][a][p] = busBw;
        comm->latencies[coll][a][p] = comm->tunerConstants.baseLatencies[a][p];
        float intraLat = comm->tunerConstants.hwLatencies[intraHw[a]][a][p];
        // With ppn=1 latencies are fully exposed, use the Tree network latency
        float interLat = ppn == 1 ? comm->tunerConstants.hwLatencies[MCCL_HW_NET][MCCL_ALGO_TREE][p] : comm->tunerConstants.hwLatencies[MCCL_HW_NET][a][p];
        interLat += graphs[a]->latencyInter;
        // Also add the flush extra latency
        if (p == MCCL_PROTO_SIMPLE) interLat += graphs[a]->latencyInter;

        if (a == MCCL_ALGO_RING) {
          float lat = comm->tunerConstants.hwLatencies[hw[a]][a][p];
          if ((coll == mcclFuncReduce || coll == mcclFuncBroadcast)) {
            if (graphs[a]->sameChannels) {
              comm->latencies[coll][a][p] += lat;
            } else {
              if (p == MCCL_PROTO_SIMPLE) lat = comm->tunerConstants.hwLatencies[hw[a]][MCCL_ALGO_TREE][p]; // Add some chunk latency, waiting for proper chunk modeling
              comm->latencies[coll][a][p] += nsteps*lat;
            }
          } else {
            // Inter-node rings still have to launch nsteps * net overhead.
            float netOverhead = 0.0;
            if (nNodes > 1) {
              netOverhead = getNetOverhead(comm);
              if (p == MCCL_PROTO_SIMPLE) netOverhead *= 3;
            }
            intraLat = std::max(intraLat, netOverhead);
            int nInterSteps = nNodes == 1 ? 0 : coll == mcclFuncAllReduce ? 2*(nNodes-1) : nNodes-1;
            comm->latencies[coll][a][p] += (nsteps-nInterSteps)*intraLat + nInterSteps*interLat;
          }
        } else if (a == MCCL_ALGO_TREE) {
          if (coll == mcclFuncAllReduce) {
            comm->latencies[coll][a][p] +=
              2 * ((nRanks/nNodes-1) * intraLat + log2i(nNodes) * interLat);
          }
        } else if (a == MCCL_ALGO_COLLNET_DIRECT) {
          comm->latencies[coll][a][p] +=
            2 * (std::min(1, (nRanks/nNodes-1)) * intraLat + (nRanks/nNodes-1) * 0.4) + interLat;  // Add 0.4 us arity serialization latency
        } else if (a == MCCL_ALGO_COLLNET_CHAIN) {
          comm->latencies[coll][a][p] += 2 * (nRanks/nNodes-1) * intraLat + interLat;
        } else if (a == MCCL_ALGO_MTLS) {
          comm->latencies[coll][a][p] = intraLat;
          if (nNodes > 1) comm->latencies[coll][a][p] += interLat;
        } else if (a == MCCL_ALGO_MTLS_TREE) {
          comm->latencies[coll][a][p] += intraLat + 2 * log2i(nNodes) * interLat;
        } else if (a == MCCL_ALGO_PAT) {
          if (coll == mcclFuncAllGather || coll == mcclFuncReduceScatter) {
            comm->latencies[coll][a][p] += log2i(nNodes) * (interLat/3.5) // Log latency
              + nRanks * 2.8; // Still a linear part; hopefully we'll manage to remove it at some point.
          }
        }
      }
    }
  }

  // Protocols/Algorithms enable/disable, and user overrides.
  // LL128 and Tree are disabled by default. Tree remains available when the
  // user explicitly enables it through MCCL_ALGO.
  int protoEnable[MCCL_NUM_FUNCTIONS*MCCL_NUM_PROTOCOLS];
  int algoEnable[MCCL_NUM_FUNCTIONS*MCCL_NUM_ALGORITHMS];
  for (int f=0; f<MCCL_NUM_FUNCTIONS; f++) {
    for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
      protoEnable[f*MCCL_NUM_PROTOCOLS+p] = p == MCCL_PROTO_LL128 ? 2 : 1;
    }
    for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) {
      algoEnable[f*MCCL_NUM_ALGORITHMS+a] = a == MCCL_ALGO_TREE ? 0 : 1;
    }
  }

  const char *protoStr = mcclGetEnv("MCCL_PROTO");
  if (protoStr) {
    // Remove "LL128" and surrounding commas
    char* protoStrNew = strdup(protoStr);
    if (strcasestr(protoStrNew, mcclProtoStr[MCCL_PROTO_LL128]) != nullptr) {
      removeElementFromStr(protoStrNew, mcclProtoStr[MCCL_PROTO_LL128]);
    }

    if (strlen(protoStrNew) > 0) {
      INFO(MCCL_ENV, "MCCL_PROTO set by environment to %s (original: %s)", protoStrNew, protoStr);
      MCCLCHECK(parseList(protoStrNew, mcclFuncStr, MCCL_NUM_FUNCTIONS, mcclProtoStr, MCCL_NUM_PROTOCOLS, protoEnable));
    }
    free(protoStrNew);
  }
  const char *algoStr = mcclGetEnv("MCCL_ALGO");
  if (algoStr) {
    char* algoStrNew = strdup(algoStr);

    if (strlen(algoStrNew) > 0) {
      INFO(MCCL_ENV, "MCCL_ALGO set by environment to %s", algoStrNew);
      MCCLCHECK(parseList(algoStrNew, mcclFuncStr, MCCL_NUM_FUNCTIONS, mcclAlgoStr, MCCL_NUM_ALGORITHMS, algoEnable));
    }
    free(algoStrNew);
  }

  if (comm->rank == 0 && (algoStr||protoStr)) {
    constexpr int strLength = 1024;
    char funcAlgoProtoTuningStr[strLength];
    int offset = 0;
    offset += snprintf(funcAlgoProtoTuningStr+offset, std::max(0, strLength-offset), "\n     Function | ");
    for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
      offset += snprintf(funcAlgoProtoTuningStr+offset, std::max(0, strLength-offset), "%8s  ", mcclProtoStr[p]);
    }
    offset += snprintf(funcAlgoProtoTuningStr+offset, std::max(0, strLength-offset), " | ");
    for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) {
      offset += snprintf(funcAlgoProtoTuningStr+offset, std::max(0, strLength-offset), "%13s  ", mcclAlgoStr[a]);
    }
    offset += snprintf(funcAlgoProtoTuningStr+offset, std::max(0, strLength-offset), "\n");

    for (int f=0; f<MCCL_NUM_FUNCTIONS; f++) {
      offset += snprintf(funcAlgoProtoTuningStr+offset, std::max(0, strLength-offset), "%13s | ", mcclFuncStr[f]);
      for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
        offset += snprintf(funcAlgoProtoTuningStr+offset, std::max(0, strLength-offset), "%8d  ", protoEnable[f*MCCL_NUM_PROTOCOLS+p]);
      }
      offset += snprintf(funcAlgoProtoTuningStr+offset, std::max(0, strLength-offset), " | ");
      for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) {
        offset += snprintf(funcAlgoProtoTuningStr+offset, std::max(0, strLength-offset), "%13d  ", algoEnable[f*MCCL_NUM_ALGORITHMS+a]);
      }
      offset += snprintf(funcAlgoProtoTuningStr+offset, std::max(0, strLength-offset), "\n");
    }

    INFO(MCCL_ENV, "Enabled MCCL Func/Proto/Algo Matrix:%s", funcAlgoProtoTuningStr);
  }

  int nvsCount = 0;
  MCCLCHECK(mcclTopoGetNvsCount(comm->topo, &nvsCount));

  for (int f=0; f<MCCL_NUM_FUNCTIONS; f++) {
    for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) {
      int disable = 0;
      // Disable MTLS Tree on a single node
      if (comm->nNodes == 1 && a == MCCL_ALGO_MTLS_TREE) disable = 1;
      // Disable Collnet+Direct, Collnet+Chain or Collnet+MTLS if collnet is not supported.
      if (comm->config.collnetEnable == 0 &&
          (a == MCCL_ALGO_COLLNET_DIRECT ||
           a == MCCL_ALGO_COLLNET_CHAIN ||
           a == MCCL_ALGO_PAT ||
           (a == MCCL_ALGO_MTLS && comm->nNodes > 1))) disable = 1;
      // Disable CollNet+Direct if not on an MTSwitch system
      if (nvsCount == 0 && a == MCCL_ALGO_COLLNET_DIRECT) disable = 1;
      if (disable) algoEnable[f*MCCL_NUM_ALGORITHMS+a] = 0;
    }
  }

  for (int c=0; c<MCCL_NUM_FUNCTIONS; c++) for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
    int pEnable = protoEnable[c*MCCL_NUM_PROTOCOLS+p];
    if (pEnable == 2 && p == MCCL_PROTO_LL128) {
      pEnable = 0;
      // TODO: enable LL128 while supported.
      // if (mcclParamLl128C2c() && minCompCap >= 90) {
      //   // Enable LL128 by default only on Hopper/Blackwell for all connections up to P2C and PXN.
      //   pEnable &= (graphs[a]->typeInter <= PATH_PXN);
      // } else {
      //   // Enable LL128 only up to PXB. Don't enable LL128 over PxN because PxN can encapsulate PxB or P2C links.
      //   pEnable &= (graphs[a]->typeInter <= PATH_PXB);
      //   if (!mcclParamLl128C2c() && minCompCap >= 90)
      //     INFO(MCCL_GRAPH, "Disabling LL128 over all PxN connections (PXB and C2C). This ensures that no C2C link will be used by LL128.");
      // }
      // pEnable &= (graphs[a]->typeIntra <= PATH_NVB);
      // pEnable &= (minCompCap == maxCompCap);
      // pEnable &= !(minCompCap < 70 || (minCompCap == 90 && MUSART_VERSION == 39380 && c == mcclFuncAllReduce && a == MCCL_ALGO_RING && comm->nRanks == 2));
    }
    if (pEnable == 0) comm->bandwidths[c][a][p] = 0;
    if (algoEnable[c*MCCL_NUM_ALGORITHMS+a] == 0) comm->bandwidths[c][a][p] = 0;
  }

  if (comm->rank == 0) {
    constexpr int lineLen = 1024;
    char line[lineLen];
    int offset = 0;
    for (int block=0; block<DIVUP(MCCL_NUM_ALGORITHMS, 3); block++) {
      offset = snprintf(line, lineLen, "  Algorithm   |");
      for (int ba=0; ba<3; ba++) {
        int a = block*3+ba;
        if (a >= MCCL_NUM_ALGORITHMS) continue;
        offset += snprintf(line+offset, std::max(0, lineLen-offset), " %14s   %14s   %14s |", "", mcclAlgoStr[a], "");
      }
      INFO(MCCL_TUNING, "%s", line);
      offset = snprintf(line, lineLen, "  Protocol    |");
      for (int ba=0; ba<3; ba++) {
        for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
          offset += snprintf(line+offset, std::max(0, lineLen-offset), " %14s |", mcclProtoStr[p]);
        }
      }
      INFO(MCCL_TUNING, "%s", line);
      offset = snprintf(line, lineLen, " Max NThreads |");
      for (int ba=0; ba<3; ba++) {
        int a = block*3+ba;
        if (a >= MCCL_NUM_ALGORITHMS) continue;
        for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
          offset += snprintf(line+offset, std::max(0, lineLen-offset), " %14d |", comm->maxThreads[a][p]);
        }
      }
      INFO(MCCL_TUNING, "%s", line);
      for (int c=0; c<MCCL_NUM_FUNCTIONS; c++) {
        offset = snprintf(line, lineLen, "%13s |", mcclFuncStr[c]);
        for (int ba=0; ba<3; ba++) {
          int a = block*3+ba;
          if (a >= MCCL_NUM_ALGORITHMS) continue;
          for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
            offset += snprintf(line+offset, std::max(0, lineLen-offset), "%8.1f/%6.1f |", comm->latencies[c][a][p], comm->bandwidths[c][a][p]);
          }
        }
        INFO(MCCL_TUNING, "%s", line);
      }
    }
  }

  // Set per-thread amount of work before we increase nThreads and nChannels
  for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) {
    comm->threadThresholds[a][MCCL_PROTO_LL] = MCCL_LL_THREAD_THRESHOLD;
    comm->threadThresholds[a][MCCL_PROTO_LL128] = MCCL_LL128_THREAD_THRESHOLD;
    comm->threadThresholds[a][MCCL_PROTO_SIMPLE] = MCCL_SIMPLE_THREAD_THRESHOLD;
  }
  comm->threadThresholds[MCCL_ALGO_RING][MCCL_PROTO_LL] *= nRanks;
  comm->threadThresholds[MCCL_ALGO_COLLNET_DIRECT][MCCL_PROTO_SIMPLE] = 512;
  comm->threadThresholds[MCCL_ALGO_COLLNET_CHAIN][MCCL_PROTO_SIMPLE] = 512;

  // Override defaults with user env
  const char* str = mcclGetEnv("MCCL_THREAD_THRESHOLDS");
  if (str) {
    INFO(MCCL_ENV, "MCCL_THREAD_THRESHOLDS set by environment to %s", str);
    ssize_t t[2][MCCL_NUM_PROTOCOLS] = {{ -2, -2, -2 }, { -2, -2, -2 }};
    sscanf(str, "%ld %ld %ld %ld %ld %ld", t[0], t[0]+1, t[0]+2, t[1], t[1]+1, t[1]+2);
    for (int a=0; a<2; a++) {
      for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
        if (t[a][p] >= 0) comm->threadThresholds[a][p] = t[a][p];
      }
    }
  }

  INFO(MCCL_INIT, "threadThresholds %ld/%ld/%ld | %ld/%ld/%ld | %ld | %ld",
      comm->threadThresholds[MCCL_ALGO_TREE][MCCL_PROTO_LL],
      comm->threadThresholds[MCCL_ALGO_TREE][MCCL_PROTO_LL128],
      comm->threadThresholds[MCCL_ALGO_TREE][MCCL_PROTO_SIMPLE],
      comm->threadThresholds[MCCL_ALGO_RING][MCCL_PROTO_LL],
      comm->threadThresholds[MCCL_ALGO_RING][MCCL_PROTO_LL128],
      comm->threadThresholds[MCCL_ALGO_RING][MCCL_PROTO_SIMPLE],
      comm->threadThresholds[MCCL_ALGO_COLLNET_DIRECT][MCCL_PROTO_SIMPLE],
      comm->threadThresholds[MCCL_ALGO_COLLNET_CHAIN][MCCL_PROTO_SIMPLE]);
  return mcclSuccess;
}

// Trees are not perfectly sticking to the model for medium sizes. Applying a static correction
// factor is not ideal but works quite well. Powers of two, 64 B to 256MB.
static float treeCorrectionFactor[MCCL_NUM_PROTOCOLS][23] = {
  { 1.0, 1.0, 1.0, 1.0,  .9,  .8,  .7,  .7,  .7,  .7,  .6,  .5,  .4,  .4,  .5,  .6,  .7,  .8,  .9, 1.0, 1.0, 1.0, 1.0 },
  { 1.0, 1.0, 1.0, 1.0, 1.0,  .9,  .8,  .8,  .8,  .7,  .6,  .6,  .6,  .6,  .6,  .6,  .8,  .9,  .9,  .9,  .9, 1.0, 1.0 },
  {  .9,  .9,  .9,  .9,  .9,  .9,  .9,  .8,  .7,  .6,  .6,  .5,  .5,  .5,  .5,  .6,  .7,  .8,  .7,  .7,  .8,  .9,  .9 }
};

mcclResult_t mcclTopoGetAlgoTime(struct mcclComm* comm, int coll, int algorithm, int protocol, size_t nBytes, int numPipeOps, float* time) {
  float bw = comm->bandwidths[coll][algorithm][protocol];
  float lat = comm->latencies[coll][algorithm][protocol];

  if (bw == 0) {
    *time = -1.0; return mcclSuccess;
  }
  int logSize = log2i(nBytes>>6);
  if (algorithm == MCCL_ALGO_TREE && coll == mcclFuncAllReduce && logSize >= 0 && logSize < 23) bw *= treeCorrectionFactor[protocol][logSize];
  if (algorithm == MCCL_ALGO_RING && protocol == MCCL_PROTO_SIMPLE && comm->nNodes > 1
      && coll == mcclFuncAllReduce && nBytes/(comm->nChannels*comm->nRanks) >= 64) {
    lat *= comm->minCompCap < 80 ? 1.9 : 1.4; // Plateau effect of ring
  }
  // Tree pipelining saves latency in aggregation cases
  int latCount = algorithm == MCCL_ALGO_RING ? numPipeOps : DIVUP(numPipeOps, MCCL_MAX_DEV_WORK_BATCH_COLLS);
  *time = lat * latCount + nBytes / (1000 * bw);
  return mcclSuccess;
}
