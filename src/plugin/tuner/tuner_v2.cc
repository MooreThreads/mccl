/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <dlfcn.h>
#include "debug.h"
#include "checks.h"
#include "mccl_tuner.h"

static mcclTuner_v2_t* mcclTuner_v2;
static mcclTuner_t mcclTuner;

static int hasMtlsSupport(float** collCostTable) {
  // Requirements for support of different algorithms:
  //
  // - MTLS intra-node: mtlsSupport
  // - MTLS intra+inter-node: collNetSupport
  // - MTLSTree intra-node: always disabled
  // - MTLSTree inter-node: mtlsSupport
  // - Collnet* inter-node: collNetSupport
  //
  // mtlsSupport = 1 if either MTLS or MTLS_TREE entries in the cost table are not -1
  float (*table)[MCCL_NUM_PROTOCOLS] = (float (*)[MCCL_NUM_PROTOCOLS])collCostTable;
  return (table[MCCL_ALGO_MTLS][MCCL_PROTO_SIMPLE] != MCCL_ALGO_PROTO_IGNORE || table[MCCL_ALGO_MTLS_TREE][MCCL_PROTO_SIMPLE] != MCCL_ALGO_PROTO_IGNORE) ? 1 : 0;
}

static int hasCollNetSupport(float** collCostTable) {
  float (*table)[MCCL_NUM_PROTOCOLS] = (float (*)[MCCL_NUM_PROTOCOLS])collCostTable;
  return (table[MCCL_ALGO_COLLNET_CHAIN][MCCL_PROTO_SIMPLE] == MCCL_ALGO_PROTO_IGNORE) ? 0 : 1;
}

static mcclResult_t mcclTuner_getCollInfo(void* context, mcclFunc_t collType, size_t nBytes, int numPipeOps, float** collCostTable, int numAlgo __attribute__((unused)), int numProto __attribute__((unused)), int regBuff __attribute__((unused)), int* nChannels) {
  int algorithm = MCCL_ALGO_UNDEF;
  int protocol = MCCL_PROTO_UNDEF;
  int mtlsSupport = hasMtlsSupport(collCostTable);
  int collNetSupport = hasCollNetSupport(collCostTable);
  MCCLCHECK(mcclTuner_v2->getCollInfo(context, collType, nBytes, collNetSupport, mtlsSupport, numPipeOps, &algorithm, &protocol, nChannels));
  // set time to 0 below to make sure this algorithm/protocol is selected later on
  if (algorithm >= 0 && algorithm < MCCL_NUM_ALGORITHMS && protocol >= 0 && protocol < MCCL_NUM_PROTOCOLS) {
    float (*table)[MCCL_NUM_PROTOCOLS] = (float (*)[MCCL_NUM_PROTOCOLS])collCostTable;
    if (table[algorithm][protocol] != MCCL_ALGO_PROTO_IGNORE) table[algorithm][protocol] = 0.0;
  }
  return mcclSuccess;
}

static mcclResult_t mcclTuner_finalize(void* ctx) {
  return mcclTuner_v2->destroy(ctx);
}

static mcclResult_t mcclTuner_init(void** ctx, uint64_t commId, size_t nRanks, size_t nNodes, mcclDebugLogger_t logfn,
                                   mcclMtlDomainInfo_v5_t* mtlDomainInfo, mcclTunerConstants_t* /*constants*/) {
  MCCLCHECK(mcclTuner_v2->init(nRanks, nNodes, logfn, ctx));
  mcclTuner.getCollInfo = mcclTuner_getCollInfo;
  mcclTuner.finalize = mcclTuner_finalize;
  return mcclSuccess;
}

mcclTuner_t* getTuner_v2(void* lib) {
  mcclTuner_v2 = (mcclTuner_v2_t*)dlsym(lib, "mcclTunerPlugin_v2");
  if (mcclTuner_v2) {
    mcclTuner.name = mcclTuner_v2->name;
    mcclTuner.init = mcclTuner_init;
    INFO(MCCL_INIT|MCCL_TUNING, "TUNER/Plugin: Using %s (v2)", mcclTuner_v2->name);
    return &mcclTuner;
  }
  return NULL;
}
