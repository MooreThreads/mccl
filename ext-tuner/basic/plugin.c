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

#include "tuner.h"

#define __hidden __attribute__ ((visibility("hidden")))

__hidden mcclResult_t pluginInit(size_t nRanks, size_t nNodes, mcclDebugLogger_t logFunction, void **context) { return mcclSuccess; }

__hidden mcclResult_t pluginGetCollInfo(void* context, mcclFunc_t collType, size_t nBytes,
                              int numPipeOps, float** collCostTable, int numAlgo, int numProto,
                              int regBuff, int* nChannels) {
  // Update MCCL core generated cost table. Updated table will be evaluated by MCCL to pick the best algo/proto combo
  float (*table)[MCCL_NUM_PROTOCOLS] = (float (*)[MCCL_NUM_PROTOCOLS])collCostTable;
  if (table[MCCL_ALGO_RING][MCCL_PROTO_SIMPLE] != MCCL_ALGO_PROTO_IGNORE) {
    table[MCCL_ALGO_RING][MCCL_PROTO_SIMPLE] = 0.0;
  }
  *nChannels = 1;
  return mcclSuccess;
}

__hidden mcclResult_t pluginDestroy(void* context) { return mcclSuccess; }

#define PLUGIN_NAME "Basic"

const mcclTuner_v4_t mcclTunerPlugin_v4 = {
  .name = PLUGIN_NAME,
  .init = pluginInit,
  .getCollInfo = pluginGetCollInfo,
  .destroy = pluginDestroy
};
