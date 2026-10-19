/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "mccl_profiler.h"
#include "checks.h"
#include <dlfcn.h>

static mcclProfiler_t mcclProfiler;
static mcclProfiler_v2_t* mcclProfiler_v2;

static mcclResult_t mcclProfiler_startEvent(void* context, void** eHandle, mcclProfilerEventDescr_t* eDescr) {
  *eHandle = nullptr;
  mcclProfilerEventDescr_v2_t eDescr_v2 = { };
  eDescr_v2.type = eDescr->type;
  eDescr_v2.parentObj = eDescr->parentObj;
  eDescr_v2.rank = eDescr->rank;
  switch(eDescr->type) {
    case mcclProfileGroup: break;
    case mcclProfileColl: {
      eDescr_v2.parentObj = eDescr->coll.parentGroup; // Hierarchy changed in v5
      eDescr_v2.coll.name = nullptr; // removed in v4
      eDescr_v2.coll.commHash = 0; // removed in v4
      eDescr_v2.coll.seqNumber = eDescr->coll.seqNumber;
      eDescr_v2.coll.func = eDescr->coll.func;
      eDescr_v2.coll.sendBuff = eDescr->coll.sendBuff;
      eDescr_v2.coll.recvBuff = eDescr->coll.recvBuff;
      eDescr_v2.coll.count = eDescr->coll.count;
      eDescr_v2.coll.root = eDescr->coll.root;
      eDescr_v2.coll.datatype = eDescr->coll.datatype;
      eDescr_v2.coll.trafficBytes = 0; // removed in v3
      eDescr_v2.coll.nMaxChannels = eDescr->coll.nChannels;
      eDescr_v2.coll.nWarps = eDescr->coll.nWarps;
      eDescr_v2.coll.algo = eDescr->coll.algo;
      eDescr_v2.coll.proto = eDescr->coll.proto;
    } break;
    case mcclProfileP2p: {
      eDescr_v2.p2p.name = nullptr; // removed in v4
      eDescr_v2.p2p.commHash = 0; // removed in v4
      eDescr_v2.parentObj = eDescr->p2p.parentGroup; // Hierarchy changed in v5
      eDescr_v2.p2p.func = eDescr->p2p.func;
      eDescr_v2.p2p.buff = eDescr->p2p.buff;
      eDescr_v2.p2p.count = eDescr->p2p.count;
      eDescr_v2.p2p.datatype = eDescr->p2p.datatype;
      eDescr_v2.p2p.peer = eDescr->p2p.peer;
    } break;
    case mcclProfileProxyOp: {
      eDescr_v2.proxyOp.pid = eDescr->proxyOp.pid;
      eDescr_v2.proxyOp.channelId = eDescr->proxyOp.channelId;
      eDescr_v2.proxyOp.peer = eDescr->proxyOp.peer;
      eDescr_v2.proxyOp.nSteps = eDescr->proxyOp.nSteps;
      eDescr_v2.proxyOp.chunkSize = eDescr->proxyOp.chunkSize;
      eDescr_v2.proxyOp.isSend = eDescr->proxyOp.isSend;
    } break;
    case mcclProfileProxyStep: {
      eDescr_v2.proxyStep.step = eDescr->proxyStep.step;
    } break;
    case mcclProfileProxyCtrl: break;
    default: return mcclSuccess;
  }
  return mcclProfiler_v2->startEvent(context, eHandle, &eDescr_v2);
}

static mcclResult_t mcclProfiler_recordEventState(void* eHandle, mcclProfilerEventState_t eState, mcclProfilerEventStateArgs_t* eStateArgs) {
  mcclProfilerEventStateArgs_v2_t args = { };
  switch (eState) {
    case mcclProfilerProxyCtrlIdle:
    case mcclProfilerProxyCtrlActive:
    case mcclProfilerProxyCtrlSleep:
    case mcclProfilerProxyCtrlWakeup:
    case mcclProfilerProxyCtrlAppend:
    case mcclProfilerProxyCtrlAppendEnd:
      args.proxyCtrl.appendedProxyOps = eStateArgs->proxyCtrl.appendedProxyOps;
      break;
    case mcclProfilerProxyStepSendGPUWait:
    case mcclProfilerProxyStepSendWait:
    case mcclProfilerProxyStepRecvWait:
    case mcclProfilerProxyStepRecvFlushWait:
    case mcclProfilerProxyStepRecvGPUWait:
      break;
    default: return mcclSuccess;
  }
  return mcclProfiler_v2->recordEventState(eHandle, eState, &args);
}

static mcclResult_t mcclProfiler_init(void** context,
    uint64_t commId __attribute__((unused)),
    int* eActivationMask __attribute__((unused)),
    const char* commName __attribute__((unused)),
    int nNodes __attribute__((unused)),
    int nranks __attribute__((unused)),
    int rank __attribute__((unused)),
    mcclDebugLogger_t logfn __attribute__((unused))
  ) {
  MCCLCHECK(mcclProfiler_v2->init(context, eActivationMask));
  mcclProfiler.startEvent = mcclProfiler_startEvent;
  mcclProfiler.stopEvent = mcclProfiler_v2->stopEvent;
  mcclProfiler.recordEventState = mcclProfiler_recordEventState;
  mcclProfiler.finalize = mcclProfiler_v2->finalize;
  return mcclSuccess;
}

mcclProfiler_t* getProfiler_v2(void* lib) {
  mcclProfiler_v2 = (mcclProfiler_v2_t*)dlsym(lib, "mcclProfiler_v2");
  if (mcclProfiler_v2) {
    mcclProfiler.name = mcclProfiler_v2->name;
    mcclProfiler.init = mcclProfiler_init;
    INFO(MCCL_INIT, "PROFILER/Plugin: Loaded %s (v2)", mcclProfiler_v2->name);
    return &mcclProfiler;
  }
  return NULL;
}
