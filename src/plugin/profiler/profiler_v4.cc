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

static mcclProfiler_v4_t* mcclProfiler_v4;
static mcclProfiler_t mcclProfiler;

static mcclResult_t mcclProfiler_startEvent(void* ctx, void** eHandle, mcclProfilerEventDescr_t* eDescr) {
  mcclProfilerEventDescr_v4_t eDescr_v4;
  eDescr_v4.type = eDescr->type;
  eDescr_v4.parentObj = eDescr->parentObj;
  eDescr_v4.rank = eDescr->rank;
  switch(eDescr->type) {
    case mcclProfileGroup: break;
    case mcclProfileColl: {
      eDescr_v4.coll.seqNumber = eDescr->coll.seqNumber;
      eDescr_v4.coll.func = eDescr->coll.func;
      eDescr_v4.coll.sendBuff = eDescr->coll.sendBuff;
      eDescr_v4.coll.recvBuff = eDescr->coll.recvBuff;
      eDescr_v4.coll.count = eDescr->coll.count;
      eDescr_v4.coll.root = eDescr->coll.root;
      eDescr_v4.coll.datatype = eDescr->coll.datatype;
      eDescr_v4.coll.nChannels = eDescr->coll.nChannels;
      eDescr_v4.coll.nWarps = eDescr->coll.nWarps;
      eDescr_v4.coll.algo = eDescr->coll.algo;
      eDescr_v4.coll.proto = eDescr->coll.proto;
      eDescr_v4.parentObj = eDescr->coll.parentGroup;
    } break;
    case mcclProfileP2p: {
      eDescr_v4.p2p.func = eDescr->p2p.func;
      eDescr_v4.p2p.buff = eDescr->p2p.buff;
      eDescr_v4.p2p.count = eDescr->p2p.count;
      eDescr_v4.p2p.datatype = eDescr->p2p.datatype;
      eDescr_v4.p2p.peer = eDescr->p2p.peer;
      eDescr_v4.parentObj = eDescr->p2p.parentGroup;
    } break;
    case mcclProfileProxyOp: {
      eDescr_v4.proxyOp.pid = eDescr->proxyOp.pid;
      eDescr_v4.proxyOp.channelId = eDescr->proxyOp.channelId;
      eDescr_v4.proxyOp.peer = eDescr->proxyOp.peer;
      eDescr_v4.proxyOp.nSteps = eDescr->proxyOp.nSteps;
      eDescr_v4.proxyOp.chunkSize = eDescr->proxyOp.chunkSize;
      eDescr_v4.proxyOp.isSend = eDescr->proxyOp.isSend;
    } break;
    case mcclProfileProxyStep: {
      eDescr_v4.proxyStep.step = eDescr->proxyStep.step;
    } break;
    case mcclProfileProxyCtrl: break;
    case mcclProfileKernelCh: {
      eDescr_v4.kernelCh.channelId = eDescr->kernelCh.channelId;
      eDescr_v4.kernelCh.pTimer = eDescr->kernelCh.pTimer;
    } break;
    case mcclProfileNetPlugin: {
      eDescr_v4.netPlugin.id = eDescr->netPlugin.id;
      eDescr_v4.netPlugin.data = eDescr->netPlugin.data;
    } break;
    default: return mcclSuccess;
  }
  return mcclProfiler_v4->startEvent(ctx, eHandle, &eDescr_v4);
}

static mcclResult_t mcclProfiler_recordEventState(void* eHandle, mcclProfilerEventState_t eState, mcclProfilerEventStateArgs_t* eStateArgs) {
  mcclProfilerEventStateArgs_v4_t eStateArgs_v4;
  switch(eState) {
    case mcclProfilerProxyOpInProgress_v4:
      break;
    case mcclProfilerProxyStepSendGPUWait:
    case mcclProfilerProxyStepSendPeerWait_v4:
    case mcclProfilerProxyStepSendWait:
    case mcclProfilerProxyStepRecvWait:
    case mcclProfilerProxyStepRecvFlushWait:
    case mcclProfilerProxyStepRecvGPUWait:
      eStateArgs_v4.proxyStep.transSize = eStateArgs->proxyStep.transSize;
      break;
    case mcclProfilerNetPluginUpdate:
      eStateArgs_v4.netPlugin.data = eStateArgs->netPlugin.data;
      break;
    case mcclProfilerKernelChStop:
      eStateArgs_v4.kernelCh.pTimer = eStateArgs->kernelCh.pTimer;
      break;
    case mcclProfilerProxyCtrlIdle:
    case mcclProfilerProxyCtrlActive:
    case mcclProfilerProxyCtrlSleep:
    case mcclProfilerProxyCtrlWakeup:
    case mcclProfilerProxyCtrlAppend:
    case mcclProfilerProxyCtrlAppendEnd:
      eStateArgs_v4.proxyCtrl.appendedProxyOps = eStateArgs->proxyCtrl.appendedProxyOps;
      break;
    default: return mcclSuccess;
  }
  return mcclProfiler_v4->recordEventState(eHandle, (mcclProfilerEventState_v4_t)eState, &eStateArgs_v4);
}

static mcclResult_t mcclProfiler_init(void** ctx, uint64_t commId, int* eActivationMask, const char* commName, int nNodes, int nRanks, int rank, mcclDebugLogger_t logfn) {
  MCCLCHECK(mcclProfiler_v4->init(ctx, eActivationMask, commName, commId, nNodes, nRanks, rank, logfn));
  mcclProfiler.startEvent = mcclProfiler_startEvent;
  mcclProfiler.recordEventState = mcclProfiler_recordEventState;
  mcclProfiler.stopEvent = mcclProfiler_v4->stopEvent;
  mcclProfiler.finalize = mcclProfiler_v4->finalize;
  return mcclSuccess;
}

mcclProfiler_t* getProfiler_v4(void* lib) {
  mcclProfiler_v4 = (mcclProfiler_v4_t*)dlsym(lib, "mcclProfiler_v4");
  if (mcclProfiler_v4) {
    mcclProfiler.name = mcclProfiler_v4->name;
    mcclProfiler.init = mcclProfiler_init;
    INFO(MCCL_INIT, "PROFILER/Plugin: Loaded %s (v4)", mcclProfiler_v4->name);
    return &mcclProfiler;
  }
  return NULL;
}
