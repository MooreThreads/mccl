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
static mcclProfiler_v1_t* mcclProfiler_v1;

static uint8_t mcclStringToFunc(const char* func) {
  if (0 == strcmp(func, "AllGather")) return mcclFuncAllGather;
  if (0 == strcmp(func, "AllReduce")) return mcclFuncAllReduce;
  if (0 == strcmp(func, "Broadcast")) return mcclFuncBroadcast;
  if (0 == strcmp(func, "Recv")) return mcclFuncRecv;
  if (0 == strcmp(func, "Reduce")) return mcclFuncReduce;
  if (0 == strcmp(func, "ReduceScatter")) return mcclFuncReduceScatter;
  if (0 == strcmp(func, "SendRecv")) return mcclFuncSendRecv;
  return mcclFuncSend;
}

static uint8_t mcclStringToAlgo(const char* algo) {
  if (0 == strcmp(algo, "TREE")) return MCCL_ALGO_TREE;
  if (0 == strcmp(algo, "RING")) return MCCL_ALGO_RING;
  if (0 == strcmp(algo, "COLLNET_DIRECT")) return MCCL_ALGO_COLLNET_DIRECT;
  if (0 == strcmp(algo, "COLLNET_CHAIN")) return MCCL_ALGO_COLLNET_CHAIN;
  if (0 == strcmp(algo, "MTLS")) return MCCL_ALGO_MTLS;
  if (0 == strcmp(algo, "MTLS_TREE")) return MCCL_ALGO_MTLS_TREE;
  return MCCL_ALGO_PAT;
}

static uint8_t mcclStringToProto(const char* proto) {
  if (0 == strcmp(proto, "LL")) return MCCL_PROTO_LL;
  if (0 == strcmp(proto, "LL128")) return MCCL_PROTO_LL128;
  return MCCL_PROTO_SIMPLE;
}

static uint8_t mcclStringToDatatype(const char* dt) {
  if (0 == strcmp(dt, "mcclInt8")) return mcclInt8;
  if (0 == strcmp(dt, "mcclInt32")) return mcclInt32;
  if (0 == strcmp(dt, "mcclUint32")) return mcclUint32;
  if (0 == strcmp(dt, "mcclInt64")) return mcclInt64;
  if (0 == strcmp(dt, "mcclUint64")) return mcclUint64;
  if (0 == strcmp(dt, "mcclFloat16")) return mcclFloat16;
  if (0 == strcmp(dt, "mcclFloat32")) return mcclFloat32;
#if defined(__MUSA_BF16_TYPES_EXIST__)
  if (0 == strcmp(dt, "mcclBfloat16")) return mcclBfloat16;
#endif
  return mcclFloat64;
}

static mcclResult_t mcclProfiler_startEvent(void* context, void** eHandle, mcclProfilerEventDescr_t* eDescr) {
  *eHandle = NULL;
  mcclProfilerEventDescr_v1_t eDescr_v1 = { 0 };
  eDescr_v1.type = eDescr->type;
  eDescr_v1.parentObj = eDescr->parentObj;
  eDescr_v1.rank = eDescr->rank;
  switch(eDescr->type) {
    case mcclProfileGroup: break;
    case mcclProfileColl: {
      eDescr_v1.coll.name = nullptr; // removed in v4
      eDescr_v1.coll.commHash = 0; // removed in v4
      eDescr_v1.parentObj = eDescr->coll.parentGroup; // Hierarchy changed in v5
      eDescr_v1.coll.seqNumber = eDescr->coll.seqNumber;
      eDescr_v1.coll.func = mcclStringToFunc(eDescr->coll.func);
      eDescr_v1.coll.sendBuff = eDescr->coll.sendBuff;
      eDescr_v1.coll.recvBuff = eDescr->coll.recvBuff;
      eDescr_v1.coll.count = eDescr->coll.count;
      eDescr_v1.coll.root = eDescr->coll.root;
      eDescr_v1.coll.datatype = mcclStringToDatatype(eDescr->coll.datatype);
      eDescr_v1.coll.op = 0; // removed in v2
      eDescr_v1.coll.trafficBytes = 0; // removed in v3
      eDescr_v1.coll.nMaxChannels = eDescr->coll.nChannels;
      eDescr_v1.coll.nWarps = eDescr->coll.nWarps;
      eDescr_v1.coll.algo = mcclStringToAlgo(eDescr->coll.algo);
      eDescr_v1.coll.proto = mcclStringToProto(eDescr->coll.proto);
    } break;
    case mcclProfileP2p: {
      eDescr_v1.p2p.name = nullptr; // removed in v4
      eDescr_v1.p2p.commHash = 0; // removed in v4
      eDescr_v1.parentObj = eDescr->p2p.parentGroup; // Hierarchy changed in v5
      eDescr_v1.p2p.func = mcclStringToFunc(eDescr->p2p.func);
      eDescr_v1.p2p.buff = eDescr->p2p.buff;
      eDescr_v1.p2p.count = eDescr->p2p.count;
      eDescr_v1.p2p.datatype = mcclStringToDatatype(eDescr->p2p.datatype);
      eDescr_v1.p2p.peer = eDescr->p2p.peer;
    } break;
    case mcclProfileProxyOp: {
      eDescr_v1.proxyOp.pid = eDescr->proxyOp.pid;
      eDescr_v1.proxyOp.channelId = eDescr->proxyOp.channelId;
      eDescr_v1.proxyOp.peer = eDescr->proxyOp.peer;
      eDescr_v1.proxyOp.nSteps = eDescr->proxyOp.nSteps;
      eDescr_v1.proxyOp.chunkSize = eDescr->proxyOp.chunkSize;
      eDescr_v1.proxyOp.isSend = eDescr->proxyOp.isSend;
    } break;
    case mcclProfileProxyStep: {
      eDescr_v1.proxyStep.step = eDescr->proxyStep.step;
    } break;
    case mcclProfileProxyCtrl: break;
    default: return mcclSuccess;
  }
  return mcclProfiler_v1->startEvent(context, eHandle, &eDescr_v1);
}

static mcclResult_t mcclProfiler_recordEventState(void* eHandle, mcclProfilerEventState_t eState, mcclProfilerEventStateArgs_t* eStateArgs) {
  mcclProfilerEventStateArgs_v1_t args = { };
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
  return mcclProfiler_v1->recordEventState(eHandle, eState, &args);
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
  MCCLCHECK(mcclProfiler_v1->init(context, eActivationMask));
  mcclProfiler.startEvent = mcclProfiler_startEvent;
  mcclProfiler.stopEvent = mcclProfiler_v1->stopEvent;
  mcclProfiler.recordEventState = mcclProfiler_recordEventState;
  mcclProfiler.finalize = mcclProfiler_v1->finalize;
  return mcclSuccess;
}

mcclProfiler_t* getProfiler_v1(void* lib) {
  mcclProfiler_v1 = (mcclProfiler_v1_t*)dlsym(lib, "mcclProfiler_v1");
  if (mcclProfiler_v1) {
    mcclProfiler.name = mcclProfiler_v1->name;
    mcclProfiler.init = mcclProfiler_init;
    INFO(MCCL_INIT, "PROFILER/Plugin: Loaded %s (v1)", mcclProfiler_v1->name);
    return &mcclProfiler;
  }
  return NULL;
}
