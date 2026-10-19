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

#include "param.h"
#include "checks.h"
#include "comm.h"
#include "enqueue.h"
#include "utils.h"
#include "proxy.h"
#include "profiler.h"
#include "transport.h"
#include "plugin.h"
#include "usdt.h"
#include <mutex>

extern mcclProfiler_t* getProfiler_v1(void* lib);
extern mcclProfiler_t* getProfiler_v2(void* lib);
extern mcclProfiler_t* getProfiler_v3(void* lib);
extern mcclProfiler_t* getProfiler_v4(void* lib);
extern mcclProfiler_t* getProfiler_v5(void* lib);

static std::mutex profilerMutex;
static int profilerPluginRefCount;
static void* profilerPluginLib;
static mcclProfiler_t* mcclProfiler;

extern __thread int mcclGroupDepth;
__thread mcclProfilerApiState_t mcclProfilerApiState;

#define MAX_STR_LEN 256

enum {
  profilerPluginLoadFailed = -1,
  profilerPluginLoadReady = 0,
  profilerPluginLoadSuccess = 1,
};
static int profilerPluginStatus = profilerPluginLoadReady;
static pid_t pid;

static mcclResult_t mcclProfilerPluginLoad(void) {
  const char* profilerName;
  if (profilerPluginLoadFailed == profilerPluginStatus) {
    return mcclSuccess;
  }

  std::lock_guard<std::mutex> lock(profilerMutex);
  if (profilerPluginLoadSuccess == profilerPluginStatus) {
    ++profilerPluginRefCount;
    goto exit;
  }

  if ((profilerName = mcclGetEnv("MCCL_PROFILER_PLUGIN")) != nullptr) {
    INFO(MCCL_ENV, "MCCL_PROFILER_PLUGIN set by environment to %s", profilerName);
    if (strcasecmp(profilerName, "none") == 0)
      goto fail;
  }
  profilerPluginLib = mcclOpenProfilerPluginLib(profilerName);
  if (profilerPluginLib == nullptr) {
    profilerPluginLib = mcclGetNetPluginLib(mcclPluginTypeProfiler);
    if (nullptr == profilerPluginLib) {
      goto fail;
    }
    profilerName = nullptr;
  } else if (mcclPluginLibPaths[mcclPluginTypeProfiler]) {
    profilerName = mcclPluginLibPaths[mcclPluginTypeProfiler];
  }

  mcclProfiler = getProfiler_v5(profilerPluginLib);
  if (mcclProfiler == nullptr) {
    mcclProfiler = getProfiler_v4(profilerPluginLib);
  }
  if (mcclProfiler == nullptr) {
    mcclProfiler = getProfiler_v3(profilerPluginLib);
  }
  if (mcclProfiler == nullptr) {
    mcclProfiler = getProfiler_v2(profilerPluginLib);
  }
  if (mcclProfiler == NULL) {
    mcclProfiler = getProfiler_v1(profilerPluginLib);
  }
  if (mcclProfiler == NULL) {
    if (profilerName) INFO(MCCL_INIT, "External profiler plugin %s is unsupported", profilerName);
    goto fail;
  }
  if (profilerName) INFO(MCCL_INIT, "Successfully loaded external profiler plugin %s", profilerName);

  ++profilerPluginRefCount;
  profilerPluginStatus = profilerPluginLoadSuccess;

  // Store the pid of the process loading the profiler.
  // This is attached to the proxyOp event descriptor
  // so the plugin can figure out if the parent event
  // is in the same address space or not
  pid = getpid();

exit:
  return mcclSuccess;
fail:
  if (profilerPluginLib) MCCLCHECK(mcclClosePluginLib(profilerPluginLib, mcclPluginTypeProfiler));
  profilerPluginLib = nullptr;
  profilerPluginStatus = profilerPluginLoadFailed;
  goto exit;
}

static mcclResult_t mcclProfilerPluginUnload(void) {
  std::lock_guard<std::mutex> lock(profilerMutex);
  if (0 == (--profilerPluginRefCount)) {
    if (__builtin_expect(mcclProfiler != NULL, 0)) {
      INFO(MCCL_INIT, "PROFILER/Plugin: Closing profiler plugin %s", mcclProfiler->name);
    }
    MCCLCHECK(mcclClosePluginLib(profilerPluginLib, mcclPluginTypeProfiler));
    profilerPluginLib = nullptr;
    mcclProfiler = nullptr;
    profilerPluginStatus = profilerPluginLoadReady;
  }
  return mcclSuccess;
}

#define ENABLE_TIMER 0
#include "timer.h"

#if ENABLE_TIMER
// These counters are used to measure profiler overheads for different part of the code
// These counters are only useful/meaningful in controlled test environments where there
// is only one thread updating each set of counters, i.e., every communicator has its
// own proxy thread and the network uses only one thread to make progress (this is true
// for net_ib plugin but might not be true for net_socket plugin).
static int64_t elapsedCount;
static int64_t initCount, finalizeCount;
static int64_t groupStartCount, groupStopCount;
static int64_t taskStartCount, taskStopCount;
static int64_t proxyOpStartCount, proxyOpStopCount;
static int64_t proxyStepStartCount, proxyStepStopCount;
static int64_t proxyCtrlStartCount, proxyCtrlStopCount;
static int64_t proxyOpRecordCount, proxyStepRecordCount, proxyCtrlRecordCount;

static double elapsedTs[2];
static double initTs[2], finalizeTs[2];
static double groupStartTs[2], groupStopTs[2];
static double taskStartTs[2], taskStopTs[2];
static double proxyOpStartTs[2], proxyOpStopTs[2];
static double proxyStepStartTs[2], proxyStepStopTs[2];
static double proxyCtrlStartTs[2], proxyCtrlStopTs[2];
static double proxyOpRecordTs[2], proxyStepRecordTs[2], proxyCtrlRecordTs[2];

#define TIME_START_EVENT(event) do { \
  (event ## Count)++; \
  (event ## Ts)[0] = gettime(); \
} while(0)

#define TIME_STOP_EVENT(event) do { \
  double val = gettime() - (event ## Ts)[0]; \
  (event ## Ts)[1] += val; \
} while(0)

#define TIME_PRINT_EVENTS(name) do { \
  printf("%s ", name); \
  if (elapsedCount)         printf("[elapsed] %g/%ld = %g ", elapsedTs[1], elapsedCount, elapsedTs[1]/elapsedCount); \
  if (initCount)            printf("[init] %g/%ld = %g ", initTs[1], initCount, initTs[1]/initCount); \
  if (finalizeCount)        printf("[finalize] %g/%ld = %g ", finalizeTs[1], finalizeCount, finalizeTs[1]/finalizeCount); \
  if (groupStartCount)      printf("[groupStart] %g/%ld = %g ", groupStartTs[1], groupStartCount, groupStartTs[1]/groupStartCount); \
  if (groupStopCount)       printf("[groupStop] %g/%ld = %g ", groupStopTs[1], groupStopCount, groupStopTs[1]/groupStopCount); \
  if (taskStartCount)       printf("[taskStart] %g/%ld = %g ", taskStartTs[1], taskStartCount, taskStartTs[1]/taskStartCount); \
  if (taskStopCount)        printf("[taskStop] %g/%ld = %g ", taskStopTs[1], taskStopCount, taskStopTs[1]/taskStopCount); \
  if (proxyOpStartCount)    printf("[proxyOpStart] %g/%ld = %g ", proxyOpStartTs[1], proxyOpStartCount, proxyOpStartTs[1]/proxyOpStartCount); \
  if (proxyOpStopCount)     printf("[proxyOpStop] %g/%ld = %g ", proxyOpStopTs[1], proxyOpStopCount, proxyOpStopTs[1]/proxyOpStopCount); \
  if (proxyStepStartCount)  printf("[proxyStepStart] %g/%ld = %g ", proxyStepStartTs[1], proxyStepStartCount, proxyStepStartTs[1]/proxyStepStartCount); \
  if (proxyStepStopCount)   printf("[proxyStepStop] %g/%ld = %g ", proxyStepStopTs[1], proxyStepStopCount, proxyStepStopTs[1]/proxyStepStopCount); \
  if (proxyCtrlStartCount)  printf("[proxyCtrlStart] %g/%ld = %g ", proxyCtrlStartTs[1], proxyCtrlStartCount, proxyCtrlStartTs[1]/proxyCtrlStartCount); \
  if (proxyCtrlStopCount)   printf("[proxyCtrlStop] %g/%ld = %g ", proxyCtrlStopTs[1], proxyCtrlStopCount, proxyCtrlStopTs[1]/proxyCtrlStopCount); \
  if (proxyOpRecordCount)   printf("[proxyOpRecord] %g/%ld = %g ", proxyOpRecordTs[1], proxyOpRecordCount, proxyOpRecordTs[1]/proxyOpRecordCount); \
  if (proxyStepRecordCount) printf("[proxyStepRecord] %g/%ld = %g ", proxyStepRecordTs[1], proxyStepRecordCount, proxyStepRecordTs[1]/proxyStepRecordCount); \
  if (proxyCtrlRecordCount) printf("[proxyCtrlRecord] %g/%ld = %g", proxyCtrlRecordTs[1], proxyCtrlRecordCount, proxyCtrlRecordTs[1]/proxyCtrlRecordCount); \
  printf("\n"); \
} while(0)
#else
#define TIME_START_EVENT(event) do {} while(0)
#define TIME_STOP_EVENT(event)  do {} while(0)
#define TIME_PRINT_EVENTS(name) do {} while(0)
#endif


int mcclProfilerEventMask;       // Set by profiler

mcclResult_t mcclProfilerPluginInit(struct mcclComm* comm) {
  TIME_START_EVENT(elapsed);
  TIME_START_EVENT(init);
  mcclProfilerPluginLoad();
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    int err = mcclProfiler->init(&comm->profilerContext, comm->commHash, &mcclProfilerEventMask, comm->config.commName, comm->nNodes, comm->nRanks, comm->rank, mcclDebugLog);
    if (err) {
      INFO(MCCL_INIT, "Profiler init failed with error '%d': %s. Continue without profiler.", err, strerror(errno));
    }
  }
  TIME_STOP_EVENT(init);
  return mcclSuccess;
}

mcclResult_t mcclProfilerPluginFinalize(struct mcclComm* comm) {
  TIME_START_EVENT(finalize);
  if (__builtin_expect(mcclProfiler != NULL, 0) && comm->profilerContext) {
    mcclProfiler->finalize(comm->profilerContext);
  }
  mcclProfilerPluginUnload();
  TIME_STOP_EVENT(finalize);
  TIME_STOP_EVENT(elapsed);
  TIME_PRINT_EVENTS("Profiler");
  return mcclSuccess;
}

mcclResult_t mcclProfilerStartGroupApiEvent(struct mcclInfo* info, bool isGraphCaptured) {
  mcclProfilerEventDescr_t eDescr = { 0 };
  eDescr.type = mcclProfileGroupApi;
  eDescr.groupApi.graphCaptured = isGraphCaptured;

  mcclProfilerApiState.eActivationMask = __atomic_load_n(&mcclProfilerEventMask, __ATOMIC_RELAXED);
  int groupApiMask = mcclProfileGroupApi | mcclProfileP2pApi | mcclProfileCollApi | mcclProfileKernelLaunch | mcclProfileGroup | mcclProfileColl | mcclProfileP2p | mcclProfileProxyOp | mcclProfileProxyStep | mcclProfileKernelCh | mcclProfileNetPlugin;
  // Only count outermost groups when emitting group API events
  if (__builtin_expect(mcclProfiler != NULL, 0) && (mcclProfilerApiState.eActivationMask & groupApiMask)) {
    if (mcclProfilerApiState.profilerGroupDepth == 0) {
      eDescr.groupApi.groupDepth = mcclGroupDepth;
      mcclProfiler->startEvent(info->comm->profilerContext, &mcclProfilerApiState.groupApiEventHandle, &eDescr);
      mcclProfilerApiState.profilerGroupDepth = mcclGroupDepth;
      mcclProfilerApiState.state = mcclProfilerGroupApiStartStateStarted;
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerStopGroupApiEvent() {
  void* groupApiEventHandle = mcclProfilerApiState.groupApiEventHandle;
  if (__builtin_expect(mcclProfiler != NULL, 0) && groupApiEventHandle && mcclProfilerApiState.profilerGroupDepth == 0) {
    mcclProfiler->stopEvent(groupApiEventHandle);
    mcclProfilerApiState.groupApiEventHandle = nullptr;
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerRecordGroupApiEventState(mcclProfilerEventState_t eState) {
  void* groupApiEventHandle = mcclProfilerApiState.groupApiEventHandle;
  bool shouldRecord = false;
  if (eState == mcclProfilerGroupStartApiStop && mcclProfilerApiState.state == mcclProfilerGroupApiStartStateStarted) {
    mcclProfilerApiState.state = mcclProfilerGroupApiStartStateStopped;
    shouldRecord = true;
  } else if (eState == mcclProfilerGroupEndApiStart && mcclProfilerApiState.state == mcclProfilerGroupApiStartStateStopped) {
    mcclProfilerApiState.state = mcclProfilerGroupApiStartStateReset;
    shouldRecord = true;
  }

  if (__builtin_expect(mcclProfiler != NULL, 0) && groupApiEventHandle && shouldRecord) {
    mcclProfiler->recordEventState(groupApiEventHandle, eState, NULL);
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerStartP2pApiEvent(struct mcclInfo *info, bool isGraphCaptured) {
  mcclProfilerEventDescr_t eDescr = { 0 };
  eDescr.type = mcclProfileP2pApi;
  eDescr.parentObj = mcclProfilerApiState.groupApiEventHandle;
  eDescr.p2pApi.func = mcclFuncToString(info->coll);
  eDescr.p2pApi.count = info->count;
  eDescr.p2pApi.datatype = mcclDatatypeToString(info->datatype);
  eDescr.p2pApi.stream = (void *) info->stream;
  eDescr.p2pApi.graphCaptured = isGraphCaptured;
  mcclProfilerApiState.ebpfApiCommHash = info->comm->commHash;
  mcclProfilerApiState.ebpfApiRank = info->comm->rank;
  mcclProfilerApiState.ebpfApiOpSeq = info->comm->opCount;
  mcclProfilerApiState.ebpfApiKind = 0;
  mcclProfilerApiState.ebpfApiActive = true;
  MCCL_EBPF_USDT_PROBE9(api_begin, info->comm->commHash, info->comm->rank,
                        info->comm->opCount, mcclProfilerApiState.ebpfApiKind,
                        info->coll, info->count, info->datatype, info->root,
                        isGraphCaptured);
  int p2pApiMask = mcclProfileP2pApi | mcclProfileP2p | mcclProfileProxyOp | mcclProfileProxyStep | mcclProfileKernelCh | mcclProfileNetPlugin;
  if (__builtin_expect(mcclProfiler != NULL, 0) && (mcclProfilerApiState.eActivationMask & p2pApiMask)) {
    mcclProfiler->startEvent(info->comm->profilerContext, &mcclProfilerApiState.p2pApiEventHandle, &eDescr);
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerStopP2pApiEvent() {
  if (mcclProfilerApiState.ebpfApiActive && mcclProfilerApiState.ebpfApiKind == 0) {
    MCCL_EBPF_USDT_PROBE4(api_end, mcclProfilerApiState.ebpfApiCommHash,
                          mcclProfilerApiState.ebpfApiRank,
                          mcclProfilerApiState.ebpfApiOpSeq,
                          mcclProfilerApiState.ebpfApiKind);
    mcclProfilerApiState.ebpfApiActive = false;
  }
  if (__builtin_expect(mcclProfiler != NULL, 0) && mcclProfilerApiState.p2pApiEventHandle) {
    mcclProfiler->stopEvent(mcclProfilerApiState.p2pApiEventHandle);
    mcclProfilerApiState.p2pApiEventHandle = nullptr;
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerStartCollApiEvent(struct mcclInfo *info, bool isGraphCaptured) {
  mcclProfilerEventDescr_t eDescr = { 0 };
  eDescr.type = mcclProfileCollApi;
  eDescr.parentObj = mcclProfilerApiState.groupApiEventHandle;
  eDescr.collApi.func = mcclFuncToString(info->coll);
  eDescr.collApi.count = info->count;
  eDescr.collApi.datatype = mcclDatatypeToString(info->datatype);
  eDescr.collApi.stream = (void *) info->stream;
  eDescr.collApi.root = info->root;
  eDescr.collApi.graphCaptured = isGraphCaptured;
  mcclProfilerApiState.ebpfApiCommHash = info->comm->commHash;
  mcclProfilerApiState.ebpfApiRank = info->comm->rank;
  mcclProfilerApiState.ebpfApiOpSeq = info->comm->opCount;
  mcclProfilerApiState.ebpfApiKind = 1;
  mcclProfilerApiState.ebpfApiActive = true;
  MCCL_EBPF_USDT_PROBE9(api_begin, info->comm->commHash, info->comm->rank,
                        info->comm->opCount, mcclProfilerApiState.ebpfApiKind,
                        info->coll, info->count, info->datatype, info->root,
                        isGraphCaptured);
  int collApiMask = mcclProfileCollApi | mcclProfileColl | mcclProfileProxyOp | mcclProfileProxyStep | mcclProfileKernelCh | mcclProfileNetPlugin;
  if (__builtin_expect(mcclProfiler != NULL, 0) && (mcclProfilerApiState.eActivationMask & collApiMask)) {
    mcclProfiler->startEvent(info->comm->profilerContext, &mcclProfilerApiState.collApiEventHandle, &eDescr);
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerStopCollApiEvent() {
  if (mcclProfilerApiState.ebpfApiActive && mcclProfilerApiState.ebpfApiKind == 1) {
    MCCL_EBPF_USDT_PROBE4(api_end, mcclProfilerApiState.ebpfApiCommHash,
                          mcclProfilerApiState.ebpfApiRank,
                          mcclProfilerApiState.ebpfApiOpSeq,
                          mcclProfilerApiState.ebpfApiKind);
    mcclProfilerApiState.ebpfApiActive = false;
  }
  if (__builtin_expect(mcclProfiler != NULL, 0) && mcclProfilerApiState.collApiEventHandle) {
    mcclProfiler->stopEvent(mcclProfilerApiState.collApiEventHandle);
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerStartKernelLaunchEvent(struct mcclKernelPlan* plan, musaStream_t stream) {
  mcclProfilerEventDescr_t eDescr = { 0 };
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    void* groupApiEventHandle = NULL;
    // Check if any collective in the plan has a set event activation mask
    struct mcclTaskColl* ct = mcclIntruQueueHead(&plan->collTaskQueue);
    struct mcclTaskP2p* pt = mcclIntruQueueHead(&plan->p2pTaskQueue);
    int eActivationMask_ = 0;
    while (ct) {
      if (ct->eActivationMask) {
        eActivationMask_ = ct->eActivationMask;
        groupApiEventHandle = ct->groupApiEventHandle;
        goto startKernelLaunchEvent;
      }
      ct = ct->next;
    }
    // Check if any pt2pt in the plan has a set event activation mask
    while (pt) {
      if (pt->eActivationMask) {
        eActivationMask_ = pt->eActivationMask;
        groupApiEventHandle = pt->groupApiEventHandle;
        goto startKernelLaunchEvent;
      }
      pt = pt->next;
    }

  startKernelLaunchEvent:
    if (eActivationMask_ & mcclProfileKernelLaunch) {
      eDescr.type = mcclProfileKernelLaunch;
      eDescr.parentObj = groupApiEventHandle;
      eDescr.kernelLaunch.stream = (void *) stream;
      mcclProfiler->startEvent(plan->comm->profilerContext, &plan->kernelLaunchEventHandle, &eDescr);
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerStopKernelLaunchEvent(struct mcclKernelPlan* plan) {
  if (__builtin_expect(mcclProfiler != NULL, 0) && plan->kernelLaunchEventHandle) {
    mcclProfiler->stopEvent(plan->kernelLaunchEventHandle);
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerStartGroupEvent(struct mcclKernelPlan* plan) {
  TIME_START_EVENT(groupStart);
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    // Check if any collective in the plan has a set event activation mask
    struct mcclTaskColl* ct = mcclIntruQueueHead(&plan->collTaskQueue);
    struct mcclTaskP2p* pt = mcclIntruQueueHead(&plan->p2pTaskQueue);
    int eActivationMask_ = 0;
    while (ct) {
      if (ct->eActivationMask) {
        eActivationMask_ = ct->eActivationMask;
        goto startGroup;
      }
      ct = ct->next;
    }
    // Check if any pt2pt in the plan has a set event activation mask
    while (pt) {
      if (pt->eActivationMask) {
        eActivationMask_ = pt->eActivationMask;
        goto startGroup;
      }
      pt = pt->next;
    }

  startGroup:
    if (eActivationMask_ & (mcclProfileGroup | mcclProfileColl | mcclProfileP2p | mcclProfileProxyOp | mcclProfileProxyStep | mcclProfileKernelCh | mcclProfileNetPlugin)) {
      mcclProfilerEventDescr_t eDescr = { 0 };
      eDescr.type = mcclProfileGroup;
      mcclProfiler->startEvent(plan->comm->profilerContext, &plan->groupEventHandle, &eDescr);
    }
  }
  TIME_STOP_EVENT(groupStart);
  return mcclSuccess;
}

mcclResult_t mcclProfilerStopGroupEvent(struct mcclKernelPlan* plan) {
  TIME_START_EVENT(groupStop);
  if (__builtin_expect(mcclProfiler != NULL, 0) && plan->groupEventHandle) {
    mcclProfiler->stopEvent(plan->groupEventHandle);
  }
  TIME_STOP_EVENT(groupStop);
  return mcclSuccess;
}

mcclResult_t mcclProfilerStartTaskEvents(struct mcclKernelPlan* plan) {
  TIME_START_EVENT(taskStart);
  struct mcclTaskColl* ct = mcclIntruQueueHead(&plan->collTaskQueue);
  while (ct) {
    if (__builtin_expect(mcclProfiler != NULL, 0)) {
      int enable = ct->eActivationMask & (mcclProfileColl | mcclProfileProxyOp | mcclProfileProxyStep | mcclProfileKernelCh | mcclProfileNetPlugin);
      if (enable) {
        mcclProfilerEventDescr_t eDescr = { 0 };
        eDescr.type = mcclProfileColl;
        eDescr.coll.parentGroup = plan->groupEventHandle;
        eDescr.parentObj = ct->collApiEventHandle;
        eDescr.rank = plan->comm->rank;
        eDescr.coll.seqNumber = plan->comm->seqNumber[ct->func];
        eDescr.coll.func = mcclFuncToString(ct->func);
        eDescr.coll.sendBuff = ct->sendbuff;
        eDescr.coll.recvBuff = ct->recvbuff;
        eDescr.coll.count = ct->count;
        eDescr.coll.root = ct->root;
        eDescr.coll.datatype = mcclDatatypeToString(ct->datatype);
        eDescr.coll.nChannels = ct->nChannels;
        eDescr.coll.nWarps = ct->nWarps;
        eDescr.coll.algo = mcclAlgoToString(ct->algorithm);
        eDescr.coll.proto = mcclProtoToString(ct->protocol);
        mcclProfiler->startEvent(plan->comm->profilerContext, &ct->eventHandle, &eDescr);
      }
    }
    // comm->seqNumber values are updated even if the plugin is not active, since they are used by RAS as well.
    // The test for "persistent" is a workaround for graph-captured collectives.  In their case this function may not be
    // consistently invoked on all the ranks, which would lead to mismatched counter values and thus false-positive
    // reports from RAS.  Instead, we choose not to include graph-captured collectives in our counts.  An exception is
    // made if mcclProfileKernelCh profiler events are active, as they result in proxy events always being added, which
    // gives the consistency.
    if (!plan->persistent || (__builtin_expect(mcclProfiler != NULL, 0) && (plan->groupEventHandle || ct->collApiEventHandle) &&
                              (ct->eActivationMask & mcclProfileKernelCh)))
      __atomic_fetch_add(&plan->comm->seqNumber[ct->func], 1, __ATOMIC_RELAXED);
    ct = ct->next;
  }
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    struct mcclTaskP2p* pt = mcclIntruQueueHead(&plan->p2pTaskQueue);
    while (pt) {
      int enable = pt->eActivationMask & (mcclProfileP2p | mcclProfileProxyOp | mcclProfileProxyStep | mcclProfileKernelCh | mcclProfileNetPlugin);
      if (enable) {
        mcclProfilerEventDescr_t eDescr = { 0 };
        eDescr.type = mcclProfileP2p;
        eDescr.p2p.parentGroup = plan->groupEventHandle;
        eDescr.parentObj = pt->p2pApiEventHandle;
        eDescr.rank = plan->comm->rank;
        eDescr.p2p.func = mcclFuncToString(pt->func);
        eDescr.p2p.buff = pt->buff;
        eDescr.p2p.count = pt->count;
        eDescr.p2p.datatype = mcclDatatypeToString(pt->datatype);
        eDescr.p2p.peer = pt->root;
        eDescr.p2p.nChannels = pt->nChannels;
        mcclProfiler->startEvent(plan->comm->profilerContext, &pt->eventHandle, &eDescr);
      }
      pt = pt->next;
    }
  }
  TIME_STOP_EVENT(taskStart);
  return mcclSuccess;
}

mcclResult_t mcclProfilerStopTaskEvents(struct mcclKernelPlan* plan) {
  TIME_START_EVENT(taskStop);
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    struct mcclTaskColl* ct = mcclIntruQueueHead(&plan->collTaskQueue);
    while (ct) {
      if (ct->eventHandle) mcclProfiler->stopEvent(ct->eventHandle);
      ct = ct->next;
    }
    struct mcclTaskP2p* pt = mcclIntruQueueHead(&plan->p2pTaskQueue);
    while (pt) {
      if (pt->eventHandle) mcclProfiler->stopEvent(pt->eventHandle);
      pt = pt->next;
    }
  }
  TIME_STOP_EVENT(taskStop);
  return mcclSuccess;
}

// Bellow we set the proxy descriptor step number to DIVUP(step, args->sliceSteps).
// The reason is that for some mcclOp (e.g. AllReduce) one network transfer is
// made of sliceSteps steps rather than one step. In the profiler we are still
// interested in whole network transfers though, so we account for this when
// computing the actual network step number.
mcclResult_t mcclProfilerStartProxyOpEvent(int s, struct mcclProxyArgs* args) {
  TIME_START_EVENT(proxyOpStart);
  struct mcclProxySubArgs* sub = &args->subs[s];
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    if (sub->eActivationMask & (mcclProfileProxyOp | mcclProfileProxyStep | mcclProfileNetPlugin)) {
      mcclProfilerEventDescr_t eDescr = { 0 };
      eDescr.type = mcclProfileProxyOp;
      eDescr.parentObj = sub->taskEventHandle;
      eDescr.rank = sub->rank;
      eDescr.proxyOp.pid = sub->pid;
      eDescr.proxyOp.channelId = sub->channelId;
      eDescr.proxyOp.peer = sub->peer;
      eDescr.proxyOp.nSteps = DIVUP(sub->nsteps, args->sliceSteps);
      eDescr.proxyOp.chunkSize = args->chunkSize * args->sliceSteps;
      eDescr.proxyOp.isSend = args->progress == mcclTransports[TRANSPORT_NET]->send.proxyProgress ? 1 : 0;
      mcclProfiler->startEvent(sub->profilerContext, &sub->opEventHandle, &eDescr);
    }
  }
  TIME_STOP_EVENT(proxyOpStart);
  return mcclSuccess;
}

mcclResult_t mcclProfilerStopProxyOpEvent(int s, struct mcclProxyArgs* args) {
  TIME_START_EVENT(proxyOpStop);
  struct mcclProxySubArgs* sub = &args->subs[s];
  MCCL_EBPF_USDT_PROBE9(proxy_op_end, sub->rank, args->opCount, s,
                        sub->channelId, sub->peer,
                        args->pattern == mcclPatternRecv ? 0 : 1,
                        sub->nbytes, sub->workCounter, 0);
  if (__builtin_expect(mcclProfiler != NULL, 0) && sub->opEventHandle) {
    mcclProfiler->stopEvent(sub->opEventHandle);
    sub->opEventHandle = NULL;
  }
  TIME_STOP_EVENT(proxyOpStop);
  return mcclSuccess;
}

mcclResult_t mcclProfilerStartSendProxyStepEvent(int s, struct mcclProxyArgs* args, int stepId) {
  TIME_START_EVENT(proxyStepStart);
  struct mcclProxySubArgs* sub = &args->subs[s];
  int step_ = DIVUP(stepId, args->sliceSteps);
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    if (sub->eActivationMask & (mcclProfileProxyStep | mcclProfileNetPlugin)) {
      mcclProfilerEventDescr_t eDescr = { 0 };
      eDescr.type = mcclProfileProxyStep;
      eDescr.parentObj = sub->opEventHandle;
      eDescr.rank = sub->rank;
      eDescr.proxyStep.step = step_;
      mcclProfiler->startEvent(sub->profilerContext, &sub->pHandles[step_%MCCL_STEPS].stepEventHandle, &eDescr);
    }
  }
  sub->pHandles[step_%MCCL_STEPS].subArgPtr = sub;
  TIME_STOP_EVENT(proxyStepStart);
  return mcclSuccess;
}

mcclResult_t mcclProfilerStartRecvProxyStepEvent(int s, struct mcclProxyArgs* args, int stepId) {
  TIME_START_EVENT(proxyStepStart);
  struct mcclProxySubArgs* sub = &args->subs[s];
  int step_ = DIVUP(stepId, args->sliceSteps);
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    if (sub->eActivationMask & (mcclProfileProxyStep | mcclProfileNetPlugin)) {
      mcclProfilerEventDescr_t eDescr = { 0 };
      eDescr.type = mcclProfileProxyStep;
      eDescr.parentObj = sub->opEventHandle;
      eDescr.rank = sub->rank;
      eDescr.proxyStep.step = step_;
      mcclProfiler->startEvent(sub->profilerContext, &sub->pHandles[step_%MCCL_STEPS].stepEventHandle, &eDescr);
    }
  }
  sub->pHandles[step_%MCCL_STEPS].subArgPtr = sub;
  TIME_STOP_EVENT(proxyStepStart);
  return mcclSuccess;
}

mcclResult_t mcclProfilerStopProxyStepEvent(int s, struct mcclProxyArgs* args, int stepId) {
  TIME_START_EVENT(proxyStepStop);
  struct mcclProxySubArgs* sub = &args->subs[s];
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    int step_ = DIVUP(stepId, args->sliceSteps);
    if (sub->pHandles[step_%MCCL_STEPS].stepEventHandle) {
      mcclProfiler->stopEvent(sub->pHandles[step_%MCCL_STEPS].stepEventHandle);
      sub->pHandles[step_%MCCL_STEPS].stepEventHandle = NULL;
    }
  }
  TIME_STOP_EVENT(proxyStepStop);
  return mcclSuccess;
}

mcclResult_t mcclProfilerStartProxyCtrlEvent(void* profilerContext, void** eHandle) {
  TIME_START_EVENT(proxyCtrlStart);
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    // for proxy control events we allow profiling mode to change on a per event basis
    int eActivationMaskProxy = __atomic_load_n(&mcclProfilerEventMask, __ATOMIC_RELAXED);
    if (eActivationMaskProxy & mcclProfileProxyCtrl) {
      mcclProfilerEventDescr_t eDescr = { 0 };
      eDescr.type = mcclProfileProxyCtrl;
      mcclProfiler->startEvent(profilerContext, eHandle, &eDescr);
      TIME_STOP_EVENT(proxyCtrlStart);
      return mcclSuccess;
    }
  }
  *eHandle = NULL;
  TIME_STOP_EVENT(proxyCtrlStart);
  return mcclSuccess;
}

mcclResult_t mcclProfilerStopProxyCtrlEvent(void* eHandle) {
  TIME_START_EVENT(proxyCtrlStop);
  if (__builtin_expect(mcclProfiler != NULL, 0) && eHandle) {
    mcclProfiler->stopEvent(eHandle);
  }
  TIME_STOP_EVENT(proxyCtrlStop);
  return mcclSuccess;
}

mcclResult_t mcclProfilerStartKernelChEvent(struct mcclProxyArgs* args, int s, uint64_t start) {
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    struct mcclProxySubArgs* sub = &args->subs[s];
    if (sub->eActivationMask & mcclProfileKernelCh) {
      mcclProfilerEventDescr_t eDescr = { };
      eDescr.type = mcclProfileKernelCh;
      eDescr.parentObj = sub->taskEventHandle;
      eDescr.kernelCh.channelId = sub->channelId;
      eDescr.kernelCh.pTimer = start;
      mcclProfiler->startEvent(sub->profilerContext, &sub->kernelEventHandle, &eDescr);
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerStopKernelChEvent(struct mcclProxyArgs* args, int s, uint64_t stop) {
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    struct mcclProxySubArgs* sub = &args->subs[s];
    if (sub->kernelEventHandle) {
      mcclProfilerEventStateArgs_t a = { };
      a.kernelCh.pTimer = stop;
      mcclProfiler->recordEventState(sub->kernelEventHandle, mcclProfilerKernelChStop, &a);
      mcclProfiler->stopEvent(sub->kernelEventHandle);
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclProfilerRecordProxyOpEventState(int s, struct mcclProxyArgs* args, mcclProfilerEventState_t eState) {
  TIME_START_EVENT(proxyOpRecord);
  struct mcclProxySubArgs* sub = &args->subs[s];
  if (__builtin_expect(mcclProfiler != NULL, 0) && sub->opEventHandle) {
    mcclProfilerEventStateArgs_t a = { };
    mcclProfiler->recordEventState(sub->opEventHandle, eState, &a);
  }
  TIME_STOP_EVENT(proxyOpRecord);
  return mcclSuccess;
}

mcclResult_t mcclProfilerRecordProxyStepEventState(int s, struct mcclProxyArgs* args, int stepId, mcclProfilerEventState_t eState) {
  TIME_START_EVENT(proxyStepRecord);
  struct mcclProxySubArgs* sub = &args->subs[s];
  if (__builtin_expect(mcclProfiler != NULL, 0) && sub->opEventHandle) {
    int step_ = DIVUP(stepId, args->sliceSteps);
    if (sub->pHandles[step_%MCCL_STEPS].stepEventHandle) {
      mcclProfilerEventStateArgs_t a = { };
      a.proxyStep.transSize = sub->transSize;
      mcclProfiler->recordEventState(sub->pHandles[step_%MCCL_STEPS].stepEventHandle, eState, &a);
    }
  }
  TIME_STOP_EVENT(proxyStepRecord);
  return mcclSuccess;
}

mcclResult_t mcclProfilerRecordProxyCtrlEventState(void* eHandle, int appended, mcclProfilerEventState_t eState) {
  TIME_START_EVENT(proxyCtrlRecord);
  if (__builtin_expect(mcclProfiler != NULL, 0) && eHandle && __atomic_load_n(&mcclProfilerEventMask, __ATOMIC_RELAXED) & mcclProfileProxyCtrl) {
    mcclProfilerEventStateArgs_t args = { };
    args.proxyCtrl.appendedProxyOps = appended;
    mcclProfiler->recordEventState(eHandle, eState, &args);
  }
  TIME_STOP_EVENT(proxyCtrlRecord);
  return mcclSuccess;
}

mcclResult_t mcclProfilerAddPidToProxyOp(struct mcclProxyOp* op) {
  op->pid = pid;
  return mcclSuccess;
}

static std::mutex proxyProfilerConnectMutex;

static mcclResult_t proxyProfilerConnect(struct mcclComm* comm, struct mcclProxyOp* op) {
  mcclResult_t ret = mcclSuccess;
  std::lock_guard<std::mutex> lock(proxyProfilerConnectMutex);
  if (comm->profiler.initialized) goto exit;
  for (int c = 0; c < MAXCHANNELS; c++) {
    MCCLCHECKGOTO(mcclProxyConnect(comm, TRANSPORT_PROFILER, 0, comm->rank, &comm->profiler.sendProxyConn[c]), ret, exit);
    MCCLCHECKGOTO(mcclProxyCallBlocking(comm, &comm->profiler.sendProxyConn[c], mcclProxyMsgConnect, NULL, 0, NULL, 0), ret, exit);
    MCCLCHECKGOTO(mcclProxyConnect(comm, TRANSPORT_PROFILER, 0, comm->rank, &comm->profiler.recvProxyConn[c]), ret, exit);
    MCCLCHECKGOTO(mcclProxyCallBlocking(comm, &comm->profiler.recvProxyConn[c], mcclProxyMsgConnect, NULL, 0, NULL, 0), ret, exit);
  }
  comm->profiler.initialized = true;
exit:
  return ret;
}

bool mcclProfilerNeedsProxy(struct mcclComm* comm, struct mcclProxyOp* op) {
  bool enabled = mcclProfilerPluginLoaded() && (op->eActivationMask & mcclProfileKernelCh);
  if (enabled && !comm->profiler.initialized) (void)proxyProfilerConnect(comm, op);
  return enabled;
}

bool mcclProfilerPluginLoaded(void) {
  return (__builtin_expect(mcclProfiler != NULL, 0));
}

mcclResult_t mcclProfilerCallback(void** eHandle, int type, void* pHandle, int64_t pluginId, void* extData) {
  if (__builtin_expect(mcclProfiler != NULL, 0)) {
    if (type == mcclProfilerNetEventStart) { // start
      struct mcclProxyEventHandle* p = (struct mcclProxyEventHandle*)pHandle;
      struct mcclProxySubArgs* sub = p->subArgPtr;
      if (sub->eActivationMask & mcclProfileNetPlugin) {
        mcclProfilerEventDescr_t eDescr = { 0 };
        eDescr.type = mcclProfileNetPlugin;
        eDescr.parentObj = p->stepEventHandle;
        eDescr.rank = sub->rank;
        eDescr.netPlugin.id = pluginId;
        eDescr.netPlugin.data = extData;
        mcclProfiler->startEvent(sub->profilerContext, eHandle, &eDescr);
      }
    } else if (type == mcclProfilerNetEventStop) { // stop
      mcclProfiler->stopEvent(*eHandle);
    } else if (type == mcclProfilerNetEventUpdate) { // update
      mcclProfilerEventStateArgs_t args = { };
      args.netPlugin.data = extData;
      mcclProfiler->recordEventState(*eHandle, mcclProfilerNetPluginUpdate, &args);
    } else { // update and stop
      mcclProfilerEventStateArgs_t args = { };
      args.netPlugin.data = extData;
      mcclProfiler->recordEventState(*eHandle, mcclProfilerNetPluginUpdate, &args);
      mcclProfiler->stopEvent(*eHandle);
    }
  }
  return mcclSuccess;
}
