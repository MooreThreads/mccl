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

#include "mccl.h"
#include "config_compat.h"
#include "channel.h"
#include "mtmlwrap.h"
#include "gdrwrap.h"
#include "bootstrap.h"
#include "transport.h"
#include "group.h"
#include "net.h"
#include "coll_net.h"
#include "enqueue.h"
#include "graph.h"
#include "argcheck.h"
#include "tuner.h"
#include "ras.h"
#include "profiler.h"
#include "mnmtl.h"
#include <fcntl.h>
#include <string.h>
#include <strings.h>
#include <errno.h>
#include <assert.h>
#include <dlfcn.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <unistd.h>
#include "param.h"
#include "mttx_payload_schemas.h"
#include "utils.h"
#include <mutex>
#include "ce_coll.h"
#include "rma/rma.h"
#include "mttx.h"
#include "env.h"
#include "mem_manager.h"
#include "gin/gin_host.h"
#include "auto_tuning.h"

#define STR2(v) #v
#define STR(v) STR2(v)

#if MUSART_VERSION >= 37320
#define MCCL_GROUP_MUSA_STREAM 0 // CGMD: MUSA 9.2,10.X Don't need to use an internal MUSA stream
#else
#define MCCL_GROUP_MUSA_STREAM 1 // CGMD: MUSA 9.0,9.1 Need to use an internal MUSA stream
#endif

const char* mcclFuncStr[MCCL_NUM_FUNCTIONS] = { "Broadcast", "Reduce", "AllGather", "ReduceScatter", "AllReduce" };
const char* mcclAlgoStr[MCCL_NUM_ALGORITHMS] = { "Tree", "Ring", "CollNetDirect", "CollNetChain", "MTLS", "MTLSTree", "PAT" };
const char* mcclProtoStr[MCCL_NUM_PROTOCOLS] = { "LL", "LL128", "Simple" };

MCCL_PARAM(GroupMusaStream, "GROUP_MUSA_STREAM", MCCL_GROUP_MUSA_STREAM);

MCCL_PARAM(CheckPointers, "CHECK_POINTERS", 0);
MCCL_PARAM(CommBlocking, "COMM_BLOCKING", MCCL_CONFIG_UNDEF_INT);
MCCL_PARAM(RuntimeConnect, "RUNTIME_CONNECT", 1);
MCCL_PARAM(WinEnable, "WIN_ENABLE", 1);
MCCL_PARAM(CollnetEnable, "COLLNET_ENABLE", MCCL_CONFIG_UNDEF_INT);
MCCL_PARAM(CtaPolicy, "CTA_POLICY", MCCL_CONFIG_UNDEF_INT);
MCCL_PARAM(MtlsChannels, "MTLS_NCHANNELS", MCCL_CONFIG_UNDEF_INT);
MCCL_PARAM(SetCpuStackSize, "SET_CPU_STACK_SIZE", 1);

extern int64_t mcclParamSingleProcMemRegEnable();

static mcclResult_t commReclaim(mcclComm_t comm);

// GDRCOPY support: Off by default
MCCL_PARAM(GdrCopyEnable, "GDRCOPY_ENABLE", 0);

// GDRCOPY support
gdr_t mcclGdrCopy = NULL;

mcclResult_t initGdrCopy() {
  if (mcclParamGdrCopyEnable() == 1) {
    mcclGdrCopy = mcclGdrInit();
  }
  return mcclSuccess;
}

// The default Linux stack size (8MB) is safe.
#define SAFE_STACK_SIZE (8192*1024)

static mcclResult_t setCpuStackSize() {
  if (mcclParamSetCpuStackSize() != 0) {
    // Query the stack size used for newly launched threads.
    pthread_attr_t attr;
    size_t stackSize;
    PTHREADCHECK(pthread_attr_init(&attr), "pthread_attr_init");
    PTHREADCHECK(pthread_attr_getstacksize(&attr, &stackSize), "pthread_attr_getstacksize");

    if (stackSize < SAFE_STACK_SIZE) {
      // GNU libc normally uses RLIMIT_STACK as the default pthread stack size, unless it's set to "unlimited" --
      // in that case a fallback value of 2MB (!) is used.

      // Query the actual resource limit so that we can distinguish between the settings of 2MB and unlimited.
      struct rlimit stackLimit;
      char buf[30];
      SYSCHECK(getrlimit(RLIMIT_STACK, &stackLimit), "getrlimit");
      if (stackLimit.rlim_cur == RLIM_INFINITY)
        strcpy(buf, "unlimited");
      else
        snprintf(buf, sizeof(buf), "%ldKB", stackLimit.rlim_cur/1024);
      INFO(MCCL_INIT|MCCL_ENV, "Stack size limit (%s) is unsafe; will use %dKB for newly launched threads",
           buf, SAFE_STACK_SIZE/1024);

      // Change the default pthread stack size (via a nonportable API, which will become necessary if we switch
      // to C++ threads).
      PTHREADCHECK(pthread_attr_setstacksize(&attr, SAFE_STACK_SIZE), "pthread_attr_setstacksize");
      PTHREADCHECK(pthread_setattr_default_np(&attr), "pthread_setattr_default_np");
    }

    PTHREADCHECK(pthread_attr_destroy(&attr), "pthread_attr_destroy");
  }

  return mcclSuccess;
}

static mcclResult_t initResult = mcclSuccess;
static std::once_flag initOnceFlag;

static void initOnceFunc() {
  setCpuStackSize();
  initGdrCopy();
  // Always initialize bootstrap network
  MCCLCHECKGOTO(bootstrapNetInit(), initResult, exit);

  initNvtxRegisteredEnums();
exit:;
}

static mcclResult_t mcclInit() {
  std::call_once(initOnceFlag, initOnceFunc);
  return initResult;
}

static mcclResult_t envInitResult = mcclSuccess;
static std::once_flag envInitOnceFlag;

static void envInitOnceFunc() {
  MCCLCHECKGOTO(mcclEnvPluginInit(), envInitResult, exit);
exit:;
}

mcclResult_t mcclInitEnv() {
  std::call_once(envInitOnceFlag, envInitOnceFunc);
  return envInitResult;
}

MCCL_API(mcclResult_t, mcclGetVersion, int* version);
mcclResult_t mcclGetVersion(int* version) {
  if (version == NULL) return mcclInvalidArgument;
  *version = MCCL_VERSION_CODE;
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclGetUniqueId, mcclUniqueId* out);
mcclResult_t mcclGetUniqueId(mcclUniqueId* out) {
  MCCLCHECK(mcclInitEnv());
  MCCLCHECK(mcclInit());
  MCCLCHECK(PtrCheck(out, "GetUniqueId", "out"));
  struct mcclBootstrapHandle handle;
  MCCLCHECK(bootstrapGetUniqueId(&handle, NULL));
  // mcclUniqueId and bootstrapHandle don't have the same size and alignment
  // reset to 0 to avoid undefined data
  memset(out, 0, sizeof(*out));
  // copy to avoid alignment mismatch
  memcpy(out, &handle, sizeof(handle));
  TRACE_CALL("mcclGetUniqueId(0x%llx)", (unsigned long long)getHash(out->internal, MCCL_UNIQUE_ID_BYTES));
  return mcclSuccess;
}

// Prevent compiler from optimizing out these operations
#ifdef __clang__
#define MCCL_NO_OPTIMIZE __attribute__((optnone))
#else
#define MCCL_NO_OPTIMIZE __attribute__((optimize("O0")))
#endif

void MCCL_NO_OPTIMIZE commPoison(mcclComm_t comm) {
  // Important that this does not trash intraComm0.
  comm->rank = comm->musaDev = comm->busId = comm->nRanks = -1;
  comm->startMagic = comm->endMagic = 0;
}

#undef MCCL_NO_OPTIMIZE


static mcclResult_t mcclDestructorFnFree(struct mcclDestructor* dtor) {
  free(dtor->obj);
  return mcclSuccess;
}
void mcclCommPushFree(struct mcclComm* comm, void* obj) {
  struct mcclDestructor* dtor = mcclMemoryStackAlloc<struct mcclDestructor>(&comm->memPermanent);
  dtor->fn = mcclDestructorFnFree;
  dtor->obj = obj;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static mcclResult_t mcclDestructorFnMusaFree(struct mcclDestructor* dtor) {
  MCCLCHECK(mcclMusaFree(dtor->obj));
  return mcclSuccess;
}
void mcclCommPushMusaFree(struct mcclComm* comm, void* obj) {
  struct mcclDestructor* dtor = mcclMemoryStackAlloc<struct mcclDestructor>(&comm->memPermanent);
  dtor->fn = mcclDestructorFnMusaFree;
  dtor->obj = obj;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static mcclResult_t mcclDestructorFnMusaHostFree(struct mcclDestructor* dtor) {
  MCCLCHECK(mcclMusaHostFree(dtor->obj));
  return mcclSuccess;
}
void mcclCommPushMusaHostFree(struct mcclComm* comm, void* obj) {
  struct mcclDestructor* dtor = mcclMemoryStackAlloc<struct mcclDestructor>(&comm->memPermanent);
  dtor->fn = mcclDestructorFnMusaHostFree;
  dtor->obj = obj;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static mcclResult_t mcclDestructorFnMusaGdrFree(struct mcclDestructor* dtor) {
  MCCLCHECK(mcclGdrMusaFree(dtor->obj));
  return mcclSuccess;
}
void mcclCommPushMusaGdrFree(struct mcclComm* comm, void* handle) {
  struct mcclDestructor* dtor = mcclMemoryStackAlloc<struct mcclDestructor>(&comm->memPermanent);
  dtor->fn = mcclDestructorFnMusaGdrFree;
  dtor->obj = handle;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static mcclResult_t commFree(mcclComm_t comm) {
  int abort = 0;
  /* commFree() should not involve any sync among ranks. */
  if (comm == NULL)
    return mcclSuccess;

  INFO(MCCL_INIT, "commFree START comm %p rank %d", comm, comm->rank);
  int sharedResRefCount = 0;
  if (comm->sharedRes) {
    sharedResRefCount = mcclAtomicRefCountDecrement(&comm->sharedRes->refCount);
    INFO(MCCL_INIT, "commFree sharedRes comm %p rank %d refCount %d", comm, comm->rank, sharedResRefCount);
    if (sharedResRefCount == 0) {
      // GIN Proxy progress walks queues and completion indices owned by the RMA
      // context. Stop and join it before any RMA resource is released.
      MCCLCHECK(mcclGinFinalize(comm));
    }
  }
  MCCLCHECK(mcclRmaCommFreeResources(comm));
  MCCLCHECK(mcclRasCommFini(comm));

  /* in commReclaim, we have guaranteed only last rank which calls mcclCommDestroy() will
   * free all intra-process communicators; therefore, we only need to focus on local
   * resource cleanup in commFree(). */
  if (comm->proxyState && comm->proxyRefCountOld == 0 && comm->proxyState->thread) {
    PTHREADCHECK(pthread_join(comm->proxyState->thread, nullptr), "pthread_join");
    if (comm->proxyState->threadUDS) {
      // UDS support
      PTHREADCHECK(pthread_join(comm->proxyState->threadUDS, nullptr), "pthread_join");
    }
  }

  MCCLCHECK(mcclMemManagerDestroy(comm));

  if (comm->memPool) MUSACHECK(musaMemPoolDestroy(comm->memPool));

  delete[] comm->userRedOps;

  free(comm->connectSend);
  free(comm->connectRecv);

  free(comm->peerInfo);
  if (comm->topo)
    mcclTopoFree(comm->topo);
  if (comm->nodeRanks) {
    for (int n=0; n<comm->nNodes; n++) free(comm->nodeRanks[n].localRankToRank);
    free(comm->nodeRanks);
  }
  free(comm->rankToNode);
  free(comm->rankToLocalRank);
  free(comm->collNetHeads);
  free(comm->clique.ranks);

  if (comm->bootstrap)
    MCCLCHECK(bootstrapClose(comm->bootstrap));

  for (int channel=0; channel<MAXCHANNELS; channel++)
    MCCLCHECK(freeChannel(comm->channels+channel, comm->nRanks, 1, comm->localRanks));

  if (comm->sharedRes && sharedResRefCount == 0) {
    for (int c=0; c<MAXCHANNELS; c++) {
      if (comm->sharedRes->peers[c]) free(comm->sharedRes->peers[c]);
      if (comm->sharedRes->devPeers[c]) mcclMusaFree(comm->sharedRes->devPeers[c]);
    }
    free(comm->sharedRes->tpRankToLocalRank);
    MCCLCHECK(mcclStrongStreamDestruct(&comm->sharedRes->hostStream));
    MCCLCHECK(mcclStrongStreamDestruct(&comm->sharedRes->deviceStream));
    MUSACHECK(musaEventDestroy(comm->sharedRes->launchEvent));
    MUSACHECK(musaEventDestroy(comm->sharedRes->scratchEvent));
    MCCLCHECK(mcclProxyDestroy(comm));
    free(comm->sharedRes);
  }

  if (comm->mtlsSupport) MCCLCHECK(mcclMtlsFree(comm));

  struct mcclDestructor* dtor = comm->destructorHead;
  while (dtor != nullptr) {
    MCCLCHECK(dtor->fn(dtor));
    dtor = dtor->next;
  }

  mcclMemoryStackDestruct(&comm->memScoped);
  mcclMemoryStackDestruct(&comm->memPermanent);

  abort = *comm->abortFlag;
  if (mcclAtomicRefCountDecrement(comm->abortFlagRefCount) == 0) {
    free(comm->abortFlag);
    MCCLCHECK(mcclMusaHostFree((void*)comm->abortFlagDev));
    free(comm->abortFlagRefCount);
  }
  free((void*)comm->config.netName);

  free(comm->topParentRanks);
  free(comm->topParentLocalRanks);
  free(comm->gproxyConn);

  MCCLCHECK(mcclRegCleanup(comm));

  INFO(MCCL_INIT,"comm %p rank %d nranks %d musaDev %d busId %lx - %s COMPLETE", comm, comm->rank, comm->nRanks, comm->musaDev, comm->busId, abort ? "Abort" : "Destroy");

  commPoison(comm); // poison comm before free to avoid comm reuse.
  MCCLCHECK(mcclProfilerPluginFinalize(comm));
  if (sharedResRefCount == 0) {
    MCCLCHECK(mcclNetFinalize(comm));
    MCCLCHECK(mcclRmaBackendFinalize(comm));
  }
  mcclMusaContextDrop(comm->context);
  free(comm);

  return mcclSuccess;
}

MCCL_PARAM(DisableGraphHelper, "GRAPH_HELPER_DISABLE", 0);
// GDRCOPY support: FIFO_ENABLE when enabled locates a workFifo in MUSA memory
MCCL_PARAM(GdrCopyFifoEnable, "GDRCOPY_FIFO_ENABLE", 1);
#define MCCL_WORK_FIFO_BYTES_DEFAULT (1<<20)
MCCL_PARAM(WorkFifoBytes, "WORK_FIFO_BYTES", MCCL_WORK_FIFO_BYTES_DEFAULT);
MCCL_PARAM(WorkArgsBytes, "WORK_ARGS_BYTES", INT64_MAX);
enum mcclLaunchMode mcclParamLaunchMode;

MCCL_PARAM(DmaBufEnable, "DMABUF_ENABLE", 1);

// Detect DMA-BUF support
static mcclResult_t dmaBufSupported(struct mcclComm* comm) {
  if (mcclParamDmaBufEnable() == 0 || comm->mcclNet->regMrDmaBuf == NULL || mcclMusaLibraryInit() != mcclSuccess) return mcclInternalError;
#if MUSA_VERSION >= 30100
  int flag = 0;
  MUdevice dev;
  int musaDriverVersion;
  MUSACHECK(musaDriverGetVersion(&musaDriverVersion));
  if (MUPFN(muDeviceGet) == NULL || musaDriverVersion < 11070) return mcclInternalError;
  MUCHECK(muDeviceGet(&dev, comm->musaDev));
  // Query device to see if DMA-BUF support is available
  (void) MUPFN(muDeviceGetAttribute(&flag, MU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, dev));
  if (flag == 0) return mcclInternalError;

  // Try if sub allocation DMA-BUF export is available (Wait support for SW-56197)
  MUdeviceptr ptr, exportedPtr;
  int fd;
  MUPFN(muMemAlloc(&ptr, MCCL_REC_PAGE_SIZE));

  // Use the sub allocated pointer to simulate unaligned buffer export scenario
  exportedPtr = ((ptr + MEM_ALIGN - 1) & ~(MEM_ALIGN - 1)) + MEM_ALIGN;
  MUresult status = MUPFN(muMemGetHandleForAddressRange(&fd, exportedPtr, MEM_ALIGN, MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
  MUPFN(muMemFree(ptr));
  if (status != MUSA_SUCCESS || fd < 0) return mcclInternalError;
  close(fd);

  return mcclSuccess;
#endif
  return mcclInternalError;
}

mcclResult_t mcclCommEnsureReady(mcclComm_t comm) {
  /* comm must be ready, or error will be reported */
  mcclResult_t ret = mcclSuccess;
  if (__atomic_load_n(comm->abortFlag, __ATOMIC_ACQUIRE)) {
    mcclGroupJobAbort(comm->groupJob);
  } else {
    MCCLCHECK(mcclCommGetAsyncError(comm, &ret));
    if (ret == mcclInProgress) {
      WARN("Attempt to use communicator before the previous operation returned mcclSuccess");
      ret = mcclInvalidArgument;
      goto exit;
    }
    /* if ret is not mcclInProgress, we just keep it. */
  }

exit:
  return ret;
}

static mcclResult_t commAlloc(struct mcclComm* comm, struct mcclComm* parent, int ndev, int rank) {
  if (ndev < 1) {
    WARN("invalid device count (%d) requested", ndev);
    return mcclInvalidArgument;
  }
  if (rank >= ndev || rank < 0) {
    WARN("rank %d exceeds ndev=%d", rank, ndev);
    return mcclInvalidArgument;
  }

  mcclMemoryStackConstruct(&comm->memPermanent);
  mcclMemoryStackConstruct(&comm->memScoped);
  comm->destructorHead = nullptr;
  comm->rank = rank;
  comm->nRanks = ndev;
  comm->p2pMaxPeers = mcclTuning::resolveMaxP2pPeers(ndev, comm->config.maxP2pPeers);
  comm->rmaState.rmaPluginIndex = -1;

  if (parent == NULL || !parent->shareResources) {
    struct mcclSharedResources* sharedRes = NULL;
    MCCLCHECK(mcclCalloc(&sharedRes, 1));
    /* most of attributes are assigned later in initTransportsRank(). */
    sharedRes->owner = comm;
    sharedRes->tpNRanks = comm->nRanks;
    MCCLCHECK(mcclCalloc(&sharedRes->tpRankToLocalRank, comm->nRanks));
    MCCLCHECK(mcclStrongStreamConstruct(&sharedRes->deviceStream));
    MCCLCHECK(mcclStrongStreamConstruct(&sharedRes->hostStream));
    MUSACHECK(musaEventCreateWithFlags(&sharedRes->launchEvent, musaEventDisableTiming));
    MUSACHECK(musaEventCreateWithFlags(&sharedRes->scratchEvent, musaEventDisableTiming));
    comm->sharedRes = sharedRes;
    sharedRes->refCount = 1;
    MCCLCHECK(mcclNetInit(comm));
    MCCLCHECK(mcclRmaBackendInit(comm));
  } else {
    comm->sharedRes = parent->sharedRes;
    mcclAtomicRefCountIncrement(&parent->sharedRes->refCount);
    MCCLCHECK(mcclNetInitFromParent(comm, parent));
    MCCLCHECK(mcclRmaBackendInitFromParent(comm, parent));
  }

  INFO(MCCL_INIT, "Using network %s", comm->mcclNet->name);

  if (parent && parent->shareResources) {
    if (parent->mcclNet != comm->mcclNet) {
      WARN("Split shares resources, but parent comm netName %s is different from child comm netName %s", parent->mcclNet->name, comm->mcclNet->name);
      return mcclInvalidUsage;
    }
  }
  // Try to create a MUSA object right away. If there is something wrong with
  // the device we're on (failure cause #1) , better know it early.
  MUSACHECK(musaGetDevice(&comm->musaDev));

  MCCLCHECK(mcclMusaContextTrack(&comm->context));

  MCCLCHECK(getBusId(comm->musaDev, &comm->busId));
  mtmlDevice_t mtmlDev;
  char busId[MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
  MCCLCHECK(int64ToBusId(comm->busId, busId));
  MCCLCHECK(mcclMtmlDeviceGetHandleByPciBusId(busId, &mtmlDev));
  MCCLCHECK(mcclMtmlDeviceGetIndex(mtmlDev, (unsigned int*)&comm->mtmlDev));

  comm->compCap = mcclMusaCompCap();
  TRACE(MCCL_INIT,"comm %p rank %d nranks %d musaDev %d busId %lx compCap %d", comm, rank, ndev, comm->musaDev, comm->busId, comm->compCap);

  comm->checkPointers = mcclParamCheckPointers() == 1 ? true : false;
  comm->dmaBufSupport = (dmaBufSupported(comm) == mcclSuccess) ? true : false;

  INFO(MCCL_INIT, "DMA-BUF is %s on GPU device %d", comm->dmaBufSupport ? "available" : "not available", comm->musaDev);

  memset(comm->collNetSupportMatrix, 0, sizeof(comm->collNetSupportMatrix));

  mcclMemoryPoolConstruct(&comm->memPool_mcclKernelPlan);
  mcclMemoryPoolConstruct(&comm->memPool_mcclProxyOp);

  for (int i = 0; i < mcclGroupTaskTypeNum; i++) {
    comm->groupNext[i] = reinterpret_cast<struct mcclComm*>(0x1);
  }
  comm->preconnectNext = reinterpret_cast<struct mcclComm*>(0x1);

  static_assert(MAXCHANNELS <= sizeof(*comm->connectSend)*8, "comm->connectSend must have enough bits for all channels");
  static_assert(MAXCHANNELS <= sizeof(*comm->connectRecv)*8, "comm->connectRecv must have enough bits for all channels");
  MCCLCHECK(mcclCalloc(&comm->connectSend, comm->nRanks));
  MCCLCHECK(mcclCalloc(&comm->connectRecv, comm->nRanks));

  // Mark channels as non initialized.
  for (int c=0; c < MAXCHANNELS; c++) comm->channels[c].id = -1;

  if (comm->topParentRanks == NULL) {
    MCCLCHECK(mcclCalloc(&comm->topParentRanks, comm->nRanks));
    for (int i = 0; i < comm->nRanks; ++i)
      comm->topParentRanks[i] = i;
  }

  mcclIntruQueueMpscConstruct(&comm->callbackQueue);
  mcclIntruQueueConstruct(&comm->legacyRegCleanupQueue);
  mcclIntruQueueConstruct(&comm->ceInitTaskQueue);

  comm->regCache.pageSize = sysconf(_SC_PAGESIZE);

  do {
    musaMemPoolProps props = {};
    props.allocType = musaMemAllocationTypePinned;
    props.handleTypes = musaMemHandleTypeNone;
    props.location.type = musaMemLocationTypeDevice;
    props.location.id = comm->musaDev;
    MUSACHECK(musaMemPoolCreate(&comm->memPool, &props));
    uint64_t releaseThreshold = ~uint64_t(0);
    MUSACHECK(musaMemPoolSetAttribute(comm->memPool, musaMemPoolAttrReleaseThreshold, &releaseThreshold));
  } while (0);

  mcclIntruQueueConstruct(&comm->eventCallbackQueue);

  return mcclSuccess;
}

static mcclResult_t devCommSetup(mcclComm_t comm) {
  mcclResult_t ret = mcclSuccess;
  int nRanks = comm->nRanks;
  struct mcclKernelCommAndChannels tmpCommAndChans;
  struct mcclKernelCommAndChannels *devCommAndChans = NULL;
  struct mcclMtmlCCStatus ccStatus;
  bool ccEnable;
  musaStream_t deviceStream;

  memset(&tmpCommAndChans, '\0', sizeof(tmpCommAndChans));
  MCCLCHECKGOTO(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream), ret, fail);
  MCCLCHECKGOTO(mcclMusaCallocAsync(&devCommAndChans, 1, deviceStream), ret, fail);
  mcclCommPushMusaFree(comm, devCommAndChans);
  MCCLCHECKGOTO(mcclMusaCallocAsync(&tmpCommAndChans.comm.rankToLocalRank, comm->nRanks, deviceStream), ret, fail);
  mcclCommPushMusaFree(comm, tmpCommAndChans.comm.rankToLocalRank);
  MCCLCHECKGOTO(mcclMusaMemcpyAsync(tmpCommAndChans.comm.rankToLocalRank, comm->rankToLocalRank, comm->nRanks, deviceStream), ret, fail);
  comm->devComm = &devCommAndChans->comm;
  tmpCommAndChans.comm.rank = comm->rank;
  tmpCommAndChans.comm.nRanks = nRanks;
  tmpCommAndChans.comm.node = comm->node;
  tmpCommAndChans.comm.nNodes = comm->nNodes;
  tmpCommAndChans.comm.abortFlag = comm->abortFlagDev;
  tmpCommAndChans.comm.isAllMtlink = comm->isAllMtlink;
  for (int p=0; p < MCCL_NUM_PROTOCOLS; p++) {
    tmpCommAndChans.comm.buffSizes[p] = comm->buffSizes[p];
  }
  tmpCommAndChans.comm.p2pChunkSize = comm->p2pChunkSize;
  tmpCommAndChans.comm.channels = &devCommAndChans->channels[0];

  comm->workArgsBytes = std::min<size_t>(mcclParamWorkArgsBytes(), mcclMaxKernelArgsSize(comm->musaArch));

  memset(&ccStatus, 0, sizeof(ccStatus));
  ccEnable = (mcclSuccess == mcclMtmlGetCCStatus(&ccStatus)) && (ccStatus.CCEnabled || ccStatus.multiGpuProtectedPCIE || ccStatus.multiGpuMTLE);
  if (ccEnable) {
    comm->workFifoBytes = 0;
  } else {
    comm->workFifoBytes = mcclParamWorkFifoBytes();
    if (0 != (comm->workFifoBytes & (comm->workFifoBytes-1))) {
      WARN("MCCL_WORK_FIFO_BYTES=%d is being ignored because it is not a power of 2.", comm->workFifoBytes);
      comm->workFifoBytes = MCCL_WORK_FIFO_BYTES_DEFAULT;
    }
    comm->workFifoBytes = std::min(comm->workFifoBytes, 1u<<30);
  }

  if (comm->rank == 0) {
    INFO(MCCL_INIT, "CC %s, workFifoBytes %d", ccEnable ? "On" : "Off", comm->workFifoBytes);
  }

  if (mcclGdrCopy != NULL && mcclParamGdrCopyFifoEnable() == 1) {
    // The workFifoBuf lives in GDR mapped MUSA memory.
    MCCLCHECKGOTO(mcclGdrMusaCalloc(&comm->workFifoBuf, &comm->workFifoBufDev, comm->workFifoBytes, &comm->workFifoBufGdrHandle), ret, fail);
    mcclCommPushMusaGdrFree(comm, comm->workFifoBufGdrHandle);
  } else {
    // The workFifoBuf lives in musaHost memory.
    comm->workFifoBufGdrHandle = nullptr;
    MCCLCHECKGOTO(mcclMusaHostCalloc(&comm->workFifoBuf, comm->workFifoBytes), ret, fail);
    mcclCommPushMusaHostFree(comm, comm->workFifoBuf);
    comm->workFifoBufDev = comm->workFifoBuf;
  }

  comm->workFifoProduced = 0;
  comm->workFifoProducedLastRecorded = 0;
  comm->workFifoConsumed = 0;

  // Alloc profiler counters for the kernel
  MCCLCHECKGOTO(mcclMusaHostCalloc(&comm->profiler.workStarted, MAXCHANNELS), ret, fail);
  MCCLCHECKGOTO(mcclMusaHostCalloc(&comm->profiler.workCompleted, MAXCHANNELS), ret, fail);
  tmpCommAndChans.comm.workStarted = comm->profiler.workStarted;
  tmpCommAndChans.comm.workCompleted = comm->profiler.workCompleted;
  mcclCommPushMusaHostFree(comm, comm->profiler.workStarted);
  mcclCommPushMusaHostFree(comm, comm->profiler.workCompleted);

  if (comm->collNetDenseToUserRank != nullptr) {
    MCCLCHECKGOTO(mcclMusaCallocAsync(&tmpCommAndChans.comm.collNetDenseToUserRank, nRanks, deviceStream), ret, fail);
    mcclCommPushMusaFree(comm, tmpCommAndChans.comm.collNetDenseToUserRank);
    MCCLCHECKGOTO(mcclMusaMemcpyAsync(tmpCommAndChans.comm.collNetDenseToUserRank, comm->collNetDenseToUserRank, nRanks, deviceStream), ret, fail);
  }

  for (int c=0; c < MAXCHANNELS; c++) {
    tmpCommAndChans.channels[c].peers = comm->channels[c].devPeers;
    tmpCommAndChans.channels[c].ring = comm->channels[c].ring;
    tmpCommAndChans.channels[c].ring.userRanks = comm->channels[c].devRingUserRanks;
    tmpCommAndChans.channels[c].tree = comm->channels[c].tree;
    tmpCommAndChans.channels[c].collnetChain = comm->channels[c].collnetChain;
    tmpCommAndChans.channels[c].collnetDirect = comm->channels[c].collnetDirect;
    tmpCommAndChans.channels[c].mtls = comm->channels[c].mtls;

    if (comm->channels[c].ring.userRanks != nullptr) {
      MCCLCHECKGOTO(mcclMusaMemcpyAsync(tmpCommAndChans.channels[c].ring.userRanks, comm->channels[c].ring.userRanks, nRanks, deviceStream), ret, fail);
    }
  }

  MCCLCHECKGOTO(mcclMusaMemcpyAsync(devCommAndChans, &tmpCommAndChans, 1, deviceStream), ret, fail);
exit:
  MCCLCHECK(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false));
  MCCLCHECK(mcclStrongStreamSynchronize(&comm->sharedRes->deviceStream));
  return ret;
fail:
  goto exit;
}

// Pre-process the string so that running "strings" on the lib can quickly reveal the version.
#define VERSION_STRING "MCCL version " STR(MCCL_MAJOR) "." STR(MCCL_MINOR) "." STR(MCCL_PATCH) MCCL_SUFFIX "+musa" STR(MUSA_MAJOR) "." STR(MUSA_MINOR)
static void showVersion() {
  if (mcclDebugLevel == MCCL_LOG_VERSION || mcclDebugLevel == MCCL_LOG_WARN) {
    VERSION("%s", VERSION_STRING);
  } else {
    INFO(MCCL_ALL,"%s", VERSION_STRING);
  }
}

MCCL_PARAM(MNMTLUUID, "MNMTL_UUID", -1);
MCCL_PARAM(MNMTLCliqueId, "MNMTL_CLIQUE_ID", -1);

static mcclResult_t fillInfo(struct mcclComm* comm, struct mcclPeerInfo* info, uint64_t commHash) {
  musaDeviceProp prop;
  info->rank = comm->rank;
  info->musaDev = comm->musaDev;
  info->mtmlDev = comm->mtmlDev;
  MCCLCHECK(mcclGetVersion(&info->version));
  info->hostHash=getHostHash()+commHash;
  info->pidHash=getPidHash()+commHash;
  info->muMemSupport = mcclMuMemEnable();
  MUSACHECK(musaGetDeviceProperties(&prop, comm->musaDev));
  info->totalGlobalMem = ROUNDUP(prop.totalGlobalMem, (1L << 32));

  // Get the device MAJOR:MINOR of /dev/shm so we can use that
  // information to decide whether we can use SHM for inter-process
  // communication in a container environment
  struct stat statbuf;
  SYSCHECK(stat("/dev/shm", &statbuf), "stat");
  info->shmDev = statbuf.st_dev;

  info->busId = comm->busId;

  MCCLCHECK(mcclGpuGdrSupport(comm, &info->gdrSupport));
  info->comm = comm;
  info->musaCompCap = comm->minCompCap = comm->maxCompCap = comm->compCap;
  info->supportedGinType = static_cast<mcclGinType_t>(comm->sharedRes->ginState.ginType);
  MCCLCHECK(mcclTopoCheckCrossNicSupport(&info->crossNicSupport));

  // MNMTL support
  {
    // MNMTL: Request the fabric UUID and partition info
    char busId[MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
    mtmlDevice_t mtmlDev;
    MCCLCHECK(int64ToBusId(info->busId, busId));
    MCCLCHECK(mcclMtmlDeviceGetHandleByPciBusId(busId, &mtmlDev));
    info->fabricInfo.state = MTML_GPU_FABRIC_STATE_NOT_SUPPORTED;
    (void) mcclMtmlDeviceGetGpuFabricInfoV(mtmlDev, &info->fabricInfo, busId);
    if (info->fabricInfo.state != MTML_GPU_FABRIC_STATE_NOT_SUPPORTED) {
      unsigned long uuid0 = 0;
      unsigned long uuid1 = 0;
      if (mcclParamMNMTLUUID() != -1) {
        unsigned long temp_uuid0 = (unsigned long)mcclParamMNMTLUUID();
        unsigned long temp_uuid1 = (unsigned long)mcclParamMNMTLUUID();
        memcpy(info->fabricInfo.clusterUuid, &temp_uuid0, sizeof(temp_uuid0));
        memcpy(info->fabricInfo.clusterUuid + sizeof(temp_uuid0), &temp_uuid1, sizeof(temp_uuid1));
      }
      memcpy(&uuid0, info->fabricInfo.clusterUuid, sizeof(uuid0));
      memcpy(&uuid1, info->fabricInfo.clusterUuid + sizeof(uuid0), sizeof(uuid1));
      if (mcclParamMNMTLCliqueId() == -2) {
        mtmlPlatformInfo_t platformInfo = { 0 };
        MCCLCHECK(mcclMtmlDeviceGetPlatformInfo(mtmlDev, &platformInfo));
        INFO(MCCL_INIT, "MNMTL rack serial %s slot %d tray %d hostId %d peerType %d moduleId %d",
             platformInfo.chassisSerialNumber, platformInfo.slotNumber, platformInfo.trayIndex,
             platformInfo.hostId, platformInfo.peerType, platformInfo.moduleId);
        // Use a hash of the Rack serial number to partition the MTLD clique
        info->fabricInfo.cliqueId = getHash(platformInfo.chassisSerialNumber, sizeof(platformInfo.chassisSerialNumber));
      } else if (mcclParamMNMTLCliqueId() != -1) info->fabricInfo.cliqueId = mcclParamMNMTLCliqueId();
      INFO(MCCL_INIT, "MNMTL busId 0x%lx fabric UUID %lx.%lx cliqueId 0x%x state %d healthMask 0x%x",
           info->busId,
           uuid0, uuid1,
           info->fabricInfo.cliqueId, info->fabricInfo.state, info->fabricInfo.healthMask);
    }
  }

  return mcclSuccess;
}

static mcclResult_t setupChannel(struct mcclComm* comm, int channelId, int rank, int nranks, int* ringRanks) {
  TRACE(MCCL_INIT, "rank %d nranks %d", rank, nranks);
  MCCLCHECK(initChannel(comm, channelId));

  struct mcclRing* ring = &comm->channels[channelId].ring;
  // Find our ring-distance from rank zero and reorganize ranks to start with rank.
  int ixZero=0, ixRank=0;
  for (int i=0; i < nranks; i++) {
    if (ringRanks[i] == 0) ixZero = i;
    if (ringRanks[i] == rank) ixRank = i;
  }
  ring->index = (ixRank-ixZero + nranks)%nranks;
  for (int i=0; i<nranks; i++) {
    ring->userRanks[i] = ringRanks[(i+ixRank)%nranks];
  }
  return mcclSuccess;
}

#define DEFAULT_LL_BUFFSIZE (MCCL_LL_LINES_PER_THREAD*MCCL_LL_MAX_NTHREADS*MCCL_STEPS*sizeof(union mcclLLFifoLine))
// TODO: need support LL128 and set DEFAULT_LL128_BUFFSIZE 
//#define DEFAULT_LL128_BUFFSIZE (MCCL_LL128_ELEMS_PER_THREAD*MCCL_LL128_MAX_NTHREADS*MCCL_STEPS*sizeof(uint64_t))
#define DEFAULT_LL128_BUFFSIZE 0 
#define DEFAULT_BUFFSIZE mcclTuning::DefaultSimpleBuffer
MCCL_PARAM(BuffSize, "BUFFSIZE", -2);
MCCL_PARAM(LlBuffSize, "LL_BUFFSIZE", -2);
MCCL_PARAM(Ll128BuffSize, "LL128_BUFFSIZE", -2);

MCCL_PARAM(P2pNetChunkSize, "P2P_NET_CHUNKSIZE", (1 << 21)); /* 2048 kB */
MCCL_PARAM(P2pPciChunkSize, "P2P_PCI_CHUNKSIZE", (1 << 17)); /* 128 kB */
MCCL_PARAM(P2pMtlChunkSize, "P2P_MTL_CHUNKSIZE", (1 << 22)); /* 4096 kB */
// Dense AllToAll reads its source through the peer's local SIMPLE FIFO. A
// larger dedicated chunk/FIFO overlaps that copy with the MTLink read, while
// keeping the general collective buffers (and MCCL_BUFFSIZE) unchanged.
MCCL_PARAM(P2pAlltoallChunkSize, "P2P_ALLTOALL_CHUNKSIZE", (1 << 23)); /* 8192 kB */
MCCL_PARAM(P2pAlltoallFifoSize, "P2P_ALLTOALL_FIFO_SIZE", (64 << 20)); /* 64 MiB */

extern int64_t mcclParamP2pReadEnable();

static mcclResult_t computeBuffSizes(struct mcclComm* comm) {
  int64_t envs[MCCL_NUM_PROTOCOLS] = { mcclParamLlBuffSize(), mcclParamLl128BuffSize(), mcclParamBuffSize() };
  int defaults[MCCL_NUM_PROTOCOLS] = { DEFAULT_LL_BUFFSIZE, DEFAULT_LL128_BUFFSIZE, DEFAULT_BUFFSIZE };

  for (int p=0; p<MCCL_NUM_PROTOCOLS; p++) {
    comm->buffSizes[p] = envs[p] != -2 ? envs[p] : defaults[p];
  }

  comm->buffSizes[MCCL_PROTO_SIMPLE] = mcclTuning::simpleBuffer(envs[MCCL_PROTO_SIMPLE]);
  if (comm->buffSizes[MCCL_PROTO_SIMPLE] < MCCL_STEPS) {
    WARN("Invalid requested SIMPLE buffer size %ld", (long)envs[MCCL_PROTO_SIMPLE]);
    return mcclInvalidArgument;
  }
  if (comm->sharedRes->owner != comm) {
    // Reusing parent connections also reuses their physical slot strides.
    // Never infer a different capacity from the child's smaller topology.
    comm->buffSizes[MCCL_PROTO_SIMPLE] = comm->sharedRes->tpSimpleBuffSize;
    comm->autoTuning = comm->sharedRes->tpAutoTuning;
    INFO(MCCL_TUNING, "Shared communicator inherits SIMPLE capacity %d and profile %d from owner",
         comm->buffSizes[MCCL_PROTO_SIMPLE], comm->autoTuning);
  } else {
    comm->sharedRes->tpSimpleBuffSize = comm->buffSizes[MCCL_PROTO_SIMPLE];
    comm->sharedRes->tpAutoTuning = comm->autoTuning;
  }
  if (comm->buffSizes[MCCL_PROTO_SIMPLE] < MCCL_STEPS) {
    WARN("Invalid SIMPLE buffer size %d", comm->buffSizes[MCCL_PROTO_SIMPLE]);
    return mcclInvalidArgument;
  }
  // autoTuningP2p was agreed across all ranks before entering this function.
  // A rank-local override test here can give send and recv different splits.
  comm->autoTuningP2p = comm->autoTuningP2p && comm->autoTuning;

  // For multi-node 400G NET, size the communicator-level P2P buffer from the
  // SIMPLE collective buffer.  The per-operation work chunk is selected in
  // addP2pToPlan() according to the P2P API; this keeps enough buffer space
  // for SendRecv/Gather/Scatter when MCCL_BUFFSIZE is enlarged, while still
  // allowing AllToAll to use a smaller work chunk.
  // Resolve explicit values through the same environment/plugin path as the
  // parameter accessor. A raw getenv() here would miss env-plugin values.
  const char* explicitNetChunk = mcclGetEnv("MCCL_P2P_NET_CHUNKSIZE");
  // Split communicators inherit the owner's explicit-override state. Reading
  // each process's environment independently would make their policy drift.
  comm->p2pChunkSizeExplicit = comm->sharedRes->owner == comm
      ? explicitNetChunk != nullptr
      : comm->sharedRes->tpP2pChunkSizeExplicit;
  comm->p2pChunkSize = mcclTuning::p2pBufferChunk(
      {comm->nNodes, comm->nRanks, comm->maxNetBw}, comm->isAllMtlink,
      comm->buffSizes[MCCL_PROTO_SIMPLE], MCCL_STEPS,
      mcclParamP2pNetChunkSize(), mcclParamP2pMtlChunkSize(), mcclParamP2pPciChunkSize(),
      comm->p2pChunkSizeExplicit,
      comm->sharedRes->owner == comm ? 0 : comm->sharedRes->tpP2pChunkSize);

  if (comm->sharedRes->owner != comm) {
    /* make sure split comm p2pChunkSize won't exceed shared p2pChunkSize. */
    comm->p2pChunkSize = std::min(comm->p2pChunkSize, comm->sharedRes->tpP2pChunkSize);
  } else {
    comm->sharedRes->tpP2pChunkSize = comm->p2pChunkSize;
    comm->sharedRes->tpP2pChunkSizeExplicit = comm->p2pChunkSizeExplicit;
  }

  // Restrict the larger FIFO to the validated dense shape. CE uses a different
  // proxy pipeline and must not reserve this read-path buffer.
  comm->p2pAlltoallBufferSize = comm->p2pAlltoallChunkSize = 0;
  if (comm->sharedRes->owner != comm) {
    // sharedRes->peers[] connectors are shared by every split comm. The first
    // comm to use a connector fixes its FIFO size, so all split comms must use
    // the owner's geometry even when a child performs the first P2P operation.
    comm->p2pAlltoallBufferSize = comm->sharedRes->tpP2pAlltoallBufferSize;
    comm->p2pAlltoallChunkSize = comm->sharedRes->tpP2pAlltoallChunkSize;
  } else {
    if (comm->nNodes == 1 && comm->nRanks == 8 && comm->isAllMtlink &&
        comm->musaArch == 320 && comm->minCompCap == 32 && comm->maxCompCap == 32 &&
        !mcclP2pUsesMemcpy() && mcclParamP2pReadEnable() != 0) {
      int chunkSize = std::min<int64_t>(mcclParamP2pAlltoallChunkSize(), 8 << 20);
      // Only enlarge when this exceeds the generic P2P chunk. Sizing is
      // independent of MCCL_BUFFSIZE so an explicit 20M setting keeps the win.
      if (chunkSize > comm->p2pChunkSize) {
        comm->p2pAlltoallChunkSize = chunkSize;
        comm->p2pAlltoallBufferSize = std::max<int64_t>(chunkSize * MCCL_STEPS,
                                                         mcclParamP2pAlltoallFifoSize());
      }
    }
    comm->sharedRes->tpP2pAlltoallBufferSize = comm->p2pAlltoallBufferSize;
    comm->sharedRes->tpP2pAlltoallChunkSize = comm->p2pAlltoallChunkSize;
  }

  INFO(MCCL_INIT, "P2P Chunksize set to %d", comm->p2pChunkSize);
  if (comm->p2pChunkSize < 8) {
    WARN("Invalid P2P chunk size %d", comm->p2pChunkSize);
    return mcclInvalidArgument;
  }
  INFO(MCCL_TUNING, "Tuning capacity: profile %s SIMPLE %d P2P %d (explicit BUFFSIZE %d)",
       comm->autoTuning ? "s5000-granularity" : "legacy",
       comm->buffSizes[MCCL_PROTO_SIMPLE], comm->p2pChunkSize, envs[MCCL_PROTO_SIMPLE] != -2);
  return mcclSuccess;
}

MCCL_PARAM(GraphDumpFileRank, "GRAPH_DUMP_FILE_RANK", 0);
MCCL_PARAM(CollNetNodeThreshold, "COLLNET_NODE_THRESHOLD", 2);
MCCL_PARAM(NvbPreconnect, "NVB_PRECONNECT", 1);
MCCL_PARAM(AllocP2pNetLLBuffers, "ALLOC_P2P_NET_LL_BUFFERS", 0);

// MNMTL: Flag to indicate whether to enable Multi-Node MTLink
MCCL_PARAM(MNMTLEnable, "MNMTL_ENABLE", 2);

#define TIMER_INIT_TOTAL 0
#define TIMER_INIT_KERNELS 1
#define TIMER_INIT_BOOTSTRAP 2
#define TIMER_INIT_ALLGATHER 3
#define TIMER_INIT_TOPO 4
#define TIMER_INIT_GRAPHS 5
#define TIMER_INIT_CONNECT 6
#define TIMER_INIT_ALLOC 7
#define TIMERS_INIT_COUNT 8

extern int64_t mcclParamWinStride();

static mcclResult_t initMtlDomainInfo(struct mcclComm* comm) {
  // Initialize MTLink domain info
  comm->mtlDomainInfo.nMtlDomains = comm->nNodes;
  comm->mtlDomainInfo.minRanksPerMtlDomain = comm->minLocalRanks;
  comm->mtlDomainInfo.maxRanksPerMtlDomain = comm->maxLocalRanks;

  TRACE(MCCL_INIT, "MTLink domains: %d domains, min ranks per domain: %d, max ranks per domain: %d",
        comm->nNodes, comm->mtlDomainInfo.minRanksPerMtlDomain, comm->mtlDomainInfo.maxRanksPerMtlDomain);

  return mcclSuccess;
}

// default=2:finer groups increase nGroups, enabling more dispersed cross-group pairings in mcclP2pSchedule() for full MP parallelism & perf gain 
MCCL_PARAM(GroupSize, "P2P_SCHEDULE_GROUP_SIZE", 2);  
static mcclResult_t mcclP2pSchedule(struct mcclComm* comm) {
  struct mcclNodeRanks* nodeRanks = comm->nodeRanks;
  // For MNMTL systems, we need to split the nodes into different groups to guarantee the proper PXN aggregation factor.
  int groupSize = (comm->nNodes > 1) ? mcclParamGroupSize() : comm->maxLocalRanks;
  if (groupSize <= 0) {
    WARN("Invalid P2P_SCHEDULE_GROUP_SIZE=%d", groupSize);
    return mcclInvalidArgument;
  }
  for (int node = 0; node < comm->nNodes; node++) {
    int localRanks = nodeRanks[node].localRanks;
    if (localRanks % groupSize != 0 || localRanks < groupSize) groupSize = gcd(groupSize, nodeRanks[node].localRanks);
  }
  comm->p2pSchedGroupSize = groupSize;

  int local = comm->localRank % groupSize; // local id inside my group
  int group = comm->localRank / groupSize; // id of my group, incremented when going over the previous nodes
  int nGroups = comm->nRanks / groupSize;
  int nGroupsPow2 = pow2Up(nGroups);

  int *groupToNode, *groupToLocal;
  MCCLCHECK(mcclCalloc(&groupToNode, nGroups));  // node hosting the group
  MCCLCHECK(mcclCalloc(&groupToLocal, nGroups)); // local offset of the group
  int groupCount = 0;
  for (int n = 0; n < comm->nNodes; ++n) {
    if (0 != comm->nodeRanks[n].localRanks % groupSize) {
      WARN("nLocals = %d should be a diviser of the number of ranks in node %d = %d", groupSize, n, comm->nodeRanks[n].localRanks);
      return mcclInternalError;
    }
    int nGroupsInNode = comm->nodeRanks[n].localRanks / groupSize;
    for (int g = 0; g < nGroupsInNode; ++g) {
      groupToLocal[groupCount] = g * groupSize;
      groupToNode[groupCount] = n;
      groupCount++;
    }
    if (n < comm->node) group += nGroupsInNode;
  }
  if (groupCount != nGroups) {
    WARN("Group creation failed: %d vs %d", groupCount, nGroups);
    return mcclInternalError;
  }
  INFO(MCCL_GRAPH,"%s: group size used is %d",__func__,groupSize);

  uint32_t groupRound = 0, groupDelta = 0;
  int round = 0;
  // When enumerating peer deltas we use the quadratic formula (x*x+x)/2 mod N.
  // Since that formula only produces valid permutations when N is a pow of 2,
  // we let N = pow2Up(n) and filter out results greater-eq to n.
  // Example sequence for 16 ranks: 0, 1, 3, 6, 10, 15, 5, 12, 4, 13, 7, 2, 14, 11, 9, 8
  do {
    if (groupDelta < nGroups) { // Filter nonsensical group deltas
      int sendGroup = (group + groupDelta) % nGroups;
      int recvGroup = (group - groupDelta + nGroups) % nGroups;
      int sendNode = groupToNode[sendGroup];
      int recvNode = groupToNode[recvGroup];
      for (int delta = 0; delta < groupSize; delta++) {
        int sendLocal = groupToLocal[sendGroup] + (local + delta) % groupSize;
        int recvLocal = groupToLocal[recvGroup] + (local - delta + groupSize) % groupSize;
        comm->p2pSchedule[round].sendRank = nodeRanks[sendNode].localRankToRank[sendLocal];
        comm->p2pSchedule[round].recvRank = nodeRanks[recvNode].localRankToRank[recvLocal];
        round += 1;
      }
    }
    groupRound += 1;
    groupDelta = (groupDelta + groupRound) & (nGroupsPow2 - 1); // Quadratic update
  } while (groupRound != nGroupsPow2);

  free(groupToNode);
  free(groupToLocal);

  if (round != comm->nRanks) {
    WARN("P2p schedule creation has bugs.");
    return mcclInternalError;
  }
  return mcclSuccess;
}

static mcclResult_t initTransportsRank(struct mcclComm* comm, struct mcclComm* parent, uint64_t timers[TIMERS_INIT_COUNT]) {
  // We use 2 AllGathers
  // 1. { peerInfo, comm, compCap}
  // 2. { nChannels, graphInfo, topoRanks }
  mcclResult_t ret = mcclSuccess;
  int rank = comm->rank;
  int nranks = comm->nRanks;
  int nNodes = 1;
  cpu_set_t affinitySave;
  struct mcclTopoGraph* ringGraph = &comm->graphs[MCCL_ALGO_RING];
  struct mcclTopoGraph* treeGraph = &comm->graphs[MCCL_ALGO_TREE];
  struct mcclTopoGraph* collNetChainGraph = &comm->graphs[MCCL_ALGO_COLLNET_CHAIN];
  struct mcclTopoGraph* collNetDirectGraph = &comm->graphs[MCCL_ALGO_COLLNET_DIRECT];
  struct mcclTopoGraph* mtlsGraph = &comm->graphs[MCCL_ALGO_MTLS];
  struct mcclTopoGraph* graphs[MCCL_NUM_ALGORITHMS] = { treeGraph, ringGraph, collNetDirectGraph, collNetChainGraph, mtlsGraph, mtlsGraph, treeGraph };

  struct graphInfo {
    int pattern;
    int nChannels;
    int sameChannels;
    float bwIntra;
    float bwInter;
    int typeIntra;
    int typeInter;
    int crossNic;
  };

  struct allGatherInfo {
    struct graphInfo graphInfo[MCCL_NUM_ALGORITHMS];
    struct mcclTopoRanks topoRanks;
    int cpuArch;
    int cpuVendor;
    int localRanks;
    int allMtlink;
    int explicitCollChannels;
    int multiProcessorCount;
    float maxNetBw;
  };

  int nChannelsOrig;
  struct allGatherInfo *allGather3Data = NULL;
  struct mcclTopoRanks** allTopoRanks = NULL;
  int *nodesFirstRank = NULL, *nodesTreePatterns = NULL;
  int *rings = NULL;
  int* nvbPeers = NULL;
  struct mcclProxyConnector proxyConn;
  int* pxnPeers = NULL;
  int *topParentLocalRanks = NULL;
  int p2pLevel = -1;
  bool allRanksGinSupport = comm->sharedRes->ginState.ginType != MCCL_GIN_TYPE_NONE;
  bool globalCrossNicSupport = true;

  timers[TIMER_INIT_ALLGATHER] = clockNano();
  // AllGather1 - begin
  MCCLCHECKGOTO(mcclCalloc(&comm->peerInfo, nranks+1), ret, fail); // Extra rank to represent CollNet root
  MCCLCHECKGOTO(fillInfo(comm, comm->peerInfo+rank, comm->commHash), ret, fail);
  MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, comm->peerInfo, sizeof(struct mcclPeerInfo)), ret, fail);
  __atomic_store_n(&comm->peerInfoValid, true, __ATOMIC_RELEASE);

  comm->muMemSupport = 1;
  for (int i = 0; i < nranks; i++) {
    if (comm->peerInfo[i].version != comm->peerInfo[rank].version) {
      WARN("Mismatched MCCL version detected : rank %d version %d rank %d version %d",
           i, comm->peerInfo[i].version, rank, comm->peerInfo[rank].version);
      ret = mcclInvalidUsage;
      goto fail;
    }
    if (comm->peerInfo[i].hostHash != comm->peerInfo[rank].hostHash) nNodes++;
    if (!comm->peerInfo[i].muMemSupport) comm->muMemSupport = 0;
    allRanksGinSupport &= (comm->peerInfo[i].supportedGinType == comm->sharedRes->ginState.ginType);
    globalCrossNicSupport &= comm->peerInfo[i].crossNicSupport;
    if ((i != rank) && (comm->peerInfo[i].hostHash == comm->peerInfo[rank].hostHash) && (comm->peerInfo[i].busId == comm->peerInfo[rank].busId)) {
      WARN("Duplicate GPU detected : rank %d and rank %d both on MUSA device %lx", rank, i, comm->peerInfo[rank].busId);
      ret = mcclInvalidUsage;
      goto fail;
    }
  }
  // AllGather1 - end
  timers[TIMER_INIT_ALLGATHER] = clockNano() - timers[TIMER_INIT_ALLGATHER];

  // Check for MNMTL support
  MCCLCHECKGOTO(mcclGetUserP2pLevel(&p2pLevel), ret, fail);
  if ((nNodes > 1 && mcclParamMNMTLEnable() != 0 && p2pLevel != 0) || mcclParamMNMTLEnable() == 1) {
    MCCLCHECKGOTO(mcclMnmtlCheck(comm), ret, fail);
  }

  do {
    // Compute intra-process ranks
    int intraProcRank0 = -1, intraProcRank = -1, intraProcRanks = 0;

    comm->mtlsRegSupport = 1;
    for (int i = 0; i < nranks; i++) {
      comm->minCompCap = std::min(comm->minCompCap, comm->peerInfo[i].musaCompCap);
      comm->maxCompCap = std::max(comm->maxCompCap, comm->peerInfo[i].musaCompCap);
      if ((comm->peerInfo[i].hostHash == comm->peerInfo[rank].hostHash) &&
          (comm->peerInfo[i].pidHash == comm->peerInfo[rank].pidHash)) {
        // Rank is in same process
        if (intraProcRanks == 0) intraProcRank0 = i;
        if (i == rank) intraProcRank = intraProcRanks;
        intraProcRanks++;
        if (intraProcRank0 == rank && rank != i) {
          comm->peerInfo[i].comm->intraNext = comm->intraNext;
          comm->intraNext = comm->peerInfo[i].comm;
        }
      }

      if (comm->mtlsRegSupport) {
        for (int j = i + 1; j < nranks; j++) {
          if (comm->peerInfo[i].hostHash == comm->peerInfo[j].hostHash &&
            comm->peerInfo[i].pidHash == comm->peerInfo[j].pidHash) {
            comm->mtlsRegSupport = 0;
            break;
          }
        }
      }
    }

    // Buffer Registration is not supported with MNMTL
    if (comm->MNMTL) comm->mtlsRegSupport = 0;
    else if (mcclParamSingleProcMemRegEnable()) comm->mtlsRegSupport = 1;

    TRACE(MCCL_INIT,"pidHash[%d] %lx intraProcRank %d intraProcRanks %d intraProcRank0 %d",
        rank, comm->peerInfo[rank].pidHash, intraProcRank, intraProcRanks, intraProcRank0);
    if (intraProcRank == -1 || intraProcRank0 == -1 || comm->peerInfo[intraProcRank0].comm == NULL) {
      WARN("Failed to determine intra proc ranks rank %d hostHash %lx pidHash %lx intraProcRank %d intraProcRanks %d intraProcRank0 %d",
          rank, comm->peerInfo[rank].hostHash, comm->peerInfo[rank].pidHash,
          intraProcRank, intraProcRanks, intraProcRank0);
      ret = mcclInternalError;
      goto fail;
    }
    struct mcclComm* comm0 = comm->peerInfo[intraProcRank0].comm;
    assert(intraProcRank==0 ? comm==comm0 : true);
    comm->intraComm0 = comm0;
    comm->intraRank = intraProcRank;
    comm->intraRanks = intraProcRanks;
    comm->intraBarrierPhase = 0;
    comm->intraBarrierCounter = 0;
    comm->intraBarrierGate = 0;
  } while(0);

  timers[TIMER_INIT_TOPO] = clockNano();

  // Dump XML if requested by user
  const char* dumpXmlFile;
  dumpXmlFile = mcclGetEnv("MCCL_TOPO_DUMP_FILE");
  if (dumpXmlFile) {
    MCCLCHECKGOTO(mcclTopoGetSystem(comm, NULL, dumpXmlFile), ret, fail);
  }

  // Topo detection / System graph creation
  MCCLCHECKGOTO(mcclTopoGetSystem(comm, &comm->topo), ret, fail);
  // Compute paths between GPUs and NICs
  MCCLCHECKGOTO(mcclTopoComputePaths(comm->topo, comm), ret, fail);
  // Remove inaccessible GPUs and unused NICs
  MCCLCHECKGOTO(mcclTopoTrimSystem(comm->topo, comm), ret, fail);
  // Recompute paths after trimming
  MCCLCHECKGOTO(mcclTopoComputePaths(comm->topo, comm), ret, fail);
  // Init search
  MCCLCHECKGOTO(mcclTopoSearchInit(comm->topo), ret, fail);
  // Decide on comm's CPU architecture.
  MCCLCHECKGOTO(mcclTopoComputeCommCPU(comm), ret, fail);
  // Print final topology
  MCCLCHECKGOTO(mcclTopoPrint(comm->topo), ret, fail);
  MCCLCHECKGOTO(mcclTopoGetMaxNetBw(comm->topo, &comm->maxNetBw), ret, fail);
  INFO(MCCL_INIT, "Max NET bandwidth: %.1f GB/s", comm->maxNetBw);
  timers[TIMER_INIT_TOPO] = clockNano() - timers[TIMER_INIT_TOPO];

  // Set Affinity to a CPU local the our GPU, so that all memory we allocate
  // on the host is local.
  MCCLCHECKGOTO(mcclTopoGetCpuAffinity(comm->topo, comm->rank, &comm->cpuAffinity), ret, fail);
  if (CPU_COUNT(&comm->cpuAffinity)) {
    sched_getaffinity(0, sizeof(cpu_set_t), &affinitySave);
    sched_setaffinity(0, sizeof(cpu_set_t), &comm->cpuAffinity);
  }

  // Determine local CollNet support
  if (!collNetSupport(comm)) {
    comm->config.collnetEnable = 0;
  }

  // Determine local Mtls support
  MCCLCHECK(mcclMtlsInit(comm));

  timers[TIMER_INIT_GRAPHS] = clockNano();
  // Get rings and trees
  memset(ringGraph, 0, sizeof(struct mcclTopoGraph));
  ringGraph->id = 0;
  ringGraph->pattern = MCCL_TOPO_PATTERN_RING;
  ringGraph->minChannels = 1;
  ringGraph->maxChannels = MAXCHANNELS/2;
  MCCLCHECKGOTO(mcclTopoCompute(comm->topo, ringGraph), ret, fail);
  MCCLCHECKGOTO(mcclTopoPrintGraph(comm->topo, ringGraph), ret, fail);

  memset(treeGraph, 0, sizeof(struct mcclTopoGraph));
  treeGraph->id = 1;
  treeGraph->pattern = MCCL_TOPO_PATTERN_BALANCED_TREE;
  treeGraph->minChannels = ringGraph->nChannels;
  treeGraph->maxChannels = ringGraph->nChannels;
  MCCLCHECKGOTO(mcclTopoCompute(comm->topo, treeGraph), ret, fail);
  MCCLCHECKGOTO(mcclTopoPrintGraph(comm->topo, treeGraph), ret, fail);

  memset(collNetChainGraph, 0, sizeof(struct mcclTopoGraph));
  collNetChainGraph->id = 2;
  collNetChainGraph->pattern = MCCL_TOPO_PATTERN_TREE;
  collNetChainGraph->collNet = 1;
  collNetChainGraph->minChannels = ringGraph->nChannels;
  collNetChainGraph->maxChannels = ringGraph->nChannels;

  memset(collNetDirectGraph, 0, sizeof(struct mcclTopoGraph));
  collNetDirectGraph->id = 4;
  collNetDirectGraph->pattern = MCCL_TOPO_PATTERN_COLLNET_DIRECT;
  collNetDirectGraph->collNet = 1;
  collNetDirectGraph->minChannels = 1;
  collNetDirectGraph->maxChannels = MAXCHANNELS;
  if (comm->config.collnetEnable) {
    MCCLCHECKGOTO(mcclTopoCompute(comm->topo, collNetChainGraph), ret, fail);
    MCCLCHECKGOTO(mcclTopoPrintGraph(comm->topo, collNetChainGraph), ret, fail);
    MCCLCHECKGOTO(mcclTopoCompute(comm->topo, collNetDirectGraph), ret, fail);
    MCCLCHECKGOTO(mcclTopoPrintGraph(comm->topo, collNetDirectGraph), ret, fail);
  }

  memset(mtlsGraph, 0, sizeof(struct mcclTopoGraph));
  mtlsGraph->id = 3;
  mtlsGraph->pattern = MCCL_TOPO_PATTERN_MTLS;
  mtlsGraph->minChannels = 1;
  mtlsGraph->maxChannels = MAXCHANNELS;
  if (comm->mtlsSupport) {
    MCCLCHECKGOTO(mcclTopoCompute(comm->topo, mtlsGraph), ret, fail);
    MCCLCHECKGOTO(mcclTopoPrintGraph(comm->topo, mtlsGraph), ret, fail);
  }
  timers[TIMER_INIT_GRAPHS] = clockNano() - timers[TIMER_INIT_GRAPHS];

  // Initialize num P2P LL buffers for this communicator
  comm->allocP2pNetLLBuffers = mcclParamAllocP2pNetLLBuffers() == 1;

  if (comm->rank == mcclParamGraphDumpFileRank()) {
    struct mcclTopoGraph* dumpGraphs[5] = { ringGraph, treeGraph, collNetDirectGraph, collNetChainGraph, mtlsGraph };
    MCCLCHECKGOTO(mcclTopoDumpGraphs(comm->topo, 5, dumpGraphs), ret, fail);
  }

  // Because timers[[TIMER_INIT_ALLGATHER] already contains the timing of the first allgather,
  // we temporarily store the start time of the subsequent one in an as-of-yet unused CONNECT timer.
  timers[TIMER_INIT_CONNECT] = clockNano();
  // AllGather3 - begin
  MCCLCHECKGOTO(mcclCalloc(&allGather3Data, nranks), ret, fail);

  for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) {
    allGather3Data[rank].graphInfo[a].pattern = graphs[a]->pattern;
    allGather3Data[rank].graphInfo[a].nChannels = graphs[a]->nChannels;
    allGather3Data[rank].graphInfo[a].sameChannels = graphs[a]->sameChannels;
    allGather3Data[rank].graphInfo[a].bwIntra = graphs[a]->bwIntra;
    allGather3Data[rank].graphInfo[a].bwInter = graphs[a]->bwInter;
    allGather3Data[rank].graphInfo[a].typeIntra = graphs[a]->typeIntra;
    allGather3Data[rank].graphInfo[a].typeInter = graphs[a]->typeInter;
    allGather3Data[rank].graphInfo[a].crossNic = graphs[a]->crossNic;
  }

  allGather3Data[rank].cpuArch = comm->cpuArch;
  allGather3Data[rank].cpuVendor = comm->cpuVendor;
  MCCLCHECKGOTO(mcclTopoPathAllMTLink(comm->topo, &comm->isAllMtlink), ret, fail);
  allGather3Data[rank].allMtlink = comm->isAllMtlink;
  allGather3Data[rank].maxNetBw = comm->maxNetBw;
  MUSACHECKGOTO(musaDeviceGetAttribute(&allGather3Data[rank].multiProcessorCount,
      musaDevAttrMultiProcessorCount, comm->musaDev), ret, fail);
  // Explicit channel/CTA settings retain their existing semantics. Buffsize,
  // algorithm and protocol overrides do not disable channel selection.
  allGather3Data[rank].explicitCollChannels = mcclGetEnv("MCCL_MIN_NCHANNELS") ||
      mcclGetEnv("MCCL_MAX_NCHANNELS") || mcclGetEnv("MCCL_MIN_NRINGS") ||
      mcclGetEnv("MCCL_MAX_NRINGS") || mcclGetEnv("MCCL_MIN_CTAS") ||
      mcclGetEnv("MCCL_MAX_CTAS") || comm->config.minCTAs != 1 ||
      comm->config.maxCTAs != MAXCHANNELS;

  comm->nChannels = std::min(treeGraph->nChannels, ringGraph->nChannels);
  MCCLCHECKGOTO(mcclTopoPreset(comm, graphs, &allGather3Data[rank].topoRanks), ret, fail);

  MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allGather3Data, sizeof(*allGather3Data)), ret, fail);

  // Determine nNodes, firstRanks, ...
  MCCLCHECKGOTO(mcclCalloc(&nodesFirstRank, nranks), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&nodesTreePatterns, nranks), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&comm->rankToNode, comm->nRanks), ret, fail);
  for (int r=0; r<nranks; r++) {
    int node;
    int firstRank = allGather3Data[r].topoRanks.ringRecv[0];
    for (node=0; node<comm->nNodes && nodesFirstRank[node] != firstRank; node++);
    if (node == comm->nNodes) {
      comm->nNodes++;
      nodesFirstRank[node] = firstRank;
      // Record tree pattern of each node as they can be different depending on sm arch
      nodesTreePatterns[node] = allGather3Data[r].graphInfo[MCCL_ALGO_TREE].pattern;
    }
    comm->rankToNode[r] = node;

    if (comm->cpuArch != allGather3Data[r].cpuArch &&
        comm->cpuArch != MCCL_TOPO_CPU_ARCH_MIXED) {
      comm->cpuArch = MCCL_TOPO_CPU_ARCH_MIXED;
    }
    if (comm->cpuVendor != allGather3Data[r].cpuVendor &&
        comm->cpuVendor != MCCL_TOPO_CPU_VENDOR_MIXED) {
      comm->cpuVendor = MCCL_TOPO_CPU_VENDOR_MIXED;
    }
  }

  // Alert the user to the presence of mixed CPUs. In the past this has caused
  // locks in some collective routines. This may help debug issues in the future.
  if (rank==0) {
    if (comm->cpuArch == MCCL_TOPO_CPU_ARCH_MIXED) {
      INFO(MCCL_GRAPH, "CPUs with mixed architecture were detected.");
    }
    if (comm->cpuVendor == MCCL_TOPO_CPU_VENDOR_MIXED) {
      INFO(MCCL_GRAPH, "CPUs with mixed vendors were detected.");
    }
  }

  // Now that we know nNodes, alloc nodeRanks and compute localRanks for each node
  MCCLCHECKGOTO(mcclCalloc(&comm->nodeRanks, comm->nNodes), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&comm->rankToLocalRank, comm->nRanks), ret, fail);
  for (int r=0; r<comm->nRanks; r++) {
    int node = comm->rankToNode[r];
    comm->rankToLocalRank[r] = comm->nodeRanks[node].localRanks;
    comm->nodeRanks[node].localRanks++;
  }
  comm->minLocalRanks = INT_MAX;
  // Allocate ranks arrays for each node
  for (int n=0; n<comm->nNodes; n++) {
    MCCLCHECKGOTO(mcclCalloc(&comm->nodeRanks[n].localRankToRank, comm->nodeRanks[n].localRanks), ret, fail);
    comm->maxLocalRanks = std::max(comm->maxLocalRanks, comm->nodeRanks[n].localRanks);
    comm->minLocalRanks = std::min(comm->minLocalRanks, comm->nodeRanks[n].localRanks);
    comm->nodeRanks[n].localRanks = 0;
  }
  // And fill the ranks arrays
  for (int r=0; r<comm->nRanks; r++) {
    int node = comm->rankToNode[r];
    comm->nodeRanks[node].localRankToRank[comm->nodeRanks[node].localRanks++] = r;
  }
  comm->node = comm->rankToNode[rank];
  comm->localRankToRank = comm->nodeRanks[comm->node].localRankToRank;
  comm->localRank = comm->rankToLocalRank[rank];
  comm->localRanks = comm->nodeRanks[comm->node].localRanks;

  MCCLCHECKGOTO(initMtlDomainInfo(comm), ret, fail);

  TRACE(MCCL_INIT,"hostHash[%d] %lx localRank %d localRanks %d localRank0 %d",
        rank, comm->peerInfo[rank].hostHash, comm->localRank, comm->localRanks, comm->localRankToRank[0]);
  if (comm->localRank == -1 || comm->localRankToRank[0] == -1 || comm->localRanks == 0) {
    WARN("Failed to determine local ranks rank %d hostHash %lx pidHash %lx localRank %d localRanks %d localRank0 %d",
         rank, comm->peerInfo[rank].hostHash, comm->peerInfo[rank].pidHash,
         comm->localRank, comm->localRanks, comm->localRankToRank[0]);
    ret = mcclInternalError;
    goto fail;
  }

  INFO(MCCL_INIT, "comm %p rank %d nRanks %d nNodes %d localRanks %d localRank %d MNMTL %d",
       comm, rank, comm->nRanks, comm->nNodes, comm->localRanks, comm->localRank, comm->MNMTL);

  nChannelsOrig = comm->nChannels;
  MCCLCHECKGOTO(mcclCalloc(&allTopoRanks, comm->nRanks), ret, fail);
  for (int i=0; i<nranks; i++) {
    allTopoRanks[i] = &allGather3Data[i].topoRanks;
    // Make sure we align all ranks so that the tuning is consistent across ranks
    for (int a=0; a<MCCL_NUM_ALGORITHMS; a++) {
      graphs[a]->nChannels = std::min(allGather3Data[i].graphInfo[a].nChannels, graphs[a]->nChannels);
      graphs[a]->sameChannels = std::min(allGather3Data[i].graphInfo[a].sameChannels, graphs[a]->sameChannels);
      graphs[a]->bwIntra = std::min(allGather3Data[i].graphInfo[a].bwIntra, graphs[a]->bwIntra);
      graphs[a]->bwInter = std::min(allGather3Data[i].graphInfo[a].bwInter, graphs[a]->bwInter);
      graphs[a]->typeIntra = std::max(allGather3Data[i].graphInfo[a].typeIntra, graphs[a]->typeIntra);
      graphs[a]->typeInter = std::max(allGather3Data[i].graphInfo[a].typeInter, graphs[a]->typeInter);
      graphs[a]->crossNic = std::max(allGather3Data[i].graphInfo[a].crossNic, graphs[a]->crossNic);
    }
    comm->maxTreePattern = std::max(comm->maxTreePattern, allGather3Data[i].graphInfo[MCCL_ALGO_TREE].pattern);
  }
  if (graphs[MCCL_ALGO_COLLNET_CHAIN]->nChannels == 0) comm->config.collnetEnable = 0;
  if (graphs[MCCL_ALGO_MTLS]->nChannels == 0) comm->mtlsSupport = comm->mtlsChannels = 0;

  comm->globalGinSupport = MCCL_GIN_CONNECTION_NONE;
  if (allRanksGinSupport) {
    comm->globalGinSupport =
      (globalCrossNicSupport || comm->nNodes <= 1) ? MCCL_GIN_CONNECTION_FULL : MCCL_GIN_CONNECTION_RAIL;
  }
  INFO(MCCL_INIT, "globalGinSupport %d localGinType %d", comm->globalGinSupport, comm->sharedRes->ginState.ginType);

  comm->nChannels = treeGraph->nChannels = ringGraph->nChannels = std::min(treeGraph->nChannels, ringGraph->nChannels);
  if (comm->nChannels < nChannelsOrig) {
    // We started duplicating channels during Preset(), so we need to move the
    // duplicated channels since we have removed some.
    for (int i=0; i<comm->nChannels; i++) memcpy(comm->channels+comm->nChannels+i, comm->channels+nChannelsOrig+i, sizeof(struct mcclChannel));
  }

  // Determine CollNet support after all-gather now that we know nNodes and each node localRanks
  if (comm->config.collnetEnable == 1) {
    int collNetNodeThreshold = mcclParamCollNetNodeThreshold();
    if (comm->nNodes < collNetNodeThreshold) {
      INFO(MCCL_INIT, "Communicator has %d nodes which is less than CollNet node threshold %d, disabling CollNet", comm->nNodes, collNetNodeThreshold);
      comm->config.collnetEnable = 0;
    }
  }
  MCCLCHECK(mcclTopoPathAllMTLink(comm->topo, &comm->isAllMtlink));
  comm->isOneRPN = (comm->maxLocalRanks == 1);
  {
    bool allRanksMtlink = true;
    bool explicitChannels = false;
    int minMultiProcessorCount = allGather3Data[0].multiProcessorCount;
    for (int r = 0; r < nranks; ++r) {
      allRanksMtlink &= allGather3Data[r].allMtlink != 0;
      explicitChannels |= allGather3Data[r].explicitCollChannels != 0;
      minMultiProcessorCount = std::min(minMultiProcessorCount,
          allGather3Data[r].multiProcessorCount);
    }
    comm->autoCollChannelTarget = mcclTuning::collectiveChannelTarget(
        comm->minCompCap, comm->maxCompCap, comm->nNodes, comm->nRanks,
        allRanksMtlink, explicitChannels, minMultiProcessorCount);
    if (comm->autoCollChannelTarget > 0) {
      INFO(MCCL_INIT, "Auto collective channels: min rank MPs %d, native target %d",
           minMultiProcessorCount, comm->autoCollChannelTarget);
    }
  }

  MCCLCHECKGOTO(mcclCalloc(&rings, nranks*MAXCHANNELS), ret, fail);
  MCCLCHECKGOTO(mcclTopoPostset(comm, nodesFirstRank, nodesTreePatterns, allTopoRanks, rings, graphs, parent), ret, fail);
  // AllGather3 - end
  timers[TIMER_INIT_ALLGATHER] += clockNano() - timers[TIMER_INIT_CONNECT];

  TRACE(MCCL_INIT, "rank %d nranks %d - BUILT %d TREES/RINGS", rank, nranks, comm->nChannels);

  char line[1024];
  line[0]='\0';
  for (int c=0; c<comm->nChannels; c++) {
    struct mcclTree* tree = &comm->channels[c].tree;
    snprintf(line+strlen(line), 1023-strlen(line), " [%d] %d/%d/%d->%d->%d",
        c, tree->down[0], tree->down[1], tree->down[2], rank, tree->up);
    INFO(MCCL_GRAPH, "Ring %02d : %d -> %d -> %d", c, comm->channels[c].ring.prev, comm->rank, comm->channels[c].ring.next);
  }
  line[1023] = '\0';
  INFO(MCCL_INIT, "Trees%s", line);

  {
    bool allMtlink = true;
    float minNetBw = allGather3Data[0].maxNetBw;
    for (int r = 0; r < nranks; r++) {
      allMtlink &= allGather3Data[r].allMtlink != 0;
      minNetBw = std::min(minNetBw, allGather3Data[r].maxNetBw);
    }
    // The profile controls work granularity only. Physical SIMPLE capacity is
    // always the explicit MCCL_BUFFSIZE value or the 4 MiB default.
    comm->autoTuning = mcclTuning::bandwidthProfile(comm->minCompCap, comm->maxCompCap,
        comm->nNodes, comm->nRanks, allMtlink, minNetBw);
    comm->autoTuningP2p = comm->autoTuning;
  }
  MCCLCHECKGOTO(computeBuffSizes(comm), ret, fail);

  // Compute nChannels per peer for p2p
  MCCLCHECKGOTO(mcclTopoComputeP2pChannels(comm), ret, fail);

  /* until now, all info of comm should be known. We can initialize shared resources and
   * map localRanks to top parent local ranks. NOTE: this shareRes init must be put before
   * all proxy operations. */
  if (comm->sharedRes->owner == comm) {
    comm->sharedRes->tpNLocalRanks = comm->localRanks;
    comm->sharedRes->magic = comm->magic;
    comm->sharedRes->tpNChannels = comm->nChannels;
    comm->sharedRes->tpP2pNChannels = comm->p2pnChannels;
    memcpy(comm->sharedRes->tpRankToLocalRank, comm->rankToLocalRank, sizeof(int) * comm->nRanks);
  }
  MCCLCHECKGOTO(mcclCalloc(&topParentLocalRanks, comm->localRanks), ret, fail);
  for (int i = 0; i < comm->localRanks; ++i) {
    int tpRank = comm->topParentRanks[comm->localRankToRank[i]];
    topParentLocalRanks[i] = comm->sharedRes->tpRankToLocalRank[tpRank];
  }
  comm->topParentLocalRanks = topParentLocalRanks;

  // Profiler plugin context has to be initialized before proxy thread
  MCCLCHECK(mcclProfilerPluginInit(comm));

  MCCLCHECKGOTO(mcclTransportCheckP2pType(comm, &comm->isAllDirectP2p, &comm->directMode, &comm->isAllMusaP2p), ret, fail);
  // Launch proxy service thread, after this, the proxy calls can be used.
  if (parent && parent->shareResources) {
    comm->proxyState = parent->sharedRes->proxyState;
    mcclAtomicRefCountIncrement(&parent->sharedRes->proxyState->refCount);
  } else {
    MCCLCHECKGOTO(mcclProxyCreate(comm), ret, fail);
  }
  MCCLCHECKGOTO(mcclCalloc(&comm->gproxyConn, comm->nRanks), ret, fail);

  timers[TIMER_INIT_CONNECT] = clockNano();
  // Build p2p schedule
  comm->p2pSchedule = mcclMemoryStackAlloc<mcclComm::P2pSchedulePair>(&comm->memPermanent, comm->nRanks);
  comm->planner.peers = mcclMemoryStackAlloc<mcclKernelPlanner::Peer>(&comm->memPermanent, comm->nRanks);
  comm->planner.rmaTaskQueues =
      mcclMemoryStackAlloc<struct mcclIntruQueue<struct mcclTaskRma, &mcclTaskRma::next>>(
          &comm->memPermanent, comm->config.numRmaCtx);
  for (int i = 0; i < comm->config.numRmaCtx; i++) {
    mcclIntruQueueConstruct(&comm->planner.rmaTaskQueues[i]);
  }
  MCCLCHECK(mcclP2pSchedule(comm));

  comm->runtimeConn = comm->muMemSupport && mcclParamRuntimeConnect();
  if (comm->runtimeConn) {
    for (int c=0; c<comm->nChannels; c++) {
      MCCLCHECKGOTO(setupChannel(comm, c, rank, nranks, rings+c*nranks), ret, fail);
    }
    // Attempt to setup MTLS, may silently fail and disable MTLS
    MCCLCHECKGOTO(mcclMtlsSetup(comm, parent), ret, fail);
    // Check if we can setup CollNet
    if (comm->config.collnetEnable) mcclCollNetSetup(comm, parent, graphs);
  } else {
    for (int c=0; c<comm->nChannels; c++) {
      MCCLCHECKGOTO(setupChannel(comm, c, rank, nranks, rings+c*nranks), ret, fail);
    }
    MCCLCHECKGOTO(mcclTransportRingConnect(comm), ret, fail);

    // Connect Trees
    MCCLCHECKGOTO(mcclTransportTreeConnect(comm), ret, fail);

    // Connect PAT only for communicators with 1 GPU per node
    if (comm->maxLocalRanks == 1) MCCLCHECKGOTO(mcclTransportPatConnect(comm), ret, fail);

    // Attempt to setup MTLS, may silently fail and disable MTLS
    MCCLCHECKGOTO(mcclMtlsSetup(comm, parent), ret, fail);
    MCCLCHECKGOTO(mcclMtlsBufferSetup(comm), ret, fail);

    // And MTLS trees if needed
    MCCLCHECKGOTO(mcclMtlsTreeConnect(comm), ret, fail);

    // Check if we can setup CollNet
    if (comm->config.collnetEnable) {
      mcclCollNetSetup(comm, parent, graphs);
      MCCLCHECKGOTO(mcclCollNetChainBufferSetup(comm), ret, fail);
      if (comm->maxLocalRanks <= MCCL_MAX_DIRECT_ARITY+1) {
        MCCLCHECKGOTO(mcclCollNetDirectBufferSetup(comm), ret, fail);
      }
    }

    // Pre-initialize the NET shared pool only for multi-node communicators.
    // Single-node jobs may still use NET later, but they can allocate the shared
    // pool lazily in send/recv proxy setup instead of paying a comm-wide upfront cost.
    if (comm->nNodes > 1) {
      // Connect to local net proxy
      MCCLCHECKGOTO(mcclProxyConnect(comm, TRANSPORT_NET, 1, comm->rank, &proxyConn), ret, fail);
      MCCLCHECKGOTO(mcclProxyCallBlocking(comm, &proxyConn, mcclProxyMsgSharedInit, &comm->p2pnChannels, sizeof(int), NULL, 0), ret, fail);

      // Then to remote ones when using PXN
      if (mcclPxnDisable(comm) == 0) {
        int nranks;
        MCCLCHECKGOTO(mcclTopoGetPxnRanks(comm, &pxnPeers, &nranks), ret, fail);
        for (int r=0; r<nranks; r++) {
          MCCLCHECKGOTO(mcclProxyConnect(comm, TRANSPORT_NET, 1, pxnPeers[r], &proxyConn), ret, fail);
          MCCLCHECKGOTO(mcclProxyCallBlocking(comm, &proxyConn, mcclProxyMsgSharedInit, &comm->p2pnChannels, sizeof(int), NULL, 0), ret, fail);
        }
      }
    }

    if (mcclParamNvbPreconnect()) {
      // Connect p2p when using NVB path
      int nvbNpeers;
      MCCLCHECKGOTO(mcclTopoGetNvbGpus(comm->topo, comm->rank, &nvbNpeers, &nvbPeers), ret, fail);
      // Keep communicator init cheap for AllToAll. Send/recv expands the
      // connector set to the full communicator width when it is enqueued.
      int nPreconnectChannels = mcclP2pPreconnectChannelsForApi(comm, mcclFuncAlltoAll);
      for (int r=0; r<nvbNpeers; r++) {
        int peer = nvbPeers[r];
        int sendRound=0, recvRound=0;
        while (comm->p2pSchedule[sendRound].sendRank != peer) sendRound++;
        while (comm->p2pSchedule[recvRound].recvRank != peer) recvRound++;
        uint8_t sendBase = mcclP2pChannelBaseForRound(comm, sendRound);
        uint8_t recvBase = mcclP2pChannelBaseForRound(comm, recvRound);
        for (int c=0; c<nPreconnectChannels; c++) {
          int channelId;
          channelId = mcclP2pChannelForPart(comm->p2pnChannels, sendBase, c);
          if (comm->channels[channelId].peers[peer]->send[1].connected == 0) {
            comm->connectSend[peer] |= (1UL<<channelId);
          }
          channelId = mcclP2pChannelForPart(comm->p2pnChannels, recvBase, c);
          if (comm->channels[channelId].peers[peer]->recv[1].connected == 0) {
            comm->connectRecv[peer] |= (1UL<<channelId);
          }
        }
      }

      MCCLCHECKGOTO(mcclTransportP2pSetup(comm, NULL, 1), ret, fail);
    }
  }

  TRACE(MCCL_INIT, "rank %d nranks %d - CONNECTED %d RINGS AND TREES", rank, nranks, comm->nChannels);

  // Compute time models for algorithm and protocol combinations
  MCCLCHECKGOTO(mcclTopoInitTunerConstants(comm), ret, fail);
  MCCLCHECKGOTO(mcclTunerPluginLoad(comm), ret, fail);
  if (comm->tuner) {
    MCCLCHECK(comm->tuner->init(&comm->tunerContext, comm->commHash, comm->nRanks, comm->nNodes, mcclDebugLog, &comm->mtlDomainInfo, &comm->tunerConstants));
  }
  MCCLCHECKGOTO(mcclTopoTuneModel(comm, comm->minCompCap, comm->maxCompCap, graphs), ret, fail);

  INFO(MCCL_INIT, "%d coll channels, %d collnet channels, %d mtls channels, %d p2p channels, %d p2p channels per peer", comm->nChannels, comm->nChannels, comm->mtlsChannels, comm->p2pnChannels, comm->p2pnChannelsPerPeer);

  if (comm->intraRank == 0) { // Load mcclParamLaunchMode
    const char* str = mcclGetEnv("MCCL_LAUNCH_MODE");
    enum mcclLaunchMode mode, modeOld;
    if (str && strcasecmp(str, "GROUP") == 0) {
      mode = mcclLaunchModeGroup;
    } else {
      mode = mcclLaunchModeParallel;
    }
    // In theory we could be racing with other communicators not associated with
    // this one if the user is connecting to multiple mcclUniqueId's concurrently.
    modeOld = __atomic_exchange_n(&mcclParamLaunchMode, mode, __ATOMIC_RELAXED);
    if (modeOld == mcclLaunchModeInvalid && str && str[0]!='\0') {
      INFO(MCCL_ENV, "MCCL_LAUNCH_MODE set by environment to %s", mode == mcclLaunchModeParallel ? "PARALLEL" : "GROUP");
    }
  }

  // Auto-enable muMem when CE batch-ops collectives are available (CTAPolicy=ZERO).
  // Must be done before symmetricSupport is computed.
  if (comm->config.CTAPolicy == MCCL_CTA_POLICY_ZERO &&
      mcclCeImplemented(mcclFuncAllGather, 0, mcclFloat32)) {
    mcclMuMemForceForCe();
  }

  comm->symmetricSupport = comm->isAllMusaP2p && mcclParamWinEnable() && mcclMuMemEnable() &&
                           (comm->globalGinSupport != MCCL_GIN_CONNECTION_NONE ||
                            comm->nNodes == 1);
  comm->devrState.bigSize = 0;

  comm->ceColl.baseUCSymReadyPtr = NULL;

  // Call devCommSetup before the last barrier, making sure we don't have a thread running in front and starting to
  // launch MCCL kernels before all musa mem allocation is complete. That could cause a deadlock.
  MCCLCHECKGOTO(devCommSetup(comm), ret, fail);

  timers[TIMER_INIT_CONNECT] = clockNano() -  timers[TIMER_INIT_CONNECT];
  /* Local intra-node barrier */
  MCCLCHECKGOTO(bootstrapIntraNodeBarrier(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, comm->localRankToRank[0]), ret, fail);

  // We should have allocated all buffers, collective fifos, ... we can
  // restore the affinity.
  TRACE(MCCL_INIT, "rank %d nranks %d - DONE", rank, nranks);

exit:
  if (CPU_COUNT(&comm->cpuAffinity)) sched_setaffinity(0, sizeof(cpu_set_t), &affinitySave);
  /* If split resource is shared, we are not able to unlink the proxy ops pool here since the child comm can
   * attach the proxy ops pool of parent at any time; otherwise, unlink it here to make sure the pool will be
   * properly cleaned up. */
  if (comm->sharedRes->owner == comm && !comm->shareResources && ret == mcclSuccess && !mcclMuMemEnable()) mcclProxyShmUnlink(comm);
  free(allTopoRanks);
  free(nodesTreePatterns);
  free(nodesFirstRank);
  free(allGather3Data);
  free(rings);
  free(nvbPeers);
  free(pxnPeers);
  return ret;
fail:
  goto exit;
}

MCCL_PARAM(SetStackSize, "SET_STACK_SIZE", 0);
MCCL_PARAM(CGAClusterSize, "CGA_CLUSTER_SIZE", MCCL_CONFIG_UNDEF_INT);
// Match config max/minCTAs
MCCL_PARAM(MaxCTAs, "MAX_CTAS", MCCL_CONFIG_UNDEF_INT);
MCCL_PARAM(MinCTAs, "MIN_CTAS", MCCL_CONFIG_UNDEF_INT);
#define MCCL_MAX_CGA_CLUSTER_SIZE 8
#define MCCL_MAX_P2P_PEERS_LIMIT MCCL_MAX_LOCAL_RANKS

MCCL_PARAM(NChannelsPerNetPeer, "NCHANNELS_PER_NET_PEER", MCCL_CONFIG_UNDEF_INT);
MCCL_PARAM(MtlinkUtilCentricSchedEnable, "MTLINK_UTIL_CENTRIC_SCHED_ENABLE", MCCL_CONFIG_UNDEF_INT);
MCCL_PARAM(MaxP2pPeers, "P2P_MAX_PEERS", MCCL_CONFIG_UNDEF_INT);
MCCL_PARAM(GraphMixingSupport, "GRAPH_MIXING_SUPPORT", 0)


#define MCCL_COMMINIT_FUNCNAME_LEN 128

struct mcclCommInitRankAsyncJob {
  struct mcclAsyncJob base;
  struct mcclComm* comm;
  struct mcclComm** newcomm;
  int musaDev;
  // For mcclCommInitRank
  int nranks, myrank, nId;
  mcclUniqueId* commId;
  // for mcclCommSplit
  struct mcclComm* parent;
  int color, key;
  int splitCount;
  // For Shrink
  int* excludeRanksList;
  int excludeRanksCount;
  // For grow operations
  bool isGrow;
  // name of the function calling
  char funcName[MCCL_COMMINIT_FUNCNAME_LEN];
};

struct mcclCommFinalizeAsyncJob {
  struct mcclAsyncJob base;
  mcclComm_t comm;
};

MCCL_PARAM(CommSplitShareResources, "COMM_SPLIT_SHARE_RESOURCES", MCCL_CONFIG_UNDEF_INT);
MCCL_PARAM(CommShrinkShareResources, "COMM_SHRINK_SHARE_RESOURCES", MCCL_CONFIG_UNDEF_INT);

typedef struct{
  int key;
  int color;
} commSplitInfo;
static mcclResult_t commGetSplitInfo(struct mcclComm* comm, struct mcclComm* parent, int color, int key, int* nRanksRet, int* myRankRet, int* parentRanksRet) {
  int nRanks = 0, myRank = 0;
  mcclResult_t ret = mcclSuccess;

  commSplitInfo* info = NULL;
  MCCLCHECKGOTO(mcclCalloc(&info, parent->nRanks), ret, fail);

  // Compute nRanks, my rank and the ranks (of the original comm) before and after me
  info[parent->rank].color = color;
  info[parent->rank].key = key;
  MCCLCHECKGOTO(bootstrapAllGather(parent->bootstrap, info, sizeof(commSplitInfo)), ret, fail);

  // Negative color does not create a new comm. Return now.
  if (color == MCCL_SPLIT_NOCOLOR) goto exit;

  memset(parentRanksRet, 0xff, sizeof(int) * parent->nRanks);
  for (int i = 0; i < parent->nRanks; i++) {
    if (info[i].color != color) continue;
    // Find where to insert this rank
    int insert = 0;
    while (insert < nRanks && info[parentRanksRet[insert]].key <= info[i].key) insert++;
    // Shift ranks by one after insert
    for (int r = nRanks; r > insert; r--) parentRanksRet[r] = parentRanksRet[r - 1];
    // Insert our rank
    parentRanksRet[insert] = i;
    nRanks++;
  }

  for (int i = 0; i < nRanks; i++) {
    if (parentRanksRet[i] == parent->rank) myRank = i;
  }

  *nRanksRet = nRanks;
  *myRankRet = myRank;

exit:
  free(info);
  return ret;
fail:
  goto exit;
}

static mcclResult_t getParentRanks(int parentRanks, int parentRank, int* excludeRanksList, int excludeRanksCount, int* nRanksRet, int* myRankRet, int* parentRanksRet) {
  int count = 0, j = 0;
  for (int i = 0; i < parentRanks; i++) {
    // we assume excludeRanksList is sorted
    if (j < excludeRanksCount && excludeRanksList[j] == i) {
      j++;
      continue;
    }
    if (i == parentRank) *myRankRet = count;
    parentRanksRet[count++] = i;
  }
  *nRanksRet = parentRanks - excludeRanksCount;
  return mcclSuccess;
}

// The release library contains device code for both PH1 (mp_31) and PH1S
// (mp_32).  The runtime normally exposes the corresponding 310/320 compute
// capability through musaDeviceGetAttribute.  Older runtimes may not expose
// those attributes, so retain the platform-name fallback required by the
// unified package contract.
static int mcclArchFromDeviceName(const char* name) {
  if (name == nullptr) return 0;
  if (strcasestr(name, "s5000") != nullptr) return 310;
  if (strcasestr(name, "s6000") != nullptr) return 320;
  return 0;
}

static mcclResult_t mcclValidateDeviceArch(int musaDev, bool archAvailable,
                                           int queriedArch, int* detectedArch) {
  musaDeviceProp prop;
  MUSACHECK(musaGetDeviceProperties(&prop, musaDev));
  const int modelArch = mcclArchFromDeviceName(prop.name);

  if (archAvailable && (queriedArch == 310 || queriedArch == 320)) {
    if (modelArch != 0 && modelArch != queriedArch) {
      WARN("MCCL device architecture conflict: device %d reports arch %d but model '%s' maps to mp_%d",
           musaDev, queriedArch, prop.name, modelArch / 10);
      return mcclInvalidArgument;
    }
    *detectedArch = queriedArch;
    INFO(MCCL_INIT, "MCCL selected device arch mp_%d for device %d (model '%s')",
         queriedArch / 10, musaDev, prop.name);
    return mcclSuccess;
  }

  if (modelArch != 0) {
    if (archAvailable && queriedArch != 0 && queriedArch != modelArch) {
      WARN("MCCL device architecture conflict: queried arch %d and model '%s' maps to mp_%d",
           queriedArch, prop.name, modelArch / 10);
      return mcclInvalidArgument;
    }
    *detectedArch = modelArch;
    INFO(MCCL_INIT, "MCCL selected fallback device arch mp_%d for device %d (model '%s')",
         modelArch / 10, musaDev, prop.name);
    return mcclSuccess;
  }

  WARN("MCCL unsupported device architecture: device %d arch=%d model='%s'; supported architectures are mp_31 and mp_32",
       musaDev, queriedArch, prop.name);
  return mcclInvalidArgument;
}

static mcclResult_t mcclCommInitRankFunc(struct mcclAsyncJob* job_) {
  struct mcclCommInitRankAsyncJob* job = (struct mcclCommInitRankAsyncJob*)job_;
  mcclComm_t comm = job->comm;
  mcclResult_t res = mcclSuccess;
  int archMajor = -1, archMinor = -1;
  size_t maxLocalSizeBytes = 0;
  int musaDev = job->musaDev;
  int* parentRanks = NULL;
  int musaArch;
  int maxSharedMem = 0;
  double sum_timers = 0;
  uint64_t timers[TIMERS_INIT_COUNT] = {0};
  unsigned long long commIdHash;
  musaError_t archMajorResult = musaSuccess;
  musaError_t archMinorResult = musaSuccess;
  bool archAvailable = false;
  int queriedArch = 0;

  timers[TIMER_INIT_TOTAL] = clockNano();
  MUSACHECKGOTO(musaSetDevice(musaDev), res, fail);
  MUSACHECKGOTO(musaDeviceGetAttribute(&maxSharedMem, musaDevAttrMaxSharedMemoryPerBlockOptin, musaDev), res, fail);
  archMajorResult = musaDeviceGetAttribute(&archMajor, musaDevAttrComputeCapabilityMajor, musaDev);
  archMinorResult = musaDeviceGetAttribute(&archMinor, musaDevAttrComputeCapabilityMinor, musaDev);
  archAvailable = archMajorResult == musaSuccess && archMinorResult == musaSuccess;
  if (!archAvailable) {
    WARN("MUSA device arch query unavailable for device %d; trying model fallback (major='%s', minor='%s')",
         musaDev, musaGetErrorString(archMajorResult), musaGetErrorString(archMinorResult));
    (void)musaGetLastError();
  }
  queriedArch = archAvailable ? 100*archMajor + 10*archMinor : 0;
  MCCLCHECKGOTO(mcclValidateDeviceArch(musaDev, archAvailable, queriedArch, &musaArch), res, fail);

  timers[TIMER_INIT_KERNELS] = clockNano();
  MCCLCHECK(mcclInitKernelsForDevice(musaArch, maxSharedMem, &maxLocalSizeBytes));
  // Set the maximum kernel stack size of all kernels to avoid
  // a MUSA memory reconfig on load (c.f. NVSHMEM issue)
  if (maxLocalSizeBytes > 0 && mcclParamSetStackSize() == 1) {
    TRACE(MCCL_INIT, "Setting musaLimitStackSize to %zu", maxLocalSizeBytes);
    MUSACHECKIGNORE(musaDeviceSetLimit(musaLimitStackSize, maxLocalSizeBytes));
  }
  timers[TIMER_INIT_KERNELS] = clockNano() - timers[TIMER_INIT_KERNELS];

  if (job->parent && !job->isGrow) {
    MCCLCHECKGOTO(mcclCalloc(&parentRanks, job->parent->nRanks), res, fail);
    if (job->excludeRanksCount) {
      MCCLCHECKGOTO(getParentRanks(job->parent->nRanks, job->parent->rank, job->excludeRanksList, job->excludeRanksCount, &job->nranks, &job->myrank, parentRanks), res, fail);
    } else {
      MCCLCHECKGOTO(commGetSplitInfo(comm, job->parent, job->color, job->key, &job->nranks, &job->myrank, parentRanks), res, fail);
      // Negative color does not create a new comm object. We needed to take part in the allgather, but we're done now.
      if (job->color == MCCL_SPLIT_NOCOLOR) goto exit;
    }
    // child hash obtained from (parent hash, split count, color)
    uint64_t hacc[2] = {1, 1};
    eatHash(hacc, &job->parent->commHash);
    eatHash(hacc, &job->splitCount);
    eatHash(hacc, &job->color);
    comm->commHash = digestHash(hacc);
    timers[TIMER_INIT_ALLOC] = clockNano();
    MCCLCHECKGOTO(commAlloc(comm, job->parent, job->nranks, job->myrank), res, fail);
    timers[TIMER_INIT_ALLOC] = clockNano() - timers[TIMER_INIT_ALLOC];
    comm->isGrow = false;
    INFO(MCCL_INIT, "%s comm %p rank %d nranks %d musaDev %d mtmlDev %d busId %lx parent %p splitCount %d color %d key %d- Init START", job->funcName,
         comm, comm->rank, comm->nRanks, comm->musaDev, comm->mtmlDev, comm->busId, job->parent, job->splitCount, job->color, job->key);
    timers[TIMER_INIT_BOOTSTRAP] = clockNano();
    MCCLCHECKGOTO(bootstrapSplit(comm->commHash, comm, job->parent, job->color, job->key, parentRanks), res, fail);
    timers[TIMER_INIT_BOOTSTRAP] = clockNano() - timers[TIMER_INIT_BOOTSTRAP];
    // debug info, no commId was used
    commIdHash = 0;
  } else {
    if (job->isGrow) {
      struct mcclBootstrapHandle* growHandle = (struct mcclBootstrapHandle*)job->commId;
      uint64_t baseMagic = growHandle ? growHandle->magic : hashCombine(job->parent->magic, job->parent->splitCount);
      comm->commHash = commIdHash = hashCombine(baseMagic, job->nranks);
      INFO(MCCL_INIT, "Rank %d: Generated commHash 0x%llx from baseMagic 0x%lx and newNRanks %d",
           job->myrank, (unsigned long long)comm->commHash, baseMagic, job->nranks);
    } else {
      // obtain a unique hash using the first commId
      comm->commHash = commIdHash = getHash(job->commId->internal, MCCL_UNIQUE_ID_BYTES);
    }
    timers[TIMER_INIT_ALLOC] = clockNano();
    MCCLCHECKGOTO(commAlloc(comm, NULL, job->nranks, job->myrank), res, fail);
    timers[TIMER_INIT_ALLOC] = clockNano() - timers[TIMER_INIT_ALLOC];
    comm->isGrow = job->isGrow;
    INFO(MCCL_INIT, "%s comm %p rank %d nranks %d musaDev %d mtmlDev %d busId %lx commId 0x%llx - Init START", job->funcName,
         comm, comm->rank, comm->nRanks, comm->musaDev, comm->mtmlDev, comm->busId, commIdHash);
    timers[TIMER_INIT_BOOTSTRAP] = clockNano();
    MCCLCHECKGOTO(bootstrapInit(job->nId, (struct mcclBootstrapHandle*)job->commId, comm, job->parent), res, fail);
    timers[TIMER_INIT_BOOTSTRAP] = clockNano() - timers[TIMER_INIT_BOOTSTRAP];
  }
  comm->musaArch = musaArch;

  MCCLCHECKGOTO(initTransportsRank(comm, job->parent, timers), res, fail);

  // update communicator state
  comm->initState = mcclSuccess;
  timers[TIMER_INIT_TOTAL] = clockNano() - timers[TIMER_INIT_TOTAL];

  // Trace this call for replay tool
  if (job->parent) {
    /* unlink child abort flag. */
    __atomic_store_n(&job->parent->childAbortFlag, NULL, __ATOMIC_RELEASE);
    __atomic_store_n(&job->parent->childAbortFlagDev, NULL, __ATOMIC_RELEASE);
    if (job->isGrow) {
      TRACE_CALL("mcclCommGrow(%p, %d, %p)", job->parent, comm->nRanks, comm);
    } else {
      TRACE_CALL("mcclCommSplit(%p, %d, %d, %p, %d, %d)", job->parent, job->color, job->key, comm, comm->rank, comm->nRanks);
    }
    INFO(MCCL_INIT, "%s comm %p rank %d nranks %d musaDev %d mtmlDev %d busId %lx parent %p splitCount %d color %d key %d - Init COMPLETE", job->funcName,
         comm, comm->rank, comm->nRanks, comm->musaDev, comm->mtmlDev, comm->busId, job->parent, job->splitCount, job->color, job->key);
  } else {
    // the name for the replay tool is mcclCommInitRank for all the variations
    TRACE_CALL("mcclCommInitRank(%p, %d, 0x%llx, %d, %d)", comm, comm->nRanks, commIdHash, comm->rank, comm->musaDev);
    INFO(MCCL_INIT, "%s comm %p rank %d nranks %d musaDev %d mtmlDev %d busId %lx commId 0x%llx - Init COMPLETE", job->funcName,
         comm, comm->rank, comm->nRanks, comm->musaDev, comm->mtmlDev, comm->busId, commIdHash);
  }
  sum_timers = 0.0;
  for (int it = 1; it < TIMERS_INIT_COUNT; ++it)
    sum_timers += (timers[it] / 1e9);
  INFO(MCCL_INIT | MCCL_PROFILE,
       "Init timings - %s: rank %d nranks %d total %.2f (kernels %.2f, alloc %.2f, bootstrap %.2f, allgathers %.2f, topo %.2f, graphs %.2f, "
       "connections %.2f, rest %.2f)",
       job->funcName, comm->rank, comm->nRanks,
       timers[TIMER_INIT_TOTAL] / 1e9, timers[TIMER_INIT_KERNELS] / 1e9, timers[TIMER_INIT_ALLOC] / 1e9,
       timers[TIMER_INIT_BOOTSTRAP] / 1e9, timers[TIMER_INIT_ALLGATHER] / 1e9, timers[TIMER_INIT_TOPO] / 1e9,
       timers[TIMER_INIT_GRAPHS] / 1e9, timers[TIMER_INIT_CONNECT] / 1e9, timers[TIMER_INIT_TOTAL] / 1e9 - sum_timers);
exit:
  if (job->newcomm) {
    /* assign it to user pointer. */
    __atomic_store_n(job->newcomm, comm, __ATOMIC_RELEASE);
  }
  free(parentRanks);
  return res;
fail:
  comm->initState = res;
  goto exit;
}

#define MCCL_CONFIG_DEFAULT(config, field, undef, defvalue, fieldStr, format) \
  if (config->field == undef) { \
    config->field = defvalue; \
  } else { \
    INFO(MCCL_ENV, "Comm config " fieldStr " set to " format, config->field); \
  }

static mcclResult_t envConfigOverride(mcclComm_t comm) {
  mcclResult_t ret = mcclSuccess;
  const char* tmpNetName = comm->config.netName;
  const char* envNetName;
  int blockingEnv;
  int cgaClusterSizeEnv;
  int minCTAsEnv;
  int maxCTAsEnv;
  int splitShareEnv;
  const char* collnetEnableEnv;
  int ctaPolicyEnv;
  int shrinkShareEnv;
  int mtlsCTAsEnv;
  int nChannelsPerNetPeerEnv;
  int mtlinkUtilCentricSchedEnableEnv;
  int64_t graphMixingSupportEnv;
  int64_t maxP2pPeersEnv;

  /* override configuration with env variable. */
  blockingEnv = mcclParamCommBlocking();
  if (blockingEnv == 0 || blockingEnv == 1)
    comm->config.blocking = blockingEnv;

  cgaClusterSizeEnv = mcclParamCGAClusterSize();
  if (0 <= cgaClusterSizeEnv && cgaClusterSizeEnv <= MCCL_MAX_CGA_CLUSTER_SIZE) {
    if (comm->config.cgaClusterSize != MCCL_CONFIG_UNDEF_INT)
      INFO(MCCL_ENV, "Comm config cgaClusterSize reset to MCCL_MAX_CGA_CLUSTER_SIZE=%d", cgaClusterSizeEnv);
    comm->config.cgaClusterSize = cgaClusterSizeEnv;
  } else if (cgaClusterSizeEnv > MCCL_MAX_CGA_CLUSTER_SIZE) {
    INFO(MCCL_ENV, "MCCL_CGA_CLUSTER_SIZE value %d is too big. Limiting value to %d.", cgaClusterSizeEnv, MCCL_MAX_CGA_CLUSTER_SIZE);
    comm->config.cgaClusterSize = MCCL_MAX_CGA_CLUSTER_SIZE;
  }

  minCTAsEnv = mcclParamMinCTAs();
  if (minCTAsEnv != MCCL_CONFIG_UNDEF_INT) {
    if (minCTAsEnv <= 0)
      INFO(MCCL_ENV, "MCCL_MIN_CTAS %d is too low, leaving it set at %d", minCTAsEnv, comm->config.minCTAs);
    else {
      if (comm->config.minCTAs != MCCL_CONFIG_UNDEF_INT)
        INFO(MCCL_ENV, "Comm config minCTAs reset to MCCL_MIN_CTAS=%d", minCTAsEnv);
      comm->config.minCTAs = minCTAsEnv;
    }
  }

  maxCTAsEnv = mcclParamMaxCTAs();
  if (maxCTAsEnv != MCCL_CONFIG_UNDEF_INT) {
    if (maxCTAsEnv <= 0)
      INFO(MCCL_ENV, "MCCL_MAX_CTAS %d is too low, leaving it set at %d", maxCTAsEnv, comm->config.maxCTAs);
    else {
      if (comm->config.maxCTAs != MCCL_CONFIG_UNDEF_INT)
        INFO(MCCL_ENV, "Comm config maxCTAs reset to MCCL_MAX_CTAS=%d", maxCTAsEnv);
      comm->config.maxCTAs = maxCTAsEnv;
    }
  }

  /* override configuration with env variable. */
  nChannelsPerNetPeerEnv = mcclParamNChannelsPerNetPeer();
  if (nChannelsPerNetPeerEnv != MCCL_CONFIG_UNDEF_INT) {
    if (nChannelsPerNetPeerEnv <= 0)
      INFO(MCCL_ENV, "MCCL_NCHANNELS_PER_NET_PEER %d is too low, leaving it set at %d", nChannelsPerNetPeerEnv, comm->config.nChannelsPerNetPeer);
    else {
      if (comm->config.nChannelsPerNetPeer != MCCL_CONFIG_UNDEF_INT)
        INFO(MCCL_ENV, "Comm config nChannelsPerNetPeer reset to MCCL_NCHANNELS_PER_NET_PEER=%d", nChannelsPerNetPeerEnv);
      comm->config.nChannelsPerNetPeer = nChannelsPerNetPeerEnv;
    }
  }

  mtlinkUtilCentricSchedEnableEnv = mcclParamMtlinkUtilCentricSchedEnable();
  if (mtlinkUtilCentricSchedEnableEnv != MCCL_CONFIG_UNDEF_INT) {
    if (mtlinkUtilCentricSchedEnableEnv != 0 && mtlinkUtilCentricSchedEnableEnv != 1)
      INFO(MCCL_ENV, "MCCL_MTLINK_UTIL_CENTRIC_SCHED_ENABLE %d is not valid, leaving it set at %d", mtlinkUtilCentricSchedEnableEnv, comm->config.mtlinkCentricSched);
    else {
      if (comm->config.mtlinkCentricSched != MCCL_CONFIG_UNDEF_INT)
        INFO(MCCL_ENV, "Comm config mtlinkCentricSched reset to MCCL_MTLINK_UTIL_CENTRIC_SCHED_ENABLE=%d", mtlinkUtilCentricSchedEnableEnv);
      comm->config.mtlinkCentricSched = mtlinkUtilCentricSchedEnableEnv;
    }
  }

  graphMixingSupportEnv = mcclParamGraphMixingSupport();
  if (__atomic_load_n(&mcclParamGraphMixingSupportSource, __ATOMIC_RELAXED) == MCCL_PARAM_VALUE_SOURCE_ENV_PLUGIN) {
    if (graphMixingSupportEnv != 0 && graphMixingSupportEnv != 1) {
      INFO(MCCL_ENV, "MCCL_GRAPH_MIXING_SUPPORT %lld is not valid, leaving it set at %d",
           (long long)graphMixingSupportEnv, comm->config.graphUsageMode);
    } else {
      // graphUsageMode uses a wider enum; env knob only exposes disable(0) and fully enable(2).
      if (comm->config.graphUsageMode != MCCL_CONFIG_UNDEF_INT)
        INFO(MCCL_ENV, "Comm config graphUsageMode reset to %d by MCCL_GRAPH_MIXING_SUPPORT=%lld",
             graphMixingSupportEnv == 1 ? 2 : 0, (long long)graphMixingSupportEnv);
      comm->config.graphUsageMode = static_cast<int>(graphMixingSupportEnv == 1 ? 2 : 0);
    }
  }

  maxP2pPeersEnv = mcclParamMaxP2pPeers();
  if (maxP2pPeersEnv != MCCL_CONFIG_UNDEF_INT) {
    if (maxP2pPeersEnv <= 0)
      INFO(MCCL_ENV, "MCCL_P2P_MAX_PEERS %lld is too low, leaving it set at %d",
           (long long)maxP2pPeersEnv, comm->config.maxP2pPeers);
    else if (maxP2pPeersEnv > MCCL_MAX_P2P_PEERS_LIMIT)
      INFO(MCCL_ENV, "MCCL_P2P_MAX_PEERS %lld exceeds upper limit %d, leaving it set at %d",
           (long long)maxP2pPeersEnv, MCCL_MAX_P2P_PEERS_LIMIT, comm->config.maxP2pPeers);
    else {
      if (comm->config.maxP2pPeers != MCCL_CONFIG_UNDEF_INT)
        INFO(MCCL_ENV, "Comm config maxP2pPeers reset to MCCL_P2P_MAX_PEERS=%lld", (long long)maxP2pPeersEnv);
      comm->config.maxP2pPeers = static_cast<int>(maxP2pPeersEnv);
    }
  }

  envNetName = mcclGetEnv("MCCL_NET");
  if (envNetName)
    tmpNetName = envNetName;
  if (tmpNetName != NULL) {
    if (comm->config.netName != MCCL_CONFIG_UNDEF_PTR)
      INFO(MCCL_ENV, "Comm config netName reset to MCCL_NET=%s", tmpNetName);
    int netNameLen = strlen(tmpNetName) + 1;
    comm->config.netName = (char*)malloc(netNameLen);
    memcpy((void*)comm->config.netName, tmpNetName, netNameLen);
  } else {
    comm->config.netName = NULL;
  }

  splitShareEnv = mcclParamCommSplitShareResources();
  if (splitShareEnv != MCCL_CONFIG_UNDEF_INT) {
    if (comm->config.splitShare != MCCL_CONFIG_UNDEF_INT)
      INFO(MCCL_ENV, "Comm config splitShare reset to MCCL_COMM_SPLIT_SHARE_RESOURCES=%d", splitShareEnv);
    comm->config.splitShare = splitShareEnv;
  }
  shrinkShareEnv = mcclParamCommShrinkShareResources();
  if (shrinkShareEnv != MCCL_CONFIG_UNDEF_INT) {
    if (comm->config.shrinkShare != MCCL_CONFIG_UNDEF_INT)
      INFO(MCCL_ENV, "Comm config shrinkShare reset to MCCL_COMM_SHRINK_SHARE_RESOURCES=%d", shrinkShareEnv);
    comm->config.shrinkShare = shrinkShareEnv;
  }

  // MCCL_COLLNET_ENABLE needs to be reloaded each time for comm init
  // since users might change the env on the fly to enable/disable collnet
  collnetEnableEnv = mcclGetEnv("MCCL_COLLNET_ENABLE");
  if (collnetEnableEnv != NULL) {
    int collnetEnableInt = (int)strtol(collnetEnableEnv, NULL, 0);
    if (collnetEnableInt != MCCL_CONFIG_UNDEF_INT) {
      if (comm->config.collnetEnable != MCCL_CONFIG_UNDEF_INT)
        INFO(MCCL_ENV, "Comm config collnetEnable reset to MCCL_COLLNET_ENABLE=%d", collnetEnableInt);
      comm->config.collnetEnable = collnetEnableInt;
      INFO(MCCL_ENV, "MCCL_COLLNET_ENABLE set by environment to %d.", collnetEnableInt);
    }
  }

  ctaPolicyEnv = mcclParamCtaPolicy();
  if (ctaPolicyEnv != MCCL_CONFIG_UNDEF_INT) {
    if (comm->config.CTAPolicy != MCCL_CONFIG_UNDEF_INT)
      INFO(MCCL_ENV, "Comm config CTAPolicy reset to MCCL_CTA_POLICY=%d", ctaPolicyEnv);
    comm->config.CTAPolicy = ctaPolicyEnv;
  }

  mtlsCTAsEnv = mcclParamMtlsChannels();
  if (mtlsCTAsEnv != MCCL_CONFIG_UNDEF_INT) {
    if (comm->config.mtlsCTAs != MCCL_CONFIG_UNDEF_INT)
      INFO(MCCL_ENV, "Comm config mtlsCTAs reset to MCCL_MTLS_NCHANNELS=%d", mtlsCTAsEnv);
    comm->config.mtlsCTAs = mtlsCTAsEnv;
  }

  /* cap channels if needed */
  if (comm->config.minCTAs > MAXCHANNELS) {
    INFO(MCCL_ENV, "minCTAs %d is larger than #channels upper limit %d, cap it to %d", comm->config.minCTAs, MAXCHANNELS, MAXCHANNELS);
    comm->config.minCTAs = MAXCHANNELS;
  }

  if (comm->config.maxCTAs > MAXCHANNELS) {
    INFO(MCCL_ENV, "maxCTAs %d is larger than #channels upper limit %d, cap it to %d", comm->config.maxCTAs, MAXCHANNELS, MAXCHANNELS);
    comm->config.maxCTAs = MAXCHANNELS;
  }

  if (comm->config.minCTAs > comm->config.maxCTAs) {
    INFO(MCCL_ENV, "minCTAs %d is larger than maxCTAs %d, set both to %d", comm->config.minCTAs, comm->config.maxCTAs, comm->config.maxCTAs);
    comm->config.minCTAs = comm->config.maxCTAs;
  }

  if (comm->config.splitShare != 1 && comm->config.splitShare != 0) {
    INFO(MCCL_ENV, "splitShare %d is not a valid value 0/1, set it to 0", comm->config.splitShare);
    comm->config.splitShare = 0;
  }

  if (comm->config.collnetEnable != 1 && comm->config.collnetEnable != 0) {
    INFO(MCCL_ENV, "collnetEnable %d is not a valid value 0/1, set it to 0", comm->config.collnetEnable);
    comm->config.collnetEnable = 0;
  }

  if (comm->config.CTAPolicy < MCCL_CTA_POLICY_DEFAULT || comm->config.CTAPolicy > MCCL_CTA_POLICY_ZERO) {
    INFO(MCCL_ENV, "CTAPolicy %d is not a valid value, set it to %d", comm->config.CTAPolicy, MCCL_CTA_POLICY_DEFAULT);
    comm->config.CTAPolicy = MCCL_CTA_POLICY_DEFAULT;
  }

  if (comm->config.mtlsCTAs != MCCL_CONFIG_UNDEF_INT && comm->config.mtlsCTAs <= 0) {
    INFO(MCCL_ENV, "mtlsCTAs %d is not a valid value, MCCL will decide the default value automatically", comm->config.mtlsCTAs);
    comm->config.mtlsCTAs = MCCL_CONFIG_UNDEF_INT;
  }

  return ret;
}

static mcclResult_t copyCommConfig(mcclComm_t childComm, mcclComm_t parnet) {
  memcpy(&childComm->config, &parnet->config, sizeof(mcclConfig_t));
  MCCLCHECK(envConfigOverride(childComm));
  return mcclSuccess;
}

static mcclResult_t parseCommConfig(mcclComm_t comm, mcclConfig_t *config) {
  mcclResult_t ret = mcclSuccess;
  mcclConfig_t internalConfig;
  mcclConfig_t* internalConfigPtr = &internalConfig;
  MCCLCHECK(mcclConfigDecode(config, internalConfigPtr));
  if (mcclConfigCheckExtensions(internalConfigPtr) != mcclSuccess) {
    WARN("Explicit NCCL 2.32 config extensions are not yet supported");
    return mcclInvalidUsage;
  }

  /* check input config attributes, -1 means user-undefined and we should use default value from MCCL. */
  if (internalConfigPtr->blocking != MCCL_CONFIG_UNDEF_INT && internalConfigPtr->blocking != 0 && internalConfigPtr->blocking != 1) {
    WARN("Invalid config blocking attribute value %d", internalConfigPtr->blocking);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->cgaClusterSize != MCCL_CONFIG_UNDEF_INT && internalConfigPtr->cgaClusterSize < 0) {
    WARN("Invalid config cgaClusterSize attribute value %d", internalConfigPtr->cgaClusterSize);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if ((internalConfigPtr->minCTAs != MCCL_CONFIG_UNDEF_INT &&
    internalConfigPtr->minCTAs <= 0) ||
    (internalConfigPtr->maxCTAs != MCCL_CONFIG_UNDEF_INT &&
      internalConfigPtr->maxCTAs <= 0) ||
    (internalConfigPtr->minCTAs > internalConfigPtr->maxCTAs)) {
    WARN("Invalid config min/max channels attribute value %d/%d", internalConfigPtr->minCTAs, internalConfigPtr->maxCTAs);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->splitShare != MCCL_CONFIG_UNDEF_INT && internalConfigPtr->splitShare != 0 && internalConfigPtr->splitShare != 1) {
    WARN("Invalid config splitShare attribute value %d", internalConfigPtr->splitShare);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->collnetEnable != MCCL_CONFIG_UNDEF_INT && (internalConfigPtr->collnetEnable < 0 || internalConfigPtr->collnetEnable > 1)) {
    WARN("Invalid config collnetEnable attribute value %d", internalConfigPtr->collnetEnable);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->CTAPolicy != MCCL_CONFIG_UNDEF_INT && (internalConfigPtr->CTAPolicy < MCCL_CTA_POLICY_DEFAULT ||
    internalConfigPtr->CTAPolicy > MCCL_CTA_POLICY_ZERO)) {
    WARN("Invalid config policy attribute value %d", internalConfigPtr->CTAPolicy);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->shrinkShare != MCCL_CONFIG_UNDEF_INT && internalConfigPtr->shrinkShare != 0 && internalConfigPtr->shrinkShare != 1) {
    WARN("Invalid config shrinkShare attribute value %d", internalConfigPtr->shrinkShare);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->mtlsCTAs != MCCL_CONFIG_UNDEF_INT && internalConfigPtr->mtlsCTAs <= 0) {
    WARN("Invalid config mtlsCTAs attribute value %d", internalConfigPtr->mtlsCTAs);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->nChannelsPerNetPeer != MCCL_CONFIG_UNDEF_INT && (internalConfigPtr->nChannelsPerNetPeer <= 0 || internalConfigPtr->nChannelsPerNetPeer > MAXCHANNELS)) {
    WARN("Invalid config nChannelsPerNetPeer attribute value %d", internalConfigPtr->nChannelsPerNetPeer);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->mtlinkCentricSched != MCCL_CONFIG_UNDEF_INT && internalConfigPtr->mtlinkCentricSched != 0 && internalConfigPtr->mtlinkCentricSched != 1) {
    WARN("Invalid config mtlinkCentricSched attribute value %d", internalConfigPtr->mtlinkCentricSched);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->graphUsageMode != MCCL_CONFIG_UNDEF_INT &&
      internalConfigPtr->graphUsageMode != 0 &&
      internalConfigPtr->graphUsageMode != 1 &&
      internalConfigPtr->graphUsageMode != 2) {
    WARN("Invalid config graphUsageMode attribute value %d", internalConfigPtr->graphUsageMode);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->numRmaCtx != MCCL_CONFIG_UNDEF_INT && internalConfigPtr->numRmaCtx <= 0) {
    WARN("Invalid config numRmaCtx attribute value %d", internalConfigPtr->numRmaCtx);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->maxP2pPeers != MCCL_CONFIG_UNDEF_INT &&
      (internalConfigPtr->maxP2pPeers <= 0 || internalConfigPtr->maxP2pPeers > MCCL_MAX_P2P_PEERS_LIMIT)) {
    WARN("Invalid config maxP2pPeers attribute value %d", internalConfigPtr->maxP2pPeers);
    ret = mcclInvalidArgument;
    goto fail;
  }

  /* default config value can be tuned on different platform. */
  MCCL_CONFIG_DEFAULT(internalConfigPtr, blocking, MCCL_CONFIG_UNDEF_INT, 1, "Blocking", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, cgaClusterSize, MCCL_CONFIG_UNDEF_INT, 4, "CGA cluster size", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, minCTAs, MCCL_CONFIG_UNDEF_INT, 1, "Min CTAs", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, maxCTAs, MCCL_CONFIG_UNDEF_INT, MAXCHANNELS, "Max CTAs", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, netName, MCCL_CONFIG_UNDEF_PTR, NULL, "Net name", "%s");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, splitShare, MCCL_CONFIG_UNDEF_INT, 0, "Split share", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, trafficClass, MCCL_CONFIG_UNDEF_INT, MCCL_CONFIG_UNDEF_INT, "Traffic class", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, commName, MCCL_CONFIG_UNDEF_PTR, NULL, "Comm name", "%s");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, collnetEnable, MCCL_CONFIG_UNDEF_INT, 0, "Collnet enable", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, CTAPolicy, MCCL_CONFIG_UNDEF_INT, MCCL_CTA_POLICY_DEFAULT, "CTA policy flags", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, shrinkShare, MCCL_CONFIG_UNDEF_INT, 0, "shrinkShare", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, mtlsCTAs, MCCL_CONFIG_UNDEF_INT, MCCL_CONFIG_UNDEF_INT, "mtlsCTAs", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, nChannelsPerNetPeer, MCCL_CONFIG_UNDEF_INT,
                      MCCL_CONFIG_UNDEF_INT, "nChannelsPerNetPeer", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, mtlinkCentricSched, MCCL_CONFIG_UNDEF_INT, 0, "mtlinkCentricSched", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, graphUsageMode, MCCL_CONFIG_UNDEF_INT,
                      MCCL_CONFIG_UNDEF_INT, "graphUsageMode", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, numRmaCtx, MCCL_CONFIG_UNDEF_INT, 1, "numRmaCtx", "%d");
  MCCL_CONFIG_DEFAULT(internalConfigPtr, maxP2pPeers, MCCL_CONFIG_UNDEF_INT, MCCL_CONFIG_UNDEF_INT, "maxP2pPeers", "%d");

  /* assign config to communicator */
  comm->config = internalConfig;
  MCCLCHECKGOTO(envConfigOverride(comm), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

static void mcclCommInitJobFree(void* _job) {
  struct mcclCommInitRankAsyncJob* job = (struct mcclCommInitRankAsyncJob*)_job;
  free(job->commId);
  free(_job);
}

static mcclResult_t mcclCommInitRankDev(mcclComm_t* newcomm, int nranks, int nId, mcclUniqueId* commId, int myrank, int musaDev, mcclConfig_t *config, const char funcName[]) {
  if (nId <= 0 || nId > nranks) {
    WARN("improper usage of mcclCommInitRank: nId = %d, nranks=%d", nId, nranks);
    return mcclInvalidArgument;
  }
  mcclResult_t res = mcclSuccess;
  const char* commIdEnv = NULL;
  mcclComm_t comm = NULL;
  struct mcclCommInitRankAsyncJob* job = NULL;
  bool launchedJob = false;
  // first call mcclInit, this will setup the environment
  MCCLCHECKGOTO(mcclInit(), res, fail);

  if (mcclDebugLevel > MCCL_LOG_WARN || (mcclDebugLevel != MCCL_LOG_NONE && myrank == 0)) {
    static std::once_flag once;
    std::call_once(once, showVersion);
  }
  // Make sure the MUSA runtime is initialized.
  MUSACHECKGOTO(musaFree(NULL), res, fail);

  MCCLCHECKGOTO(PtrCheck(newcomm, "CommInitRank", "newcomm"), res, fail);
  MCCLCHECKGOTO(PtrCheck(config, "CommInitRank", "config"), res, fail);
  INFO(MCCL_INIT, "mcclCommInitRankDev caller %s config size %zu currentSize %zu",
       funcName, config->size, sizeof(mcclConfig_t));
  if (nranks < 1 || myrank < 0 || myrank >= nranks) {
    WARN("Invalid rank requested : %d/%d", myrank, nranks);
    res = mcclInvalidArgument;
    goto fail;
  }

  MCCLCHECKGOTO(mcclCalloc(&comm, 1), res, fail);
  MCCLCHECKGOTO(mcclCalloc(&comm->abortFlag, 1), res, fail);
  MCCLCHECKGOTO(mcclMusaHostCalloc(&comm->abortFlagDev, 1), res, fail);
  MCCLCHECKGOTO(mcclCalloc(&comm->abortFlagRefCount, 1), res, fail);
  comm->startMagic = comm->endMagic = MCCL_MAGIC; // Used to detect comm corruption.
  *comm->abortFlagRefCount = 1;
  MCCLCHECKGOTO(parseCommConfig(comm, config), res, fail);
  // Auto-enable muMem when the CE collective path is explicitly requested via
  /* start with mcclInProgress and will be changed to mcclSuccess if init succeeds. */
  comm->initState = mcclInProgress;
  *newcomm = comm;

  MCCLCHECKGOTO(mcclCalloc(&job, 1), res, fail);
  job->nId = nId;
  job->comm = comm;
  job->nranks = nranks;
  job->myrank = myrank;
  job->musaDev = musaDev;
  snprintf(job->funcName, MCCL_COMMINIT_FUNCNAME_LEN, "%s", funcName);
  // need to copy the commIds to allow async commInit and to avoid alignement issues when casting from mcclUNiqueId and mcclBootstrapHandle
  // mcclUniqueIds and mcclBootstrapHandle don't have the same alignment requirements.
  // Therefore the array of Ids coming from the user might not be properly aligned to be cast into a mcclBootstrapHandle
  // copying into allocated memory guarantees that the memory is properly aligned for any objects, removing that issue
  MCCLCHECKGOTO(mcclCalloc(&job->commId, nId), res, fail);
  memcpy(job->commId, commId, nId * MCCL_UNIQUE_ID_BYTES);

  commIdEnv = mcclGetEnv("MCCL_COMM_ID");
  if (commIdEnv && myrank == 0) {
    INFO(MCCL_ENV, "MCCL_COMM_ID set by environment to %s", commIdEnv);
    if (nId > 1) {
      INFO(MCCL_INIT | MCCL_ENV, "MCCL_COMM_ID cannot be used with more than one mcclUniqueId");
      job->nId = 1;
    }
    // start the bootstrap root before bootstrapping, use only the first handle
    MCCLCHECKGOTO(bootstrapCreateRoot((struct mcclBootstrapHandle*)&job->commId[0], true), res, fail);
  }
  launchedJob = true;
  MCCLCHECKGOTO(mcclAsyncLaunch((struct mcclAsyncJob*)job, mcclCommInitRankFunc, NULL, mcclCommInitJobFree, comm), res, fail);

exit:
  return mcclGroupErrCheck(res);
fail:
  if (job && !launchedJob) mcclCommInitJobFree(job);
  if (comm) {
    free(comm->abortFlag);
    if (comm->abortFlagDev) (void)mcclMusaHostFree((void*)comm->abortFlagDev);
    free(comm->abortFlagRefCount);
    free(comm);
  }
  if (newcomm) *newcomm = NULL;
  goto exit;
}

MCCL_API(mcclResult_t, mcclCommInitRank, mcclComm_t* newcomm, int nranks, mcclUniqueId commId, int myrank);
mcclResult_t mcclCommInitRank(mcclComm_t* newcomm, int nranks, mcclUniqueId commId, int myrank) {
  MCCLCHECK(mcclInitEnv());
  MTTX3_RANGE(McclNvtxParamsCommInitRank)
  // Load the MUSA driver and dlsym hooks (can fail on old drivers)
  (void)mcclMusaLibraryInit();

  int musaDev;
  mcclConfig_t config = MCCL_CONFIG_INITIALIZER;
  MUSACHECK(musaGetDevice(&musaDev));

  MCCLCHECK(mcclCommInitRankDev(newcomm, nranks, 1, &commId, myrank, musaDev, &config, __func__));

  MTTX3_RANGE_ADD_PAYLOAD(CommInitRank, McclNvtxParamsCommInitRankSchema,
    MTTX3_PAYLOAD((*newcomm)->commHash, nranks, myrank, musaDev));

  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommInitAll, mcclComm_t* comms, int ndev, const int* devlist);
mcclResult_t mcclCommInitAll(mcclComm_t* comms, int ndev, const int* devlist) {
  mcclResult_t ret = mcclSuccess;
  int totalnDev;
  int *gpuFlags = NULL;
  mcclConfig_t config = MCCL_CONFIG_INITIALIZER;
  int oldDev = 0;

  MTTX3_RANGE(McclNvtxParamsCommInitAll);
  INFO(MCCL_INIT, "mcclCommInitAll config size %zu", config.size);

  // Load the MUSA driver and dlsym hooks (can fail on old drivers)
  (void)mcclMusaLibraryInit();

  MUSACHECK(musaGetDevice(&oldDev));
  if (ndev < 0) {
    WARN("Invalid device count requested : %d", ndev);
    ret = mcclInvalidArgument;
    goto fail;
  }
  if (ndev == 0) goto exit;
  MCCLCHECKGOTO(PtrCheck(comms, "CommInitAll", "comms"), ret, fail);

  MUSACHECKGOTO(musaGetDeviceCount(&totalnDev), ret, fail);
  if (devlist) {
    MCCLCHECKGOTO(mcclCalloc(&gpuFlags, totalnDev), ret, fail);
    for (int i = 0; i < ndev; ++i) {
      /* invalid device check. */
      if (devlist[i] < 0 || devlist[i] >= totalnDev) {
        WARN("Invalid device %d (totalnDev=%d)", devlist[i], totalnDev);
        ret = mcclInvalidArgument;
        goto fail;
      }

      /* duplicate device check. */
      if (gpuFlags[devlist[i]] != 0) {
        ret = mcclInvalidUsage;
        goto fail;
      }

      gpuFlags[devlist[i]] = 1;
    }
    free(gpuFlags);
    gpuFlags = nullptr;
  }

  mcclUniqueId uniqueId;
  MCCLCHECKGOTO(mcclGetUniqueId(&uniqueId), ret, fail);
  MCCLCHECKGOTO(mcclGroupStartInternal(), ret, fail);
  for (int i=0; i<ndev; i++) {
    // Ignore return codes .. we need to call mcclGroupEnd to clean up anyway
    int dev = devlist ? devlist[i] : i;
    MUSACHECKGOTO(musaSetDevice(dev), ret, fail);
    mcclCommInitRankDev(comms+i, ndev,1, &uniqueId, i, dev, &config, __func__);
  }
  MCCLCHECKGOTO(mcclGroupEndInternal(), ret, fail);

  if (comms != NULL && comms[0] != NULL) {
    MTTX3_RANGE_ADD_PAYLOAD(CommInitAll, McclNvtxParamsCommInitAllSchema,
      MTTX3_PAYLOAD(comms[0]->commHash, ndev));
  }

exit:
  (void)musaSetDevice(oldDev);
  free(gpuFlags);
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclCommSetAsyncError(mcclComm_t comm, mcclResult_t nextState) {
  if (nextState < 0 || nextState >= mcclNumResults || comm == NULL) {
    WARN("mcclCommSetAsyncError: error comm %p sets state %d", comm, nextState);
    return mcclInvalidArgument;
  }

  __atomic_store_n(&comm->asyncResult, nextState, __ATOMIC_RELEASE);
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommInitRankConfig, mcclComm_t* comm, int nranks, mcclUniqueId commId, int myrank, mcclConfig_t *config);
mcclResult_t mcclCommInitRankConfig(mcclComm_t *newcomm, int nranks, mcclUniqueId commId, int myrank, mcclConfig_t *config) {
  int musaDev;
  mcclResult_t ret = mcclSuccess;
  mcclConfig_t internalConfig = MCCL_CONFIG_INITIALIZER;
  mcclConfig_t *internalConfigPtr = NULL;

  MCCLCHECK(mcclInitEnv());
  MTTX3_RANGE(McclNvtxParamsCommInitRankConfig);

  MCCLCHECK(mcclGroupStartInternal());

  (void)mcclMusaLibraryInit();
  MUSACHECK(musaGetDevice(&musaDev));

  if (config == NULL)
    internalConfigPtr = &internalConfig;
  else
    internalConfigPtr = config;
  INFO(MCCL_INIT, "mcclCommInitRankConfig config size %zu currentSize %zu",
       internalConfigPtr->size, sizeof(mcclConfig_t));
  MCCLCHECKGOTO(mcclCommInitRankDev(newcomm, nranks, 1, &commId, myrank, musaDev, internalConfigPtr, __func__), ret, fail);

exit:
  mcclGroupErrCheck(ret);
  MCCLCHECK(mcclGroupEndInternal());
  if (newcomm && *newcomm) {
    if (!(*newcomm)->config.blocking) {
      (void) mcclCommGetAsyncError(*newcomm, &ret);
    }
    MTTX3_RANGE_ADD_PAYLOAD(CommInitRankConfig, McclNvtxParamsCommInitRankSchema,
      MTTX3_PAYLOAD((*newcomm)->commHash, nranks, myrank, musaDev));
  }
  return ret;
fail:
  if (newcomm && *newcomm && !(*newcomm)->config.blocking) (void) mcclCommSetAsyncError(*newcomm, ret);
  goto exit;
}

MCCL_API(mcclResult_t, mcclAceCommInitRank, mcclComm_t* newcomm, int nranks, mcclUniqueId commId, int rank);
mcclResult_t mcclAceCommInitRank(mcclComm_t* newcomm, int nranks, mcclUniqueId commId, int rank) {
  mcclMuMemForceForCe();
  mcclConfig_t config = MCCL_CONFIG_INITIALIZER;
  config.CTAPolicy = MCCL_CTA_POLICY_ZERO;
  INFO(MCCL_INIT, "mcclAceCommInitRank config size %zu", config.size);
  return mcclCommInitRankConfig(newcomm, nranks, commId, rank, &config);
}

MCCL_API(mcclResult_t, mcclCommInitRankScalable, mcclComm_t* newcomm, int nranks, int myrank, int nId, mcclUniqueId* commId, mcclConfig_t* config);
mcclResult_t mcclCommInitRankScalable(mcclComm_t* newcomm, int nranks, int myrank, int nId, mcclUniqueId* commId, mcclConfig_t* config) {
  MCCLCHECK(mcclInitEnv());
  MTTX3_RANGE(McclNvtxParamsCommInitRankScalable);

  int musaDev;
  mcclResult_t ret = mcclSuccess;
  mcclConfig_t internalConfig = MCCL_CONFIG_INITIALIZER;
  mcclConfig_t *internalConfigPtr = NULL;
  MCCLCHECK(mcclGroupStartInternal());

  (void)mcclMusaLibraryInit();
  MUSACHECK(musaGetDevice(&musaDev));

  if (config == NULL)
    internalConfigPtr = &internalConfig;
  else
    internalConfigPtr = config;
  MCCLCHECKGOTO(mcclCommInitRankDev(newcomm, nranks, nId, commId, myrank, musaDev, internalConfigPtr, __func__), ret, fail);

exit:
  mcclGroupErrCheck(ret);
  MCCLCHECK(mcclGroupEndInternal());
  if (newcomm && *newcomm) {
    if (!(*newcomm)->config.blocking) {
      (void) mcclCommGetAsyncError(*newcomm, &ret);
    }
    MTTX3_RANGE_ADD_PAYLOAD(CommInitRankScalable, McclNvtxParamsCommInitRankSchema,
      MTTX3_PAYLOAD((*newcomm)->commHash, nranks, myrank, musaDev));
  }
  return ret;
fail:
  if (newcomm && *newcomm && !(*newcomm)->config.blocking) (void) mcclCommSetAsyncError(*newcomm, ret);
  goto exit;
}

static mcclResult_t commDestroySync(struct mcclAsyncJob* job_) {
  struct mcclCommFinalizeAsyncJob* job = (struct mcclCommFinalizeAsyncJob*) job_;
  mcclComm_t comm = job->comm;
  mcclResult_t ret = mcclSuccess;

  MUSACHECKGOTO(musaSetDevice(comm->musaDev), ret, fail);

  TRACE(MCCL_INIT, "Destroying comm %p rank %d abortFlag %d asyncResult %d", comm, comm->rank, *comm->abortFlag, comm->asyncResult);

  if (comm->initState == mcclSuccess) {
    if ((ret = mcclStrongStreamSynchronize(&comm->sharedRes->hostStream)) != mcclSuccess) {
      WARN("commDestroySync: comm %p rank %d sync hostStream error %d\n", comm, comm->rank, ret);
    }
    if ((ret = mcclStrongStreamSynchronize(&comm->sharedRes->deviceStream)) != mcclSuccess) {
      WARN("commDestroySync: comm %p rank %d sync deviceStream error %d\n", comm, comm->rank, ret);
    }

    MCCLCHECKGOTO(mcclCommPollEventCallbacks(comm, true), ret, fail);
    MCCLCHECKGOTO(mcclCommPollCallbacks(comm, false), ret, fail);
    // Keep polling until every graph destructor has enqueued and reclaimed its persistent plan list.
    while (comm->localPersistentRefs != 0) {
      MCCLCHECKGOTO(mcclCommPollCallbacks(comm, /*waitSome=*/true), ret, fail);
    }
    while (!mcclIntruQueueEmpty(&comm->legacyRegCleanupQueue)) {
      struct mcclCommCallback* cb = mcclIntruQueueDequeue(&comm->legacyRegCleanupQueue);
      if (cb->fn(comm, cb) != mcclSuccess) {
        WARN("Legacy IPC cleanup callback failed comm %p (rank = %d) cb %p", comm, comm->rank, cb);
      }
    }
  }

  if ((ret = mcclProxyStop(comm)) != mcclSuccess) {
    WARN("mcclProxyStop: comm %p (rank = %d) destroys proxy resource error %d", comm, comm->rank, ret);
  }

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t commCleanup(mcclComm_t comm) {
  INFO(MCCL_INIT, "commCleanup START comm %p rank %d", comm, comm->rank);
  MUSACHECK(musaSetDevice(comm->musaDev));
  if (comm->tuner != NULL) {
    MCCLCHECK(comm->tuner->finalize(comm->tunerContext));
    MCCLCHECK(mcclTunerPluginUnload(comm));
  }
  MCCLCHECK(commFree(comm));
  INFO(MCCL_INIT, "commCleanup END");
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommFinalize, mcclComm_t comm);
mcclResult_t mcclCommFinalize(mcclComm_t comm) {
  MTTX3_RANGE(McclNvtxParamsCommFinalize);

  mcclResult_t ret = mcclSuccess;
  struct mcclCommFinalizeAsyncJob *job = NULL;

  MCCLCHECK(mcclGroupStartInternal());
  if (comm == NULL) goto exit;

  /* wait comm ready before finalize. */
  MCCLCHECKGOTO(mcclCommEnsureReady(comm), ret, fail);

  /* prevent double finalize. */
  if (comm->finalizeCalled) {
    ret = mcclInvalidArgument;
    goto fail;
  }

  comm->finalizeCalled = true;
  /* launch async thread to finalize comm. */
  MCCLCHECKGOTO(mcclCalloc(&job, 1), ret, fail);
  job->comm = comm;
  MCCLCHECKGOTO(mcclAsyncLaunch((struct mcclAsyncJob*)job, commDestroySync, NULL, free, comm), ret, fail);

exit:
  mcclGroupErrCheck(ret);
  MCCLCHECK(mcclGroupEndInternal());
  if (comm) {
    if (!comm->config.blocking) {
      MCCLCHECK(mcclCommGetAsyncError(comm, &ret));
    }
    MTTX3_RANGE_ADD_PAYLOAD(CommFinalize, McclNvtxParamsCommFinalizeSchema,
      MTTX3_PAYLOAD(comm->commHash));
  }
  return ret;
fail:
  if (comm && !comm->config.blocking) (void) mcclCommSetAsyncError(comm, ret);
  goto exit;
}

static mcclResult_t commReclaim(struct mcclAsyncJob* job_) {
  struct mcclCommFinalizeAsyncJob* job = (struct mcclCommFinalizeAsyncJob*) job_;
  mcclComm_t comm = job->comm;
  mcclResult_t ret = mcclSuccess;
  INFO(MCCL_INIT, "commReclaim START comm %p rank %d", comm, comm->rank);

  if (comm->intraComm0 != NULL) {
    int curRankCnt;
    int curRank; /* Debug info */
    int intraRanks = comm->intraRanks;
    mcclComm_t intracomm0 = comm->intraComm0;
    int *finalizeRankCnt = &intracomm0->finalizeRankCnt;

    assert(intracomm0 != NULL && finalizeRankCnt != NULL);
    curRankCnt = __atomic_add_fetch(finalizeRankCnt, 1, __ATOMIC_ACQ_REL);
    if (curRankCnt == intraRanks) {
      mcclComm_t curIntraComm;
      mcclComm_t nextIntraComm = intracomm0;

      /* this is  the last call to mcclCommDestroy/Abort, we need to make sure all comms
       * in the process have been finalized before we free local resources. */
      while (nextIntraComm) {
        curIntraComm = nextIntraComm;
        curRank = curIntraComm->rank;
        nextIntraComm = nextIntraComm->intraNext;

        if (curIntraComm->finalizeCalled == false) {
          struct mcclCommFinalizeAsyncJob job;
          job.comm = curIntraComm;
          /* every comm aborts, commDestroySync should not be blocked. */
          if ((ret = commDestroySync((struct mcclAsyncJob*) &job)) != mcclSuccess)
            WARN("commReclaim: comm %p (rank = %d) in commDestroySync, error %d", curIntraComm, curRank, ret);
        }
      }

      /* free local resources. */
      nextIntraComm = intracomm0;
      while (nextIntraComm) {
        curIntraComm = nextIntraComm;
        curRank = curIntraComm->rank;
        nextIntraComm = nextIntraComm->intraNext;

        if ((ret = commCleanup(curIntraComm)) != mcclSuccess) {
          // We pass a freed pointer, but we don't dereference; we merely print its value, so it's OK.
          // coverity[pass_freed_arg]
          WARN("commReclaim: cleanup comm %p rank %d failed in destroy/abort, error %d", curIntraComm, curRank, ret);
        }
      }
    }
  }

  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommDestroy, mcclComm_t comm);
mcclResult_t mcclCommDestroy(mcclComm_t comm) {
  if (comm == NULL) {
    MCCL_MTTX3_FUNC_RANGE;
    return mcclSuccess;
  }

  int rank = comm->rank, nranks = comm->nRanks, musaDev = comm->musaDev;
  struct mcclCommFinalizeAsyncJob *job = NULL;
  mcclResult_t res = mcclSuccess;

  MTTX3_FUNC_WITH_PARAMS(CommDestroy, McclNvtxParamsCommInitRank,
    MTTX3_PAYLOAD(comm->commHash, nranks, rank, musaDev));

  TRACE(MCCL_INIT, "comm %p rank %d nRanks %d musaDev %d busId %lx", comm, rank, nranks, musaDev, comm->busId);
  INFO(MCCL_INIT, "mcclCommDestroy START comm %p rank %d", comm, rank);
  MCCLCHECK(mcclGroupStartInternal());
  // Try and prevent a double free of the comm struct (user error)
  if (comm->rank == -1 || comm->nRanks == -1 || comm->musaDev == -1 || comm->busId == -1) {
    WARN("comm %p has already been destroyed", comm);
    res = mcclInvalidArgument;
    goto exit;
  }

  comm->destroyFlag = 1;
  /* init thread must be joined before we destroy the comm. */
  MCCLCHECK(mcclCommEnsureReady(comm));
  MCCLCHECKGOTO(mcclCalloc(&job, 1), res, fail);
  job->comm = comm;
  MCCLCHECKGOTO(mcclAsyncLaunch((struct mcclAsyncJob*)job, commReclaim, NULL, free, comm), res, fail);
  INFO(MCCL_INIT, "mcclCommDestroy after async launch comm %p rank %d", comm, rank);

exit:
  mcclGroupErrCheck(res);
  MCCLCHECK(mcclGroupEndInternal());
  INFO(MCCL_INIT, "mcclCommDestroy END rank %d res %d", rank, res);
  return res;
fail:
  goto exit;
}

static mcclResult_t setCommAbortFlags(mcclComm_t comm, int value) {
  // Set abort flags
  if (comm->childAbortFlag != nullptr) {
    __atomic_store_n(comm->childAbortFlag, value, __ATOMIC_RELEASE);
    __atomic_store_n(comm->childAbortFlagDev, value, __ATOMIC_RELEASE);
  }
  __atomic_store_n(comm->abortFlag, value, __ATOMIC_RELEASE);
  __atomic_store_n(comm->abortFlagDev, value, __ATOMIC_RELEASE);
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommRevoke, mcclComm_t comm, int revokeFlags);
struct mcclCommRevokeAsyncJob {
  struct mcclAsyncJob base;
  mcclComm_t comm;
};

static mcclResult_t commRevokeAsync(struct mcclAsyncJob* job_) {
  struct mcclCommRevokeAsyncJob* job = (struct mcclCommRevokeAsyncJob*)job_;
  mcclComm_t comm = job->comm;
  mcclResult_t res = mcclSuccess;
  MCCLCHECKGOTO(PtrCheck(comm, "CommRevokeAsync", "comm"), res, exit);
  INFO(MCCL_INIT, "CommRevokeAsync START comm %p rank %d nRanks %d nNodes %d localRank %d musaDev %d",
      comm, comm->rank, comm->nRanks, comm->nNodes, comm->localRank, comm->musaDev);
  MUSACHECKGOTO(musaSetDevice(comm->musaDev), res, exit);
  MCCLCHECKGOTO(mcclStrongStreamSynchronize(&comm->sharedRes->hostStream), res, exit);
  MCCLCHECKGOTO(mcclStrongStreamSynchronize(&comm->sharedRes->deviceStream), res, exit);
  MCCLCHECKGOTO(mcclCommPollEventCallbacks(comm, /*waitSome=*/true), res, exit);
  MCCLCHECKGOTO(mcclCommPollCallbacks(comm, /*waitSome=*/false), res, exit);
  {
    mcclResult_t _tmpret = mcclSuccess;
    if ((_tmpret = mcclProxyStop(comm)) != mcclSuccess) {
      WARN("mcclProxyStop: comm %p (rank = %d) destroys proxy resource error %d", comm, comm->rank, _tmpret);
    }
    if (comm->proxyState && comm->proxyRefCountOld == 0 && comm->proxyState->thread) {
      PTHREADCHECK(pthread_join(comm->proxyState->thread, nullptr), "pthread_join");
      if (comm->proxyState->threadUDS) {
        // UDS support
        PTHREADCHECK(pthread_join(comm->proxyState->threadUDS, nullptr), "pthread_join");
      }
      // Mark threads as joined so later cleanup (e.g., commFree) won't join again
      comm->proxyState->thread = 0;
      comm->proxyState->threadUDS = 0;
    }
  }
  MCCLCHECKGOTO(setCommAbortFlags(comm, 0), res, exit);
exit:
  (void)mcclCommSetAsyncError(comm, res);
  INFO(MCCL_INIT, "CommRevokeAsync END comm %p result %d", comm, res);
  return res;
}

mcclResult_t mcclCommRevoke(mcclComm_t comm, int revokeFlags) {
  MTTX3_RANGE(McclNvtxParamsCommRevoke);

  if (comm == NULL) {
    return mcclSuccess;
  }
  // For now only MCCL_REVOKE_DEFAULT (0) is supported
  if (revokeFlags != MCCL_REVOKE_DEFAULT) {
    return mcclInvalidArgument;
  }
  // Disallow revoke if destroy/finalize in progress
  if (comm->destroyFlag || comm->finalizeCalled) {
    return mcclInvalidArgument;
  }
  // Disallow revoke if revoke in progress
  if (comm->revokedFlag) {
    return mcclInvalidArgument;
  }
  INFO(MCCL_INIT, "comm %p rank %d nRanks %d musaDev %d busId %lx - Revoke START",
      comm, comm->rank, comm->nRanks, comm->musaDev, comm->busId);

  MCCLCHECK(mcclGroupStartInternal());
  (void)setCommAbortFlags(comm,1);
  comm->revokedFlag = 1;
  (void)mcclCommEnsureReady(comm);
  comm->finalizeCalled = true;

  int rank = comm->rank, nranks = comm->nRanks, musaDev = comm->musaDev;
  struct mcclCommRevokeAsyncJob *job = NULL;
  mcclResult_t res = mcclSuccess;

  MTTX3_RANGE_ADD_PAYLOAD(CommRevoke, McclNvtxParamsCommInitRankSchema,
    MTTX3_PAYLOAD(comm->commHash, nranks, rank, musaDev));
  TRACE(MCCL_INIT, "comm %p rank %d nRanks %d musaDev %d busId %lx", comm, rank, nranks, musaDev, comm->busId);

  MCCLCHECKGOTO(mcclCalloc(&job, 1), res, fail);
  job->comm = comm;
  MCCLCHECKGOTO(mcclAsyncLaunch((struct mcclAsyncJob*)job, commRevokeAsync, NULL, free, comm), res, fail);

exit:
  mcclGroupErrCheck(res);
  MCCLCHECK(mcclGroupEndInternal());
  if (comm) {
    if (!comm->config.blocking) {
      MCCLCHECK(mcclCommGetAsyncError(comm, &res));
    }
    MTTX3_RANGE_ADD_PAYLOAD(CommRevoke, McclNvtxParamsCommInitRankSchema,
      MTTX3_PAYLOAD(comm->commHash, nranks, rank, musaDev));
  }
  INFO(MCCL_INIT, "comm %p rank %d nRanks %d musaDev %d busId %lx - Revoke COMPLETE, result %d", comm, rank, nranks, musaDev, comm->busId, res);
  return res;
fail:
  if (comm && !comm->config.blocking) (void) mcclCommSetAsyncError(comm, res);
  goto exit;
}

MCCL_API(mcclResult_t, mcclCommAbort, mcclComm_t comm);
mcclResult_t mcclCommAbort(mcclComm_t comm) {
  MTTX3_RANGE(McclNvtxParamsCommAbort);

  if (comm == NULL) {
    return mcclSuccess;
  }

  INFO(MCCL_INIT, "comm %p rank %d nRanks %d musaDev %d busId %lx - Abort START",
      comm, comm->rank, comm->nRanks, comm->musaDev, comm->busId);

  MCCLCHECK(mcclGroupStartInternal());
  // Ask anything that might still be running on the device to quit
  MCCLCHECK(setCommAbortFlags(comm,1));
  comm->destroyFlag = 1;
  /* init thread must be joined before we destroy the comm,
   * and we should ignore the init error here. */
  (void)mcclCommEnsureReady(comm);

  // once the comm is ready, we can access ranks etc
  int rank = comm->rank, nranks = comm->nRanks, musaDev = comm->musaDev;
  struct mcclCommFinalizeAsyncJob *job = NULL;
  mcclResult_t res = mcclSuccess;

  MTTX3_RANGE_ADD_PAYLOAD(CommAbort, McclNvtxParamsCommInitRankSchema,
    MTTX3_PAYLOAD(comm->commHash, nranks, rank, musaDev));

  TRACE(MCCL_INIT, "comm %p rank %d nRanks %d musaDev %d busId %lx", comm, rank, nranks, musaDev, comm->busId);

  MCCLCHECKGOTO(mcclCalloc(&job, 1), res, fail);
  job->comm = comm;
  MCCLCHECKGOTO(mcclAsyncLaunch((struct mcclAsyncJob*)job, commReclaim, NULL, free, comm), res, fail);

exit:
  mcclGroupErrCheck(res);
  MCCLCHECK(mcclGroupEndInternal());
  return res;
fail:
  goto exit;
}

static void childCommCleanupJob(void* job) {
  struct mcclCommInitRankAsyncJob* initJob = (struct mcclCommInitRankAsyncJob*)job;
  if (initJob->commId) free(initJob->commId);
  if (initJob->excludeRanksList) free(initJob->excludeRanksList);
  free(job);
}

// initializing a child communicator (for both split and shrink)
static mcclResult_t mcclCommInitChildComm(mcclComm_t comm, mcclComm_t* newcomm, bool isShrink, int flags, int color, int key, int* excludeRanksList, int excludeRanksCount,
                                          mcclConfig_t* config, const char* caller) {
  struct mcclCommInitRankAsyncJob *job = NULL;
  struct mcclComm* childComm = MCCL_COMM_NULL;
  mcclResult_t res = mcclSuccess;

  int oldDev;
  MUSACHECK(musaGetDevice(&oldDev));
  MCCLCHECKGOTO(CommCheck(comm, caller, "comm"), res, exit);
  MCCLCHECKGOTO(PtrCheck(newcomm, caller, "newcomm"), res, exit);
  if (isShrink) {
    MCCLCHECKGOTO(PtrCheck(excludeRanksList, caller, "excludeRanksList"), res, exit);
    MCCLCHECKGOTO(excludeRanksCount > 0 ? mcclSuccess : mcclInvalidArgument, res, exit);
    // excludeRanksList may not be sorted, need to sort it
    qsort(excludeRanksList, excludeRanksCount, sizeof(int), compareInts);
    // ranks in excludeRanksList should not call into this function
    MCCLCHECKGOTO(bsearch(&comm->rank, excludeRanksList, excludeRanksCount, sizeof(int), compareInts) ? mcclInvalidArgument : mcclSuccess, res, exit);
  }
  MCCLCHECKGOTO(mcclCommEnsureReady(comm), res, exit);
  MUSACHECKGOTO(musaSetDevice(comm->musaDev), res, exit);

  /* *newcomm should be MCCL_COMM_NULL until comm split fully complete. */
  *newcomm = MCCL_COMM_NULL;
  if (!isShrink && color == MCCL_SPLIT_NOCOLOR) {
    INFO(MCCL_INIT, "Rank %d has color with MCCL_SPLIT_NOCOLOR, not creating a new communicator", comm->rank);
  } else {
    MCCLCHECKGOTO(mcclCalloc(&childComm, 1), res, fail);
    childComm->startMagic = childComm->endMagic = MCCL_MAGIC;

    // Set the shareResource field, this is used throughout the init and must be reset every time.
    // Never share resources if the parent communicator has been revoked.
    // If we shrink, we only reuse resources in default mode.
    comm->shareResources = !comm->revokedFlag && (isShrink ? (!(flags & MCCL_SHRINK_ABORT) && comm->config.shrinkShare) : comm->config.splitShare);
    if (comm->shareResources) {
      childComm->abortFlag = comm->abortFlag;
      childComm->abortFlagDev = comm->abortFlagDev;
      childComm->abortFlagRefCount = comm->abortFlagRefCount;
      comm->childAbortFlag = NULL;
      comm->childAbortFlagDev = NULL;
      mcclAtomicRefCountIncrement(comm->abortFlagRefCount);
    } else {
      MCCLCHECKGOTO(mcclCalloc(&childComm->abortFlag, 1), res, fail);
      MCCLCHECKGOTO(mcclMusaHostCalloc(&childComm->abortFlagDev, 1), res, fail);
      MCCLCHECKGOTO(mcclCalloc(&childComm->abortFlagRefCount, 1), res, fail);
      /* temporarily used to abort everything during child comm init. */
      comm->childAbortFlag = childComm->abortFlag;
      comm->childAbortFlagDev = childComm->abortFlagDev;
      *childComm->abortFlagRefCount = 1;
    }
    if (config == NULL) {
      MCCLCHECKGOTO(copyCommConfig(childComm, comm), res, fail);
    } else {
      MCCLCHECKGOTO(parseCommConfig(childComm, config), res, fail);
    }

    /* start with mcclInternalError and will be changed to mcclSuccess if init succeeds. */
    childComm->initState = mcclInternalError;
  }

  MCCLCHECKGOTO(mcclCalloc(&job, 1), res, fail);
  job->comm = childComm;
  job->newcomm = newcomm;
  job->parent = comm;
  job->color = color;
  job->key = key;
  if (excludeRanksList) {
    // need to copy the list of ranks to exclude because the job is async
    job->excludeRanksCount = excludeRanksCount;
    MCCLCHECKGOTO(mcclCalloc(&job->excludeRanksList, excludeRanksCount), res, fail);
    memcpy(job->excludeRanksList, excludeRanksList, excludeRanksCount * sizeof(int));
  } else {
    // each split has to lead to a unique comm, so increment the splitCount
    job->splitCount = ++comm->splitCount;
    job->excludeRanksList = NULL;
  }
  job->musaDev = comm->musaDev;
  snprintf(job->funcName, MCCL_COMMINIT_FUNCNAME_LEN, "%s", caller);
  MCCLCHECKGOTO(mcclAsyncLaunch((struct mcclAsyncJob*)job, mcclCommInitRankFunc, /*undo=*/NULL, /*destructor=*/childCommCleanupJob, comm), res, fail);

exit:
  (void)musaSetDevice(oldDev);
  return res;
fail:
  if (childComm) {
    if (!comm->shareResources) {
      if (childComm->abortFlag) free(childComm->abortFlag);
      if (childComm->abortFlagDev) mcclMusaHostFree(childComm->abortFlagDev);
      if (childComm->abortFlagRefCount) free(childComm->abortFlagRefCount);
    }
    comm->childAbortFlag = NULL;
    comm->childAbortFlagDev = NULL;
    free(childComm);
  }
  if (newcomm) *newcomm = NULL;
  goto exit;
}

MCCL_API(mcclResult_t, mcclCommShrink, mcclComm_t comm, int* excludeRanksList, int excludeRanksCount, mcclComm_t* newcomm, mcclConfig_t* config, int shrinkFlags);
mcclResult_t  mcclCommShrink(mcclComm_t comm, int* excludeRanksList, int excludeRanksCount, mcclComm_t *newcomm, mcclConfig_t* config, int shrinkFlags) {
  MTTX3_RANGE(McclNvtxParamsCommShrink)
  mcclResult_t res = mcclSuccess;
  MCCLCHECK(mcclGroupStartInternal());
  MCCLCHECKGOTO(CommCheck(comm, __func__, "comm"), res, exit);
  // Handle error mode by setting abort flags and waiting for kernels to complete and unset the flags to avoid bootstrap issues
  if (shrinkFlags & MCCL_SHRINK_ABORT) {
    MCCLCHECKGOTO(setCommAbortFlags(comm, 1), res, exit);
    MCCLCHECKGOTO(mcclStrongStreamSynchronize(&comm->sharedRes->deviceStream), res, exit);
    MCCLCHECKGOTO(setCommAbortFlags(comm, 0), res, exit);
  }
  MCCLCHECKGOTO(mcclCommInitChildComm(comm, newcomm, /*isShrink=*/true, shrinkFlags, /*color=*/0, /*key=*/comm->rank, excludeRanksList, excludeRanksCount, config, __func__), res, exit);

  if (*newcomm) MTTX3_RANGE_ADD_PAYLOAD(CommShrink, McclNvtxParamsCommShrinkSchema, MTTX3_PAYLOAD(comm->commHash, comm->nRanks, comm->rank, comm->musaDev, excludeRanksCount));

exit:
  (void)mcclGroupErrCheck(res);
  MCCLCHECK(mcclGroupEndInternal());
  return res;
}

MCCL_API(mcclResult_t, mcclCommGetUniqueId, mcclComm_t comm, mcclUniqueId* uniqueId);
mcclResult_t mcclCommGetUniqueId(mcclComm_t comm, mcclUniqueId* uniqueId) {
  MCCLCHECK(CommCheck(comm, __func__, "comm"));
  MCCLCHECK(mcclCommEnsureReady(comm));
  MCCLCHECK(PtrCheck(uniqueId, "CommGetUniqueId", "uniqueId"));
  if (comm->hasUnconsumedUniqueId) {
    WARN("mcclCommGetUniqueId: previous uniqueId on this communicator has not been consumed by mcclCommGrow");
    return mcclInvalidUsage;
  }

  struct mcclBootstrapHandle growHandle;
  MCCLCHECK(bootstrapGetUniqueId(&growHandle, comm));

  MCCLCHECK(bcastGrowHandle(&growHandle, comm, /*isRoot=*/true));

  memset(uniqueId, 0, sizeof(mcclUniqueId));
  memcpy(uniqueId, &growHandle, sizeof(growHandle));
  comm->hasUnconsumedUniqueId = true;
  comm->unconsumedUniqueIdMagic = growHandle.magic;
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommGrow, mcclComm_t comm, int nRanks, const mcclUniqueId* uniqueId, int rank, mcclComm_t* newcomm, mcclConfig_t* config);
mcclResult_t mcclCommGrow(mcclComm_t comm, int nRanks, const mcclUniqueId* uniqueId, int rank, mcclComm_t* newcomm, mcclConfig_t* config) {
  MTTX3_RANGE(McclNvtxParamsCommGrow)

  if (newcomm == NULL) return mcclInvalidArgument;
  if (nRanks <= 0) {
    WARN("mcclCommGrow: total ranks must be positive, got %d", nRanks);
    return mcclInvalidArgument;
  }
  if (comm && nRanks <= comm->nRanks) {
    WARN("mcclCommGrow: total ranks %d is not greater than current ranks %d", nRanks, comm->nRanks);
    return mcclInvalidArgument;
  }

  mcclResult_t res = mcclSuccess;
  bool isExistingRank = (comm != NULL);
  struct mcclCommInitRankAsyncJob *job = NULL;
  mcclComm_t newComm = NULL;
  struct mcclBootstrapHandle recvHandle;

  *newcomm = NULL;

  MCCLCHECK(mcclGroupStartInternal());

  if (isExistingRank) {
    MCCLCHECKGOTO(CommCheck(comm, __func__, "comm"), res, exit);
    MCCLCHECKGOTO(mcclCommEnsureReady(comm), res, exit);
    if (rank != -1) {
      WARN("mcclCommGrow: existing ranks must pass rank=-1, got %d", rank);
      res = mcclInvalidArgument;
      goto exit;
    }

    if (comm->nRanks == 1) {
      if (uniqueId == NULL) {
        WARN("mcclCommGrow: existing single-rank communicator must pass uniqueId generated by mcclCommGetUniqueId");
        res = mcclInvalidArgument;
        goto exit;
      }
      if (!comm->hasUnconsumedUniqueId) {
        WARN("mcclCommGrow: existing single-rank communicator must consume a uniqueId generated by mcclCommGetUniqueId");
        res = mcclInvalidUsage;
        goto exit;
      }
      const struct mcclBootstrapHandle* growHandle = (const struct mcclBootstrapHandle*)uniqueId;
      uint64_t expectedMagic = hashCombine(comm->magic, comm->splitCount + 1);
      if (growHandle->magic != comm->unconsumedUniqueIdMagic || growHandle->magic != expectedMagic) {
        WARN("mcclCommGrow: uniqueId was not generated by the latest mcclCommGetUniqueId on this communicator");
        res = mcclInvalidUsage;
        goto exit;
      }
    }

    ++comm->splitCount;

    if ((comm->nRanks > 1) && (comm->rank == 0 || comm->rank == comm->nRanks - 1)) {
      MCCLCHECKGOTO(bcastGrowHandle(&recvHandle, comm, /*isRoot=*/false), res, exit);
      if (recvHandle.magic != hashCombine(comm->magic, comm->splitCount)) {
        WARN("mcclCommGrow: magic mismatch computed by the root, got %lx expected %lx",
             recvHandle.magic, hashCombine(comm->magic, comm->splitCount));
        res = mcclInvalidArgument;
        goto exit;
      }
      uniqueId = (const mcclUniqueId*)&recvHandle;
    }
  } else {
    if (rank < 0) {
      WARN("mcclCommGrow: new ranks must pass valid rank >= 0, got %d", rank);
      res = mcclInvalidArgument;
      goto exit;
    }
    if (uniqueId == NULL) {
      WARN("mcclCommGrow: new ranks must pass non-NULL uniqueId");
      res = mcclInvalidArgument;
      goto exit;
    }
    if (rank >= nRanks) {
      WARN("mcclCommGrow: new rank %d exceeds total ranks %d", rank, nRanks);
      res = mcclInvalidArgument;
      goto exit;
    }

    MCCLCHECKGOTO(mcclInitEnv(), res, exit);
    (void)mcclMusaLibraryInit();
    MCCLCHECKGOTO(mcclInit(), res, exit);
    if (mcclDebugLevel > MCCL_LOG_WARN || (mcclDebugLevel != MCCL_LOG_NONE && rank == 0)) {
      static std::once_flag once;
      std::call_once(once, showVersion);
    }
    MUSACHECKGOTO(musaFree(NULL), res, exit);
  }

  INFO(MCCL_INIT, "mcclCommGrow: %s rank creating new communicator with %d total ranks",
       isExistingRank ? "existing" : "new", nRanks);

  MCCLCHECKGOTO(mcclCalloc(&newComm, 1), res, fail);
  newComm->startMagic = newComm->endMagic = MCCL_MAGIC;

  MCCLCHECKGOTO(mcclCalloc(&newComm->abortFlag, 1), res, fail);
  MCCLCHECKGOTO(mcclMusaHostCalloc(&newComm->abortFlagDev, 1), res, fail);
  MCCLCHECKGOTO(mcclCalloc(&newComm->abortFlagRefCount, 1), res, fail);
  *newComm->abortFlagRefCount = 1;

  if (isExistingRank && config == NULL) {
    MCCLCHECKGOTO(copyCommConfig(newComm, comm), res, fail);
  } else {
    MCCLCHECKGOTO(parseCommConfig(newComm, config), res, fail);
  }

  newComm->initState = mcclInProgress;
  *newcomm = newComm;

  MCCLCHECKGOTO(mcclCalloc(&job, 1), res, fail);
  job->nId = (uniqueId != NULL) ? 1 : 0;
  if (job->nId == 1) {
    MCCLCHECKGOTO(mcclCalloc(&job->commId, 1), res, fail);
    memcpy(job->commId, uniqueId, sizeof(mcclUniqueId));
  }
  snprintf(job->funcName, MCCL_COMMINIT_FUNCNAME_LEN, "mcclCommGrow");

  if (isExistingRank) {
    job->parent = comm;
    job->musaDev = comm->musaDev;
    job->myrank = comm->rank;
  } else {
    int device;
    MUSACHECKGOTO(musaGetDevice(&device), res, fail);
    job->parent = NULL;
    job->musaDev = device;
    job->myrank = rank;
  }

  job->comm = newComm;
  job->nranks = nRanks;
  job->newcomm = newcomm;
  job->isGrow = true;
  job->color = 0;
  job->key = job->myrank;
  MCCLCHECKGOTO(mcclAsyncLaunch((struct mcclAsyncJob*)job, mcclCommInitRankFunc, NULL, childCommCleanupJob, newComm), res, fail);

exit:
  if (res == mcclSuccess && isExistingRank) {
    comm->hasUnconsumedUniqueId = false;
    comm->unconsumedUniqueIdMagic = 0;
  }

  if (newcomm && *newcomm) {
    uint64_t parentHash = isExistingRank ? comm->commHash : 0;
    MTTX3_RANGE_ADD_PAYLOAD(CommGrow, McclNvtxParamsCommGrowSchema,
      MTTX3_PAYLOAD((*newcomm)->commHash, parentHash, nRanks, (*newcomm)->rank, (*newcomm)->musaDev));
  }
  (void)mcclGroupErrCheck(res);
  MCCLCHECK(mcclGroupEndInternal());
  return res;

fail:
  if (job) {
    if (job->commId) {
      free(job->commId);
      job->commId = NULL;
    }
    free(job);
  }
  if (newComm) {
    free(newComm->abortFlag);
    if (newComm->abortFlagDev) (void)mcclMusaHostFree((void*)newComm->abortFlagDev);
    free(newComm->abortFlagRefCount);
    free(newComm);
    if (newcomm) *newcomm = NULL;
  }
  goto exit;
}

MCCL_API(mcclResult_t, mcclCommSplit, mcclComm_t comm, int color, int key, mcclComm_t *newcomm, mcclConfig_t *config);
mcclResult_t mcclCommSplit(mcclComm_t comm, int color, int key, mcclComm_t *newcomm, mcclConfig_t *config) {
  MTTX3_RANGE(McclNvtxParamsCommSplit)

  mcclResult_t res = mcclSuccess;
  MCCLCHECK(mcclGroupStartInternal());
  MCCLCHECKGOTO(mcclCommInitChildComm(comm, newcomm, /*isShrink=*/false, /*shrink mode=*/MCCL_SHRINK_DEFAULT, color, key, NULL, 0, config, __func__), res, exit);

  if (*newcomm)
    MTTX3_RANGE_ADD_PAYLOAD(CommSplit, McclNvtxParamsCommSplitSchema, MTTX3_PAYLOAD((*newcomm)->commHash, comm->commHash, comm->nRanks, comm->rank, comm->musaDev, color, key));

exit:
  (void)mcclGroupErrCheck(res);
  MCCLCHECK(mcclGroupEndInternal());
  return res;
}

MCCL_API(const char*, mcclGetErrorString, mcclResult_t code);
const char* mcclGetErrorString(mcclResult_t code) {
  switch (code) {
    case mcclSuccess                : return "no error";
    case mcclUnhandledMusaError     : return "unhandled musa error (run with MCCL_DEBUG=INFO for details)";
    case mcclSystemError            : return "unhandled system error (run with MCCL_DEBUG=INFO for details)";
    case mcclInternalError          : return "internal error - please report this issue to the MCCL developers";
    case mcclInvalidArgument        : return "invalid argument (run with MCCL_DEBUG=WARN for details)";
    case mcclInvalidUsage           : return "invalid usage (run with MCCL_DEBUG=WARN for details)";
    case mcclRemoteError            : return "remote process exited or there was a network error";
    case mcclInProgress             : return "MCCL operation in progress";
    case mcclTimeout                : return "timeout";
    default                         : return "unknown result code";
  }
}

/* Returns a human-readable message of the last error that occurred.
 * comm is currently unused and can be set to NULL
 */
MCCL_API(const char*, mcclGetLastError, const mcclComm_t comm);
const char* mcclGetLastError(mcclComm_t comm) {
  return mcclLastError;
}

MCCL_API(mcclResult_t, mcclCommGetAsyncError, mcclComm_t comm, mcclResult_t *asyncError);
mcclResult_t mcclCommGetAsyncError(mcclComm_t comm, mcclResult_t *asyncError) {
  MCCLCHECK(CommCheck(comm, "mcclGetAsyncError", "comm"));
  MCCLCHECK(PtrCheck(asyncError, "mcclGetAsyncError", "asyncError"));

  *asyncError = __atomic_load_n(&comm->asyncResult, __ATOMIC_ACQUIRE);
  if (*asyncError == mcclSuccess && comm->proxyState) MCCLCHECK(mcclProxyGetAsyncError(comm, asyncError));

  /* Check gin status */
  if (*asyncError == mcclSuccess && comm->sharedRes && comm->sharedRes->ginState.mcclGin) {
    struct mcclGinState* ginState = &comm->sharedRes->ginState;
    // Gin progress thread status
    if (ginState->needsProxyProgress) *asyncError = __atomic_load_n(&comm->sharedRes->ginState.asyncResult, __ATOMIC_ACQUIRE);
    // Gin side errors, also works when we have no GIN progress thread.
    if (*asyncError == mcclSuccess) {
      bool ginError;
      for (int c=0; c<comm->sharedRes->ginState.ginCommCount; c++) {
        MCCLCHECK(mcclGinQueryLastError(&comm->sharedRes->ginState, &ginError));
        if (ginError) {
          WARN("GIN Error on gin context %d\n", c);
          *asyncError = mcclRemoteError;
          break;
        }
      }
    }
  }

  /* if there is linked group job, we should complete it. */
  if (*asyncError == mcclSuccess && comm->groupJob) {
    MCCLCHECK(mcclGroupJobComplete(comm->groupJob));
    comm->groupJob = NULL;
  }
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommCount, const mcclComm_t comm, int* count);
mcclResult_t mcclCommCount(const mcclComm_t comm, int* count) {
  MCCL_MTTX3_FUNC_RANGE;

  MCCLCHECK(CommCheck(comm, "CommCount", "comm"));
  MCCLCHECK(PtrCheck(count, "CommCount", "count"));

  /* init thread must be joined before we access the attributes of comm. */
  MCCLCHECK(mcclCommEnsureReady(comm));

  *count = comm->nRanks;
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommMuDevice, const mcclComm_t comm, int* devid);
mcclResult_t mcclCommMuDevice(const mcclComm_t comm, int* devid) {
  MCCL_MTTX3_FUNC_RANGE;

  MCCLCHECK(CommCheck(comm, "CommMuDevice", "comm"));
  MCCLCHECK(PtrCheck(devid, "CommMuDevice", "devid"));

  MCCLCHECK(mcclCommEnsureReady(comm));

  *devid = comm->musaDev;
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommUserRank, const mcclComm_t comm, int* rank);
mcclResult_t mcclCommUserRank(const mcclComm_t comm, int* rank) {
  MCCL_MTTX3_FUNC_RANGE;

  MCCLCHECK(CommCheck(comm, "CommUserRank", "comm"));
  MCCLCHECK(PtrCheck(rank, "CommUserRank", "rank"));

  MCCLCHECK(mcclCommEnsureReady(comm));

  *rank = comm->rank;
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclCommCeEnabled, const mcclComm_t comm, int* enabled);
mcclResult_t mcclCommCeEnabled(const mcclComm_t comm, int* enabled) {
  MCCLCHECK(CommCheck(comm, "CommCeEnabled", "comm"));
  MCCLCHECK(PtrCheck(enabled, "CommCeEnabled", "enabled"));

  // Batch-ops CE collectives (AllGather/AlltoAll/Gather/Scatter) only require
  // driver support; graph-based CE collectives (AllReduce/ReduceScatter)
  // additionally require a compiled MUgraphExec.
  bool baseConditions = (comm->config.CTAPolicy == MCCL_CTA_POLICY_ZERO &&
                         comm->symmetricSupport &&
                         comm->nNodes == 1);
  bool batchOpsCeAvailable = mcclCeImplemented(mcclFuncAllGather, 0, mcclFloat32) ||
                             mcclCeImplemented(mcclFuncAlltoAll, 0, mcclFloat32) ||
                             mcclCeImplemented(mcclFuncGather, 0, mcclFloat32) ||
                             mcclCeImplemented(mcclFuncScatter, 0, mcclFloat32);
  bool graphCeAvailable = (comm->ceAllreduceColl.graphExec != nullptr ||
                           comm->ceReduceScatterColl.graphExec != nullptr);
  *enabled = (baseConditions && (batchOpsCeAvailable || graphCeAvailable)) ? 1 : 0;
  return mcclSuccess;
}
