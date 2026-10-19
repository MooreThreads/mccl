/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "param.h"
#include "graph.h"
#include "transport.h"
#include "register_inline.h"
#include "gin/gin_host.h"
#include "gin/gin_host_proxy.h"
#include "transport/gdaki/gin_host_gdaki.h"
#include <algorithm>

MCCL_PARAM(GinEnable, "GIN_ENABLE", 1);
MCCL_PARAM(GinType, "GIN_TYPE", -1);
MCCL_PARAM(GinSignalPoolSize, "GIN_SIGNAL_POOL_SIZE", 64 << 10);
MCCL_PARAM(GinCounterPoolSize, "GIN_COUNTER_POOL_SIZE", 64 << 10);

mcclResult_t getGlobalGinType(struct mcclComm* comm, mcclGinType_t* ginType) {
  if (comm == nullptr || ginType == nullptr) {
    return mcclInternalError;
  }

  if (comm->globalGinSupport != MCCL_GIN_CONNECTION_FULL) {
    *ginType = MCCL_GIN_TYPE_NONE;
    return mcclSuccess;
  }

  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  // Values are aligned with MCCL_NET_DEVICE_GIN_* (2/3) for compatibility.
  if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
    *ginType = MCCL_GIN_TYPE_PROXY;
  } else if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI) {
    *ginType = MCCL_GIN_TYPE_GDAKI;
  } else {
    *ginType = MCCL_GIN_TYPE_NONE;
  }
  return mcclSuccess;
}

mcclResult_t getGlobalRailedGinType(struct mcclComm* comm, mcclGinType_t* ginType) {
  if (comm == nullptr || ginType == nullptr) {
    return mcclInternalError;
  }

  if (comm->globalGinSupport == MCCL_GIN_CONNECTION_NONE) {
    *ginType = MCCL_GIN_TYPE_NONE;
    return mcclSuccess;
  }

  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
    *ginType = MCCL_GIN_TYPE_PROXY;
  } else if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI) {
    *ginType = MCCL_GIN_TYPE_GDAKI;
  } else {
    *ginType = MCCL_GIN_TYPE_NONE;
  }
  return mcclSuccess;
}

mcclResult_t setLocalGinType(struct mcclComm* comm) {
  if (comm == nullptr || comm->sharedRes->ginState.mcclGin == nullptr) {
    return mcclInternalError;
  }

  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  ginState->ginType = MCCL_GIN_TYPE_NONE;

  if (!mcclParamGinEnable()) return mcclSuccess;

  mcclNetProperties_t props;
  MCCLCHECK(ginState->mcclGin->getProperties(0, &props));
  if (props.netDeviceType == MCCL_NET_DEVICE_GIN_PROXY ||
      props.netDeviceType == MCCL_NET_DEVICE_GIN_GDAKI) {
    ginState->ginType = props.netDeviceType;
    if ((mcclParamGinType() != -1) && (ginState->ginType != mcclParamGinType())) {
      WARN("GIN-capable device type mismatch.");
      ginState->ginType = MCCL_GIN_TYPE_NONE;
      return mcclInternalError;
    }
    return mcclSuccess;
  }

  WARN("Cannot get gin type: mcclGin is not null but net device type (%d) is not a gin type",
       props.netDeviceType);
  return mcclInternalError;
}

void* mcclGinProgress(void* ginState_) {
  struct mcclGinState* ginState = (struct mcclGinState*)ginState_;
  while (1) {
    pthread_mutex_lock(&ginState->threadLock);
    if (ginState->ginProgress == 1) {
      pthread_mutex_unlock(&ginState->threadLock);
      for (int n=0; n<ginState->ginCommCount; n++) {
        mcclResult_t ret;
        if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
          ret = mcclGinProxyProgress(ginState->mcclGin, ginState->ginCtx[n]);
        } else {
          ret = ginState->mcclGin->ginProgress(ginState->ginComms[n]);
        }
        if (ret != mcclSuccess) {
          __atomic_store_n(&ginState->asyncResult, ret, __ATOMIC_RELEASE);
          INFO(MCCL_ALL,"%s:%d -> %d [GIN Progress Thread]", __FILE__, __LINE__, ret);
          ginState->ginProgress = -2;
          return NULL;
        }
      }
      sched_yield();
    } else if (ginState->ginProgress == -1) {
      pthread_mutex_unlock(&ginState->threadLock);
      return NULL;
    } else if (ginState->ginProgress == 0) {
      pthread_cond_wait(&ginState->threadCond, &ginState->threadLock);
      pthread_mutex_unlock(&ginState->threadLock);
    } else {
      pthread_mutex_unlock(&ginState->threadLock);
      INFO(MCCL_ALL,"%s:%d -> [GIN Progress Thread] state unknown %d", __FILE__, __LINE__, ginState->ginProgress);
      ginState->ginProgress = -2;
      return NULL;
    }
  }
}

MCCL_PARAM(GinNcontexts, "GIN_NCONTEXTS", MCCL_GIN_MAX_CONTEXTS);
MCCL_PARAM(GinNconnections, "GIN_NCONNECTIONS", -2);

static int sanitizeGinConnectionCount(int requested) {
  if (requested <= 0) return MCCL_GIN_MAX_CONTEXTS;
  return std::min<int>(MCCL_GIN_MAX_CONTEXTS, requested);
}

static void setupGinRankMapping(
    struct mcclComm* comm, mcclGinConnectionType_t connectionType,
    char* allHandles, void** handles, int* nGinRanks, int* myGinRank
  ) {
  if (connectionType != MCCL_GIN_CONNECTION_RAIL) {
    *nGinRanks = comm->nRanks;
    *myGinRank = comm->rank;
    for (int r = 0; r < *nGinRanks; r++) {
      handles[r] = allHandles + r * MCCL_NET_HANDLE_MAXSIZE;
    }
    return;
  }

  int lsaSize = comm->devrState.lsaSize > 0 ? comm->devrState.lsaSize : 1;
  *nGinRanks = comm->nRanks / lsaSize;
  *myGinRank = comm->rank / lsaSize;
  for (int r = 0; r < *nGinRanks; r++) {
    int worldRank = comm->rank + (r - *myGinRank) * lsaSize;
    handles[r] = allHandles + worldRank * MCCL_NET_HANDLE_MAXSIZE;
  }
}

mcclResult_t mcclGinConnectOnce(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  void* listenComm = NULL;
  if (ginState->mcclGin == NULL) {
    WARN("GIN not supported.");
    return mcclInvalidUsage;
  }
  if (mcclParamGinEnable() == 0) {
    WARN("GIN is disabled.");
    return mcclInternalError;
  }
  if (ginState->connected) return mcclSuccess;

  ginState->ginConnectionType = comm->globalGinSupport;

  MCCLCHECK(ginState->mcclGin->init(&ginState->ginInstance, comm->commHash, mcclDebugLog));

  int ndev = 0;
  MCCLCHECK(ginState->mcclGin->devices(&ndev));
  if (ndev <= 0) {
    WARN("No GIN-capable devices found.");
    return mcclInternalError;
  }

  mcclNetProperties_t props;
  MCCLCHECK(ginState->mcclGin->getProperties(0, &props));
  ginState->ginType = props.netDeviceType;
  if ((mcclParamGinType() != -1) && (ginState->ginType != mcclParamGinType())) {
    WARN("GIN-capable device type mismatch.");
    return mcclInternalError;
  }

  int nLocalNets;
  int64_t localNets[MCCL_TOPO_MAX_NODES];
  MCCLCHECK(mcclTopoGetLocalNets(comm->topo, comm->rank, localNets, &nLocalNets));

  void** handles = NULL;
  char* allHandles = NULL;
  int* ginCommCountHandles = NULL;

  int requestedConnections = mcclParamGinNconnections();
  if (requestedConnections == -2) requestedConnections = mcclParamGinNcontexts();
  ginState->ginCommCount = sanitizeGinConnectionCount(requestedConnections);

  MCCLCHECKGOTO(mcclCalloc(&ginCommCountHandles, comm->nRanks), ret, fail);
  ginCommCountHandles[comm->rank] = ginState->ginCommCount;
  MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, ginCommCountHandles, sizeof(int)), ret, fail);
  for (int r = 0; r < comm->nRanks; r++) {
    if (ginCommCountHandles[r] > 0) {
      ginState->ginCommCount = std::min(ginState->ginCommCount, ginCommCountHandles[r]);
    }
  }

  MCCLCHECKGOTO(mcclCalloc(&allHandles, (size_t)comm->nRanks * MCCL_NET_HANDLE_MAXSIZE), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&handles, comm->nRanks), ret, fail);

  int nGinRanks, myGinRank;
  setupGinRankMapping(comm, ginState->ginConnectionType, allHandles, handles, &nGinRanks, &myGinRank);

  ginState->signalSpaceSize = mcclParamGinSignalPoolSize();
  if (ginState->signalSpaceSize < 0 || (1 << 30) <= ginState->signalSpaceSize) {
    WARN("MCCL_GIN_SIGNAL_POOL_SIZE has invalid value.");
    ginState->signalSpaceSize = 64 << 10;
  }
  ginState->counterSpaceSize = mcclParamGinCounterPoolSize();
  if (ginState->counterSpaceSize < 0 || (1 << 30) <= ginState->counterSpaceSize) {
    WARN("MCCL_GIN_COUNTER_POOL_SIZE has invalid value.");
    ginState->counterSpaceSize = 64 << 10;
  }

  for (int n = 0; n < ginState->ginCommCount; n++) {
    MCCLCHECKGOTO(
      ginState->mcclGin->listen(ginState->ginInstance, localNets[n%nLocalNets],
                                allHandles + MCCL_NET_HANDLE_MAXSIZE * comm->rank, &listenComm),
      ret, fail);
    MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allHandles, MCCL_NET_HANDLE_MAXSIZE), ret,
                  fail);
    MCCLCHECKGOTO(ginState->mcclGin->connect(comm->ginContext, handles, nGinRanks, myGinRank,
                                             listenComm, ginState->ginComms + n),
                  ret, fail);
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
      MCCLCHECKGOTO(mcclGinProxyCreateContext(comm, ginState->ginComms[n], localNets[n%nLocalNets],
                                              ginState->signalSpaceSize, ginState->counterSpaceSize,
                                              &ginState->ginCtx[n], &ginState->ginDevHandles[n]),
                    ret, fail);
    } else {
/* 
  reqs->ginTrafficClass  →  comm->config.trafficClass  →  env var  →  0 (hardware default)
        (UNDEF)                  (UNDEF)                   (IB_SL/IB_TC)
*/
      int resolvedTc = ginState->trafficClass;
      if (resolvedTc == MCCL_CONFIG_UNDEF_INT) resolvedTc = comm->config.trafficClass;
      if (resolvedTc == MCCL_CONFIG_UNDEF_INT) resolvedTc = MCCL_NET_TRAFFIC_CLASS_UNDEF;
      MCCLCHECKGOTO(ginState->mcclGin->createContext(
                      ginState->ginComms[n], ginState->signalSpaceSize, ginState->counterSpaceSize,
                      ginState->queueDepth, resolvedTc,
                      &ginState->ginCtx[n], &ginState->ginDevHandles[n]),
                    ret, fail);
    }
    MCCLCHECKGOTO(ginState->mcclGin->closeListen(listenComm), ret, fail);
    listenComm = NULL;
  }
  free(handles);
  handles = NULL;
  free(allHandles);
  allHandles = NULL;
  free(ginCommCountHandles);
  ginCommCountHandles = NULL;

  // Check whether we need proxy progress and if so, start / wake up the progress thread.
  ginState->needsProxyProgress = 0;
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginDevHandles[n]->needsProxyProgress) ginState->needsProxyProgress = 1;
  }
  if (ginState->needsProxyProgress) {
    ginState->ginProgress = 1;
    pthread_mutex_init(&ginState->threadLock, NULL);
    pthread_cond_init(&ginState->threadCond, NULL);
    PTHREADCHECK(pthread_create(&ginState->thread, NULL, mcclGinProgress, ginState), "pthread_create");
    mcclSetThreadName(ginState->thread, "MCCL GIN Progress%2d", comm->musaDev);
  }

  mcclSpaceConstruct(&ginState->counterSpace);
  mcclSpaceConstruct(&ginState->signalSpace);

exit:
  if (ret == mcclSuccess) ginState->connected = true;
  return ret;
fail:
  if (listenComm != NULL) {
    (void)ginState->mcclGin->closeListen(listenComm);
  }
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginCtx[n] != NULL) {
      if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
        (void)mcclGinProxyDestroyContext(ginState->mcclGin, ginState->ginCtx[n]);
      } else {
        (void)ginState->mcclGin->destroyContext(ginState->ginCtx[n]);
      }
      ginState->ginCtx[n] = NULL;
      ginState->ginDevHandles[n] = NULL;
    }
    if (ginState->ginComms[n] != NULL) {
      (void)ginState->mcclGin->closeColl(ginState->ginComms[n]);
      ginState->ginComms[n] = NULL;
    }
  }
  if (ginState->ginInstance != NULL) {
    (void)ginState->mcclGin->finalize(ginState->ginInstance);
    ginState->ginInstance = NULL;
  }
  free(ginCommCountHandles);
  free(allHandles);
  free(handles);
  goto exit;
}

mcclResult_t mcclGinFinalize(struct mcclComm* comm) {
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  if (!ginState->connected) return mcclSuccess;

  if (ginState->needsProxyProgress) {
    pthread_mutex_lock(&ginState->threadLock);
    comm->sharedRes->ginState.ginProgress = -1;
    pthread_cond_signal(&ginState->threadCond);
    pthread_mutex_unlock(&ginState->threadLock);
    PTHREADCHECK(pthread_join(ginState->thread, NULL), "pthread_join");
  }

  if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
    for (int n = 0; n < ginState->ginCommCount; n++) {
      if (ginState->ginCtx[n] != NULL) {
        MCCLCHECK(mcclGinProxyDestroyContext(ginState->mcclGin, ginState->ginCtx[n]));
        ginState->ginCtx[n] = NULL;
      }
    }
  }

  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginCtx[n] != NULL) {
      MCCLCHECK(ginState->mcclGin->destroyContext(ginState->ginCtx[n]));
      ginState->ginCtx[n] = NULL;
    }
    if (ginState->ginComms[n] != NULL) {
      MCCLCHECK(ginState->mcclGin->closeColl(ginState->ginComms[n]));
      ginState->ginComms[n] = NULL;
    }
  }
  MCCLCHECK(ginState->mcclGin->finalize(ginState->ginInstance));
  memset(ginState, 0, sizeof(*ginState));
  return mcclSuccess;
}

mcclResult_t mcclGinRegister(struct mcclComm* comm, void* address, size_t size,
                             void* ginHostWins[MCCL_GIN_MAX_CONTEXTS],
                             mcclGinWindow_t ginDevWins[MCCL_GIN_MAX_CONTEXTS]) {
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
      MCCLCHECK(mcclGinProxyRegister(ginState->mcclGin, ginState->ginCtx[n], address, size,
                                     MCCL_PTR_MUSA, 0, &ginHostWins[n], &ginDevWins[n]));
    } else {
      MCCLCHECK(ginState->mcclGin->regMrSym(ginState->ginComms[n], address, size, MCCL_PTR_MUSA, 0,
                                            &ginHostWins[n], &ginDevWins[n]));
    }
    if (ginHostWins[n] == NULL) {
      WARN("rank %d - GIN Symmetric register failed: buff %p, size %ld", comm->rank, address, size);
      return mcclSystemError;
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclGinDeregister(struct mcclComm* comm, void* ginHostWins[MCCL_GIN_MAX_CONTEXTS]) {
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginHostWins[n] == nullptr) continue;
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
      MCCLCHECK(mcclGinProxyDeregister(ginState->mcclGin, ginState->ginCtx[n], ginHostWins[n]));
    } else {
      MCCLCHECK(ginState->mcclGin->deregMrSym(ginState->ginComms[n], ginHostWins[n]));
    }
    ginHostWins[n] = nullptr;
  }
  return mcclSuccess;
}

mcclResult_t mcclGinAllocSignalsCounters(struct mcclComm* comm, int nSignals, uint32_t* outSignal0,
                                         int nCounters, uint32_t* outCounter0) {
  mcclResult_t ret = mcclSuccess;
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  int64_t start;
  bool signalsAllocated = false;
  bool countersAllocated = false;
  if (nSignals != 0) {
    MCCLCHECKGOTO(
      mcclSpaceAlloc(&ginState->signalSpace, ginState->signalSpaceSize, nSignals, 1, &start), ret,
      fail);
    *outSignal0 = (uint32_t)start;
    signalsAllocated = true;
  }
  if (nCounters != 0) {
    MCCLCHECKGOTO(
      mcclSpaceAlloc(&ginState->counterSpace, ginState->counterSpaceSize, nCounters, 1, &start),
      ret, fail_signals);
    *outCounter0 = (uint32_t)start;
    countersAllocated = true;
  }

  // Device GIN contexts share communicator-level pools. A freed range can
  // therefore be reused by a new devComm; restore NCCL's fresh-context
  // invariant before publishing the new signal/counter offsets.
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY) {
      MCCLCHECKGOTO(mcclGinProxyResetSignalsCounters(
        ginState->ginCtx[n], nSignals ? *outSignal0 : 0, nSignals,
        nCounters ? *outCounter0 : 0, nCounters), ret, fail_alloc);
    } else if (ginState->ginType == MCCL_NET_DEVICE_GIN_GDAKI) {
      MCCLCHECKGOTO(mcclGinGdakiResetSignalsCounters(
        ginState->ginCtx[n], nSignals ? *outSignal0 : 0, nSignals,
        nCounters ? *outCounter0 : 0, nCounters), ret, fail_alloc);
    } else {
      ret = mcclInvalidUsage;
      goto fail_alloc;
    }
  }
  return mcclSuccess;
fail_alloc:
  if (countersAllocated)
    mcclSpaceFree(&ginState->counterSpace, *outCounter0, nCounters);
fail_signals:
  if (signalsAllocated)
    mcclSpaceFree(&ginState->signalSpace, *outSignal0, nSignals);
fail:
  return ret;
}

mcclResult_t mcclGinFreeSignalsCounters(struct mcclComm* comm, uint32_t signal0, int nSignals,
                                        uint32_t counter0, int nCounters) {
  struct mcclGinState* ginState = &comm->sharedRes->ginState;
  if (nSignals != 0) mcclSpaceFree(&ginState->signalSpace, signal0, nSignals);
  if (nCounters != 0) mcclSpaceFree(&ginState->counterSpace, counter0, nCounters);
  return mcclSuccess;
}

mcclResult_t mcclGinQueryLastError(struct mcclGinState* ginState, bool* hasError) {
  if (ginState == nullptr || hasError == nullptr) return mcclInternalError;
  *hasError = false;
  mcclResult_t asyncResult = __atomic_load_n(&ginState->asyncResult, __ATOMIC_ACQUIRE);
  if (asyncResult != mcclSuccess) {
    *hasError = true;
    return mcclSuccess;
  }
  bool hasError_ = false;
  for (int n = 0; n < ginState->ginCommCount; n++) {
    if (ginState->ginType == MCCL_NET_DEVICE_GIN_PROXY)
      MCCLCHECK(mcclGinProxyQueryLastError(ginState->mcclGin, ginState->ginCtx[n], &hasError_));
    else if (ginState->mcclGin != nullptr && ginState->mcclGin->queryLastError != nullptr)
      MCCLCHECK(ginState->mcclGin->queryLastError(ginState->ginCtx[n], &hasError_));
    if (hasError_) break;
  }
  *hasError = hasError_;
  return mcclSuccess;
}
