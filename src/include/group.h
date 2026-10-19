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

#ifndef MCCL_GROUP_H_
#define MCCL_GROUP_H_

#include "mccl.h"
#include "comm.h"
#include "allocator.h"
#include "register.h"

mcclResult_t mcclGroupErrCheck(mcclResult_t ret);
void mcclGroupCommJoin(struct mcclComm* comm, int type);
void mcclGroupCommPreconnect(struct mcclComm* comm);
mcclResult_t mcclGroupCommLeave(struct mcclComm* comm);
mcclResult_t mcclGroupJobAbort(struct mcclGroupJob* groupJob);
mcclResult_t mcclGroupJobComplete(struct mcclGroupJob *groupJob);

typedef mcclResult_t(*mcclInitFunc_t)(mcclComm_t* newcomm, int ndev, mcclUniqueId commId, int myrank, int musaDev);

mcclResult_t mcclAsyncInit(mcclInitFunc_t func, mcclComm_t* newcomm, int ndev, mcclUniqueId commId, int myrank, int musaDev);

typedef enum mcclGroupJobState {
  mcclGroupJobRunning = 0,
  mcclGroupJobDone    = 1,
  mcclGroupJobJoined  = 2,
} mcclGroupJobState_t;

struct mcclAsyncJob {
  struct mcclAsyncJob* next;
  pthread_t thread;
  mcclResult_t result;
  mcclResult_t(*func)(struct mcclAsyncJob*);
  void(*undo)(struct mcclAsyncJob*);
  void(*destructor)(void*);
  mcclGroupJobState_t state;
  uint32_t* abortFlag; /* point to comm abortFlag */
  uint32_t* abortFlagDev; /* point to comm abortFlagDev */
  uint32_t* childAbortFlag; /* point to child abortFlag */
  uint32_t* childAbortFlagDev; /* point to child abortFlagDev */
  mcclComm_t comm;
  int destroyFlag;
  bool isThreadMain;
};

mcclResult_t mcclAsyncLaunch(
  struct mcclAsyncJob* job,
  mcclResult_t(*func)(struct mcclAsyncJob*),
  void(*undo)(struct mcclAsyncJob*),
  void(*destructor)(void*), mcclComm_t comm
);

struct mcclGroupJob {
  struct mcclAsyncJob base;
  int groupRefCount;
  bool nonBlockingInit;
  bool joined;
  struct mcclComm *groupCommHead[mcclGroupTaskTypeNum];
  struct mcclComm *groupCommPreconnectHead;
  mcclResult_t groupError;
  bool abortFlag;
  struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next> asyncJobs;
};

mcclResult_t mcclGroupStartInternal();
mcclResult_t mcclGroupEndInternal(mcclSimInfo_t* simInfo = NULL);
mcclResult_t mcclAsyncJobComplete(struct mcclAsyncJob* job);

////////////////////////////////////////////////////////////////////////////////

extern __thread int mcclGroupDepth; // depth of mcclGroupStart nesting
extern __thread mcclResult_t mcclGroupError;
extern __thread struct mcclComm* mcclGroupCommHead[mcclGroupTaskTypeNum];
extern __thread struct mcclComm* mcclGroupCommPreconnectHead;
extern __thread int mcclGroupBlocking;

inline mcclResult_t mcclGroupStartInternal() {
  mcclGroupDepth++;
  return mcclSuccess;
}

inline bool mcclGroupEnabled() {
  return mcclGroupDepth != 0;
}

inline mcclResult_t mcclGroupErrCheck(mcclResult_t ret) {
  if (mcclGroupDepth > 0) {
    if (ret != mcclSuccess && ret != mcclInProgress) mcclGroupError = ret;
  }
  return ret;
}

// Add comm to this thread's group
inline void mcclGroupCommJoin(struct mcclComm* comm, int type) {
  if (comm->groupNext[type] == reinterpret_cast<struct mcclComm*>(0x1)) {
    // Insert comm into mcclGroupCommHead adjacent to sibling comms. This preserves
    // the users program order yet insures siblings occur consecutively. This
    // is required by doLaunches() in "group.cc".
    struct mcclComm** pp = &mcclGroupCommHead[type];
    while (*pp != nullptr && comm->intraComm0 != (*pp)->intraComm0)
      pp = &(*pp)->groupNext[type];

    // didn't find its clique, we need to insert it with ascending order based on commHash
    if (*pp == nullptr) {
      pp = &mcclGroupCommHead[type];
      while (*pp != nullptr && (*pp)->commHash < comm->commHash) pp = &(*pp)->groupNext[type];
    }
    comm->groupNext[type] = *pp;
    *pp = comm;
    // Comms gets a new memory stack scope upon joining. Each task batched for
    // this comm is allocated there.
    mcclMemoryStackPush(&comm->memScoped);
    if (type == mcclGroupTaskTypeCollective) {
      // Initialize planner
      mcclKernelPlanner::Peer* tmp = comm->planner.peers;
      auto* rmaTaskQueues = comm->planner.rmaTaskQueues;
      memset(&comm->planner, 0, sizeof(comm->planner));
      comm->planner.peers = tmp;
      comm->planner.rmaTaskQueues = rmaTaskQueues;
      if (comm->planner.rmaTaskQueues != NULL) {
        for (int i = 0; i < comm->config.numRmaCtx; i++) {
          mcclIntruQueueConstruct(&comm->planner.rmaTaskQueues[i]);
        }
      }
    }
  }
  mcclGroupBlocking = comm->config.blocking;
}

// Add comm to this thread's group needing preconnect
inline void mcclGroupCommPreconnect(struct mcclComm* comm) {
  if (comm->preconnectNext == reinterpret_cast<struct mcclComm*>(0x1)) {
    comm->preconnectNext = mcclGroupCommPreconnectHead;
    mcclGroupCommPreconnectHead = comm;
  }
}

// Comm has left group
inline mcclResult_t mcclGroupCommLeave(struct mcclComm* comm, int type) {
  comm->groupNext[type] = reinterpret_cast<struct mcclComm*>(0x1);
  mcclMemoryStackPop(&comm->memScoped);
  return mcclSuccess;
}

#endif
