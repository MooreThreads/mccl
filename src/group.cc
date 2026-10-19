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

#include "group.h"
#include "debug.h"
#include "enqueue.h"
#include "transport.h"
#include "channel.h"
#include <assert.h>
#include "bootstrap.h"
#include "ce_coll.h"
#include "profiler.h"
#include "mttx.h"
#include "rma/rma.h"

#define GROUP_MAX_RECLAIM_STEPS 10

__thread int mcclGroupDepth = 0; // depth of mcclGroupStart nesting
__thread mcclResult_t mcclGroupError = mcclSuccess;
__thread struct mcclComm* mcclGroupCommHead[mcclGroupTaskTypeNum] = {nullptr};
__thread struct mcclComm* mcclGroupCommPreconnectHead = nullptr;
__thread struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next> mcclAsyncJobs;
__thread int mcclGroupBlocking = -1; /* default mode */
void* mcclAsyncJobMain(void* arg);

mcclResult_t mcclAsyncLaunch(
    struct mcclAsyncJob* job,
    mcclResult_t(*func)(struct mcclAsyncJob*),
    void(*undo)(struct mcclAsyncJob*),
    void(*destructor)(void*), mcclComm_t comm
  ) {
  mcclResult_t ret = mcclSuccess;

  job->destroyFlag = comm->destroyFlag;
  if (mcclGroupDepth == 0) {
    ret = func(job);
    if (ret != mcclSuccess && undo) undo(job);
    if (destructor) destructor(job);
  } else {
    job->func = func;
    job->undo = undo;
    job->destructor = destructor;
    job->abortFlag = comm->abortFlag;
    job->abortFlagDev = comm->abortFlagDev;
    job->childAbortFlag = comm->childAbortFlag;
    job->childAbortFlagDev = comm->childAbortFlagDev;
    job->state = mcclGroupJobRunning;
    job->comm = comm;
    /* check if there are blocking and nonblocking comms at the same time in group. */
    if (comm->destroyFlag) {
      mcclGroupBlocking = 1;
    } else if (mcclGroupBlocking == -1) {
      /* first met communicator */
      mcclGroupBlocking = comm->config.blocking;
    } else if (mcclGroupBlocking != comm->config.blocking) {
      WARN("Blocking and nonblocking communicators are not allowed in the same group.");
      ret = mcclInvalidArgument;
    }
    if (ret == mcclSuccess) {
      mcclIntruQueueEnqueue(&mcclAsyncJobs, job);
    } else {
      // no need to undo, the job hasn't run
      if (destructor) destructor(job);
    }
  }

  return ret;
}

void* mcclAsyncJobMain(void* arg) {
  struct mcclAsyncJob* job = (struct mcclAsyncJob*)arg;
  job->result = job->func(job);
  if (job->result != mcclSuccess) {
    INFO(MCCL_INIT,"%s:%d -> %d [Async thread]", __FILE__, __LINE__, job->result);
  }
  __atomic_store_n(&job->state, mcclGroupJobDone, __ATOMIC_RELEASE);
  return arg;
}

mcclResult_t mcclAsyncJobComplete(struct mcclAsyncJob* job) {
  mcclResult_t ret;
  PTHREADCHECK(pthread_join(job->thread, NULL), "pthread_join");
  if (job->result != mcclSuccess) {
    WARN("mcclAsyncJobComplete: job %p failed, job error %d", job, job->result);
  }
  ret = job->result;
  if (job->destructor) job->destructor((void*)job);
  return ret;
}

MCCL_API(mcclResult_t, mcclGroupStart);
mcclResult_t mcclGroupStart() {
  mcclResult_t ret = mcclSuccess;
  MCCL_MTTX3_FUNC_RANGE;

  MCCLCHECK(mcclGroupStartInternal());
  TRACE_CALL("mcclGroupStart()");
  return ret;
}

MCCL_API(mcclResult_t, mcclGroupEnd);
mcclResult_t mcclGroupEnd() {
  mcclResult_t ret = mcclSuccess;
  MCCL_MTTX3_FUNC_RANGE;
  MCCLCHECKGOTO(mcclGroupEndInternal(), ret, exit);
  TRACE_CALL("mcclGroupEnd()");
exit:
  return ret;
}

MCCL_API(mcclResult_t, mcclGroupSimulateEnd, mcclSimInfo_t* simInfo);
mcclResult_t mcclGroupSimulateEnd(mcclSimInfo_t* simInfo) {
  mcclResult_t ret = mcclSuccess;
  MCCL_MTTX3_FUNC_RANGE;
  MCCLCHECKGOTO(mcclGroupEndInternal(simInfo), ret, exit);
  TRACE_CALL("mcclGroupSimulateEnd()");
exit:
  return ret;
}

struct mcclPreconnectJob {
  struct mcclAsyncJob base;
  struct mcclComm* comm;
  bool* algoNeedConnect;
};

struct mcclPrepareTasksAndCollPreconnectJob {
  struct mcclAsyncJob base;
  struct mcclComm* comm;
  mcclSimInfo_t* simInfo;
};

mcclResult_t mcclP2PPreconnectFunc(struct mcclAsyncJob* job_) {
  struct mcclPreconnectJob* job = (struct mcclPreconnectJob*)job_;
  struct mcclComm* comm = job->comm;
  MUSACHECK(musaSetDevice(comm->musaDev));
  if (!job_->isThreadMain && CPU_COUNT(&comm->cpuAffinity)) sched_setaffinity(0, sizeof(cpu_set_t), &comm->cpuAffinity);
  MCCLCHECK(mcclTransportP2pSetup(comm, NULL, 1));
  return mcclSuccess;
}

static mcclResult_t mcclCollPreconnect(struct mcclComm* comm, bool* algoNeedConnect) {
  for (int i = 0; i < MCCL_NUM_ALGORITHMS; ++i) {
    if (algoNeedConnect[i]) {
      switch (i) {
        case MCCL_ALGO_RING: {
          MCCLCHECK(mcclTransportRingConnect(comm));
          break;
        }
        case MCCL_ALGO_TREE: {
          MCCLCHECK(mcclTransportTreeConnect(comm));
          break;
        }
        case MCCL_ALGO_MTLS: {
          /* If we are using MTLS_TREE algo, we must mark MTLS algo to set up
           * MTLS intra-node buffer */
          MCCLCHECK(mcclMtlsBufferSetup(comm));
          break;
        }
        case MCCL_ALGO_MTLS_TREE: {
          MCCLCHECK(mcclMtlsTreeConnect(comm));
          break;
        }
        case MCCL_ALGO_COLLNET_CHAIN: {
          MCCLCHECK(mcclCollNetChainBufferSetup(comm));
          break;
        }
        case MCCL_ALGO_COLLNET_DIRECT: {
          MCCLCHECK(mcclCollNetDirectBufferSetup(comm));
          break;
        }
        case MCCL_ALGO_PAT: {
          MCCLCHECK(mcclTransportPatConnect(comm));
          break;
        }
        // Yes, it's a dead code.  That's fine...
        // coverity[dead_error_begin]
        default: {
          MCCLCHECK(mcclInternalError);
        }
      }
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclPrepareTasksAndCollPreconnectFunc(struct mcclAsyncJob* job_) {
  struct mcclPrepareTasksAndCollPreconnectJob* job = (mcclPrepareTasksAndCollPreconnectJob*)job_;
  struct mcclComm* comm = job->comm;
  bool needConnect;
  bool algoNeedConnect[MCCL_NUM_ALGORITHMS];
  memset(algoNeedConnect, 0, sizeof(bool)*MCCL_NUM_ALGORITHMS);
  MUSACHECK(musaSetDevice(comm->musaDev));
  if (!job_->isThreadMain && CPU_COUNT(&comm->cpuAffinity)) sched_setaffinity(0, sizeof(cpu_set_t), &comm->cpuAffinity);
  MCCLCHECK(mcclPrepareTasks(comm, algoNeedConnect, &needConnect, job->simInfo));
  if (comm->muMemSupport && needConnect) MCCLCHECK(mcclCollPreconnect(comm, algoNeedConnect));
  return mcclSuccess;
}

mcclResult_t mcclCollPreconnectFunc(struct mcclAsyncJob* job_) {
  struct mcclPreconnectJob* job = (struct mcclPreconnectJob*)job_;
  struct mcclComm* comm = job->comm;
  mcclResult_t ret = mcclSuccess;

  if (!job_->isThreadMain) MUSACHECK(musaSetDevice(comm->musaDev));
  if (!job_->isThreadMain && CPU_COUNT(&comm->cpuAffinity)) sched_setaffinity(0, sizeof(cpu_set_t), &comm->cpuAffinity);
  MCCLCHECKGOTO(mcclCollPreconnect(comm, job->algoNeedConnect), ret, fail);

exit:
  free(job->algoNeedConnect);
  return ret;
fail:
  goto exit;
}

struct mcclGroupSymmetricJob {
  struct mcclAsyncJob base;
  struct mcclComm* comm;
};

mcclResult_t mcclCommGroupRegisterSymmetric(struct mcclAsyncJob* job_) {
  struct mcclGroupSymmetricJob* job = (struct mcclGroupSymmetricJob*)job_;
  struct mcclComm* comm = job->comm;
  mcclResult_t ret = mcclSuccess;

  MUSACHECKGOTO(musaSetDevice(comm->musaDev), ret, fail);

  while (!mcclIntruQueueEmpty(&comm->devrState.regTaskQueue)) {
    struct mcclDevrRegTask* task = mcclIntruQueueDequeue(&comm->devrState.regTaskQueue);
    MCCLCHECKGOTO(mcclDevrWindowRegisterInGroup(
      comm, task->userPtr, task->userSize, task->winFlags, task->outWinDev),
      ret, fail);
    free(task);
  }

  while (!mcclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue)) {
    struct mcclDevrCommCreateTask* task = mcclIntruQueueDequeue(&comm->devrState.commCreateTaskQueue);
    MCCLCHECKGOTO(mcclDevrCommCreateInternal(
      comm, (struct mcclDevCommRequirements const*)task->reqs, task->outDevComm),
      ret, fail);
    freeDevCommRequirements(task->reqs); // free additional task memory for reqs
    free(task);
  }

  while (!mcclIntruQueueEmpty(&comm->ceInitTaskQueue)) {
    struct mcclCeInitTask* task = mcclIntruQueueDequeue(&comm->ceInitTaskQueue);
    MCCLCHECKGOTO(mcclCeInit(task->comm, task->type), ret, fail);
    free(task);
  }

  while (!mcclIntruQueueEmpty(&comm->rmaCeInitTaskQueue)) {
    struct mcclRmaCeInitTask* task = mcclIntruQueueDequeue(&comm->rmaCeInitTaskQueue);
    MCCLCHECKGOTO(mcclRmaCeInit(task->comm), ret, fail);
    free(task);
  }

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t doLaunches(struct mcclComm* head) {
  mcclResult_t result = mcclSuccess;
  struct mcclComm* cliqueHead = head;
  struct mcclComm* cliqueNextHead;
  bool useBarrier = mcclParamLaunchMode == mcclLaunchModeGroup;
  // This outer loop iterates over cliques of comms which are siblings of the
  // same global entity. We calculate a clique as all comms which have the same
  // `intraComm0` value.
  do {
    struct mcclComm* comm = cliqueHead;
    bool capturingYes = false, capturingNo = false;
    do {
      (mcclMusaGraphValid(comm->planner.capturingGraph) ? capturingYes : capturingNo) = true;
      MUSACHECKGOTO(musaSetDevice(comm->musaDev), result, failure);
      MCCLCHECKGOTO(mcclLaunchPrepare(comm), result, failure);
      if (useBarrier) mcclCommIntraBarrierIn(comm, 1);
      comm = comm->groupNext[mcclGroupTaskTypeCollective];
    } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
    cliqueNextHead = comm;

    if (capturingYes && capturingNo) {
      // We have entered barriers but are aborting without leaving them. Thus
      // these comms are permanently trashed. We need a good mechanism for
      // tracking and reporting that.
      WARN("Either none or all communicators in a mcclGroup() can be MUSA graph captured.");
      result = mcclInvalidUsage;
      goto failure;
    }

    while (true) { // Iterate rounds of launches for clique.
      bool moreRounds = false;
      comm = cliqueHead;
      do { // Iterate clique members.
        struct mcclComm* next = comm->groupNext[mcclGroupTaskTypeCollective];
        if (useBarrier) {
          // Barrier reduction result tells us if this was the final round.
          moreRounds = 0 != mcclCommIntraBarrierOut(comm);
        } else {
          moreRounds |= comm->planner.unlaunchedPlansHead != nullptr;
        }
        if (moreRounds) {
          // Pop next unlaunched kernel
          struct mcclKernelPlan* plan = comm->planner.unlaunchedPlansHead;
          if (plan != nullptr) {
            comm->planner.unlaunchedPlansHead = plan->next;
            MUSACHECKGOTO(musaSetDevice(comm->musaDev), result, failure);
            MCCLCHECKGOTO(mcclLaunchKernelBefore_NoUncapturedMusa(comm, plan), result, failure);
            if (plan->isCeColl) {
              MCCLCHECKGOTO(mcclLaunchCeColl(comm, plan), result, failure);
            } else if (plan->isRma) {
              MCCLCHECKGOTO(mcclLaunchRma(comm, plan), result, failure);
            } else {
              MCCLCHECKGOTO(mcclLaunchKernel(comm, plan), result, failure);
            }
          }
          // Barrier reduction input indicates if we require further rounds.
          if (useBarrier) mcclCommIntraBarrierIn(comm, comm->planner.unlaunchedPlansHead != nullptr ? 1 : 0);
          if (plan != nullptr) {
            MCCLCHECKGOTO(mcclLaunchKernelAfter_NoMusa(comm, plan), result, failure);
          }
        } else { // Final round.
          MUSACHECKGOTO(musaSetDevice(comm->musaDev), result, failure);
          MCCLCHECKGOTO(mcclLaunchFinish(comm), result, failure);
        }
        comm = next;
      } while (comm != cliqueNextHead);
      if (!moreRounds) break;
    }
    cliqueHead = cliqueNextHead;
  } while (cliqueHead != nullptr);
failure:
  return result;
}

static inline void groupLocalResetJobState() {
  mcclGroupError = mcclSuccess;
  for (int type = 0; type < mcclGroupTaskTypeNum; ++type) mcclGroupCommHead[type] = NULL;
  mcclGroupCommPreconnectHead = NULL;
  mcclGroupBlocking = -1;
  mcclIntruQueueConstruct(&mcclAsyncJobs);
  return;
}

static void groupCleanup(struct mcclComm** groupCommHeadPtr, struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next>* asyncJobsPtr, mcclResult_t error) {
  struct mcclComm* comm;
  for (int type = 0; type < mcclGroupTaskTypeNum; ++type) {
    comm = groupCommHeadPtr[type];
    // reset groupCommHeadPtr[type]
    groupCommHeadPtr[type] = nullptr;
    while (comm != nullptr) {
      struct mcclComm* next = comm->groupNext[type];
      (void)mcclGroupCommLeave(comm, type); // overwrites comm->groupNext
      // We don't know if preconnect succeeded or happened at all, so clear
      // the flags that let `taskAppend()` skip over checking if preconnect
      // is needed.
      if (type == mcclGroupTaskTypeCollective) {
        comm->preconnectNext = reinterpret_cast<struct mcclComm*>(0x1);
        for (int i = 0; i < comm->nRanks; i++) {
          comm->connectSend[i] = 0UL;
          comm->connectRecv[i] = 0UL;
        }
        // Reclaim abandoned kernel plan memory. Note mcclWork structs were already
        // reclaimed by a `mcclMemoryStackPop(&comm->memScoped)` during `mcclGroupCommLeave()`.
        while (!mcclIntruQueueEmpty(&comm->planner.planQueue)) {
          struct mcclKernelPlan* plan = mcclIntruQueueDequeue(&comm->planner.planQueue);
          // Persistent plans will be reclaimed via the callbackQueue when the
          // graph drops its UserObject reference.
          if (!plan->persistent) {
            while (!mcclIntruQueueEmpty(&plan->proxyOpQueue)) {
              struct mcclProxyOp* pxop = mcclIntruQueueDequeue(&plan->proxyOpQueue);
              mcclMemoryPoolFree(&comm->memPool_mcclProxyOp, pxop);
            }
            mcclMemoryPoolFree(&comm->memPool_mcclKernelPlan, plan);
          }
        }

        { // Reset comm->planner to empty.
          mcclKernelPlanner::Peer* tmp = comm->planner.peers;
          auto* rmaTaskQueues = comm->planner.rmaTaskQueues;
          memset(&comm->planner, 0, sizeof(comm->planner));
          comm->planner.peers = tmp;
          comm->planner.rmaTaskQueues = rmaTaskQueues;
          if (comm->planner.peers != NULL) memset(comm->planner.peers, 0, comm->nRanks * sizeof(comm->planner.peers[0]));
          if (comm->planner.rmaTaskQueues != NULL) {
            for (int i = 0; i < comm->config.numRmaCtx; i++) {
              mcclIntruQueueConstruct(&comm->planner.rmaTaskQueues[i]);
            }
          }
        }
      }

      if (!comm->config.blocking)
        (void)mcclCommSetAsyncError(comm, error);
      comm = next;
    }
  }

  /* reset everything */
  while (!mcclIntruQueueEmpty(asyncJobsPtr)) {
    struct mcclAsyncJob* job = mcclIntruQueueDequeue(asyncJobsPtr);
    if (!job->destroyFlag && job->comm && !job->comm->config.blocking)
      (void) mcclCommSetAsyncError(job->comm, error);
    if (job->undo) job->undo(job);
    if (job->destructor) job->destructor((void*)job);
  }

  return;
}

static mcclResult_t asyncJobLaunch(struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next> *asyncJobsMain, volatile bool *groupAbortFlag) {
  mcclResult_t ret = mcclSuccess;
  bool jobsDone = false;
  bool errorJobAbortFlag = false;

  if (!mcclIntruQueueEmpty(asyncJobsMain)) {
    struct mcclAsyncJob* job = mcclIntruQueueHead(asyncJobsMain);
    if (job->next == nullptr) {
      job->isThreadMain = true;
      mcclAsyncJobMain(job);
      job->state = mcclGroupJobJoined;
      return job->result;
    }
    do {
      PTHREADCHECKGOTO(pthread_create(&job->thread, nullptr, mcclAsyncJobMain, job), "pthread_create", ret, fail);
      job = job->next;
    } while (job != nullptr);

    do {
      jobsDone = true;
      job = mcclIntruQueueHead(asyncJobsMain);
      do {
        mcclGroupJobState_t state = __atomic_load_n(&job->state, __ATOMIC_ACQUIRE);
        if (state == mcclGroupJobRunning) {
          jobsDone = false;
        } else if (state == mcclGroupJobDone) {
          int err;
          if ((err = pthread_join(job->thread, nullptr)) != 0) {
            MCCL_ERROR_EVENT(MCCL_DOMAIN_THREAD,
                             "pthread join failed rc=%d error=%s job=%p job_result=%d",
                             err, strerror(err), job, job->result);
            ret = mcclSystemError;
          }
          job->state = mcclGroupJobJoined;
          if (job->result != mcclSuccess && ret == mcclSuccess) {
            ret = job->result;
            errorJobAbortFlag = true;
          }
        } else {
          /* safety check */
          assert(state == mcclGroupJobJoined);
        }

        if (!job->destroyFlag && (__atomic_load_n(groupAbortFlag, __ATOMIC_ACQUIRE) || errorJobAbortFlag == true)) {
          __atomic_store_n(job->abortFlag, 1, __ATOMIC_RELEASE);
          __atomic_store_n(job->abortFlagDev, 1, __ATOMIC_RELEASE);
          if (job->childAbortFlag) {
            __atomic_store_n(job->childAbortFlag, 1, __ATOMIC_RELEASE);
            __atomic_store_n(job->childAbortFlagDev, 1, __ATOMIC_RELEASE);
          }
        }

        job = job->next;
      } while (job != nullptr);
      // Let preconnect threads progress.
      if (jobsDone == false) usleep(1);
    } while (jobsDone == false);

    if (ret != mcclSuccess) goto fail;
  }

exit:
  return ret;
fail:
  goto exit;
}

MCCL_PARAM(SingleProcMemRegEnable, "SINGLE_PROC_MEM_REG_ENABLE", 0);

static mcclResult_t mcclPrepareTasksAndCollPreconnect(struct mcclComm* comm, mcclSimInfo_t* simInfo, struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next>* asyncCollJobs) {
  if (mcclParamSingleProcMemRegEnable()) {
    struct mcclPrepareTasksAndCollPreconnectJob* job;
    MCCLCHECK(mcclCalloc(&job, 1));
    job->base.func = mcclPrepareTasksAndCollPreconnectFunc;
    job->base.undo = nullptr;
    job->base.destructor = free;
    job->base.state = mcclGroupJobRunning;
    job->base.abortFlag = comm->abortFlag;
    job->base.abortFlagDev = comm->abortFlagDev;
    job->comm = comm;
    job->simInfo = simInfo;
    mcclIntruQueueEnqueue(asyncCollJobs, &job->base);
  } else {
    bool needConnect = false;
    bool algoNeedConnect[MCCL_NUM_ALGORITHMS];
    memset(algoNeedConnect, 0, sizeof(bool) * MCCL_NUM_ALGORITHMS);

    MUSACHECK(musaSetDevice(comm->musaDev));
    MCCLCHECK(mcclPrepareTasks(comm, algoNeedConnect, &needConnect, simInfo));

    if (comm->muMemSupport && needConnect) {
      mcclResult_t ret;
      struct mcclPreconnectJob* job;
      MCCLCHECK(mcclCalloc(&job, 1));
      job->base.func = mcclCollPreconnectFunc;
      job->base.undo = nullptr;
      job->base.destructor = free;
      job->base.state = mcclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      if ((ret = mcclCalloc(&job->algoNeedConnect, MCCL_NUM_ALGORITHMS))) {
        free(job);
        MCCLCHECK(ret);
      }
      memcpy(job->algoNeedConnect, algoNeedConnect, sizeof(bool) * MCCL_NUM_ALGORITHMS);
      mcclIntruQueueEnqueue(asyncCollJobs, &job->base);
    }
  }
  return mcclSuccess;
}

static mcclResult_t groupLaunch(struct mcclAsyncJob *job_, mcclSimInfo_t* simInfo = NULL) {
  mcclResult_t ret = mcclSuccess;
  struct mcclGroupJob *gjob = (struct mcclGroupJob*) job_;
  struct mcclComm **groupCommHeadMain = gjob->groupCommHead;
  struct mcclComm *groupCommPreconnectHeadMain = gjob->groupCommPreconnectHead;
  struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next> *asyncJobsMain = &gjob->asyncJobs;
  bool *groupAbortFlag = &gjob->abortFlag;

  if (!simInfo && groupCommPreconnectHeadMain != nullptr) {
    struct mcclComm* comm = groupCommPreconnectHeadMain;
    do {
      struct mcclPreconnectJob* job;
      MCCLCHECKGOTO(mcclCalloc(&job, 1), ret, fail);
      job->base.func = mcclP2PPreconnectFunc;
      job->base.undo = nullptr;
      job->base.destructor = free;
      job->base.state = mcclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      mcclIntruQueueEnqueue(asyncJobsMain,  (struct mcclAsyncJob*)job);

      struct mcclComm* next = comm->preconnectNext;
      comm->preconnectNext = reinterpret_cast<struct mcclComm*>(0x1);
      comm = next;
    } while (comm != nullptr);
  }

  MCCLCHECKGOTO(asyncJobLaunch(asyncJobsMain, groupAbortFlag), ret, fail);

  // only loop through sym alloc and register tasks
  for (int type = mcclGroupTaskTypeSymRegister; type <= mcclGroupTaskTypeSymRegister; ++type) {
    if (groupCommHeadMain[type]) {
      struct mcclComm* cliqueHead = groupCommHeadMain[type];
      struct mcclComm* comm = NULL;
      struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next> asyncSymJobs;
      mcclIntruQueueConstruct(&asyncSymJobs);
      do {
        comm = cliqueHead;
        do {
          struct mcclGroupSymmetricJob* job;
          MCCLCHECKGOTO(mcclCalloc(&job, 1), ret, fail);
          job->base.func = mcclCommGroupRegisterSymmetric;
          job->base.undo = nullptr;
          job->base.destructor = free;
          job->base.state = mcclGroupJobRunning;
          job->base.abortFlag = comm->abortFlag;
          job->base.abortFlagDev = comm->abortFlagDev;
          job->comm = comm;
          mcclIntruQueueEnqueue(&asyncSymJobs, (struct mcclAsyncJob*)job);
          comm = comm->groupNext[type];
        } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
        MCCLCHECKGOTO(asyncJobLaunch(&asyncSymJobs, groupAbortFlag), ret, fail);
        while (!mcclIntruQueueEmpty(&asyncSymJobs)) {
          struct mcclAsyncJob* job = mcclIntruQueueDequeue(&asyncSymJobs);
          if (job->destructor) job->destructor((void*)job);
        }
        cliqueHead = comm;
      } while (cliqueHead != nullptr);
    }
  }

  /* Connect channels at runtime if cumem is supported */
  if (groupCommHeadMain[mcclGroupTaskTypeCollective] != nullptr) {
    struct mcclComm* cliqueHead = groupCommHeadMain[mcclGroupTaskTypeCollective];
    struct mcclComm* comm = NULL;
    struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next> asyncCollJobs;
    mcclIntruQueueConstruct(&asyncCollJobs);
    do {
      // We need to preconnect connections for collectives clique by clique to avoid
      // race condition for split shared comms which can connect the same connections
      // at the same time.
      comm = cliqueHead;
      do {
        MCCLCHECKGOTO(mcclPrepareTasksAndCollPreconnect(comm, simInfo, &asyncCollJobs), ret, fail);
        comm = comm->groupNext[mcclGroupTaskTypeCollective];
      } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
      // connect
      MCCLCHECKGOTO(asyncJobLaunch(&asyncCollJobs, groupAbortFlag), ret, fail);
      while (!mcclIntruQueueEmpty(&asyncCollJobs)) {
        struct mcclAsyncJob* job = mcclIntruQueueDequeue(&asyncCollJobs);
        if (job->destructor) job->destructor((void*)job);
      }
      cliqueHead = comm;
    } while (cliqueHead != nullptr);

    // done with all buffer allocation, start registration and enqueue
    comm = groupCommHeadMain[mcclGroupTaskTypeCollective];
    do {
      MUSACHECKGOTO(musaSetDevice(comm->musaDev), ret, fail);
      MCCLCHECKGOTO(mcclTasksRegAndEnqueue(comm), ret, fail);
      comm = comm->groupNext[mcclGroupTaskTypeCollective];
    } while (comm);
  }

  if ((!simInfo) && (groupCommHeadMain[mcclGroupTaskTypeCollective] != nullptr)) {
    MCCLCHECKGOTO(doLaunches(groupCommHeadMain[mcclGroupTaskTypeCollective]), ret, fail);
  }

  while (!mcclIntruQueueEmpty(asyncJobsMain)) {
    struct mcclAsyncJob* job = mcclIntruQueueDequeue(asyncJobsMain);
    if (!job->destroyFlag && job->comm && !job->comm->config.blocking && groupCommHeadMain[mcclGroupTaskTypeCollective] == nullptr)
      (void) mcclCommSetAsyncError(job->comm, ret);
    if (job->destructor) job->destructor((void*)job);
  }

  for (int type = 0; type < mcclGroupTaskTypeNum; ++type) {
    while (groupCommHeadMain[type] != nullptr) {
      struct mcclComm* comm = groupCommHeadMain[type];
      struct mcclComm* next = comm->groupNext[type];
      // Poll for callbacks sent to us from other threads. Typically these free
      // resources from to our memory pools and UB
      if (comm->reclaimSteps == GROUP_MAX_RECLAIM_STEPS) {
        MCCLCHECKGOTO(mcclCommPollCallbacks(comm, /*waitSome=*/false), ret, fail);
        comm->reclaimSteps = 0;
      } else {
        comm->reclaimSteps++;
      }
      (void)mcclGroupCommLeave(comm, type);
      if (!comm->config.blocking) {
        (void)mcclCommSetAsyncError(comm, ret);
      }
      groupCommHeadMain[type] = next;
    }
  }

exit:
  return ret;
fail:
  groupCleanup(gjob->groupCommHead, &gjob->asyncJobs, ret);
  goto exit;
}

static mcclResult_t groupLaunchNonBlocking(struct mcclAsyncJob *job_) {
  return groupLaunch(job_ /* estimatedTime = NULL */);
}

mcclResult_t mcclGroupEndInternal(mcclSimInfo_t* simInfo) {
  mcclResult_t ret = mcclSuccess;
  mcclSimInfo_t internalSimInfo = MCCL_SIM_INFO_INITIALIZER;
  mcclSimInfo_t* internalSimInfoPtr = NULL;
  size_t realSize = 0;
  bool hasCommHead = false;
  mcclGroupJob* groupJob = NULL;

  internalSimInfo.magic = 0;

  if (mcclGroupDepth == 0) {
    WARN("mcclGroupEnd: not in a group call.");
    ret = mcclInvalidUsage;
    goto exit;
  }

  if (mcclProfilerApiState.profilerGroupDepth > 0) {
    mcclProfilerApiState.profilerGroupDepth--;
  }
  if (mcclProfilerApiState.profilerGroupDepth == 0) {
    MCCLCHECK(mcclProfilerRecordGroupApiEventState(mcclProfilerGroupEndApiStart));
  }

  if ((--mcclGroupDepth) > 0) goto exit;

  if ((ret = mcclGroupError) != mcclSuccess) goto fail;

  if (simInfo) {
    memcpy((void*)&realSize, (void*)&simInfo->size, sizeof(size_t));
    realSize = realSize > sizeof(mcclSimInfo_t) ? sizeof(mcclSimInfo_t) : realSize;
    memcpy((void*)&internalSimInfo, (void*)simInfo, realSize);
    if (internalSimInfo.magic != 0x74685283) {
      WARN("mcclSimInfo_t argument not initialized via MCCL_SIM_INFO_INITIALIZER");
      ret = mcclInvalidArgument;
      goto fail;
    }
    internalSimInfoPtr = &internalSimInfo;
  }

  for (int type = 0; type < mcclGroupTaskTypeNum; ++type) {
    if (mcclGroupCommHead[type]) {
      hasCommHead = true;
      break;
    }
  }

  MCCLCHECKGOTO(mcclCalloc(&groupJob, 1), ret, fail);
  mcclIntruQueueConstruct(&groupJob->asyncJobs);
  groupJob->groupRefCount = 0;
  groupJob->nonBlockingInit = false;
  memcpy(groupJob->groupCommHead, mcclGroupCommHead, sizeof(mcclGroupCommHead));
  groupJob->groupCommPreconnectHead = mcclGroupCommPreconnectHead;
  groupJob->groupError = mcclSuccess;
  groupJob->abortFlag = false;
  groupJob->joined = false;
  mcclIntruQueueTransfer(&groupJob->asyncJobs, &mcclAsyncJobs);

  if (hasCommHead || !mcclIntruQueueEmpty(&groupJob->asyncJobs) || mcclGroupCommPreconnectHead != nullptr) {
    /* make sure mcclGroupBlocking has been set. */
    assert(mcclGroupBlocking == 0 || mcclGroupBlocking == 1);
    if (mcclGroupBlocking == 0) {
      /* nonblocking group */
      if (!mcclIntruQueueEmpty(&groupJob->asyncJobs)) {
        mcclAsyncJob* job = mcclIntruQueueHead(&groupJob->asyncJobs);
        do {
          MCCLCHECKGOTO(mcclCommSetAsyncError(job->comm, mcclInProgress), ret, fail);
          if (job->comm->groupJob == NULL) {
            job->comm->groupJob = groupJob;
            groupJob->groupRefCount++;
          }
          job = job->next;
        } while (job);
      }

      for (int type = 0; type < mcclGroupTaskTypeNum; ++type) {
        if (mcclGroupCommHead[type]) {
          mcclComm_t comm = mcclGroupCommHead[type];
          do {
            MCCLCHECKGOTO(mcclCommSetAsyncError(comm, mcclInProgress), ret, fail);
            /* link group job to communicators. */
            if (comm->groupJob == NULL) {
              comm->groupJob = groupJob;
              groupJob->groupRefCount++;
            }
            comm = comm->groupNext[type];
          } while (comm);
        }
      }

      groupJob->base.func = groupLaunchNonBlocking;
      PTHREADCHECKGOTO(pthread_create(&groupJob->base.thread, NULL, mcclAsyncJobMain, (void*)&groupJob->base), "pthread_create", ret, fail);
      groupJob->nonBlockingInit = true;
      ret = mcclInProgress;
    } else {
      /* blocking group */
      int savedDev;
      MUSACHECKGOTO(musaGetDevice(&savedDev), ret, fail);
      MCCLCHECKGOTO(groupLaunch(&groupJob->base, internalSimInfoPtr), ret, fail);
      MUSACHECKGOTO(musaSetDevice(savedDev), ret, fail);
      if (simInfo) memcpy((void*)simInfo, (void*)internalSimInfoPtr, realSize);
      free(groupJob);
    }
  }
  /* Reset the job state for the next group call. */
  groupLocalResetJobState();

exit:
  // Profiler group API start is called inside taskAppend to get graph capture information for the event
  MCCLCHECK(mcclProfilerStopGroupApiEvent());
  return ret;
fail:
  if (groupJob) {
    groupCleanup(groupJob->groupCommHead, &groupJob->asyncJobs, ret);
    free(groupJob);
  } else {
    groupCleanup(mcclGroupCommHead, &mcclAsyncJobs, ret);
  }
  groupLocalResetJobState();
  goto exit;
}

mcclResult_t mcclGroupJobComplete(struct mcclGroupJob* groupJob) {
  mcclResult_t ret = mcclSuccess;
  if (groupJob && groupJob->nonBlockingInit) {
    if (!__atomic_exchange_n(&groupJob->joined, true, __ATOMIC_ACQ_REL)) {
      ret = mcclAsyncJobComplete(&groupJob->base);
    }
    if (mcclAtomicRefCountDecrement(&groupJob->groupRefCount) == 0) {
      free(groupJob);
    }
  }
  return ret;
}

mcclResult_t mcclGroupJobAbort(struct mcclGroupJob* groupJob) {
  if (groupJob && groupJob->nonBlockingInit) {
    if (!__atomic_exchange_n(&groupJob->joined, true, __ATOMIC_ACQ_REL)) {
      __atomic_store_n(&groupJob->abortFlag, true, __ATOMIC_RELAXED);
      mcclAsyncJobComplete(&groupJob->base);
    }
    if (mcclAtomicRefCountDecrement(&groupJob->groupRefCount) == 0) {
      free(groupJob);
    }
  }
  return mcclSuccess;
}
