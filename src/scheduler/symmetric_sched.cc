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

#ifndef MCCL_SYMMETRIC_SCHED_H_
#define MCCL_SYMMETRIC_SCHED_H_

#include "scheduler.h"

static bool mcclSymmetricTaskSupported(struct mcclTaskColl*) {
  return false;
}

mcclResult_t mcclMakeSymmetricTaskList(struct mcclComm* comm, struct mcclTaskColl* task, struct mcclIntruQueue<struct mcclTaskColl, &mcclTaskColl::next>* symTaskQueue, struct mcclTaskColl** remainTasksHead) {
  mcclResult_t ret = mcclSuccess;
  int fnOpTySymCount = 0;
  struct mcclTaskColl* tasksSymByFnOpTy[mcclNumFuncs * mcclNumDevRedOps * mcclNumTypes];
  int fnOpTySymIndices[mcclNumFuncs * mcclNumDevRedOps * mcclNumTypes];
  struct mcclKernelPlanner* planner = &comm->planner;
  struct mcclTaskColl* remainTasksTail = nullptr;
  bool foundSymm = false;

  memset(tasksSymByFnOpTy, 0, sizeof(tasksSymByFnOpTy));
  *remainTasksHead = nullptr;
  while (task != nullptr) {
    int index = ((int)task->func*mcclNumDevRedOps + (int)task->opDev.op)*mcclNumTypes + (int)task->datatype;
    struct mcclTaskColl* next = task->next;
    MCCLCHECK(mcclDevrFindWindow(comm, task->sendbuff, &task->sendWin));
    MCCLCHECK(mcclDevrFindWindow(comm, task->recvbuff, &task->recvWin));
    bool symAvailable = mcclSymkAvailable(comm, task->func, task->opDev.op, task->datatype, task->count);

    if (mcclSymmetricTaskSupported(task) && task->sendWin && task->recvWin && (task->sendWin->winFlags & task->recvWin->winFlags & MCCL_WIN_COLL_SYMMETRIC) && symAvailable) {
      if (tasksSymByFnOpTy[index] == nullptr) fnOpTySymIndices[fnOpTySymCount++] = index;
      task->next = tasksSymByFnOpTy[index];
      tasksSymByFnOpTy[index] = task;
      planner->nTasksColl--;
      foundSymm = true;
    } else {
      if (*remainTasksHead) {
        remainTasksTail->next = task;
       remainTasksTail = task;
      } else {
        *remainTasksHead = remainTasksTail = task;
      }
    }
    task = next;
  }
  if (remainTasksTail) remainTasksTail->next = nullptr;

  if (!foundSymm) goto exit;

  // make sure kernel args space can hold at least a single work
  assert(comm->workArgsBytes >= mcclSymkDevWorkArgs::calcArgsSize(MAXCHANNELS, 1));

  // Determine symmetric tasks kernels
  for (int cursor = 0; cursor < fnOpTySymCount; cursor++) {
    struct mcclTaskColl* task = tasksSymByFnOpTy[fnOpTySymIndices[cursor]];
    while (task != NULL) {
      mcclSymkKernelId kernelId = mcclSymkKernelId_Count;
      int nChannels = MAXCHANNELS;
      int nWarps = 0;
      int nWorks = 0;
      float estTimeUs = 1.e18;
      size_t countTotal = 0, countMax = 0;
      struct mcclTaskColl* headTask = task;
      size_t cellCount = MCCL_SYM_KERNEL_CELL_SIZE / mcclTypeSize(headTask->datatype);
      // For now we assume higher kernel id means a kernel for larger data size
      while (task != nullptr) {
        size_t count;
        nWorks++;
        count = alignUp(task->count, cellCount);
        countTotal += count;
        if (count > countMax) countMax = count;
        if (mcclSymkDevWorkArgs::calcArgsSize(MAXCHANNELS, nWorks + 1) > comm->workArgsBytes || task->next == nullptr) {
          task->isSymLast = 1;
          break;
        }
        task = task->next;
      }
      MCCLCHECK(mcclSymkPickKernel(comm, headTask->func, headTask->opDev.op, headTask->datatype,
                                   countTotal, countMax, nWorks,
                                   &estTimeUs, &kernelId, &nChannels, &nWarps));
      if (kernelId == mcclSymkKernelId_Count) {
        char const* name = mcclGetEnv("MCCL_SYM_KERNEL");
        WARN("Error: no symmetric kernel available for function %s.%s%s",
             mcclFuncToString(headTask->func), (name ? " MCCL_SYM_KERNEL was set to " : ""), (name ? name: ""));
        ret = (name ? mcclInvalidUsage : mcclInternalError);
        goto fail;
      }
      // set all symmetric tasks to the same kernel
      task = headTask;
      while (task != nullptr) {
        struct mcclTaskColl* next = task->next;
        int isSymLast = task->isSymLast;
        task->devFuncId = (uint32_t)kernelId;
        task->nMaxChannels = nChannels;
        task->nWarps = nWarps;
        mcclIntruQueueEnqueue(&planner->collSymTaskQueue, task);
        task = next;
        if (isSymLast) break;
      }
    }
  }

exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclSymmetricTaskScheduler(struct mcclComm* comm, struct mcclIntruQueue<struct mcclTaskColl, &mcclTaskColl::next>* symTaskQueue, struct mcclKernelPlan* plan) {
  struct mcclTaskColl* headTask = mcclIntruQueueHead(symTaskQueue);
  int devFuncId = headTask->devFuncId;
  struct mcclTaskColl* task = NULL;
  ssize_t totalCount = 0;  // aligned bytes
  ssize_t logCount = 0;
  ssize_t remainCell = 0;
  ssize_t cellPerChannel = 0;
  int workCount = 0, workIndex = 0;
  size_t cellCount = MCCL_SYM_KERNEL_CELL_SIZE / mcclTypeSize(headTask->datatype); // minimal cell size
  mcclResult_t ret = mcclSuccess;
  int curChannel = 0;
  int curChannelWork = 0;
  int nMaxChannels = headTask->nMaxChannels;
  struct mcclSymkDevWork* workBufPtr = NULL;
  struct mcclSymkChannelWorkRange* workRangePtr = NULL;
  const char* funcName = mcclFuncToString(headTask->func);
  const char* kernelName = mcclSymkKernelIdToString(headTask->devFuncId);
  struct mcclSymkDevWorkArgs* argsBuf = NULL;

  plan->isSymColl = true;
  plan->threadPerBlock = headTask->nWarps * WARP_SIZE;
  plan->hasProxyOps = false;
  plan->kernelFn = mcclSymkGetKernelPtr((mcclSymkKernelId)headTask->devFuncId, headTask->opDev.op, headTask->datatype);
  task = headTask;
  while (task != nullptr && task->devFuncId == devFuncId) {
    workCount++;
    totalCount += alignUp(task->count, cellCount);
    logCount += task->count;
    if (task->isSymLast == 1) break;
    task = task->next;
  }

  plan->kernelArgsSize = mcclSymkDevWorkArgs::calcArgsSize(nMaxChannels, workCount);
  argsBuf = (struct mcclSymkDevWorkArgs*)calloc(1, plan->kernelArgsSize);

  remainCell = cellPerChannel = DIVUP(DIVUP(totalCount, nMaxChannels), cellCount);
  workRangePtr = argsBuf->getWorkRange();
  workBufPtr = argsBuf->getWorks(nMaxChannels);
  argsBuf->nMaxChannels = nMaxChannels;

  while (!mcclIntruQueueEmpty(symTaskQueue)) {
    struct mcclSymkDevWork devWork = {};
    size_t cellLeft = 0, taskCell = 0;
    uint8_t isSymLast = 0;

    if (mcclIntruQueueHead(symTaskQueue)->devFuncId != devFuncId) break; // scheduling is done

    task = mcclIntruQueueDequeue(symTaskQueue);
    isSymLast = task->isSymLast;

    MCCLCHECKGOTO(mcclSymkMakeDevWork(comm, task, &devWork), ret, fail);

    cellLeft = taskCell = DIVUP(task->count, cellCount);
    for (;curChannel < nMaxChannels;) {
      workRangePtr[curChannel].workHi = workIndex;
      if (curChannelWork == 0) {
        if (devWork.nChannels == 0) {
          devWork.sChannelId = curChannel;
          devWork.nChannels = 1;
        } else if (cellLeft <= remainCell) {
          // the last segment of the task
          assert(devWork.nChannels > 0);
          // if the remaining cell is less than 1024 bytes, we can fuse the last channel
          if ((remainCell - cellLeft) * MCCL_SYM_KERNEL_CELL_SIZE <= (1 << 10) || mcclIntruQueueEmpty(symTaskQueue)) devWork.nChannels++;
        } else {
          // middle segment of the task
          devWork.nChannels++;
        }
      } else {
        assert(cellLeft == taskCell);
        if (taskCell <= remainCell) {
          // the first segment of the task is fully scheduled onto the channel
          devWork.sChannelId = curChannel;
          devWork.nChannels = 1;
        }
      }
      if (cellLeft < remainCell) {
        workRangePtr[curChannel].fracHi = uint16_t(0x10000UL - 1);
        remainCell -= cellLeft;
        curChannelWork++;
        break;
      } else if (cellLeft == remainCell) {
        workRangePtr[curChannel].fracHi = uint16_t(0x10000UL - 1);
        remainCell = cellPerChannel;
        curChannel++;
        curChannelWork = 0;
        break;
      } else {
        // cellLeft > remainCell; the task is partially scheduled onto the channel
        cellLeft -= remainCell;
        workRangePtr[curChannel].fracHi = uint16_t(DIVUP(0x10000L * (taskCell - cellLeft), taskCell) - 1);
        remainCell = cellPerChannel;
        curChannel++;
        curChannelWork = 0;
      }
    }
    memcpy(workBufPtr + workIndex, &devWork, sizeof(struct mcclSymkDevWork));
    workIndex++;

    // Profiler
    plan->groupApiEventHandle = task->groupApiEventHandle;

    mcclMemoryPoolFree<struct mcclTaskColl>(&comm->memPool_mcclTaskColl, task);
    if (isSymLast == 1) break;
    if (curChannel == nMaxChannels) {
      WARN("mcclSymmetricTaskScheduler ran out of channel space (nMaxChannels=%d, workCount=%d, workIndex=%d)",
           nMaxChannels, workCount, workIndex);
      goto fail;
    }
  }
  if (remainCell < cellPerChannel) curChannel++;

  memcpy(&argsBuf->kcomm, &comm->symkState.kcomm, sizeof(comm->symkState.kcomm));
  plan->workBytes = totalCount * mcclTypeSize(headTask->datatype);
  plan->channelMask = uint64_t(-1) >> (64 - curChannel);
  plan->kernelSymArgs = (void*)argsBuf;
  plan->workStorageType = mcclDevWorkStorageTypeArgs;

  if (comm->rank == 0) {
    INFO(MCCL_TUNING, "%s [Symmetric]: %ld Bytes -> Kernel %s nchannels %d nthreads %d nWorks %d", funcName,
         logCount * mcclTypeSize(headTask->datatype), kernelName, curChannel, plan->threadPerBlock, workCount);
  }

exit:
  return ret;
fail:
  goto exit;
}

#endif // MCCL_SYMMETRIC_SCHED_H_
