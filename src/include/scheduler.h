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

#ifndef MCCL_SCHEDULER_H_
#define MCCL_SCHEDULER_H_

#include "mccl.h"
#include "comm.h"
#include "sym_kernels.h"

mcclResult_t mcclMakeSymmetricTaskList(struct mcclComm* comm, struct mcclTaskColl* task, struct mcclIntruQueue<struct mcclTaskColl, &mcclTaskColl::next>* symTaskQueue, struct mcclTaskColl** remainTasksHead);
mcclResult_t mcclSymmetricTaskScheduler(struct mcclComm* comm, struct mcclIntruQueue<struct mcclTaskColl, &mcclTaskColl::next>* symTaskQueue, struct mcclKernelPlan* plan);

#endif // MCCL_SCHEDULER_H_
