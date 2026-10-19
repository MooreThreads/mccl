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

#ifndef _GIN_HOST_GDAKI_H_
#define _GIN_HOST_GDAKI_H_

#ifndef DOCA_VERBS_USE_MUSA_WRAPPER
#define DOCA_VERBS_USE_MUSA_WRAPPER
#endif

#ifndef DOCA_VERBS_USE_NET_WRAPPER
#define DOCA_VERBS_USE_NET_WRAPPER
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <linux/types.h>
#include <musa.h>
#include <musa_runtime_api.h>
#include "mccl.h"
#include "gin/gin_host.h"

mcclResult_t mcclGinGdakiCreateContext(void *collComm, int nSignals, int nCounters,
                                       int nContexts, int queueDepth, int trafficClass,
                                       void **outGinCtx, mcclNetDeviceHandle_v11_t **outDevHandle);
mcclResult_t mcclGinGdakiResetSignalsCounters(void *ginCtx, uint32_t signal0, int nSignals,
                                              uint32_t counter0, int nCounters);
mcclResult_t mcclGinGdakiDestroyContext(void *ginCtx);
mcclResult_t mcclGinGdakiRegMrSym(void *collComm, void *data, size_t size, int type, void **mhandle,
                                  void **ginHandle);
mcclResult_t mcclGinGdakiDeregMrSym(void *collComm, void *mhandle);
mcclResult_t mcclGinGdakiProgress(void *ginCtx);
mcclResult_t mcclGinGdakiQueryLastError(void *ginCtx, bool *hasError);
mcclResult_t mcclGinGdakiGetSubmissionMode(void *ginCtx, bool *ringOnlySubmission);

#endif
