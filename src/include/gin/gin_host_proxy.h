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

#ifndef GIN_HOST_PROXY_H_
#define GIN_HOST_PROXY_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <linux/types.h>
#include "mccl.h"
#include "gin/gin_host.h"
#include "plugin/mccl_net.h"

mcclResult_t mcclGinProxyCreateContext(struct mcclComm *comm, void *collComm, int devId,
                                       int nSignals, int nCounters, void **outGinCtx,
                                       mcclNetDeviceHandle_v11_t **outDevHandle);
mcclResult_t mcclGinProxyResetSignalsCounters(void *ginCtx, uint32_t signal0, int nSignals,
                                              uint32_t counter0, int nCounters);
mcclResult_t mcclGinProxyRegister(mcclGin_t *ginComm, void *ginCtx, void *addr, size_t size,
                                  int type, int mr_flags, void **mhandle, void **ginHandle);
mcclResult_t mcclGinProxyDeregister(mcclGin_t *ginComm, void *ginCtx, void *mhandle);
mcclResult_t mcclGinProxyDestroyContext(mcclGin_t *ginComm, void *ginCtx);
mcclResult_t mcclGinProxyProgress(mcclGin_t *ginComm, void *ginCtx);
mcclResult_t mcclGinProxyQueryLastError(mcclGin_t *ginComm, void *ginCtx, bool *hasError);

#endif
