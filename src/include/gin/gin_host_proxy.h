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
#include "plugin/mccl_rma.h"

mcclResult_t mcclGinProxyInit(struct mcclComm *comm);
mcclResult_t mcclGinProxyResetSignalsCounters(void *ginCtx, uint32_t signal0, int nSignals,
                                              uint32_t counter0, int nCounters);

// RMA-backed GIN Proxy entry points. These preserve MCCL's existing GFD/control
// queue implementation while routing transport operations through mcclRma_t.
mcclResult_t mcclGinProxyCreateRmaContext(
    struct mcclComm *comm, mcclRma_t *rmaBackend, void *collComm, int devId,
    int nSignals, int nCounters, int nContexts,
    const mcclGinRuntimeProperties *properties, int trafficClass, void **outGinCtx,
    mcclNetDeviceHandle_v11_t **outDevHandle);
mcclResult_t mcclGinProxyRegisterRma(void *ginCtx, void *addr, size_t size, int type,
                                     int mrFlags, void **mhandle, void **ginHandle);
mcclResult_t mcclGinProxyDeregisterRma(void *ginCtx, void *mhandle);
mcclResult_t mcclGinProxyDestroyRmaContext(void *ginCtx);
mcclResult_t mcclGinProxyProgressRma(void *ginCtx);

// Registers device or host memory with an RMA backend. MUSA device memory is
// registered through DMA-BUF first and falls back to the IOVA/VA path when
// DMA-BUF is unavailable. MCCL_DEFAULT_RMA_MR_TYPE only selects which mechanism
// is tried first for device memory; a failed attempt falls back to the other one
// and logs the downgrade. Host memory always takes the host path.
mcclResult_t mcclRmaRegMrSym(mcclRma_t *rmaBackend, void *collComm,
                             const mcclNetProperties_v12_t *props, void *addr,
                             size_t size, int type, uint64_t mrFlags, void **mhandle);
mcclResult_t mcclGinProxyQueryLastErrorRma(void *ginCtx, bool *hasError);

#endif
