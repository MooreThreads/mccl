/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef DOCA_VERBS_MUSA_WRAPPER_H
#define DOCA_VERBS_MUSA_WRAPPER_H

#ifdef __cplusplus
extern "C" {
#endif

#ifdef DOCA_VERBS_USE_MUSA_WRAPPER

/* MUSA type declarations for builds without musa.h */
typedef enum musaError_enum {
    MUSA_SUCCESS = 0,
    MUSA_ERROR_NOT_INITIALIZED = 3,
} MUresult;
typedef int MUdevice;
typedef unsigned long long MUdeviceptr;
typedef enum MUmemRangeHandleType_enum {
    MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD = 0x1,
    MU_MEM_RANGE_HANDLE_TYPE_MAX = 0x7FFFFFFF
} MUmemRangeHandleType;

typedef enum MUpointer_attribute_enum {
    MU_POINTER_ATTRIBUTE_SYNC_MEMOPS =
        6, /**< Synchronize every synchronous memory operation initiated on this region */
} MUpointer_attribute;

typedef enum MUdevice_attribute_enum {
    MU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED =
        124, /**< Device supports buffer sharing with dma_buf mechanism. */
} MUdevice_attribute;

typedef void *MUcontext;

/* Wrapper function declarations */
MUresult doca_verbs_wrapper_muDeviceGetAttribute(int *pi, MUdevice_attribute attrib, MUdevice dev);
MUresult doca_verbs_wrapper_muPointerSetAttribute(const void *value, MUpointer_attribute attribute,
                                                  MUdeviceptr ptr);
MUresult doca_verbs_wrapper_muMemGetHandleForAddressRange(int *pHandle, MUdeviceptr dptr,
                                                          size_t size,
                                                          MUmemRangeHandleType handleType,
                                                          unsigned long long flags);
MUresult doca_verbs_wrapper_muCtxGetCurrent(MUcontext *pctx);

/* Initialization function */
int doca_musa_wrapper_init(void);

#else

#include <musa.h>

/* Direct API calls when wrapper is not enabled */
#define doca_verbs_wrapper_muDeviceGetAttribute muDeviceGetAttribute
#define doca_verbs_wrapper_muPointerSetAttribute muPointerSetAttribute
MUresult doca_verbs_wrapper_muMemGetHandleForAddressRange(int *pHandle, MUdeviceptr dptr, size_t size, MUmemRangeHandleType handleType, unsigned long long flags);
#define doca_verbs_wrapper_muCtxGetCurrent muCtxGetCurrent

/* No initialization needed when wrapper is not enabled */
#define doca_musa_wrapper_init() 0

#endif

#ifdef __cplusplus
}
#endif

#endif /* DOCA_VERBS_MUSA_WRAPPER_H */
