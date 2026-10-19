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

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/syslog.h>
#include <mutex>

#include "doca_verbs_musa_wrapper.h"
#include "doca_gpunetio_log.hpp"

/* Function pointer types for MUSA device APIs */
typedef MUresult (*muDeviceGetAttribute_t)(int *pi, MUdevice_attribute attrib, MUdevice dev);
typedef MUresult (*muPointerSetAttribute_t)(const void *value, MUpointer_attribute attribute,
                                            MUdeviceptr ptr);
typedef MUresult (*muMemGetHandleForAddressRange_t)(int *pHandle, MUdeviceptr dptr, size_t size,
                                                    MUmemRangeHandleType handleType,
                                                    unsigned long long flags);
typedef MUresult (*muCtxGetCurrent_t)(MUcontext *pctx);

/* Global function pointers */
muDeviceGetAttribute_t p_muDeviceGetAttribute = nullptr;
muPointerSetAttribute_t p_muPointerSetAttribute = nullptr;
muMemGetHandleForAddressRange_t p_muMemGetHandleForAddressRange = nullptr;
muCtxGetCurrent_t p_muCtxGetCurrent = nullptr;

static void *musa_handle = nullptr;

/* Helper function to get function pointer from libmusa */
static void *get_musa_symbol(const char *symbol_name) {
    void *symbol = dlsym(musa_handle, symbol_name);
    if (!symbol) {
        DOCA_LOG(LOG_ERR, "Failed to get symbol %s: %s\n", symbol_name, dlerror());
        return nullptr;
    }
    return symbol;
}

static void doca_verbs_wrapper_init_once(int *ret) {
    /* Open libmusa.so */
    musa_handle = dlopen("libmusa.so", RTLD_LAZY);
    if (!musa_handle) {
        musa_handle = dlopen("libmusa.so.1", RTLD_LAZY);
        if (!musa_handle) {
            DOCA_LOG(LOG_ERR, "Failed to open libmusa: %s\n", dlerror());
            *ret = -1;
            return;
        }
    }

    /* Get function pointers */
    p_muDeviceGetAttribute = (muDeviceGetAttribute_t)get_musa_symbol("muDeviceGetAttribute");
    p_muPointerSetAttribute = (muPointerSetAttribute_t)get_musa_symbol("muPointerSetAttribute");
    p_muMemGetHandleForAddressRange =
        (muMemGetHandleForAddressRange_t)get_musa_symbol("muMemGetHandleForAddressRange");
    p_muCtxGetCurrent = (muCtxGetCurrent_t)get_musa_symbol("muCtxGetCurrent");

    /* Check if all symbols were found */
    if (!p_muDeviceGetAttribute || !p_muPointerSetAttribute || !p_muMemGetHandleForAddressRange ||
        !p_muCtxGetCurrent) {
        DOCA_LOG(LOG_ERR, "Failed to get all required MUSA symbols\n");
        dlclose(musa_handle);
        musa_handle = nullptr;
        *ret = -1;
        return;
    }

    *ret = 0;
}

static int init_musa_wrapper(void) {
    int ret = 0;
    static std::once_flag once;
    std::call_once(once, doca_verbs_wrapper_init_once, &ret);
    return ret;
}

/* Wrapper function implementations */
MUresult doca_verbs_wrapper_muDeviceGetAttribute(int *pi, MUdevice_attribute attrib, MUdevice dev) {
    if (init_musa_wrapper() != 0) return MUSA_ERROR_NOT_INITIALIZED;
    return p_muDeviceGetAttribute(pi, attrib, dev);
}

MUresult doca_verbs_wrapper_muPointerSetAttribute(const void *value, MUpointer_attribute attribute,
                                                  MUdeviceptr ptr) {
    if (init_musa_wrapper() != 0) return MUSA_ERROR_NOT_INITIALIZED;
    return p_muPointerSetAttribute(value, attribute, ptr);
}

MUresult doca_verbs_wrapper_muMemGetHandleForAddressRange(int *pHandle, MUdeviceptr dptr,
                                                          size_t size,
                                                          MUmemRangeHandleType handleType,
                                                          unsigned long long flags) {
    if (init_musa_wrapper() != 0) return MUSA_ERROR_NOT_INITIALIZED;
    return p_muMemGetHandleForAddressRange(pHandle, dptr, size, handleType, flags);
}

MUresult doca_verbs_wrapper_muCtxGetCurrent(MUcontext *pctx) {
    if (init_musa_wrapper() != 0) return MUSA_ERROR_NOT_INITIALIZED;
    return p_muCtxGetCurrent(pctx);
}
