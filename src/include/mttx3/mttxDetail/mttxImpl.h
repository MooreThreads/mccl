/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2009-2022  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

#ifndef MTTX_IMPL_GUARD
#error Never include this file directly -- it is automatically included by mtToolsExt.h (except when MTTX_NO_IMPL is defined).
#endif

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>

/* ---- Include required platform headers ---- */

#if defined(_WIN32)

#include <windows.h>

#else
#include <unistd.h>

#if defined(__ANDROID__)
#include <android/api-level.h>
#endif

#if defined(__linux__) || defined(__CYGWIN__)
#include <sched.h>
#endif

#include <sys/types.h>
#include <limits.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <errno.h>
#include <pthread.h>

#endif

/* ---- Define macros used in this file ---- */

#define MTTX_INIT_STATE_FRESH 0
#define MTTX_INIT_STATE_STARTED 1
#define MTTX_INIT_STATE_COMPLETE 2

#ifdef MTTX_DEBUG_PRINT
#ifdef __ANDROID__
#include <android/log.h>
#define MTTX_ERR(...) __android_log_print(ANDROID_LOG_ERROR, "NVTOOLSEXT", __VA_ARGS__);
#define MTTX_INFO(...) __android_log_print(ANDROID_LOG_INFO, "NVTOOLSEXT", __VA_ARGS__);
#else
#include <stdio.h>
#define MTTX_ERR(...) fprintf(stderr, "MTTX_ERROR: " __VA_ARGS__)
#define MTTX_INFO(...) fprintf(stderr, "MTTX_INFO: " __VA_ARGS__)
#endif
#else /* !defined(MTTX_DEBUG_PRINT) */
#define MTTX_ERR(...)
#define MTTX_INFO(...)
#endif

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

#ifdef __GNUC__
#pragma GCC visibility push(hidden)
#endif

/* ---- Forward declare all functions referenced in globals ---- */

MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)(void);
MTTX_LINKONCE_FWDDECL_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxEtiGetModuleFunctionTable)(
    NvtxCallbackModule module,
    NvtxFunctionTable* out_table,
    unsigned int* out_size);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxEtiSetInjectionNvtxVersion)(
    uint32_t version);
MTTX_LINKONCE_FWDDECL_FUNCTION const void* MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxGetExportTable)(
    uint32_t exportTableId);

#include "mttxInitDecls.h"

/* ---- Define all globals ---- */

typedef struct mttxGlobals_t
{
    volatile unsigned int initState;
    NvtxExportTableCallbacks etblCallbacks;
    NvtxExportTableVersionInfo etblVersionInfo;

    /* Implementation function pointers */
    mttxMarkEx_impl_fntype mttxMarkEx_impl_fnptr;
    mttxMarkA_impl_fntype mttxMarkA_impl_fnptr;
    mttxMarkW_impl_fntype mttxMarkW_impl_fnptr;
    mttxRangeStartEx_impl_fntype mttxRangeStartEx_impl_fnptr;
    mttxRangeStartA_impl_fntype mttxRangeStartA_impl_fnptr;
    mttxRangeStartW_impl_fntype mttxRangeStartW_impl_fnptr;
    mttxRangeEnd_impl_fntype mttxRangeEnd_impl_fnptr;
    mttxRangePushEx_impl_fntype mttxRangePushEx_impl_fnptr;
    mttxRangePushA_impl_fntype mttxRangePushA_impl_fnptr;
    mttxRangePushW_impl_fntype mttxRangePushW_impl_fnptr;
    mttxRangePop_impl_fntype mttxRangePop_impl_fnptr;
    mttxNameCategoryA_impl_fntype mttxNameCategoryA_impl_fnptr;
    mttxNameCategoryW_impl_fntype mttxNameCategoryW_impl_fnptr;
    mttxNameOsThreadA_impl_fntype mttxNameOsThreadA_impl_fnptr;
    mttxNameOsThreadW_impl_fntype mttxNameOsThreadW_impl_fnptr;

    mttxNameMuDeviceA_fakeimpl_fntype mttxNameMuDeviceA_impl_fnptr;
    mttxNameMuDeviceW_fakeimpl_fntype mttxNameMuDeviceW_impl_fnptr;
    mttxNameMuContextA_fakeimpl_fntype mttxNameMuContextA_impl_fnptr;
    mttxNameMuContextW_fakeimpl_fntype mttxNameMuContextW_impl_fnptr;
    mttxNameMuStreamA_fakeimpl_fntype mttxNameMuStreamA_impl_fnptr;
    mttxNameMuStreamW_fakeimpl_fntype mttxNameMuStreamW_impl_fnptr;
    mttxNameMuEventA_fakeimpl_fntype mttxNameMuEventA_impl_fnptr;
    mttxNameMuEventW_fakeimpl_fntype mttxNameMuEventW_impl_fnptr;

    mttxNameClDeviceA_fakeimpl_fntype mttxNameClDeviceA_impl_fnptr;
    mttxNameClDeviceW_fakeimpl_fntype mttxNameClDeviceW_impl_fnptr;
    mttxNameClContextA_fakeimpl_fntype mttxNameClContextA_impl_fnptr;
    mttxNameClContextW_fakeimpl_fntype mttxNameClContextW_impl_fnptr;
    mttxNameClCommandQueueA_fakeimpl_fntype mttxNameClCommandQueueA_impl_fnptr;
    mttxNameClCommandQueueW_fakeimpl_fntype mttxNameClCommandQueueW_impl_fnptr;
    mttxNameClMemObjectA_fakeimpl_fntype mttxNameClMemObjectA_impl_fnptr;
    mttxNameClMemObjectW_fakeimpl_fntype mttxNameClMemObjectW_impl_fnptr;
    mttxNameClSamplerA_fakeimpl_fntype mttxNameClSamplerA_impl_fnptr;
    mttxNameClSamplerW_fakeimpl_fntype mttxNameClSamplerW_impl_fnptr;
    mttxNameClProgramA_fakeimpl_fntype mttxNameClProgramA_impl_fnptr;
    mttxNameClProgramW_fakeimpl_fntype mttxNameClProgramW_impl_fnptr;
    mttxNameClEventA_fakeimpl_fntype mttxNameClEventA_impl_fnptr;
    mttxNameClEventW_fakeimpl_fntype mttxNameClEventW_impl_fnptr;

    mttxNameMusaDeviceA_impl_fntype mttxNameMusaDeviceA_impl_fnptr;
    mttxNameMusaDeviceW_impl_fntype mttxNameMusaDeviceW_impl_fnptr;
    mttxNameMusaStreamA_fakeimpl_fntype mttxNameMusaStreamA_impl_fnptr;
    mttxNameMusaStreamW_fakeimpl_fntype mttxNameMusaStreamW_impl_fnptr;
    mttxNameMusaEventA_fakeimpl_fntype mttxNameMusaEventA_impl_fnptr;
    mttxNameMusaEventW_fakeimpl_fntype mttxNameMusaEventW_impl_fnptr;

    mttxDomainMarkEx_impl_fntype mttxDomainMarkEx_impl_fnptr;
    mttxDomainRangeStartEx_impl_fntype mttxDomainRangeStartEx_impl_fnptr;
    mttxDomainRangeEnd_impl_fntype mttxDomainRangeEnd_impl_fnptr;
    mttxDomainRangePushEx_impl_fntype mttxDomainRangePushEx_impl_fnptr;
    mttxDomainRangePop_impl_fntype mttxDomainRangePop_impl_fnptr;
    mttxDomainResourceCreate_impl_fntype mttxDomainResourceCreate_impl_fnptr;
    mttxDomainResourceDestroy_impl_fntype mttxDomainResourceDestroy_impl_fnptr;
    mttxDomainNameCategoryA_impl_fntype mttxDomainNameCategoryA_impl_fnptr;
    mttxDomainNameCategoryW_impl_fntype mttxDomainNameCategoryW_impl_fnptr;
    mttxDomainRegisterStringA_impl_fntype mttxDomainRegisterStringA_impl_fnptr;
    mttxDomainRegisterStringW_impl_fntype mttxDomainRegisterStringW_impl_fnptr;
    mttxDomainCreateA_impl_fntype mttxDomainCreateA_impl_fnptr;
    mttxDomainCreateW_impl_fntype mttxDomainCreateW_impl_fnptr;
    mttxDomainDestroy_impl_fntype mttxDomainDestroy_impl_fnptr;
    mttxInitialize_impl_fntype mttxInitialize_impl_fnptr;

    mttxDomainSyncUserCreate_impl_fntype mttxDomainSyncUserCreate_impl_fnptr;
    mttxDomainSyncUserDestroy_impl_fntype mttxDomainSyncUserDestroy_impl_fnptr;
    mttxDomainSyncUserAcquireStart_impl_fntype mttxDomainSyncUserAcquireStart_impl_fnptr;
    mttxDomainSyncUserAcquireFailed_impl_fntype mttxDomainSyncUserAcquireFailed_impl_fnptr;
    mttxDomainSyncUserAcquireSuccess_impl_fntype mttxDomainSyncUserAcquireSuccess_impl_fnptr;
    mttxDomainSyncUserReleasing_impl_fntype mttxDomainSyncUserReleasing_impl_fnptr;

    /* Tables of function pointers -- Extra null added to the end to ensure
    *  a crash instead of silent corruption if a tool reads off the end. */
    NvtxFunctionPointer* functionTable_CORE  [MTTX_CBID_CORE_SIZE   + 1];
    NvtxFunctionPointer* functionTable_MUSA  [MTTX_CBID_MUSA_SIZE   + 1];
    NvtxFunctionPointer* functionTable_OPENCL[MTTX_CBID_OPENCL_SIZE + 1];
    NvtxFunctionPointer* functionTable_MUSART[MTTX_CBID_MUSART_SIZE + 1];
    NvtxFunctionPointer* functionTable_CORE2 [MTTX_CBID_CORE2_SIZE  + 1];
    NvtxFunctionPointer* functionTable_SYNC  [MTTX_CBID_SYNC_SIZE   + 1];
} mttxGlobals_t;

MTTX_LINKONCE_DEFINE_GLOBAL mttxGlobals_t MTTX_VERSIONED_IDENTIFIER(mttxGlobals) =
{
    MTTX_INIT_STATE_FRESH,

    {
        sizeof(NvtxExportTableCallbacks),
        MTTX_VERSIONED_IDENTIFIER(mttxEtiGetModuleFunctionTable)
    },
    {
        sizeof(NvtxExportTableVersionInfo),
        MTTX_VERSION,
        0,
        MTTX_VERSIONED_IDENTIFIER(mttxEtiSetInjectionNvtxVersion)
    },

    /* Implementation function pointers */
    MTTX_VERSIONED_IDENTIFIER(mttxMarkEx_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxMarkA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxMarkW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxRangeStartEx_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxRangeStartA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxRangeStartW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxRangeEnd_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxRangePushEx_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxRangePushA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxRangePushW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxRangePop_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameCategoryA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameCategoryW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameOsThreadA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameOsThreadW_impl_init),

    MTTX_VERSIONED_IDENTIFIER(mttxNameMuDeviceA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMuDeviceW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMuContextA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMuContextW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMuStreamA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMuStreamW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMuEventA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMuEventW_impl_init),

    MTTX_VERSIONED_IDENTIFIER(mttxNameClDeviceA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClDeviceW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClContextA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClContextW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClCommandQueueA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClCommandQueueW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClMemObjectA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClMemObjectW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClSamplerA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClSamplerW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClProgramA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClProgramW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClEventA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameClEventW_impl_init),

    MTTX_VERSIONED_IDENTIFIER(mttxNameMusaDeviceA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMusaDeviceW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMusaStreamA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMusaStreamW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMusaEventA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxNameMusaEventW_impl_init),

    MTTX_VERSIONED_IDENTIFIER(mttxDomainMarkEx_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainRangeStartEx_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainRangeEnd_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainRangePushEx_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainRangePop_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainResourceCreate_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainResourceDestroy_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainNameCategoryA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainNameCategoryW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainRegisterStringA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainRegisterStringW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainCreateA_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainCreateW_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainDestroy_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxInitialize_impl_init),

    MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserCreate_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserDestroy_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireStart_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireFailed_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireSuccess_impl_init),
    MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserReleasing_impl_init),

    /* Tables of function pointers */
    {
        0,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkEx_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartEx_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeEnd_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushEx_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePop_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameCategoryA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameCategoryW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameOsThreadA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameOsThreadW_impl_fnptr,
        0
    },
    {
        0,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuDeviceA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuDeviceW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuContextA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuContextW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuStreamA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuStreamW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuEventA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuEventW_impl_fnptr,
        0
    },
    {
        0,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClDeviceA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClDeviceW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClContextA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClContextW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClCommandQueueA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClCommandQueueW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClMemObjectA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClMemObjectW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClSamplerA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClSamplerW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClProgramA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClProgramW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClEventA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClEventW_impl_fnptr,
        0
    },
    {
        0,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaDeviceA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaDeviceW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaStreamA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaStreamW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaEventA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaEventW_impl_fnptr,
        0
    },
    {
        0,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainMarkEx_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangeStartEx_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangeEnd_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangePushEx_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangePop_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainResourceCreate_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainResourceDestroy_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainNameCategoryA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainNameCategoryW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRegisterStringA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRegisterStringW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainCreateA_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainCreateW_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainDestroy_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxInitialize_impl_fnptr,
        0
    },
    {
        0,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserCreate_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserDestroy_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireStart_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireFailed_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireSuccess_impl_fnptr,
        (NvtxFunctionPointer*)&MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserReleasing_impl_fnptr,
        0
    }
};

/* ---- Define static inline implementations of core API functions ---- */

#include "mttxImplCore.h"

/* ---- Define implementations of export table functions ---- */

MTTX_LINKONCE_DEFINE_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxEtiGetModuleFunctionTable)(
    NvtxCallbackModule module,
    NvtxFunctionTable* out_table,
    unsigned int* out_size)
{
    unsigned int bytes = 0;
    NvtxFunctionTable table = (NvtxFunctionTable)0;

    switch (module)
    {
    case MTTX_CB_MODULE_CORE:
        table = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_CORE;
        bytes = (unsigned int)sizeof(MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_CORE);
        break;
    case MTTX_CB_MODULE_MUSA:
        table = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_MUSA;
        bytes = (unsigned int)sizeof(MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_MUSA);
        break;
    case MTTX_CB_MODULE_OPENCL:
        table = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_OPENCL;
        bytes = (unsigned int)sizeof(MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_OPENCL);
        break;
    case MTTX_CB_MODULE_MUSART:
        table = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_MUSART;
        bytes = (unsigned int)sizeof(MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_MUSART);
        break;
    case MTTX_CB_MODULE_CORE2:
        table = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_CORE2;
        bytes = (unsigned int)sizeof(MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_CORE2);
        break;
    case MTTX_CB_MODULE_SYNC:
        table = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_SYNC;
        bytes = (unsigned int)sizeof(MTTX_VERSIONED_IDENTIFIER(mttxGlobals).functionTable_SYNC);
        break;
    default: return 0;
    }

    if (out_size)
        *out_size = (bytes / (unsigned int)sizeof(NvtxFunctionPointer*)) - 1;

    if (out_table)
        *out_table = table;

    return 1;
}

MTTX_LINKONCE_DEFINE_FUNCTION const void* MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxGetExportTable)(uint32_t exportTableId)
{
    switch (exportTableId)
    {
    case MTTX_ETID_CALLBACKS:       return &MTTX_VERSIONED_IDENTIFIER(mttxGlobals).etblCallbacks;
    case MTTX_ETID_VERSIONINFO:     return &MTTX_VERSIONED_IDENTIFIER(mttxGlobals).etblVersionInfo;
    default:                        return 0;
    }
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxEtiSetInjectionNvtxVersion)(uint32_t version)
{
    /* Reserved for custom implementations to resolve problems with tools */
    (void)version;
}

/* ---- Define implementations of init versions of all API functions ---- */

#include "mttxInitDefs.h"

/* ---- Define implementations of initialization functions ---- */

#include "mttxInit.h"

#ifdef __GNUC__
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */
