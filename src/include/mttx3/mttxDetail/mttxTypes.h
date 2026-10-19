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

/* This header defines types which are used by the internal implementation
*  of NVTX and callback subscribers.  API clients do not use these types,
*  so they are defined here instead of in nvToolsExt.h to clarify they are
*  not part of the NVTX client API. */

#ifndef MTTX_IMPL_GUARD
#error Never include this file directly -- it is automatically included by mtToolsExt.h.
#endif

/* ------ Dependency-free types binary-compatible with real types ------- */

/* In order to avoid having the MTTX core API headers depend on non-MTTX
*  headers like musa.h, MTTX defines binary-compatible types to use for
*  safely making the initialization versions of all MTTX functions without
*  needing to have definitions for the real types. */

typedef int   mttx_MUdevice;
typedef void* mttx_MUcontext;
typedef void* mttx_MUstream;
typedef void* mttx_MUevent;

typedef void* mttx_musaStream_t;
typedef void* mttx_musaEvent_t;

typedef void* mttx_cl_platform_id;
typedef void* mttx_cl_device_id;
typedef void* mttx_cl_context;
typedef void* mttx_cl_command_queue;
typedef void* mttx_cl_mem;
typedef void* mttx_cl_program;
typedef void* mttx_cl_kernel;
typedef void* mttx_cl_event;
typedef void* mttx_cl_sampler;

typedef struct mttxSyncUser* mttxSyncUser_t;
struct mttxSyncUserAttributes_v0;
typedef struct mttxSyncUserAttributes_v0 mttxSyncUserAttributes_t;

/* --------- Types for function pointers (with fake API types) ---------- */

typedef void (MTTX_API * mttxMarkEx_impl_fntype)(const mttxEventAttributes_t* eventAttrib);
typedef void (MTTX_API * mttxMarkA_impl_fntype)(const char* message);
typedef void (MTTX_API * mttxMarkW_impl_fntype)(const wchar_t* message);
typedef mttxRangeId_t (MTTX_API * mttxRangeStartEx_impl_fntype)(const mttxEventAttributes_t* eventAttrib);
typedef mttxRangeId_t (MTTX_API * mttxRangeStartA_impl_fntype)(const char* message);
typedef mttxRangeId_t (MTTX_API * mttxRangeStartW_impl_fntype)(const wchar_t* message);
typedef void (MTTX_API * mttxRangeEnd_impl_fntype)(mttxRangeId_t id);
typedef int (MTTX_API * mttxRangePushEx_impl_fntype)(const mttxEventAttributes_t* eventAttrib);
typedef int (MTTX_API * mttxRangePushA_impl_fntype)(const char* message);
typedef int (MTTX_API * mttxRangePushW_impl_fntype)(const wchar_t* message);
typedef int (MTTX_API * mttxRangePop_impl_fntype)(void);
typedef void (MTTX_API * mttxNameCategoryA_impl_fntype)(uint32_t category, const char* name);
typedef void (MTTX_API * mttxNameCategoryW_impl_fntype)(uint32_t category, const wchar_t* name);
typedef void (MTTX_API * mttxNameOsThreadA_impl_fntype)(uint32_t threadId, const char* name);
typedef void (MTTX_API * mttxNameOsThreadW_impl_fntype)(uint32_t threadId, const wchar_t* name);

/* Real impl types are defined in mttxImplMusa_v3.h, where MUSA headers are included */
typedef void (MTTX_API * mttxNameMuDeviceA_fakeimpl_fntype)(mttx_MUdevice device, const char* name);
typedef void (MTTX_API * mttxNameMuDeviceW_fakeimpl_fntype)(mttx_MUdevice device, const wchar_t* name);
typedef void (MTTX_API * mttxNameMuContextA_fakeimpl_fntype)(mttx_MUcontext context, const char* name);
typedef void (MTTX_API * mttxNameMuContextW_fakeimpl_fntype)(mttx_MUcontext context, const wchar_t* name);
typedef void (MTTX_API * mttxNameMuStreamA_fakeimpl_fntype)(mttx_MUstream stream, const char* name);
typedef void (MTTX_API * mttxNameMuStreamW_fakeimpl_fntype)(mttx_MUstream stream, const wchar_t* name);
typedef void (MTTX_API * mttxNameMuEventA_fakeimpl_fntype)(mttx_MUevent event, const char* name);
typedef void (MTTX_API * mttxNameMuEventW_fakeimpl_fntype)(mttx_MUevent event, const wchar_t* name);

/* Real impl types are defined in mttxImplOpenCL_v3.h, where OPENCL headers are included */
typedef void (MTTX_API * mttxNameClDeviceA_fakeimpl_fntype)(mttx_cl_device_id device, const char* name);
typedef void (MTTX_API * mttxNameClDeviceW_fakeimpl_fntype)(mttx_cl_device_id device, const wchar_t* name);
typedef void (MTTX_API * mttxNameClContextA_fakeimpl_fntype)(mttx_cl_context context, const char* name);
typedef void (MTTX_API * mttxNameClContextW_fakeimpl_fntype)(mttx_cl_context context, const wchar_t* name);
typedef void (MTTX_API * mttxNameClCommandQueueA_fakeimpl_fntype)(mttx_cl_command_queue command_queue, const char* name);
typedef void (MTTX_API * mttxNameClCommandQueueW_fakeimpl_fntype)(mttx_cl_command_queue command_queue, const wchar_t* name);
typedef void (MTTX_API * mttxNameClMemObjectA_fakeimpl_fntype)(mttx_cl_mem memobj, const char* name);
typedef void (MTTX_API * mttxNameClMemObjectW_fakeimpl_fntype)(mttx_cl_mem memobj, const wchar_t* name);
typedef void (MTTX_API * mttxNameClSamplerA_fakeimpl_fntype)(mttx_cl_sampler sampler, const char* name);
typedef void (MTTX_API * mttxNameClSamplerW_fakeimpl_fntype)(mttx_cl_sampler sampler, const wchar_t* name);
typedef void (MTTX_API * mttxNameClProgramA_fakeimpl_fntype)(mttx_cl_program program, const char* name);
typedef void (MTTX_API * mttxNameClProgramW_fakeimpl_fntype)(mttx_cl_program program, const wchar_t* name);
typedef void (MTTX_API * mttxNameClEventA_fakeimpl_fntype)(mttx_cl_event evnt, const char* name);
typedef void (MTTX_API * mttxNameClEventW_fakeimpl_fntype)(mttx_cl_event evnt, const wchar_t* name);

/* Real impl types are defined in mttxImplMusaRt_v3.h, where MUSART headers are included */
typedef void (MTTX_API * mttxNameMusaDeviceA_impl_fntype)(int device, const char* name);
typedef void (MTTX_API * mttxNameMusaDeviceW_impl_fntype)(int device, const wchar_t* name);
typedef void (MTTX_API * mttxNameMusaStreamA_fakeimpl_fntype)(mttx_musaStream_t stream, const char* name);
typedef void (MTTX_API * mttxNameMusaStreamW_fakeimpl_fntype)(mttx_musaStream_t stream, const wchar_t* name);
typedef void (MTTX_API * mttxNameMusaEventA_fakeimpl_fntype)(mttx_musaEvent_t event, const char* name);
typedef void (MTTX_API * mttxNameMusaEventW_fakeimpl_fntype)(mttx_musaEvent_t event, const wchar_t* name);

typedef void (MTTX_API * mttxDomainMarkEx_impl_fntype)(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib);
typedef mttxRangeId_t (MTTX_API * mttxDomainRangeStartEx_impl_fntype)(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib);
typedef void (MTTX_API * mttxDomainRangeEnd_impl_fntype)(mttxDomainHandle_t domain, mttxRangeId_t id);
typedef int (MTTX_API * mttxDomainRangePushEx_impl_fntype)(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib);
typedef int (MTTX_API * mttxDomainRangePop_impl_fntype)(mttxDomainHandle_t domain);
typedef mttxResourceHandle_t (MTTX_API * mttxDomainResourceCreate_impl_fntype)(mttxDomainHandle_t domain, mttxResourceAttributes_t* attribs);
typedef void (MTTX_API * mttxDomainResourceDestroy_impl_fntype)(mttxResourceHandle_t resource);
typedef void (MTTX_API * mttxDomainNameCategoryA_impl_fntype)(mttxDomainHandle_t domain, uint32_t category, const char* name);
typedef void (MTTX_API * mttxDomainNameCategoryW_impl_fntype)(mttxDomainHandle_t domain, uint32_t category, const wchar_t* name);
typedef mttxStringHandle_t (MTTX_API * mttxDomainRegisterStringA_impl_fntype)(mttxDomainHandle_t domain, const char* string);
typedef mttxStringHandle_t (MTTX_API * mttxDomainRegisterStringW_impl_fntype)(mttxDomainHandle_t domain, const wchar_t* string);
typedef mttxDomainHandle_t (MTTX_API * mttxDomainCreateA_impl_fntype)(const char* message);
typedef mttxDomainHandle_t (MTTX_API * mttxDomainCreateW_impl_fntype)(const wchar_t* message);
typedef void (MTTX_API * mttxDomainDestroy_impl_fntype)(mttxDomainHandle_t domain);
typedef void (MTTX_API * mttxInitialize_impl_fntype)(const void* reserved);

typedef mttxSyncUser_t (MTTX_API * mttxDomainSyncUserCreate_impl_fntype)(mttxDomainHandle_t domain, const mttxSyncUserAttributes_t* attribs);
typedef void (MTTX_API * mttxDomainSyncUserDestroy_impl_fntype)(mttxSyncUser_t handle);
typedef void (MTTX_API * mttxDomainSyncUserAcquireStart_impl_fntype)(mttxSyncUser_t handle);
typedef void (MTTX_API * mttxDomainSyncUserAcquireFailed_impl_fntype)(mttxSyncUser_t handle);
typedef void (MTTX_API * mttxDomainSyncUserAcquireSuccess_impl_fntype)(mttxSyncUser_t handle);
typedef void (MTTX_API * mttxDomainSyncUserReleasing_impl_fntype)(mttxSyncUser_t handle);

/* ---------------- Types for callback subscription --------------------- */

typedef const void *(MTTX_API * NvtxGetExportTableFunc_t)(uint32_t exportTableId);
typedef int (MTTX_API * NvtxInitializeInjectionNvtxFunc_t)(NvtxGetExportTableFunc_t exportTable);

typedef enum NvtxCallbackModule
{
    MTTX_CB_MODULE_INVALID                 = 0,
    MTTX_CB_MODULE_CORE                    = 1,
    MTTX_CB_MODULE_MUSA                    = 2,
    MTTX_CB_MODULE_OPENCL                  = 3,
    MTTX_CB_MODULE_MUSART                  = 4,
    MTTX_CB_MODULE_CORE2                   = 5,
    MTTX_CB_MODULE_SYNC                    = 6,
    /* --- New constants must only be added directly above this line --- */
    MTTX_CB_MODULE_SIZE,
    MTTX_CB_MODULE_FORCE_INT               = 0x7fffffff
} NvtxCallbackModule;

typedef enum NvtxCallbackIdCore
{
    MTTX_CBID_CORE_INVALID                 =  0,
    MTTX_CBID_CORE_MarkEx                  =  1,
    MTTX_CBID_CORE_MarkA                   =  2,
    MTTX_CBID_CORE_MarkW                   =  3,
    MTTX_CBID_CORE_RangeStartEx            =  4,
    MTTX_CBID_CORE_RangeStartA             =  5,
    MTTX_CBID_CORE_RangeStartW             =  6,
    MTTX_CBID_CORE_RangeEnd                =  7,
    MTTX_CBID_CORE_RangePushEx             =  8,
    MTTX_CBID_CORE_RangePushA              =  9,
    MTTX_CBID_CORE_RangePushW              = 10,
    MTTX_CBID_CORE_RangePop                = 11,
    MTTX_CBID_CORE_NameCategoryA           = 12,
    MTTX_CBID_CORE_NameCategoryW           = 13,
    MTTX_CBID_CORE_NameOsThreadA           = 14,
    MTTX_CBID_CORE_NameOsThreadW           = 15,
    /* --- New constants must only be added directly above this line --- */
    MTTX_CBID_CORE_SIZE,
    MTTX_CBID_CORE_FORCE_INT = 0x7fffffff
} NvtxCallbackIdCore;

typedef enum NvtxCallbackIdCore2
{
    MTTX_CBID_CORE2_INVALID                 = 0,
    MTTX_CBID_CORE2_DomainMarkEx            = 1,
    MTTX_CBID_CORE2_DomainRangeStartEx      = 2,
    MTTX_CBID_CORE2_DomainRangeEnd          = 3,
    MTTX_CBID_CORE2_DomainRangePushEx       = 4,
    MTTX_CBID_CORE2_DomainRangePop          = 5,
    MTTX_CBID_CORE2_DomainResourceCreate    = 6,
    MTTX_CBID_CORE2_DomainResourceDestroy   = 7,
    MTTX_CBID_CORE2_DomainNameCategoryA     = 8,
    MTTX_CBID_CORE2_DomainNameCategoryW     = 9,
    MTTX_CBID_CORE2_DomainRegisterStringA   = 10,
    MTTX_CBID_CORE2_DomainRegisterStringW   = 11,
    MTTX_CBID_CORE2_DomainCreateA           = 12,
    MTTX_CBID_CORE2_DomainCreateW           = 13,
    MTTX_CBID_CORE2_DomainDestroy           = 14,
    MTTX_CBID_CORE2_Initialize              = 15,
    /* --- New constants must only be added directly above this line --- */
    MTTX_CBID_CORE2_SIZE,
    MTTX_CBID_CORE2_FORCE_INT               = 0x7fffffff
} NvtxCallbackIdCore2;

typedef enum NvtxCallbackIdMusa
{
    MTTX_CBID_MUSA_INVALID                 =  0,
    MTTX_CBID_MUSA_NameMuDeviceA           =  1,
    MTTX_CBID_MUSA_NameMuDeviceW           =  2,
    MTTX_CBID_MUSA_NameMuContextA          =  3,
    MTTX_CBID_MUSA_NameMuContextW          =  4,
    MTTX_CBID_MUSA_NameMuStreamA           =  5,
    MTTX_CBID_MUSA_NameMuStreamW           =  6,
    MTTX_CBID_MUSA_NameMuEventA            =  7,
    MTTX_CBID_MUSA_NameMuEventW            =  8,
    /* --- New constants must only be added directly above this line --- */
    MTTX_CBID_MUSA_SIZE,
    MTTX_CBID_MUSA_FORCE_INT               = 0x7fffffff
} NvtxCallbackIdMusa;

typedef enum NvtxCallbackIdMusaRt
{
    MTTX_CBID_MUSART_INVALID               =  0,
    MTTX_CBID_MUSART_NameMusaDeviceA       =  1,
    MTTX_CBID_MUSART_NameMusaDeviceW       =  2,
    MTTX_CBID_MUSART_NameMusaStreamA       =  3,
    MTTX_CBID_MUSART_NameMusaStreamW       =  4,
    MTTX_CBID_MUSART_NameMusaEventA        =  5,
    MTTX_CBID_MUSART_NameMusaEventW        =  6,
    /* --- New constants must only be added directly above this line --- */
    MTTX_CBID_MUSART_SIZE,
    MTTX_CBID_MUSART_FORCE_INT             = 0x7fffffff
} NvtxCallbackIdMusaRt;

typedef enum NvtxCallbackIdOpenCL
{
    MTTX_CBID_OPENCL_INVALID               =  0,
    MTTX_CBID_OPENCL_NameClDeviceA         =  1,
    MTTX_CBID_OPENCL_NameClDeviceW         =  2,
    MTTX_CBID_OPENCL_NameClContextA        =  3,
    MTTX_CBID_OPENCL_NameClContextW        =  4,
    MTTX_CBID_OPENCL_NameClCommandQueueA   =  5,
    MTTX_CBID_OPENCL_NameClCommandQueueW   =  6,
    MTTX_CBID_OPENCL_NameClMemObjectA      =  7,
    MTTX_CBID_OPENCL_NameClMemObjectW      =  8,
    MTTX_CBID_OPENCL_NameClSamplerA        =  9,
    MTTX_CBID_OPENCL_NameClSamplerW        = 10,
    MTTX_CBID_OPENCL_NameClProgramA        = 11,
    MTTX_CBID_OPENCL_NameClProgramW        = 12,
    MTTX_CBID_OPENCL_NameClEventA          = 13,
    MTTX_CBID_OPENCL_NameClEventW          = 14,
    /* --- New constants must only be added directly above this line --- */
    MTTX_CBID_OPENCL_SIZE,
    MTTX_CBID_OPENCL_FORCE_INT             = 0x7fffffff
} NvtxCallbackIdOpenCL;

typedef enum NvtxCallbackIdSync
{
    MTTX_CBID_SYNC_INVALID                      = 0,
    MTTX_CBID_SYNC_DomainSyncUserCreate         = 1,
    MTTX_CBID_SYNC_DomainSyncUserDestroy        = 2,
    MTTX_CBID_SYNC_DomainSyncUserAcquireStart   = 3,
    MTTX_CBID_SYNC_DomainSyncUserAcquireFailed  = 4,
    MTTX_CBID_SYNC_DomainSyncUserAcquireSuccess = 5,
    MTTX_CBID_SYNC_DomainSyncUserReleasing      = 6,
    /* --- New constants must only be added directly above this line --- */
    MTTX_CBID_SYNC_SIZE,
    MTTX_CBID_SYNC_FORCE_INT                    = 0x7fffffff
} NvtxCallbackIdSync;

/* IDs for MTTX Export Tables */
typedef enum NvtxExportTableID
{
    MTTX_ETID_INVALID                      = 0,
    MTTX_ETID_CALLBACKS                    = 1,
    MTTX_ETID_RESERVED0                    = 2,
    MTTX_ETID_VERSIONINFO                  = 3,
    /* --- New constants must only be added directly above this line --- */
    MTTX_ETID_SIZE,
    MTTX_ETID_FORCE_INT                    = 0x7fffffff
} NvtxExportTableID;

typedef void (* NvtxFunctionPointer)(void); /* generic uncallable function pointer, must be casted to appropriate function type */
typedef NvtxFunctionPointer** NvtxFunctionTable; /* double pointer because array(1) of pointers(2) to function pointers */

typedef struct NvtxExportTableCallbacks
{
    size_t struct_size;

    /* returns an array of pointer to function pointers*/
    int (MTTX_API *GetModuleFunctionTable)(
        NvtxCallbackModule module,
        NvtxFunctionTable* out_table,
        unsigned int* out_size);
} NvtxExportTableCallbacks;

typedef struct NvtxExportTableVersionInfo
{
    /* sizeof(NvtxExportTableVersionInfo) */
    size_t struct_size;

    /* The API version comes from the MTTX library linked to the app.  The
    * injection library is can use this info to make some assumptions */
    uint32_t version;

    /* Reserved for alignment, do not use */
    uint32_t reserved0;

    /* This must be set by tools when attaching to provide applications
    *  the ability to, in emergency situations, detect problematic tools
    *  versions and modify the MTTX source to prevent attaching anything
    *  that causes trouble in the app.  Currently, this value is ignored. */
    void (MTTX_API *SetInjectionNvtxVersion)(
        uint32_t version);
} NvtxExportTableVersionInfo;







