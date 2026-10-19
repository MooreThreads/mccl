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

MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxMarkEx_impl_init)(const mttxEventAttributes_t* eventAttrib);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxMarkA_impl_init)(const char* message);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxMarkW_impl_init)(const wchar_t* message);
MTTX_LINKONCE_FWDDECL_FUNCTION mttxRangeId_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangeStartEx_impl_init)(const mttxEventAttributes_t* eventAttrib);
MTTX_LINKONCE_FWDDECL_FUNCTION mttxRangeId_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangeStartA_impl_init)(const char* message);
MTTX_LINKONCE_FWDDECL_FUNCTION mttxRangeId_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangeStartW_impl_init)(const wchar_t* message);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangeEnd_impl_init)(mttxRangeId_t id);
MTTX_LINKONCE_FWDDECL_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangePushEx_impl_init)(const mttxEventAttributes_t* eventAttrib);
MTTX_LINKONCE_FWDDECL_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangePushA_impl_init)(const char* message);
MTTX_LINKONCE_FWDDECL_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangePushW_impl_init)(const wchar_t* message);
MTTX_LINKONCE_FWDDECL_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangePop_impl_init)(void);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameCategoryA_impl_init)(uint32_t category, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameCategoryW_impl_init)(uint32_t category, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameOsThreadA_impl_init)(uint32_t threadId, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameOsThreadW_impl_init)(uint32_t threadId, const wchar_t* name);

MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuDeviceA_impl_init)(mttx_MUdevice device, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuDeviceW_impl_init)(mttx_MUdevice device, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuContextA_impl_init)(mttx_MUcontext context, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuContextW_impl_init)(mttx_MUcontext context, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuStreamA_impl_init)(mttx_MUstream stream, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuStreamW_impl_init)(mttx_MUstream stream, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuEventA_impl_init)(mttx_MUevent event, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuEventW_impl_init)(mttx_MUevent event, const wchar_t* name);

MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClDeviceA_impl_init)(mttx_cl_device_id device, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClDeviceW_impl_init)(mttx_cl_device_id device, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClContextA_impl_init)(mttx_cl_context context, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClContextW_impl_init)(mttx_cl_context context, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClCommandQueueA_impl_init)(mttx_cl_command_queue command_queue, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClCommandQueueW_impl_init)(mttx_cl_command_queue command_queue, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClMemObjectA_impl_init)(mttx_cl_mem memobj, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClMemObjectW_impl_init)(mttx_cl_mem memobj, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClSamplerA_impl_init)(mttx_cl_sampler sampler, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClSamplerW_impl_init)(mttx_cl_sampler sampler, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClProgramA_impl_init)(mttx_cl_program program, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClProgramW_impl_init)(mttx_cl_program program, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClEventA_impl_init)(mttx_cl_event evnt, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClEventW_impl_init)(mttx_cl_event evnt, const wchar_t* name);

MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaDeviceA_impl_init)(int device, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaDeviceW_impl_init)(int device, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaStreamA_impl_init)(mttx_musaStream_t stream, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaStreamW_impl_init)(mttx_musaStream_t stream, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaEventA_impl_init)(mttx_musaEvent_t event, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaEventW_impl_init)(mttx_musaEvent_t event, const wchar_t* name);

MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainMarkEx_impl_init)(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib);
MTTX_LINKONCE_FWDDECL_FUNCTION mttxRangeId_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRangeStartEx_impl_init)(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRangeEnd_impl_init)(mttxDomainHandle_t domain, mttxRangeId_t id);
MTTX_LINKONCE_FWDDECL_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRangePushEx_impl_init)(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib);
MTTX_LINKONCE_FWDDECL_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRangePop_impl_init)(mttxDomainHandle_t domain);
MTTX_LINKONCE_FWDDECL_FUNCTION mttxResourceHandle_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainResourceCreate_impl_init)(mttxDomainHandle_t domain, mttxResourceAttributes_t* attribs);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainResourceDestroy_impl_init)(mttxResourceHandle_t resource);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainNameCategoryA_impl_init)(mttxDomainHandle_t domain, uint32_t category, const char* name);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainNameCategoryW_impl_init)(mttxDomainHandle_t domain, uint32_t category, const wchar_t* name);
MTTX_LINKONCE_FWDDECL_FUNCTION mttxStringHandle_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRegisterStringA_impl_init)(mttxDomainHandle_t domain, const char* string);
MTTX_LINKONCE_FWDDECL_FUNCTION mttxStringHandle_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRegisterStringW_impl_init)(mttxDomainHandle_t domain, const wchar_t* string);
MTTX_LINKONCE_FWDDECL_FUNCTION mttxDomainHandle_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainCreateA_impl_init)(const char* message);
MTTX_LINKONCE_FWDDECL_FUNCTION mttxDomainHandle_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainCreateW_impl_init)(const wchar_t* message);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainDestroy_impl_init)(mttxDomainHandle_t domain);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxInitialize_impl_init)(const void* reserved);

MTTX_LINKONCE_FWDDECL_FUNCTION mttxSyncUser_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserCreate_impl_init)(mttxDomainHandle_t domain, const mttxSyncUserAttributes_t* attribs);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserDestroy_impl_init)(mttxSyncUser_t handle);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireStart_impl_init)(mttxSyncUser_t handle);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireFailed_impl_init)(mttxSyncUser_t handle);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireSuccess_impl_init)(mttxSyncUser_t handle);
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserReleasing_impl_init)(mttxSyncUser_t handle);
