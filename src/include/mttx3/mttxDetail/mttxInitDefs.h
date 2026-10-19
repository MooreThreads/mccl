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

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxMarkEx_impl_init)(const mttxEventAttributes_t* eventAttrib){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxMarkEx(eventAttrib);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxMarkA_impl_init)(const char* message){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxMarkA(message);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxMarkW_impl_init)(const wchar_t* message){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxMarkW(message);
}

MTTX_LINKONCE_DEFINE_FUNCTION mttxRangeId_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangeStartEx_impl_init)(const mttxEventAttributes_t* eventAttrib){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxRangeStartEx(eventAttrib);
}

MTTX_LINKONCE_DEFINE_FUNCTION mttxRangeId_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangeStartA_impl_init)(const char* message){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxRangeStartA(message);
}

MTTX_LINKONCE_DEFINE_FUNCTION mttxRangeId_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangeStartW_impl_init)(const wchar_t* message){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxRangeStartW(message);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangeEnd_impl_init)(mttxRangeId_t id){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxRangeEnd(id);
}

MTTX_LINKONCE_DEFINE_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangePushEx_impl_init)(const mttxEventAttributes_t* eventAttrib){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxRangePushEx(eventAttrib);
}

MTTX_LINKONCE_DEFINE_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangePushA_impl_init)(const char* message){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxRangePushA(message);
}

MTTX_LINKONCE_DEFINE_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangePushW_impl_init)(const wchar_t* message){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxRangePushW(message);
}

MTTX_LINKONCE_DEFINE_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxRangePop_impl_init)(void){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxRangePop();
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameCategoryA_impl_init)(uint32_t category, const char* name){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxNameCategoryA(category, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameCategoryW_impl_init)(uint32_t category, const wchar_t* name){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxNameCategoryW(category, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameOsThreadA_impl_init)(uint32_t threadId, const char* name){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxNameOsThreadA(threadId, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameOsThreadW_impl_init)(uint32_t threadId, const wchar_t* name){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxNameOsThreadW(threadId, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainMarkEx_impl_init)(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxDomainMarkEx(domain, eventAttrib);
}

MTTX_LINKONCE_DEFINE_FUNCTION mttxRangeId_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRangeStartEx_impl_init)(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxDomainRangeStartEx(domain, eventAttrib);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRangeEnd_impl_init)(mttxDomainHandle_t domain, mttxRangeId_t id){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxDomainRangeEnd(domain, id);
}

MTTX_LINKONCE_DEFINE_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRangePushEx_impl_init)(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxDomainRangePushEx(domain, eventAttrib);
}

MTTX_LINKONCE_DEFINE_FUNCTION int MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRangePop_impl_init)(mttxDomainHandle_t domain){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxDomainRangePop(domain);
}

MTTX_LINKONCE_DEFINE_FUNCTION mttxResourceHandle_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainResourceCreate_impl_init)(mttxDomainHandle_t domain, mttxResourceAttributes_t* attribs){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxDomainResourceCreate(domain, attribs);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainResourceDestroy_impl_init)(mttxResourceHandle_t resource){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxDomainResourceDestroy(resource);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainNameCategoryA_impl_init)(mttxDomainHandle_t domain, uint32_t category, const char* name){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxDomainNameCategoryA(domain, category, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainNameCategoryW_impl_init)(mttxDomainHandle_t domain, uint32_t category, const wchar_t* name){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxDomainNameCategoryW(domain, category, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION mttxStringHandle_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRegisterStringA_impl_init)(mttxDomainHandle_t domain, const char* string){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxDomainRegisterStringA(domain, string);
}

MTTX_LINKONCE_DEFINE_FUNCTION mttxStringHandle_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainRegisterStringW_impl_init)(mttxDomainHandle_t domain, const wchar_t* string){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxDomainRegisterStringW(domain, string);
}

MTTX_LINKONCE_DEFINE_FUNCTION mttxDomainHandle_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainCreateA_impl_init)(const char* message){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxDomainCreateA(message);
}

MTTX_LINKONCE_DEFINE_FUNCTION mttxDomainHandle_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainCreateW_impl_init)(const wchar_t* message){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    return mttxDomainCreateW(message);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainDestroy_impl_init)(mttxDomainHandle_t domain){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxDomainDestroy(domain);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxInitialize_impl_init)(const void* reserved){
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    mttxInitialize(reserved);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuDeviceA_impl_init)(mttx_MUdevice device, const char* name){
    mttxNameMuDeviceA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuDeviceA_impl_fnptr;
    if (local)
        local(device, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuDeviceW_impl_init)(mttx_MUdevice device, const wchar_t* name){
    mttxNameMuDeviceW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuDeviceW_impl_fnptr;
    if (local)
        local(device, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuContextA_impl_init)(mttx_MUcontext context, const char* name){
    mttxNameMuContextA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuContextA_impl_fnptr;
    if (local)
        local(context, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuContextW_impl_init)(mttx_MUcontext context, const wchar_t* name){
    mttxNameMuContextW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuContextW_impl_fnptr;
    if (local)
        local(context, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuStreamA_impl_init)(mttx_MUstream stream, const char* name){
    mttxNameMuStreamA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuStreamA_impl_fnptr;
    if (local)
        local(stream, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuStreamW_impl_init)(mttx_MUstream stream, const wchar_t* name){
    mttxNameMuStreamW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuStreamW_impl_fnptr;
    if (local)
        local(stream, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuEventA_impl_init)(mttx_MUevent event, const char* name){
    mttxNameMuEventA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuEventA_impl_fnptr;
    if (local)
        local(event, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMuEventW_impl_init)(mttx_MUevent event, const wchar_t* name){
    mttxNameMuEventW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuEventW_impl_fnptr;
    if (local)
        local(event, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaDeviceA_impl_init)(int device, const char* name){
    mttxNameMusaDeviceA_impl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaDeviceA_impl_fnptr;
    if (local)
        local(device, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaDeviceW_impl_init)(int device, const wchar_t* name){
    mttxNameMusaDeviceW_impl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaDeviceW_impl_fnptr;
    if (local)
        local(device, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaStreamA_impl_init)(mttx_musaStream_t stream, const char* name){
    mttxNameMusaStreamA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaStreamA_impl_fnptr;
    if (local)
        local(stream, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaStreamW_impl_init)(mttx_musaStream_t stream, const wchar_t* name){
    mttxNameMusaStreamW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaStreamW_impl_fnptr;
    if (local)
        local(stream, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaEventA_impl_init)(mttx_musaEvent_t event, const char* name){
    mttxNameMusaEventA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaEventA_impl_fnptr;
    if (local)
        local(event, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameMusaEventW_impl_init)(mttx_musaEvent_t event, const wchar_t* name){
    mttxNameMusaEventW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaEventW_impl_fnptr;
    if (local)
        local(event, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClDeviceA_impl_init)(mttx_cl_device_id device, const char* name){
    mttxNameClDeviceA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClDeviceA_impl_fnptr;
    if (local)
        local(device, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClDeviceW_impl_init)(mttx_cl_device_id device, const wchar_t* name){
    mttxNameClDeviceW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClDeviceW_impl_fnptr;
    if (local)
        local(device, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClContextA_impl_init)(mttx_cl_context context, const char* name){
    mttxNameClContextA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClContextA_impl_fnptr;
    if (local)
        local(context, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClContextW_impl_init)(mttx_cl_context context, const wchar_t* name){
    mttxNameClContextW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClContextW_impl_fnptr;
    if (local)
        local(context, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClCommandQueueA_impl_init)(mttx_cl_command_queue command_queue, const char* name){
    mttxNameClCommandQueueA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClCommandQueueA_impl_fnptr;
    if (local)
        local(command_queue, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClCommandQueueW_impl_init)(mttx_cl_command_queue command_queue, const wchar_t* name){
    mttxNameClCommandQueueW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClCommandQueueW_impl_fnptr;
    if (local)
        local(command_queue, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClMemObjectA_impl_init)(mttx_cl_mem memobj, const char* name){
    mttxNameClMemObjectA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClMemObjectA_impl_fnptr;
    if (local)
        local(memobj, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClMemObjectW_impl_init)(mttx_cl_mem memobj, const wchar_t* name){
    mttxNameClMemObjectW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClMemObjectW_impl_fnptr;
    if (local)
        local(memobj, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClSamplerA_impl_init)(mttx_cl_sampler sampler, const char* name){
    mttxNameClSamplerA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClSamplerA_impl_fnptr;
    if (local)
        local(sampler, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClSamplerW_impl_init)(mttx_cl_sampler sampler, const wchar_t* name){
    mttxNameClSamplerW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClSamplerW_impl_fnptr;
    if (local)
        local(sampler, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClProgramA_impl_init)(mttx_cl_program program, const char* name){
    mttxNameClProgramA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClProgramA_impl_fnptr;
    if (local)
        local(program, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClProgramW_impl_init)(mttx_cl_program program, const wchar_t* name){
    mttxNameClProgramW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClProgramW_impl_fnptr;
    if (local)
        local(program, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClEventA_impl_init)(mttx_cl_event evnt, const char* name){
    mttxNameClEventA_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClEventA_impl_fnptr;
    if (local)
        local(evnt, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxNameClEventW_impl_init)(mttx_cl_event evnt, const wchar_t* name){
    mttxNameClEventW_fakeimpl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClEventW_impl_fnptr;
    if (local)
        local(evnt, name);
}

MTTX_LINKONCE_DEFINE_FUNCTION mttxSyncUser_t MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserCreate_impl_init)(mttxDomainHandle_t domain, const mttxSyncUserAttributes_t* attribs){
    mttxDomainSyncUserCreate_impl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserCreate_impl_fnptr;
    if (local) {
        return local(domain, attribs);
    }
    return (mttxSyncUser_t)0;
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserDestroy_impl_init)(mttxSyncUser_t handle){
    mttxDomainSyncUserDestroy_impl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserDestroy_impl_fnptr;
    if (local)
        local(handle);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireStart_impl_init)(mttxSyncUser_t handle){
    mttxDomainSyncUserAcquireStart_impl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireStart_impl_fnptr;
    if (local)
        local(handle);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireFailed_impl_init)(mttxSyncUser_t handle){
    mttxDomainSyncUserAcquireFailed_impl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireFailed_impl_fnptr;
    if (local)
        local(handle);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireSuccess_impl_init)(mttxSyncUser_t handle){
    mttxDomainSyncUserAcquireSuccess_impl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireSuccess_impl_fnptr;
    if (local)
        local(handle);
}

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_API MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserReleasing_impl_init)(mttxSyncUser_t handle){
    mttxDomainSyncUserReleasing_impl_fntype local;
    MTTX_VERSIONED_IDENTIFIER(mttxInitOnce)();
    local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserReleasing_impl_fnptr;
    if (local)
        local(handle);
}

MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_VERSIONED_IDENTIFIER(mttxSetInitFunctionsToNoops)(int forceAllToNoops);
MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_VERSIONED_IDENTIFIER(mttxSetInitFunctionsToNoops)(int forceAllToNoops)
{
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkEx_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxMarkEx_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkEx_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxMarkA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxMarkW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartEx_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxRangeStartEx_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartEx_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxRangeStartA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxRangeStartW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeEnd_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxRangeEnd_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeEnd_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushEx_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxRangePushEx_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushEx_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxRangePushA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxRangePushW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePop_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxRangePop_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePop_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameCategoryA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameCategoryA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameCategoryA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameCategoryW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameCategoryW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameCategoryW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameOsThreadA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameOsThreadA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameOsThreadA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameOsThreadW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameOsThreadW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameOsThreadW_impl_fnptr = NULL;

    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuDeviceA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMuDeviceA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuDeviceA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuDeviceW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMuDeviceW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuDeviceW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuContextA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMuContextA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuContextA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuContextW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMuContextW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuContextW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuStreamA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMuStreamA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuStreamA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuStreamW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMuStreamW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuStreamW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuEventA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMuEventA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuEventA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuEventW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMuEventW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuEventW_impl_fnptr = NULL;

    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClDeviceA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClDeviceA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClDeviceA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClDeviceW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClDeviceW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClDeviceW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClContextA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClContextA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClContextA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClContextW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClContextW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClContextW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClCommandQueueA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClCommandQueueA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClCommandQueueA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClCommandQueueW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClCommandQueueW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClCommandQueueW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClMemObjectA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClMemObjectA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClMemObjectA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClMemObjectW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClMemObjectW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClMemObjectW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClSamplerA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClSamplerA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClSamplerA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClSamplerW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClSamplerW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClSamplerW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClProgramA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClProgramA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClProgramA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClProgramW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClProgramW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClProgramW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClEventA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClEventA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClEventA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClEventW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameClEventW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClEventW_impl_fnptr = NULL;

    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaDeviceA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMusaDeviceA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaDeviceA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaDeviceW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMusaDeviceW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaDeviceW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaStreamA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMusaStreamA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaStreamA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaStreamW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMusaStreamW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaStreamW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaEventA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMusaEventA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaEventA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaEventW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxNameMusaEventW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaEventW_impl_fnptr = NULL;

    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainMarkEx_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainMarkEx_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainMarkEx_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangeStartEx_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainRangeStartEx_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangeStartEx_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangeEnd_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainRangeEnd_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangeEnd_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangePushEx_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainRangePushEx_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangePushEx_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangePop_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainRangePop_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangePop_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainResourceCreate_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainResourceCreate_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainResourceCreate_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainResourceDestroy_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainResourceDestroy_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainResourceDestroy_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainNameCategoryA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainNameCategoryA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainNameCategoryA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainNameCategoryW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainNameCategoryW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainNameCategoryW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRegisterStringA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainRegisterStringA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRegisterStringA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRegisterStringW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainRegisterStringW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRegisterStringW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainCreateA_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainCreateA_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainCreateA_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainCreateW_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainCreateW_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainCreateW_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainDestroy_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainDestroy_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainDestroy_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxInitialize_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxInitialize_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxInitialize_impl_fnptr = NULL;

    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserCreate_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserCreate_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserCreate_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserDestroy_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserDestroy_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserDestroy_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireStart_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireStart_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireStart_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireFailed_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireFailed_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireFailed_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireSuccess_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserAcquireSuccess_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireSuccess_impl_fnptr = NULL;
    if (MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserReleasing_impl_fnptr == MTTX_VERSIONED_IDENTIFIER(mttxDomainSyncUserReleasing_impl_init) || forceAllToNoops)
        MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserReleasing_impl_fnptr = NULL;
}
