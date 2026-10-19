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

#ifndef MTTX_IMPL_GUARD_OPENCL
#error Never include this file directly -- it is automatically included by mtToolsExtMusa.h (except when MTTX_NO_IMPL is defined).
#endif


#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

typedef void (MTTX_API * mttxNameClDeviceA_impl_fntype)(cl_device_id device, const char* name);
typedef void (MTTX_API * mttxNameClDeviceW_impl_fntype)(cl_device_id device, const wchar_t* name);
typedef void (MTTX_API * mttxNameClContextA_impl_fntype)(cl_context context, const char* name);
typedef void (MTTX_API * mttxNameClContextW_impl_fntype)(cl_context context, const wchar_t* name);
typedef void (MTTX_API * mttxNameClCommandQueueA_impl_fntype)(cl_command_queue command_queue, const char* name);
typedef void (MTTX_API * mttxNameClCommandQueueW_impl_fntype)(cl_command_queue command_queue, const wchar_t* name);
typedef void (MTTX_API * mttxNameClMemObjectA_impl_fntype)(cl_mem memobj, const char* name);
typedef void (MTTX_API * mttxNameClMemObjectW_impl_fntype)(cl_mem memobj, const wchar_t* name);
typedef void (MTTX_API * mttxNameClSamplerA_impl_fntype)(cl_sampler sampler, const char* name);
typedef void (MTTX_API * mttxNameClSamplerW_impl_fntype)(cl_sampler sampler, const wchar_t* name);
typedef void (MTTX_API * mttxNameClProgramA_impl_fntype)(cl_program program, const char* name);
typedef void (MTTX_API * mttxNameClProgramW_impl_fntype)(cl_program program, const wchar_t* name);
typedef void (MTTX_API * mttxNameClEventA_impl_fntype)(cl_event evnt, const char* name);
typedef void (MTTX_API * mttxNameClEventW_impl_fntype)(cl_event evnt, const wchar_t* name);

MTTX_DECLSPEC void MTTX_API mttxNameClDeviceA(cl_device_id device, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameClDeviceA_impl_fntype local = (mttxNameClDeviceA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClDeviceA_impl_fnptr;
    if(local!=0)
        (*local)(device, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClDeviceW(cl_device_id device, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameClDeviceW_impl_fntype local = (mttxNameClDeviceW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClDeviceW_impl_fnptr;
    if(local!=0)
        (*local)(device, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClContextA(cl_context context, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameClContextA_impl_fntype local = (mttxNameClContextA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClContextA_impl_fnptr;
    if(local!=0)
        (*local)(context, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClContextW(cl_context context, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameClContextW_impl_fntype local = (mttxNameClContextW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClContextW_impl_fnptr;
    if(local!=0)
        (*local)(context, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClCommandQueueA(cl_command_queue command_queue, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameClCommandQueueA_impl_fntype local = (mttxNameClCommandQueueA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClCommandQueueA_impl_fnptr;
    if(local!=0)
        (*local)(command_queue, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClCommandQueueW(cl_command_queue command_queue, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameClCommandQueueW_impl_fntype local = (mttxNameClCommandQueueW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClCommandQueueW_impl_fnptr;
    if(local!=0)
        (*local)(command_queue, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClMemObjectA(cl_mem memobj, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameClMemObjectA_impl_fntype local = (mttxNameClMemObjectA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClMemObjectA_impl_fnptr;
    if(local!=0)
        (*local)(memobj, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClMemObjectW(cl_mem memobj, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameClMemObjectW_impl_fntype local = (mttxNameClMemObjectW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClMemObjectW_impl_fnptr;
    if(local!=0)
        (*local)(memobj, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClSamplerA(cl_sampler sampler, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameClSamplerA_impl_fntype local = (mttxNameClSamplerA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClSamplerA_impl_fnptr;
    if(local!=0)
        (*local)(sampler, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClSamplerW(cl_sampler sampler, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameClSamplerW_impl_fntype local = (mttxNameClSamplerW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClSamplerW_impl_fnptr;
    if(local!=0)
        (*local)(sampler, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClProgramA(cl_program program, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameClProgramA_impl_fntype local = (mttxNameClProgramA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClProgramA_impl_fnptr;
    if(local!=0)
        (*local)(program, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClProgramW(cl_program program, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameClProgramW_impl_fntype local = (mttxNameClProgramW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClProgramW_impl_fnptr;
    if(local!=0)
        (*local)(program, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClEventA(cl_event evnt, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameClEventA_impl_fntype local = (mttxNameClEventA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClEventA_impl_fnptr;
    if(local!=0)
        (*local)(evnt, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameClEventW(cl_event evnt, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameClEventW_impl_fntype local = (mttxNameClEventW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameClEventW_impl_fnptr;
    if(local!=0)
        (*local)(evnt, name);
#endif /*MTTX_DISABLE*/
}

#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */
