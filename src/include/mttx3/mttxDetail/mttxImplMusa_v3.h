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

#ifndef MTTX_IMPL_GUARD_MUSA
#error Never include this file directly -- it is automatically included by mtToolsExtMusa.h (except when MTTX_NO_IMPL is defined).
#endif


#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

typedef void (MTTX_API * mttxNameMuDeviceA_impl_fntype)(MUdevice device, const char* name);
typedef void (MTTX_API * mttxNameMuDeviceW_impl_fntype)(MUdevice device, const wchar_t* name);
typedef void (MTTX_API * mttxNameMuContextA_impl_fntype)(MUcontext context, const char* name);
typedef void (MTTX_API * mttxNameMuContextW_impl_fntype)(MUcontext context, const wchar_t* name);
typedef void (MTTX_API * mttxNameMuStreamA_impl_fntype)(MUstream stream, const char* name);
typedef void (MTTX_API * mttxNameMuStreamW_impl_fntype)(MUstream stream, const wchar_t* name);
typedef void (MTTX_API * mttxNameMuEventA_impl_fntype)(MUevent event, const char* name);
typedef void (MTTX_API * mttxNameMuEventW_impl_fntype)(MUevent event, const wchar_t* name);

MTTX_DECLSPEC void MTTX_API mttxNameMuDeviceA(MUdevice device, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameMuDeviceA_impl_fntype local = (mttxNameMuDeviceA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuDeviceA_impl_fnptr;
    if(local!=0)
        (*local)(device, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMuDeviceW(MUdevice device, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameMuDeviceW_impl_fntype local = (mttxNameMuDeviceW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuDeviceW_impl_fnptr;
    if(local!=0)
        (*local)(device, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMuContextA(MUcontext context, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameMuContextA_impl_fntype local = (mttxNameMuContextA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuContextA_impl_fnptr;
    if(local!=0)
        (*local)(context, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMuContextW(MUcontext context, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameMuContextW_impl_fntype local = (mttxNameMuContextW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuContextW_impl_fnptr;
    if(local!=0)
        (*local)(context, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMuStreamA(MUstream stream, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameMuStreamA_impl_fntype local = (mttxNameMuStreamA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuStreamA_impl_fnptr;
    if(local!=0)
        (*local)(stream, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMuStreamW(MUstream stream, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameMuStreamW_impl_fntype local = (mttxNameMuStreamW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuStreamW_impl_fnptr;
    if(local!=0)
        (*local)(stream, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMuEventA(MUevent event, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameMuEventA_impl_fntype local = (mttxNameMuEventA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuEventA_impl_fnptr;
    if(local!=0)
        (*local)(event, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMuEventW(MUevent event, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameMuEventW_impl_fntype local = (mttxNameMuEventW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMuEventW_impl_fnptr;
    if(local!=0)
        (*local)(event, name);
#endif /*MTTX_DISABLE*/
}

#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */

