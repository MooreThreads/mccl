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

#ifndef MTTX_IMPL_GUARD_MUSART
#error Never include this file directly -- it is automatically included by mtToolsExtMusaRt.h (except when MTTX_NO_IMPL is defined).
#endif

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

typedef void (MTTX_API * mttxNameMusaDeviceA_impl_fntype)(int device, const char* name);
typedef void (MTTX_API * mttxNameMusaDeviceW_impl_fntype)(int device, const wchar_t* name);
typedef void (MTTX_API * mttxNameMusaStreamA_impl_fntype)(musaStream_t stream, const char* name);
typedef void (MTTX_API * mttxNameMusaStreamW_impl_fntype)(musaStream_t stream, const wchar_t* name);
typedef void (MTTX_API * mttxNameMusaEventA_impl_fntype)(musaEvent_t event, const char* name);
typedef void (MTTX_API * mttxNameMusaEventW_impl_fntype)(musaEvent_t event, const wchar_t* name);

MTTX_DECLSPEC void MTTX_API mttxNameMusaDeviceA(int device, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameMusaDeviceA_impl_fntype local = (mttxNameMusaDeviceA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaDeviceA_impl_fnptr;
    if(local!=0)
        (*local)(device, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMusaDeviceW(int device, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameMusaDeviceW_impl_fntype local = (mttxNameMusaDeviceW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaDeviceW_impl_fnptr;
    if(local!=0)
        (*local)(device, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMusaStreamA(musaStream_t stream, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameMusaStreamA_impl_fntype local = (mttxNameMusaStreamA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaStreamA_impl_fnptr;
    if(local!=0)
        (*local)(stream, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMusaStreamW(musaStream_t stream, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameMusaStreamW_impl_fntype local = (mttxNameMusaStreamW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaStreamW_impl_fnptr;
    if(local!=0)
        (*local)(stream, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMusaEventA(musaEvent_t event, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameMusaEventA_impl_fntype local = (mttxNameMusaEventA_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaEventA_impl_fnptr;
    if(local!=0)
        (*local)(event, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameMusaEventW(musaEvent_t event, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameMusaEventW_impl_fntype local = (mttxNameMusaEventW_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameMusaEventW_impl_fnptr;
    if(local!=0)
        (*local)(event, name);
#endif /*MTTX_DISABLE*/
}

#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */

