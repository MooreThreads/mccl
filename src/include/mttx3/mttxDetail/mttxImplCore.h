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

MTTX_DECLSPEC void MTTX_API mttxMarkEx(const mttxEventAttributes_t* eventAttrib)
{
#ifndef MTTX_DISABLE
    mttxMarkEx_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkEx_impl_fnptr;
    if(local!=0)
        (*local)(eventAttrib);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxMarkA(const char* message)
{
#ifndef MTTX_DISABLE
    mttxMarkA_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkA_impl_fnptr;
    if(local!=0)
        (*local)(message);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxMarkW(const wchar_t* message)
{
#ifndef MTTX_DISABLE
    mttxMarkW_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxMarkW_impl_fnptr;
    if(local!=0)
        (*local)(message);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC mttxRangeId_t MTTX_API mttxRangeStartEx(const mttxEventAttributes_t* eventAttrib)
{
#ifndef MTTX_DISABLE
    mttxRangeStartEx_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartEx_impl_fnptr;
    if(local!=0)
        return (*local)(eventAttrib);
    else
#endif  /*MTTX_DISABLE*/
        return (mttxRangeId_t)0;
}

MTTX_DECLSPEC mttxRangeId_t MTTX_API mttxRangeStartA(const char* message)
{
#ifndef MTTX_DISABLE
    mttxRangeStartA_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartA_impl_fnptr;
    if(local!=0)
        return (*local)(message);
    else
#endif  /*MTTX_DISABLE*/
        return (mttxRangeId_t)0;
}

MTTX_DECLSPEC mttxRangeId_t MTTX_API mttxRangeStartW(const wchar_t* message)
{
#ifndef MTTX_DISABLE
    mttxRangeStartW_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeStartW_impl_fnptr;
    if(local!=0)
        return (*local)(message);
    else
#endif  /*MTTX_DISABLE*/
        return (mttxRangeId_t)0;
}

MTTX_DECLSPEC void MTTX_API mttxRangeEnd(mttxRangeId_t id)
{
#ifndef MTTX_DISABLE
    mttxRangeEnd_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangeEnd_impl_fnptr;
    if(local!=0)
        (*local)(id);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC int MTTX_API mttxRangePushEx(const mttxEventAttributes_t* eventAttrib)
{
#ifndef MTTX_DISABLE
    mttxRangePushEx_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushEx_impl_fnptr;
    if(local!=0)
        return (*local)(eventAttrib);
    else
#endif  /*MTTX_DISABLE*/
        return (int)MTTX_NO_PUSH_POP_TRACKING;
}

MTTX_DECLSPEC int MTTX_API mttxRangePushA(const char* message)
{
#ifndef MTTX_DISABLE
    mttxRangePushA_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushA_impl_fnptr;
    if(local!=0)
        return (*local)(message);
    else
#endif  /*MTTX_DISABLE*/
        return (int)MTTX_NO_PUSH_POP_TRACKING;
}

MTTX_DECLSPEC int MTTX_API mttxRangePushW(const wchar_t* message)
{
#ifndef MTTX_DISABLE
    mttxRangePushW_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePushW_impl_fnptr;
    if(local!=0)
        return (*local)(message);
    else
#endif  /*MTTX_DISABLE*/
        return (int)MTTX_NO_PUSH_POP_TRACKING;
}

MTTX_DECLSPEC int MTTX_API mttxRangePop(void)
{
#ifndef MTTX_DISABLE
    mttxRangePop_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxRangePop_impl_fnptr;
    if(local!=0)
        return (*local)();
    else
#endif  /*MTTX_DISABLE*/
        return (int)MTTX_NO_PUSH_POP_TRACKING;
}

MTTX_DECLSPEC void MTTX_API mttxNameCategoryA(uint32_t category, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameCategoryA_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameCategoryA_impl_fnptr;
    if(local!=0)
        (*local)(category, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameCategoryW(uint32_t category, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameCategoryW_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameCategoryW_impl_fnptr;
    if(local!=0)
        (*local)(category, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameOsThreadA(uint32_t threadId, const char* name)
{
#ifndef MTTX_DISABLE
    mttxNameOsThreadA_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameOsThreadA_impl_fnptr;
    if(local!=0)
        (*local)(threadId, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxNameOsThreadW(uint32_t threadId, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxNameOsThreadW_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxNameOsThreadW_impl_fnptr;
    if(local!=0)
        (*local)(threadId, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxDomainMarkEx(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib)
{
#ifndef MTTX_DISABLE
    mttxDomainMarkEx_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainMarkEx_impl_fnptr;
    if(local!=0)
        (*local)(domain, eventAttrib);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC mttxRangeId_t MTTX_API mttxDomainRangeStartEx(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib)
{
#ifndef MTTX_DISABLE
    mttxDomainRangeStartEx_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangeStartEx_impl_fnptr;
    if(local!=0)
        return (*local)(domain, eventAttrib);
    else
#endif  /*MTTX_DISABLE*/
        return (mttxRangeId_t)0;
}

MTTX_DECLSPEC void MTTX_API mttxDomainRangeEnd(mttxDomainHandle_t domain, mttxRangeId_t id)
{
#ifndef MTTX_DISABLE
    mttxDomainRangeEnd_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangeEnd_impl_fnptr;
    if(local!=0)
        (*local)(domain, id);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC int MTTX_API mttxDomainRangePushEx(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib)
{
#ifndef MTTX_DISABLE
    mttxDomainRangePushEx_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangePushEx_impl_fnptr;
    if(local!=0)
        return (*local)(domain, eventAttrib);
    else
#endif  /*MTTX_DISABLE*/
        return (int)MTTX_NO_PUSH_POP_TRACKING;
}

MTTX_DECLSPEC int MTTX_API mttxDomainRangePop(mttxDomainHandle_t domain)
{
#ifndef MTTX_DISABLE
    mttxDomainRangePop_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRangePop_impl_fnptr;
    if(local!=0)
        return (*local)(domain);
    else
#endif  /*MTTX_DISABLE*/
        return (int)MTTX_NO_PUSH_POP_TRACKING;
}

MTTX_DECLSPEC mttxResourceHandle_t MTTX_API mttxDomainResourceCreate(mttxDomainHandle_t domain, mttxResourceAttributes_t* attribs)
{
#ifndef MTTX_DISABLE
    mttxDomainResourceCreate_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainResourceCreate_impl_fnptr;
    if(local!=0)
        return (*local)(domain, attribs);
    else
#endif  /*MTTX_DISABLE*/
        return (mttxResourceHandle_t)0;
}

MTTX_DECLSPEC void MTTX_API mttxDomainResourceDestroy(mttxResourceHandle_t resource)
{
#ifndef MTTX_DISABLE
    mttxDomainResourceDestroy_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainResourceDestroy_impl_fnptr;
    if(local!=0)
        (*local)(resource);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxDomainNameCategoryA(mttxDomainHandle_t domain, uint32_t category, const char* name)
{
#ifndef MTTX_DISABLE
    mttxDomainNameCategoryA_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainNameCategoryA_impl_fnptr;
    if(local!=0)
        (*local)(domain, category, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxDomainNameCategoryW(mttxDomainHandle_t domain, uint32_t category, const wchar_t* name)
{
#ifndef MTTX_DISABLE
    mttxDomainNameCategoryW_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainNameCategoryW_impl_fnptr;
    if(local!=0)
        (*local)(domain, category, name);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC mttxStringHandle_t MTTX_API mttxDomainRegisterStringA(mttxDomainHandle_t domain, const char* string)
{
#ifndef MTTX_DISABLE
    mttxDomainRegisterStringA_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRegisterStringA_impl_fnptr;
    if(local!=0)
        return (*local)(domain, string);
    else
#endif  /*MTTX_DISABLE*/
        return (mttxStringHandle_t)0;
}

MTTX_DECLSPEC mttxStringHandle_t MTTX_API mttxDomainRegisterStringW(mttxDomainHandle_t domain, const wchar_t* string)
{
#ifndef MTTX_DISABLE
    mttxDomainRegisterStringW_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainRegisterStringW_impl_fnptr;
    if(local!=0)
        return (*local)(domain, string);
    else
#endif  /*MTTX_DISABLE*/
        return (mttxStringHandle_t)0;
}

MTTX_DECLSPEC mttxDomainHandle_t MTTX_API mttxDomainCreateA(const char* message)
{
#ifndef MTTX_DISABLE
    mttxDomainCreateA_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainCreateA_impl_fnptr;
    if(local!=0)
        return (*local)(message);
    else
#endif  /*MTTX_DISABLE*/
        return (mttxDomainHandle_t)0;
}

MTTX_DECLSPEC mttxDomainHandle_t MTTX_API mttxDomainCreateW(const wchar_t* message)
{
#ifndef MTTX_DISABLE
    mttxDomainCreateW_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainCreateW_impl_fnptr;
    if(local!=0)
        return (*local)(message);
    else
#endif  /*MTTX_DISABLE*/
        return (mttxDomainHandle_t)0;
}

MTTX_DECLSPEC void MTTX_API mttxDomainDestroy(mttxDomainHandle_t domain)
{
#ifndef MTTX_DISABLE
    mttxDomainDestroy_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainDestroy_impl_fnptr;
    if(local!=0)
        (*local)(domain);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxInitialize(const void* reserved)
{
#ifndef MTTX_DISABLE
    mttxInitialize_impl_fntype local = MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxInitialize_impl_fnptr;
    if(local!=0)
        (*local)(reserved);
#endif /*MTTX_DISABLE*/
}
