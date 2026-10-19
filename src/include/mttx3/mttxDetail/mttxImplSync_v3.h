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

#ifndef MTTX_IMPL_GUARD_SYNC
#error Never include this file directly -- it is automatically included by mtToolsExtMusa.h (except when MTTX_NO_IMPL is defined).
#endif


#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

typedef mttxSyncUser_t (MTTX_API * mttxDomainSyncUserCreate_impl_fntype)(mttxDomainHandle_t domain, const mttxSyncUserAttributes_t* attribs);
typedef void (MTTX_API * mttxDomainSyncUserDestroy_impl_fntype)(mttxSyncUser_t handle);
typedef void (MTTX_API * mttxDomainSyncUserAcquireStart_impl_fntype)(mttxSyncUser_t handle);
typedef void (MTTX_API * mttxDomainSyncUserAcquireFailed_impl_fntype)(mttxSyncUser_t handle);
typedef void (MTTX_API * mttxDomainSyncUserAcquireSuccess_impl_fntype)(mttxSyncUser_t handle);
typedef void (MTTX_API * mttxDomainSyncUserReleasing_impl_fntype)(mttxSyncUser_t handle);

MTTX_DECLSPEC mttxSyncUser_t MTTX_API mttxDomainSyncUserCreate(mttxDomainHandle_t domain, const mttxSyncUserAttributes_t* attribs)
{
#ifndef MTTX_DISABLE
    mttxDomainSyncUserCreate_impl_fntype local = (mttxDomainSyncUserCreate_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserCreate_impl_fnptr;
    if(local!=0)
        return (*local)(domain, attribs);
    else
#endif  /*MTTX_DISABLE*/
        return (mttxSyncUser_t)0;
}

MTTX_DECLSPEC void MTTX_API mttxDomainSyncUserDestroy(mttxSyncUser_t handle)
{
#ifndef MTTX_DISABLE
    mttxDomainSyncUserDestroy_impl_fntype local = (mttxDomainSyncUserDestroy_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserDestroy_impl_fnptr;
    if(local!=0)
        (*local)(handle);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxDomainSyncUserAcquireStart(mttxSyncUser_t handle)
{
#ifndef MTTX_DISABLE
    mttxDomainSyncUserAcquireStart_impl_fntype local = (mttxDomainSyncUserAcquireStart_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireStart_impl_fnptr;
    if(local!=0)
        (*local)(handle);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxDomainSyncUserAcquireFailed(mttxSyncUser_t handle)
{
#ifndef MTTX_DISABLE
    mttxDomainSyncUserAcquireFailed_impl_fntype local = (mttxDomainSyncUserAcquireFailed_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireFailed_impl_fnptr;
    if(local!=0)
        (*local)(handle);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxDomainSyncUserAcquireSuccess(mttxSyncUser_t handle)
{
#ifndef MTTX_DISABLE
    mttxDomainSyncUserAcquireSuccess_impl_fntype local = (mttxDomainSyncUserAcquireSuccess_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserAcquireSuccess_impl_fnptr;
    if(local!=0)
        (*local)(handle);
#endif /*MTTX_DISABLE*/
}

MTTX_DECLSPEC void MTTX_API mttxDomainSyncUserReleasing(mttxSyncUser_t handle)
{
#ifndef MTTX_DISABLE
    mttxDomainSyncUserReleasing_impl_fntype local = (mttxDomainSyncUserReleasing_impl_fntype)MTTX_VERSIONED_IDENTIFIER(mttxGlobals).mttxDomainSyncUserReleasing_impl_fnptr;
    if(local!=0)
        (*local)(handle);
#endif /*MTTX_DISABLE*/
}

#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */
