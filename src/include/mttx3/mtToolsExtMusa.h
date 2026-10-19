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

#include "mtToolsExt.h"

#include "musa.h"

#ifndef NVTOOLSEXT_MUSA_V3
#define NVTOOLSEXT_MUSA_V3

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/* ========================================================================= */
/** \name Functions for MUSA Resource Naming
*/
/** \addtogroup RESOURCE_NAMING
 * \section RESOURCE_NAMING_MUSA MUSA Resource Naming
 *
 * This section covers the API functions that allow to annotate MUSA resources
 * with user-provided names.
 *
 * @{
 */

/*  ------------------------------------------------------------------------- */
/* \cond SHOW_HIDDEN
* \brief Used to build a non-colliding value for resource types separated class
* \version \MTTX_VERSION_2
*/
#define MTTX_RESOURCE_CLASS_MUSA  4
/** \endcond */

/*  ------------------------------------------------------------------------- */
/** \brief Resource types for MUSA
*/
typedef enum mttxResourceMUSAType_t
{
    MTTX_RESOURCE_TYPE_MUSA_DEVICE = MTTX_RESOURCE_MAKE_TYPE(MUSA, 1), /* MUdevice */
    MTTX_RESOURCE_TYPE_MUSA_CONTEXT = MTTX_RESOURCE_MAKE_TYPE(MUSA, 2), /* MUcontext */
    MTTX_RESOURCE_TYPE_MUSA_STREAM = MTTX_RESOURCE_MAKE_TYPE(MUSA, 3), /* MUstream */
    MTTX_RESOURCE_TYPE_MUSA_EVENT = MTTX_RESOURCE_MAKE_TYPE(MUSA, 4), /* MUevent */
} mttxResourceMUSAType_t;


/* ------------------------------------------------------------------------- */
/** \brief Annotates a MUSA device.
 *
 * Allows the user to associate a MUSA device with a user-provided name.
 *
 * \param device - The handle of the MUSA device to name.
 * \param name   - The name of the MUSA device.
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameMuDeviceA(MUdevice device, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameMuDeviceW(MUdevice device, const wchar_t* name);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Annotates a MUSA context.
 *
 * Allows the user to associate a MUSA context with a user-provided name.
 *
 * \param context - The handle of the MUSA context to name.
 * \param name    - The name of the MUSA context.
 *
 * \par Example:
 * \code
 * MUresult status = muCtxCreate( &cuContext, 0, muDevice );
 * if ( MUSA_SUCCESS != status )
 *     goto Error;
 * mttxNameMuContext(cuContext, "CTX_NAME");
 * \endcode
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameMuContextA(MUcontext context, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameMuContextW(MUcontext context, const wchar_t* name);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Annotates a MUSA stream.
 *
 * Allows the user to associate a MUSA stream with a user-provided name.
 *
 * \param stream - The handle of the MUSA stream to name.
 * \param name   - The name of the MUSA stream.
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameMuStreamA(MUstream stream, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameMuStreamW(MUstream stream, const wchar_t* name);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Annotates a MUSA event.
 *
 * Allows the user to associate a MUSA event with a user-provided name.
 *
 * \param event - The handle of the MUSA event to name.
 * \param name  - The name of the MUSA event.
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameMuEventA(MUevent event, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameMuEventW(MUevent event, const wchar_t* name);
/** @} */

/** @} */ /* END RESOURCE_NAMING */

/* ========================================================================= */
#ifdef UNICODE
  #define mttxNameMuDevice   mttxNameMuDeviceW
  #define mttxNameMuContext  mttxNameMuContextW
  #define mttxNameMuStream   mttxNameMuStreamW
  #define mttxNameMuEvent    mttxNameMuEventW
#else
  #define mttxNameMuDevice   mttxNameMuDeviceA
  #define mttxNameMuContext  mttxNameMuContextA
  #define mttxNameMuStream   mttxNameMuStreamA
  #define mttxNameMuEvent    mttxNameMuEventA
#endif

#ifdef __cplusplus
}
#endif /* __cplusplus */

#ifndef MTTX_NO_IMPL
#define MTTX_IMPL_GUARD_MUSA /* Ensure other headers cannot be included directly */
#include "mttxDetail/mttxImplMusa_v3.h"
#undef MTTX_IMPL_GUARD_MUSA
#endif /*MTTX_NO_IMPL*/

#endif /* NVTOOLSEXT_MUSA_V3 */
