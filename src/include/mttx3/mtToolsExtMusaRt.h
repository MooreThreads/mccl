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
#include "driver_types.h"

#ifndef NVTOOLSEXT_MUSART_V3
#define NVTOOLSEXT_MUSART_V3

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/* ========================================================================= */
/** \name Functions for MUSA Resource Naming
*/
/** \addtogroup RESOURCE_NAMING
 * \section RESOURCE_NAMING_MUSART MUSA Runtime Resource Naming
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
#define MTTX_RESOURCE_CLASS_MUSART 5
/** \endcond */

/*  ------------------------------------------------------------------------- */
/** \brief Resource types for MUSART
*/
typedef enum mttxResourceMUSARTType_t
{
    MTTX_RESOURCE_TYPE_MUSART_DEVICE = MTTX_RESOURCE_MAKE_TYPE(MUSART, 0), /* int device */
    MTTX_RESOURCE_TYPE_MUSART_STREAM = MTTX_RESOURCE_MAKE_TYPE(MUSART, 1), /* musaStream_t */
    MTTX_RESOURCE_TYPE_MUSART_EVENT = MTTX_RESOURCE_MAKE_TYPE(MUSART, 2), /* musaEvent_t */
} mttxResourceMUSARTType_t;


/* ------------------------------------------------------------------------- */
/** \brief Annotates a MUSA device.
 *
 * Allows the user to associate a MUSA device with a user-provided name.
 *
 * \param device - The id of the MUSA device to name.
 * \param name   - The name of the MUSA device.
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameMusaDeviceA(int device, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameMusaDeviceW(int device, const wchar_t* name);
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
MTTX_DECLSPEC void MTTX_API mttxNameMusaStreamA(musaStream_t stream, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameMusaStreamW(musaStream_t stream, const wchar_t* name);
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
MTTX_DECLSPEC void MTTX_API mttxNameMusaEventA(musaEvent_t event, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameMusaEventW(musaEvent_t event, const wchar_t* name);
/** @} */

/** @} */ /* END RESOURCE_NAMING */

/* ========================================================================= */
#ifdef UNICODE
  #define mttxNameMusaDevice mttxNameMusaDeviceW
  #define mttxNameMusaStream mttxNameMusaStreamW
  #define mttxNameMusaEvent  mttxNameMusaEventW
#else
  #define mttxNameMusaDevice mttxNameMusaDeviceA
  #define mttxNameMusaStream mttxNameMusaStreamA
  #define mttxNameMusaEvent  mttxNameMusaEventA
#endif

#ifdef __cplusplus
}
#endif /* __cplusplus */

#ifndef MTTX_NO_IMPL
#define MTTX_IMPL_GUARD_MUSART /* Ensure other headers cannot be included directly */
#include "mttxDetail/mttxImplMusaRt_v3.h"
#undef MTTX_IMPL_GUARD_MUSART
#endif /*MTTX_NO_IMPL*/

#endif /* NVTOOLSEXT_MUSART_V3 */
