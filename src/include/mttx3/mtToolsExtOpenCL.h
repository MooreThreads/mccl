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

#include <CL/cl.h>

#ifndef NVTOOLSEXT_OPENCL_V3
#define NVTOOLSEXT_OPENCL_V3

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/* ========================================================================= */
/** \name Functions for OpenCL Resource Naming
 */
/** \addtogroup RESOURCE_NAMING
 * \section RESOURCE_NAMING_OPENCL OpenCL Resource Naming
 *
 * This section covers the API functions that allow to annotate OpenCL resources
 * with user-provided names.
 *
 * @{
 */

/*  ------------------------------------------------------------------------- */
/* \cond SHOW_HIDDEN
* \brief Used to build a non-colliding value for resource types separated class
* \version \MTTX_VERSION_2
*/
#define MTTX_RESOURCE_CLASS_OPENCL 6
/** \endcond */

/*  ------------------------------------------------------------------------- */
/** \brief Resource types for OpenCL
*/
typedef enum mttxResourceOpenCLType_t
{
    MTTX_RESOURCE_TYPE_OPENCL_DEVICE = MTTX_RESOURCE_MAKE_TYPE(OPENCL, 1),
    MTTX_RESOURCE_TYPE_OPENCL_CONTEXT = MTTX_RESOURCE_MAKE_TYPE(OPENCL, 2),
    MTTX_RESOURCE_TYPE_OPENCL_COMMANDQUEUE = MTTX_RESOURCE_MAKE_TYPE(OPENCL, 3),
    MTTX_RESOURCE_TYPE_OPENCL_MEMOBJECT = MTTX_RESOURCE_MAKE_TYPE(OPENCL, 4),
    MTTX_RESOURCE_TYPE_OPENCL_SAMPLER = MTTX_RESOURCE_MAKE_TYPE(OPENCL, 5),
    MTTX_RESOURCE_TYPE_OPENCL_PROGRAM = MTTX_RESOURCE_MAKE_TYPE(OPENCL, 6),
    MTTX_RESOURCE_TYPE_OPENCL_EVENT = MTTX_RESOURCE_MAKE_TYPE(OPENCL, 7),
} mttxResourceOpenCLType_t;


/* ------------------------------------------------------------------------- */
/** \brief Annotates an OpenCL device.
 *
 * Allows to associate an OpenCL device with a user-provided name.
 *
 * \param device - The handle of the OpenCL device to name.
 * \param name   - The name of the OpenCL device.
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameClDeviceA(cl_device_id device, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameClDeviceW(cl_device_id device, const wchar_t* name);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Annotates an OpenCL context.
 *
 * Allows to associate an OpenCL context with a user-provided name.
 *
 * \param context - The handle of the OpenCL context to name.
 * \param name    - The name of the OpenCL context.
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameClContextA(cl_context context, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameClContextW(cl_context context, const wchar_t* name);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Annotates an OpenCL command queue.
 *
 * Allows to associate an OpenCL command queue with a user-provided name.
 *
 * \param command_queue - The handle of the OpenCL command queue to name.
 * \param name          - The name of the OpenCL command queue.
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameClCommandQueueA(cl_command_queue command_queue, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameClCommandQueueW(cl_command_queue command_queue, const wchar_t* name);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Annotates an OpenCL memory object.
 *
 * Allows to associate an OpenCL memory object with a user-provided name.
 *
 * \param memobj - The handle of the OpenCL memory object to name.
 * \param name   - The name of the OpenCL memory object.
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameClMemObjectA(cl_mem memobj, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameClMemObjectW(cl_mem memobj, const wchar_t* name);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Annotates an OpenCL sampler.
 *
 * Allows to associate an OpenCL sampler with a user-provided name.
 *
 * \param sampler - The handle of the OpenCL sampler to name.
 * \param name    - The name of the OpenCL sampler.
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameClSamplerA(cl_sampler sampler, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameClSamplerW(cl_sampler sampler, const wchar_t* name);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Annotates an OpenCL program.
 *
 * Allows to associate an OpenCL program with a user-provided name.
 *
 * \param program - The handle of the OpenCL program to name.
 * \param name    - The name of the OpenCL program.
 *
 * \code
 * cpProgram = clCreateProgramWithSource(cxGPUContext, 1,
 *     (const char **) &cSourceCL, &program_length, &ciErrNum);
 * shrCheckErrorEX(ciErrNum, CL_SUCCESS, pCleanup);
 * mttxNameClProgram(cpProgram, L"PROGRAM_NAME");
 * \endcode
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameClProgramA(cl_program program, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameClProgramW(cl_program program, const wchar_t* name);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Annotates an OpenCL event.
 *
 * Allows to associate an OpenCL event with a user-provided name.
 *
 * \param evnt - The handle of the OpenCL event to name.
 * \param name - The name of the OpenCL event.
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameClEventA(cl_event evnt, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameClEventW(cl_event evnt, const wchar_t* name);
/** @} */

/** @} */ /* END RESOURCE_NAMING */

/* ========================================================================= */
#ifdef UNICODE
  #define mttxNameClDevice        mttxNameClDeviceW
  #define mttxNameClContext       mttxNameClContextW
  #define mttxNameClCommandQueue  mttxNameClCommandQueueW
  #define mttxNameClMemObject     mttxNameClMemObjectW
  #define mttxNameClSampler       mttxNameClSamplerW
  #define mttxNameClProgram       mttxNameClProgramW
  #define mttxNameClEvent         mttxNameClEventW
#else
  #define mttxNameClDevice        mttxNameClDeviceA
  #define mttxNameClContext       mttxNameClContextA
  #define mttxNameClCommandQueue  mttxNameClCommandQueueA
  #define mttxNameClMemObject     mttxNameClMemObjectA
  #define mttxNameClSampler       mttxNameClSamplerA
  #define mttxNameClProgram       mttxNameClProgramA
  #define mttxNameClEvent         mttxNameClEventA
#endif

#ifdef __cplusplus
}
#endif /* __cplusplus */

#ifndef MTTX_NO_IMPL
#define MTTX_IMPL_GUARD_OPENCL /* Ensure other headers cannot be included directly */
#include "mttxDetail/mttxImplOpenCL_v3.h"
#undef MTTX_IMPL_GUARD_OPENCL
#endif /*MTTX_NO_IMPL*/

#endif /* NVTOOLSEXT_OPENCL_V3 */
