/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2009-2020  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

#ifndef NVTOOLSEXTV3_MEM_MUSART_V1
#define NVTOOLSEXTV3_MEM_MUSART_V1

#include "mtToolsExtMem.h"

#include "musa.h"
#include "musa_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */


/** \brief The memory is from a MUSA runtime array.
 *
 * Relevant functions: musaMallocArray,  musaMalloc3DArray
 * Also musaArray_t from other types such as musaMipmappedArray_t
 *
 * MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE is not supported
 *
 * mttxMemHeapRegister receives a heapDesc of type musaArray_t because the description can be retrieved by tools through musaArrayGetInfo()
 * mttxMemRegionRegisterEx receives a regionDesc of type mttxMemMusaArrayRangeDesc_t
 */
#define MTTX_MEM_TYPE_MUSA_ARRAY 0x11

/** \brief structure to describe memory in a MUSA array object
 */
typedef struct mttxMemMusaArrayRangeDesc_v1
{
    uint16_t extCompatID; /* Set to MTTX_EXT_COMPATID_MEM */
    uint16_t structSize; /* Size of the structure. */
    uint32_t reserved0;
    musaArray_t  src;
    size_t offset[3];
    size_t extent[3];
} mttxMemMusaArrayRangeDesc_v1;
typedef mttxMemMusaArrayRangeDesc_v1 mttxMemMusaArrayRangeDesc_t;


/** \brief The memory is from a MUSA device array.
 *
 * Relevant functions: muArrayCreate,  muArray3DCreate
 * Also MUarray from other types such as MUmipmappedArray
 *
 * MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE is not supported
 *
 * mttxMemHeapRegister receives a heapDesc of type musaArray_t because the description can be retrieved by tools through musaArrayGetInfo()
 * mttxMemRegionRegisterEx receives a regionDesc of type mttxMemmuArrayRangeDesc_t
 */
#define MTTX_MEM_TYPE_MU_ARRAY 0x12

/** \brief structure to describe memory in a MUSA array object
 */
typedef struct mttxMemmuArrayRangeDesc_v1
{
    uint16_t extCompatID; /* Set to MTTX_EXT_COMPATID_MEM */
    uint16_t structSize; /* Size of the structure. */
    uint32_t reserved0;
    MUarray  src;
    size_t offset[3];
    size_t extent[3];
} mttxMemmuArrayRangeDesc_v1;
typedef mttxMemmuArrayRangeDesc_v1 mttxMemmuArrayRangeDesc_t;

/* Reserving 0x2-0xF for more common types */

#define MTTX_MEM_MUSA_PEER_ALL_DEVICES -1

/** \brief Get the permission object that represent the MUSA runtime device
 * or musa driver context
 *
 * This object will allow developers to adjust permissions applied to work executed
 * on the GPU.  It may be inherited or overridden by permissions object bound
 * with MTTX_MEM_PERMISSIONS_BIND_SCOPE_MUSA_STREAM, depending on the binding flags.
 *
 * Ex. change the peer to peer access permissions between devices in entirety
 * or punch through special holes
 *
 * By default, all memory is accessible that naturally would be to a MUSA kernel until
 * modified otherwise by mttxMemMusaSetPeerAccess or changing regions.
 *
 * This object should also represent the MUSA driver API level context.
*/
MTTX_DECLSPEC mttxMemPermissionsHandle_t MTTX_API mttxMemMusaGetProcessWidePermissions(
    mttxDomainHandle_t domain);

/** \brief Get the permission object that represent the MUSA runtime device
 * or musa driver context
 *
 * This object will allow developers to adjust permissions applied to work executed
 * on the GPU.  It may be inherited or overridden by permissions object bound
 * with MTTX_MEM_PERMISSIONS_BIND_SCOPE_MUSA_STREAM, depending on the binding flags.
 *
 * Ex. change the peer to peer access permissions between devices in entirety
 * or punch through special holes
 *
 * By default, all memory is accessible that naturally would be to a MUSA kernel until
 * modified otherwise by mttxMemMusaSetPeerAccess or changing regions.
 *
 * This object should also represent the MUSA driver API level context.
*/
MTTX_DECLSPEC mttxMemPermissionsHandle_t MTTX_API mttxMemMusaGetDeviceWidePermissions(
    mttxDomainHandle_t domain,
    int device);

/** \brief Change the default behavior for all memory mapped in from a particular device.
 *
 * While typically all memory defaults to readable and writable, users may desire to limit
 * access to reduced default permissions such as read-only and a per-device basis.
 *
 * Regions can used to further override smaller windows of memory.
 *
 * devicePeer can be MTTX_MEM_MUSA_PEER_ALL_DEVICES
 *
*/
MTTX_DECLSPEC void MTTX_API mttxMemMusaSetPeerAccess(
    mttxDomainHandle_t domain,
    mttxMemPermissionsHandle_t permissions,
    int devicePeer, /* device number such as from musaGetDevice() or MTTX_MEM_MUSA_PEER_ALL_DEVICES */
    uint32_t flags); /* MTTX_MEM_PERMISSIONS_REGION_FLAGS_* */

/** @} */ /*END defgroup*/

#ifdef __GNUC__
#pragma GCC visibility push(internal)
#endif

#ifndef MTTX_NO_IMPL
#define MTTX_EXT_IMPL_MEM_MUSART_GUARD /* Ensure other headers cannot be included directly */
#include "mttxDetail/mttxExtImplMemMusaRt_v1.h"
#undef MTTX_EXT_IMPL_MEM_MUSART_GUARD
#endif /*MTTX_NO_IMPL*/

#ifdef __GNUC__
#pragma GCC visibility pop
#endif


#ifdef __cplusplus
}
#endif /* __cplusplus */

#endif /* NVTOOLSEXTV3_MEM_MUSART_V1 */
