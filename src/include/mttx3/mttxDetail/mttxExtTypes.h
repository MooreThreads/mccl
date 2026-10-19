/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2021  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

/* This header defines types which are used by the internal implementation
*  of NVTX and callback subscribers.  API clients do not use these types,
*  so they are defined here instead of in nvToolsExt.h to clarify they are
*  not part of the NVTX client API. */

#ifndef MTTXEXTTYPES_H
#define MTTXEXTTYPES_H

#ifndef MTTX_EXT_TYPES_GUARD
#error Never include this file directly -- it is automatically included by mtToolsExt[EXTENSION].h.
#endif

typedef intptr_t (MTTX_API * NvtxExtGetExportFunction_t)(uint32_t exportFunctionId);

typedef struct mttxExtModuleSegment_t
{
    size_t segmentId;
    size_t slotCount;
    intptr_t* functionSlots;
} mttxExtModuleSegment_t;

typedef struct mttxExtModuleInfo_t
{
    uint16_t mttxVer;
    uint16_t structSize;
    uint16_t moduleId;
    uint16_t compatId;
    size_t segmentsCount;
    mttxExtModuleSegment_t* segments;
    NvtxExtGetExportFunction_t getExportFunction;
    const void* extInfo;
} mttxExtModuleInfo_t;

typedef int (MTTX_API * NvtxExtInitializeInjectionFunc_t)(mttxExtModuleInfo_t* moduleInfo);

#endif /* MTTXEXTTYPES_H */
