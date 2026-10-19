/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2023-2024  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

#ifndef MTTX_EXT_IMPL_COUNTERS_GUARD
#error Never include this file directly -- it is automatically included by mtToolsExtCounters.h (except when MTTX_NO_IMPL is defined).
#endif

#define MTTX_EXT_IMPL_GUARD
#include "mttxExtImpl.h"
#undef MTTX_EXT_IMPL_GUARD

#ifndef MTTX_EXT_IMPL_COUNTERS_V1
#define MTTX_EXT_IMPL_COUNTERS_V1

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/* Macros to create versioned symbols. */
#define MTTX_EXT_COUNTERS_VERSIONED_IDENTIFIER_L3(NAME, VERSION, COMPATID) \
    NAME##_v##VERSION##_bpl##COMPATID
#define MTTX_EXT_COUNTERS_VERSIONED_IDENTIFIER_L2(NAME, VERSION, COMPATID) \
    MTTX_EXT_COUNTERS_VERSIONED_IDENTIFIER_L3(NAME, VERSION, COMPATID)
#define MTTX_EXT_COUNTERS_VERSIONED_ID(NAME) \
    MTTX_EXT_COUNTERS_VERSIONED_IDENTIFIER_L2(NAME, MTTX_VERSION, MTTX_EXT_COUNTERS_COMPATID)

#ifdef MTTX_DISABLE

#include "mttxExtHelperMacros.h"

#define MTTX_EXT_COUNTERS_IMPL_FN_V1(ret_val, fn_name, signature, arg_names) \
ret_val fn_name signature { \
    MTTX_EXT_HELPER_UNUSED_ARGS arg_names \
    return ((ret_val)(intptr_t)-1); \
}

#else /* MTTX_DISABLE */

/*
 * Function slots for the counters extension. First entry is the module state,
 * initialized to `0` (`MTTX_EXTENSION_FRESH`).
 */
#define MTTX_EXT_COUNTERS_SLOT_COUNT 63
MTTX_LINKONCE_DEFINE_GLOBAL intptr_t
MTTX_EXT_COUNTERS_VERSIONED_ID(mttxExtCountersSlots)[MTTX_EXT_COUNTERS_SLOT_COUNT + 1]
    = {0};

/* Avoid warnings about missing prototype. */
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_EXT_COUNTERS_VERSIONED_ID(mttxExtCountersInitOnce)(void);
MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_EXT_COUNTERS_VERSIONED_ID(mttxExtCountersInitOnce)()
{
    intptr_t* fnSlots = MTTX_EXT_COUNTERS_VERSIONED_ID(mttxExtCountersSlots) + 1;
    mttxExtModuleSegment_t segment = {
        0, /* unused (only one segment) */
        MTTX_EXT_COUNTERS_SLOT_COUNT,
        fnSlots
    };

    mttxExtModuleInfo_t module = {
        MTTX_VERSION, sizeof(mttxExtModuleInfo_t),
        MTTX_EXT_COUNTERS_MODULEID, MTTX_EXT_COUNTERS_COMPATID,
        1, &segment, /* number of segments, segments */
        NULL, /* no export function needed */
        /* bake type sizes and alignment information into program binary */
        NULL
    };

    MTTX_INFO( "%s\n", __FUNCTION__  );

    MTTX_VERSIONED_IDENTIFIER(mttxExtInitOnce)(&module,
        MTTX_EXT_COUNTERS_VERSIONED_ID(mttxExtCountersSlots));
}

#define MTTX_EXT_COUNTERS_IMPL_FN_V1(ret_type, fn_name, signature, arg_names) \
typedef ret_type (*fn_name##_impl_fntype)signature; \
    MTTX_DECLSPEC ret_type MTTX_API fn_name signature { \
    intptr_t slot = MTTX_EXT_COUNTERS_VERSIONED_ID(mttxExtCountersSlots)[MTTX3EXT_CBID_##fn_name + 1]; \
    if (slot != MTTX_EXTENSION_DISABLED) { \
        if (slot != MTTX_EXTENSION_FRESH) { \
            return (*(fn_name##_impl_fntype)slot) arg_names; \
        } else { \
            MTTX_EXT_COUNTERS_VERSIONED_ID(mttxExtCountersInitOnce)(); \
            /* Re-read function slot after extension initialization. */ \
            slot = MTTX_EXT_COUNTERS_VERSIONED_ID(mttxExtCountersSlots)[MTTX3EXT_CBID_##fn_name + 1]; \
            if (slot != MTTX_EXTENSION_DISABLED && slot != MTTX_EXTENSION_FRESH) { \
                return (*(fn_name##_impl_fntype)slot) arg_names; \
            } \
        } \
    } \
    MTTX_EXT_FN_RETURN_INVALID(ret_type) \
}

#endif /*MTTX_DISABLE*/

/* Non-void functions. */
#define MTTX_EXT_FN_RETURN_INVALID(rtype) return ((rtype)(intptr_t)-1);

MTTX_EXT_COUNTERS_IMPL_FN_V1(mttxCountersHandle_t, mttxCountersRegister,
    (mttxDomainHandle_t domain, const mttxCountersAttr_t* attr),
    (domain, attr))

#undef MTTX_EXT_FN_RETURN_INVALID
/* END: Non-void functions. */

/* void functions. */
#define MTTX_EXT_FN_RETURN_INVALID(rtype)
#define return

MTTX_EXT_COUNTERS_IMPL_FN_V1(void, mttxCountersSampleInt64,
    (mttxDomainHandle_t domain, mttxCountersHandle_t hCounter, int64_t value),
    (domain, hCounter, value))

MTTX_EXT_COUNTERS_IMPL_FN_V1(void, mttxCountersSampleFloat64,
    (mttxDomainHandle_t domain, mttxCountersHandle_t hCounter, double value),
    (domain, hCounter, value))

MTTX_EXT_COUNTERS_IMPL_FN_V1(void, mttxCountersSample,
    (mttxDomainHandle_t domain, mttxCountersHandle_t hCounter, void* values, size_t size),
    (domain, hCounter, values, size))

MTTX_EXT_COUNTERS_IMPL_FN_V1(void, mttxCountersSampleNoValue,
    (mttxDomainHandle_t domain, mttxCountersHandle_t hCounter, uint8_t reason),
    (domain, hCounter, reason))

MTTX_EXT_COUNTERS_IMPL_FN_V1(void, mttxCountersSubmitBatch,
    (mttxDomainHandle_t domain, mttxCountersHandle_t hCounters,
    const void* counters, size_t size), (domain, hCounters, counters, size))

MTTX_EXT_COUNTERS_IMPL_FN_V1(void, mttxCountersSubmitBatchEx,
    (mttxDomainHandle_t domain, const mttxCountersBatch_t* countersBatch),
    (domain, countersBatch))

#undef return
#undef MTTX_EXT_FN_RETURN_INVALID
/* END: void functions. */

/* Keep MTTX_EXT_COUNTERS_IMPL_FN_V1 defined for a future version of this extension. */

#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */

#endif /* MTTX_EXT_IMPL_COUNTERS_V1 */
