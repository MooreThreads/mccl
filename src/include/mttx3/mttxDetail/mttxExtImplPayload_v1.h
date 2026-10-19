/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2021-2023  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

#ifndef MTTX_EXT_IMPL_PAYLOAD_GUARD
#error Never include this file directly -- it is automatically included by mtToolsExtPayload.h (except when MTTX_NO_IMPL is defined).
#endif

#define MTTX_EXT_IMPL_GUARD
#include "mttxExtImpl.h"
#undef MTTX_EXT_IMPL_GUARD

#ifndef MTTX_EXT_IMPL_PAYLOAD_V1
#define MTTX_EXT_IMPL_PAYLOAD_V1

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/* Macros to create versioned symbols. */
#define MTTX_EXT_PAYLOAD_VERSIONED_IDENTIFIER_L3(NAME, VERSION, COMPATID) \
    NAME##_v##VERSION##_bpl##COMPATID
#define MTTX_EXT_PAYLOAD_VERSIONED_IDENTIFIER_L2(NAME, VERSION, COMPATID) \
    MTTX_EXT_PAYLOAD_VERSIONED_IDENTIFIER_L3(NAME, VERSION, COMPATID)
#define MTTX_EXT_PAYLOAD_VERSIONED_ID(NAME) \
    MTTX_EXT_PAYLOAD_VERSIONED_IDENTIFIER_L2(NAME, MTTX_VERSION, MTTX_EXT_PAYLOAD_COMPATID)

#ifdef MTTX_DISABLE

#include "mttxExtHelperMacros.h"

#define MTTX_EXT_PAYLOAD_IMPL_FN_V1(ret_val, fn_name, signature, arg_names) \
ret_val fn_name signature { \
    MTTX_EXT_HELPER_UNUSED_ARGS arg_names \
    return ((ret_val)(intptr_t)-1); \
}

#else /* MTTX_DISABLE */

#include "mttxExtPayloadTypeInfo.h"

/*
 * Function slots for the payload extension. First entry is the module state,
 * initialized to `0` (`MTTX_EXTENSION_FRESH`).
 */
#define MTTX_EXT_PAYLOAD_SLOT_COUNT 63
MTTX_LINKONCE_DEFINE_GLOBAL intptr_t
MTTX_EXT_PAYLOAD_VERSIONED_ID(mttxExtPayloadSlots)[MTTX_EXT_PAYLOAD_SLOT_COUNT + 1]
    = {0};

/* Avoid warnings about missing prototype. */
MTTX_LINKONCE_FWDDECL_FUNCTION void MTTX_EXT_PAYLOAD_VERSIONED_ID(mttxExtPayloadInitOnce)(void);
MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_EXT_PAYLOAD_VERSIONED_ID(mttxExtPayloadInitOnce)()
{
    intptr_t* fnSlots = MTTX_EXT_PAYLOAD_VERSIONED_ID(mttxExtPayloadSlots) + 1;
    mttxExtModuleSegment_t segment = {
        0, /* unused (only one segment) */
        MTTX_EXT_PAYLOAD_SLOT_COUNT,
        fnSlots
    };

    mttxExtModuleInfo_t module = {
        MTTX_VERSION, sizeof(mttxExtModuleInfo_t),
        MTTX_EXT_PAYLOAD_MODULEID, MTTX_EXT_PAYLOAD_COMPATID,
        1, &segment, /* number of segments, segments */
        NULL, /* no export function needed */
        /* bake type sizes and alignment information into program binary */
        &(MTTX_EXT_PAYLOAD_VERSIONED_ID(mttxExtPayloadTypeInfo))
    };

    MTTX_INFO( "%s\n", __FUNCTION__  );

    MTTX_VERSIONED_IDENTIFIER(mttxExtInitOnce)(&module,
        MTTX_EXT_PAYLOAD_VERSIONED_ID(mttxExtPayloadSlots));
}

#define MTTX_EXT_PAYLOAD_IMPL_FN_V1(ret_type, fn_name, signature, arg_names) \
typedef ret_type (*fn_name##_impl_fntype)signature; \
    MTTX_DECLSPEC ret_type MTTX_API fn_name signature { \
    intptr_t slot = MTTX_EXT_PAYLOAD_VERSIONED_ID(mttxExtPayloadSlots)[MTTX3EXT_CBID_##fn_name + 1]; \
    if (slot != MTTX_EXTENSION_DISABLED) { \
        if (slot != MTTX_EXTENSION_FRESH) { \
            return (*(fn_name##_impl_fntype)slot) arg_names; \
        } else { \
            MTTX_EXT_PAYLOAD_VERSIONED_ID(mttxExtPayloadInitOnce)(); \
            /* Re-read function slot after extension initialization. */ \
            slot = MTTX_EXT_PAYLOAD_VERSIONED_ID(mttxExtPayloadSlots)[MTTX3EXT_CBID_##fn_name + 1]; \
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

MTTX_EXT_PAYLOAD_IMPL_FN_V1(uint64_t, mttxPayloadSchemaRegister,
    (mttxDomainHandle_t domain, const mttxPayloadSchemaAttr_t* attr),
    (domain, attr))

MTTX_EXT_PAYLOAD_IMPL_FN_V1(uint64_t, mttxPayloadEnumRegister,
    (mttxDomainHandle_t domain, const mttxPayloadEnumAttr_t* attr),
    (domain, attr))

MTTX_EXT_PAYLOAD_IMPL_FN_V1(int, mttxRangePushPayload,
    (mttxDomainHandle_t domain, const mttxPayloadData_t* payloadData, size_t count),
    (domain, payloadData, count))

MTTX_EXT_PAYLOAD_IMPL_FN_V1(int, mttxRangePopPayload,
    (mttxDomainHandle_t domain, const mttxPayloadData_t* payloadData, size_t count),
    (domain, payloadData, count))

MTTX_EXT_PAYLOAD_IMPL_FN_V1(mttxRangeId_t, mttxRangeStartPayload,
    (mttxDomainHandle_t domain, const mttxPayloadData_t* payloadData, size_t count),
    (domain, payloadData, count))

MTTX_EXT_PAYLOAD_IMPL_FN_V1(uint8_t, mttxDomainIsEnabled, (mttxDomainHandle_t domain), (domain))

MTTX_EXT_PAYLOAD_IMPL_FN_V1(uint64_t, mttxScopeRegister, (mttxDomainHandle_t domain,
    const mttxScopeAttr_t* attr), (domain, attr))

#undef MTTX_EXT_FN_RETURN_INVALID
/* END: Non-void functions. */

/* void functions. */
#define MTTX_EXT_FN_RETURN_INVALID(rtype)
#define return

MTTX_EXT_PAYLOAD_IMPL_FN_V1(void, mttxMarkPayload, (mttxDomainHandle_t domain,
    const mttxPayloadData_t* payloadData, size_t count), (domain, payloadData, count))

MTTX_EXT_PAYLOAD_IMPL_FN_V1(void, mttxRangeEndPayload, (mttxDomainHandle_t domain,
    mttxRangeId_t id, const mttxPayloadData_t* payloadData, size_t count),
    (domain, id, payloadData, count))

#undef return
#undef MTTX_EXT_FN_RETURN_INVALID
/* END: void functions. */

/* Keep MTTX_EXT_PAYLOAD_IMPL_FN_V1 defined for a future version of this extension. */

#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */

#endif /* MTTX_EXT_IMPL_PAYLOAD_V1 */

