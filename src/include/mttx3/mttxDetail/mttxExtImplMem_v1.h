/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2009-2020,2023  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

#ifndef MTTX_EXT_IMPL_MEM_GUARD
#error Never include this file directly -- it is automatically included by mtToolsExtMem.h (except when MTTX_NO_IMPL is defined).
#endif

#define MTTX_EXT_IMPL_GUARD
#include "mttxExtImpl.h"
#undef MTTX_EXT_IMPL_GUARD

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

#define MTTXMEM_VERSIONED_IDENTIFIER_L3(NAME, VERSION, COMPATID) NAME##_v##VERSION##_mem##COMPATID
#define MTTXMEM_VERSIONED_IDENTIFIER_L2(NAME, VERSION, COMPATID) MTTXMEM_VERSIONED_IDENTIFIER_L3(NAME, VERSION, COMPATID)
#define MTTX_EXT_MEM_VERSIONED_ID(NAME) MTTXMEM_VERSIONED_IDENTIFIER_L2(NAME, MTTX_VERSION, MTTX_EXT_COMPATID_MEM)

#ifdef MTTX_DISABLE

#include "mttxExtHelperMacros.h"

#define MTTX_EXT_FN_IMPL(ret_val, fn_name, signature, arg_names) \
ret_val fn_name signature { \
    MTTX_EXT_HELPER_UNUSED_ARGS arg_names \
    return ((ret_val)(intptr_t)-1); \
}

#else  /* MTTX_DISABLE */

/*
 * Function slots for the memory extension. First entry is the module
 * state, initialized to `0` (`MTTX_EXTENSION_FRESH`).
 */
MTTX_LINKONCE_DEFINE_GLOBAL intptr_t
MTTX_EXT_MEM_VERSIONED_ID(mttxExtMemSlots)[MTTX3EXT_CBID_MEM_FN_NUM + 2]
    = {0};

MTTX_LINKONCE_DEFINE_FUNCTION void MTTX_EXT_MEM_VERSIONED_ID(mttxExtMemInitOnce)()
{
    intptr_t* fnSlots = MTTX_EXT_MEM_VERSIONED_ID(mttxExtMemSlots) + 1;
    mttxExtModuleSegment_t segment = {
        0, /* unused (only one segment) */
        MTTX3EXT_CBID_MEM_FN_NUM,
        fnSlots
    };

    mttxExtModuleInfo_t module = {
        MTTX_VERSION, sizeof(mttxExtModuleInfo_t),
        MTTX_EXT_MODULEID_MEM, MTTX_EXT_COMPATID_MEM,
        1, &segment,
        NULL, /* no export function needed */
        NULL
    };

    MTTX_INFO( "%s\n", __FUNCTION__  );

    MTTX_VERSIONED_IDENTIFIER(mttxExtInitOnce)(&module,
        MTTX_EXT_MEM_VERSIONED_ID(mttxExtMemSlots));
}

#define MTTX_EXT_FN_IMPL(ret_type, fn_name, signature, arg_names) \
typedef ret_type ( * fn_name##_impl_fntype )signature; \
    MTTX_DECLSPEC ret_type MTTX_API fn_name signature { \
    intptr_t slot = MTTX_EXT_MEM_VERSIONED_ID(mttxExtMemSlots)[MTTX3EXT_CBID_##fn_name + 1]; \
    if (slot != MTTX_EXTENSION_DISABLED) { \
        if (slot != MTTX_EXTENSION_FRESH) { \
            return (*(fn_name##_impl_fntype)slot) arg_names; \
        } else { \
            MTTX_EXT_MEM_VERSIONED_ID(mttxExtMemInitOnce)(); \
            /* Re-read function slot after extension initialization. */ \
            slot = MTTX_EXT_MEM_VERSIONED_ID(mttxExtMemSlots)[MTTX3EXT_CBID_##fn_name + 1]; \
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

MTTX_EXT_FN_IMPL(mttxMemHeapHandle_t, mttxMemHeapRegister, (mttxDomainHandle_t domain, mttxMemHeapDesc_t const* desc), (domain, desc))

MTTX_EXT_FN_IMPL(mttxMemPermissionsHandle_t, mttxMemPermissionsCreate, (mttxDomainHandle_t domain, int32_t creationflags), (domain, creationflags))

#undef MTTX_EXT_FN_RETURN_INVALID
/* END: Non-void functions. */

/* void functions. */
#define MTTX_EXT_FN_RETURN_INVALID(rtype)
#define return

MTTX_EXT_FN_IMPL(void, mttxMemHeapUnregister, (mttxDomainHandle_t domain, mttxMemHeapHandle_t heap), (domain, heap))

MTTX_EXT_FN_IMPL(void, mttxMemHeapReset, (mttxDomainHandle_t domain, mttxMemHeapHandle_t heap), (domain, heap))

MTTX_EXT_FN_IMPL(void, mttxMemRegionsRegister, (mttxDomainHandle_t domain, mttxMemRegionsRegisterBatch_t const* desc), (domain, desc))

MTTX_EXT_FN_IMPL(void, mttxMemRegionsResize, (mttxDomainHandle_t domain,mttxMemRegionsResizeBatch_t const* desc), (domain, desc))

MTTX_EXT_FN_IMPL(void, mttxMemRegionsUnregister, (mttxDomainHandle_t domain,mttxMemRegionsUnregisterBatch_t const* desc), (domain, desc))

MTTX_EXT_FN_IMPL(void, mttxMemRegionsName, (mttxDomainHandle_t domain,mttxMemRegionsNameBatch_t const* desc), (domain, desc))

MTTX_EXT_FN_IMPL(void, mttxMemPermissionsAssign, (mttxDomainHandle_t domain,mttxMemPermissionsAssignBatch_t const* desc), (domain, desc))

MTTX_EXT_FN_IMPL(void, mttxMemPermissionsDestroy, (mttxDomainHandle_t domain, mttxMemPermissionsHandle_t permissions), (domain, permissions))

MTTX_EXT_FN_IMPL(void, mttxMemPermissionsReset, (mttxDomainHandle_t domain, mttxMemPermissionsHandle_t permissions), (domain, permissions))

MTTX_EXT_FN_IMPL(void, mttxMemPermissionsBind, (mttxDomainHandle_t domain, mttxMemPermissionsHandle_t permissions, uint32_t bindScope, uint32_t bindFlags), (domain, permissions, bindScope, bindFlags))

MTTX_EXT_FN_IMPL(void, mttxMemPermissionsUnbind, (mttxDomainHandle_t domain, uint32_t bindScope), (domain, bindScope))

#undef return
#undef MTTX_EXT_FN_RETURN_INVALID
/* END: void functions. */

#undef MTTX_EXT_FN_IMPL

#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */
