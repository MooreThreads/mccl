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

#ifndef MTTX_EXT_IMPL_MEM_MUSART_GUARD
#error Never include this file directly -- it is automatically included by mtToolsExtMemMusaRt.h (except when MTTX_NO_IMPL is defined).
#endif

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

#ifdef MTTX_DISABLE

#include "mttxExtHelperMacros.h"

#define MTTX_EXT_FN_IMPL(ret_val, fn_name, signature, arg_names) \
ret_val fn_name signature { \
    MTTX_EXT_HELPER_UNUSED_ARGS arg_names \
    return ((ret_val)(intptr_t)-1); \
}

#else  /* MTTX_DISABLE */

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

MTTX_EXT_FN_IMPL(mttxMemPermissionsHandle_t, mttxMemMusaGetProcessWidePermissions, (mttxDomainHandle_t domain), (domain))

MTTX_EXT_FN_IMPL(mttxMemPermissionsHandle_t, mttxMemMusaGetDeviceWidePermissions, (mttxDomainHandle_t domain, int device), (domain, device))

#undef MTTX_EXT_FN_RETURN_INVALID
/* END: Non-void functions. */

/* void functions. */
#define MTTX_EXT_FN_RETURN_INVALID(rtype)
#define return

MTTX_EXT_FN_IMPL(void, mttxMemMusaSetPeerAccess, (mttxDomainHandle_t domain, mttxMemPermissionsHandle_t permissions, int devicePeer, uint32_t flags), (domain, permissions, devicePeer, flags))

#undef return
#undef MTTX_EXT_FN_RETURN_INVALID
/* END: void functions. */

#undef MTTX_EXT_FN_IMPL

#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */
