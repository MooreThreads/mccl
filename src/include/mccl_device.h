/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "mccl_device/host.h"

#ifndef MCCL_HOSTLIB_ONLY
#include "mccl_device/coop.h"
#include "mccl_device/impl/barrier__funcs.h"
#include "mccl_device/impl/comm__funcs.h"
#include "mccl_device/impl/core__funcs.h"
#include "mccl_device/impl/ll_a2a__funcs.h"
#include "mccl_device/impl/lsa_barrier__funcs.h"
#if !defined(MCCL_OS_WINDOWS)
#include "mccl_device/impl/gin__funcs.h"
#include "mccl_device/impl/gin_barrier__funcs.h"
#endif
#include "mccl_device/impl/ptr__funcs.h"
#include "mccl_device/impl/reduce_copy__funcs.h"
#else
// Include public types and declarations for host-library-only translation units.
#include "mccl_device/coop.h"
#include "mccl_device/core.h"
#include "mccl_device/ll_a2a.h"
#include "mccl_device/barrier.h"
#include "mccl_device/ptr.h"
#include "mccl_device/reduce_copy.h"
#include "mccl_device/impl/comm__types.h"
#include "mccl_device/impl/core__types.h"
#include "mccl_device/impl/ll_a2a__types.h"
#include "mccl_device/impl/barrier__types.h"
#include "mccl_device/impl/ptr__types.h"
#include "mccl_device/impl/reduce_copy__types.h"
#endif
