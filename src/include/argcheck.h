/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_ARGCHECK_H_
#define MCCL_ARGCHECK_H_

#include "core.h"
#include "info.h"

mcclResult_t PtrCheck(void* ptr, const char* opname, const char* ptrname);
mcclResult_t CommCheck(struct mcclComm* ptr, const char* opname, const char* ptrname);
mcclResult_t ArgsCheck(struct mcclInfo* info);
mcclResult_t MusaPtrCheck(const void* pointer, struct mcclComm* comm, const char* ptrname, const char* opname);
mcclResult_t AlignmentCheck(struct mcclInfo* info);

#endif
