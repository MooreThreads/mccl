/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_REGISTER_INLINE_H_
#define MCCL_REGISTER_INLINE_H_

#include "comm.h"
#include "register.h"

static inline mcclResult_t mcclRegFind(struct mcclComm* comm, const void* data, size_t size, struct mcclReg** outReg) {
  struct mcclRegCache* cache = &comm->regCache;
  *outReg = NULL;
  for (int slot=0; /*true*/; slot++) {
    if (slot == cache->population) return mcclSuccess;
    struct mcclReg *reg = cache->slots[slot];
    if ((uintptr_t)data < reg->begAddr) return mcclSuccess;
    if ((uintptr_t)data + size <= reg->endAddr) {
      *outReg = reg;
      return mcclSuccess;
    }
  }
}


#endif
