/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

// Common types shared between param.h (C++) and param_c.h (C API).
//
// This header is intended to be includable from both C and C++.

#ifndef MCCL_PARAM_COMMON_H_INCLUDED
#define MCCL_PARAM_COMMON_H_INCLUDED

#include <stdint.h>
#include "mccl.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  MCCL_PARAM_FLAG_NONE       = 0,
  MCCL_PARAM_FLAG_PUBLISHED  = 1ULL << 0,
  MCCL_PARAM_FLAG_DEPRECATED = 1ULL << 1,
  MCCL_PARAM_FLAG_CACHED     = 1ULL << 2,
  MCCL_PARAM_FLAG_UNUSED     = 1ULL << 3
} mcclParamFlag_t;

typedef enum {
  MCCL_PARAM_TYPE_I8 = 1,
  MCCL_PARAM_TYPE_I16,
  MCCL_PARAM_TYPE_I32,
  MCCL_PARAM_TYPE_I64,
  MCCL_PARAM_TYPE_U8,
  MCCL_PARAM_TYPE_U16,
  MCCL_PARAM_TYPE_U32,
  MCCL_PARAM_TYPE_U64,
  MCCL_PARAM_TYPE_BOOL,
  MCCL_PARAM_TYPE_CSTR,
  MCCL_PARAM_TYPE_RAW
} mcclParamTypeId_t;

typedef struct {
  mcclParamTypeId_t typeId;
  uint64_t flags;
  const char* typeStr;
  const char* key;
  const char* desc;
} mcclParamInfo_t;

typedef enum {
  MCCL_PARAM_VALUE_SOURCE_UNKNOWN = -1,
  MCCL_PARAM_VALUE_SOURCE_DEFAULT = 0,
  MCCL_PARAM_VALUE_SOURCE_ENV_PLUGIN = 1
} mcclParamValueSource_t;

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <string>

struct mcclParamInterface {
  virtual ~mcclParamInterface() = default;
  virtual mcclResult_t getRawData(void* out, int maxLen, int* len) = 0;
  virtual std::string toString() = 0;
  virtual std::string dump() = 0;
};
#endif

#endif
