/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_PARAM_H_
#define MCCL_PARAM_H_

#include "param/common.h"
#include "param/param_registry.h"
#include "param/utils.h"

#include <cstring>
#include <stdint.h>
#include <string>

const char* userHomeDir();
void setEnvFile(const char* fileName);
void initEnv();
const char *mcclGetEnv(const char *name);
void mcclLoadParam(char const* env, int64_t deftVal, int64_t uninitialized, int64_t* cache);
void mcclLoadParam(char const* env, int64_t deftVal, int64_t uninitialized, int64_t* cache, int8_t* noCache);
void mcclLoadParam(char const* env, int64_t deftVal, int64_t uninitialized, int64_t* cache, int8_t* noCache, int8_t* source);

struct mcclLegacyParam final : public mcclParamInterface {
  std::string typeStorage;
  std::string keyStorage;
  std::string descStorage;
  mcclParamInfo_t info;
  int64_t defaultValue;
  int64_t* cache;
  int8_t* noCache;
  int8_t* source;

  mcclLegacyParam(const char* key, int64_t defVal, int64_t* cachePtr, int8_t* noCachePtr, int8_t* sourcePtr = nullptr,
                  uint64_t flags = MCCL_PARAM_FLAG_CACHED, const char* desc = "")
      : typeStorage("int64_t"),
        keyStorage(key ? key : ""),
        descStorage(desc ? desc : ""),
        info{MCCL_PARAM_TYPE_I64, flags, typeStorage.c_str(), keyStorage.c_str(), descStorage.c_str()},
        defaultValue(defVal),
        cache(cachePtr),
        noCache(noCachePtr),
        source(sourcePtr) {
    mcclParamRegistry::add(keyStorage, info, this);
  }

  int64_t value() {
    constexpr int64_t uninitialized = INT64_MIN;
    mcclLoadParam(info.key, defaultValue, uninitialized, cache, noCache, source);
    return __atomic_load_n(cache, __ATOMIC_RELAXED);
  }

  mcclResult_t getRawData(void* out, int maxLen, int* len) override {
    if (!out || !len) return mcclInvalidArgument;
    if (maxLen < static_cast<int>(sizeof(int64_t))) {
      *len = static_cast<int>(sizeof(int64_t));
      return mcclInvalidArgument;
    }
    int64_t val = value();
    memcpy(out, &val, sizeof(val));
    *len = static_cast<int>(sizeof(val));
    return mcclSuccess;
  }

  std::string toString() override { return std::to_string(value()); }
  std::string dump() override;
};

#define MCCL_PARAM(name, env, deftVal) \
  namespace { \
  static int64_t mcclParam##name##Cache = INT64_MIN; \
  static int8_t mcclParam##name##NoCache = -1; \
  static int8_t mcclParam##name##Source = MCCL_PARAM_VALUE_SOURCE_UNKNOWN; \
  static mcclLegacyParam mcclParam##name##Registry("MCCL_" env, deftVal, &mcclParam##name##Cache, &mcclParam##name##NoCache, &mcclParam##name##Source); \
  } \
  int64_t mcclParam##name() { \
    constexpr int64_t uninitialized = INT64_MIN; \
    static_assert(deftVal != uninitialized, "default value cannot be the uninitialized value."); \
    if (__builtin_expect(__atomic_load_n(&mcclParam##name##Cache, __ATOMIC_RELAXED) == uninitialized || \
                         __atomic_load_n(&mcclParam##name##NoCache, __ATOMIC_RELAXED) == 1, false)) { \
      mcclLoadParam("MCCL_" env, deftVal, uninitialized, &mcclParam##name##Cache, &mcclParam##name##NoCache, &mcclParam##name##Source); \
    } \
    return __atomic_load_n(&mcclParam##name##Cache, __ATOMIC_RELAXED); \
  }

#endif
