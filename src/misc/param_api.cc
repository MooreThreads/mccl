/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "core.h"
#include "param.h"
#include "param/param_registry.h"

#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

static inline mcclParamRegistry::mapEntry* unwrap(mcclParamHandle_t* handle) {
  return reinterpret_cast<mcclParamRegistry::mapEntry*>(handle);
}

namespace {
constexpr size_t kPersistentStringLimit = 128;
constexpr size_t kPersistentKeyTableLimit = 64;

struct mcclParamApiStorage {
  std::mutex mutex;
  std::deque<std::string> strings;
  std::deque<std::vector<std::string> > keyStringTables;
  std::deque<std::vector<const char*> > keyTables;
};

mcclParamApiStorage& apiStorage() {
  static mcclParamApiStorage storage;
  return storage;
}

const char* persistString(std::string value) {
  auto& storage = apiStorage();
  std::lock_guard<std::mutex> lock(storage.mutex);
  if (storage.strings.size() >= kPersistentStringLimit) storage.strings.pop_front();
  storage.strings.emplace_back(std::move(value));
  return storage.strings.back().c_str();
}
}  // namespace

static bool mcclParamApiDumpAllEnabled() {
  const char* env = mcclParamEnvPluginGet("MCCL_PARAM_DUMP_ALL");
  if (!env || env[0] == '\0') env = mcclParamEnvPluginGet("MCCL_DUMP_ALL");
  if (!env || env[0] == '\0') return false;
  std::string value(env);
  return value == "1" || mccl::param::utils::iequals(value, "true") ||
         mccl::param::utils::iequals(value, "all") || mccl::param::utils::iequals(value, "on");
}

static mcclResult_t mcclParamReadI64(mcclParamHandle_t* handle, int64_t* out) {
  if (!handle || !out) return mcclInvalidArgument;
  int len = 0;
  auto* entry = unwrap(handle);
  if (entry->info.typeId != MCCL_PARAM_TYPE_I64) return mcclInvalidArgument;
  mcclResult_t ret = entry->param->getRawData(out, sizeof(*out), &len);
  if (ret != mcclSuccess) return ret;
  if (len != static_cast<int>(sizeof(*out))) return mcclInternalError;
  return mcclSuccess;
}

template <typename T>
static mcclResult_t mcclParamNarrowIntegral(mcclParamHandle_t* handle, T* out) {
  if (!out) return mcclInvalidArgument;
  int64_t value = 0;
  mcclResult_t ret = mcclParamReadI64(handle, &value);
  if (ret != mcclSuccess) return ret;
  if (value < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
      value > static_cast<int64_t>(std::numeric_limits<T>::max())) {
    return mcclInvalidArgument;
  }
  *out = static_cast<T>(value);
  return mcclSuccess;
}

template <>
mcclResult_t mcclParamNarrowIntegral<uint64_t>(mcclParamHandle_t* handle, uint64_t* out) {
  if (!out) return mcclInvalidArgument;
  int64_t value = 0;
  mcclResult_t ret = mcclParamReadI64(handle, &value);
  if (ret != mcclSuccess) return ret;
  if (value < 0) return mcclInvalidArgument;
  *out = static_cast<uint64_t>(value);
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclParamBind, mcclParamHandle_t** out, const char* key);
mcclResult_t mcclParamBind(mcclParamHandle_t** out, const char* key) {
  if (!out || !key) return mcclInvalidArgument;
  auto* entry = mcclParamRegistry::find(key);
  if (!entry) return mcclInvalidArgument;
  *out = reinterpret_cast<mcclParamHandle_t*>(entry);
  return mcclSuccess;
}

#define MCCL_PARAM_DEFINE_TYPED_GETTER(suffix, ctype) \
  MCCL_API(mcclResult_t, mcclParamGet##suffix, mcclParamHandle_t* h, ctype* out); \
  mcclResult_t mcclParamGet##suffix(mcclParamHandle_t* h, ctype* out) { \
    if (!out) return mcclInvalidArgument; \
    return mcclParamNarrowIntegral(h, out); \
  }

MCCL_PARAM_DEFINE_TYPED_GETTER(I8, int8_t)
MCCL_PARAM_DEFINE_TYPED_GETTER(I16, int16_t)
MCCL_PARAM_DEFINE_TYPED_GETTER(I32, int32_t)
MCCL_PARAM_DEFINE_TYPED_GETTER(I64, int64_t)
MCCL_PARAM_DEFINE_TYPED_GETTER(U8, uint8_t)
MCCL_PARAM_DEFINE_TYPED_GETTER(U16, uint16_t)
MCCL_PARAM_DEFINE_TYPED_GETTER(U32, uint32_t)
MCCL_PARAM_DEFINE_TYPED_GETTER(U64, uint64_t)

#undef MCCL_PARAM_DEFINE_TYPED_GETTER

MCCL_API(mcclResult_t, mcclParamGetStr, mcclParamHandle_t* h, const char** out);
mcclResult_t mcclParamGetStr(mcclParamHandle_t* h, const char** out) {
  if (!out || !h) return mcclInvalidArgument;
  auto* entry = unwrap(h);
  if (entry->info.typeId != MCCL_PARAM_TYPE_CSTR) return mcclInvalidArgument;
  *out = persistString(entry->param->toString());
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclParamGet, mcclParamHandle_t* h, void* out, int maxLen, int* len);
mcclResult_t mcclParamGet(mcclParamHandle_t* h, void* out, int maxLen, int* len) {
  if (!h || !out || !len || maxLen < 0) return mcclInvalidArgument;
  return unwrap(h)->param->getRawData(out, maxLen, len);
}

MCCL_API(mcclResult_t, mcclParamGetParameter, const char* key, const char** value, int* valueLen);
mcclResult_t mcclParamGetParameter(const char* key, const char** value, int* valueLen) {
  if (!key || !value || !valueLen) return mcclInvalidArgument;
  auto* entry = mcclParamRegistry::find(key);
  if (!entry) {
    *value = nullptr;
    *valueLen = 0;
    return mcclInvalidArgument;
  }
  *value = persistString(entry->param->toString());
  *valueLen = static_cast<int>(strlen(*value));
  return mcclSuccess;
}

MCCL_API(mcclResult_t, mcclParamGetAllParameterKeys, const char*** table, int* tableLen);
mcclResult_t mcclParamGetAllParameterKeys(const char*** table, int* tableLen) {
  if (table) *table = nullptr;
  if (tableLen) *tableLen = 0;
  if (!table || !tableLen) return mcclInvalidArgument;
  bool dumpAll = mcclParamApiDumpAllEnabled();
  std::vector<std::string> keySnapshot;
  {
    std::lock_guard<std::mutex> lock(mcclParamRegistry::mutex());
    auto& map = mcclParamRegistry::instance();
    keySnapshot.reserve(map.size());
    for (const auto& kv : map) {
      if (!dumpAll && !(kv.second->info.flags & MCCL_PARAM_FLAG_PUBLISHED)) continue;
      keySnapshot.emplace_back(kv.first);
    }
  }

  auto& storage = apiStorage();
  std::lock_guard<std::mutex> storageLock(storage.mutex);
  if (storage.keyTables.size() >= kPersistentKeyTableLimit) storage.keyTables.pop_front();
  if (storage.keyStringTables.size() >= kPersistentKeyTableLimit) storage.keyStringTables.pop_front();
  storage.keyStringTables.emplace_back(std::move(keySnapshot));
  storage.keyTables.emplace_back();
  auto& keys = storage.keyStringTables.back();
  auto& ptrs = storage.keyTables.back();
  ptrs.reserve(keys.size());
  for (const auto& key : keys) ptrs.push_back(key.c_str());
  *table = storage.keyTables.back().data();
  *tableLen = static_cast<int>(storage.keyTables.back().size());
  return mcclSuccess;
}

MCCL_API(void, mcclParamDumpAll);
void mcclParamDumpAll() {
  bool dumpAll = mcclParamApiDumpAllEnabled();
  std::vector<mcclParamRegistry::mapEntry*> snapshot;
  {
    std::lock_guard<std::mutex> lock(mcclParamRegistry::mutex());
    auto& map = mcclParamRegistry::instance();
    snapshot.reserve(map.size());
    for (const auto& kv : map) {
      if (!dumpAll && !(kv.second->info.flags & MCCL_PARAM_FLAG_PUBLISHED)) continue;
      snapshot.push_back(kv.second.get());
    }
  }

  printf("=== mcclParam Registry Dump ===\n");
  for (auto* entry : snapshot) {
    printf("%s\n", entry->param->dump().c_str());
  }
}
