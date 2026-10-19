/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "param/param_registry.h"
#include "debug.h"

extern "C" MCCL_PARAM_COMPILER_EXPORT_SYMBOL void* mcclParamRegistryInstance() {
  static mcclParamRegistry::registryState state;
  return &state;
}

mcclResult_t mcclParamRegistry::add(const std::string& key, mcclParamInfo_t info,
                                    mcclParamInterface* param) {
  auto& reg = state();
  std::lock_guard<std::mutex> lock(reg.mtx);
  if (reg.map.find(key) != reg.map.end()) {
    WARN("PARAM: Duplicate registration for key \"%s\", ignoring.", key.c_str());
    return mcclInternalError;
  }
  std::unique_ptr<mapEntry> entry(new mapEntry{
      info.typeStr ? info.typeStr : "",
      info.key ? info.key : "",
      info.desc ? info.desc : "",
      info,
      param});
  entry->info.typeStr = entry->typeStrStorage.c_str();
  entry->info.key = entry->keyStorage.c_str();
  entry->info.desc = entry->descStorage.c_str();
  reg.map.emplace(key, std::move(entry));
  return mcclSuccess;
}

mcclParamRegistry::mapEntry* mcclParamRegistry::find(const std::string& key) {
  auto& reg = state();
  std::lock_guard<std::mutex> lock(reg.mtx);
  auto it = reg.map.find(key);
  return it == reg.map.end() ? nullptr : it->second.get();
}
