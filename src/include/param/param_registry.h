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

#ifndef MCCL_PARAM_REGISTRY_H_INCLUDED
#define MCCL_PARAM_REGISTRY_H_INCLUDED

#include "param/common.h"
#include "param/utils.h"

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

extern "C" MCCL_PARAM_COMPILER_EXPORT_SYMBOL void* mcclParamRegistryInstance();

class mcclParamRegistry {
 public:
  struct mapEntry {
    std::string typeStrStorage;
    std::string keyStorage;
    std::string descStorage;
    mcclParamInfo_t info;
    mcclParamInterface* param;
  };

  using mapType = std::unordered_map<std::string, std::unique_ptr<mapEntry>>;

  struct registryState {
    mapType map;
    std::mutex mtx;
  };

  static registryState& state() {
    return *static_cast<registryState*>(mcclParamRegistryInstance());
  }

  static mapType& instance() { return state().map; }
  static std::mutex& mutex() { return state().mtx; }

  static mcclResult_t add(const std::string& key, mcclParamInfo_t info, mcclParamInterface* param);
  static mapEntry* find(const std::string& key);

  mcclParamRegistry() = delete;
};

#endif
