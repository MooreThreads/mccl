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

#ifndef MCCL_PARAM_UTILS_H_INCLUDED
#define MCCL_PARAM_UTILS_H_INCLUDED

#include "param/common.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define MCCL_PARAM_COMPILER_EXPORT_SYMBOL __attribute__((visibility("default")))
#define MCCL_PARAM_COMPILER_EXPECT(x, v) __builtin_expect((x), (v))
#else
#define MCCL_PARAM_COMPILER_EXPORT_SYMBOL
#define MCCL_PARAM_COMPILER_EXPECT(x, v) (x)
#endif

extern "C" MCCL_PARAM_COMPILER_EXPORT_SYMBOL const char* mcclParamEnvPluginGet(const char* key);
extern "C" MCCL_PARAM_COMPILER_EXPORT_SYMBOL bool mcclParamIsCacheDisabled(const char* key);

namespace mccl {
namespace param {
namespace utils {

inline std::string flagsStr(uint64_t flags) {
  static const struct { uint64_t flag; const char* name; } entries[] = {
      {MCCL_PARAM_FLAG_DEPRECATED, "Deprecated"},
      {MCCL_PARAM_FLAG_CACHED, "Cached"},
      {MCCL_PARAM_FLAG_UNUSED, "Unused"},
  };
  std::string result = (flags & MCCL_PARAM_FLAG_PUBLISHED) ? "" : "Private";
  for (const auto& entry : entries) {
    if (flags & entry.flag) {
      if (!result.empty()) result += ", ";
      result += entry.name;
    }
  }
  return result;
}

inline constexpr const char* srcDefault() { return "Default"; }
inline constexpr const char* srcEnvPlugin() { return "EnvPlugin"; }

template <typename... Args>
std::string stringFormat(const char* fmt, Args... args) {
  int n = std::snprintf(nullptr, 0, fmt, args...);
  if (n < 0) return {};
  std::vector<char> buf(static_cast<size_t>(n) + 1);
  std::snprintf(buf.data(), buf.size(), fmt, args...);
  return std::string(buf.data());
}

inline bool iequals(std::string a, std::string b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

inline std::string trim(std::string s) {
  size_t start = 0;
  while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
  size_t end = s.size();
  while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
  return s.substr(start, end - start);
}

inline std::vector<std::string> split(std::string sv, char delimiter) {
  std::vector<std::string> result;
  size_t start = 0;
  size_t end = sv.find(delimiter);
  while (end != std::string::npos) {
    result.push_back(sv.substr(start, end - start));
    start = end + 1;
    end = sv.find(delimiter, start);
  }
  result.push_back(sv.substr(start));
  return result;
}

}  // namespace utils
}  // namespace param
}  // namespace mccl

#endif
