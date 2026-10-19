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

#include "param.h"
#include "debug.h"
#include "env.h"

#include <algorithm>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>
#include <pthread.h>
#include <cctype>
#include <limits>
#include <mutex>
#include <pwd.h>
#include <string>
#include <unordered_set>

const char* userHomeDir() {
  struct passwd *pwUser = getpwuid(getuid());
  return pwUser == NULL ? NULL : pwUser->pw_dir;
}

void setEnvFile(const char* fileName) {
  FILE * file = fopen(fileName, "r");
  if (file == NULL) return;

  char *line = NULL;
  char envVar[1024];
  char envValue[1024];
  size_t n = 0;
  ssize_t read;
  while ((read = getline(&line, &n, file)) != -1) {
    if (line[0] == '#') continue;
    if (line[read-1] == '\n') line[read-1] = '\0';
    int s=0; // Env Var Size
    while (line[s] != '\0' && line[s] != '=') s++;
    if (line[s] == '\0') continue;
    strncpy(envVar, line, std::min(1023,s));
    envVar[std::min(1023,s)] = '\0';
    s++;
    strncpy(envValue, line+s, 1023);
    envValue[1023]='\0';
    setenv(envVar, envValue, 0);
    //printf("%s : %s->%s\n", fileName, envVar, envValue);
  }
  if (line) free(line);
  fclose(file);
}

static void initEnvFunc() {
  char confFilePath[1024];
  const char* userFile = getenv("MCCL_CONF_FILE");
  if (userFile && strlen(userFile) > 0) {
    snprintf(confFilePath, sizeof(confFilePath), "%s", userFile);
    setEnvFile(confFilePath);
  } else {
    const char* userDir = userHomeDir();
    if (userDir) {
      snprintf(confFilePath, sizeof(confFilePath), "%s/.mccl.conf", userDir);
      setEnvFile(confFilePath);
    }
  }
  snprintf(confFilePath, sizeof(confFilePath), "/etc/mccl.conf");
  setEnvFile(confFilePath);
}

void initEnv() {
  static std::once_flag once;
  std::call_once(once, initEnvFunc);
}

void mcclLoadParam(char const* env, int64_t deftVal, int64_t uninitialized, int64_t* cache) {
  mcclLoadParam(env, deftVal, uninitialized, cache, nullptr, nullptr);
}

void mcclLoadParam(char const* env, int64_t deftVal, int64_t uninitialized, int64_t* cache, int8_t* noCache) {
  mcclLoadParam(env, deftVal, uninitialized, cache, noCache, nullptr);
}

static bool parseParamValue(const char* str, int64_t* value) {
  char* end = nullptr;
  errno = 0;
  const long long parsed = strtoll(str, &end, 0);
  if (errno || end == str) return false;

  while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;

  int64_t multiplier = 1;
  if (end && *end) {
    switch (std::tolower(static_cast<unsigned char>(*end))) {
      case 'k': multiplier = 1LL << 10; break;
      case 'm': multiplier = 1LL << 20; break;
      case 'g': multiplier = 1LL << 30; break;
      case 't': multiplier = 1LL << 40; break;
      default: return false;
    }
    ++end;
    if (*end == 'b' || *end == 'B') ++end;
    while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0') return false;
  }

  const int64_t maxValue = std::numeric_limits<int64_t>::max();
  const int64_t minValue = std::numeric_limits<int64_t>::min();
  if (parsed > maxValue / multiplier || parsed < minValue / multiplier) return false;
  *value = static_cast<int64_t>(parsed) * multiplier;
  return true;
}

void mcclLoadParam(char const* env, int64_t deftVal, int64_t uninitialized, int64_t* cache, int8_t* noCache, int8_t* source) {
  if (cache == nullptr) {
    WARN("PARAM: cache pointer is NULL for key \"%s\".", env ? env : "(null)");
    return;
  }
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  if (noCache && __atomic_load_n(noCache, __ATOMIC_RELAXED) == -1) {
    __atomic_store_n(noCache, mcclParamIsCacheDisabled(env) ? 1 : 0, __ATOMIC_RELAXED);
  }
  if (__atomic_load_n(cache, __ATOMIC_RELAXED) == uninitialized ||
      (noCache && __atomic_load_n(noCache, __ATOMIC_RELAXED) == 1)) {
    const char* str = mcclParamEnvPluginGet(env);
    int64_t value = deftVal;
    int8_t valueSource = MCCL_PARAM_VALUE_SOURCE_DEFAULT;
    if (str && strlen(str) > 0) {
      if (!parseParamValue(str, &value)) {
        value = deftVal;
        INFO(MCCL_ALL,"Invalid value %s for %s, using default %lld.", str, env, (long long)deftVal);
      } else {
        valueSource = MCCL_PARAM_VALUE_SOURCE_ENV_PLUGIN;
        INFO(MCCL_ENV,"%s set by environment to %lld.", env, (long long)value);
      }
    }
    __atomic_store_n(cache, value, __ATOMIC_RELAXED);
    if (source) __atomic_store_n(source, valueSource, __ATOMIC_RELAXED);
  }
}

const char* mcclGetEnv(const char* name) {
  mcclInitEnv();
  return mcclEnvPluginGetEnv(name);
}

extern "C" MCCL_PARAM_COMPILER_EXPORT_SYMBOL const char* mcclParamEnvPluginGet(const char* key) {
  if (key == nullptr) return nullptr;
  return mcclGetEnv(key);
}

extern "C" MCCL_PARAM_COMPILER_EXPORT_SYMBOL bool mcclParamIsCacheDisabled(const char* key) {
  if (key == nullptr) return false;
  if (strcmp(key, "MCCL_NO_CACHE") == 0) return false;

  static std::once_flag initFlag;
  static std::unordered_set<std::string> disabledKeys;
  static bool disableAll = false;

  std::call_once(initFlag, []() {
    const char* env = mcclParamEnvPluginGet("MCCL_NO_CACHE");
    if (!env || env[0] == '\0') return;
    for (const auto& token : mccl::param::utils::split(env, ',')) {
      std::string trimmed = mccl::param::utils::trim(token);
      if (trimmed.empty()) continue;
      if (mccl::param::utils::iequals(trimmed, "ALL")) disableAll = true;
      else disabledKeys.insert(trimmed);
    }
  });

  bool disabled = disableAll || disabledKeys.count(key) > 0;
  if (disabled) INFO(MCCL_ENV, "PARAM: Disabling caching for environment variable %s.", key);
  return disabled;
}

std::string mcclLegacyParam::dump() {
  std::string currentStr = toString();
  std::string flagStr = mccl::param::utils::flagsStr(info.flags);
  int8_t valueSource = source ? __atomic_load_n(source, __ATOMIC_RELAXED) : MCCL_PARAM_VALUE_SOURCE_UNKNOWN;
  const char* setBy = valueSource == MCCL_PARAM_VALUE_SOURCE_ENV_PLUGIN
                          ? mccl::param::utils::srcEnvPlugin()
                          : mccl::param::utils::srcDefault();
  return mccl::param::utils::stringFormat(
      "%s (%s) [%s] %s\n"
      "    Current value=%s set_by=%s default=%lld\n",
      info.key, info.typeStr, flagStr.c_str(), info.desc ? info.desc : "",
      currentStr.c_str(), setBy,
      (long long)defaultValue);
}
