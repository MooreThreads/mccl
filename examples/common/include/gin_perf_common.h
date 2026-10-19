/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GIN_PERF_COMMON_H_
#define GIN_PERF_COMMON_H_

#include "musa_runtime.h"
#include "mccl.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct GinPerfCommonOptions {
  size_t minBytes = 4;
  size_t maxBytes = 32UL * 1024 * 1024;
  int warmup = 20;
  int iterations = 100;
  int rounds = 5;
  int threads = 256;
  int ctas = 4;
  bool bidirectional = false;
  const char* caseName = nullptr;
  const char* scopeName = "thread";
  const char* dtypeName = "int32";
};

struct GinPerfSymmetricBuffer {
  void* pointer = nullptr;
  mcclWindow_t window = nullptr;
  size_t bytes = 0;
};

inline mcclResult_t ginPerfAllocateSymmetric(mcclComm_t comm, size_t bytes,
                                             GinPerfSymmetricBuffer* buffer) {
  buffer->bytes = bytes;
  mcclResult_t result = mcclMemAlloc(&buffer->pointer, bytes);
  if (result != mcclSuccess) return result;
  result = mcclCommWindowRegister(comm, buffer->pointer, bytes, &buffer->window,
                                  MCCL_WIN_COLL_SYMMETRIC);
  if (result != mcclSuccess) {
    mcclMemFree(buffer->pointer);
    buffer->pointer = nullptr;
    buffer->bytes = 0;
  }
  return result;
}

inline mcclResult_t ginPerfReleaseSymmetric(mcclComm_t comm,
                                            GinPerfSymmetricBuffer* buffer) {
  mcclResult_t firstError = mcclSuccess;
  if (buffer->window != nullptr) {
    firstError = mcclCommWindowDeregister(comm, buffer->window);
    buffer->window = nullptr;
  }
  if (buffer->pointer != nullptr) {
    mcclResult_t result = mcclMemFree(buffer->pointer);
    if (firstError == mcclSuccess) firstError = result;
    buffer->pointer = nullptr;
  }
  buffer->bytes = 0;
  return firstError;
}

inline bool ginPerfParseSize(const char* text, size_t* value) {
  if (text == nullptr || *text == '\0') return false;
  errno = 0;
  char* end = nullptr;
  unsigned long long parsed = strtoull(text, &end, 0);
  if (errno != 0 || end == text) return false;

  unsigned long long scale = 1;
  if (*end != '\0') {
    if (end[1] != '\0') return false;
    switch (*end) {
      case 'k':
      case 'K': scale = 1024ULL; break;
      case 'm':
      case 'M': scale = 1024ULL * 1024ULL; break;
      case 'g':
      case 'G': scale = 1024ULL * 1024ULL * 1024ULL; break;
      default: return false;
    }
  }
  if (parsed == 0 || parsed > SIZE_MAX / scale) return false;
  *value = static_cast<size_t>(parsed * scale);
  return true;
}

inline std::vector<size_t> ginPerfSizeSweep(size_t begin, size_t end) {
  std::vector<size_t> sizes;
  for (size_t bytes = begin;;) {
    sizes.push_back(bytes);
    if (bytes == end) break;
    bytes = std::min(end, bytes > SIZE_MAX / 2 ? end : bytes * 2);
  }
  return sizes;
}

inline double ginPerfPercentile(std::vector<double> values, double quantile) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const double position = quantile * static_cast<double>(values.size() - 1);
  const size_t lower = static_cast<size_t>(position);
  const size_t upper = std::min(lower + 1, values.size() - 1);
  const double weight = position - static_cast<double>(lower);
  return values[lower] * (1.0 - weight) + values[upper] * weight;
}

inline void ginPerfPrintResult(const char* family, const char* caseName, const char* path,
                               const char* scope, const char* dtype, size_t bytes,
                               const std::vector<double>& latencyUs, double transferredBytes,
                               bool valid) {
  const double p50 = ginPerfPercentile(latencyUs, 0.50);
  const double p95 = ginPerfPercentile(latencyUs, 0.95);
  const double p99 = ginPerfPercentile(latencyUs, 0.99);
  const double bandwidth = p50 > 0.0 ? transferredBytes / p50 / 1000.0 : 0.0;
  printf("MCCL_GIN_PERF family=%s case=%s path=%s scope=%s dtype=%s bytes=%zu "
         "latency_p50_us=%.3f latency_p95_us=%.3f latency_p99_us=%.3f "
         "bandwidth_GBs=%.3f valid=%d\n",
         family, caseName, path, scope, dtype, bytes, p50, p95, p99, bandwidth,
         valid ? 1 : 0);
  fflush(stdout);
}

inline bool ginPerfValidCommonOptions(const GinPerfCommonOptions& options) {
  return options.minBytes > 0 && options.maxBytes >= options.minBytes &&
         options.warmup >= 0 && options.iterations > 0 && options.rounds > 0 &&
         options.threads > 0 && options.ctas > 0;
}

#endif  // GIN_PERF_COMMON_H_
