/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "musa_runtime.h"
#include "mccl_device/gin/gdaki/gin_gdaki_perf.h"
#include "mccl.h"
#include "mccl_device.h"
#include "gin_perf_common.h"
#include "utils.h"

#include <algorithm>
#include <getopt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>
#include <vector>

#ifndef MCCL_GIN_PERF_MAX_CTA_COUNT
#define MCCL_GIN_PERF_MAX_CTA_COUNT 32
#endif

#define MCCL_GIN_PERF_DEFAULT_CTA_COUNT 4
#define MCCL_GIN_PERF_THREADS 256
#ifndef MCCL_GIN_PERF_SPECIALIZED_CALLERS
#define MCCL_GIN_PERF_SPECIALIZED_CALLERS 4
#endif

#ifndef MCCL_GIN_PERF_SPECIALIZED_STRIDE
#define MCCL_GIN_PERF_SPECIALIZED_STRIDE 1
#endif

enum GinPerfOperation {
  GinPerfPut,
  GinPerfGet,
  GinPerfPutValue,
  GinPerfSignal,
  GinPerfPutSignal,
};

enum GinPerfScope {
  GinPerfScopeThread,
  GinPerfScopeWarp,
  GinPerfScopeBlock,
};

template <bool RingOnly>
using GinPerfGin = std::conditional_t<RingOnly, mcclGinRingOnly, mcclGin>;

enum GinPerfSignalStrength {
  GinPerfSignalLegacy,
  GinPerfSignalStrong,
  GinPerfSignalWeak,
};

struct GinPerfOptions {
  size_t minBytes = 4;
  size_t maxBytes = 32UL * 1024 * 1024;
  int warmup = 20;
  int iterations = 100;
  int rounds = 5;
  GinPerfOperation operation = GinPerfPutSignal;
  GinPerfScope scope = GinPerfScopeThread;
  const char* scopeName = "thread";
  const char* caseName = "put_signal";
  const char* dtypeName = "int32";
  int ctas = MCCL_GIN_PERF_DEFAULT_CTA_COUNT;
  int threads = MCCL_GIN_PERF_THREADS;
  bool bidirectional = false;
  bool pingPong = false;
  bool threadSpecialized = false;
  bool vaSignal = false;
  bool ctasExplicit = false;
  bool multiCtaTest = false;
  GinPerfSignalStrength signalStrength = GinPerfSignalLegacy;
  const char* signalStrengthName = "legacy";
};

static GinPerfOptions options;

static const char* ginPerfPath(mcclGinType_t ginType) {
  if (ginType == MCCL_GIN_TYPE_PROXY) return "gin_proxy";
  if (ginType == MCCL_GIN_TYPE_GDAKI) {
    const char* handler = getenv("MCCL_GIN_GDAKI_NIC_HANDLER");
    return handler != nullptr && strcmp(handler, "1") == 0 ? "gin_gdaki_proxy" : "gdaki";
  }
  return "unsupported";
}

#if MCCL_DEVICE_GIN_GDAKI_ENABLE_PERF_COUNTERS
static void resetPerfCounters() {
  unsigned long long counters[mcclGinGdakiPerfCounterCount] = {};
  MUSACHECK(musaMemcpyToSymbol(mcclGinGdakiPerfCounters, counters, sizeof(counters), 0,
                              musaMemcpyHostToDevice));
}

static void printPerfCounters(int rank, size_t bytes) {
  unsigned long long counters[mcclGinGdakiPerfCounterCount] = {};
  MUSACHECK(musaMemcpyFromSymbol(counters, mcclGinGdakiPerfCounters, sizeof(counters), 0,
                                musaMemcpyDeviceToHost));
  if (rank == 0) {
    printf("GIN_GDAKI_COUNTERS bytes=%zu reserve_calls=%llu wqes_reserved=%llu "
           "ready_calls=%llu wqes_published=%llu dbr_updates=%llu doorbells=%llu "
           "no_dbr_hw_submits=%llu no_dbr_sw_submits=%llu ring_only_submits=%llu "
           "cq_polls=%llu "
           "lock_acquires=%llu lock_retries=%llu lock_bypasses=%llu\n",
           bytes, counters[mcclGinGdakiPerfWqeReserveCalls],
           counters[mcclGinGdakiPerfWqesReserved],
           counters[mcclGinGdakiPerfReadyPublishCalls],
           counters[mcclGinGdakiPerfWqesPublished], counters[mcclGinGdakiPerfDbrUpdates],
           counters[mcclGinGdakiPerfDoorbells], counters[mcclGinGdakiPerfNoDbrHwSubmits],
           counters[mcclGinGdakiPerfNoDbrSwSubmits],
           counters[mcclGinGdakiPerfRingOnlySubmits],
           counters[mcclGinGdakiPerfCqPolls], counters[mcclGinGdakiPerfSubmitLockAcquires],
           counters[mcclGinGdakiPerfSubmitLockRetries],
           counters[mcclGinGdakiPerfSubmitLockBypasses]);
  }
}
#endif

static void usage(const char* program) {
  fprintf(stderr,
          "Usage: %s [--case name] [-b min_bytes] [-e max_bytes] [-w warmup] "
          "[-n iterations] [-r rounds] [-t threads] [-c ctas] [--bidir] "
          "[--thread-specialized] [--va-signal] "
          "[--signal-strength legacy|strong|weak] "
          "[--dtype int32] [-o put|get|put_value|signal|put_signal] "
          "[-s thread|warp|block]\n",
          program);
}

static bool parseSignalStrength(const char* value) {
  if (strcmp(value, "legacy") == 0) {
    options.signalStrength = GinPerfSignalLegacy;
  } else if (strcmp(value, "strong") == 0) {
    options.signalStrength = GinPerfSignalStrong;
  } else if (strcmp(value, "weak") == 0) {
    options.signalStrength = GinPerfSignalWeak;
  } else {
    return false;
  }
  options.signalStrengthName = value;
  return true;
}

static bool parseScope(const char* value) {
  if (strcmp(value, "thread") == 0) {
    options.scope = GinPerfScopeThread;
  } else if (strcmp(value, "warp") == 0) {
    options.scope = GinPerfScopeWarp;
  } else if (strcmp(value, "block") == 0) {
    options.scope = GinPerfScopeBlock;
  } else {
    return false;
  }
  options.scopeName = value;
  return true;
}

static bool parseOperation(const char* value) {
  if (strcmp(value, "put") == 0) {
    options.operation = GinPerfPut;
  } else if (strcmp(value, "get") == 0) {
    options.operation = GinPerfGet;
  } else if (strcmp(value, "put_value") == 0) {
    options.operation = GinPerfPutValue;
  } else if (strcmp(value, "signal") == 0) {
    options.operation = GinPerfSignal;
  } else if (strcmp(value, "put_signal") == 0) {
    options.operation = GinPerfPutSignal;
  } else {
    return false;
  }
  return true;
}

static bool parseCase(const char* value) {
  options.caseName = value;
  options.pingPong = false;
  options.threadSpecialized = false;
  options.multiCtaTest = false;
  if (strcmp(value, "gin_multi_cta_test") == 0) {
    options.multiCtaTest = true;
    options.ctas = 4;
    options.ctasExplicit = true;
    return parseOperation("put");
  }
  if (strcmp(value, "put_latency") == 0 || strcmp(value, "put_bw") == 0 ||
      strcmp(value, "deepep_put_latency") == 0) {
    options.threadSpecialized = strcmp(value, "deepep_put_latency") == 0;
    return parseOperation("put");
  }
  if (strcmp(value, "put_ping_pong_latency") == 0) {
    options.pingPong = true;
    return parseOperation("put");
  }
  if (strcmp(value, "get_latency") == 0 || strcmp(value, "get_bw") == 0) {
    return parseOperation("get");
  }
  if (strcmp(value, "get_roundtrip_latency") == 0) {
    options.pingPong = true;
    return parseOperation("get");
  }
  if (strcmp(value, "p_latency") == 0 || strcmp(value, "p_bw") == 0) {
    return parseOperation("put_value");
  }
  if (strcmp(value, "p_ping_pong_latency") == 0) {
    options.pingPong = true;
    return parseOperation("put_value");
  }
  if (strcmp(value, "signal_ping_pong_latency") == 0) {
    options.pingPong = true;
    return parseOperation("signal");
  }
  if (strcmp(value, "put_signal_ping_pong_latency") == 0) {
    options.pingPong = true;
    return parseOperation("put_signal");
  }
  if (strcmp(value, "put") == 0 || strcmp(value, "get") == 0 ||
      strcmp(value, "put_value") == 0 ||
      strcmp(value, "signal") == 0 || strcmp(value, "put_signal") == 0) {
    return parseOperation(value);
  }
  return false;
}

static bool isBandwidthCase() {
  return strcmp(options.caseName, "put_bw") == 0 ||
         strcmp(options.caseName, "get_bw") == 0 ||
         strcmp(options.caseName, "p_bw") == 0;
}

static bool isOneWayLatencyCase() {
  return strcmp(options.caseName, "put_latency") == 0 ||
         strcmp(options.caseName, "get_latency") == 0 ||
         strcmp(options.caseName, "p_latency") == 0;
}

static bool isThreadSpecializedCase() {
  return options.threadSpecialized;
}

static bool parseOptions(int argc, char** argv) {
  static struct option longOptions[] = {
      {"case", required_argument, nullptr, 1000},
      {"scope", required_argument, nullptr, 's'},
      {"bidir", no_argument, nullptr, 1001},
      {"dtype", required_argument, nullptr, 1002},
      {"thread-specialized", no_argument, nullptr, 1003},
      {"va-signal", no_argument, nullptr, 1004},
      {"signal-strength", required_argument, nullptr, 1005},
      {nullptr, 0, nullptr, 0},
  };
  int opt;
  while ((opt = getopt_long(argc, argv, "b:e:w:n:r:o:s:t:c:h", longOptions, nullptr)) != -1) {
    switch (opt) {
      case 'b':
        if (!ginPerfParseSize(optarg, &options.minBytes)) return false;
        break;
      case 'e':
        if (!ginPerfParseSize(optarg, &options.maxBytes)) return false;
        break;
      case 'w': options.warmup = atoi(optarg); break;
      case 'n': options.iterations = atoi(optarg); break;
      case 'r': options.rounds = atoi(optarg); break;
      case 't': options.threads = atoi(optarg); break;
      case 'c':
        options.ctas = atoi(optarg);
        options.ctasExplicit = true;
        break;
      case 'o':
        if (!parseOperation(optarg)) return false;
        options.caseName = optarg;
        break;
      case 's':
        if (!parseScope(optarg)) return false;
        break;
      case 1000:
        if (!parseCase(optarg)) return false;
        break;
      case 1001: options.bidirectional = true; break;
      case 1002:
        if (strcmp(optarg, "int32") != 0) return false;
        options.dtypeName = optarg;
        break;
      case 1003: options.threadSpecialized = true; break;
      case 1004: options.vaSignal = true; break;
      case 1005:
        if (!parseSignalStrength(optarg)) return false;
        break;
      default: return false;
    }
  }
  if (!options.ctasExplicit && (isOneWayLatencyCase() || options.pingPong)) options.ctas = 1;
  const bool validCommon =
      options.minBytes > 0 && options.maxBytes >= options.minBytes && options.warmup >= 0 &&
      options.iterations > 0 && options.rounds > 0 && options.threads > 0 &&
      options.threads <= 1024 && options.ctas > 0 &&
      options.ctas <= MCCL_GIN_PERF_MAX_CTA_COUNT;
  const bool validPutValue =
      options.operation != GinPerfPutValue ||
      (options.minBytes % sizeof(uint32_t) == 0 && options.maxBytes % sizeof(uint32_t) == 0);
  return validCommon && validPutValue;
}

// One 64-bit signal slot per CTA, at cta * sizeof(uint64_t) within the registered
// signal window. Indexed mode instead targets a signal id in MCCL's internal pool.
MCCL_DEVICE_INLINE size_t ginPerfSignalOffset(int ctaIndex) {
  return static_cast<size_t>(ctaIndex) * sizeof(uint64_t);
}

template <bool UseVA, GinPerfSignalStrength Strength>
MCCL_DEVICE_INLINE auto ginPerfSignalInc(mcclWindow_t signalWindow, int signalId) {
  if constexpr (UseVA) {
    if constexpr (Strength == GinPerfSignalStrong) {
      return mcclGin_StrongVASignalInc{signalWindow, ginPerfSignalOffset(signalId)};
    } else if constexpr (Strength == GinPerfSignalWeak) {
      return mcclGin_WeakVASignalInc{signalWindow, ginPerfSignalOffset(signalId)};
    } else {
      return mcclGin_VASignalInc{signalWindow, ginPerfSignalOffset(signalId)};
    }
  } else {
    if constexpr (Strength == GinPerfSignalStrong) {
      return mcclGin_StrongSignalInc{static_cast<mcclGinSignal_t>(signalId)};
    } else if constexpr (Strength == GinPerfSignalWeak) {
      return mcclGin_WeakSignalInc{static_cast<mcclGinSignal_t>(signalId)};
    } else {
      return mcclGin_SignalInc{static_cast<mcclGinSignal_t>(signalId)};
    }
  }
}

template <bool UseVA, bool RingOnly>
MCCL_DEVICE_INLINE uint64_t ginPerfReadSignal(
    GinPerfGin<RingOnly> gin, mcclWindow_t signalWindow, int signalId) {
  if constexpr (UseVA) {
    return gin.readSignal(signalWindow, ginPerfSignalOffset(signalId));
  } else {
    return gin.readSignal(static_cast<mcclGinSignal_t>(signalId));
  }
}

template <bool UseVA, bool RingOnly, typename Coop>
MCCL_DEVICE_INLINE void ginPerfWaitSignal(
    GinPerfGin<RingOnly> gin, Coop coop, mcclWindow_t signalWindow, int signalId, uint64_t least) {
  if constexpr (UseVA) {
    gin.waitSignal(coop, signalWindow, ginPerfSignalOffset(signalId), least);
  } else {
    gin.waitSignal(coop, static_cast<mcclGinSignal_t>(signalId), least);
  }
}

template <bool UseVA, bool RingOnly, GinPerfSignalStrength Strength,
          GinPerfOperation Operation, typename Coop>
MCCL_DEVICE_INLINE void ginPerfSubmit(
    GinPerfGin<RingOnly> gin, Coop coop, mcclTeam team, int peer, mcclWindow_t sendWindow,
    mcclWindow_t recvWindow, mcclWindow_t signalWindow, size_t begin, size_t length, int signalId,
    uint32_t value, bool signalCompletion) {
  if constexpr (Operation == GinPerfPut) {
    if (signalCompletion) {
      gin.put(team, peer, recvWindow, begin, sendWindow, begin, length,
              ginPerfSignalInc<UseVA, Strength>(signalWindow, signalId), mcclGin_None{}, coop);
    } else {
      gin.put(team, peer, recvWindow, begin, sendWindow, begin, length, mcclGin_None{},
              mcclGin_None{}, coop);
    }
  } else if constexpr (Operation == GinPerfGet) {
    gin.get(team, peer, sendWindow, begin, recvWindow, begin, length, coop, mcclGin_None{});
    if (signalCompletion) {
      gin.flush(coop);
      gin.signal(team, peer, ginPerfSignalInc<UseVA, Strength>(signalWindow, signalId), coop);
    }
  } else if constexpr (Operation == GinPerfPutValue) {
    const size_t end = begin + length;
    for (size_t offset = begin; offset < end; offset += sizeof(uint32_t)) {
      const bool finalValue = offset + sizeof(uint32_t) == end;
      if (signalCompletion && finalValue) {
        gin.template putValue<uint32_t>(team, peer, recvWindow, offset, value,
                                        ginPerfSignalInc<UseVA, Strength>(signalWindow, signalId),
                                        coop);
      } else {
        gin.template putValue<uint32_t>(team, peer, recvWindow, offset, value, mcclGin_None{},
                                        coop);
      }
    }
  } else if constexpr (Operation == GinPerfSignal) {
    gin.signal(team, peer, ginPerfSignalInc<UseVA, Strength>(signalWindow, signalId), coop);
  } else {
    gin.put(team, peer, recvWindow, begin, sendWindow, begin, length,
            ginPerfSignalInc<UseVA, Strength>(signalWindow, signalId), mcclGin_None{}, coop);
  }
}

template <bool UseVA, bool RingOnly, GinPerfSignalStrength Strength,
          GinPerfScope Scope, GinPerfOperation Operation>
MCCL_DEVICE_INLINE void ginPerfSubmitScope(
    GinPerfGin<RingOnly> gin, mcclTeam team, int peer, mcclWindow_t sendWindow,
    mcclWindow_t recvWindow, mcclWindow_t signalWindow, size_t begin, size_t length, int signalId,
    uint32_t value, bool signalCompletion) {
  if constexpr (Scope == GinPerfScopeThread) {
    if (threadIdx.x == 0)
      ginPerfSubmit<UseVA, RingOnly, Strength, Operation>(
          gin, mcclCoopThread(), team, peer, sendWindow, recvWindow, signalWindow, begin, length,
          signalId, value, signalCompletion);
  } else if constexpr (Scope == GinPerfScopeWarp) {
    if (threadIdx.x < warpSize)
      ginPerfSubmit<UseVA, RingOnly, Strength, Operation>(
          gin, mcclCoopWarp(), team, peer, sendWindow, recvWindow, signalWindow, begin, length,
          signalId, value, signalCompletion);
  } else {
    ginPerfSubmit<UseVA, RingOnly, Strength, Operation>(
        gin, mcclCoopCta(), team, peer, sendWindow, recvWindow, signalWindow, begin, length,
        signalId, value, signalCompletion);
  }
}

template <bool UseVA, bool RingOnly, GinPerfSignalStrength Strength,
          GinPerfScope Scope, GinPerfOperation Operation>
__global__ void GinRmaOneWayKernel(mcclWindow_t sendWindow, mcclWindow_t recvWindow,
                                   mcclWindow_t signalWindow, size_t bytes, int iterations,
                                   bool bandwidth, struct mcclDevComm devComm) {
  GinPerfGin<RingOnly> gin {devComm, 0};
  const mcclTeam world = mcclTeamWorld(devComm);
  const int peer = 1 - devComm.rank;
  const size_t unit = Operation == GinPerfPutValue ? sizeof(uint32_t) : 1;
  const size_t elements = bytes / unit;
  const size_t first = bandwidth ? elements * blockIdx.x / gridDim.x : 0;
  const size_t last = bandwidth ? elements * (blockIdx.x + 1) / gridDim.x : elements;
  const size_t begin = first * unit;
  const size_t length = (last - first) * unit;
  const uint32_t value = static_cast<uint32_t>(devComm.rank + 1);

  if (length != 0) {
    for (int iteration = 0; iteration < iterations; ++iteration) {
      ginPerfSubmitScope<UseVA, RingOnly, Strength, Scope, Operation>(
          gin, world, peer, sendWindow, recvWindow, signalWindow, begin, length, 0, value, false);
      if (!bandwidth) gin.flush(mcclCoopCta());
    }
  }
  if (bandwidth) gin.flush(mcclCoopCta());
}

template <bool UseVA, bool RingOnly, GinPerfSignalStrength Strength,
          GinPerfScope Scope, GinPerfOperation Operation>
__global__ void GinRmaPingPongKernel(mcclWindow_t sendWindow, mcclWindow_t recvWindow,
                                     mcclWindow_t signalWindow, size_t bytes, int iterations,
                                     struct mcclDevComm devComm) {
  GinPerfGin<RingOnly> gin {devComm, 0};
  mcclGinBarrierSession<mcclCoopCta, decltype(gin)> barrier {
      mcclCoopCta(), gin, mcclTeamTagWorld(), blockIdx.x};
  const uint64_t initialSignal = ginPerfReadSignal<UseVA, RingOnly>(gin, signalWindow, blockIdx.x);
  const mcclTeam world = mcclTeamWorld(devComm);
  const uint32_t value = static_cast<uint32_t>(devComm.rank + 1);

  barrier.sync(mcclCoopCta(), musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);
  for (int iteration = 0; iteration < iterations; ++iteration) {
    for (int sender = 0; sender < 2; ++sender) {
      if (devComm.rank == sender) {
        ginPerfSubmitScope<UseVA, RingOnly, Strength, Scope, Operation>(
            gin, world, 1 - sender, sendWindow, recvWindow, signalWindow, 0, bytes, blockIdx.x,
            value, true);
        gin.flush(mcclCoopCta());
      } else {
        ginPerfWaitSignal<UseVA, RingOnly>(gin, mcclCoopCta(), signalWindow, blockIdx.x,
                                           initialSignal + static_cast<uint64_t>(iteration + 1));
      }
    }
  }
}

template <bool UseVA, bool RingOnly, GinPerfSignalStrength Strength, GinPerfOperation Operation>
__global__ void GinRmaThreadSpecializedKernel(mcclWindow_t sendWindow, mcclWindow_t recvWindow,
                                              mcclWindow_t signalWindow, size_t bytes,
                                              int iterations, struct mcclDevComm devComm) {
  GinPerfGin<RingOnly> gin {devComm, 0};
  const int peer = (devComm.rank + 1) % devComm.nRanks;
  const int lane = threadIdx.x & (warpSize - 1);
  const int callerIndex = lane / MCCL_GIN_PERF_SPECIALIZED_STRIDE;
  const int maxSpecializedCallers =
      (warpSize + MCCL_GIN_PERF_SPECIALIZED_STRIDE - 1) / MCCL_GIN_PERF_SPECIALIZED_STRIDE;
  const size_t unit = Operation == GinPerfPutValue ? sizeof(uint32_t) : 1;
  const size_t elements = bytes / unit;
  const int configuredCallers = MCCL_GIN_PERF_SPECIALIZED_CALLERS < maxSpecializedCallers
                                    ? MCCL_GIN_PERF_SPECIALIZED_CALLERS
                                    : maxSpecializedCallers;
  const int callerCount = static_cast<int>(
      elements < static_cast<size_t>(configuredCallers) ? elements : configuredCallers);
  const bool caller = threadIdx.x < warpSize &&
                      lane % MCCL_GIN_PERF_SPECIALIZED_STRIDE == 0 &&
                      callerIndex < callerCount;
  const mcclTeam world = mcclTeamWorld(devComm);

  // Host barriers bracket this launch. A per-CTA world barrier can block CTAs that are not
  // concurrently resident, so each CTA only flushes the work it submits here.
  for (int iteration = 0; iteration < iterations; ++iteration) {
    if (caller) {
      const size_t begin = unit * elements * callerIndex / callerCount;
      const size_t end = unit * elements * (callerIndex + 1) / callerCount;
      ginPerfSubmit<UseVA, RingOnly, Strength, Operation>(
          gin, mcclCoopThread(), world, peer, sendWindow, recvWindow, signalWindow, begin,
          end - begin, blockIdx.x, devComm.rank + 1, false);
    }
    gin.flush(mcclCoopCta());
  }
}

constexpr int GinPerfDeviceValidationThreads = 256;

template <bool RingOnly>
__global__ void GinRmaGetDeviceConsumeKernel(mcclWindow_t sendWindow,
                                              mcclWindow_t recvWindow,
                                              const uint8_t* recvBuffer,
                                              size_t bytes, uint8_t expected,
                                              int* validation,
                                              struct mcclDevComm devComm) {
  GinPerfGin<RingOnly> gin {devComm, 0};
  gin.get(mcclTeamWorld(devComm), 1, sendWindow, 0, recvWindow, 0, bytes,
          mcclCoopCta(), mcclGin_None{});
  gin.flush(mcclCoopCta());

  bool valid = true;
  for (size_t offset = threadIdx.x; offset < bytes; offset += blockDim.x) {
    if (recvBuffer[offset] != expected) valid = false;
  }
  validation[threadIdx.x] = valid ? 1 : 0;
}

template <bool UseVA, bool RingOnly, GinPerfSignalStrength Strength, GinPerfOperation Operation>
static void launchGinRmaPerfKernelImpl(musaStream_t stream, mcclWindow_t sendWindow,
                                       mcclWindow_t recvWindow, mcclWindow_t signalWindow,
                                       size_t bytes, int iterations, GinPerfScope scope,
                                       bool pingPong, bool bidirectional, bool bandwidth,
                                       bool threadSpecialized, int ctas,
                                       struct mcclDevComm devComm) {
  (void)bidirectional;
  if (threadSpecialized) {
    GinRmaThreadSpecializedKernel<UseVA, RingOnly, Strength, Operation>
        <<<ctas, options.threads, 0, stream>>>(sendWindow, recvWindow, signalWindow, bytes,
                                               iterations, devComm);
    return;
  }
#define LAUNCH_GIN_PERF(ScopeName)                                                   \
  do {                                                                               \
    if (pingPong) {                                                                  \
      GinRmaPingPongKernel<UseVA, RingOnly, Strength, ScopeName, Operation>         \
          <<<ctas, options.threads, 0, stream>>>(                                   \
          sendWindow, recvWindow, signalWindow, bytes, iterations, devComm);          \
    } else {                                                                         \
      GinRmaOneWayKernel<UseVA, RingOnly, Strength, ScopeName, Operation>             \
          <<<ctas, options.threads, 0, stream>>>(                                   \
          sendWindow, recvWindow, signalWindow, bytes, iterations, bandwidth, devComm); \
    }                                                                                \
  } while (0)
  if (scope == GinPerfScopeThread) {
    LAUNCH_GIN_PERF(GinPerfScopeThread);
  } else if (scope == GinPerfScopeWarp) {
    LAUNCH_GIN_PERF(GinPerfScopeWarp);
  } else {
    LAUNCH_GIN_PERF(GinPerfScopeBlock);
  }
#undef LAUNCH_GIN_PERF
}

template <GinPerfSignalStrength Strength>
static void launchGinRmaPerfKernelForStrength(musaStream_t stream, mcclWindow_t sendWindow,
                                   mcclWindow_t recvWindow, mcclWindow_t signalWindow,
                                   size_t bytes, int iterations,
                                   GinPerfOperation operation, GinPerfScope scope,
                                   bool pingPong, bool bidirectional, bool bandwidth,
                                   bool threadSpecialized, int ctas, bool useVA,
                                   bool ringOnly, struct mcclDevComm devComm) {
#define LAUNCH_GIN_IMPL(UseVA, RingOnly, Operation)                                     \
  launchGinRmaPerfKernelImpl<UseVA, RingOnly, Strength, Operation>(                    \
      stream, sendWindow, recvWindow, signalWindow, bytes, iterations, scope, pingPong, \
      bidirectional, bandwidth, threadSpecialized, ctas, devComm)
#define LAUNCH_GIN_OPERATION(Operation)                                                 \
  do {                                                                                  \
    if (useVA) {                                                                        \
      if (ringOnly) {                                                                   \
        LAUNCH_GIN_IMPL(true, true, Operation);                                         \
      } else {                                                                          \
        LAUNCH_GIN_IMPL(true, false, Operation);                                        \
      }                                                                                 \
    } else if (ringOnly) {                                                              \
      LAUNCH_GIN_IMPL(false, true, Operation);                                          \
    } else {                                                                            \
      LAUNCH_GIN_IMPL(false, false, Operation);                                         \
    }                                                                                   \
  } while (0)
  switch (operation) {
    case GinPerfPut: LAUNCH_GIN_OPERATION(GinPerfPut); break;
    case GinPerfGet: LAUNCH_GIN_OPERATION(GinPerfGet); break;
    case GinPerfPutValue: LAUNCH_GIN_OPERATION(GinPerfPutValue); break;
    case GinPerfSignal: LAUNCH_GIN_OPERATION(GinPerfSignal); break;
    case GinPerfPutSignal: LAUNCH_GIN_OPERATION(GinPerfPutSignal); break;
  }
#undef LAUNCH_GIN_OPERATION
#undef LAUNCH_GIN_IMPL
}

static void launchGinRmaPerfKernel(musaStream_t stream, mcclWindow_t sendWindow,
                                   mcclWindow_t recvWindow, mcclWindow_t signalWindow,
                                   size_t bytes, int iterations,
                                   GinPerfOperation operation, GinPerfScope scope,
                                   bool pingPong, bool bidirectional, bool bandwidth,
                                   bool threadSpecialized, int ctas, bool useVA,
                                   bool ringOnly, GinPerfSignalStrength signalStrength,
                                   struct mcclDevComm devComm) {
#define LAUNCH_GIN_STRENGTH(Strength)                                                \
  launchGinRmaPerfKernelForStrength<Strength>(                                       \
      stream, sendWindow, recvWindow, signalWindow, bytes, iterations, operation,    \
      scope, pingPong, bidirectional, bandwidth, threadSpecialized, ctas, useVA,      \
      ringOnly, devComm)
  switch (signalStrength) {
    case GinPerfSignalLegacy: LAUNCH_GIN_STRENGTH(GinPerfSignalLegacy); break;
    case GinPerfSignalStrong: LAUNCH_GIN_STRENGTH(GinPerfSignalStrong); break;
    case GinPerfSignalWeak: LAUNCH_GIN_STRENGTH(GinPerfSignalWeak); break;
  }
#undef LAUNCH_GIN_STRENGTH
}

static bool validatePayload(const uint8_t* data, size_t bytes, int sourceRank,
                            GinPerfOperation operation, GinPerfScope scope) {
  if (operation == GinPerfSignal) return true;
  if (operation == GinPerfPutValue) {
    (void)scope;
    for (size_t offset = 0; offset < bytes; offset += sizeof(uint32_t)) {
      if (*reinterpret_cast<const uint32_t*>(data + offset) !=
          static_cast<uint32_t>(sourceRank + 1))
        return false;
    }
    return true;
  }
  const uint8_t expected = static_cast<uint8_t>(sourceRank + 1);
  for (size_t i = 0; i < bytes; ++i) {
    if (data[i] != expected) return false;
  }
  return true;
}

static bool runGinMultiCtaTest(musaStream_t stream, mcclWindow_t sendWindow,
                               mcclWindow_t recvWindow, void* recvBuffer,
                               uint8_t* hostBuffer, size_t bytes, int rank,
                               bool ringOnly, struct mcclDevComm devComm) {
  constexpr int queueDepth = 128;
  constexpr int wraps[] = {31, 32};
  constexpr int deltas[] = {-1, 1};
  constexpr int ctas[] = {1, 4};
  constexpr GinPerfOperation operations[] = {GinPerfPut, GinPerfGet};

  int phases = 0;
  bool success = true;
  for (GinPerfOperation operation : operations) {
    const int validatorRank = operation == GinPerfPut ? 1 : 0;
    const int sourceRank = operation == GinPerfPut ? 0 : 1;
    for (int ctaCount : ctas) {
      for (int wrap : wraps) {
        for (int delta : deltas) {
          const int iterations = queueDepth * wrap / ctaCount + delta;
          ++phases;

          util_barrier_all();
          MUSACHECK(musaMemsetAsync(recvBuffer, 0, bytes, stream));
          MUSACHECK(musaStreamSynchronize(stream));
          util_barrier_all();

          if (rank == 0) {
            launchGinRmaPerfKernel(stream, sendWindow, recvWindow, nullptr, bytes,
                                   iterations, operation, GinPerfScopeThread, false,
                                   false, true, false, ctaCount, false, ringOnly,
                                   GinPerfSignalLegacy, devComm);
          }
          MUSACHECK(musaStreamSynchronize(stream));
          util_barrier_all();

          int valid = 1;
          if (rank == validatorRank) {
            MUSACHECK(musaMemcpy(hostBuffer, recvBuffer, bytes, musaMemcpyDeviceToHost));
            valid = validatePayload(hostBuffer, bytes, sourceRank, operation,
                                    GinPerfScopeThread)
                        ? 1
                        : 0;
          }
          mcclUniqueId validationMessage = {};
          if (rank == validatorRank) {
            memcpy(&validationMessage, &valid, sizeof(valid));
          }
          util_broadcast(validatorRank, rank, &validationMessage);
          memcpy(&valid, &validationMessage, sizeof(valid));
          success = success && valid != 0;
          util_barrier_all();
        }
      }
    }
  }

  constexpr int expectedPhases = 16;
  success = success && phases == expectedPhases;
  if (rank == 0) {
    printf("GIN_PERF_VALIDATION rank=0 case=gin_multi_cta_test bytes=%zu valid=%d\n", bytes,
           success ? 1 : 0);
    if (success) {
      printf("GIN_MULTI_CTA_TEST_PASS phases=%d queue_depth=%d ctas=1,4 wraps=31,32 "
             "deltas=-1,1 operations=put,get\n",
             phases, queueDepth);
    } else {
      fprintf(stderr, "GIN_MULTI_CTA_TEST_FAIL phases=%d\n", phases);
    }
  }
  return success;
}

static void* runGinPerf(int rank, int nranks, int localDevice, int devicesPerRank) {
  (void)devicesPerRank;
  mcclComm_t comm;
  mcclUniqueId uniqueId;
  if (rank == 0) MCCLCHECK(mcclGetUniqueId(&uniqueId));
  util_broadcast(0, rank, &uniqueId);
  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, nranks, uniqueId, rank));

  mcclCommProperties properties = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &properties));
  if (!properties.deviceApiSupport ||
      (properties.ginType != MCCL_GIN_TYPE_GDAKI &&
       properties.ginType != MCCL_GIN_TYPE_PROXY)) {
    fprintf(stderr, "rank %d: required GIN backend is unavailable (ginType=%d)\n", rank,
            static_cast<int>(properties.ginType));
    return reinterpret_cast<void*>(1);
  }
  const char* perfPath = ginPerfPath(properties.ginType);
  if (options.multiCtaTest) {
    const char* qpDepth = getenv("MCCL_GIN_GDAKI_QP_DEPTH");
    const char* reliableDb = getenv("MCCL_GDAKI_USE_RELIABLE_DB");
    const char* nicHandler = getenv("MCCL_GIN_GDAKI_NIC_HANDLER");
    const char* crossNic = getenv("MCCL_CROSS_NIC");
    if (nranks != 2 || qpDepth == nullptr || atoi(qpDepth) != 128 ||
        reliableDb == nullptr || strcmp(reliableDb, "2") != 0 ||
        nicHandler == nullptr || strcmp(nicHandler, "0") != 0 ||
        crossNic == nullptr || strcmp(crossNic, "1") != 0) {
      fprintf(stderr,
              "gin_multi_cta_test requires two ranks and MCCL_GIN_GDAKI_QP_DEPTH=128, "
              "MCCL_GDAKI_USE_RELIABLE_DB=2, MCCL_GIN_GDAKI_NIC_HANDLER=0, "
              "MCCL_CROSS_NIC=1\n");
      return reinterpret_cast<void*>(1);
    }
  }
  if (options.pingPong && nranks != 2) {
    fprintf(stderr, "%s requires exactly two ranks\n", options.caseName);
    return reinterpret_cast<void*>(1);
  }
  if ((isBandwidthCase() || isOneWayLatencyCase()) && nranks != 2) {
    fprintf(stderr, "%s requires exactly two ranks to match the MTSHMEM perftest semantics\n",
            options.caseName);
    return reinterpret_cast<void*>(1);
  }
  if (options.bidirectional && nranks > 2) {
    fprintf(stderr,
            "multi-peer bidirectional GIN traffic is not supported by this benchmark yet\n");
    return reinterpret_cast<void*>(1);
  }

  uint8_t* hostBuffer = static_cast<uint8_t*>(malloc(options.maxBytes));
  void* sendBuffer;
  void* recvBuffer;
  void* signalBuffer = nullptr;
  mcclWindow_t sendWindow, recvWindow;
  mcclWindow_t signalWindow = nullptr;
  printf("rank %d: allocating send buffer (%zu bytes)\n", rank, options.maxBytes);
  MCCLCHECK(mcclMemAlloc(&sendBuffer, options.maxBytes));
  printf("rank %d: allocating receive buffer (%zu bytes)\n", rank, options.maxBytes);
  MCCLCHECK(mcclMemAlloc(&recvBuffer, options.maxBytes));
  printf("rank %d: registering GIN windows\n", rank);
  MCCLCHECK(mcclCommWindowRegister(comm, sendBuffer, options.maxBytes, &sendWindow,
                                   MCCL_WIN_COLL_SYMMETRIC));
  printf("rank %d: send window registered\n", rank);
  MCCLCHECK(mcclCommWindowRegister(comm, recvBuffer, options.maxBytes, &recvWindow,
                                   MCCL_WIN_COLL_SYMMETRIC));
  printf("rank %d: receive window registered\n", rank);

  // VA signals live in a caller-owned symmetric window, one 64-bit slot per CTA; the
  // slotted path instead uses MCCL's internal signal pool and needs no window here.
  if (options.vaSignal) {
    const size_t signalBytes = static_cast<size_t>(options.ctas) * sizeof(uint64_t);
    MCCLCHECK(mcclMemAlloc(&signalBuffer, signalBytes));
    MUSACHECK(musaMemset(signalBuffer, 0, signalBytes));
    MCCLCHECK(mcclCommWindowRegister(comm, signalBuffer, signalBytes, &signalWindow,
                                     MCCL_WIN_COLL_SYMMETRIC));
    printf("rank %d: VA signal window registered (%zu bytes)\n", rank, signalBytes);
  }

  memset(hostBuffer, rank + 1, options.maxBytes);
  MUSACHECK(musaMemcpy(sendBuffer, hostBuffer, options.maxBytes, musaMemcpyHostToDevice));
  printf("rank %d: source payload initialized\n", rank);

  mcclDevComm devComm;
  mcclDevCommRequirements requirements = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  requirements.worldGinBarrierCount = options.ctas;
  requirements.ginSignalCount = options.ctas;
  requirements.ginConnectionType = MCCL_GIN_CONNECTION_FULL;
  requirements.ginStrongSignalsRequired = options.signalStrength != GinPerfSignalWeak;
  MCCLCHECK(mcclDevCommCreate(comm, &requirements, &devComm));
  printf("rank %d: device communicator created\n", rank);

  mcclGinSubmissionMode_t submissionMode = MCCL_GIN_SUBMISSION_MODE_AUTO;
  if (properties.ginType == MCCL_GIN_TYPE_GDAKI) {
    MCCLCHECK(mcclGinQuerySubmissionMode(comm, 0, &submissionMode));
  }
  const bool ringOnly = submissionMode == MCCL_GIN_SUBMISSION_MODE_RING_ONLY;

  musaStream_t stream;
  musaEvent_t start, stop;
  int* deviceValidation = nullptr;
  MUSACHECK(musaStreamCreate(&stream));
  MUSACHECK(musaEventCreate(&start));
  MUSACHECK(musaEventCreate(&stop));
  if (options.operation == GinPerfGet)
    MUSACHECK(musaMalloc(&deviceValidation,
                         GinPerfDeviceValidationThreads * sizeof(*deviceValidation)));

  bool success = true;
  if (options.multiCtaTest) {
    success = runGinMultiCtaTest(stream, sendWindow, recvWindow, recvBuffer, hostBuffer,
                                 options.minBytes, rank, ringOnly, devComm);
  } else {
    const bool bandwidth = isBandwidthCase();
    const bool oneWayLatency = isOneWayLatencyCase();
    const bool threadSpecialized = isThreadSpecializedCase();
    const bool standardOneWay = bandwidth || oneWayLatency;
    const bool activeRank = !standardOneWay || options.bidirectional || rank == 0;
    for (size_t bytes = options.minBytes; bytes <= options.maxBytes;) {
#if MCCL_DEVICE_GIN_GDAKI_ENABLE_PERF_COUNTERS
      resetPerfCounters();
#endif
      MUSACHECK(musaMemsetAsync(recvBuffer, 0, bytes, stream));
      MUSACHECK(musaStreamSynchronize(stream));
      const size_t unit = options.operation == GinPerfPutValue ? sizeof(uint32_t) : 1;
      const int usableCtas = static_cast<int>(std::max<size_t>(
          1, std::min<size_t>(options.ctas, std::max<size_t>(1, bytes / unit))));
      util_barrier_all();
      if (options.warmup > 0) {
        if (activeRank)
          launchGinRmaPerfKernel(stream, sendWindow, recvWindow, signalWindow, bytes,
                                 options.warmup, options.operation, options.scope,
                                 options.pingPong, options.bidirectional, bandwidth,
                                 threadSpecialized, usableCtas, options.vaSignal, ringOnly,
                                 options.signalStrength, devComm);
        if (activeRank) MUSACHECK(musaStreamSynchronize(stream));
      }
      util_barrier_all();
      std::vector<double> latencySamples;
      latencySamples.reserve(options.rounds);
      for (int round = 0; round < options.rounds; ++round) {
        util_barrier_all();
        if (activeRank) {
          MUSACHECK(musaEventRecord(start, stream));
          launchGinRmaPerfKernel(stream, sendWindow, recvWindow, signalWindow, bytes,
                                 options.iterations, options.operation, options.scope,
                                 options.pingPong, options.bidirectional, bandwidth,
                                 threadSpecialized, usableCtas, options.vaSignal, ringOnly,
                                 options.signalStrength, devComm);
          MUSACHECK(musaEventRecord(stop, stream));
          MUSACHECK(musaEventSynchronize(stop));

          float elapsedMs = 0.0f;
          MUSACHECK(musaEventElapsedTime(&elapsedMs, start, stop));
          const double operationsPerIteration = options.pingPong ? 2.0 : 1.0;
          latencySamples.push_back(elapsedMs * 1000.0 /
                                   (options.iterations * operationsPerIteration));
        }
        util_barrier_all();
      }
      std::sort(latencySamples.begin(), latencySamples.end());
      const bool getOperation = options.operation == GinPerfGet;
      bool deviceConsumerValid = true;
      if (getOperation) {
        util_barrier_all();
        if (rank == 0) {
          MUSACHECK(musaMemsetAsync(recvBuffer, 0, bytes, stream));
          if (ringOnly) {
            GinRmaGetDeviceConsumeKernel<true>
                <<<1, GinPerfDeviceValidationThreads, 0, stream>>>(
                    sendWindow, recvWindow, static_cast<const uint8_t*>(recvBuffer), bytes,
                    static_cast<uint8_t>(2), deviceValidation, devComm);
          } else {
            GinRmaGetDeviceConsumeKernel<false>
                <<<1, GinPerfDeviceValidationThreads, 0, stream>>>(
                    sendWindow, recvWindow, static_cast<const uint8_t*>(recvBuffer), bytes,
                    static_cast<uint8_t>(2), deviceValidation, devComm);
          }
          MUSACHECK(musaStreamSynchronize(stream));
          int hostValidation[GinPerfDeviceValidationThreads];
          MUSACHECK(musaMemcpy(hostValidation, deviceValidation, sizeof(hostValidation),
                               musaMemcpyDeviceToHost));
          for (int value : hostValidation) deviceConsumerValid = deviceConsumerValid && value != 0;
          printf("GIN_PERF_DEVICE_CONSUMER rank=%d case=%s bytes=%zu valid=%d\n", rank,
                 options.caseName, bytes, deviceConsumerValid ? 1 : 0);
        }
        util_barrier_all();
      }
      const bool shouldValidate = !standardOneWay || options.bidirectional ||
                                  rank == (getOperation ? 0 : 1);
      bool valid = true;
      if (shouldValidate) {
        MUSACHECK(musaMemcpy(hostBuffer, recvBuffer, bytes, musaMemcpyDeviceToHost));
        const int sourceRank = standardOneWay && !options.bidirectional
                                   ? (getOperation ? 1 : 0)
                                   : (rank + nranks - 1) % nranks;
        valid = validatePayload(hostBuffer, bytes, sourceRank, options.operation, options.scope);
        printf("GIN_PERF_VALIDATION rank=%d case=%s bytes=%zu valid=%d\n", rank,
               options.caseName, bytes, valid ? 1 : 0);
      }
      valid = valid && deviceConsumerValid;
      success = success && valid;

      if (rank == 0) {
        const double transferred = options.operation == GinPerfSignal ? 0.0 : bytes;
        printf("MCCL_GIN_PERF_CONFIG case=%s bytes=%zu ctas=%d threads=%d traffic=%s "
               "completion=%s thread_specialized=%d specialized_callers=%d "
               "specialized_stride=%d warp_cooperative_wqe=%d signal_strength=%s\n",
               options.caseName, bytes, usableCtas, options.threads,
               options.bidirectional ? "bidirectional" :
               (standardOneWay ? (getOperation ? "rank0_get_from_rank1" : "rank0_to_rank1")
                               : "ring"),
               bandwidth ? "batched_final_flush" :
               (options.pingPong ? "signal_handshake" : "per_iteration_flush"),
               threadSpecialized ? 1 : 0, MCCL_GIN_PERF_SPECIALIZED_CALLERS,
               MCCL_GIN_PERF_SPECIALIZED_STRIDE, MCCL_GIN_GDAKI_WARP_COOPERATIVE_WQE,
               options.signalStrengthName);
        ginPerfPrintResult("device_pt2pt", options.caseName, perfPath, options.scopeName,
                           options.dtypeName, bytes, latencySamples, transferred, valid);
      }
#if MCCL_DEVICE_GIN_GDAKI_ENABLE_PERF_COUNTERS
      printPerfCounters(rank, bytes);
#endif
      if (bytes == options.maxBytes) break;
      bytes = std::min(options.maxBytes, bytes * 2);
    }
  }

  MUSACHECK(musaEventDestroy(start));
  MUSACHECK(musaEventDestroy(stop));
  MUSACHECK(musaStreamDestroy(stream));
  if (deviceValidation != nullptr) MUSACHECK(musaFree(deviceValidation));
  MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
  MCCLCHECK(mcclCommWindowDeregister(comm, sendWindow));
  MCCLCHECK(mcclCommWindowDeregister(comm, recvWindow));
  if (signalWindow != nullptr) MCCLCHECK(mcclCommWindowDeregister(comm, signalWindow));
  MCCLCHECK(mcclMemFree(sendBuffer));
  MCCLCHECK(mcclMemFree(recvBuffer));
  if (signalBuffer != nullptr) MCCLCHECK(mcclMemFree(signalBuffer));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));
  free(hostBuffer);
  return success ? nullptr : reinterpret_cast<void*>(1);
}

int main(int argc, char** argv) {
  if (!parseOptions(argc, argv)) {
    usage(argv[0]);
    return 2;
  }
  return run_example(argc, argv, runGinPerf);
}
