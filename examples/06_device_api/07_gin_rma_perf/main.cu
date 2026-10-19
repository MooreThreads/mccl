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
#include <vector>

#ifndef MCCL_GIN_PERF_MAX_CTA_COUNT
#define MCCL_GIN_PERF_MAX_CTA_COUNT 32
#endif

#define MCCL_GIN_PERF_DEFAULT_CTA_COUNT 4
#define MCCL_GIN_PERF_THREADS 256
#ifndef MCCL_GIN_PERF_SPECIALIZED_CALLERS
#define MCCL_GIN_PERF_SPECIALIZED_CALLERS 4
#endif

enum GinPerfOperation {
  GinPerfPut,
  GinPerfPutValue,
  GinPerfSignal,
  GinPerfPutSignal,
};

enum GinPerfScope {
  GinPerfScopeThread,
  GinPerfScopeWarp,
  GinPerfScopeBlock,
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
  bool ctasExplicit = false;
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
          "[--dtype int32] [-o put|put_value|signal|put_signal] "
          "[-s thread|warp|block]\n",
          program);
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
  if (strcmp(value, "put_latency") == 0 || strcmp(value, "put_bw") == 0 ||
      strcmp(value, "deepep_put_latency") == 0) {
    return parseOperation("put");
  }
  if (strcmp(value, "put_ping_pong_latency") == 0) {
    options.pingPong = true;
    return parseOperation("put");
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
  if (strcmp(value, "put") == 0 || strcmp(value, "put_value") == 0 ||
      strcmp(value, "signal") == 0 || strcmp(value, "put_signal") == 0) {
    return parseOperation(value);
  }
  return false;
}

static bool isBandwidthCase() {
  return strcmp(options.caseName, "put_bw") == 0 || strcmp(options.caseName, "p_bw") == 0;
}

static bool isOneWayLatencyCase() {
  return strcmp(options.caseName, "put_latency") == 0 ||
         strcmp(options.caseName, "p_latency") == 0;
}

static bool isThreadSpecializedCase() {
  return strcmp(options.caseName, "deepep_put_latency") == 0;
}

static bool parseOptions(int argc, char** argv) {
  static struct option longOptions[] = {
      {"case", required_argument, nullptr, 1000},
      {"scope", required_argument, nullptr, 's'},
      {"bidir", no_argument, nullptr, 1001},
      {"dtype", required_argument, nullptr, 1002},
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

template <typename Coop>
MCCL_DEVICE_INLINE void ginPerfSubmit(mcclGin gin, Coop coop, mcclTeam team, int peer,
                                      mcclWindow_t sendWindow, mcclWindow_t recvWindow,
                                      size_t begin, size_t length, GinPerfOperation operation,
                                      int signalId, uint32_t value, bool signalCompletion) {
  if (operation == GinPerfPut) {
    if (signalCompletion) {
      gin.put(team, peer, recvWindow, begin, sendWindow, begin, length,
              mcclGin_SignalInc{static_cast<mcclGinSignal_t>(signalId)}, mcclGin_None{}, coop);
    } else {
      gin.put(team, peer, recvWindow, begin, sendWindow, begin, length, mcclGin_None{},
              mcclGin_None{}, coop);
    }
  } else if (operation == GinPerfPutValue) {
    const size_t end = begin + length;
    for (size_t offset = begin; offset < end; offset += sizeof(uint32_t)) {
      const bool finalValue = offset + sizeof(uint32_t) == end;
      if (signalCompletion && finalValue) {
        gin.putValue<uint32_t>(team, peer, recvWindow, offset, value,
                               mcclGin_SignalInc{static_cast<mcclGinSignal_t>(signalId)}, coop);
      } else {
        gin.putValue<uint32_t>(team, peer, recvWindow, offset, value, mcclGin_None{}, coop);
      }
    }
  } else if (operation == GinPerfSignal) {
    gin.signal(team, peer, mcclGin_SignalInc{static_cast<mcclGinSignal_t>(signalId)}, coop);
  } else {
    gin.put(team, peer, recvWindow, begin, sendWindow, begin, length,
            mcclGin_SignalInc{static_cast<mcclGinSignal_t>(signalId)}, mcclGin_None{}, coop);
  }
}

template <GinPerfScope Scope>
MCCL_DEVICE_INLINE void ginPerfSubmitScope(mcclGin gin, mcclTeam team, int peer,
                                           mcclWindow_t sendWindow, mcclWindow_t recvWindow,
                                           size_t begin, size_t length,
                                           GinPerfOperation operation, int signalId,
                                           uint32_t value, bool signalCompletion) {
  if constexpr (Scope == GinPerfScopeThread) {
    if (threadIdx.x == 0)
      ginPerfSubmit(gin, mcclCoopThread(), team, peer, sendWindow, recvWindow, begin, length,
                    operation, signalId, value, signalCompletion);
  } else if constexpr (Scope == GinPerfScopeWarp) {
    if (threadIdx.x < warpSize)
      ginPerfSubmit(gin, mcclCoopWarp(), team, peer, sendWindow, recvWindow, begin, length,
                    operation, signalId, value, signalCompletion);
  } else {
    ginPerfSubmit(gin, mcclCoopCta(), team, peer, sendWindow, recvWindow, begin, length,
                  operation, signalId, value, signalCompletion);
  }
}

template <GinPerfScope Scope>
__global__ void GinRmaOneWayKernel(mcclWindow_t sendWindow, mcclWindow_t recvWindow,
                                   size_t bytes, int iterations, GinPerfOperation operation,
                                   bool bandwidth, struct mcclDevComm devComm) {
  mcclGin gin {devComm, 0};
  const mcclTeam world = mcclTeamWorld(devComm);
  const int peer = 1 - devComm.rank;
  const size_t unit = operation == GinPerfPutValue ? sizeof(uint32_t) : 1;
  const size_t elements = bytes / unit;
  const size_t first = bandwidth ? elements * blockIdx.x / gridDim.x : 0;
  const size_t last = bandwidth ? elements * (blockIdx.x + 1) / gridDim.x : elements;
  const size_t begin = first * unit;
  const size_t length = (last - first) * unit;
  const uint32_t value = static_cast<uint32_t>(devComm.rank + 1);

  if (length != 0) {
    for (int iteration = 0; iteration < iterations; ++iteration) {
      ginPerfSubmitScope<Scope>(gin, world, peer, sendWindow, recvWindow, begin, length,
                                operation, 0, value, false);
      if (!bandwidth) gin.flush(mcclCoopCta());
    }
  }
  if (bandwidth) gin.flush(mcclCoopCta());
}

template <GinPerfScope Scope>
__global__ void GinRmaPingPongKernel(mcclWindow_t sendWindow, mcclWindow_t recvWindow,
                                     size_t bytes, int iterations,
                                     GinPerfOperation operation, struct mcclDevComm devComm) {
  mcclGin gin {devComm, 0};
  mcclGinBarrierSession<mcclCoopCta> barrier {
      mcclCoopCta(), gin, mcclTeamTagWorld(), blockIdx.x};
  const uint64_t initialSignal = gin.readSignal(blockIdx.x);
  const mcclTeam world = mcclTeamWorld(devComm);
  const uint32_t value = static_cast<uint32_t>(devComm.rank + 1);

  barrier.sync(mcclCoopCta(), musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);
  for (int iteration = 0; iteration < iterations; ++iteration) {
    for (int sender = 0; sender < 2; ++sender) {
      if (devComm.rank == sender) {
        ginPerfSubmitScope<Scope>(gin, world, 1 - sender, sendWindow, recvWindow, 0, bytes,
                                  operation, blockIdx.x, value, true);
        gin.flush(mcclCoopCta());
      } else {
        gin.waitSignal(mcclCoopCta(), blockIdx.x,
                       initialSignal + static_cast<uint64_t>(iteration + 1));
      }
    }
  }
}

__global__ void GinRmaThreadSpecializedKernel(mcclWindow_t sendWindow,
                                              mcclWindow_t recvWindow, size_t bytes,
                                              int iterations, struct mcclDevComm devComm) {
  mcclGin gin {devComm, 0};
  mcclGinBarrierSession<mcclCoopCta> barrier {
      mcclCoopCta(), gin, mcclTeamTagWorld(), blockIdx.x};
  const int peer = (devComm.rank + 1) % devComm.nRanks;
  const int lane = threadIdx.x & (warpSize - 1);
  const int callerCount = static_cast<int>(
      bytes < MCCL_GIN_PERF_SPECIALIZED_CALLERS ? bytes : MCCL_GIN_PERF_SPECIALIZED_CALLERS);
  const bool caller = threadIdx.x < warpSize && lane < callerCount;
  const mcclTeam world = mcclTeamWorld(devComm);

  barrier.sync(mcclCoopCta(), musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);
  for (int iteration = 0; iteration < iterations; ++iteration) {
    if (caller) {
      const size_t begin = bytes * lane / callerCount;
      const size_t end = bytes * (lane + 1) / callerCount;
      ginPerfSubmit(gin, mcclCoopThread(), world, peer, sendWindow, recvWindow, begin,
                    end - begin, GinPerfPut, blockIdx.x, devComm.rank + 1, false);
    }
    gin.flush(mcclCoopCta());
    barrier.sync(mcclCoopCta(), musa::memory_order_acq_rel, mcclGinFenceLevel::Relaxed);
  }
}

static void launchGinRmaPerfKernel(musaStream_t stream, mcclWindow_t sendWindow,
                                   mcclWindow_t recvWindow, size_t bytes, int iterations,
                                   GinPerfOperation operation, GinPerfScope scope,
                                   bool pingPong, bool bidirectional,
                                   bool bandwidth, bool threadSpecialized,
                                   int ctas, struct mcclDevComm devComm) {
  (void)bidirectional;
  if (threadSpecialized) {
    GinRmaThreadSpecializedKernel<<<ctas, options.threads, 0, stream>>>(
        sendWindow, recvWindow, bytes, iterations, devComm);
    return;
  }
#define LAUNCH_GIN_PERF(ScopeName)                                                   \
  do {                                                                               \
    if (pingPong) {                                                                  \
      GinRmaPingPongKernel<ScopeName><<<ctas, options.threads, 0, stream>>>(         \
          sendWindow, recvWindow, bytes, iterations, operation, devComm);            \
    } else {                                                                         \
      GinRmaOneWayKernel<ScopeName><<<ctas, options.threads, 0, stream>>>(           \
          sendWindow, recvWindow, bytes, iterations, operation, bandwidth, devComm); \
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
  mcclWindow_t sendWindow, recvWindow;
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

  memset(hostBuffer, rank + 1, options.maxBytes);
  MUSACHECK(musaMemcpy(sendBuffer, hostBuffer, options.maxBytes, musaMemcpyHostToDevice));
  printf("rank %d: source payload initialized\n", rank);

  mcclDevComm devComm;
  mcclDevCommRequirements requirements = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  requirements.worldGinBarrierCount = options.ctas;
  requirements.ginSignalCount = options.ctas;
  requirements.ginConnectionType = MCCL_GIN_CONNECTION_FULL;
  MCCLCHECK(mcclDevCommCreate(comm, &requirements, &devComm));
  printf("rank %d: device communicator created\n", rank);

  musaStream_t stream;
  musaEvent_t start, stop;
  MUSACHECK(musaStreamCreate(&stream));
  MUSACHECK(musaEventCreate(&start));
  MUSACHECK(musaEventCreate(&stop));

  bool success = true;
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
        launchGinRmaPerfKernel(stream, sendWindow, recvWindow, bytes, options.warmup,
                               options.operation, options.scope, options.pingPong,
                               options.bidirectional, bandwidth, threadSpecialized,
                               usableCtas, devComm);
      if (activeRank) MUSACHECK(musaStreamSynchronize(stream));
    }
    util_barrier_all();
    std::vector<double> latencySamples;
    latencySamples.reserve(options.rounds);
    for (int round = 0; round < options.rounds; ++round) {
      util_barrier_all();
      if (activeRank) {
        MUSACHECK(musaEventRecord(start, stream));
        launchGinRmaPerfKernel(stream, sendWindow, recvWindow, bytes, options.iterations,
                               options.operation, options.scope, options.pingPong,
                               options.bidirectional, bandwidth, threadSpecialized,
                               usableCtas, devComm);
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
    const bool shouldValidate = !standardOneWay || options.bidirectional || rank == 1;
    bool valid = true;
    if (shouldValidate) {
      MUSACHECK(musaMemcpy(hostBuffer, recvBuffer, bytes, musaMemcpyDeviceToHost));
      const int sourceRank = standardOneWay && !options.bidirectional
                                 ? 0
                                 : (rank + nranks - 1) % nranks;
      valid = validatePayload(hostBuffer, bytes, sourceRank, options.operation, options.scope);
      printf("GIN_PERF_VALIDATION rank=%d case=%s bytes=%zu valid=%d\n", rank,
             options.caseName, bytes, valid ? 1 : 0);
    }
    success = success && valid;

    if (rank == 0) {
      const double transferred = options.operation == GinPerfSignal ? 0.0 : bytes;
      printf("MCCL_GIN_PERF_CONFIG case=%s bytes=%zu ctas=%d threads=%d traffic=%s "
             "completion=%s\n",
             options.caseName, bytes, usableCtas, options.threads,
             options.bidirectional ? "bidirectional" :
             (standardOneWay ? "rank0_to_rank1" : "ring"),
             bandwidth ? "batched_final_flush" :
             (options.pingPong ? "signal_handshake" : "per_iteration_flush"));
      ginPerfPrintResult("device_pt2pt", options.caseName, perfPath, options.scopeName,
                         options.dtypeName, bytes, latencySamples, transferred, valid);
    }
#if MCCL_DEVICE_GIN_GDAKI_ENABLE_PERF_COUNTERS
    printPerfCounters(rank, bytes);
#endif
    if (bytes == options.maxBytes) break;
    bytes = std::min(options.maxBytes, bytes * 2);
  }

  MUSACHECK(musaEventDestroy(start));
  MUSACHECK(musaEventDestroy(stop));
  MUSACHECK(musaStreamDestroy(stream));
  MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
  MCCLCHECK(mcclCommWindowDeregister(comm, sendWindow));
  MCCLCHECK(mcclCommWindowDeregister(comm, recvWindow));
  MCCLCHECK(mcclMemFree(sendBuffer));
  MCCLCHECK(mcclMemFree(recvBuffer));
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
