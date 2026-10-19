/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gin_perf_common.h"
#include "mccl.h"
#include "mccl_device.h"
#include "musa_runtime.h"
#include "utils.h"

#include <getopt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

enum GinCollectiveCase { GinAlltoall, GinBroadcast, GinFcollect, GinBarrier, GinSync };

struct GinCollectiveOptions : GinPerfCommonOptions {
  GinCollectiveCase operation = GinAlltoall;
  GinCollectiveOptions() {
    ctas = 1;
    scopeName = "block";
  }
};

static GinCollectiveOptions options;

static const char* ginPerfPath(mcclGinType_t ginType) {
  if (ginType == MCCL_GIN_TYPE_PROXY) return "gin_proxy";
  if (ginType == MCCL_GIN_TYPE_GDAKI) {
    const char* handler = getenv("MCCL_GIN_GDAKI_NIC_HANDLER");
    return handler != nullptr && strcmp(handler, "1") == 0 ? "gin_gdaki_proxy" : "gdaki";
  }
  return "unsupported";
}

static bool parseCase(const char* name) {
  options.caseName = name;
  if (strcmp(name, "alltoall") == 0) options.operation = GinAlltoall;
  else if (strcmp(name, "broadcast") == 0 || strcmp(name, "bcast") == 0)
    options.operation = GinBroadcast;
  else if (strcmp(name, "fcollect") == 0) options.operation = GinFcollect;
  else if (strcmp(name, "barrier") == 0) options.operation = GinBarrier;
  else if (strcmp(name, "sync") == 0) options.operation = GinSync;
  else return false;
  return true;
}

static bool parseOptions(int argc, char** argv) {
  static struct option longOptions[] = {
      {"case", required_argument, nullptr, 1000},
      {"scope", required_argument, nullptr, 1001},
      {"bidir", no_argument, nullptr, 1002},
      {"dtype", required_argument, nullptr, 1003},
      {nullptr, 0, nullptr, 0},
  };
  int opt;
  while ((opt = getopt_long(argc, argv, "b:e:w:n:r:t:c:h", longOptions, nullptr)) != -1) {
    switch (opt) {
      case 'b': if (!ginPerfParseSize(optarg, &options.minBytes)) return false; break;
      case 'e': if (!ginPerfParseSize(optarg, &options.maxBytes)) return false; break;
      case 'w': options.warmup = atoi(optarg); break;
      case 'n': options.iterations = atoi(optarg); break;
      case 'r': options.rounds = atoi(optarg); break;
      case 't': options.threads = atoi(optarg); break;
      case 'c': options.ctas = atoi(optarg); break;
      case 1000: if (!parseCase(optarg)) return false; break;
      case 1001:
        if (strcmp(optarg, "block") != 0) return false;
        options.scopeName = optarg;
        break;
      case 1002: options.bidirectional = true; break;
      case 1003:
        if (strcmp(optarg, "int32") != 0) return false;
        options.dtypeName = optarg;
        break;
      default: return false;
    }
  }
  return options.caseName != nullptr && ginPerfValidCommonOptions(options) && options.ctas == 1;
}

__device__ void copyLocal(uint8_t* destination, const uint8_t* source, size_t bytes) {
  for (size_t index = threadIdx.x; index < bytes; index += blockDim.x)
    destination[index] = source[index];
}

__global__ void GinCollectiveKernel(void* sendBuffer, void* recvBuffer,
                                    mcclWindow_t sendWindow, mcclWindow_t recvWindow,
                                    size_t bytes, int iterations, GinCollectiveCase operation,
                                    mcclDevComm devComm) {
  mcclGin gin{devComm, 0};
  mcclGinBarrierSession<mcclCoopCta> barrier{
      mcclCoopCta(), gin, mcclTeamTagWorld(), 0};
  const mcclTeam world = mcclTeamWorld(devComm);
  const uint64_t initialSignal = gin.readSignal(0);
  const int remoteSenders = devComm.nRanks - 1;

  barrier.sync(mcclCoopCta(), musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);
  for (int iteration = 0; iteration < iterations; ++iteration) {
    if (operation == GinBarrier || operation == GinSync) {
      barrier.sync(mcclCoopCta(), musa::memory_order_acq_rel,
                   mcclGinFenceLevel::Relaxed);
      continue;
    }

    if (operation == GinAlltoall) {
      copyLocal(static_cast<uint8_t*>(recvBuffer) + devComm.rank * bytes,
                static_cast<const uint8_t*>(sendBuffer) + devComm.rank * bytes, bytes);
      for (int peer = threadIdx.x; peer < devComm.nRanks; peer += blockDim.x) {
        if (peer == devComm.rank) continue;
        gin.put(world, peer, recvWindow, devComm.rank * bytes, sendWindow, peer * bytes, bytes,
                mcclGin_SignalInc{0});
      }
    } else if (operation == GinFcollect) {
      copyLocal(static_cast<uint8_t*>(recvBuffer) + devComm.rank * bytes,
                static_cast<const uint8_t*>(sendBuffer), bytes);
      for (int peer = threadIdx.x; peer < devComm.nRanks; peer += blockDim.x) {
        if (peer == devComm.rank) continue;
        gin.put(world, peer, recvWindow, devComm.rank * bytes, sendWindow, 0, bytes,
                mcclGin_SignalInc{0});
      }
    } else {
      if (devComm.rank == 0) {
        copyLocal(static_cast<uint8_t*>(recvBuffer),
                  static_cast<const uint8_t*>(sendBuffer), bytes);
        for (int peer = threadIdx.x; peer < devComm.nRanks; peer += blockDim.x) {
          if (peer == 0) continue;
          gin.put(world, peer, recvWindow, 0, sendWindow, 0, bytes,
                  mcclGin_SignalInc{0});
        }
      }
    }

    gin.flush(mcclCoopCta());
    if (operation == GinBroadcast) {
      if (devComm.rank != 0)
        gin.waitSignal(mcclCoopCta(), 0, initialSignal + iteration + 1);
    } else {
      gin.waitSignal(mcclCoopCta(), 0,
                     initialSignal + static_cast<uint64_t>(iteration + 1) * remoteSenders);
    }
    barrier.sync(mcclCoopCta(), musa::memory_order_acq_rel,
                 mcclGinFenceLevel::Relaxed);
  }
}

static bool validate(const uint8_t* data, size_t bytes, int rank, int nranks,
                     GinCollectiveCase operation) {
  if (operation == GinBarrier || operation == GinSync) return true;
  const int segments = operation == GinBroadcast ? 1 : nranks;
  for (int source = 0; source < segments; ++source) {
    const uint8_t expected = operation == GinBroadcast ? 1 : static_cast<uint8_t>(source + 1);
    for (size_t index = 0; index < bytes; ++index) {
      if (data[static_cast<size_t>(source) * bytes + index] != expected) {
        fprintf(stderr, "rank %d mismatch source=%d index=%zu got=%u expected=%u\n", rank,
                source, index, data[static_cast<size_t>(source) * bytes + index], expected);
        return false;
      }
    }
  }
  return true;
}

static void* runCollective(int rank, int nranks, int localDevice, int) {
  mcclUniqueId id;
  mcclComm_t comm;
  if (rank == 0) MCCLCHECK(mcclGetUniqueId(&id));
  util_broadcast(0, rank, &id);
  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, nranks, id, rank));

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

  const size_t segmentCount = options.operation == GinBroadcast ? 1 : nranks;
  const size_t allocationBytes = options.maxBytes * segmentCount;
  void* sendBuffer = nullptr;
  void* recvBuffer = nullptr;
  mcclWindow_t sendWindow = nullptr;
  mcclWindow_t recvWindow = nullptr;
  MCCLCHECK(mcclMemAlloc(&sendBuffer, allocationBytes));
  MCCLCHECK(mcclMemAlloc(&recvBuffer, allocationBytes));
  MCCLCHECK(mcclCommWindowRegister(comm, sendBuffer, allocationBytes, &sendWindow,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, recvBuffer, allocationBytes, &recvWindow,
                                   MCCL_WIN_COLL_SYMMETRIC));

  std::vector<uint8_t> host(allocationBytes, static_cast<uint8_t>(rank + 1));
  MUSACHECK(musaMemcpy(sendBuffer, host.data(), allocationBytes, musaMemcpyHostToDevice));
  musaStream_t stream;
  musaEvent_t start;
  musaEvent_t stop;
  MUSACHECK(musaStreamCreate(&stream));
  MUSACHECK(musaEventCreate(&start));
  MUSACHECK(musaEventCreate(&stop));

  mcclDevComm devComm;
  mcclDevCommRequirements requirements = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  requirements.worldGinBarrierCount = 1;
  requirements.ginSignalCount = 1;
  requirements.ginConnectionType = MCCL_GIN_CONNECTION_FULL;
  MCCLCHECK(mcclDevCommCreate(comm, &requirements, &devComm));

  bool success = true;
  for (size_t bytes : ginPerfSizeSweep(options.minBytes, options.maxBytes)) {
    MUSACHECK(musaMemsetAsync(recvBuffer, 0, allocationBytes, stream));
    if (options.warmup > 0)
      GinCollectiveKernel<<<1, options.threads, 0, stream>>>(
          sendBuffer, recvBuffer, sendWindow, recvWindow, bytes, options.warmup,
          options.operation, devComm);

    std::vector<double> samples;
    for (int round = 0; round < options.rounds; ++round) {
      MUSACHECK(musaEventRecord(start, stream));
      GinCollectiveKernel<<<1, options.threads, 0, stream>>>(
          sendBuffer, recvBuffer, sendWindow, recvWindow, bytes, options.iterations,
          options.operation, devComm);
      MUSACHECK(musaEventRecord(stop, stream));
      MUSACHECK(musaEventSynchronize(stop));
      float elapsedMs = 0.0f;
      MUSACHECK(musaEventElapsedTime(&elapsedMs, start, stop));
      samples.push_back(elapsedMs * 1000.0 / options.iterations);
    }

    const size_t verifyBytes = bytes * segmentCount;
    MUSACHECK(musaMemcpy(host.data(), recvBuffer, verifyBytes, musaMemcpyDeviceToHost));
    const bool valid = validate(host.data(), bytes, rank, nranks, options.operation);
    success = success && valid;
    if (rank == 0) {
      double transferred = options.operation == GinAlltoall || options.operation == GinFcollect
                               ? bytes * (nranks - 1)
                               : options.operation == GinBroadcast ? bytes * (nranks - 1) : 0.0;
      ginPerfPrintResult("device_collective", options.caseName, perfPath, "block",
                         options.dtypeName, bytes, samples, transferred, valid);
    }
    if (!valid) break;
  }

  MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
  MUSACHECK(musaEventDestroy(start));
  MUSACHECK(musaEventDestroy(stop));
  MUSACHECK(musaStreamDestroy(stream));
  MCCLCHECK(mcclCommWindowDeregister(comm, sendWindow));
  MCCLCHECK(mcclCommWindowDeregister(comm, recvWindow));
  MCCLCHECK(mcclMemFree(sendBuffer));
  MCCLCHECK(mcclMemFree(recvBuffer));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));
  return success ? nullptr : reinterpret_cast<void*>(1);
}

int main(int argc, char** argv) {
  if (!parseOptions(argc, argv)) {
    fprintf(stderr, "Usage: %s --case alltoall|broadcast|fcollect|barrier|sync "
                    "[-b bytes] [-e bytes] [-w warmup] [-n iterations] [-r rounds] "
                    "[-t threads] [-c 1]\n", argv[0]);
    return 2;
  }
  setenv("MCCL_GIN_TYPE", "3", 0);
  return run_example(argc, argv, runCollective);
}
