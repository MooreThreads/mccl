/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gin_perf_common.h"
#include "utils.h"

#include <getopt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

enum SymmetricCase { SymmetricAllGather, SymmetricReduceScatter };

struct SymmetricOptions : GinPerfCommonOptions {
  SymmetricCase operation = SymmetricAllGather;
  mcclDataType_t datatype = mcclInt32;
  size_t typeSize = sizeof(int32_t);
};

static SymmetricOptions options;

static bool parseCase(const char* name) {
  options.caseName = name;
  if (strcmp(name, "allgather") == 0 || strcmp(name, "fcollect") == 0)
    options.operation = SymmetricAllGather;
  else if (strcmp(name, "reducescatter") == 0)
    options.operation = SymmetricReduceScatter;
  else
    return false;
  return true;
}

static bool parseDtype(const char* name) {
  options.dtypeName = name;
  if (strcmp(name, "int32") == 0) {
    options.datatype = mcclInt32;
    options.typeSize = sizeof(int32_t);
  } else if (strcmp(name, "float") == 0) {
    options.datatype = mcclFloat;
    options.typeSize = sizeof(float);
  } else {
    return false;
  }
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
        if (strcmp(optarg, "host") != 0) return false;
        options.scopeName = optarg;
        break;
      case 1002: options.bidirectional = true; break;
      case 1003: if (!parseDtype(optarg)) return false; break;
      default: return false;
    }
  }
  return options.caseName != nullptr && ginPerfValidCommonOptions(options) &&
         options.minBytes % options.typeSize == 0 && options.maxBytes % options.typeSize == 0;
}

template <typename T>
static void fillValues(std::vector<uint8_t>* storage, int rank) {
  T* values = reinterpret_cast<T*>(storage->data());
  const size_t count = storage->size() / sizeof(T);
  for (size_t index = 0; index < count; ++index)
    values[index] = static_cast<T>((rank + 1) * 32 + index % 17);
}

template <typename T>
static bool validateValues(const std::vector<uint8_t>& storage, size_t elementsPerRank,
                           int rank, int nranks, SymmetricCase operation) {
  const T* values = reinterpret_cast<const T*>(storage.data());
  if (operation == SymmetricAllGather) {
    for (int source = 0; source < nranks; ++source)
      for (size_t index = 0; index < elementsPerRank; ++index) {
        const T expected = static_cast<T>((source + 1) * 32 + index % 17);
        const T got = values[static_cast<size_t>(source) * elementsPerRank + index];
        if (got != expected) {
          fprintf(stderr, "AllGather mismatch: rank=%d bytes=%zu source=%d index=%zu got=%g expected=%g\n",
                  rank, elementsPerRank * sizeof(T), source, index, double(got), double(expected));
          return false;
        }
      }
  } else {
    for (size_t index = 0; index < elementsPerRank; ++index) {
      const T expected = static_cast<T>(32 * nranks * (nranks + 1) / 2 +
          nranks * ((static_cast<size_t>(rank) * elementsPerRank + index) % 17));
      if (values[index] != expected) {
        fprintf(stderr, "ReduceScatter mismatch: rank=%d bytes=%zu index=%zu got=%g expected=%g\n",
                rank, elementsPerRank * sizeof(T), index, double(values[index]), double(expected));
        return false;
      }
    }
  }
  return true;
}

static void* runSymmetric(int rank, int nranks, int localDevice, int) {
  if (util_num_nodes() < 2) {
    if (rank == 0)
      fprintf(stderr, "GIN symmetric collective performance requires at least two nodes; "
                      "single-node fallback results are intentionally rejected\n");
    return reinterpret_cast<void*>(1);
  }
  mcclUniqueId id;
  mcclComm_t comm;
  if (rank == 0) MCCLCHECK(mcclGetUniqueId(&id));
  util_broadcast(0, rank, &id);
  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, nranks, id, rank));

  mcclCommProperties properties = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &properties));
  if (!properties.deviceApiSupport || properties.railedGinType != MCCL_GIN_TYPE_GDAKI) {
    fprintf(stderr, "rank %d: required rail GDAKI unavailable: deviceApiSupport=%d ginType=%d railedGinType=%d\n",
            rank, properties.deviceApiSupport, int(properties.ginType), int(properties.railedGinType));
    MCCLCHECK(mcclCommDestroy(comm));
    return reinterpret_cast<void*>(1);
  }

  const size_t sendFactor = options.operation == SymmetricReduceScatter ? nranks : 1;
  const size_t recvFactor = options.operation == SymmetricAllGather ? nranks : 1;
  GinPerfSymmetricBuffer send;
  GinPerfSymmetricBuffer recv;
  MCCLCHECK(ginPerfAllocateSymmetric(comm, options.maxBytes * sendFactor, &send));
  MCCLCHECK(ginPerfAllocateSymmetric(comm, options.maxBytes * recvFactor, &recv));
  std::vector<uint8_t> hostSend(options.maxBytes * sendFactor);
  std::vector<uint8_t> hostRecv(options.maxBytes * recvFactor);
  if (options.datatype == mcclFloat) fillValues<float>(&hostSend, rank);
  else fillValues<int32_t>(&hostSend, rank);
  MUSACHECK(musaMemcpy(send.pointer, hostSend.data(), hostSend.size(), musaMemcpyHostToDevice));

  musaStream_t stream;
  musaEvent_t start;
  musaEvent_t stop;
  MUSACHECK(musaStreamCreate(&stream));
  MUSACHECK(musaEventCreate(&start));
  MUSACHECK(musaEventCreate(&stop));

  bool success = true;
  for (size_t bytes : ginPerfSizeSweep(options.minBytes, options.maxBytes)) {
    const size_t count = bytes / options.typeSize;
    auto submit = [&](int iterations) {
      for (int iteration = 0; iteration < iterations; ++iteration) {
        if (options.operation == SymmetricAllGather)
          MCCLCHECK(mcclAllGather(send.pointer, recv.pointer, count, options.datatype, comm,
                                  stream));
        else
          MCCLCHECK(mcclReduceScatter(send.pointer, recv.pointer, count, options.datatype,
                                      mcclSum, comm, stream));
      }
    };

    MUSACHECK(musaMemsetAsync(recv.pointer, 0, bytes * recvFactor, stream));
    if (options.warmup > 0) submit(options.warmup);
    MUSACHECK(musaStreamSynchronize(stream));
    util_barrier_all();

    std::vector<double> samples;
    for (int round = 0; round < options.rounds; ++round) {
      MUSACHECK(musaEventRecord(start, stream));
      submit(options.iterations);
      MUSACHECK(musaEventRecord(stop, stream));
      MUSACHECK(musaEventSynchronize(stop));
      float elapsedMs = 0.0f;
      MUSACHECK(musaEventElapsedTime(&elapsedMs, start, stop));
      samples.push_back(elapsedMs * 1000.0 / options.iterations);
    }

    MUSACHECK(musaMemcpy(hostRecv.data(), recv.pointer, bytes * recvFactor,
                         musaMemcpyDeviceToHost));
    bool valid = options.datatype == mcclFloat
                           ? validateValues<float>(hostRecv, count, rank, nranks,
                                                   options.operation)
                           : validateValues<int32_t>(hostRecv, count, rank, nranks,
                                                     options.operation);
#ifdef MPI_SUPPORT
    // All ranks must agree whether to advance to the next collective size.
    int allValid = valid;
    MPICHECK(MPI_Allreduce(MPI_IN_PLACE, &allValid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    valid = allValid != 0;
#endif
    success = success && valid;
    if (rank == 0)
      ginPerfPrintResult("host_collective", options.caseName, "requested_symmetric", "host",
                         options.dtypeName, bytes, samples, bytes * nranks, valid);
    if (!valid) break;
  }

  MUSACHECK(musaEventDestroy(start));
  MUSACHECK(musaEventDestroy(stop));
  MUSACHECK(musaStreamDestroy(stream));
  MCCLCHECK(ginPerfReleaseSymmetric(comm, &send));
  MCCLCHECK(ginPerfReleaseSymmetric(comm, &recv));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));
  return success ? nullptr : reinterpret_cast<void*>(1);
}

int main(int argc, char** argv) {
  options.scopeName = "host";
  if (!parseOptions(argc, argv)) {
    fprintf(stderr, "Usage: %s --case allgather|reducescatter --dtype int32|float "
                    "[-b bytes] [-e bytes] [-w warmup] [-n iterations] [-r rounds]\n",
            argv[0]);
    return 2;
  }
  if (options.operation == SymmetricReduceScatter && options.datatype != mcclFloat) {
    fprintf(stderr, "UNSUPPORTED: Host RailA2A ReduceScatter currently supports float32 SUM, not int32\n");
    return 2;
  }
  setenv("MCCL_GIN_TYPE", "3", 0);
  setenv("MCCL_SYM_GIN_KERNELS_ENABLE", "1", 1);
  // Backend resources alone do not prove host collective dispatch. Require the
  // library to reject fallback; retain TUNING logs as the actual kernel evidence.
  setenv("MCCL_SYM_KERNEL_REQUIRED", "1", 1);
  setenv("MCCL_SYM_KERNEL",
         options.operation == SymmetricAllGather ? "AllGather_RailRing_LsaSTMC"
                                                 : "ReduceScatter_RailA2A_LsaLD",
         1);
  return run_example(argc, argv, runSymmetric);
}
