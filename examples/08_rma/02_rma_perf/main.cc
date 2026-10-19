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

enum HostRmaCase { HostPutSignal, HostSignal };

struct HostRmaOptions : GinPerfCommonOptions {
  HostRmaCase operation = HostPutSignal;
};

static HostRmaOptions options;

static bool parseCase(const char* name) {
  options.caseName = name;
  if (strcmp(name, "put_latency") == 0 || strcmp(name, "put_bw") == 0 ||
      strcmp(name, "put_signal_latency") == 0 ||
      strcmp(name, "put_signal_ping_pong_latency") == 0) {
    options.operation = HostPutSignal;
  } else if (strcmp(name, "signal_latency") == 0 ||
             strcmp(name, "signal_ping_pong_latency") == 0) {
    options.operation = HostSignal;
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
      case 1003:
        if (strcmp(optarg, "int32") != 0) return false;
        options.dtypeName = optarg;
        break;
      default: return false;
    }
  }
  return options.caseName != nullptr && ginPerfValidCommonOptions(options) &&
         options.minBytes % sizeof(int32_t) == 0 && options.maxBytes % sizeof(int32_t) == 0;
}

static void* runRmaPerf(int rank, int nranks, int localDevice, int) {
  if (nranks < 2) return reinterpret_cast<void*>(1);
  mcclUniqueId id;
  mcclComm_t comm;
  if (rank == 0) MCCLCHECK(mcclGetUniqueId(&id));
  util_broadcast(0, rank, &id);
  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, nranks, id, rank));

  GinPerfSymmetricBuffer send;
  GinPerfSymmetricBuffer recv;
  MCCLCHECK(ginPerfAllocateSymmetric(comm, options.maxBytes, &send));
  MCCLCHECK(ginPerfAllocateSymmetric(comm, options.maxBytes, &recv));
  std::vector<int32_t> host(options.maxBytes / sizeof(int32_t), rank + 1);
  MUSACHECK(musaMemcpy(send.pointer, host.data(), options.maxBytes,
                       musaMemcpyHostToDevice));

  musaStream_t stream;
  musaEvent_t start;
  musaEvent_t stop;
  MUSACHECK(musaStreamCreate(&stream));
  MUSACHECK(musaEventCreate(&start));
  MUSACHECK(musaEventCreate(&stop));

  const int peer = (rank + 1) % nranks;
  const int source = (rank + nranks - 1) % nranks;
  bool success = true;
  // The RDMA matrix also requires the scheduler's proxy/CE task-count marker.
  const char* path = util_num_nodes() > 1 ? "gin_proxy" : "ce";

  for (size_t bytes : ginPerfSizeSweep(options.minBytes, options.maxBytes)) {
    MUSACHECK(musaMemsetAsync(recv.pointer, 0, bytes, stream));
    auto submit = [&](int count) {
      for (int index = 0; index < count; ++index) {
        if (options.operation == HostPutSignal) {
          MCCLCHECK(mcclPutSignal(send.pointer, bytes / sizeof(int32_t), mcclInt32, peer,
                                  recv.window, 0, 0, 0, 0, comm, stream));
        } else {
          MCCLCHECK(mcclSignal(peer, 0, 0, 0, comm, stream));
        }
      }
      mcclWaitSignalDesc_t descriptor{count, source, 0, 0};
      MCCLCHECK(mcclWaitSignal(1, &descriptor, comm, stream));
    };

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

    bool valid = true;
    if (options.operation == HostPutSignal) {
      MUSACHECK(musaMemcpy(host.data(), recv.pointer, bytes, musaMemcpyDeviceToHost));
      for (size_t index = 0; index < bytes / sizeof(int32_t); ++index) {
        if (host[index] != source + 1) {
          valid = false;
          fprintf(stderr, "rank %d mismatch at %zu: got %d expected %d\n", rank, index,
                  host[index], source + 1);
          break;
        }
      }
    }
    success = success && valid;
    if (rank == 0)
      ginPerfPrintResult("host_rma", options.caseName, path, "host", options.dtypeName,
                         bytes, samples, options.operation == HostSignal ? 0.0 : bytes, valid);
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
    fprintf(stderr, "Usage: %s --case put_latency|put_bw|put_signal_latency|signal_latency "
                    "[-b bytes] [-e bytes] [-w warmup] [-n iterations] [-r rounds]\n",
            argv[0]);
    return 2;
  }
  return run_example(argc, argv, runRmaPerf);
}
