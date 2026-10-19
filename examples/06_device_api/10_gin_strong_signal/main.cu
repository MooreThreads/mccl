/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "musa_runtime.h"
#include "mccl.h"
#include "mccl_device.h"
#include "utils.h"

#include <getopt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxPuts = 32;
constexpr int kMaxFlows = 32;
constexpr int kSlotsPerFlow = kMaxPuts + 1;
constexpr uint64_t kUnset = ~uint64_t{0};

struct Stage {
  const char* name;
  int puts;
  int ctas;
  int lanesPerCta;
  int epochs;
};

constexpr Stage kStages[] = {
    {"baseline", 1, 1, 1, 32},
    {"depth-4", 4, 1, 1, 128},
    {"depth-8", 8, 1, 2, 256},
    {"concurrent-4", 8, 2, 2, 512},
    {"concurrent-16", 16, 4, 4, 1000},
    {"saturation", 32, 8, 4, 2000},
};

constexpr int kStageCount = sizeof(kStages) / sizeof(kStages[0]);

struct Options {
  int maxStage = kStageCount;
  int stressMultiplier = 1;
  bool explicitSourceRelease = false;
  bool inlineMarker = false;
  bool explicitDestinationAcquire = false;
};

struct ValidationResult {
  uint64_t errors;
  uint64_t firstEpoch;
  uint64_t firstSlot;
  uint64_t expected;
  uint64_t observed;
};

Options options;

__host__ __device__ uint64_t mix64(uint64_t value) {
  value ^= value >> 30;
  value *= 0xbf58476d1ce4e5b9ULL;
  value ^= value >> 27;
  value *= 0x94d049bb133111ebULL;
  value ^= value >> 31;
  return value;
}

__host__ __device__ uint64_t patternFor(int stage, int epoch, int flow, int slot) {
  uint64_t key = 0x5354524f4e475349ULL;
  key ^= static_cast<uint64_t>(stage + 1) << 56;
  key ^= static_cast<uint64_t>(epoch + 1) * 0x9e3779b97f4a7c15ULL;
  key ^= static_cast<uint64_t>(flow + 1) << 24;
  key ^= static_cast<uint64_t>(slot + 1);
  return mix64(key);
}

size_t slotOffset(int flow, int slot) {
  return static_cast<size_t>(flow * kSlotsPerFlow + slot) * sizeof(uint64_t);
}

void usage(const char* program) {
  fprintf(stderr,
          "Usage: %s [--max-stage 1-%d] [--stress-multiplier N] "
          "[--explicit-source-release] [--inline-marker] "
          "[--explicit-destination-acquire]\n",
          program, kStageCount);
}

bool parsePositiveInt(const char* value, int* result) {
  char* end = nullptr;
  long parsed = strtol(value, &end, 10);
  if (end == value || *end != '\0' || parsed < 1 || parsed > 1000) return false;
  *result = static_cast<int>(parsed);
  return true;
}

bool parseOptions(int argc, char** argv) {
  static struct option longOptions[] = {
      {"max-stage", required_argument, nullptr, 's'},
      {"stress-multiplier", required_argument, nullptr, 'm'},
      {"explicit-source-release", no_argument, nullptr, 'r'},
      {"inline-marker", no_argument, nullptr, 'i'},
      {"explicit-destination-acquire", no_argument, nullptr, 'a'},
      {"help", no_argument, nullptr, 'h'},
      {nullptr, 0, nullptr, 0},
  };
  int option = 0;
  while ((option = getopt_long(argc, argv, "s:m:riah", longOptions, nullptr)) != -1) {
    switch (option) {
      case 's':
        if (!parsePositiveInt(optarg, &options.maxStage) || options.maxStage > kStageCount)
          return false;
        break;
      case 'm':
        if (!parsePositiveInt(optarg, &options.stressMultiplier)) return false;
        break;
      case 'r': options.explicitSourceRelease = true; break;
      case 'i': options.inlineMarker = true; break;
      case 'a': options.explicitDestinationAcquire = true; break;
      case 'h':
        usage(argv[0]);
        exit(EXIT_SUCCESS);
      default: return false;
    }
  }
  return optind == argc;
}

__device__ size_t deviceSlotOffset(int flow, int slot) {
  return static_cast<size_t>(flow * kSlotsPerFlow + slot) * sizeof(uint64_t);
}

__global__ void StrongSignalVisibilityKernel(mcclWindow_t sourceWindow,
                                             mcclWindow_t destinationWindow,
                                             ValidationResult* results,
                                             int stageIndex, int puts,
                                             int lanesPerCta, int epochs,
                                             bool explicitSourceRelease,
                                             bool inlineMarker,
                                             bool explicitDestinationAcquire,
                                             struct mcclDevComm devComm) {
  const int lane = static_cast<int>(threadIdx.x);
  if (lane >= lanesPerCta) return;

  const int flow = static_cast<int>(blockIdx.x) * lanesPerCta + lane;
  const mcclGinSignal_t dataSignal = static_cast<mcclGinSignal_t>(flow);
  const mcclGinSignal_t ackSignal = static_cast<mcclGinSignal_t>(kMaxFlows + flow);
  mcclGin gin{devComm, 0};
  const mcclTeam world = mcclTeamWorld(devComm);
  mcclGinBarrierSession<mcclCoopThread> bootstrap{
      mcclCoopThread{}, gin, mcclTeamTagWorld(), static_cast<uint32_t>(flow)};

  if (devComm.rank == 0) {
    uint64_t* source = static_cast<uint64_t*>(mcclGetLocalPointer(sourceWindow, 0));
    const uint64_t initialAck = gin.readSignal(ackSignal);
    // Freeze both ranks' signal baselines before either side is allowed to
    // submit this stage's first operation. A host barrier only orders kernel
    // launch; it cannot prevent the sender from advancing dataSignal before
    // the receiver executes readSignal().
    bootstrap.sync(mcclCoopThread{}, musa::memory_order_relaxed,
                   mcclGinFenceLevel::Relaxed);
    for (int epoch = 0; epoch < epochs; ++epoch) {
      for (int slot = 0; slot <= puts; ++slot) {
        source[flow * kSlotsPerFlow + slot] = patternFor(stageIndex, epoch, flow, slot);
      }

      // Diagnostic A/B: explicitly publish the source stores at system scope
      // before the Proxy CPU/NIC can consume the GFDs. The normal path relies
      // on put(alreadyReleased=thread, expected_scope=system) to insert this
      // release. Keeping this switch in one binary isolates that API boundary
      // from GFD, QP, and remote Strong-signal ordering.
      if (explicitSourceRelease) {
        musa::atomic_thread_fence(musa::memory_order_release,
                                  musa::thread_scope_system);
      }

      for (int slot = 0; slot < puts; ++slot) {
        const size_t offset = deviceSlotOffset(flow, slot);
        gin.put(world, 1, destinationWindow, offset, sourceWindow, offset, sizeof(uint64_t),
                mcclGin_None{}, mcclGin_None{}, mcclCoopThread{}, mcclGin_None{},
                musa::thread_scope_thread, musa::thread_scope_system);
      }

      const size_t markerOffset = deviceSlotOffset(flow, puts);
      if (inlineMarker) {
        gin.putValue<uint64_t>(
            world, 1, destinationWindow, markerOffset,
            patternFor(stageIndex, epoch, flow, puts),
            mcclGin_StrongSignalInc{dataSignal}, mcclCoopThread{}, mcclGin_None{},
            musa::thread_scope_thread, musa::thread_scope_system);
      } else {
        gin.put(world, 1, destinationWindow, markerOffset, sourceWindow, markerOffset,
                sizeof(uint64_t), mcclGin_StrongSignalInc{dataSignal}, mcclGin_None{},
                mcclCoopThread{}, mcclGin_None{}, musa::thread_scope_thread,
                musa::thread_scope_system);
      }

      // ACK only gates reuse of this flow's source/destination slots. There is
      // intentionally no flush in the Strong-signal visibility window.
      gin.waitSignal(mcclCoopThread{}, ackSignal,
                     initialAck + static_cast<uint64_t>(epoch + 1));
    }
  } else if (devComm.rank == 1) {
    uint64_t* destination =
        static_cast<uint64_t*>(mcclGetLocalPointer(destinationWindow, 0));
    ValidationResult* result = &results[flow];
    const uint64_t initialData = gin.readSignal(dataSignal);
    bootstrap.sync(mcclCoopThread{}, musa::memory_order_relaxed,
                   mcclGinFenceLevel::Relaxed);
    for (int epoch = 0; epoch < epochs; ++epoch) {
      gin.waitSignal(mcclCoopThread{}, dataSignal,
                     initialData + static_cast<uint64_t>(epoch + 1), 64,
                     musa::memory_order_acquire);
      if (explicitDestinationAcquire) {
        musa::atomic_thread_fence(musa::memory_order_acquire,
                                  musa::thread_scope_system);
      }

      // These loads are deliberately the first remote-data observations after
      // the signal. A later flush or host copy cannot repair this verdict.
      for (int slot = 0; slot <= puts; ++slot) {
        const uint64_t expected = patternFor(stageIndex, epoch, flow, slot);
        uint64_t* address = destination + flow * kSlotsPerFlow + slot;
        const uint64_t observed =
            musa::atomic_ref<uint64_t>{*address}.load(musa::memory_order_relaxed);
        if (observed != expected) {
          result->errors++;
          if (result->firstEpoch == kUnset) {
            result->firstEpoch = static_cast<uint64_t>(epoch);
            result->firstSlot = static_cast<uint64_t>(slot);
            result->expected = expected;
            result->observed = observed;
          }
        }
      }

      gin.signal(world, 0, mcclGin_StrongSignalInc{ackSignal}, mcclCoopThread{});
    }
  }
}

__global__ void FinalFlushKernel(struct mcclDevComm devComm) {
  mcclGin gin{devComm, 0};
  gin.flush(mcclCoopCta{});
}

const char* ginTypeName(mcclGinType_t type) {
  switch (type) {
    case MCCL_GIN_TYPE_PROXY: return "proxy";
    case MCCL_GIN_TYPE_GDAKI: return "gdaki";
    default: return "unsupported";
  }
}

void* runStrongSignalExample(int rank, int nranks, int localDevice, int) {
  if (nranks != 2) {
    if (rank == 0) fprintf(stderr, "gin_strong_signal requires exactly 2 ranks\n");
    return reinterpret_cast<void*>(1);
  }

  mcclUniqueId id;
  mcclComm_t comm = nullptr;
  if (rank == 0) MCCLCHECK(mcclGetUniqueId(&id));
  util_broadcast(0, rank, &id);

  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, nranks, id, rank));

  mcclCommProperties properties = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &properties));
  if (!properties.deviceApiSupport || properties.ginType == MCCL_GIN_TYPE_NONE ||
      !properties.ginSupportsStrongSignals) {
    if (rank == 0) {
      fprintf(stderr,
              "Strong-signal prerequisites unavailable: device_api=%d gin_type=%d strong=%d\n",
              properties.deviceApiSupport, static_cast<int>(properties.ginType),
              properties.ginSupportsStrongSignals);
    }
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return reinterpret_cast<void*>(1);
  }

  const size_t bufferBytes =
      static_cast<size_t>(kMaxFlows * kSlotsPerFlow) * sizeof(uint64_t);
  const size_t resultBytes = static_cast<size_t>(kMaxFlows) * sizeof(ValidationResult);
  void* source = nullptr;
  void* destination = nullptr;
  ValidationResult* deviceResults = nullptr;
  mcclWindow_t sourceWindow = nullptr;
  mcclWindow_t destinationWindow = nullptr;
  musaStream_t stream;

  MCCLCHECK(mcclMemAlloc(&source, bufferBytes));
  MCCLCHECK(mcclMemAlloc(&destination, bufferBytes));
  MUSACHECK(musaMalloc(&deviceResults, resultBytes));
  MUSACHECK(musaStreamCreate(&stream));
  MCCLCHECK(mcclCommWindowRegister(comm, source, bufferBytes, &sourceWindow,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, destination, bufferBytes, &destinationWindow,
                                   MCCL_WIN_COLL_SYMMETRIC));

  mcclDevCommRequirements requirements = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  requirements.ginSignalCount = 2 * kMaxFlows;
  requirements.ginConnectionType = MCCL_GIN_CONNECTION_FULL;
  requirements.ginStrongSignalsRequired = true;
  requirements.worldGinBarrierCount = kMaxFlows;
  mcclDevComm devComm{};
  MCCLCHECK(mcclDevCommCreate(comm, &requirements, &devComm));

  if (rank == 0) {
    printf("GIN_STRONG_CONFIG backend=%s stages=%d stress_multiplier=%d max_puts=%d "
           "max_flows=%d validation=device_immediate flush_inside_window=0 "
           "explicit_source_release=%d inline_marker=%d "
           "explicit_destination_acquire=%d\n",
           ginTypeName(properties.ginType), options.maxStage, options.stressMultiplier,
           kMaxPuts, kMaxFlows, options.explicitSourceRelease ? 1 : 0,
           options.inlineMarker ? 1 : 0,
           options.explicitDestinationAcquire ? 1 : 0);
  }

  std::vector<ValidationResult> hostResults(kMaxFlows);
  for (int stageIndex = 0; stageIndex < options.maxStage; ++stageIndex) {
    const Stage& stage = kStages[stageIndex];
    const int flows = stage.ctas * stage.lanesPerCta;
    const int epochs = stage.epochs * options.stressMultiplier;
    for (ValidationResult& result : hostResults) {
      result.errors = 0;
      result.firstEpoch = kUnset;
      result.firstSlot = kUnset;
      result.expected = 0;
      result.observed = 0;
    }

    MUSACHECK(musaMemsetAsync(source, 0x5a, bufferBytes, stream));
    MUSACHECK(musaMemsetAsync(destination, 0xa5, bufferBytes, stream));
    MUSACHECK(musaMemcpyAsync(deviceResults, hostResults.data(), resultBytes,
                              musaMemcpyHostToDevice, stream));
    MUSACHECK(musaStreamSynchronize(stream));
    util_barrier_all();

    musaEvent_t start;
    musaEvent_t stop;
    MUSACHECK(musaEventCreate(&start));
    MUSACHECK(musaEventCreate(&stop));
    MUSACHECK(musaEventRecord(start, stream));
    StrongSignalVisibilityKernel<<<stage.ctas, kThreads, 0, stream>>>(
        sourceWindow, destinationWindow, deviceResults, stageIndex, stage.puts,
        stage.lanesPerCta, epochs, options.explicitSourceRelease,
        options.inlineMarker, options.explicitDestinationAcquire, devComm);
    MUSACHECK(musaGetLastError());
    MUSACHECK(musaEventRecord(stop, stream));
    MUSACHECK(musaEventSynchronize(stop));

    float elapsedMs = 0.0f;
    MUSACHECK(musaEventElapsedTime(&elapsedMs, start, stop));
    MUSACHECK(musaEventDestroy(start));
    MUSACHECK(musaEventDestroy(stop));
    if (rank == 1) {
      MUSACHECK(musaMemcpy(hostResults.data(), deviceResults, resultBytes,
                           musaMemcpyDeviceToHost));
      uint64_t errors = 0;
      int firstFlow = -1;
      for (int flow = 0; flow < flows; ++flow) {
        errors += hostResults[flow].errors;
        if (firstFlow == -1 && hostResults[flow].errors != 0) firstFlow = flow;
      }
      printf("GIN_STRONG_STAGE stage=%d name=%s puts_before_signal=%d flows=%d "
             "ctas=%d lanes_per_cta=%d epochs=%d checks=%llu elapsed_ms=%.3f "
             "errors=%llu valid=%d\n",
             stageIndex + 1, stage.name, stage.puts, flows, stage.ctas,
             stage.lanesPerCta, epochs,
             static_cast<unsigned long long>(flows) * epochs * (stage.puts + 1),
             elapsedMs, static_cast<unsigned long long>(errors), errors == 0 ? 1 : 0);
      fflush(stdout);
      if (firstFlow != -1) {
        const ValidationResult& first = hostResults[firstFlow];
        fprintf(stderr,
                "GIN_STRONG_FAILURE stage=%d name=%s flow=%d epoch=%llu slot=%llu "
                "expected=0x%016llx observed=0x%016llx total_errors=%llu\n",
                stageIndex + 1, stage.name, firstFlow,
                static_cast<unsigned long long>(first.firstEpoch),
                static_cast<unsigned long long>(first.firstSlot),
                static_cast<unsigned long long>(first.expected),
                static_cast<unsigned long long>(first.observed),
                static_cast<unsigned long long>(errors));
        fflush(stderr);
        exit(EXIT_FAILURE);
      }
    }
    util_barrier_all();
  }

  // ACKs make every stage's source/destination region safe to reuse. Keep
  // flush completely outside the multi-stage Strong-visibility experiment and
  // use it only for final completion before releasing GIN resources.
  FinalFlushKernel<<<1, kThreads, 0, stream>>>(devComm);
  MUSACHECK(musaGetLastError());
  MUSACHECK(musaStreamSynchronize(stream));
  util_barrier_all();

  MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
  MCCLCHECK(mcclCommWindowDeregister(comm, sourceWindow));
  MCCLCHECK(mcclCommWindowDeregister(comm, destinationWindow));
  MUSACHECK(musaStreamDestroy(stream));
  MUSACHECK(musaFree(deviceResults));
  MCCLCHECK(mcclMemFree(source));
  MCCLCHECK(mcclMemFree(destination));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));
  if (rank == 0) printf("GIN_STRONG_RESULT valid=1 stages_passed=%d\n", options.maxStage);
  return nullptr;
}

}  // namespace

int main(int argc, char** argv) {
  if (!parseOptions(argc, argv)) {
    usage(argv[0]);
    return EXIT_FAILURE;
  }
  return run_example(argc, argv, runStrongSignalExample);
}
