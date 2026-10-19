/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
/*
 * GIN proxy GFD publication race.
 *
 * The GIN proxy hands work to the host proxy through a ring of 64-byte
 * descriptors (GFDs) in mapped host memory.  A MUSA kernel publishes each GFD
 * and the CPU proxy polls qword 0 for the "valid" flag before reading qwords
 * 1-7.
 *
 * When a ring slot is reused, a consumer that only checks "flag != 0" on each
 * qword can pair a new qword 0 with payload qwords left over from the previous
 * lap.  That is a real, reproducible corruption: an RDMA operation is issued
 * with an offset/handle/size from two different requests.
 *
 * This example publishes a generation-tagged pattern from a MUSA kernel into a
 * mapped host ring while a CPU thread consumes it, exactly like the proxy.
 * The host thread validates all eight qwords against the generation carried by
 * qword 0.
 *
 * Modes:
 *   raw       four 16-byte write-through vector stores, header first.  This is
 *             the pre-fix publication shape and is kept as a negative control.
 *   postgfd   the in-tree mccl::gin::proxy::postGfd implementation.
 *   clear8    clear the whole slot with 8-byte write-through stores, then
 *             publish qwords 1-7 and finally qword 0 (also 8-byte stores).
 *   fence8    clear8 plus an explicit system release fence between the clear
 *             phase and the publish phase.
 *   release   8-byte payload stores, then a system-scope release store of
 *             qword 0.
 *
 * Exit status:
 *   0  all selected modes saw only well-formed, single-generation GFDs
 *   1  mixed-generation GFD detected, or the CPU poll timed out
 *   2  usage or setup error
 *   3  the device aborted or the kernel stopped making progress
 *
 * With --expect-corruption the process exits 0 when a mixed-generation GFD is
 * detected, which turns the pre-fix mode into a checker self-test.
 */

#include <musa_runtime.h>

#include <pthread.h>
#include <time.h>
#include <unistd.h>

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "mccl_device.h"

namespace {

constexpr uint32_t kDefaultIterations = 200000;
constexpr uint32_t kDefaultQueueSize = 256;
constexpr uint64_t kDefaultPollTimeoutNs = 2000000000ull;
constexpr uint32_t kPatternSalt = 0x9e3779b9u;
constexpr uint64_t kDeviceDoneMagic = 0x4746442d444f4e45ull;  // "GFD-DONE"

struct PatternResult {
  mcclGinProxyGfd_t gfd;
  uint64_t raw[mcclGinProxyGfdQwords];
};

enum PublishMode {
  kPublishRaw = 0,
  kPublishPostGfd = 1,
  kPublishClear8 = 2,
  kPublishFence8 = 3,
  kPublishRelease = 4,
  kPublishFence16 = 5,
};

struct ModeSpec {
  const char* name;
  PublishMode mode;
};

constexpr ModeSpec kModeSpecs[] = {
    {"raw", kPublishRaw},       {"postgfd", kPublishPostGfd},
    {"clear8", kPublishClear8}, {"fence8", kPublishFence8},
    {"release", kPublishRelease}, {"fence16", kPublishFence16},
};

struct QueueState {
  mcclGinProxyGfd_t* queueHost = nullptr;
  mcclGinProxyGfd_t* queueDev = nullptr;
  uint32_t* piHost = nullptr;
  uint32_t* piDev = nullptr;
  uint32_t* ciHost = nullptr;
  uint32_t* ciDev = nullptr;
  uint64_t* doneHost = nullptr;
  uint64_t* doneDev = nullptr;
  mcclGinProxyGpuCtx_t* ctxDev = nullptr;
  uint32_t queueSize = 0;
};

struct HostPollArgs {
  QueueState* state = nullptr;
  const char* modeName = nullptr;
  uint32_t iterations = 0;
  uint64_t pollTimeoutNs = kDefaultPollTimeoutNs;
  bool zeroSlot = true;
  bool fenceBeforeCredit = false;
  uint64_t failures = 0;
  uint64_t firstBadGeneration = 0;
  uint64_t firstBadSlot = 0;
  uint64_t firstBadQword = 0;
  uint64_t firstBadExpected = 0;
  uint64_t firstBadObserved = 0;
  uint64_t firstBadPrevious = 0;
  bool timedOut = false;
  bool checkerPassed = false;
};

static uint64_t nowNs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
         static_cast<uint64_t>(ts.tv_nsec);
}

__host__ __device__ static uint64_t encode63(uint32_t generation,
                                             uint32_t lane) {
  uint64_t low = generation;
  uint64_t high = (generation ^ (lane * kPatternSalt)) & 0x7fffffffu;
  return low | (high << 32);
}

__host__ __device__ static PatternResult makePattern(uint32_t generation) {
  PatternResult result{};

  uint64_t size = static_cast<uint64_t>(generation) |
                  ((static_cast<uint64_t>(generation ^ kPatternSalt) &
                    0x1ffffffull)
                   << 32);
  result.gfd.qword[mcclGinProxyGfdHeader].header.flag = 1;
  result.gfd.qword[mcclGinProxyGfdHeader].header.size = size;

  const uint32_t lanes[] = {mcclGinProxyGfdSrcOff, mcclGinProxyGfdSrcHandle,
                            mcclGinProxyGfdDstOff, mcclGinProxyGfdDstHandle};
  for (uint32_t lane : lanes) {
    result.gfd.qword[lane].raw = 1ull | (encode63(generation, lane) << 1);
  }

  result.gfd.qword[mcclGinProxyGfdCompletion].completion.flag = 1;
  result.gfd.qword[mcclGinProxyGfdCompletion].completion.counterId =
      static_cast<uint16_t>(generation);
  result.gfd.qword[mcclGinProxyGfdCompletion].completion.signalId =
      static_cast<uint16_t>(generation >> 16);
  result.gfd.qword[mcclGinProxyGfdCompletion].completion.signalValLow =
      static_cast<uint16_t>(generation ^ 0x1357u);

  result.gfd.qword[mcclGinProxyGfdSignalVal].signalVal.flag = 1;
  result.gfd.qword[mcclGinProxyGfdSignalVal].signalVal.signalValLow2 =
      static_cast<uint16_t>(generation ^ 0x2468u);
  result.gfd.qword[mcclGinProxyGfdSignalVal].signalVal.signalValHigh =
      generation ^ 0xa5a5a5a5u;

  result.gfd.qword[mcclGinProxyGfdHeaderExt].headerExt.flag = 1;
  result.gfd.qword[mcclGinProxyGfdHeaderExt].headerExt.op =
      static_cast<uint16_t>(generation ^ 0x5a5au);

  for (int i = 0; i < mcclGinProxyGfdQwords; ++i) {
    result.raw[i] = result.gfd.qword[i].raw;
  }
  return result;
}

static bool validatePattern(uint32_t generation, const uint64_t observed[8],
                            uint64_t* badQword, uint64_t* expectedValue) {
  PatternResult expected = makePattern(generation);
  for (int i = 0; i < mcclGinProxyGfdQwords; ++i) {
    if (observed[i] != expected.raw[i]) {
      *badQword = static_cast<uint64_t>(i);
      *expectedValue = expected.raw[i];
      return false;
    }
  }
  return true;
}

static bool runCheckerSelfTest() {
  PatternResult expected = makePattern(7);
  uint64_t observed[8];
  std::memcpy(observed, expected.raw, sizeof(observed));
  uint64_t badQword = 0;
  uint64_t expectedValue = 0;
  if (!validatePattern(7, observed, &badQword, &expectedValue)) return false;
  observed[mcclGinProxyGfdDstOff] = 0;
  if (validatePattern(7, observed, &badQword, &expectedValue)) return false;
  return badQword == mcclGinProxyGfdDstOff;
}

// ---------------------------------------------------------------------------
// Device-side publication
// ---------------------------------------------------------------------------

__device__ __forceinline__ void stwt64(uint64_t* ptr, uint64_t value) {
  __stwt(reinterpret_cast<unsigned long long*>(ptr),
         static_cast<unsigned long long>(value));
}

__device__ __forceinline__ void claimSlot(mcclGinProxyGpuCtx_t* proxyCtx,
                                          uint32_t peer, uint32_t* slot) {
  using mccl::utility::loadConst;
  using mccl::utility::rollingLessEq;

  musa::atomic_ref<uint32_t, musa::thread_scope_system> pi(
      loadConst(&proxyCtx->pis)[peer]);
  musa::atomic_ref<uint32_t, musa::thread_scope_system> ci(
      loadConst(&proxyCtx->cis)[peer]);
  const uint32_t queueSize = loadConst(&proxyCtx->queueSize);

  const uint32_t idx = pi.fetch_add(1, musa::memory_order_relaxed);
  uint32_t ciVal = ci.load(musa::memory_order_acquire);
  while (rollingLessEq<uint32_t>(ciVal, idx - queueSize)) {
    ciVal = ci.load(musa::memory_order_acquire);
  }
  *slot = idx & (queueSize - 1);
}

// Pre-fix shape: four 16-byte vector stores, header first.  A vector store may
// be split by the memory system, so qword 0 can become visible before the
// payload.  Kept as a negative control.
__device__ __forceinline__ void publishRaw(mcclGinProxyGfd_t* queue,
                                           uint32_t slot,
                                           const mcclGinProxyGfd_t* gfd) {
  uint4 words[4];
#pragma unroll
  for (uint8_t i = 0; i < 4; ++i) words[i] = ((const uint4*)gfd)[i];
#pragma unroll
  for (uint8_t i = 0; i < 4; ++i) {
    __stwt((uint4*)&queue[slot] + i, words[i]);
  }
}

__device__ __forceinline__ void publishQwords(mcclGinProxyGfd_t* queue,
                                              uint32_t slot,
                                              const uint64_t raw[8]) {
  // Payload first, header last.  Every store is a naturally aligned 8-byte
  // write-through store, so a qword's flag and value are published as one unit.
#pragma unroll
  for (uint8_t i = 1; i < mcclGinProxyGfdQwords; ++i) {
    stwt64(&queue[slot].qword[i].raw, raw[i]);
  }
  stwt64(&queue[slot].qword[mcclGinProxyGfdHeader].raw,
         raw[mcclGinProxyGfdHeader]);
}

__device__ __forceinline__ void publishClear8(mcclGinProxyGfd_t* queue,
                                              uint32_t slot,
                                              const uint64_t raw[8],
                                              bool fence) {
  // Phase 1: mark the whole slot invalid.  A consumer still holding the
  // previous lap's payload now sees flag == 0 and keeps waiting instead of
  // accepting stale data.
#pragma unroll
  for (uint8_t i = 0; i < mcclGinProxyGfdQwords; ++i) {
    stwt64(&queue[slot].qword[i].raw, 0);
  }
  if (fence) mccl::gin::proxy::fenceReleaseSystem();

  // Phase 2: publish the new generation.
  publishQwords(queue, slot, raw);
}

// Same shape as the in-tree postGfd: mask the flags of the whole descriptor,
// release-fence, then republish it.  Kept as a check that the production shape
// is the shape under test.
__device__ __forceinline__ void publishFence16(mcclGinProxyGfd_t* queue,
                                               uint32_t slot,
                                               const mcclGinProxyGfd_t* gfd) {
  uint4 words[4];
#pragma unroll
  for (uint8_t i = 0; i < 4; ++i) words[i] = ((const uint4*)gfd)[i];
#pragma unroll
  for (uint8_t i = 0; i < 4; ++i) {
    uint4 hidden = words[i];
    hidden.x &= ~1u;
    hidden.z &= ~1u;
    __stwt((uint4*)&queue[slot] + i, hidden);
  }
  mccl::gin::proxy::fenceReleaseSystem();
#pragma unroll
  for (uint8_t i = 0; i < 4; ++i) {
    __stwt((uint4*)&queue[slot] + i, words[i]);
  }
}

__device__ __forceinline__ void publishRelease(mcclGinProxyGfd_t* queue,
                                               uint32_t slot,
                                               const uint64_t raw[8]) {
  // Payload first, then a system-scope release store of the header.  The header
  // stays write-through so the CPU can observe it.
#pragma unroll
  for (uint8_t i = 1; i < mcclGinProxyGfdQwords; ++i) {
    stwt64(&queue[slot].qword[i].raw, raw[i]);
  }
  musa::atomic_ref<uint64_t, musa::thread_scope_system> header(
      queue[slot].qword[mcclGinProxyGfdHeader].raw);
  header.store(raw[mcclGinProxyGfdHeader], musa::memory_order_release);
}

__global__ void producerKernel(mcclGinProxyGpuCtx_t* proxyCtx,
                               uint64_t* done, uint32_t iterations,
                               int mode) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  mcclGinProxyGfd_t* queue = proxyCtx->queues;
  for (uint32_t generation = 1; generation <= iterations; ++generation) {
    PatternResult pattern = makePattern(generation);
    if (mode == kPublishPostGfd) {
      mccl::gin::proxy::postGfd(mcclCoopThread{}, proxyCtx, &pattern.gfd, 0);
      continue;
    }
    uint32_t slot = 0;
    claimSlot(proxyCtx, 0, &slot);
    switch (mode) {
      case kPublishRaw:
        publishRaw(queue, slot, &pattern.gfd);
        break;
      case kPublishClear8:
        publishClear8(queue, slot, pattern.raw, /*fence=*/false);
        break;
      case kPublishFence8:
        publishClear8(queue, slot, pattern.raw, /*fence=*/true);
        break;
      case kPublishRelease:
        publishRelease(queue, slot, pattern.raw);
        break;
      case kPublishFence16:
        publishFence16(queue, slot, &pattern.gfd);
        break;
      default:
        break;
    }
  }
  // Written after the last publish so a timed-out host can tell a wedged
  // kernel from a lost publication.
  __stwt(reinterpret_cast<unsigned long long*>(done),
         static_cast<unsigned long long>(kDeviceDoneMagic));
}

// ---------------------------------------------------------------------------
// Host-side consumer
// ---------------------------------------------------------------------------

// The GFD struct is packed, so the compiler assigns byte alignment to its
// qwords even though every slot is 64-byte aligned at run time.  Address the
// same bytes through a naturally aligned pointer so the atomic builtins do not
// warn about misalignment.
static inline uint64_t* rawQword(mcclGinProxyGfd_t* slot, int index) {
  return reinterpret_cast<uint64_t*>(&slot->qword[index].raw);
}

static void dumpFailure(const HostPollArgs* args, uint32_t generation,
                        const uint64_t observed[8]) {
  PatternResult expected = makePattern(generation);
  std::printf("MISMATCH mode=%s gen=%u slot=%" PRIu64 " qword=%" PRIu64 "\n",
              args->modeName, generation, args->firstBadSlot,
              args->firstBadQword);
  for (int i = 0; i < mcclGinProxyGfdQwords; ++i) {
    std::printf("  q%d observed=0x%016" PRIx64 " expected=0x%016" PRIx64 "%s\n",
                i, observed[i], expected.raw[i],
                observed[i] == expected.raw[i] ? "" : "  <-- stale");
  }
  std::printf("  first_bad: expected=0x%016" PRIx64 " observed=0x%016" PRIx64
              " previous_lap=0x%016" PRIx64 "\n",
              args->firstBadExpected, args->firstBadObserved,
              args->firstBadPrevious);
}

static void* hostPoll(void* opaque) {
  HostPollArgs* args = static_cast<HostPollArgs*>(opaque);
  QueueState* state = args->state;
  const uint32_t mask = state->queueSize - 1;
  bool dumped = false;

  for (uint32_t consumed = 0; consumed < args->iterations; ++consumed) {
    const uint64_t deadline = nowNs() + args->pollTimeoutNs;
    const uint32_t slot = consumed & mask;
    if (consumed != 0 && consumed % 100000u == 0) {
      std::printf("PROGRESS mode=%s consumed=%u slot=%u pi=%u ci=%u done=%d\n",
                  args->modeName, consumed, slot,
                  __atomic_load_n(&state->piHost[0], __ATOMIC_ACQUIRE),
                  __atomic_load_n(&state->ciHost[0], __ATOMIC_ACQUIRE),
                  *reinterpret_cast<volatile uint64_t*>(state->doneHost) ==
                      kDeviceDoneMagic);
    }

    uint64_t observed[mcclGinProxyGfdQwords]{};
    uint64_t raw =
        __atomic_load_n(rawQword(&state->queueHost[slot], 0), __ATOMIC_ACQUIRE);
    while ((raw & 1ull) == 0) {
      if (nowNs() > deadline) {
        args->timedOut = true;
        std::printf(
            "POLL TIMEOUT mode=%s consumed=%u slot=%u qword=0 raw=0x%016" PRIx64
            " pi=%u ci=%u done=0x%016" PRIx64 "\n",
            args->modeName, consumed, slot, raw,
            __atomic_load_n(&state->piHost[0], __ATOMIC_ACQUIRE),
            __atomic_load_n(&state->ciHost[0], __ATOMIC_ACQUIRE),
            *reinterpret_cast<volatile uint64_t*>(state->doneHost));
        __atomic_store_n(&state->ciHost[0], args->iterations + 1u,
                         __ATOMIC_RELEASE);
        return nullptr;
      }
      raw = __atomic_load_n(rawQword(&state->queueHost[slot], 0),
                            __ATOMIC_ACQUIRE);
    }

    observed[0] = raw;
    for (int qword = 1; qword < mcclGinProxyGfdQwords; ++qword) {
      uint64_t value =
          __atomic_load_n(rawQword(&state->queueHost[slot], qword),
                          __ATOMIC_RELAXED);
      while ((value & 1ull) == 0) {
        if (nowNs() > deadline) {
          args->timedOut = true;
          std::printf(
              "POLL TIMEOUT mode=%s consumed=%u slot=%u qword=%d raw=0x%016" PRIx64
              " pi=%u ci=%u done=0x%016" PRIx64 "\n",
              args->modeName, consumed, slot, qword, value,
              __atomic_load_n(&state->piHost[0], __ATOMIC_ACQUIRE),
              __atomic_load_n(&state->ciHost[0], __ATOMIC_ACQUIRE),
              *reinterpret_cast<volatile uint64_t*>(state->doneHost));
          __atomic_store_n(&state->ciHost[0], args->iterations + 1u,
                           __ATOMIC_RELEASE);
          return nullptr;
        }
        value = __atomic_load_n(rawQword(&state->queueHost[slot], qword),
                                __ATOMIC_RELAXED);
      }
      observed[qword] = value;
    }

    const uint32_t generation =
        static_cast<uint32_t>((observed[0] >> 7) & 0xffffffffull);
    uint64_t badQword = 0;
    uint64_t expectedValue = 0;
    if (!validatePattern(generation, observed, &badQword, &expectedValue)) {
      if (args->failures == 0) {
        args->firstBadGeneration = generation;
        args->firstBadSlot = slot;
        args->firstBadQword = badQword;
        args->firstBadExpected = expectedValue;
        args->firstBadObserved = observed[badQword];
        args->firstBadPrevious =
            generation > state->queueSize
                ? makePattern(generation - state->queueSize).raw[badQword] : 0;
        if (!dumped) {
          dumpFailure(args, generation, observed);
          dumped = true;
        }
      }
      ++args->failures;
    }

    if (args->zeroSlot) {
      for (int qword = 0; qword < mcclGinProxyGfdQwords; ++qword) {
        __atomic_store_n(rawQword(&state->queueHost[slot], qword), 0,
                         __ATOMIC_RELAXED);
      }
    }
    if (args->fenceBeforeCredit) {
      // Make the slot clear globally visible before the producer can observe
      // the credit and reuse the slot.
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
    __atomic_store_n(&state->ciHost[0], consumed + 1u, __ATOMIC_RELEASE);
  }

  args->checkerPassed = true;
  return nullptr;
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

template <typename T>
static bool allocMapped(T** host, T** dev, size_t count, const char* label) {
  void* hostPtr = nullptr;
  musaError_t err = musaHostAlloc(&hostPtr, count * sizeof(T),
                                  musaHostAllocMapped | musaHostAllocPortable);
  if (err != musaSuccess) {
    std::printf("SETUP FAIL musaHostAlloc(%s): %s\n", label,
                musaGetErrorString(err));
    return false;
  }
  void* devPtr = nullptr;
  err = musaHostGetDevicePointer(&devPtr, hostPtr, 0);
  if (err != musaSuccess) {
    std::printf("SETUP FAIL musaHostGetDevicePointer(%s): %s\n", label,
                musaGetErrorString(err));
    musaFreeHost(hostPtr);
    return false;
  }
  std::memset(hostPtr, 0, count * sizeof(T));
  *host = static_cast<T*>(hostPtr);
  *dev = static_cast<T*>(devPtr);
  return true;
}

static bool setupQueue(uint32_t queueSize, QueueState* state) {
  state->queueSize = queueSize;
  if (!allocMapped(&state->queueHost, &state->queueDev, queueSize, "queue") ||
      !allocMapped(&state->piHost, &state->piDev, 1, "pi") ||
      !allocMapped(&state->ciHost, &state->ciDev, 1, "ci") ||
      !allocMapped(&state->doneHost, &state->doneDev, 1, "done")) {
    return false;
  }
  if (musaMalloc(reinterpret_cast<void**>(&state->ctxDev),
                 sizeof(mcclGinProxyGpuCtx_t)) != musaSuccess) {
    std::printf("SETUP FAIL musaMalloc(proxyCtx)\n");
    return false;
  }
  mcclGinProxyGpuCtx_t ctx{};
  ctx.nranks = 1;
  ctx.queueSize = queueSize;
  ctx.queues = state->queueDev;
  ctx.pis = state->piDev;
  ctx.cis = state->ciDev;
  musaError_t err = musaMemcpy(state->ctxDev, &ctx, sizeof(ctx),
                               musaMemcpyHostToDevice);
  if (err != musaSuccess) {
    std::printf("SETUP FAIL musaMemcpy(proxyCtx): %s\n",
                musaGetErrorString(err));
    return false;
  }
  return true;
}

static void teardownQueue(QueueState* state) {
  if (state->ctxDev != nullptr) musaFree(state->ctxDev);
  if (state->queueHost != nullptr) musaFreeHost(state->queueHost);
  if (state->piHost != nullptr) musaFreeHost(state->piHost);
  if (state->ciHost != nullptr) musaFreeHost(state->ciHost);
  if (state->doneHost != nullptr) musaFreeHost(state->doneHost);
}

static bool runMode(const char* name, int mode, uint32_t queueSize,
                    uint32_t iterations, uint64_t pollTimeoutNs,
                    bool expectCorruption, bool zeroSlot,
                    bool fenceBeforeCredit) {
  std::printf("BEGIN mode=%s queue=%u iterations=%u host_zero=%d host_fence=%d\n",
              name, queueSize, iterations, zeroSlot ? 1 : 0,
              fenceBeforeCredit ? 1 : 0);
  QueueState state{};
  if (!setupQueue(queueSize, &state)) {
    teardownQueue(&state);
    return false;
  }

  HostPollArgs args{};
  args.state = &state;
  args.modeName = name;
  args.iterations = iterations;
  args.pollTimeoutNs = pollTimeoutNs;
  args.zeroSlot = zeroSlot;
  args.fenceBeforeCredit = fenceBeforeCredit;
  pthread_t reader{};
  if (pthread_create(&reader, nullptr, hostPoll, &args) != 0) {
    std::printf("SETUP FAIL pthread_create\n");
    teardownQueue(&state);
    return false;
  }

  producerKernel<<<1, 1>>>(state.ctxDev, state.doneDev, iterations, mode);
  musaError_t launchErr = musaGetLastError();
  if (launchErr != musaSuccess) {
    std::printf("RUN FAIL %s queue=%u launch: %s\n", name, queueSize,
                musaGetErrorString(launchErr));
    __atomic_store_n(&state.ciHost[0], iterations + 1u, __ATOMIC_RELEASE);
  }
  pthread_join(reader, nullptr);

  if (launchErr == musaSuccess) {
    launchErr = musaDeviceSynchronize();
    if (launchErr != musaSuccess) {
      std::printf("RUN FAIL %s queue=%u device: %s\n", name, queueSize,
                  musaGetErrorString(launchErr));
    }
  }

  const bool deviceDone =
      *reinterpret_cast<volatile uint64_t*>(state.doneHost) == kDeviceDoneMagic;
  std::printf(
      "RESULT mode=%s queue=%u iterations=%u failures=%" PRIu64
      " timeout=%d checker=%d done=%d",
      name, queueSize, iterations, args.failures, args.timedOut ? 1 : 0,
      args.checkerPassed ? 1 : 0, deviceDone ? 1 : 0);
  if (args.timedOut) {
    std::printf(" pi=%u ci=%u",
                __atomic_load_n(&state.piHost[0], __ATOMIC_ACQUIRE),
                __atomic_load_n(&state.ciHost[0], __ATOMIC_ACQUIRE));
  } else if (args.failures != 0) {
    std::printf(" first_gen=%" PRIu64 " first_qword=%" PRIu64
                " expected=0x%016" PRIx64 " observed=0x%016" PRIx64
                " previous_lap=0x%016" PRIx64,
                args.firstBadGeneration, args.firstBadQword,
                args.firstBadExpected, args.firstBadObserved,
                args.firstBadPrevious);
  }
  std::printf("\n");

  const bool deviceFailed = launchErr != musaSuccess;
  // A wedged kernel cannot be torn down reliably; exit without running MUSA
  // teardown so a queued run terminates instead of hanging its worker.
  if (deviceFailed || args.timedOut) {
    std::printf("ABORT mode=%s\n", name);
    std::fflush(stdout);
    _exit(3);
  }

  teardownQueue(&state);
  if (expectCorruption) {
    if (args.failures == 0) {
      std::printf("CONTROL FAIL mode=%s: expected a mixed-generation GFD\n",
                  name);
      return false;
    }
    std::printf("CONTROL PASS mode=%s: checker detected %" PRIu64
                " mixed-generation GFDs\n",
                name, args.failures);
    return true;
  }
  return args.failures == 0 && args.checkerPassed;
}

static uint32_t parseU32(const char* value, uint32_t fallback) {
  if (value == nullptr || *value == '\0') return fallback;
  char* end = nullptr;
  unsigned long parsed = std::strtoul(value, &end, 0);
  return end != value && *end == '\0' ? static_cast<uint32_t>(parsed)
                                      : fallback;
}

static bool nameMatches(const char* list, const char* name) {
  // Comma-separated mode list; "all" selects every mode.
  if (std::strcmp(list, "all") == 0) return true;
  const char* cursor = list;
  const size_t nameLen = std::strlen(name);
  while (*cursor != '\0') {
    const char* comma = std::strchr(cursor, ',');
    const size_t len =
        comma == nullptr ? std::strlen(cursor)
                         : static_cast<size_t>(comma - cursor);
    if (len == nameLen && std::strncmp(cursor, name, len) == 0) return true;
    if (comma == nullptr) break;
    cursor = comma + 1;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  setbuf(stdout, nullptr);
  uint32_t iterations = kDefaultIterations;
  uint32_t queueSize = kDefaultQueueSize;
  uint32_t pollTimeoutMs = 2000;
  const char* selectedModes = "postgfd";
  bool expectCorruption = false;
  bool zeroSlot = true;
  bool fenceBeforeCredit = false;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
      iterations = parseU32(argv[++i], iterations);
    } else if (std::strcmp(argv[i], "--queue-size") == 0 && i + 1 < argc) {
      queueSize = parseU32(argv[++i], queueSize);
    } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      selectedModes = argv[++i];
    } else if (std::strcmp(argv[i], "--poll-timeout-ms") == 0 &&
               i + 1 < argc) {
      pollTimeoutMs = parseU32(argv[++i], pollTimeoutMs);
    } else if (std::strcmp(argv[i], "--expect-corruption") == 0) {
      expectCorruption = true;
    } else if (std::strcmp(argv[i], "--no-host-zero") == 0) {
      zeroSlot = false;
    } else if (std::strcmp(argv[i], "--host-fence") == 0) {
      fenceBeforeCredit = true;
    } else {
      std::printf(
          "usage: %s [--iterations N] [--queue-size N] "
          "[--mode raw|postgfd|clear8|fence8|release|all[,mode...]] "
          "[--poll-timeout-ms N] [--expect-corruption] "
          "[--no-host-zero] [--host-fence]\n",
          argv[0]);
      return 2;
    }
  }

  if (iterations == 0 || queueSize == 0 || pollTimeoutMs == 0 ||
      (queueSize & (queueSize - 1)) != 0) {
    std::printf("RESULT INVALID_ARGUMENTS iterations=%u queue=%u\n",
                iterations, queueSize);
    return 2;
  }

  if (!runCheckerSelfTest()) {
    std::printf("RESULT CHECKER_SELF_TEST_FAILED\n");
    return 2;
  }
  std::printf("CHECKER PASS\n");

  musaError_t err = musaSetDeviceFlags(musaDeviceMapHost);
  if (err != musaSuccess) {
    std::printf("SETUP FAIL musaSetDeviceFlags: %s\n",
                musaGetErrorString(err));
    return 2;
  }
  err = musaSetDevice(0);
  if (err != musaSuccess) {
    std::printf("SETUP FAIL musaSetDevice: %s\n", musaGetErrorString(err));
    return 2;
  }

  const uint64_t pollTimeoutNs =
      static_cast<uint64_t>(pollTimeoutMs) * 1000000ull;
  bool allOkay = true;
  bool ranAny = false;
  for (const ModeSpec& spec : kModeSpecs) {
    if (!nameMatches(selectedModes, spec.name)) continue;
    ranAny = true;
    const bool okay =
        runMode(spec.name, spec.mode, queueSize, iterations, pollTimeoutNs,
                expectCorruption && spec.mode == kPublishRaw, zeroSlot,
                fenceBeforeCredit);
    allOkay = allOkay && okay;
  }
  if (!ranAny) {
    std::printf("RESULT INVALID_MODE modes=%s\n", selectedModes);
    return 2;
  }

  std::printf("SUMMARY %s\n", allOkay ? "PASS" : "FAIL");
  return allOkay ? 0 : 1;
}
