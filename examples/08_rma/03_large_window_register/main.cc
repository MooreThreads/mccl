/*
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Large symmetric-window registration around the 2 GiB boundary.
 *
 * The RMA proxy registers every symmetric window with the RMA backend in one
 * call (`regMrSym(..., size_t size, ...)`). A 32-bit truncation anywhere on
 * that path is invisible while the window is small and only shows up once a
 * window crosses 2 GiB (INT_MAX).
 *
 * This example therefore:
 *   1. allocates a device buffer of an exact size and registers it as a
 *      symmetric window,
 *   2. writes 4 bytes through RMA into the last 4 bytes of the peer window and
 *      reads them back, so a truncated memory registration is detected even
 *      when the registration call itself succeeds.
 */

#include "musa_runtime.h"
#include "mccl.h"
#include "utils.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr size_t kKiB = 1024ull;
constexpr size_t kMiB = 1024ull * kKiB;
constexpr size_t kGiB = 1024ull * kMiB;

struct Options {
  std::vector<size_t> sizes;
  bool tailCheck = true;
  int repeat = 1;
};

Options gOptions;

size_t parseSize(const char* text, bool* ok) {
  char* end = nullptr;
  unsigned long long value = strtoull(text, &end, 0);
  *ok = end != text;
  if (!*ok) return 0;
  size_t scale = 1;
  if (*end != '\0') {
    switch (*end) {
      case 'k':
      case 'K':
        scale = kKiB;
        break;
      case 'm':
      case 'M':
        scale = kMiB;
        break;
      case 'g':
      case 'G':
        scale = kGiB;
        break;
      default:
        *ok = false;
        return 0;
    }
    ++end;
  }
  if (*end != '\0') {
    *ok = false;
    return 0;
  }
  return static_cast<size_t>(value) * scale;
}

bool parseSizes(const char* text, std::vector<size_t>* sizes) {
  std::string list(text);
  size_t begin = 0;
  while (begin <= list.size()) {
    size_t comma = list.find(',', begin);
    std::string item =
        list.substr(begin, comma == std::string::npos ? std::string::npos : comma - begin);
    bool ok = false;
    size_t bytes = parseSize(item.c_str(), &ok);
    if (!ok || bytes == 0) {
      fprintf(stderr, "Invalid --sizes item '%s'\n", item.c_str());
      return false;
    }
    sizes->push_back(bytes);
    if (comma == std::string::npos) break;
    begin = comma + 1;
  }
  return true;
}

void usage(const char* prog) {
  fprintf(stderr,
          "Usage: %s [--sizes 2047M,2048M,2049M,2560M] [--no-tail-check] [--repeat N]\n"
          "  Default sizes are 2048M-4M, 2048M, 2048M+4M and 2560M.\n"
          "  Sizes accept optional K/M/G suffixes.\n"
          "  --repeat runs the register/deregister cycle N times per size.\n",
          prog);
}

Options parseArgs(int argc, char** argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--sizes") == 0 && i + 1 < argc) {
      opts.sizes.clear();
      if (!parseSizes(argv[++i], &opts.sizes)) std::exit(2);
    } else if (strcmp(argv[i], "--no-tail-check") == 0) {
      opts.tailCheck = false;
    } else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
      opts.repeat = atoi(argv[++i]);
      if (opts.repeat <= 0) {
        fprintf(stderr, "--repeat must be positive\n");
        std::exit(2);
      }
    } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
      usage(argv[0]);
      std::exit(0);
    } else {
      fprintf(stderr, "Unknown argument '%s'\n", argv[i]);
      usage(argv[0]);
      std::exit(2);
    }
  }
  if (opts.sizes.empty()) {
    opts.sizes = {2 * kGiB - 4 * kMiB, 2 * kGiB, 2 * kGiB + 4 * kMiB,
                  2 * kGiB + kGiB / 2};
  }
  return opts;
}

const char* resultName(mcclResult_t result) {
  switch (result) {
    case mcclSuccess: return "success";
    case mcclUnhandledMusaError: return "unhandledMusaError";
    case mcclSystemError: return "systemError";
    case mcclInternalError: return "internalError";
    case mcclInvalidArgument: return "invalidArgument";
    case mcclInvalidUsage: return "invalidUsage";
    case mcclRemoteError: return "remoteError";
    case mcclInProgress: return "inProgress";
    case mcclTimeout: return "timeout";
    default: return "other";
  }
}

struct CaseResult {
  size_t bytes = 0;
  mcclResult_t allocResult = mcclSuccess;
  mcclResult_t registerResult = mcclSuccess;
  mcclResult_t tailResult = mcclSuccess;
  double registerMs = 0;
  bool ran = true;
};

bool checkTail(mcclComm_t comm, int rank, int totalRanks, char* buffer,
               size_t bytes, mcclWindow_t window, musaStream_t stream) {
  if (totalRanks < 2) return true;
  const int next = (rank + 1) % totalRanks;
  const int prev = (rank + totalRanks - 1) % totalRanks;
  // The first 4 bytes carry this rank's marker and are the RMA source; the
  // last 4 bytes are the destination and stay zero until the peer writes them.
  char* marker = buffer;
  char* tail = buffer + bytes - 4;
  MUSACHECK(musaMemset(marker, rank + 1, 4));
  MUSACHECK(musaMemset(tail, 0, 4));

  // mcclPutSignal contributes one signal and mcclSignal a second one, so each
  // rank waits for two arrivals before reading the peer's tail write.
  MCCLCHECK(mcclGroupStart());
  MCCLCHECK(mcclPutSignal(marker, 4, mcclUint8, next, window, bytes - 4, 0, 0, 0,
                          comm, stream));
  MCCLCHECK(mcclSignal(next, 0, 0, 0, comm, stream));
  mcclWaitSignalDesc_t desc = {2, prev, 0, 0};
  MCCLCHECK(mcclWaitSignal(1, &desc, comm, stream));
  MCCLCHECK(mcclGroupEnd());
  MUSACHECK(musaStreamSynchronize(stream));

  unsigned char got[4] = {};
  MUSACHECK(musaMemcpy(got, tail, sizeof(got), musaMemcpyDeviceToHost));
  const unsigned char expected = static_cast<unsigned char>(prev + 1);
  for (unsigned char value : got) {
    if (value != expected) {
      fprintf(stderr,
              "rank %d tail mismatch at %zu: got %u expected %u (peer marker)\n",
              rank, bytes - 4, static_cast<unsigned>(value),
              static_cast<unsigned>(expected));
      return false;
    }
  }
  return true;
}

CaseResult runCase(mcclComm_t comm, int rank, int totalRanks, size_t bytes) {
  CaseResult result;
  result.bytes = bytes;

  void* buffer = nullptr;
  result.allocResult = mcclMemAlloc(&buffer, bytes);
  if (result.allocResult != mcclSuccess) {
    result.ran = false;
    return result;
  }

  musaStream_t stream = nullptr;
  MUSACHECK(musaStreamCreate(&stream));

  for (int iteration = 0; iteration < gOptions.repeat; ++iteration) {
    mcclWindow_t window = nullptr;
    auto begin = std::chrono::steady_clock::now();
    result.registerResult = mcclCommWindowRegister(
        comm, buffer, bytes, &window, MCCL_WIN_COLL_SYMMETRIC);
    auto end = std::chrono::steady_clock::now();
    result.registerMs =
        std::chrono::duration<double, std::milli>(end - begin).count();

    if (result.registerResult != mcclSuccess) {
      result.ran = false;
      break;
    }

    if (gOptions.tailCheck && iteration == 0) {
      result.tailResult = checkTail(comm, rank, totalRanks,
                                    static_cast<char*>(buffer), bytes, window,
                                    stream)
                              ? mcclSuccess
                              : mcclRemoteError;
    }

    result.registerResult = mcclCommWindowDeregister(comm, window);
    if (result.registerResult != mcclSuccess) break;
  }

  MUSACHECK(musaStreamSynchronize(stream));
  MUSACHECK(musaStreamDestroy(stream));
  mcclResult_t freeResult = mcclMemFree(buffer);
  if (freeResult != mcclSuccess && result.registerResult == mcclSuccess) {
    result.registerResult = freeResult;
  }
  return result;
}

void* largeWindowExample(int rank, int totalRanks, int localDevice, int) {
  mcclComm_t comm = nullptr;
  mcclUniqueId id;
  if (rank == 0) MCCLCHECK(mcclGetUniqueId(&id));
  util_broadcast(0, rank, &id);

  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, totalRanks, id, rank));

  mcclCommProperties properties = MCCL_COMM_PROPERTIES_INITIALIZER;
  if (mcclCommQueryProperties(comm, &properties) == mcclSuccess && rank == 0) {
    printf("ginType=%d ranks=%d\n", static_cast<int>(properties.ginType),
           totalRanks);
    fflush(stdout);
  }

  bool ok = true;
  for (size_t bytes : gOptions.sizes) {
    CaseResult result = runCase(comm, rank, totalRanks, bytes);
    if (rank == 0) {
      if (!result.ran) {
        printf("RESULT size=%zu alloc=%s register=%s\n", result.bytes,
               resultName(result.allocResult),
               resultName(result.registerResult));
      } else {
        printf("RESULT size=%zu alloc=%s register=%s tail=%s register_ms=%.1f\n",
               result.bytes, resultName(result.allocResult),
               resultName(result.registerResult), resultName(result.tailResult),
               result.registerMs);
      }
      fflush(stdout);
    }
    ok = ok && result.ran && result.registerResult == mcclSuccess &&
         result.tailResult == mcclSuccess;
  }

  mcclResult_t finalizeResult = mcclCommFinalize(comm);
  mcclResult_t destroyResult = mcclCommDestroy(comm);
  if (finalizeResult != mcclSuccess || destroyResult != mcclSuccess) ok = false;
  return ok ? nullptr : reinterpret_cast<void*>(1);
}

}  // namespace

int main(int argc, char* argv[]) {
  gOptions = parseArgs(argc, argv);
  return run_example(argc, argv, largeWindowExample);
}
