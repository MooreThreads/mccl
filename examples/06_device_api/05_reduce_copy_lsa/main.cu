/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "musa_runtime.h"
#include "mccl.h"
#include "mccl_device.h"
#include "utils.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CTA_COUNT 1
#define THREADS_PER_CTA 128
#define COUNT 257
#define LOCAL_SRC 3
#define LOCAL_DST 2

__global__ void reduceCopyLsaKernel(mcclWindow_t sendWin, mcclWindow_t reduceWin,
                                    mcclWindow_t copyWin, mcclWindow_t reduceCopyWin,
                                    float* copySrc, float* localSrc,
                                    float* localReduce, float* localCopy,
                                    float* localReduceCopy, int* multimemSupported,
                                    mcclDevComm devComm) {
  mcclCoopCta coop;
  mcclLsaBarrierSession<mcclCoopCta> bar {
      coop, devComm, mcclTeamLsa(devComm), devComm.lsaBarrier, blockIdx.x };

  bar.sync(coop, musa::memory_order_acquire);

  mcclLsaReduceSum<float>(coop, sendWin, 0,
                          (float*)mcclGetLocalPointer(reduceWin, 0),
                          COUNT, devComm);
  bar.sync(coop, musa::memory_order_release);
  bar.sync(coop, musa::memory_order_acquire);

  if (devComm.lsaRank == 0) {
    mcclLsaCopy<float>(coop, copySrc, copyWin, 0, COUNT, devComm);
  }
  bar.sync(coop, musa::memory_order_release);
  bar.sync(coop, musa::memory_order_acquire);

  mcclLsaReduceSumCopy<float>(coop, sendWin, 0, reduceCopyWin, 0, COUNT, devComm);
  mcclLocalReduceSum<float>(coop, LOCAL_SRC, localSrc, COUNT, localReduce, COUNT);
  mcclLocalCopy<float>(coop, localSrc, LOCAL_DST, localCopy, COUNT, COUNT);
  mcclLocalReduceSumCopy<float>(coop, LOCAL_SRC, localSrc, COUNT,
                                LOCAL_DST, localReduceCopy, COUNT, COUNT);

  if (threadIdx.x == 0) {
    *multimemSupported =
        mccl::utility::multimemReduceCopyNativeSupported() ? 1 : 0;
  }
  bar.sync(coop, musa::memory_order_release);
}

template<typename Expected>
static bool checkArray(const char* name, int rank, const float* data,
                       size_t count, Expected expected) {
  for (size_t i = 0; i < count; ++i) {
    float exp = expected(rank, i);
    if (fabsf(data[i] - exp) > 1e-4f) {
      printf("  Rank %d: %s mismatch at %zu: got %.3f expected %.3f\n",
             rank, name, i, data[i], exp);
      return false;
    }
  }
  return true;
}

static float expectedRankSum(int totalRanks, size_t i) {
  return (float)(totalRanks * (totalRanks - 1) / 2) + 0.001f * (float)i * totalRanks;
}

void* reduceCopyLsa(int myRank, int totalRanks, int localDevice, int) {
  mcclUniqueId id;
  mcclComm_t comm = NULL;

  if (myRank == 0) {
    printf("Starting Device API reduce_copy LSA example\n");
    MCCLCHECK(mcclGetUniqueId(&id));
  }
  util_broadcast(0, myRank, &id);

  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, totalRanks, id, myRank));

  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &props));
  if (!props.deviceApiSupport || props.nLsaTeams != 1) {
    printf("  Rank %d: SKIP: Device API requires a single LSA team here\n", myRank);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return NULL;
  }

  const size_t bytes = COUNT * sizeof(float);
  const size_t localBytes = LOCAL_SRC * COUNT * sizeof(float);
  const size_t localDstBytes = LOCAL_DST * COUNT * sizeof(float);

  void *dSend = NULL, *dReduce = NULL, *dCopy = NULL, *dReduceCopy = NULL;
  float *dCopySrc = NULL, *dLocalSrc = NULL, *dLocalReduce = NULL;
  float *dLocalCopy = NULL, *dLocalReduceCopy = NULL;
  int* dMultimemSupported = NULL;
  mcclWindow_t sendWin = NULL, reduceWin = NULL, copyWin = NULL, reduceCopyWin = NULL;

  MCCLCHECK(mcclMemAlloc(&dSend, bytes));
  MCCLCHECK(mcclMemAlloc(&dReduce, bytes));
  MCCLCHECK(mcclMemAlloc(&dCopy, bytes));
  MCCLCHECK(mcclMemAlloc(&dReduceCopy, bytes));
  MUSACHECK(musaMalloc(&dCopySrc, bytes));
  MUSACHECK(musaMalloc(&dLocalSrc, localBytes));
  MUSACHECK(musaMalloc(&dLocalReduce, bytes));
  MUSACHECK(musaMalloc(&dLocalCopy, localDstBytes));
  MUSACHECK(musaMalloc(&dLocalReduceCopy, localDstBytes));
  MUSACHECK(musaMalloc(&dMultimemSupported, sizeof(int)));

  float* h = (float*)malloc(localDstBytes > localBytes ? localDstBytes : localBytes);
  for (size_t i = 0; i < COUNT; ++i) h[i] = (float)myRank + 0.001f * (float)i;
  MUSACHECK(musaMemcpy(dSend, h, bytes, musaMemcpyHostToDevice));
  for (size_t i = 0; i < COUNT; ++i) h[i] = 1000.0f + (float)i;
  MUSACHECK(musaMemcpy(dCopySrc, h, bytes, musaMemcpyHostToDevice));
  for (int s = 0; s < LOCAL_SRC; ++s) {
    for (size_t i = 0; i < COUNT; ++i) {
      h[s * COUNT + i] = (float)(myRank * 100 + s * 10) + (float)i;
    }
  }
  MUSACHECK(musaMemcpy(dLocalSrc, h, localBytes, musaMemcpyHostToDevice));

  MUSACHECK(musaMemset(dReduce, 0, bytes));
  MUSACHECK(musaMemset(dCopy, 0, bytes));
  MUSACHECK(musaMemset(dReduceCopy, 0, bytes));
  MUSACHECK(musaMemset(dLocalReduce, 0, bytes));
  MUSACHECK(musaMemset(dLocalCopy, 0, localDstBytes));
  MUSACHECK(musaMemset(dLocalReduceCopy, 0, localDstBytes));
  MUSACHECK(musaMemset(dMultimemSupported, -1, sizeof(int)));

  MCCLCHECK(mcclCommWindowRegister(comm, dSend, bytes, &sendWin,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, dReduce, bytes, &reduceWin,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, dCopy, bytes, &copyWin,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, dReduceCopy, bytes, &reduceCopyWin,
                                   MCCL_WIN_COLL_SYMMETRIC));

  musaStream_t stream;
  MUSACHECK(musaStreamCreate(&stream));
  mcclDevComm devComm = {};
  mcclDevCommRequirements reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaBarrierCount = CTA_COUNT;
  MCCLCHECK(mcclDevCommCreate(comm, &reqs, &devComm));

  reduceCopyLsaKernel<<<CTA_COUNT, THREADS_PER_CTA, 0, stream>>>(
      sendWin, reduceWin, copyWin, reduceCopyWin, dCopySrc, dLocalSrc,
      dLocalReduce, dLocalCopy, dLocalReduceCopy, dMultimemSupported, devComm);
  MUSACHECK(musaGetLastError());
  MUSACHECK(musaStreamSynchronize(stream));

  bool ok = true;
  MUSACHECK(musaMemcpy(h, dReduce, bytes, musaMemcpyDeviceToHost));
  for (size_t i = 0; i < COUNT && ok; ++i) {
    float exp = expectedRankSum(totalRanks, i);
    if (fabsf(h[i] - exp) > 1e-4f) {
      printf("  Rank %d: mcclLsaReduceSum mismatch at %zu: got %.3f expected %.3f\n",
             myRank, i, h[i], exp);
      ok = false;
    }
  }

  MUSACHECK(musaMemcpy(h, dCopy, bytes, musaMemcpyDeviceToHost));
  ok &= checkArray("mcclLsaCopy", myRank, h, COUNT,
                   [] (int, size_t i) { return 1000.0f + (float)i; });

  MUSACHECK(musaMemcpy(h, dReduceCopy, bytes, musaMemcpyDeviceToHost));
  for (size_t i = 0; i < COUNT && ok; ++i) {
    float exp = expectedRankSum(totalRanks, i);
    if (fabsf(h[i] - exp) > 1e-4f) {
      printf("  Rank %d: mcclLsaReduceSumCopy mismatch at %zu: got %.3f expected %.3f\n",
             myRank, i, h[i], exp);
      ok = false;
    }
  }

  MUSACHECK(musaMemcpy(h, dLocalReduce, bytes, musaMemcpyDeviceToHost));
  ok &= checkArray("mcclLocalReduceSum", myRank, h, COUNT,
                   [] (int rank, size_t i) {
                     return (float)(rank * 300 + 30) + 3.0f * (float)i;
                   });

  MUSACHECK(musaMemcpy(h, dLocalCopy, localDstBytes, musaMemcpyDeviceToHost));
  for (int d = 0; d < LOCAL_DST && ok; ++d) {
    ok &= checkArray("mcclLocalCopy", myRank, h + d * COUNT, COUNT,
                     [] (int rank, size_t i) {
                       return (float)(rank * 100) + (float)i;
                     });
  }

  MUSACHECK(musaMemcpy(h, dLocalReduceCopy, localDstBytes, musaMemcpyDeviceToHost));
  for (int d = 0; d < LOCAL_DST && ok; ++d) {
    ok &= checkArray("mcclLocalReduceSumCopy", myRank, h + d * COUNT, COUNT,
                     [] (int rank, size_t i) {
                       return (float)(rank * 300 + 30) + 3.0f * (float)i;
                     });
  }

  int multimemSupported = -1;
  MUSACHECK(musaMemcpy(&multimemSupported, dMultimemSupported, sizeof(int),
                       musaMemcpyDeviceToHost));
  if (multimemSupported != 0) {
    printf("  Rank %d: FAIL: S5000 multimem reduce-copy should be unsupported\n", myRank);
    ok = false;
  }

  free(h);
  MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
  MCCLCHECK(mcclCommWindowDeregister(comm, sendWin));
  MCCLCHECK(mcclCommWindowDeregister(comm, reduceWin));
  MCCLCHECK(mcclCommWindowDeregister(comm, copyWin));
  MCCLCHECK(mcclCommWindowDeregister(comm, reduceCopyWin));
  MCCLCHECK(mcclMemFree(dSend));
  MCCLCHECK(mcclMemFree(dReduce));
  MCCLCHECK(mcclMemFree(dCopy));
  MCCLCHECK(mcclMemFree(dReduceCopy));
  MUSACHECK(musaFree(dCopySrc));
  MUSACHECK(musaFree(dLocalSrc));
  MUSACHECK(musaFree(dLocalReduce));
  MUSACHECK(musaFree(dLocalCopy));
  MUSACHECK(musaFree(dLocalReduceCopy));
  MUSACHECK(musaFree(dMultimemSupported));
  MUSACHECK(musaStreamDestroy(stream));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));

  if (!ok) {
    exit(EXIT_FAILURE);
  }
  if (myRank == 0) printf("OK: Device API reduce_copy LSA/local primitives\n");
  return NULL;
}

int main(int argc, char* argv[]) {
  return run_example(argc, argv, reduceCopyLsa);
}
