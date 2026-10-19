/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "musa_runtime.h"
#include "mccl.h"
#include "utils.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define COUNT 257

template<typename Expected>
static bool checkClose(const char* name, int rank, const float* data,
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

void* symmetricFallback(int myRank, int totalRanks, int localDevice, int) {
  // Keep the example deterministic by default while allowing CI to exercise
  // the native GIN selection with MCCL_SYM_GIN_KERNELS_ENABLE=1.
  if (getenv("MCCL_SYM_GIN_KERNELS_ENABLE") == NULL)
    setenv("MCCL_SYM_GIN_KERNELS_ENABLE", "0", 1);

  mcclUniqueId id;
  mcclComm_t comm = NULL;
  if (myRank == 0) {
    printf("Starting symmetric registered collective fallback example\n");
    MCCLCHECK(mcclGetUniqueId(&id));
  }
  util_broadcast(0, myRank, &id);

  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, totalRanks, id, myRank));

  const size_t bytes = COUNT * sizeof(float);
  const size_t allBytes = COUNT * totalRanks * sizeof(float);
  void *dAgSend = NULL, *dAgRecv = NULL, *dRsSend = NULL, *dRsRecv = NULL;
  mcclWindow_t agSendWin = NULL, agRecvWin = NULL, rsSendWin = NULL, rsRecvWin = NULL;
  MCCLCHECK(mcclMemAlloc(&dAgSend, bytes));
  MCCLCHECK(mcclMemAlloc(&dAgRecv, allBytes));
  MCCLCHECK(mcclMemAlloc(&dRsSend, allBytes));
  MCCLCHECK(mcclMemAlloc(&dRsRecv, bytes));

  MCCLCHECK(mcclCommWindowRegister(comm, dAgSend, bytes, &agSendWin,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, dAgRecv, allBytes, &agRecvWin,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, dRsSend, allBytes, &rsSendWin,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, dRsRecv, bytes, &rsRecvWin,
                                   MCCL_WIN_COLL_SYMMETRIC));

  float* host = (float*)malloc(allBytes);
  for (size_t i = 0; i < COUNT; ++i) {
    host[i] = (float)(myRank * 1000) + (float)i;
  }
  MUSACHECK(musaMemcpy(dAgSend, host, bytes, musaMemcpyHostToDevice));
  for (int dst = 0; dst < totalRanks; ++dst) {
    for (size_t i = 0; i < COUNT; ++i) {
      host[dst * COUNT + i] = (float)(myRank + dst * 10) + 0.001f * (float)i;
    }
  }
  MUSACHECK(musaMemcpy(dRsSend, host, allBytes, musaMemcpyHostToDevice));
  MUSACHECK(musaMemset(dAgRecv, 0, allBytes));
  MUSACHECK(musaMemset(dRsRecv, 0, bytes));

  musaStream_t stream;
  MUSACHECK(musaStreamCreate(&stream));

  MCCLCHECK(mcclAllGather(dAgSend, dAgRecv, COUNT, mcclFloat, comm, stream));
  MCCLCHECK(mcclReduceScatter(dRsSend, dRsRecv, COUNT, mcclFloat, mcclSum,
                              comm, stream));
  MUSACHECK(musaStreamSynchronize(stream));

  bool ok = true;
  MUSACHECK(musaMemcpy(host, dAgRecv, allBytes, musaMemcpyDeviceToHost));
  for (int src = 0; src < totalRanks && ok; ++src) {
    ok &= checkClose("mcclAllGather fallback", myRank, host + src * COUNT, COUNT,
                     [src] (int, size_t i) {
                       return (float)(src * 1000) + (float)i;
                     });
  }

  MUSACHECK(musaMemcpy(host, dRsRecv, bytes, musaMemcpyDeviceToHost));
  const float rankSum = (float)(totalRanks * (totalRanks - 1) / 2);
  ok &= checkClose("mcclReduceScatter fallback", myRank, host, COUNT,
                   [=] (int rank, size_t i) {
                     return rankSum + (float)(rank * 10 * totalRanks) +
                            0.001f * (float)i * totalRanks;
                   });

  free(host);
  MCCLCHECK(mcclCommWindowDeregister(comm, agSendWin));
  MCCLCHECK(mcclCommWindowDeregister(comm, agRecvWin));
  MCCLCHECK(mcclCommWindowDeregister(comm, rsSendWin));
  MCCLCHECK(mcclCommWindowDeregister(comm, rsRecvWin));
  MCCLCHECK(mcclMemFree(dAgSend));
  MCCLCHECK(mcclMemFree(dAgRecv));
  MCCLCHECK(mcclMemFree(dRsSend));
  MCCLCHECK(mcclMemFree(dRsRecv));
  MUSACHECK(musaStreamDestroy(stream));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));

  if (!ok) {
    exit(EXIT_FAILURE);
  }
  if (myRank == 0) printf("OK: symmetric registered collective fallback\n");
  return NULL;
}

int main(int argc, char* argv[]) {
  return run_example(argc, argv, symmetricFallback);
}
