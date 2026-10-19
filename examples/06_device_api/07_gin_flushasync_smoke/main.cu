/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "musa_runtime.h"
#include "mccl.h"
#include "mccl_device.h"
#include "utils.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MCCL_DEVICE_CTA_COUNT 1
#define MCCL_DEVICE_THREADS_PER_CTA 256

static void* failRank(int myRank, const char* msg) {
  printf("  Rank %d: FAIL: %s\n", myRank, msg);
  exit(EXIT_FAILURE);
  return (void*)1;
}

__global__ void GinFlushAsyncSmokeKernel(mcclWindow_t putSrcWin,
                                         mcclWindow_t putDstWin,
                                         mcclWindow_t getSrcWin,
                                         mcclWindow_t getDstWin,
                                         struct mcclDevComm devComm) {
  mcclGin barrierGin{devComm, 0};
  mcclGin_BackendOne<MCCL_NET_DEVICE_GIN_PROXY> gin{devComm, 0};
  mcclTeam world = mcclTeamWorld(devComm);
  mcclGinRequest_t request{};
  int peer = (world.rank + 1) % world.nRanks;

  mcclGinBarrierSession<mcclCoopCta> bar{mcclCoopCta(), barrierGin, mcclTeamTagWorld(), 0};
  bar.sync(mcclCoopCta(), musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);

  gin.put(world, peer,
          putDstWin, world.rank * sizeof(int),
          putSrcWin, 0,
          sizeof(int),
          mcclGin_None{}, mcclGin_None{}, mcclCoopCta{});

  gin.get(world, peer,
          getDstWin, 0,
          getSrcWin, 0,
          sizeof(int),
          mcclCoopCta{});

  gin.flushAsync(world, peer, &request, mcclCoopCta{});
  gin.wait(request, mcclCoopCta{});

  bar.sync(mcclCoopCta(), musa::memory_order_release, mcclGinFenceLevel::Relaxed);
}

void* ginFlushAsyncSmoke(int myRank, int totalRanks, int localDevice, int) {
  if (totalRanks < 2) {
    if (myRank == 0) {
      printf("SKIP: gin_flushasync_smoke requires at least 2 ranks\n");
    }
    return NULL;
  }

  mcclUniqueId id;
  mcclComm_t comm = NULL;

  if (myRank == 0) {
    printf("Starting GIN flushAsync/wait smoke example\n");
    MCCLCHECK(mcclGetUniqueId(&id));
  }
  util_broadcast(0, myRank, &id);

  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, totalRanks, id, myRank));

  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &props));
  if (!props.deviceApiSupport) {
    printf("  Rank %d: SKIP: Device API is not available on this communicator\n", myRank);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return NULL;
  }
  if (props.ginType == MCCL_GIN_TYPE_NONE) {
    printf("  Rank %d: SKIP: GIN is not available on this communicator\n", myRank);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return NULL;
  }
  if (props.ginType != MCCL_GIN_TYPE_PROXY) {
    printf("  Rank %d: SKIP: gin_flushasync_smoke requires proxy GIN backend (got %d)\n",
           myRank, (int)props.ginType);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return NULL;
  }

  int hPutSrc = 1000 + myRank;
  int hGetSrc = 2000 + myRank;
  int* hPutRecv = (int*)calloc((size_t)totalRanks, sizeof(int));
  int hGetDst = 0;
  if (hPutRecv == NULL) {
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "failed to allocate host receive buffer");
  }

  void* dPutSrc = NULL;
  void* dPutDst = NULL;
  void* dGetSrc = NULL;
  void* dGetDst = NULL;
  mcclWindow_t putSrcWin = NULL;
  mcclWindow_t putDstWin = NULL;
  mcclWindow_t getSrcWin = NULL;
  mcclWindow_t getDstWin = NULL;

  const size_t putDstBytes = (size_t)totalRanks * sizeof(int);
  MCCLCHECK(mcclMemAlloc(&dPutSrc, sizeof(int)));
  MCCLCHECK(mcclMemAlloc(&dPutDst, putDstBytes));
  MCCLCHECK(mcclMemAlloc(&dGetSrc, sizeof(int)));
  MCCLCHECK(mcclMemAlloc(&dGetDst, sizeof(int)));

  MUSACHECK(musaMemcpy(dPutSrc, &hPutSrc, sizeof(int), musaMemcpyHostToDevice));
  MUSACHECK(musaMemcpy(dGetSrc, &hGetSrc, sizeof(int), musaMemcpyHostToDevice));
  MUSACHECK(musaMemset(dPutDst, 0, putDstBytes));
  MUSACHECK(musaMemset(dGetDst, 0, sizeof(int)));

  MCCLCHECK(mcclCommWindowRegister(comm, dPutSrc, sizeof(int), &putSrcWin,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, dPutDst, putDstBytes, &putDstWin,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, dGetSrc, sizeof(int), &getSrcWin,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, dGetDst, sizeof(int), &getDstWin,
                                   MCCL_WIN_COLL_SYMMETRIC));

  mcclDevCommRequirements_t reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.worldGinBarrierCount = MCCL_DEVICE_CTA_COUNT;
  reqs.ginConnectionType = MCCL_GIN_CONNECTION_FULL;

  mcclDevComm_t devComm = {};
  MCCLCHECK(mcclDevCommCreate(comm, &reqs, &devComm));

  musaStream_t stream;
  MUSACHECK(musaStreamCreate(&stream));

  GinFlushAsyncSmokeKernel<<<MCCL_DEVICE_CTA_COUNT, MCCL_DEVICE_THREADS_PER_CTA, 0, stream>>>(
      putSrcWin, putDstWin, getSrcWin, getDstWin, devComm);
  MUSACHECK(musaStreamSynchronize(stream));

  MUSACHECK(musaMemcpy(hPutRecv, dPutDst, putDstBytes, musaMemcpyDeviceToHost));
  MUSACHECK(musaMemcpy(&hGetDst, dGetDst, sizeof(int), musaMemcpyDeviceToHost));

  int prevRank = (myRank + totalRanks - 1) % totalRanks;
  int peer = (myRank + 1) % totalRanks;
  int expectedPut = 1000 + prevRank;
  int expectedGet = 2000 + peer;

  if (hPutRecv[prevRank] != expectedPut) {
    printf("  Rank %d: put verification failed: got %d, expected %d at slot %d\n",
           myRank, hPutRecv[prevRank], expectedPut, prevRank);
    MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
    MCCLCHECK(mcclCommWindowDeregister(comm, putSrcWin));
    MCCLCHECK(mcclCommWindowDeregister(comm, putDstWin));
    MCCLCHECK(mcclCommWindowDeregister(comm, getSrcWin));
    MCCLCHECK(mcclCommWindowDeregister(comm, getDstWin));
    MCCLCHECK(mcclMemFree(dPutSrc));
    MCCLCHECK(mcclMemFree(dPutDst));
    MCCLCHECK(mcclMemFree(dGetSrc));
    MCCLCHECK(mcclMemFree(dGetDst));
    MUSACHECK(musaStreamDestroy(stream));
    free(hPutRecv);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "put verification failed");
  }

  if (hGetDst != expectedGet) {
    printf("  Rank %d: get verification failed: got %d, expected %d\n",
           myRank, hGetDst, expectedGet);
    MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
    MCCLCHECK(mcclCommWindowDeregister(comm, putSrcWin));
    MCCLCHECK(mcclCommWindowDeregister(comm, putDstWin));
    MCCLCHECK(mcclCommWindowDeregister(comm, getSrcWin));
    MCCLCHECK(mcclCommWindowDeregister(comm, getDstWin));
    MCCLCHECK(mcclMemFree(dPutSrc));
    MCCLCHECK(mcclMemFree(dPutDst));
    MCCLCHECK(mcclMemFree(dGetSrc));
    MCCLCHECK(mcclMemFree(dGetDst));
    MUSACHECK(musaStreamDestroy(stream));
    free(hPutRecv);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "get verification failed");
  }

  if (myRank == 0) {
    printf("PASS: GIN put/get + flushAsync/wait smoke test\n");
  }

  MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
  MCCLCHECK(mcclCommWindowDeregister(comm, putSrcWin));
  MCCLCHECK(mcclCommWindowDeregister(comm, putDstWin));
  MCCLCHECK(mcclCommWindowDeregister(comm, getSrcWin));
  MCCLCHECK(mcclCommWindowDeregister(comm, getDstWin));
  MCCLCHECK(mcclMemFree(dPutSrc));
  MCCLCHECK(mcclMemFree(dPutDst));
  MCCLCHECK(mcclMemFree(dGetSrc));
  MCCLCHECK(mcclMemFree(dGetDst));
  MUSACHECK(musaStreamDestroy(stream));
  free(hPutRecv);
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));

  return NULL;
}

int main(int argc, char* argv[]) {
  return run_example(argc, argv, ginFlushAsyncSmoke);
}
