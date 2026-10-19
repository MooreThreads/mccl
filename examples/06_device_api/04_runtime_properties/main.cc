/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define MCCL_HOSTLIB_ONLY 1
#include "mccl_device.h"

#include "musa_runtime.h"
#include "mccl.h"
#include "utils.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static_assert(sizeof(mcclGinRequest_t) == 16,
              "mcclGinRequest_t storage must stay ABI-compatible");
static_assert(offsetof(mcclDevCommRequirements_t, worldGinBarrierCount) <
                  sizeof(mcclDevCommRequirements_t),
              "worldGinBarrierCount must be exposed in devComm requirements");

static void* failRank(int myRank, const char* msg) {
  printf("  Rank %d: FAIL: %s\n", myRank, msg);
  exit(EXIT_FAILURE);
  return (void*)1;
}

void* runtimeProperties(int myRank, int totalRanks, int localDevice, int) {
  mcclUniqueId id;
  mcclComm_t comm = NULL;

  if (myRank == 0) {
    printf("Starting Device API runtime properties example\n");
    MCCLCHECK(mcclGetUniqueId(&id));
  }
  util_broadcast(0, myRank, &id);

  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, totalRanks, id, myRank));

  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &props));
  if (props.magic != MCCL_API_MAGIC || props.version != MCCL_VERSION_CODE) {
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "unexpected mcclCommProperties ABI header");
  }
  if (props.rank != myRank || props.nRanks != totalRanks || props.musaDev != localDevice) {
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "communicator properties do not match this rank");
  }
  if (!props.deviceApiSupport) {
    printf("  Rank %d: SKIP: Device API is not available on this communicator\n", myRank);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return NULL;
  }
  if (props.multimemSupport != 0) {
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "S5000 multimem must be reported unsupported");
  }

  void* buffer = NULL;
  mcclWindow_t win = NULL;
  const size_t winBytes = 4096;
  MCCLCHECK(mcclMemAlloc(&buffer, winBytes));
  MUSACHECK(musaMemset(buffer, 0, winBytes));
  MCCLCHECK(mcclCommWindowRegister(comm, buffer, winBytes, &win,
                                   MCCL_WIN_COLL_SYMMETRIC));

  void* ptr = NULL;
  MCCLCHECK(mcclGetLsaDevicePointer(win, 0, 0, &ptr));
  if (ptr == NULL) {
    MCCLCHECK(mcclCommWindowDeregister(comm, win));
    MCCLCHECK(mcclMemFree(buffer));
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "LSA rank 0 pointer query returned NULL");
  }

  MCCLCHECK(mcclGetPeerDevicePointer(win, 0, myRank, &ptr));
  if (ptr == NULL) {
    MCCLCHECK(mcclCommWindowDeregister(comm, win));
    MCCLCHECK(mcclMemFree(buffer));
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "local peer pointer query returned NULL");
  }

  mcclMultimemHandle_t mm = {};
  mcclResult_t mmRes = mcclGetMultimemDevicePointer(win, 0, mm, &ptr);
  if (mmRes != mcclInvalidArgument) {
    MCCLCHECK(mcclCommWindowDeregister(comm, win));
    MCCLCHECK(mcclMemFree(buffer));
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "null multimem handle must be rejected");
  }
  MCCLCHECK(mcclGetLsaMultimemDevicePointer(win, 0, &ptr));
  if (ptr != NULL) {
    MCCLCHECK(mcclCommWindowDeregister(comm, win));
    MCCLCHECK(mcclMemFree(buffer));
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "LSA multimem pointer must stay NULL when unsupported");
  }

  mcclDevCommRequirements_t reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaBarrierCount = 1;
  mcclDevComm_t devComm = {};
  MCCLCHECK(mcclDevCommCreate(comm, &reqs, &devComm));
  if (devComm.magic != MCCL_API_MAGIC || devComm.version != MCCL_VERSION_CODE ||
      devComm.rank != myRank || devComm.nRanks != totalRanks) {
    MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
    MCCLCHECK(mcclCommWindowDeregister(comm, win));
    MCCLCHECK(mcclMemFree(buffer));
    MCCLCHECK(mcclCommDestroy(comm));
    return failRank(myRank, "devComm ABI fields were not populated correctly");
  }
  MCCLCHECK(mcclDevCommDestroy(comm, &devComm));

  MCCLCHECK(mcclCommWindowDeregister(comm, win));
  MCCLCHECK(mcclMemFree(buffer));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));

  if (myRank == 0) printf("OK: Device API runtime properties\n");
  return NULL;
}

int main(int argc, char* argv[]) {
  return run_example(argc, argv, runtimeProperties);
}
