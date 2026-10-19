/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define MCCL_HOSTLIB_ONLY 1
#include "mccl_device.h"

#include "mccl.h"
#include "mccl_utils.h"
#include "musa_runtime.h"

#include <stdio.h>
#include <stdlib.h>

static int runLifecycle() {
  constexpr int myRank = 0;
  constexpr int totalRanks = 1;
  int localDevice = 0;
  mcclUniqueId id;
  mcclComm_t comm = nullptr;

  printf("Starting DevComm resource-window lifecycle example\n");
  MCCLCHECK(mcclGetUniqueId(&id));

  MUSACHECK(musaSetDevice(localDevice));
  MCCLCHECK(mcclCommInitRank(&comm, totalRanks, id, myRank));

  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &props));
  if (!props.deviceApiSupport) {
    printf("SKIP: Device API is not available on this communicator\n");
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return 0;
  }

  uint64_t baselinePersist = 0;
  mcclResult_t statsRet =
      mcclCommMemStats(comm, mcclStatGpuMemPersist, &baselinePersist);
  const bool checkPersistStats = statsRet == mcclSuccess;
  if (!checkPersistStats) {
    printf("SKIP: mcclStatGpuMemPersist unavailable (ret=%d)\n", (int)statsRet);
  }

  void* buffer = nullptr;
  mcclWindow_t win = nullptr;
  constexpr size_t kWindowBytes = 4096;
  MCCLCHECK(mcclMemAlloc(&buffer, kWindowBytes));
  MUSACHECK(musaMemset(buffer, 0, kWindowBytes));

  // MCCL_WIN_COLL_SYMMETRIC lazily creates the symmetric-kernel DevComm, which
  // also owns an internal resource window. The explicit DevComm below creates a
  // second one, so this exercises both internal creation paths.
  MCCLCHECK(mcclCommWindowRegister(comm, buffer, kWindowBytes, &win,
                                   MCCL_WIN_COLL_SYMMETRIC));

  if (checkPersistStats) {
    uint64_t trackedPersist = 0;
    MCCLCHECK(mcclCommMemStats(comm, mcclStatGpuMemPersist, &trackedPersist));
    if (trackedPersist <= baselinePersist) {
      MCCLCHECK(mcclCommWindowDeregister(comm, win));
      MCCLCHECK(mcclMemFree(buffer));
      MCCLCHECK(mcclCommFinalize(comm));
      MCCLCHECK(mcclCommDestroy(comm));
      printf("FAIL: user window did not raise persist accounting\n");
      return 1;
    }
  }

  constexpr int kCycles = 3;
  for (int cycle = 0; cycle < kCycles; ++cycle) {
    mcclDevCommRequirements_t reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.lsaBarrierCount = 1;
    mcclDevComm_t devComm = {};

    MCCLCHECK(mcclDevCommCreate(comm, &reqs, &devComm));
    if (devComm.resourceWindow == nullptr) {
      MCCLCHECK(mcclCommWindowDeregister(comm, win));
      MCCLCHECK(mcclMemFree(buffer));
      MCCLCHECK(mcclCommFinalize(comm));
      MCCLCHECK(mcclCommDestroy(comm));
      printf("FAIL: DevComm did not allocate a resource window\n");
      return 1;
    }
    MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
  }

  MCCLCHECK(mcclCommWindowDeregister(comm, win));
  MCCLCHECK(mcclMemFree(buffer));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));

  printf("OK: DevComm resource-window lifecycle (cycles=%d)\n", kCycles);
  return 0;
}

int main() {
  return runLifecycle();
}
