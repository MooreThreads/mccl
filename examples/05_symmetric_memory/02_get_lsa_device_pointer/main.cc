/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "musa_runtime.h"
#include "mccl.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * MCCL Host API Get LSA Device Pointer Example
 *
 * This example demonstrates `mcclGetLsaDevicePointer`, a host-side API that
 * returns a device pointer for an LSA-accessible symmetric memory window.
 *
 * Each rank registers its own symmetric window inside its own thread (pthread
 * mode) or process (MPI mode) and queries the LSA device pointer for every
 * peer rank in the LSA team. If the underlying communicator does not expose
 * device API support on the current platform, the rank reports SKIP and exits
 * gracefully.
 */

// ==========================================================================
// Per-rank Setup and LSA Device Pointer Query
// ==========================================================================

void* getLsaDevicePointer(int my_rank, int total_ranks, int local_device,
                          int devices_per_rank) {
  mcclComm_t comm = NULL;
  mcclUniqueId mccl_unique_id;

  if (my_rank == 0) {
    printf("Starting Get LSA Device Pointer example\n");
  }

  // Standard MCCL communicator initialization
  if (my_rank == 0) {
    MCCLCHECK(mcclGetUniqueId(&mccl_unique_id));
  }

  // Distribute unique ID
  util_broadcast(0, my_rank, &mccl_unique_id);

  // Set device context for this rank
  MUSACHECK(musaSetDevice(local_device));
  printf("  Rank %d using GPU device %d\n", my_rank, local_device);

  // Initialize MCCL communicator
  MCCLCHECK(mcclCommInitRank(&comm, total_ranks, mccl_unique_id, my_rank));
  printf("  Rank %d initialized MCCL communicator for %d total ranks\n",
         my_rank, total_ranks);

  // ==========================================================================
  // Query Communicator Properties to validate device API availability
  // ==========================================================================
  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &props));

  if (!props.deviceApiSupport) {
    fprintf(stderr,
            "[Rank %d] SKIP: device API is not available on this communicator.\n",
            my_rank);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return NULL;
  }

  // ==========================================================================
  // Allocate symmetric buffer and register an LSA window
  // ==========================================================================
  const size_t winSize = 65536;
  void* buffer = NULL;
  MCCLCHECK(mcclMemAlloc(&buffer, winSize));
  MUSACHECK(musaMemset(buffer, 0, winSize));

  mcclWindow_t win = NULL;
  MCCLCHECK(mcclCommWindowRegister(comm, buffer, winSize, &win,
                                   MCCL_WIN_COLL_SYMMETRIC));
  printf("  Rank %d registered LSA symmetric window (size=%zu bytes)\n",
         my_rank, winSize);

  // ==========================================================================
  // Query LSA device pointer for every rank in the LSA team
  // ==========================================================================
  // Assume all ranks live in the same LSA team for single-node multi-GPU
  // setups (the common case for this example). For multi-node setups the
  // caller would iterate only over peers in the local LSA team.
  for (int peer = 0; peer < total_ranks; peer++) {
    void* lsaPtr = NULL;
    mcclResult_t res = mcclGetLsaDevicePointer(win, 0, peer, &lsaPtr);
    if (res != mcclSuccess || lsaPtr == NULL) {
      printf("[Rank %d]   peer %d: LSA device pointer not available (res=%d)\n",
             my_rank, peer, (int)res);
      continue;
    }
    printf("[Rank %d]   peer %d: LSA device pointer = %p\n",
           my_rank, peer, lsaPtr);
  }

  // Cleanup
  MCCLCHECK(mcclCommWindowDeregister(comm, win));
  MCCLCHECK(mcclMemFree(buffer));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));

  if (my_rank == 0) {
    printf("OK: mcclGetLsaDevicePointer\n");
  }

  return NULL;
}

int main(int argc, char* argv[]) {
  return run_example(argc, argv, getLsaDevicePointer);
}
