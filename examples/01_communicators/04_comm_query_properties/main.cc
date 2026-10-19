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
 * MCCL Host API Communicator Query Properties Example
 *
 * This example demonstrates `mcclCommQueryProperties`, a host-side API that
 * reports communicator capabilities such as rank information, device API
 * support, LSA team count, and GIN backend type.
 *
 * Each rank performs the property query inside its own thread (pthread mode)
 * or process (MPI mode), so the example works across multiple GPUs/processes.
 */

// ==========================================================================
// Per-rank Setup and Property Query
// ==========================================================================

void* commQueryProperties(int my_rank, int total_ranks, int local_device,
                          int devices_per_rank) {
  mcclComm_t comm = NULL;
  mcclUniqueId mccl_unique_id;

  if (my_rank == 0) {
    printf("Starting Communicator Query Properties example\n");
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
  // Query Communicator Properties (per-rank)
  // ==========================================================================
  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &props));

  // Sanity checks
  if (props.magic != MCCL_API_MAGIC) {
    printf("  Rank %d: FAIL props.magic not preserved\n", my_rank);
    mcclCommDestroy(comm);
    return (void*)1;
  }
  if (props.nRanks != total_ranks || props.rank != my_rank ||
      props.musaDev != local_device) {
    printf("  Rank %d: FAIL unexpected properties (rank=%d nRanks=%d musaDev=%d, "
           "expected rank=%d nRanks=%d musaDev=%d)\n",
           my_rank, props.rank, props.nRanks, props.musaDev,
           my_rank, total_ranks, local_device);
    mcclCommDestroy(comm);
    return (void*)1;
  }

  // Print this rank's properties
  printf("[Rank %d] MCCL communicator properties:\n", my_rank);
  printf("[Rank %d]   rank=%d nRanks=%d musaDev=%d\n",
         my_rank, props.rank, props.nRanks, props.musaDev);
  printf("[Rank %d]   deviceApiSupport=%d multimemSupport=%d nLsaTeams=%d\n",
         my_rank, props.deviceApiSupport, props.multimemSupport, props.nLsaTeams);
  printf("[Rank %d]   ginType=%d railedGinType=%d hostRmaSupport=%d\n",
         my_rank, props.ginType, props.railedGinType, props.hostRmaSupport);

  // Cleanup
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));

  if (my_rank == 0) {
    printf("OK: mcclCommQueryProperties\n");
  }

  return NULL;
}

int main(int argc, char* argv[]) {
  return run_example(argc, argv, commQueryProperties);
}
