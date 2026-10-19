/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "musa_runtime.h"
#include "mccl.h"
#include "utils.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

/*
 * MCCL Symmetric Memory AllReduce Example
 *
 * This example demonstrates how to use MCCL's symmetric memory feature
 * for collective operations. Symmetric memory provides optimized performance
 * by leveraging consistent memory layouts across all participating ranks.
 *
 * Learning Objectives:
 * - Learn how to register symmetric memory windows with MCCL communicators
 * - See the proper lifecycle management of symmetric memory
 *
 */

/*
 * This function can be called inside an MPI rank or pthread thread. The
 * initialization and broadcast are implemented in common/src/utils.cc for
 * easier readability. For fully integrated examples using pthreads or MPI see
 * examples in 01_communicators.
 */
void *allReduce(int my_rank, int total_ranks, int local_device,
                int devices_per_rank) {

  // ========================================================================
  // STEP 1: Initialize MCCL Communicator and Setup
  // ========================================================================

  mcclUniqueId mccl_unique_id;
  if (my_rank == 0) {
    printf("Starting AllReduce example with %d ranks\n", total_ranks);
    MCCLCHECK(mcclGetUniqueId(&mccl_unique_id));
  }

  // Distribute unique ID.
  // This step ensures all ranks have the same unique ID for communicator
  // creation
  util_broadcast(0, my_rank, &mccl_unique_id);

  // Set device context for this rank
  // Each rank manages its assigned GPU device
  MUSACHECK(musaSetDevice(local_device));

  // Initialize MCCL communicator
  // This creates the communication context for collective operations
  mcclComm_t comm;
  MCCLCHECK(mcclCommInitRank(&comm, total_ranks, mccl_unique_id, my_rank));
  printf("  Rank %d communicator initialized using device %d\n", my_rank,
         local_device);

  // ========================================================================
  // STEP 2: Allocate Memory Using MCCL Allocator
  // ========================================================================

  if (my_rank == 0) {
    printf("Symmetric Memory allocation\n");
  }
  // Allocate memory - using larger buffers to demonstrate symmetric memory
  // benefits
  size_t count = 1024 * 1024; // 1M elements
  size_t size_bytes = count * sizeof(float);

  printf("  Rank %d allocating %.2f MB per buffer\n", my_rank,
         (float)size_bytes / (1024 * 1024));

  float *h_data = (float *)malloc(size_bytes);

  // Allocate buffers using MCCL allocator
  // MCCL's allocator is compatible with symmetric memory layouts
  void *d_sendbuff;
  void *d_recvbuff;
  MCCLCHECK(mcclMemAlloc(&d_sendbuff, size_bytes));
  MCCLCHECK(mcclMemAlloc(&d_recvbuff, size_bytes));

  // ========================================================================
  // STEP 3: Register Symmetric Memory Windows
  // ========================================================================

  /* Passing MCCL_WIN_COLL_SYMMETRIC requires users to provide the symmetric
   * buffers among all ranks in collectives.
   * Every rank needs to call mcclCommWindowRegister to register its buffers.
   */

  // Register symmetric memory windows with MCCL
  mcclWindow_t send_win;
  mcclWindow_t recv_win;
  MCCLCHECK(mcclCommWindowRegister(comm, d_sendbuff, size_bytes, &send_win,
                                   MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, d_recvbuff, size_bytes, &recv_win,
                                   MCCL_WIN_COLL_SYMMETRIC));

  // ========================================================================
  // STEP 4: Initialize Data and Prepare for Communication
  // ========================================================================

  // Initialize data - each rank contributes its rank value
  // This creates a simple test pattern for verification
  for (size_t i = 0; i < count; i++) {
    h_data[i] = (float)my_rank;
  }
  MUSACHECK(musaMemcpy(d_sendbuff, h_data, size_bytes, musaMemcpyHostToDevice));
  printf("  Rank %d data initialized (value: %d)\n", my_rank, my_rank);

  // Create stream for asynchronous operations
  // Streams allow overlapping computation and communication
  musaStream_t stream;
  MUSACHECK(musaStreamCreate(&stream));

  // ========================================================================
  // STEP 5: Perform AllReduce Operation
  // ========================================================================

  if (my_rank == 0) {
    printf("Starting AllReduce with %zu elements (%zu MB)\n", count,
           size_bytes / (1024 * 1024));
  }

  // Perform AllReduce operation
  // Since symmetric memory is registered, MCCL can apply optimized algorithms
  MCCLCHECK(mcclAllReduce(d_sendbuff, d_recvbuff, count, mcclFloat, mcclSum,
                          comm, stream));

  if (my_rank == 0) {
    printf("AllReduce completed successfully\n");
  }

  // ========================================================================
  // STEP 6: Verify Results and Validate Correctness
  // ========================================================================

  // Synchronize to ensure completion
  MUSACHECK(musaStreamSynchronize(stream));

  // Verify results (optional - copy back and check)
  float *h_result = (float *)malloc(size_bytes);
  MUSACHECK(musaMemcpy(h_result, d_recvbuff, size_bytes,
                       musaMemcpyDeviceToHost));

  // Each element should be the sum of all ranks
  float expected_sum = (float)(total_ranks * (total_ranks - 1)) / 2;
  bool all_ok = true;
  if (my_rank == 0) {
    printf("Verification - Expected: %.1f, Got: %.1f\n", expected_sum,
           h_result[0]);

    for (size_t i = 1; i < count; i++) {
      if (fabsf(h_result[i] - expected_sum) > 0.001) {
        printf(" Results verification failed at index %zu: Expected %.1f, Got "
               "%.1f\n", i, expected_sum, h_result[i]);
        all_ok = false;
        break;
      }
    }

    if (all_ok) {
      printf("Results verified correctly\n");
    } else {
      printf("Results verification failed\n");
    }
  }

  // ========================================================================
  // STEP 7: Cleanup and Resource Management
  // ========================================================================

  // Important: Cleanup must happen in the correct order
  // 1. Free host memory
  // 2. Deregister symmetric memory windows
  // 3. Free device memory
  // 4. Destroy MUSA resources
  // 5. Finalize and destroy MCCL communicator

  free(h_data);
  free(h_result);

  // Deregister symmetric memory windows from communicator
  // This must happen before freeing the buffers or destroying the
  // communicator
  MCCLCHECK(mcclCommWindowDeregister(comm, send_win));
  MCCLCHECK(mcclCommWindowDeregister(comm, recv_win));
  printf("  Rank %d symmetric memory windows deregistered\n", my_rank);

  // Free device memory allocated by MCCL
  MCCLCHECK(mcclMemFree(d_sendbuff));
  MCCLCHECK(mcclMemFree(d_recvbuff));

  // Destroy MUSA stream
  MUSACHECK(musaStreamDestroy(stream));

  // Finalize and destroy MCCL communicator
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));

  if (my_rank == 0) {
    printf("All resources cleaned up successfully\n");
    printf("Example completed - demonstrated symmetric memory lifecycle\n");
  }

  return NULL;
}

int main(int argc, char *argv[]) {
  // Run example using the standard test framework
  // This handles MPI/pthread initialization, device assignment, and cleanup
  return run_example(argc, argv, allReduce);
}
