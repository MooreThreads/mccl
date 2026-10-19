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
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

/**
 * MCCL Pthread Example - One Device Per Thread (Simple Version)
 *
 * This example demonstrates the basic lifecycle of MCCL communicators in a
 * multi-threaded environment. Each pthread manages one GPU device and shows
 * how to properly create and destroy MCCL communicators.
 *
 * Key Learning Points:
 * - MCCL communicator creation and destruction within threads
 * - MUSA stream management per thread
 * - Proper resource cleanup order
 *
 * This is a minimal example focusing purely on communicator lifecycle
 * management without performing actual collective operations.
 */

// Enhanced error checking macro for MCCL operations
// Provides detailed error information including the failed operation

#define MCCLCHECK(cmd)                                                         \
  do {                                                                         \
    mcclResult_t res = cmd;                                                    \
    if (res != mcclSuccess) {                                                  \
      fprintf(stderr, "Failed, MCCL error %s:%d '%s'\n", __FILE__, __LINE__,   \
              mcclGetErrorString(res));                                        \
      fprintf(stderr, "Failed MCCL operation: %s\n", #cmd);                    \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define MUSACHECK(cmd)                                                         \
  do {                                                                         \
    musaError_t err = cmd;                                                     \
    if (err != musaSuccess) {                                                  \
      fprintf(stderr, "Failed: Musa error %s:%d '%s'\n", __FILE__, __LINE__,   \
              musaGetErrorString(err));                                        \
      fprintf(stderr, "Failed MUSA operation: %s\n", #cmd);                    \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// Thread data structure to pass parameters
typedef struct {
  int thread_id;
  int num_gpus;
  mcclUniqueId commId;
  mcclComm_t *comms;
} threadData_t;

void *thread_worker(void *arg) {
  threadData_t *data = (threadData_t *)arg;
  int thread_id = data->thread_id;
  musaStream_t stream;

  // =========================================================================
  // Set Device Context and Create Stream
  // =========================================================================
  // Each thread must set its device context before any MUSA operations
  MUSACHECK(musaSetDevice(thread_id));
  MUSACHECK(musaStreamCreate(&stream));

  printf("  Thread %d: Set device %d and created stream\n", thread_id,
         thread_id);

  // =========================================================================
  // Initialize MCCL Communicator
  // =========================================================================
  // Each thread creates its own communicator using the shared unique ID
  MCCLCHECK(mcclCommInitRank(&data->comms[thread_id], data->num_gpus, data->commId,
                             thread_id));

  printf("  Thread %d: MCCL communicator initialized\n", thread_id);

  if (thread_id == 0) {
    printf("All threads initialized - communicators ready\n");
  }

  // =========================================================================
  // Query Communicator Properties
  // =========================================================================
  // Verify the communicator was created correctly
  int comm_thread_id, comm_size;
  MCCLCHECK(mcclCommUserRank(data->comms[thread_id], &comm_thread_id));
  MCCLCHECK(mcclCommCount(data->comms[thread_id], &comm_size));

  printf("  Thread %d: Communicator thread_id %d of %d\n", thread_id,
         comm_thread_id, comm_size);

  // Synchronize MUSA stream to ensure all GPU work is complete
  if (stream != NULL) {
    MUSACHECK(musaStreamSynchronize(stream));
  }

  // =========================================================================
  // Cleanup Resources (Proper Order)
  // =========================================================================
  // Destroy MCCL communicator FIRST (before MUSA resources)
  // This is important - MCCL cleanup should happen before MUSA cleanup
  if (data->comms[thread_id] != NULL) {
    MCCLCHECK(mcclCommDestroy(data->comms[thread_id]));
    printf("  Thread %d: Destroyed MCCL communicator\n", comm_thread_id);
  }

  // Now destroy MUSA stream
  if (stream != NULL) {
    MUSACHECK(musaStreamDestroy(stream));
  }

  printf("  Thread %d: Resources cleaned up\n", thread_id);

  return NULL;
}

int main(int argc, char *argv[]) {
  int num_gpus;
  pthread_t *threads;
  threadData_t *threadData;
  mcclComm_t *comms;
  mcclUniqueId commId;

  // =========================================================================
  // STEP 1: Initialize Variables and Check GPU Availability
  // =========================================================================

  MUSACHECK(musaGetDeviceCount(&num_gpus));
  const char *nThreadsEnv = getenv("NTHREADS");
  if (nThreadsEnv) {
    num_gpus = atoi(nThreadsEnv);
  }

  if (num_gpus < 1) {
    printf("No MUSA devices found\n");
    return EXIT_FAILURE;
  }

  printf("Using %d devices with pthreads\n", num_gpus);

  // =========================================================================
  // STEP 2: Allocate Memory and Prepare Data Structures
  // =========================================================================

  threads = (pthread_t *)malloc(num_gpus * sizeof(pthread_t));
  threadData = (threadData_t *)malloc(num_gpus * sizeof(threadData_t));
  comms = (mcclComm_t *)malloc(num_gpus * sizeof(mcclComm_t));

  // Generate unique ID for MCCL communicator initialization
  MCCLCHECK(mcclGetUniqueId(&commId));

  // =========================================================================
  // STEP 3: Create and Launch Pthread Threads
  // =========================================================================

  printf("Creating %d threads for MCCL communicators\n", num_gpus);

  for (int i = 0; i < num_gpus; i++) {
    threadData[i].thread_id = i;
    threadData[i].num_gpus = num_gpus;
    threadData[i].commId = commId;
    threadData[i].comms = comms;

    pthread_create(&threads[i], NULL, thread_worker, &threadData[i]);
  }

  // =========================================================================
  // STEP 4: Wait for Thread Completion
  // =========================================================================

  for (int i = 0; i < num_gpus; i++) {
    pthread_join(threads[i], NULL);
  }

  printf("All threads completed\n");

  // =========================================================================
  // STEP 5: Cleanup Resources
  // =========================================================================

  free(threads);
  free(threadData);
  free(comms);

  printf("Success\n");
  return 0;
}
