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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/*
 * MCCL AllReduce Example - Collective Communication
 *
 * This example demonstrates the fundamental AllReduce collective operation
 * using MCCL's single-process, multi-GPU approach. AllReduce is one of the most
 * important collective operations in distributed and parallel computing.
 *
 * Learning Objectives:
 * - Understand AllReduce collective communication pattern
 * - Learn MCCL single-process multi-GPU programming model
 * - See how data reduction works across multiple devices
 * - Practice verification and validation of collective results
 *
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

int main(int argc, char *argv[]) {
  // ========================================================================
  // STEP 1: Initialize Variables and Detect Available GPUs
  // ========================================================================

  int num_gpus = 0;
  mcclComm_t *comms;
  musaStream_t *streams;
  float **sendbuff;
  float **recvbuff;

  // Get number of MUSA devices
  MUSACHECK(musaGetDeviceCount(&num_gpus));
  if (num_gpus < 1) {
    printf("No MUSA devices found\n");
    return EXIT_FAILURE;
  }

  printf("Using %d devices for collective communication\n", num_gpus);

  // ========================================================================
  // STEP 2: Allocate Memory for Communicators, Streams, and Data Buffers
  // ========================================================================

  // Allocate arrays for per-device resources, and array of pointers for buffers
  comms = (mcclComm_t *)malloc(num_gpus * sizeof(mcclComm_t));
  streams = (musaStream_t *)malloc(num_gpus * sizeof(musaStream_t));
  sendbuff = (float **)malloc(num_gpus * sizeof(float *));
  recvbuff = (float **)malloc(num_gpus * sizeof(float *));

  printf("Memory allocated for %d communicators and streams\n", num_gpus);

  // ========================================================================
  // STEP 3: Initialize MCCL Communicators for All Devices
  // ========================================================================

  // mcclCommInitAll creates communicators for all devices in one call
  // This is the simplest way to set up MCCL for single-process applications
  MCCLCHECK(mcclCommInitAll(comms, num_gpus, NULL));
  printf("MCCL communicators initialized for all devices\n");

  // ========================================================================
  // STEP 4: Create MUSA Streams and Allocate Device Memory
  // ========================================================================

  const size_t size = 32 * 1024 * 1024; // 32M floats for demonstration

  for (int i = 0; i < num_gpus; i++) {
    // Set device context for each GPU
    MUSACHECK(musaSetDevice(i));

    // Create stream for asynchronous operations
    MUSACHECK(musaStreamCreate(&streams[i]));

    // Allocate device memory for send and receive buffers
    MUSACHECK(musaMalloc((void **)&sendbuff[i], size * sizeof(float)));
    MUSACHECK(musaMalloc((void **)&recvbuff[i], size * sizeof(float)));

    // Initialize send buffer: zero the entire buffer, then set first element to
    // rank
    MUSACHECK(musaMemset(sendbuff[i], 0, size * sizeof(float)));
    float rank_value = (float)i;
    MUSACHECK(musaMemcpy(sendbuff[i], &rank_value, sizeof(float),
                         musaMemcpyHostToDevice));

    printf("  Device %d initialized with data value %d\n", i, i);
  }

  // ========================================================================
  // STEP 5: Perform AllReduce Sum Operation
  // ========================================================================

  printf("Starting collective sum operation across all devices\n");

  // NOTE: mcclGroupStart and mcclGroupEnd are essential to avoid
  // deadlock when using mcclCommInitAll and multiple communication calls.
  MCCLCHECK(mcclGroupStart());
  for (int i = 0; i < num_gpus; i++) {
    // Each device performs combines all contributions and distributes result
    MCCLCHECK(mcclAllReduce(sendbuff[i], recvbuff[i], size, mcclFloat, mcclSum,
                            comms[i], streams[i]));
  }
  MCCLCHECK(mcclGroupEnd());

  // Synchronize all streams to ensure completion
  for (int i = 0; i < num_gpus; i++) {
    MUSACHECK(musaSetDevice(i));
    MUSACHECK(musaStreamSynchronize(streams[i]));
  }

  printf("Collective operation completed\n");

  // ========================================================================
  // STEP 6: Verify Results and Validate Correctness
  // ========================================================================

  // Expected result: sum of all ranks = 0 + 1 + 2 + ... + (num_gpus-1)
  // Note: We only check the first element since that's all we initialized
  float expected = (float)(num_gpus * (num_gpus - 1) / 2);
  printf("Verifying results (expected sum: %.0f)\n", expected);

  bool success = true;
  for (int i = 0; i < num_gpus; i++) {
    float result;
    MUSACHECK(musaSetDevice(i));
    MUSACHECK(musaMemcpy(&result, recvbuff[i], sizeof(float),
                         musaMemcpyDeviceToHost));

    if (result != expected) {
      printf("  Device %d received incorrect result: %.0f (expected %.0f)\n", i,
             result, expected);
      success = false;
    } else {
      printf("  Device %d correctly received sum: %.0f\n", i, result);
    }
  }

  // ========================================================================
  // STEP 7: Cleanup Resources and Report Results
  // ========================================================================

  // Destroy MCCL communicators
  for (int i = 0; i < num_gpus; i++) {
    mcclCommDestroy(comms[i]);
  }

  // Free device memory and destroy streams
  for (int i = 0; i < num_gpus; i++) {
    MUSACHECK(musaSetDevice(i));
    MUSACHECK(musaFree(sendbuff[i]));
    MUSACHECK(musaFree(recvbuff[i]));
    MUSACHECK(musaStreamDestroy(streams[i]));
  }

  // Free host memory
  free(comms);
  free(streams);
  free(sendbuff);
  free(recvbuff);

  if (success) {
    printf("Example completed successfully!\n");
  } else {
    printf("Example failed - incorrect results detected\n");
    return EXIT_FAILURE;
  }

  return 0;
}
