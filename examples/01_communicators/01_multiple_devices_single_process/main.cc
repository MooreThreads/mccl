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
#include <unistd.h>

/*
 * MCCL Example: Multiple Devices Single Process
 * =============================================
 *
 * PURPOSE:
 * This example demonstrates how to initialize MCCL communicators for multiple
 * GPUs within a single process. This is the simplest MCCL setup and is ideal
 * for learning MCCL basics or for applications that want to use multiple GPUs
 * without the complexity of multi-process coordination.
 *
 * LEARNING OBJECTIVES:
 * - Learn how to use mcclCommInitAll() for simple multi-GPU setups
 * - See proper MCCL communicator lifecycle management
 * - Understand GPU device management in MCCL applications
 * - Learn proper resource cleanup patterns
 *
 * HOW IT WORKS:
 * 1. Detect all available MUSA devices
 * 2. Create communicators for all devices using mcclCommInitAll()
 * 3. Verify communicator properties (rank, size, device assignment)
 * 4. Clean up all resources properly
 *
 * KEY CONCEPTS:
 * - mcclCommInitAll(): Creates multiple communicators in a single call
 * - Single-process topology: All GPUs managed by one process
 * - Device management: Setting active MUSA device for operations
 * - Stream management: Each GPU gets its own MUSA stream
 *
 * WHEN TO USE THIS PATTERN:
 * - Learning MCCL fundamentals
 * - Single-node, multi-GPU applications
 * - Applications that don't need multi-node scaling
 * - Prototyping and testing MCCL functionality
 *
 * USAGE EXAMPLES:
 * ./multiple_devices_single_process               # Use all available GPUs
 *
 * EXPECTED OUTPUT:
 * - Detection of all available GPUs
 * - Successful communicator initialization
 * - Display of rank/size information for each GPU
 * - Clean resource cleanup confirmation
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

// =============================================================================
// MAIN FUNCTION - MCCL Communicator Lifecycle Example
// =============================================================================

int main(int argc, char *argv[]) {
  // Variables for managing multiple GPU communicators
  int num_gpus;                 // Number of available MUSA devices
  mcclComm_t *comms = NULL;     // Array of MCCL communicators (one per GPU)
  musaStream_t *streams = NULL; // Array of MUSA streams (one per GPU)
  int *devices = NULL;          // Array of device IDs to use

  // Discover how many MUSA devices are available
  // This determines how many MCCL communicators we'll create
  MUSACHECK(musaGetDeviceCount(&num_gpus));

  if (num_gpus == 0) {
    fprintf(stderr, "ERROR: No MUSA devices found on this system\n");
    fprintf(
        stderr,
        "Please ensure MUSA is properly installed and GPUs are available\n");
    return 1;
  }

  printf("Found %d MUSA device(s) available\n\n", num_gpus);

  // =========================================================================
  // STEP 1: Prepare Device Information and Memory Allocation
  // =========================================================================

  // Allocate arrays to hold our per-device resources
  // We need one communicator, stream, and device ID per GPU
  devices = (int *)malloc(num_gpus * sizeof(int));
  comms = (mcclComm_t *)malloc(num_gpus * sizeof(mcclComm_t));
  streams = (musaStream_t *)malloc(num_gpus * sizeof(musaStream_t));

  if (!devices || !comms || !streams) {
    fprintf(stderr, "ERROR: Failed to allocate memory for device arrays\n");
    return 1;
  }

  // Create device list and display device information
  // By default, we use all available devices (0, 1, 2, ...)
  printf("Available GPU devices:\n");
  for (int i = 0; i < num_gpus; i++) {
    devices[i] = i; // Use device i for communicator i

    // Query device properties for informational display
    musaDeviceProp prop;
    MUSACHECK(musaGetDeviceProperties(&prop, devices[i]));
    printf("  GPU %d: %s (MUSA Device %d)\n", i, prop.name, devices[i]);
    printf("    Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("    Memory: %.1f GB\n",
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  }

  // Create a MUSA stream for each GPU
  // Each GPU needs its own stream for optimal performance
  for (int i = 0; i < num_gpus; i++) {
    // Set the active MUSA device before creating resources on it
    // This ensures the stream is created on the correct GPU
    MUSACHECK(musaSetDevice(devices[i]));
    MUSACHECK(musaStreamCreate(&streams[i]));
  }

  // =========================================================================
  // STEP 2 : Initialize MCCL Communicators
  // =========================================================================

  printf("Using mcclCommInitAll() to create all communicators "
         "simultaneously\n");

  // mcclCommInitAll() creates all communicators at once and handles the
  // coordination internally
  //
  // Parameters:
  // - comms: Array to store the created communicators
  // - num_gpus: Number of communicators to create
  // - devices: Array of MUSA device IDs to use
  //
  // After this call:
  // - comms[0] will be the communicator for devices[0] with rank 0
  // - comms[1] will be the communicator for devices[1] with rank 1
  // - ... and so on
  //
  // All communicators will have the same 'size' (total number of
  // participants)
  MCCLCHECK(mcclCommInitAll(comms, num_gpus, devices));
  printf("All %d MCCL communicators initialized successfully\n\n", num_gpus);

  // =========================================================================
  // STEP 3: Create MUSA Streams and Verify Communicator Properties
  // =========================================================================

  printf("Communicator Details:\n");

  bool sizes_match = true;
  for (int i = 0; i < num_gpus; i++) {

    // Query the communicator to verify it was set up correctly
    // These calls validate that MCCL properly assigned ranks and devices
    int rank, size, device;
    // Get this communicator's rank
    MCCLCHECK(mcclCommUserRank(comms[i], &rank));
    // Get total number of participants
    MCCLCHECK(mcclCommCount(comms[i], &size));
    // Get assigned MUSA device
    MCCLCHECK(mcclCommMuDevice(comms[i], &device));

    printf("  Communicator %d: Rank %d/%d on MUSA device %d", i, rank, size,
           device);

    // Verify the assignment is correct
    if (rank != i) {
      printf(" [WARNING: Expected rank %d]", i);
    }
    if (device != devices[i]) {
      printf(" [WARNING: Expected device %d]", devices[i]);
    }
    printf("\n");

    // Verify that all communicators have the expected size
    if (size != num_gpus) {
      printf("WARNING: Communicator %d has size %d, expected %d\n", i, size, num_gpus);
      sizes_match = false;
    }
  }
  if (sizes_match)
    printf("All communicators have the expected size of %d\n", num_gpus);

  printf("\n");

  // =========================================================================
  // STEP 4: Cleanup and Resource Management
  // =========================================================================

  // IMPORTANT: Proper cleanup is critical for MCCL applications
  // Resources must be cleaned up in the correct order to avoid issues

  // First, synchronize all streams to ensure no operations are in flight
  // This prevents destroying resources while they're still being used
  printf("Synchronizing all MUSA streams...\n");
  for (int i = 0; i < num_gpus; i++) {
    MUSACHECK(musaSetDevice(devices[i]));
    MUSACHECK(musaStreamSynchronize(streams[i]));
  }
  printf("All streams synchronized\n");

  // Next, destroy MCCL communicators first
  // This must be done before destroying MUSA resources they depend on
  printf("Destroying MCCL communicators...\n");
  for (int i = 0; i < num_gpus; i++) {
    MCCLCHECK(mcclCommDestroy(comms[i]));
  }
  printf("All MCCL communicators destroyed\n");

  // Finally, destroy MUSA streams
  // This is safe now that the communicators are gone
  printf("Destroying MUSA streams...\n");
  for (int i = 0; i < num_gpus; i++) {
    MUSACHECK(musaSetDevice(devices[i]));
    MUSACHECK(musaStreamDestroy(streams[i]));
  }
  printf("All MUSA streams destroyed\n");

  // Free host memory allocations
  free(devices);
  free(comms);
  free(streams);

  printf("\n=============================================================\n");
  printf("SUCCESS: Multiple devices single process example completed!\n");
  printf("=============================================================\n\n");

  return 0;
}
