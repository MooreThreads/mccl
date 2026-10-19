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
#include "mccl_device.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>
 
/*
 * MCCL Device API Hybrid AlltoAll Example
 *
 * This example demonstrates MCCL's hybrid communication approach that combines
 * GPU-Initiated Networking (GIN) for remote peers with Load Store Access (LSA)
 * for local peers, optimizing AlltoAll collective operations.
 *
 * Learning Objectives:
 * - Understand hybrid communication optimization
 * - Learn when to use GIN vs LSA for different peer types
 * - Practice combining network and memory-based communication
 * - See performance optimization through intelligent peer selection
 *
 * Key Hybrid Concepts:
 * - **LSA (Load Store Access)**: Direct memory access for local peers
 * - **GIN (GPU-Initiated Networking)**: Network communication for remote peers
 * - **Peer classification**: Distinguishing between local and remote peers
 * - **Hybrid synchronization**: Combining LSA and GIN completion mechanisms
 * - **Performance optimization**: Using the fastest method for each peer type
 *
 * When to Use Hybrid:
 * - Multi-node environments with both local and remote peers
 * - Performance-critical applications requiring optimal communication
 * - Mixed communication patterns (intra-node + inter-node)
 * - Production workloads where efficiency matters
 *
 * Performance Benefits:
 * - LSA provides low-latency local communication
 * - GIN handles remote communication efficiently
 * - Reduced network traffic for local operations
 * - Optimal bandwidth utilization across communication types
 */
 
// Device API kernel launch configuration
// CTA count must match railGinBarrierCount for proper barrier synchronization
#define MCCL_DEVICE_CTA_COUNT 16
#define MCCL_DEVICE_THREADS_PER_CTA 512
 
// ==========================================================================
// Device Kernel Implementation
// ==========================================================================

// Hybrid AlltoAll kernel - optimizes by using LSA for local peers, GIN for remote
// This kernel demonstrates performance optimization using both communication methods
template <typename T>
__global__ void HybridAlltoAllKernel(mcclWindow_t sendwin, size_t sendoffset, 
                                      mcclWindow_t recvwin, size_t recvoffset, 
                                      size_t count, struct mcclDevComm devComm) {
  int ginContext = 0; // single context for simplicity
  unsigned int signalIndex = blockIdx.x;
  mcclGin gin { devComm, ginContext };
  uint64_t signalValue = gin.readSignal(signalIndex);

  // GIN barriers for cross-node synchronization
  mcclBarrierSession<mcclCoopCta> bar { mcclCoopCta(), mcclTeamTagWorld(), gin, blockIdx.x };
  bar.sync(mcclCoopCta(), musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);

  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int nthreads = blockDim.x * gridDim.x;

  mcclTeam world = mcclTeamWorld(devComm);
  mcclTeam lsa = mcclTeamLsa(devComm);
  const int startLsa = world.rank - lsa.rank;
  const int lsaSize = lsa.nRanks;

  // Handle remote peers (i.e., non-LSA) using GIN for network communication
  const size_t size = count * sizeof(T);
  for (int r = tid; r < startLsa; r += nthreads) {
    gin.put(world, r,
        recvwin, recvoffset + world.rank * size,
        sendwin, sendoffset + r * size,
        size, mcclGin_SignalInc{signalIndex});
  }
  for (int r = startLsa + lsaSize + tid; r < world.nRanks; r += nthreads) {
    gin.put(world, r,
        recvwin, recvoffset + world.rank * size,
        sendwin, sendoffset + r * size,
        size, mcclGin_SignalInc{signalIndex});
  }

  // Handle local peers with LSA (Load Store Access) for optimal performance
  T* sendLocal = (T*)mcclGetLocalPointer(sendwin, sendoffset);
  for (size_t offset = tid; offset < count; offset += nthreads) {
    for (int lp = 0; lp < lsa.nRanks; lp++) {
      int wr = startLsa + lp;
      T* recvPtr = (T*)mcclGetLsaPointer(recvwin, recvoffset, lp);
      recvPtr[world.rank * count + offset] = sendLocal[wr * count + offset];
    }
  }

  int numRemotePeers = world.nRanks - lsa.nRanks;
  // Wait only on the CTA whose signalIndex sees all GIN puts targeting this rank.
  int receivingCta = (world.rank % nthreads) / blockDim.x;
  if (blockIdx.x == receivingCta)
    gin.waitSignal(mcclCoopCta(), signalIndex, signalValue + numRemotePeers);

  gin.flush(mcclCoopCta());

  // Final synchronization barrier
  bar.sync(mcclCoopCta(), musa::memory_order_release, mcclGinFenceLevel::Relaxed);
}
 
 // ==========================================================================
 // Host-Side Setup and Device API Initialization
 // ==========================================================================
 
void* hybridAlltoAll(int my_rank, int total_ranks, int local_device, int devices_per_rank) {
  mcclComm_t comm;
  mcclUniqueId mccl_unique_id;

  if (my_rank == 0) {
    printf("Starting Hybrid AlltoAll initialization\n");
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
 
  // ==========================================================================
  // STEP 2: Initialize MCCL Communicator and Allocate Memory
  // ==========================================================================

  // Initialize MCCL communicator
  MCCLCHECK(mcclCommInitRank(&comm, total_ranks, mccl_unique_id, my_rank));
  printf("  Rank %d initialized MCCL communicator for %d total ranks\n", my_rank, total_ranks);

  // Check for Device API and GIN support
  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &props));
  if (!props.deviceApiSupport) {
    printf("ERROR: rank %d communicator does not support Device API!\n", my_rank);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return NULL;
  }
  if (props.ginType == MCCL_GIN_TYPE_NONE) {
    printf("ERROR: rank %d communicator does not support GIN!\n", my_rank);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return NULL;
  }

  // Allocate memory for AlltoAll operation
  size_t count = 1024; // Elements per rank
  size_t total_elements = count * total_ranks;
  size_t size_bytes = total_elements * sizeof(float);

  float *h_sendbuff = (float*)malloc(size_bytes);
  float *h_recvbuff = (float*)malloc(size_bytes);
  void* d_sendbuff;
  void* d_recvbuff;
  mcclWindow_t send_win;
  mcclWindow_t recv_win;

  // Device API requires symmetric memory allocation
  MCCLCHECK(mcclMemAlloc(&d_sendbuff, size_bytes));
  MCCLCHECK(mcclMemAlloc(&d_recvbuff, size_bytes));

  // ==========================================================================
  // STEP 3: Register Memory Windows for Device-Side Access
  // ==========================================================================

  // Register symmetric windows for both LSA and GIN access
  MCCLCHECK(mcclCommWindowRegister(comm, d_sendbuff, size_bytes, &send_win, MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, d_recvbuff, size_bytes, &recv_win, MCCL_WIN_COLL_SYMMETRIC));

  // Initialize data: each rank sends unique values to each destination
  for (size_t i = 0; i < total_elements; i++) {
    int dest_rank = i / count;
    int element_idx = i % count;
    h_sendbuff[i] = (float)(my_rank * 1000 + dest_rank * 100 + element_idx);
  }
  MUSACHECK(musaMemcpy(d_sendbuff, h_sendbuff, size_bytes, musaMemcpyHostToDevice));
  printf("  Rank %d initialized send data\n", my_rank);
 
  // ==========================================================================
  // STEP 4: Create Device Communicator with Hybrid Support
  // ==========================================================================

  // Create stream for kernel execution
  musaStream_t stream;
  MUSACHECK(musaStreamCreate(&stream));

  // Create device communicator with both LSA and GIN support
  mcclDevComm devComm;
  mcclDevCommRequirements reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.barrierCount = MCCL_DEVICE_CTA_COUNT;  // mcclBarrierSession (world + GIN)
  reqs.ginSignalCount = MCCL_DEVICE_CTA_COUNT;  // one signal index per CTA
  reqs.ginConnectionType = MCCL_GIN_CONNECTION_FULL;
  MCCLCHECK(mcclDevCommCreate(comm, &reqs, &devComm));
  printf("  Rank %d created device communicator with hybrid support\n", my_rank);

  if (my_rank == 0) {
    printf("Starting Hybrid AlltoAll with %zu elements per rank (%zu total elements, %zu MB)\n",
           count, total_elements, size_bytes / (1024 * 1024));
    printf("Using LSA for local peers and GIN for remote peers\n");
  }

  // ==========================================================================
  // STEP 5: Execute Hybrid AlltoAll Kernel
  // ==========================================================================

  if (my_rank == 0) {
    printf("\n=== Executing Hybrid AlltoAll ===\n");
  }

  // Clear receive buffer
  MUSACHECK(musaMemset(d_recvbuff, 0, size_bytes));

  // Launch hybrid AlltoAll kernel
  HybridAlltoAllKernel<float><<<MCCL_DEVICE_CTA_COUNT, MCCL_DEVICE_THREADS_PER_CTA, 0, stream>>>(
      send_win, 0, recv_win, 0, count, devComm);

  // Wait for completion
  MUSACHECK(musaStreamSynchronize(stream));
  printf("  Rank %d completed hybrid AlltoAll kernel\n", my_rank);

  // ==========================================================================
  // STEP 6: Verify Results
  // ==========================================================================

  // Verify hybrid results
  MUSACHECK(musaMemcpy(h_recvbuff, d_recvbuff, size_bytes, musaMemcpyDeviceToHost));
  bool hybrid_success = true;
  for (int src_rank = 0; src_rank < total_ranks; src_rank++) {
    for (size_t i = 0; i < count; i++) {
      size_t recv_idx = src_rank * count + i;
      float expected = (float)(src_rank * 1000 + my_rank * 100 + i);
      if (h_recvbuff[recv_idx] != expected) {
        hybrid_success = false;
        printf("  Rank %d: Hybrid mismatch at [%d][%zu]: got %.0f, expected %.0f\n", 
               my_rank, src_rank, i, h_recvbuff[recv_idx], expected);
        break;
      }
    }
    if (!hybrid_success) break;
  }

  if (my_rank == 0) {
    printf("Hybrid AlltoAll result: %s\n", hybrid_success ? "PASSED" : "FAILED");
    if (hybrid_success) {
      printf("✓ All %zu elements correctly exchanged using hybrid communication\n", total_elements);
    }
  }
 
  // ==========================================================================
  // STEP 7: Cleanup Resources
  // ==========================================================================
 
    // Cleanup host memory
    free(h_sendbuff);
    free(h_recvbuff);
  
    // Device API specific cleanup
    MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
    MCCLCHECK(mcclCommWindowDeregister(comm, send_win));
    MCCLCHECK(mcclCommWindowDeregister(comm, recv_win));
    MCCLCHECK(mcclMemFree(d_sendbuff));
    MCCLCHECK(mcclMemFree(d_recvbuff));
  
    // Standard MCCL cleanup
    MUSACHECK(musaStreamDestroy(stream));
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
  
    return NULL;
}
 
int main(int argc, char* argv[]) {
  // Run example using the provided utility framework
  return run_example(argc, argv, hybridAlltoAll);
}