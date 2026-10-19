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

/*
 * MCCL Device API Pure GIN AlltoAll Example
 *
 * Repro: MCCL_DEVICE_CTA_COUNT CTAs sharing ginContext 0 (GDAKI multi-CTA path).
 * Set CTA via: make CTA_COUNT=16 all
 */

#define MCCL_DEVICE_CTA_COUNT 16
#define MCCL_DEVICE_THREADS_PER_CTA 512

template <typename T>
__global__ void PureGinAlltoAllKernel(mcclWindow_t sendwin, size_t sendoffset,
                                      mcclWindow_t recvwin, size_t recvoffset,
                                      size_t count, struct mcclDevComm devComm) {
  int ginContext = 0;
  unsigned int signalIndex = blockIdx.x;
  mcclGin gin { devComm, ginContext };
  uint64_t signalValue = gin.readSignal(signalIndex);

  mcclGinBarrierSession<mcclCoopCta> bar { mcclCoopCta(), gin, mcclTeamTagWorld(), blockIdx.x };
  bar.sync(mcclCoopCta(), musa::memory_order_acquire, mcclGinFenceLevel::Relaxed);

  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int nthreads = blockDim.x * gridDim.x;

  const size_t size = count * sizeof(T);
  for (int r = tid; r < devComm.nRanks; r += nthreads) {
    gin.put(mcclTeamWorld(devComm), r,
        recvwin, recvoffset + devComm.rank * size,
        sendwin, sendoffset + r * size,
        size, mcclGin_SignalInc{signalIndex});
  }

  int receivingCta = (devComm.rank % nthreads) / blockDim.x;
  if (blockIdx.x == receivingCta)
    gin.waitSignal(mcclCoopCta(), signalIndex, signalValue + devComm.nRanks);

  gin.flush(mcclCoopCta());
  bar.sync(mcclCoopCta(), musa::memory_order_release, mcclGinFenceLevel::Relaxed);
}

void* pureGinAlltoAll(int my_rank, int total_ranks, int local_device, int devices_per_rank) {
  mcclComm_t comm;
  mcclUniqueId mccl_unique_id;

  if (my_rank == 0) {
    printf("Starting Pure GIN AlltoAll (CTA=%d shared ginContext=0)\n", MCCL_DEVICE_CTA_COUNT);
  }

  if (my_rank == 0) {
    MCCLCHECK(mcclGetUniqueId(&mccl_unique_id));
  }
  util_broadcast(0, my_rank, &mccl_unique_id);

  MUSACHECK(musaSetDevice(local_device));
  printf("  Rank %d using GPU device %d\n", my_rank, local_device);

  MCCLCHECK(mcclCommInitRank(&comm, total_ranks, mccl_unique_id, my_rank));
  printf("  Rank %d initialized MCCL communicator for %d total ranks\n", my_rank, total_ranks);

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

  size_t count = 1024;
  size_t total_elements = count * total_ranks;
  size_t size_bytes = total_elements * sizeof(float);

  float *h_sendbuff = (float*)malloc(size_bytes);
  float *h_recvbuff = (float*)malloc(size_bytes);
  void* d_sendbuff;
  void* d_recvbuff;
  mcclWindow_t send_win;
  mcclWindow_t recv_win;

  MCCLCHECK(mcclMemAlloc(&d_sendbuff, size_bytes));
  MCCLCHECK(mcclMemAlloc(&d_recvbuff, size_bytes));
  MCCLCHECK(mcclCommWindowRegister(comm, d_sendbuff, size_bytes, &send_win, MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, d_recvbuff, size_bytes, &recv_win, MCCL_WIN_COLL_SYMMETRIC));

  for (size_t i = 0; i < total_elements; i++) {
    int dest_rank = i / count;
    int element_idx = i % count;
    h_sendbuff[i] = (float)(my_rank * 1000 + dest_rank * 100 + element_idx);
  }
  MUSACHECK(musaMemcpy(d_sendbuff, h_sendbuff, size_bytes, musaMemcpyHostToDevice));
  printf("  Rank %d initialized send data\n", my_rank);

  musaStream_t stream;
  MUSACHECK(musaStreamCreate(&stream));

  mcclDevComm devComm;
  mcclDevCommRequirements reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.worldGinBarrierCount = MCCL_DEVICE_CTA_COUNT;
  reqs.ginSignalCount = MCCL_DEVICE_CTA_COUNT;
  reqs.ginConnectionType = MCCL_GIN_CONNECTION_FULL;
  MCCLCHECK(mcclDevCommCreate(comm, &reqs, &devComm));

  MUSACHECK(musaMemset(d_recvbuff, 0, size_bytes));

  PureGinAlltoAllKernel<float><<<MCCL_DEVICE_CTA_COUNT, MCCL_DEVICE_THREADS_PER_CTA, 0, stream>>>(
      send_win, 0, recv_win, 0, count, devComm);

  MUSACHECK(musaStreamSynchronize(stream));

  MUSACHECK(musaMemcpy(h_recvbuff, d_recvbuff, size_bytes, musaMemcpyDeviceToHost));
  bool gin_success = true;
  for (int src_rank = 0; src_rank < total_ranks; src_rank++) {
    for (size_t i = 0; i < count; i++) {
      size_t recv_idx = src_rank * count + i;
      float expected = (float)(src_rank * 1000 + my_rank * 100 + i);
      if (h_recvbuff[recv_idx] != expected) {
        gin_success = false;
        printf("  Rank %d: mismatch at [%d][%zu]: got %.0f, expected %.0f\n",
                my_rank, src_rank, i, h_recvbuff[recv_idx], expected);
        break;
      }
    }
    if (!gin_success) break;
  }

  if (my_rank == 0) {
    printf("Pure GIN AlltoAll result: %s\n", gin_success ? "PASSED" : "FAILED");
  }

  free(h_sendbuff);
  free(h_recvbuff);
  MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
  MCCLCHECK(mcclCommWindowDeregister(comm, send_win));
  MCCLCHECK(mcclCommWindowDeregister(comm, recv_win));
  MCCLCHECK(mcclMemFree(d_sendbuff));
  MCCLCHECK(mcclMemFree(d_recvbuff));
  MUSACHECK(musaStreamDestroy(stream));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));

  return NULL;
}

int main(int argc, char* argv[]) {
  return run_example(argc, argv, pureGinAlltoAll);
}
