/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "musa_runtime.h"
#include "mccl.h"
#include "mccl_device.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MCCL_DEVICE_CTA_COUNT 16
#define MCCL_DEVICE_THREADS_PER_CTA 512

enum ExampleSharingModeSelection {
  ExampleSharingModeGpu,
  ExampleSharingModeCta,
  ExampleSharingModeBoth,
};

static ExampleSharingModeSelection g_sharingModeSelection = ExampleSharingModeBoth;

static const char* sharingModeName(mcclGinResourceSharingMode mode) {
  switch (mode) {
    case MCCL_GIN_RESOURCE_SHARING_CTA:
      return "CTA";
    case MCCL_GIN_RESOURCE_SHARING_GPU:
      return "GPU";
    default:
      return "UNKNOWN";
  }
}

template <typename T>
__global__ void PureGinAlltoAllKernel(mcclWindow_t sendwin, size_t sendoffset,
                                      mcclWindow_t recvwin, size_t recvoffset,
                                      size_t count, struct mcclDevComm devComm,
                                      mcclGinResourceSharingMode sharingMode) {
  int ginContext = 0;
  unsigned int signalIndex = blockIdx.x;
  mcclGin gin { devComm, ginContext, sharingMode };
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

static int runPureGinAlltoAllMode(mcclComm_t comm, int my_rank, int total_ranks,
                                  mcclGinResourceSharingMode sharingMode) {
  if (my_rank == 0) {
    printf("Starting Pure GIN AlltoAll resource-sharing test (mode=%s, CTA=%d shared ginContext=0)\n",
           sharingModeName(sharingMode), MCCL_DEVICE_CTA_COUNT);
  }

  size_t count = 1024;
  size_t total_elements = count * total_ranks;
  size_t size_bytes = total_elements * sizeof(float);

  float* h_sendbuff = (float*)malloc(size_bytes);
  float* h_recvbuff = (float*)malloc(size_bytes);
  void* d_sendbuff = NULL;
  void* d_recvbuff = NULL;
  mcclWindow_t send_win = NULL;
  mcclWindow_t recv_win = NULL;
  musaStream_t stream = NULL;
  mcclDevComm devComm;
  memset(&devComm, 0, sizeof(devComm));

  if (h_sendbuff == NULL || h_recvbuff == NULL) {
    printf("ERROR: rank %d failed to allocate host buffers for mode %s\n",
           my_rank, sharingModeName(sharingMode));
    free(h_sendbuff);
    free(h_recvbuff);
    return 1;
  }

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

  MUSACHECK(musaStreamCreate(&stream));

  mcclDevCommRequirements reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.worldGinBarrierCount = MCCL_DEVICE_CTA_COUNT;
  reqs.ginSignalCount = MCCL_DEVICE_CTA_COUNT;
  reqs.ginConnectionType = MCCL_GIN_CONNECTION_FULL;
  MCCLCHECK(mcclDevCommCreate(comm, &reqs, &devComm));

  MUSACHECK(musaMemset(d_recvbuff, 0, size_bytes));

  PureGinAlltoAllKernel<float><<<MCCL_DEVICE_CTA_COUNT, MCCL_DEVICE_THREADS_PER_CTA, 0, stream>>>(
      send_win, 0, recv_win, 0, count, devComm, sharingMode);

  MUSACHECK(musaStreamSynchronize(stream));
  MUSACHECK(musaMemcpy(h_recvbuff, d_recvbuff, size_bytes, musaMemcpyDeviceToHost));

  int gin_success = 1;
  for (int src_rank = 0; src_rank < total_ranks && gin_success; src_rank++) {
    for (size_t i = 0; i < count; i++) {
      size_t recv_idx = src_rank * count + i;
      float expected = (float)(src_rank * 1000 + my_rank * 100 + i);
      if (h_recvbuff[recv_idx] != expected) {
        gin_success = 0;
        printf("  Rank %d mode %s: mismatch at [%d][%zu]: got %.0f, expected %.0f\n",
               my_rank, sharingModeName(sharingMode), src_rank, i, h_recvbuff[recv_idx], expected);
        break;
      }
    }
  }

  if (my_rank == 0) {
    printf("Pure GIN AlltoAll resource-sharing result (mode=%s): %s\n",
           sharingModeName(sharingMode), gin_success ? "PASSED" : "FAILED");
  }

  MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
  MCCLCHECK(mcclCommWindowDeregister(comm, send_win));
  MCCLCHECK(mcclCommWindowDeregister(comm, recv_win));
  MCCLCHECK(mcclMemFree(d_sendbuff));
  MCCLCHECK(mcclMemFree(d_recvbuff));
  MUSACHECK(musaStreamDestroy(stream));
  free(h_sendbuff);
  free(h_recvbuff);

  if (util_barrier_all() != 0) {
    printf("ERROR: rank %d failed to synchronize after mode %s\n",
           my_rank, sharingModeName(sharingMode));
    return 1;
  }

  return gin_success ? 0 : 1;
}

void* pureGinAlltoAllResourceSharing(int my_rank, int total_ranks, int local_device,
                                     int devices_per_rank) {
  (void)devices_per_rank;

  mcclComm_t comm;
  mcclUniqueId mccl_unique_id;

  if (my_rank == 0) {
    printf("Starting Pure GIN AlltoAll resource-sharing example\n");
  }

  if (my_rank == 0) {
    MCCLCHECK(mcclGetUniqueId(&mccl_unique_id));
  }
  util_broadcast(0, my_rank, &mccl_unique_id);

  MUSACHECK(musaSetDevice(local_device));
  printf("  Rank %d using GPU device %d\n", my_rank, local_device);

  mcclConfig_t config = MCCL_CONFIG_INITIALIZER;
  MCCLCHECK(mcclCommInitRankConfig(&comm, total_ranks, mccl_unique_id, my_rank, &config));
  printf("  Rank %d initialized MCCL communicator for %d total ranks\n", my_rank, total_ranks);

  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &props));
  if (!props.deviceApiSupport) {
    printf("ERROR: rank %d communicator does not support Device API!\n", my_rank);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return (void*)1;
  }
  if (props.ginType == MCCL_GIN_TYPE_NONE) {
    printf("ERROR: rank %d communicator does not support GIN!\n", my_rank);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    return (void*)1;
  }

  int failed = 0;
  if (g_sharingModeSelection == ExampleSharingModeGpu ||
      g_sharingModeSelection == ExampleSharingModeBoth) {
    failed |= runPureGinAlltoAllMode(comm, my_rank, total_ranks, MCCL_GIN_RESOURCE_SHARING_GPU);
  }
  if (!failed && (g_sharingModeSelection == ExampleSharingModeCta ||
                  g_sharingModeSelection == ExampleSharingModeBoth)) {
    failed |= runPureGinAlltoAllMode(comm, my_rank, total_ranks, MCCL_GIN_RESOURCE_SHARING_CTA);
  }

  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));
  return failed ? (void*)1 : NULL;
}

static int parseSharingMode(int argc, char* argv[]) {
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--sharing-mode") == 0) {
      if (i + 1 >= argc) {
        fprintf(stderr, "Missing value for --sharing-mode\n");
        return 1;
      }
      const char* value = argv[++i];
      if (strcmp(value, "gpu") == 0) {
        g_sharingModeSelection = ExampleSharingModeGpu;
      } else if (strcmp(value, "cta") == 0) {
        g_sharingModeSelection = ExampleSharingModeCta;
      } else if (strcmp(value, "both") == 0) {
        g_sharingModeSelection = ExampleSharingModeBoth;
      } else {
        fprintf(stderr, "Unsupported sharing mode '%s'. Use gpu, cta, or both.\n", value);
        return 1;
      }
    } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
      printf("Usage: %s [--sharing-mode gpu|cta|both]\n", argv[0]);
      return 2;
    } else {
      fprintf(stderr, "Unknown argument '%s'\n", argv[i]);
      return 1;
    }
  }
  return 0;
}

int main(int argc, char* argv[]) {
  int parseResult = parseSharingMode(argc, argv);
  if (parseResult == 2) return 0;
  if (parseResult != 0) return parseResult;
  return run_example(argc, argv, pureGinAlltoAllResourceSharing);
}
