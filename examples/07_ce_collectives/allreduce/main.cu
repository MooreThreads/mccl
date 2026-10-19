/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <mpi.h>
#include <mccl.h>
#include <musa_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <cassert>

#include "../ce_mccl_sample.h"

int main(int argc, char* argv[]) {
  CHECK_MPI(MPI_Init(&argc, &argv));

  int worldRank, worldSize;
  CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &worldRank));
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &worldSize));

  int ngpus = 0;
  CHECK_MUSA(musaGetDeviceCount(&ngpus));
  int dev = worldRank % ngpus;
  CHECK_MUSA(musaSetDevice(dev));

  musaStream_t stream;
  CHECK_MUSA(musaStreamCreate(&stream));

  // Create MCCL unique ID on rank 0 and broadcast via MPI
  mcclUniqueId id;
  if (worldRank == 0) {
    CHECK_MCCL(mcclGetUniqueId(&id));
  }
  CHECK_MPI(MPI_Bcast((void*)&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));

  // Initialize MCCL communicator with ACE (CE) support:
  // Setting CTAPolicy to MCCL_CTA_POLICY_ZERO enables the CE path when
  // symmetric memory windows are registered.
  mcclComm_t comm;
  CHECK_MCCL(mcclAceCommInitRank(&comm, worldSize, id, worldRank));

  // Correctness verification (16 MiB buffer)
  std::vector<uint64_t> data(16ULL << 20, 1);
  void* sendbuff = nullptr;
  mcclWindow_t sendhandle = nullptr;
  CHECK_MCCL(mcclMemAlloc(&sendbuff, data.size() * sizeof(uint64_t)));
  CHECK_MUSA(musaMemcpy(sendbuff, data.data(), data.size() * sizeof(uint64_t),
                        musaMemcpyHostToDevice));
  CHECK_MCCL(mcclCommWindowRegister(comm, sendbuff,
                                      data.size() * sizeof(uint64_t), &sendhandle,
                                      MCCL_WIN_COLL_SYMMETRIC));

  for (int i = 0; i < 4; i++) {
    CHECK_MCCL(mcclAllReduce(sendbuff, sendbuff, data.size(), mcclUint64,
                               mcclSum, comm, stream));
  }
  CHECK_MUSA(musaStreamSynchronize(stream));

  {
    uint64_t* host_data = (uint64_t*)malloc(data.size() * sizeof(uint64_t));
    CHECK_MUSA(musaMemcpy(host_data, sendbuff, data.size() * sizeof(uint64_t),
                          musaMemcpyDeviceToHost));
    uint64_t expected = 1;
    for (int i = 0; i < 4; i++) expected *= (uint64_t)worldSize;
    for (size_t i = 0; i < data.size(); i++) {
      assert(host_data[i] == expected);
    }
    free(host_data);
  }

  printf("rank %d: correctness PASS\n", worldRank);

  // Detect whether CE AllReduce path is active
  {
    int ceEnabled = 0;
    CHECK_MCCL(mcclCommCeEnabled(comm, &ceEnabled));
    if (worldRank == 0) {
      printf("CE AllReduce path: %s\n",
             ceEnabled ? "ENABLED" : "DISABLED (falling back to kernel path)");
    }
  }

  // Performance benchmark
  auto test_func = [&](size_t buffer_size) {
    void* sbuff = nullptr;
    mcclWindow_t shandle = nullptr;
    std::vector<uint64_t> sbuff_data(buffer_size / sizeof(uint64_t), (uint64_t)worldRank);
    CHECK_MCCL(mcclMemAlloc(&sbuff, buffer_size));
    CHECK_MUSA(musaMemcpy(sbuff, sbuff_data.data(), buffer_size, musaMemcpyHostToDevice));
    CHECK_MCCL(mcclCommWindowRegister(comm, sbuff, buffer_size, &shandle,
                                        MCCL_WIN_COLL_SYMMETRIC));

    MPI_Barrier(MPI_COMM_WORLD);

    // Warmup
    for (int i = 0; i < 20; i++) {
      CHECK_MCCL(mcclAllReduce(sbuff, sbuff, buffer_size / sizeof(uint64_t),
                                 mcclUint64, mcclSum, comm, stream));
    }
    CHECK_MUSA(musaStreamSynchronize(stream));

    // Timed run
    const size_t loop_num = 1000;
    musaEvent_t start, stop;
    CHECK_MUSA(musaEventCreate(&start));
    CHECK_MUSA(musaEventCreate(&stop));
    CHECK_MUSA(musaEventRecord(start, stream));
    for (size_t i = 0; i < loop_num; i++) {
      CHECK_MCCL(mcclAllReduce(sbuff, sbuff, buffer_size / sizeof(uint64_t),
                                 mcclUint64, mcclSum, comm, stream));
    }
    CHECK_MUSA(musaEventRecord(stop, stream));
    CHECK_MUSA(musaStreamSynchronize(stream));

    float time_ms;
    CHECK_MUSA(musaEventElapsedTime(&time_ms, start, stop));
    double seconds = time_ms / 1000.0;
    double gigabytes = (double)buffer_size * (double)loop_num / 1e9;
    double bw = gigabytes / seconds;
    double factor = (double)(2 * (worldSize - 1)) / (double)worldSize;
    double bw_ce = bw * factor;
    // Latency: per-iteration sync
    const size_t lat_loop = 100;
    double lat_total_ms = 0;
    for (size_t i = 0; i < lat_loop; i++) {
      musaEvent_t ls, le;
      CHECK_MUSA(musaEventCreate(&ls));
      CHECK_MUSA(musaEventCreate(&le));
      CHECK_MUSA(musaEventRecord(ls, stream));
      CHECK_MCCL(mcclAllReduce(sbuff, sbuff, buffer_size / sizeof(uint64_t),
                                 mcclUint64, mcclSum, comm, stream));
      CHECK_MUSA(musaEventRecord(le, stream));
      CHECK_MUSA(musaStreamSynchronize(stream));
      float t = 0;
      CHECK_MUSA(musaEventElapsedTime(&t, ls, le));
      lat_total_ms += t;
      CHECK_MUSA(musaEventDestroy(ls));
      CHECK_MUSA(musaEventDestroy(le));
    }

    if (worldRank == 0) {
      printf("size = %zu MB, throughput_avg = %.3f ms, bw = %.3f GB/s, bw_ce = %.3f GB/s, latency_avg = %.3f ms\n",
             buffer_size / (1024 * 1024), time_ms / (float)loop_num, bw, bw_ce,
             lat_total_ms / lat_loop);
    }

    CHECK_MUSA(musaEventDestroy(start));
    CHECK_MUSA(musaEventDestroy(stop));
    CHECK_MCCL(mcclCommWindowDeregister(comm, shandle));
    //CHECK_MCCL(mcclMemFree(sbuff));
  };

  for (size_t size = 1ULL << 20; size <= 1ULL << 30; size *= 2) {
    test_func(size);
  }

  CHECK_MCCL(mcclCommWindowDeregister(comm, sendhandle));
 // CHECK_MCCL(mcclMemFree(sendbuff));
  CHECK_MCCL(mcclCommDestroy(comm));
  CHECK_MUSA(musaStreamDestroy(stream));
  CHECK_MPI(MPI_Finalize());
  return 0;
}
