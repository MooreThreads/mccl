/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../ce_mccl_sample.h"

int main(int argc, char* argv[]) {
  CHECK_MPI(MPI_Init(&argc, &argv));

  int worldRank, worldSize;
  CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &worldRank));
  CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &worldSize));

  if (worldSize < 2) {
    if (worldRank == 0) printf("Scatter requires at least 2 ranks.\n");
    MPI_Finalize();
    return 0;
  }

  int ngpus = 0;
  CHECK_MUSA(musaGetDeviceCount(&ngpus));
  int dev = worldRank % ngpus;
  CHECK_MUSA(musaSetDevice(dev));

  musaStream_t stream;
  CHECK_MUSA(musaStreamCreate(&stream));

  mcclUniqueId id;
  if (worldRank == 0) CHECK_MCCL(mcclGetUniqueId(&id));
  CHECK_MPI(MPI_Bcast((void*)&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));

  mcclComm_t comm;
  CHECK_MCCL(mcclAceCommInitRank(&comm, worldSize, id, worldRank));

  const int root = 0;

  // Scatter: root sends count elems to each rank; each rank receives count elems.
  // sendbuff size = worldSize*count (only used on root), recvbuff size = count.
  const size_t max_count = (1ULL << 30) / sizeof(uint64_t) / (size_t)worldSize;

  void* sendbuff = nullptr;
  void* recvbuff = nullptr;
  CHECK_MCCL(mcclMemAlloc(&sendbuff, max_count * (size_t)worldSize * sizeof(uint64_t)));
  CHECK_MCCL(mcclMemAlloc(&recvbuff, max_count * sizeof(uint64_t)));

  // Register windows once for the full buffer size. Re-registering the same
  // VMM allocation with different sizes on each benchmark iteration triggers
  // repeated muMemMap/muMemUnmap cycles that confuse the bootstrap barrier
  // sequencing and cause muMemMap to fail with "invalid argument".
  mcclWindow_t sendhandle = nullptr;
  mcclWindow_t recvhandle = nullptr;
  CHECK_MCCL(mcclCommWindowRegister(comm, sendbuff,
                                      max_count * (size_t)worldSize * sizeof(uint64_t),
                                      &sendhandle, MCCL_WIN_COLL_SYMMETRIC));
  CHECK_MCCL(mcclCommWindowRegister(comm, recvbuff,
                                      max_count * sizeof(uint64_t), &recvhandle,
                                      MCCL_WIN_COLL_SYMMETRIC));

  std::vector<uint64_t> h_send(max_count * (size_t)worldSize);

  // ==========================================================
  // 1. Correctness Verification
  // ==========================================================
  {
    const size_t test_count = (16ULL << 20) / sizeof(uint64_t) / (size_t)worldSize;

    // Root fills sendbuff: slot r gets value (r+1)
    if (worldRank == root) {
      for (int r = 0; r < worldSize; ++r)
        for (size_t k = 0; k < test_count; ++k)
          h_send[(size_t)r * test_count + k] = (uint64_t)(r + 1);
      CHECK_MUSA(musaMemcpy(sendbuff, h_send.data(),
                            test_count * (size_t)worldSize * sizeof(uint64_t),
                            musaMemcpyHostToDevice));
    }
    CHECK_MUSA(musaMemset(recvbuff, 0, test_count * sizeof(uint64_t)));

    for (int i = 0; i < 4; i++) {
      CHECK_MCCL(mcclScatter(sendbuff, recvbuff, test_count, mcclUint64, root, comm, stream));
    }
    CHECK_MUSA(musaStreamSynchronize(stream));

    std::vector<uint64_t> host_recv(test_count);
    CHECK_MUSA(musaMemcpy(host_recv.data(), recvbuff, test_count * sizeof(uint64_t),
                          musaMemcpyDeviceToHost));
    bool pass = true;
    uint64_t expected = (uint64_t)(worldRank + 1);
    for (size_t k = 0; k < test_count && pass; ++k) {
      if (host_recv[k] != expected) {
        fprintf(stderr, "rank %d: Mismatch at idx %zu: got %lu expected %lu\n",
                worldRank, k, host_recv[k], expected);
        pass = false;
      }
    }
    // Gather pass/fail across all ranks
    int all_pass = pass ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &all_pass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    assert(all_pass);
    if (worldRank == 0) printf("Scatter Correctness Check: PASSED\n");
  }

  {
    int ceEnabled = 0;
    CHECK_MCCL(mcclCommCeEnabled(comm, &ceEnabled));
    if (worldRank == 0)
      printf("CE Scatter path: %s\n", ceEnabled ? "ENABLED" : "DISABLED (kernel fallback)");
  }

  MPI_Barrier(MPI_COMM_WORLD);

  // ==========================================================
  // 2. Performance Benchmark
  // ==========================================================
  auto test_func = [&](size_t total_bytes) {
    // total_bytes = worldSize * count * sizeof(uint64_t)
    const size_t curr_count = total_bytes / sizeof(uint64_t) / (size_t)worldSize;
    if (curr_count == 0 || curr_count > max_count) return;

    if (worldRank == root) {
      for (size_t i = 0; i < curr_count * (size_t)worldSize; ++i) h_send[i] = (uint64_t)i;
      CHECK_MUSA(musaMemcpy(sendbuff, h_send.data(),
                            curr_count * (size_t)worldSize * sizeof(uint64_t),
                            musaMemcpyHostToDevice));
    }

    MPI_Barrier(MPI_COMM_WORLD);

    for (int i = 0; i < 20; i++)
      CHECK_MCCL(mcclScatter(sendbuff, recvbuff, curr_count, mcclUint64, root, comm, stream));
    CHECK_MUSA(musaStreamSynchronize(stream));

    const size_t loop_num = 1000;
    musaEvent_t start, stop;
    CHECK_MUSA(musaEventCreate(&start));
    CHECK_MUSA(musaEventCreate(&stop));
    CHECK_MUSA(musaEventRecord(start, stream));
    for (size_t i = 0; i < loop_num; i++)
      CHECK_MCCL(mcclScatter(sendbuff, recvbuff, curr_count, mcclUint64, root, comm, stream));
    CHECK_MUSA(musaEventRecord(stop, stream));
    CHECK_MUSA(musaStreamSynchronize(stream));

    float time_ms;
    CHECK_MUSA(musaEventElapsedTime(&time_ms, start, stop));
    if (worldRank == 0) {
      double bw = (double)total_bytes * (double)loop_num / 1e9 / (time_ms / 1000.0);
      printf("size = %zu MB, avg_time = %.3f ms, bw = %.3f GB/s\n",
             total_bytes / (1024 * 1024), time_ms / (float)loop_num, bw);
    }

    CHECK_MUSA(musaEventDestroy(start));
    CHECK_MUSA(musaEventDestroy(stop));
  };

  for (size_t size = 1ULL << 20; size <= 1ULL << 30; size *= 2)
    test_func(size);

  // ==========================================================
  // 3. Cleanup
  // ==========================================================
  CHECK_MCCL(mcclCommWindowDeregister(comm, sendhandle));
  CHECK_MCCL(mcclCommWindowDeregister(comm, recvhandle));
  // mcclMemFree has a known issue with muMemRelease on MUSA 5.1 (error 101)
  // CHECK_MCCL(mcclMemFree(sendbuff));
  // CHECK_MCCL(mcclMemFree(recvbuff));
  CHECK_MCCL(mcclCommDestroy(comm));
  CHECK_MUSA(musaStreamDestroy(stream));
  CHECK_MPI(MPI_Finalize());
  return 0;
}
