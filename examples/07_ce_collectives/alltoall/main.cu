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
    if (worldRank == 0) printf("AlltoAll requires at least 2 ranks.\n");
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

  // AlltoAll: each rank sends count elems to every rank and receives count elems
  // from every rank. sendbuff[j*count .. (j+1)*count) goes to rank j;
  // recvbuff[i*count .. (i+1)*count) comes from rank i.
  // Both buffers have size worldSize*count.
  const size_t max_count = (1ULL << 30) / sizeof(uint64_t) / (size_t)worldSize;

  void* sendbuff = nullptr;
  void* recvbuff = nullptr;
  CHECK_MCCL(mcclMemAlloc(&sendbuff, max_count * (size_t)worldSize * sizeof(uint64_t)));
  CHECK_MCCL(mcclMemAlloc(&recvbuff, max_count * (size_t)worldSize * sizeof(uint64_t)));

  // Register window once for the full buffer size to avoid repeated
  // muMemMap/muMemUnmap cycles that cause bootstrap barrier mismatches.
  mcclWindow_t sendhandle = nullptr;
  CHECK_MCCL(mcclCommWindowRegister(comm, sendbuff,
                                      max_count * (size_t)worldSize * sizeof(uint64_t),
                                      &sendhandle, MCCL_WIN_COLL_SYMMETRIC));

  std::vector<uint64_t> h_send(max_count * (size_t)worldSize);

  // ==========================================================
  // 1. Correctness Verification
  // ==========================================================
  {
    const size_t test_count = (16ULL << 20) / sizeof(uint64_t) / (size_t)worldSize;

    // Rank r fills slot j with value (r * worldSize + j) so we can verify
    // that recvbuff[i*count..] == i*worldSize + worldRank for all i.
    for (int j = 0; j < worldSize; ++j)
      for (size_t k = 0; k < test_count; ++k)
        h_send[(size_t)j * test_count + k] = (uint64_t)(worldRank * worldSize + j);
    CHECK_MUSA(musaMemcpy(sendbuff, h_send.data(),
                          test_count * (size_t)worldSize * sizeof(uint64_t),
                          musaMemcpyHostToDevice));
    CHECK_MUSA(musaMemset(recvbuff, 0, test_count * (size_t)worldSize * sizeof(uint64_t)));

    for (int i = 0; i < 4; i++) {
      CHECK_MCCL(mcclAlltoAll(sendbuff, recvbuff, test_count, mcclUint64, comm, stream));
    }
    CHECK_MUSA(musaStreamSynchronize(stream));

    std::vector<uint64_t> host_recv(test_count * (size_t)worldSize);
    CHECK_MUSA(musaMemcpy(host_recv.data(), recvbuff,
                          test_count * (size_t)worldSize * sizeof(uint64_t),
                          musaMemcpyDeviceToHost));
    bool pass = true;
    for (int i = 0; i < worldSize && pass; ++i) {
      // Data from rank i: rank i sent slot worldRank with value i*worldSize+worldRank
      uint64_t expected = (uint64_t)(i * worldSize + worldRank);
      for (size_t k = 0; k < test_count && pass; ++k) {
        if (host_recv[(size_t)i * test_count + k] != expected) {
          fprintf(stderr, "rank %d: Mismatch from rank %d idx %zu: got %lu expected %lu\n",
                  worldRank, i, k, host_recv[(size_t)i * test_count + k], expected);
          pass = false;
        }
      }
    }
    int all_pass = pass ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &all_pass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    assert(all_pass);
    if (worldRank == 0) printf("AlltoAll Correctness Check: PASSED\n");
  }

  {
    int ceEnabled = 0;
    CHECK_MCCL(mcclCommCeEnabled(comm, &ceEnabled));
    if (worldRank == 0)
      printf("CE AlltoAll path: %s\n", ceEnabled ? "ENABLED" : "DISABLED (kernel fallback)");
  }

  MPI_Barrier(MPI_COMM_WORLD);

  // ==========================================================
  // 2. Performance Benchmark
  // ==========================================================
  auto test_func = [&](size_t total_bytes) {
    // total_bytes = worldSize * count * sizeof(uint64_t)
    const size_t curr_count = total_bytes / sizeof(uint64_t) / (size_t)worldSize;
    if (curr_count == 0 || curr_count > max_count) return;

    for (size_t i = 0; i < curr_count * (size_t)worldSize; ++i)
      h_send[i] = (uint64_t)worldRank;
    CHECK_MUSA(musaMemcpy(sendbuff, h_send.data(),
                          curr_count * (size_t)worldSize * sizeof(uint64_t),
                          musaMemcpyHostToDevice));

    MPI_Barrier(MPI_COMM_WORLD);

    for (int i = 0; i < 20; i++)
      CHECK_MCCL(mcclAlltoAll(sendbuff, recvbuff, curr_count, mcclUint64, comm, stream));
    CHECK_MUSA(musaStreamSynchronize(stream));

    const size_t loop_num = 1000;
    musaEvent_t start, stop;
    CHECK_MUSA(musaEventCreate(&start));
    CHECK_MUSA(musaEventCreate(&stop));
    CHECK_MUSA(musaEventRecord(start, stream));
    for (size_t i = 0; i < loop_num; i++)
      CHECK_MCCL(mcclAlltoAll(sendbuff, recvbuff, curr_count, mcclUint64, comm, stream));
    CHECK_MUSA(musaEventRecord(stop, stream));
    CHECK_MUSA(musaStreamSynchronize(stream));

    float time_ms;
    CHECK_MUSA(musaEventElapsedTime(&time_ms, start, stop));
    if (worldRank == 0) {
      // AlltoAll bus BW: each rank sends (worldSize-1)*count elems
      double factor = (double)(worldSize - 1) / (double)worldSize;
      double bw = (double)total_bytes * (double)loop_num / 1e9 / (time_ms / 1000.0);
      double bw_ce = bw * factor;
      printf("size = %zu MB, avg_time = %.3f ms, bw = %.3f GB/s, bw_ce = %.3f GB/s\n",
             total_bytes / (1024 * 1024), time_ms / (float)loop_num, bw, bw_ce);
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
  // CHECK_MCCL(mcclMemFree(sendbuff));
  // CHECK_MCCL(mcclMemFree(recvbuff));
  CHECK_MCCL(mcclCommDestroy(comm));
  CHECK_MUSA(musaStreamDestroy(stream));
  CHECK_MPI(MPI_Finalize());
  return 0;
}
