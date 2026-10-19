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
#include <unistd.h>

#define CHECK_MPI(call) do { \
    int err = call; \
    if (err != MPI_SUCCESS) { \
        fprintf(stderr, "MPI Error %d at %s:%d\n", err, __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

#define CHECK_MUSA(call) do { \
    musaError_t err = call; \
    if (err != musaSuccess) { \
        fprintf(stderr, "MUSA Error %d (%s) at %s:%d\n", err, #call, __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

#define CHECK_MCCL(call) do { \
    mcclResult_t res = call; \
    if (res != mcclSuccess) { \
        fprintf(stderr, "MCCL Error %d (%s) at %s:%d\n", res, #call, __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

int main(int argc, char* argv[]) {
    CHECK_MPI(MPI_Init(&argc, &argv));

    int worldRank, worldSize;
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &worldRank));
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &worldSize));

    if (worldSize < 2) {
        if (worldRank == 0) printf("AllGather requires at least 2 ranks.\n");
        MPI_Finalize();
        return 0;
    }

    int ngpus = 0;
    CHECK_MUSA(musaGetDeviceCount(&ngpus));
    if (ngpus == 0) {
        if (worldRank == 0) fprintf(stderr, "No GPUs found!\n");
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    int dev = worldRank % ngpus;
    MPI_Barrier(MPI_COMM_WORLD);
    CHECK_MUSA(musaSetDevice(dev));
    CHECK_MUSA(musaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);

    musaStream_t stream;
    CHECK_MUSA(musaStreamCreate(&stream));

    mcclUniqueId id;
    if (worldRank == 0) CHECK_MCCL(mcclGetUniqueId(&id));
    CHECK_MPI(MPI_Bcast((void*)&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));

    mcclComm_t comm;
    CHECK_MCCL(mcclAceCommInitRank(&comm, worldSize, id, worldRank));

    // ==========================================================
    // Test Parameters
    // ==========================================================
    const size_t max_total_bytes = 1ULL << 30; // 1GB Max
    const size_t max_total_count = max_total_bytes / sizeof(uint64_t);
    const size_t max_count_per_rank = max_total_count / (size_t)worldSize;

    void* sendbuff = nullptr;
    void* recvbuff = nullptr;

    // Try symmetric memory first (required for CE path); fall back to musaMalloc
    bool use_sym_mem = false;
    mcclResult_t alloc_ret = mcclMemAlloc(&sendbuff, max_count_per_rank * sizeof(uint64_t));
    if (alloc_ret == mcclSuccess) {
        alloc_ret = mcclMemAlloc(&recvbuff, max_total_count * sizeof(uint64_t));
        if (alloc_ret == mcclSuccess) {
            use_sym_mem = true;
        } else {
            mcclMemFree(sendbuff);
            sendbuff = nullptr;
        }
    }
    if (!use_sym_mem) {
        CHECK_MUSA(musaMalloc(&sendbuff, max_count_per_rank * sizeof(uint64_t)));
        CHECK_MUSA(musaMalloc(&recvbuff, max_total_count * sizeof(uint64_t)));
    }
    if (worldRank == 0)
        printf("Memory type: %s\n", use_sym_mem ? "symmetric (mcclMemAlloc)" : "regular (musaMalloc)");

    // Register windows once for the full buffer size. Re-registering the same
    // VMM allocation with different sizes on each benchmark iteration triggers
    // repeated muMemMap/muMemUnmap cycles that confuse the bootstrap barrier
    // sequencing and cause muMemMap to fail with "invalid argument".
    mcclWindow_t sendhandle = nullptr;
    mcclWindow_t recvhandle = nullptr;
    if (use_sym_mem) {
        CHECK_MCCL(mcclCommWindowRegister(comm, sendbuff,
                                            max_count_per_rank * sizeof(uint64_t), &sendhandle,
                                            MCCL_WIN_COLL_SYMMETRIC));
        CHECK_MCCL(mcclCommWindowRegister(comm, recvbuff,
                                            max_total_count * sizeof(uint64_t), &recvhandle,
                                            MCCL_WIN_COLL_SYMMETRIC));
    }

    std::vector<uint64_t> h_data(max_total_count);

    // ==========================================================
    // 1. Correctness Verification (Small Size)
    // ==========================================================
    {
        const size_t test_bytes = 16ULL << 20; // 16 MB
        const size_t test_total_count = test_bytes / sizeof(uint64_t);
        const size_t test_count_per_rank = test_total_count / (size_t)worldSize;

        for (size_t k = 0; k < test_count_per_rank; ++k)
            h_data[k] = (uint64_t)(worldRank * 1000 + k);

        CHECK_MUSA(musaMemcpy(sendbuff, h_data.data(), test_count_per_rank * sizeof(uint64_t),
                              musaMemcpyHostToDevice));
        CHECK_MUSA(musaMemset(recvbuff, 0, test_total_count * sizeof(uint64_t)));

        for (int i = 0; i < 4; i++) {
            CHECK_MCCL(mcclAllGather(sendbuff, recvbuff, test_count_per_rank, mcclUint64, comm, stream));
        }
        CHECK_MUSA(musaStreamSynchronize(stream));

        std::vector<uint64_t> host_recv(test_total_count);
        CHECK_MUSA(musaMemcpy(host_recv.data(), recvbuff, test_total_count * sizeof(uint64_t),
                              musaMemcpyDeviceToHost));

        bool pass = true;
        for (int r = 0; r < worldSize && pass; ++r) {
            for (size_t k = 0; k < test_count_per_rank && pass; ++k) {
                uint64_t expected = (uint64_t)(r * 1000 + k);
                if (host_recv[r * test_count_per_rank + k] != expected) {
                    pass = false;
                    if (worldRank == 0)
                        fprintf(stderr, "Mismatch at rank %d, block %d, idx %zu: got %lu expected %lu\n",
                                worldRank, r, k, host_recv[r * test_count_per_rank + k], expected);
                }
            }
        }

        assert(pass);
        if (worldRank == 0) printf("AllGather Correctness Check: PASSED\n");
    }

    // Detect whether CE AllGather path is active
    {
        int ceEnabled = 0;
        CHECK_MCCL(mcclCommCeEnabled(comm, &ceEnabled));
        if (worldRank == 0) {
            printf("CE AllGather path: %s\n",
                   ceEnabled ? "ENABLED" : "DISABLED (falling back to kernel path)");
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // ==========================================================
    // 2. Performance Benchmark
    // ==========================================================
    auto test_func = [&](size_t total_transfer_size) {
        const size_t curr_total_count = total_transfer_size / sizeof(uint64_t);
        const size_t curr_count_per_rank = curr_total_count / (size_t)worldSize;

        if (curr_count_per_rank > max_count_per_rank) return;

        for (size_t k = 0; k < curr_count_per_rank; ++k)
            h_data[k] = (uint64_t)worldRank;
        CHECK_MUSA(musaMemcpy(sendbuff, h_data.data(), curr_count_per_rank * sizeof(uint64_t),
                              musaMemcpyHostToDevice));

        MPI_Barrier(MPI_COMM_WORLD);

        // Warmup
        for (int i = 0; i < 20; i++) {
            CHECK_MCCL(mcclAllGather(sendbuff, recvbuff, curr_count_per_rank, mcclUint64, comm, stream));
        }
        CHECK_MUSA(musaStreamSynchronize(stream));

        // Timed Run
        const size_t loop_num = 1000;
        musaEvent_t start, stop;
        CHECK_MUSA(musaEventCreate(&start));
        CHECK_MUSA(musaEventCreate(&stop));

        CHECK_MUSA(musaEventRecord(start, stream));
        for (size_t i = 0; i < loop_num; i++) {
            CHECK_MCCL(mcclAllGather(sendbuff, recvbuff, curr_count_per_rank, mcclUint64, comm, stream));
        }
        CHECK_MUSA(musaEventRecord(stop, stream));
        CHECK_MUSA(musaStreamSynchronize(stream));

        float time_ms;
        CHECK_MUSA(musaEventElapsedTime(&time_ms, start, stop));

        if (worldRank == 0) {
            double seconds = time_ms / 1000.0;
            double gigabytes = (double)total_transfer_size * (double)loop_num / 1e9;
            double bw = gigabytes / seconds;
            double factor = (double)(worldSize - 1) / (double)worldSize;
            double bw_ce = bw * factor;
            printf("size = %zu MB, avg_time = %.3f ms, bw = %.3f GB/s, bw_ce = %.3f GB/s\n",
                   total_transfer_size / (1024 * 1024), time_ms / (float)loop_num, bw, bw_ce);
        }

        CHECK_MUSA(musaEventDestroy(start));
        CHECK_MUSA(musaEventDestroy(stop));
    };

    for (size_t size = 1ULL << 20; size <= max_total_bytes; size *= 2) {
        test_func(size);
    }

    // ==========================================================
    // 3. Cleanup
    // ==========================================================
    if (use_sym_mem) {
        CHECK_MCCL(mcclCommWindowDeregister(comm, sendhandle));
        CHECK_MCCL(mcclCommWindowDeregister(comm, recvhandle));
        // mcclMemFree has a known issue with muMemRelease on MUSA 5.1 (error 101)
        // CHECK_MCCL(mcclMemFree(sendbuff));
        // CHECK_MCCL(mcclMemFree(recvbuff));
    } else {
        CHECK_MUSA(musaFree(sendbuff));
        CHECK_MUSA(musaFree(recvbuff));
    }
    CHECK_MCCL(mcclCommDestroy(comm));
    CHECK_MUSA(musaStreamDestroy(stream));
    CHECK_MPI(MPI_Finalize());

    return 0;
}
