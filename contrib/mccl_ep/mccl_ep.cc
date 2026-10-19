/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include <unistd.h>
#include <fcntl.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <vector>
#include <musa.h>
#include <mccl.h>
// build/include can lag the libmccl.so ABI. Include the source core header
// first so mcclDevCommRequirements matches mcclDevCommCreate's runtime checks.
#include "../../src/include/mccl_device/core.h"
#include <mccl_device.h>
#include "include/common.hpp"
#include "include/mccl_ep.h"

// HT (High Throughput) includes
#include "device/hybridep_adapter.cuh"
#include "device/hybridep_configs.cuh"

// Internal definition of the opaque mcclNDTensor type
struct mcclNDTensor {
    unsigned int version;
    unsigned int ndim;
    unsigned int* sizes;
    unsigned int* strides;
    mcclDataType_t datatype;
    void* data;
    unsigned int tag;
    mcclEpTensorFlags_t flags;
    bool owns_data;
};

// Forward declarations for HT functions
static mcclResult_t init_hybridep_intranode(mcclEpGroup_t ep_group, const mcclEpGroupConfig_t* config, musaStream_t stream);
static mcclResult_t destroy_hybridep_intranode(mcclEpGroup_t ep_group);
static mcclResult_t init_hybridep_internode(mcclEpGroup_t ep_group, const mcclEpGroupConfig_t* config, musaStream_t stream);
static mcclResult_t destroy_hybridep_internode(mcclEpGroup_t ep_group);
static void tensor_free(mcclEpGroup_t group, mcclNDTensor_t t);

static musaError_t default_ep_alloc(void** ptr, size_t size, void* context) {
    (void)context;
    return musaMalloc(ptr, size);
}

static musaError_t default_ep_free(void* ptr, void* context) {
    (void)context;
    return musaFree(ptr);
}

// Define MCCL_CHECK_RESULT macro for MCCL error checking
#ifndef MCCL_CHECK_RESULT
#define MCCL_CHECK_RESULT(cmd) do {                 \
  mcclResult_t res = cmd;                           \
  if (res != mcclSuccess) {                         \
    fprintf(stderr, "MCCL error %d at %s:%d\n",     \
            res, __FILE__, __LINE__);               \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)
#endif

// Helper function to convert mcclDataType_t to musaDataType_t
static musaDataType_t mcclDataTypeToMusaDataType(mcclDataType_t mccl_type) {
    switch (mccl_type) {
        case mcclFloat16:    return MUSA_R_16F;
        case mcclFloat32:    return MUSA_R_32F;
        case mcclFloat64:    return MUSA_R_64F;
        case mcclBfloat16:   return MUSA_R_16BF;
        case mcclInt8:       return MUSA_R_8I;
        case mcclInt32:      return MUSA_R_32I;
        case mcclInt64:      return MUSA_R_64I;
        case mcclUint8:      return MUSA_R_8U;
        case mcclUint32:     return MUSA_R_32U;
        case mcclUint64:     return MUSA_R_64U;
        default:
            assert(false && "Unsupported mcclDataType_t for conversion to musaDataType_t");
            return MUSA_R_16BF; // Default fallback
    }
}

static size_t mcclTypeSize(mcclDataType_t mccl_type) {
    switch (mccl_type) {
        case mcclInt8:
        case mcclUint8:
        case mcclFloat8e4m3:
        case mcclFloat8e5m2:
            return 1;
        case mcclFloat16:
        case mcclBfloat16:
            return 2;
        case mcclInt32:
        case mcclUint32:
        case mcclFloat32:
            return 4;
        case mcclInt64:
        case mcclUint64:
        case mcclFloat64:
            return 8;
        default:
            assert(false && "Unsupported mcclDataType_t for size query");
            return 0;
    }
}

// Allgather on host memory using MCCL (used once for hostname exchange).
// This operates on a single in-place host buffer, unlike batchAllGatherIpcHandles
// which batches multiple IPC handles via a packed device buffer.
// Each rank contributes element_size bytes at offset rank * element_size.
static void mcclAllGatherHost(
    void* host_buffer,
    size_t element_size,
    int rank,
    int nRanks,
    mcclComm_t comm,
    musaStream_t stream
) {
    const size_t total_size = element_size * nRanks;
    void* d_buffer;
    MUSA_CHECK(musaMalloc(&d_buffer, total_size));
    MUSA_CHECK(musaMemcpy(
        static_cast<uint8_t*>(d_buffer) + rank * element_size,
        static_cast<uint8_t*>(host_buffer) + rank * element_size,
        element_size, musaMemcpyHostToDevice));
    MCCL_CHECK_RESULT(mcclAllGather(
        static_cast<uint8_t*>(d_buffer) + rank * element_size,
        d_buffer, element_size, mcclUint8, comm, stream));
    MUSA_CHECK(musaStreamSynchronize(stream));
    MUSA_CHECK(musaMemcpy(host_buffer, d_buffer, total_size, musaMemcpyDeviceToHost));
    MUSA_CHECK(musaFree(d_buffer));
}

// MCCL barrier using AllReduce.
// If workspace is provided, it is used directly (must be at least sizeof(int) device bytes).
// Otherwise a temporary musaMalloc/musaFree pair is used as fallback.
static mcclResult_t mcclBarrier(mcclComm_t comm, musaStream_t stream, void* workspace = nullptr) {
    int *mccl_barrier_var = nullptr;
    bool owns_memory = false;
    if (workspace) {
        mccl_barrier_var = static_cast<int*>(workspace);
    } else {
        MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&mccl_barrier_var), sizeof(int)));
        owns_memory = true;
    }
    MUSA_CHECK(musaMemset(mccl_barrier_var, 0, sizeof(int)));
    MCCL_CHECK_RESULT(mcclAllReduce(mccl_barrier_var, mccl_barrier_var, 1, mcclInt, mcclSum, comm, stream));
    MUSA_CHECK(musaDeviceSynchronize());
    if (owns_memory) {
        MUSA_CHECK(musaFree(mccl_barrier_var));
    }
    return mcclSuccess;
}

static void hostRendezvousAllGather(
    const void* local_data,
    void* global_data,
    size_t per_rank_size,
    int rank,
    int nRanks,
    const char* tag
);

static bool read_full(int fd, void* buf, size_t size) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < size) {
        ssize_t n = read(fd, p + done, size - done);
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

static bool write_full(int fd, const void* buf, size_t size) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < size) {
        ssize_t n = write(fd, p + done, size - done);
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

static void tcpRendezvousAllGather(
    const void* local_data,
    void* global_data,
    size_t per_rank_size,
    int rank,
    int nRanks,
    const char* tag
) {
    const char* host_env = getenv("MCCL_EP_RENDEZVOUS_HOST");
    const char* port_env = getenv("MCCL_EP_RENDEZVOUS_PORT");
    const char* host = host_env ? host_env : "127.0.0.1";
    int base_port = port_env ? atoi(port_env) : 29577;
    int port = base_port + (std::hash<std::string>{}(std::string(tag)) % 97);

    auto fail = [&](const char* what) {
        fprintf(stderr, "TCP rendezvous %s failed for tag %s rank %d\n", what, tag, rank);
        abort();
    };

    if (rank == 0) {
        int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) fail("socket");
        int one = 1;
        setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr = {};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) fail("bind");
        if (listen(listen_fd, nRanks) != 0) fail("listen");

        uint8_t* out = static_cast<uint8_t*>(global_data);
        memcpy(out, local_data, per_rank_size);
        std::vector<int> clients;
        clients.reserve(std::max(0, nRanks - 1));
        for (int i = 1; i < nRanks; ++i) {
            int cfd = accept(listen_fd, nullptr, nullptr);
            if (cfd < 0) fail("accept");
            int peer_rank = -1;
            if (!read_full(cfd, &peer_rank, sizeof(peer_rank))) fail("read rank");
            if (peer_rank <= 0 || peer_rank >= nRanks) fail("bad peer rank");
            if (!read_full(cfd, out + static_cast<size_t>(peer_rank) * per_rank_size, per_rank_size)) {
                fail("read payload");
            }
            clients.push_back(cfd);
        }
        for (int cfd : clients) {
            if (!write_full(cfd, global_data, per_rank_size * nRanks)) fail("write global");
            close(cfd);
        }
        close(listen_fd);
    } else {
        addrinfo hints = {};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        std::string port_str = std::to_string(port);
        if (getaddrinfo(host, port_str.c_str(), &hints, &res) != 0) fail("resolve");
        int fd = -1;
        for (int retry = 0; retry < 10000 && fd < 0; ++retry) {
            for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
                int s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
                if (s < 0) continue;
                if (connect(s, ai->ai_addr, ai->ai_addrlen) == 0) {
                    fd = s;
                    break;
                }
                close(s);
            }
            if (fd < 0) usleep(1000);
        }
        freeaddrinfo(res);
        if (fd < 0) fail("connect");
        if (!write_full(fd, &rank, sizeof(rank))) fail("write rank");
        if (!write_full(fd, local_data, per_rank_size)) fail("write payload");
        if (!read_full(fd, global_data, per_rank_size * nRanks)) fail("read global");
        close(fd);
    }
}

static void getPhysicalTopology(
    mcclComm_t comm,
    musaStream_t stream,
    int rank,
    int nRanks,
    int* out_nNodes,
    int* out_gpus_per_node,
    int* out_node_id
) {
    (void)comm;
    (void)stream;
    constexpr size_t kHostNameLen = 256;
    char local_hostname[kHostNameLen] = {};
    if (gethostname(local_hostname, sizeof(local_hostname) - 1) != 0) {
        snprintf(local_hostname, sizeof(local_hostname), "unknown");
    }
    std::unique_ptr<char[]> hostnames(new char[static_cast<size_t>(nRanks) * kHostNameLen]());
    void* d_local_hostname = nullptr;
    void* d_hostnames = nullptr;
    MUSA_CHECK(musaMalloc(&d_local_hostname, kHostNameLen));
    MUSA_CHECK(musaMalloc(&d_hostnames, static_cast<size_t>(nRanks) * kHostNameLen));
    MUSA_CHECK(musaMemcpyAsync(d_local_hostname, local_hostname, kHostNameLen,
                               musaMemcpyHostToDevice, stream));
    MCCL_CHECK_RESULT(mcclAllGather(d_local_hostname, d_hostnames, kHostNameLen,
                                    mcclInt8, comm, stream));
    MUSA_CHECK(musaMemcpyAsync(hostnames.get(), d_hostnames,
                               static_cast<size_t>(nRanks) * kHostNameLen,
                               musaMemcpyDeviceToHost, stream));
    MUSA_CHECK(musaStreamSynchronize(stream));
    MUSA_CHECK(musaFree(d_local_hostname));
    MUSA_CHECK(musaFree(d_hostnames));

    std::vector<std::string> nodes;
    nodes.reserve(nRanks);
    int node_id = -1;
    int local_count = 0;
    for (int r = 0; r < nRanks; ++r) {
        const char* h = hostnames.get() + static_cast<size_t>(r) * kHostNameLen;
        auto it = std::find(nodes.begin(), nodes.end(), std::string(h));
        if (it == nodes.end()) {
            nodes.emplace_back(h);
            it = nodes.end() - 1;
        }
        const int cur_node = static_cast<int>(it - nodes.begin());
        if (strcmp(h, local_hostname) == 0) {
            ++local_count;
            node_id = cur_node;
        }
    }

    assert(node_id >= 0 && local_count > 0);
    assert((nRanks % static_cast<int>(nodes.size())) == 0 &&
           "mcclEpCreateGroup: HT requires balanced ranks per physical node");
    assert(local_count == nRanks / static_cast<int>(nodes.size()) &&
           "mcclEpCreateGroup: HT requires balanced ranks per physical node");

    *out_nNodes = static_cast<int>(nodes.size());
    *out_gpus_per_node = local_count;
    *out_node_id = node_id;
}

static void hostRendezvousAllGather(
    const void* local_data,
    void* global_data,
    size_t per_rank_size,
    int rank,
    int nRanks,
    const char* tag
) {
    static uint64_t rendezvous_seq = 0;
    const uint64_t seq = rendezvous_seq++;
    const size_t total_size = per_rank_size * nRanks;
    const size_t ready_size = static_cast<size_t>(nRanks) * sizeof(uint64_t);
    const size_t file_size = ready_size + total_size;
    constexpr int kMaxRendezvousRetries = 120000;

    char cwd[4096] = {};
    if (getcwd(cwd, sizeof(cwd)) == nullptr) {
        snprintf(cwd, sizeof(cwd), "unknown");
    }
    std::string rendezvous_key = std::string(cwd) + ":" + tag + ":" +
        std::to_string(nRanks) + ":" + std::to_string(seq);
    const auto key_hash = std::hash<std::string>{}(rendezvous_key);
    std::string shm_path = std::string(cwd) + "/.mccl_ep_" + std::string(tag) + "_" +
        std::to_string(static_cast<unsigned long long>(getuid())) + "_" +
        std::to_string(static_cast<unsigned long long>(key_hash));

    int fd = -1;
    if (rank == 0) {
        fd = open(shm_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        if (fd < 0 || ftruncate(fd, static_cast<off_t>(file_size)) != 0) {
            perror("host rendezvous create");
            abort();
        }
    } else {
        for (int retry = 0; retry < kMaxRendezvousRetries; ++retry) {
            fd = open(shm_path.c_str(), O_RDWR, 0600);
            if (fd >= 0) break;
            usleep(1000);
        }
        if (fd < 0) {
            perror("host rendezvous open");
            abort();
        }
    }

    if (pwrite(fd, local_data, per_rank_size,
               static_cast<off_t>(ready_size + static_cast<size_t>(rank) * per_rank_size)) !=
        static_cast<ssize_t>(per_rank_size)) {
        perror("host rendezvous write");
        abort();
    }
    const uint64_t ready_magic = 0x4d43434c45504147ull; // "MCCLEPAG"
    const uint64_t done_magic = 0x4d43434c4550444eull;  // "MCCLEPDN"
    if (pwrite(fd, &ready_magic, sizeof(ready_magic),
               static_cast<off_t>(static_cast<size_t>(rank) * sizeof(uint64_t))) !=
        static_cast<ssize_t>(sizeof(ready_magic))) {
        perror("host rendezvous ready");
        abort();
    }

    std::unique_ptr<uint64_t[]> ready_buf(new uint64_t[nRanks]);
    bool all_ready = false;
    for (int retry = 0; retry < kMaxRendezvousRetries && !all_ready; ++retry) {
        if (pread(fd, ready_buf.get(), ready_size, 0) != static_cast<ssize_t>(ready_size)) {
            perror("host rendezvous read ready");
            abort();
        }
        all_ready = true;
        for (int r = 0; r < nRanks; ++r) {
            all_ready &= (ready_buf[r] == ready_magic || ready_buf[r] == done_magic);
        }
        if (!all_ready) usleep(1000);
    }
    if (!all_ready) {
        fprintf(stderr, "Timed out waiting for host rendezvous at %s\n", shm_path.c_str());
        abort();
    }
    if (pread(fd, global_data, total_size, static_cast<off_t>(ready_size)) !=
        static_cast<ssize_t>(total_size)) {
        perror("host rendezvous read data");
        abort();
    }

    if (pwrite(fd, &done_magic, sizeof(done_magic),
               static_cast<off_t>(static_cast<size_t>(rank) * sizeof(uint64_t))) !=
        static_cast<ssize_t>(sizeof(done_magic))) {
        perror("host rendezvous done");
        abort();
    }

    bool all_done = false;
    for (int retry = 0; retry < kMaxRendezvousRetries && !all_done; ++retry) {
        if (pread(fd, ready_buf.get(), ready_size, 0) != static_cast<ssize_t>(ready_size)) {
            perror("host rendezvous read done");
            abort();
        }
        all_done = true;
        for (int r = 0; r < nRanks; ++r) all_done &= (ready_buf[r] == done_magic);
        if (!all_done) usleep(1000);
    }
    if (!all_done) {
        fprintf(stderr, "Timed out waiting for host rendezvous completion at %s\n", shm_path.c_str());
        abort();
    }
    close(fd);
    if (rank == 0) unlink(shm_path.c_str());
}

// Opaque struct definitions
struct mcclEpGroup {
    mcclComm_t comm;

    int nRanks;               // Total number of ranks (from mcclCommCount)
    int rank;                 // This rank's ID
    int nNodes;               // Number of nodes

    void* ep_workspace;       // Device workspace for EP operations
    int musa_device_id;        // MUSA device ID
    int lsa_team_size;        // LSA team size: mcclTeamLsa(comm).nRanks
    int rdma_ranks;           // RDMA ranks (nRanks / lsa_team_size)
    int rdma_rank;            // RDMA rank (rank / lsa_team_size)
    void* rdma_buffer;
    mcclEpGroupConfig_t config;         // Stored configuration

    struct {
        // Split communicator: groups ranks with same local_rank across nodes (nNodes ranks each)
        mcclComm_t split_comm = nullptr;      // Sub-communicator for GIN (nNodes ranks)
        // Device communicator (single comm, multiple contexts)
        mcclDevComm_t* dcomms = nullptr;      // Host array of device communicators
        mcclDevComm_t* d_dcomms = nullptr;    // Device array of device communicators
        int num_comms = 0;                     // Number of communicators (always 1)
        int num_dcomms = 0;                    // Number of device comms
        int qps_per_rank = 0;                  // Total QPs (connections) per rank
        int num_ctx_per_comm = 0;              // Number of contexts per communicator

        // GIN memory base pointer and window
        void* gin_base_ptr = nullptr;         // Base pointer for all GIN memory
        mcclWindow_t mccl_window = {};        // Single registered window handle (pointer-sized)
        unsigned signals_base = 0;            // Base signal ID for dispatch
        unsigned combine_signal_offset = 0;   // Signal offset for combine operations
        int num_total_signals = 0;            // Total number of signals

        // Used by kernels to calculate actual addresses for RDMA puts
        size_t rdma_intra_node_red_token_offset = 0;
        size_t combine_rdma_inter_node_group_token_offset = 0;
        size_t rdma_intra_node_red_prob_offset = 0;
        size_t combine_rdma_inter_node_group_prob_offset = 0;
        size_t token_staging_offset = 0;
        size_t dense_prob_offset = 0;
        size_t scaling_factor_staging_offset = 0;

        // Layout: [NUM_LSA_TEAMS-1][BATCH_SIZE * bytes_per_entry]
        // bytes_per_entry = hidden * sizeof(TOKEN_DATA_TYPE) + prob_size + sf_size
        size_t rdma_send_staging_offset = 0;
        size_t rdma_inter_node_group_packed_offset = 0;  // Packed receive buffer (token+prob+sf)

        unsigned signals_tail_base = 0;         // Base signal ID for tail tracking (sender -> receiver)
        int num_max_rdma_chunked_send_tokens = HYBRIDEP_DISPATCH_RDMA_BATCH_SIZE;

    } gin_config;

    int num_local_experts;    // Number of local experts (num_experts / comm->nRanks)
    int max_recv_tokens;      // Worst-case receive capacity: nRanks * max_dispatch_tokens_per_rank
    int hidden;               // Hidden size (max_token_bytes / mcclTypeSize(mcclBfloat16))
    unsigned int device_sm_count; // Number of SMs on the device
    unsigned int num_sms_ht; // Number of SMs to use for HT kernels

    // Custom allocator function pointers
    mcclEpAllocFn_t alloc_fn;
    mcclEpFreeFn_t free_fn;
    void* alloc_context;

    // Physical node properties (MUSA device assignment, IPC between co-located GPUs)
    int gpus_per_node;    // Physical GPUs per node (nRanks / nNodes)
    int rank_in_node;     // Per-node MUSA device ordinal (= musa_device_id)
    int node_id;          // Physical node index (rank / gpus_per_node)

    // Kernel params (node-based for HT; lsa_rank_count == gpus_per_node)
    int lsa_rank_count;   // Ranks per node passed to HT kernels as num_ranks_per_node

    // MCCL device API
    size_t num_mccl_comms;
    std::vector<mcclComm_t> mccl_comms;
    mcclDevComm_t* mccl_dev_comms;
    mcclWindow_t* mccl_wins;
    int num_dispatch_signals;

    // HT buffers for intranode communication
    struct {
        // IPC-mapped buffer pointer arrays (fixed-size, indexed by local NVL rank)
        // Host arrays for population and cleanup
        void **dispatch_expert_output_token_buffer_ptrs;
        float **dispatch_expert_output_prob_buffer_ptrs;
        float **dispatch_expert_output_scaling_factor_buffer_ptrs;
        uint16_t **combine_expert_input_token_buffer_ptrs;
        float **combine_expert_input_prob_buffer_ptrs;

        // Local buffers (owned by this rank)
        void *expert_output_token;
        float *expert_output_prob;
        float *expert_output_scaling_factor;
        uint16_t *expert_input_token;
        float *expert_input_prob;

        // Sync flags (rank 0 allocates, others IPC-map)
        uint32_t *intra_node_write_completion_flags;
        uint32_t *combine_intra_node_write_completion_flags;
        // Grid barrier counter for fused device_sync in dispatch tail (per-rank, not IPC-shared)
        uint32_t *dispatch_grid_barrier_counter;
        // Host-side expected flag counters (replaces device-side update_expected_value_kernel)
        uint64_t host_dispatch_expected_rdma = 0;
        uint32_t host_dispatch_expected_intra = 0;
        uint64_t host_combine_expected_rdma = 0;
        uint32_t host_combine_expected_intra = 0;

        // RDMA buffers (multi-node only)
        uint64_t *rdma_inter_node_group_flags;
        uint16_t *rdma_intra_node_red_token;
        float *rdma_intra_node_red_prob;
        uint16_t *combine_rdma_inter_node_group_token;
        float *combine_rdma_inter_node_group_prob;
        uint64_t *combine_rdma_inter_node_group_flags;

        // Pre-registered dispatch buffers (group-level, allocated during Group Create)
        // These are pre-registered with GIN to avoid ~60ms registration overhead during dispatch
        void *token_staging_buffer;          // Pre-registered staging buffer for user tokens
        float *dense_prob_buffer;            // Pre-registered buffer for sparse→dense prob conversion
        float *scaling_factor_staging_buffer; // Pre-registered staging buffer for FP8 scaling factors

        // Merged IPC buffer (single musaMalloc for all IPC-shared buffers)
        void* ipc_mega_buffer = nullptr;
        size_t ipc_mega_buffer_size = 0;
        size_t ipc_dispatch_token_offset = 0;
        size_t ipc_dispatch_prob_offset = 0;
        size_t ipc_combine_token_offset = 0;
        size_t ipc_combine_prob_offset = 0;

        void** peer_ipc_base_ptrs = nullptr;   // Opened IPC base pointers per peer (for cleanup)
        void* host_ptr_block = nullptr;        // Single musaHostAlloc for all pointer arrays

        // Config
        bool initialized;
        bool internode_initialized;
    } ht_buffers;

    // Constructor to properly initialize all members
    mcclEpGroup() :
        comm(nullptr),
        nRanks(0),
        rank(0),
        nNodes(0),
        ep_workspace(nullptr),
        musa_device_id(0),
        rdma_ranks(0),
        rdma_rank(0),
        rdma_buffer(nullptr),
        config{},
        num_local_experts(0),
        max_recv_tokens(0),
        hidden(0),
        device_sm_count(0),
        num_sms_ht(0),
        alloc_fn(nullptr),
        free_fn(nullptr),
        alloc_context(nullptr),
        gpus_per_node(0),
        rank_in_node(0),
        node_id(0),
        lsa_rank_count(0),
        num_mccl_comms(0),
        mccl_comms{},
        mccl_dev_comms(nullptr),
        mccl_wins(nullptr),
        num_dispatch_signals(0),
        ht_buffers{} {}
};

// Batch allgather of multiple IPC handles in a single MCCL collective.
// Reduces N separate musaMalloc/mcclAllGather/musaFree cycles to just 1.
// local_handles: array of num_handles local IPC handle pointers (each MUSA_IPC_HANDLE_SIZE bytes)
// all_handles:   array of num_handles output buffers (each MUSA_IPC_HANDLE_SIZE * nRanks bytes)
static void batchAllGatherIpcHandles(
    const void* const* local_handles,
    void** all_handles,
    int num_handles,
    int rank,
    int nRanks,
    int node_id,
    int gpus_per_node,
    int rank_in_node,
    mcclComm_t comm,
    musaStream_t stream
) {
    const size_t per_rank_size = static_cast<size_t>(num_handles) * MUSA_IPC_HANDLE_SIZE;
    const size_t total_size = per_rank_size * gpus_per_node;
    const size_t ready_size = static_cast<size_t>(gpus_per_node) * sizeof(uint64_t);
    const size_t file_size = ready_size + total_size;

    // Pack all local handles into a contiguous host buffer.
    std::unique_ptr<uint8_t[]> pack_buf(new uint8_t[per_rank_size]);
    for (int i = 0; i < num_handles; i++) {
        memcpy(pack_buf.get() + i * MUSA_IPC_HANDLE_SIZE,
               local_handles[i], MUSA_IPC_HANDLE_SIZE);
    }

    (void)comm;
    (void)stream;

    char cwd[4096] = {};
    if (getcwd(cwd, sizeof(cwd)) == nullptr) {
        snprintf(cwd, sizeof(cwd), "unknown");
    }
    std::string rendezvous_key = std::string(cwd) + ":" + std::to_string(nRanks) +
        ":" + std::to_string(node_id) + ":" + std::to_string(static_cast<long long>(getppid()));
    const auto key_hash = std::hash<std::string>{}(rendezvous_key);
    std::string shm_path = "/dev/shm/mccl_ep_ipc_" +
        std::to_string(static_cast<unsigned long long>(getuid())) + "_" +
        std::to_string(static_cast<unsigned long long>(key_hash));

    int fd = -1;
    if (rank_in_node == 0) {
        fd = open(shm_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        if (fd < 0) {
            perror("open IPC rendezvous");
            abort();
        }
        if (ftruncate(fd, static_cast<off_t>(file_size)) != 0) {
            perror("ftruncate IPC rendezvous");
            abort();
        }
    } else {
        for (int retry = 0; retry < 10000; ++retry) {
            fd = open(shm_path.c_str(), O_RDWR, 0600);
            if (fd >= 0) break;
            usleep(1000);
        }
        if (fd < 0) {
            perror("open IPC rendezvous");
            abort();
        }
    }

    const off_t data_offset = static_cast<off_t>(ready_size + static_cast<size_t>(rank_in_node) * per_rank_size);
    if (pwrite(fd, pack_buf.get(), per_rank_size, data_offset) != static_cast<ssize_t>(per_rank_size)) {
        perror("pwrite IPC handles");
        abort();
    }
    const uint64_t ready_magic = 0x4d43434c45504943ull; // "MCCLEPIC"
    if (pwrite(fd, &ready_magic, sizeof(ready_magic),
               static_cast<off_t>(static_cast<size_t>(rank_in_node) * sizeof(uint64_t))) !=
        static_cast<ssize_t>(sizeof(ready_magic))) {
        perror("pwrite IPC ready");
        abort();
    }

    std::unique_ptr<uint8_t[]> host_buf(new uint8_t[total_size]);
    std::unique_ptr<uint64_t[]> ready_buf(new uint64_t[nRanks]);
    bool all_ready = false;
    for (int retry = 0; retry < 10000 && !all_ready; ++retry) {
        if (pread(fd, ready_buf.get(), ready_size, 0) != static_cast<ssize_t>(ready_size)) {
            perror("pread IPC ready");
            abort();
        }
        all_ready = true;
        for (int i = 0; i < gpus_per_node; ++i) {
            all_ready &= (ready_buf[i] == ready_magic);
        }
        if (!all_ready) usleep(1000);
    }
    if (!all_ready) {
        fprintf(stderr, "Timed out waiting for IPC handle rendezvous at %s\n", shm_path.c_str());
        abort();
    }
    if (pread(fd, host_buf.get(), total_size, static_cast<off_t>(ready_size)) !=
        static_cast<ssize_t>(total_size)) {
        perror("pread IPC handles");
        abort();
    }
    close(fd);
    if (rank_in_node == 0) unlink(shm_path.c_str());

    // Deinterleave node-local handles into the global-rank slots that callers already use.
    for (int i = 0; i < num_handles; i++) {
        uint8_t* out = static_cast<uint8_t*>(all_handles[i]);
        for (int local = 0; local < gpus_per_node; local++) {
            int global = node_id * gpus_per_node + local;
            memcpy(out + global * MUSA_IPC_HANDLE_SIZE,
                   host_buf.get() + local * per_rank_size + i * MUSA_IPC_HANDLE_SIZE,
                   MUSA_IPC_HANDLE_SIZE);
        }
    }
}

// HT Intranode Initialization (adapted for public MCCL APIs)
static mcclResult_t init_hybridep_intranode(mcclEpGroup_t ep_group,
                                    const mcclEpGroupConfig_t* in_config,
                                    musaStream_t stream)
{
    mcclComm_t comm = ep_group->comm;
    int nRanks = ep_group->nRanks;
    int rank = ep_group->rank;
    // Node semantics: IPC, buffer sizing, and indexing use per-node device ordinals.
    // Note: for MNNVL this only covers same-node peers; cross-node MNNVL HT is not supported.
    int gpus_per_node  = ep_group->gpus_per_node;
    int rank_in_node   = ep_group->rank_in_node;
    int node_id        = ep_group->node_id;
    int hidden = ep_group->hidden;
    int num_local_experts = ep_group->num_local_experts;
    int max_recv_tokens = ep_group->max_recv_tokens;

    ep_group->ht_buffers.initialized = false;

    // Enable P2P access between GPUs on the same physical node.
    // musaDeviceCanAccessPeer/musaDeviceEnablePeerAccess operate on per-node device ordinals
    // (rank_in_node, gpus_per_node) — these are node concepts, not LSA concepts.
    // Cross-node MNNVL P2P is handled by the NVLink fabric through IPC handles; it does not
    // need musaDeviceEnablePeerAccess and cannot be probed with musaDeviceCanAccessPeer since
    // remote node device ordinals are not valid on the local node.
    // TODO: replace this loop with a MCCL API that queries P2P capability (e.g. mcclCommQueryProperties).
    for (int i = 0; i < gpus_per_node; i++) {
        if (i == rank_in_node) continue;
        int can_p2p = 0;
        MUSA_CHECK(musaDeviceCanAccessPeer(&can_p2p, rank_in_node, i));
        if (can_p2p) {
            musaError_t err = musaDeviceEnablePeerAccess(i, 0);
            if (err == musaErrorPeerAccessAlreadyEnabled) {
                (void)musaGetLastError();
            } else if (err != musaSuccess) {
                fprintf(stderr, "HT: Failed to enable P2P from GPU %d to GPU %d\n", rank_in_node, i);
            }
        }
    }
    MUSA_CHECK(musaDeviceSynchronize());

    // =========================================================================
    // Phase 1: Allocate all buffers upfront (before batch IPC exchange)
    // =========================================================================

    // Consolidated IPC mega-buffer: single musaMalloc for all 4 IPC-shared buffers.
    // Expert-prob buffers sized by gpus_per_node (node semantics).
    auto align_ipc = [](size_t s) -> size_t { return (s + 255) & ~size_t(255); };

    size_t expert_output_token_sz = static_cast<size_t>(max_recv_tokens) * hidden * sizeof(uint16_t);
    size_t expert_output_prob_sz = static_cast<size_t>(max_recv_tokens) * num_local_experts * gpus_per_node * sizeof(float);
    size_t expert_input_token_sz = static_cast<size_t>(max_recv_tokens) * hidden * sizeof(uint16_t);
    size_t expert_input_prob_sz = static_cast<size_t>(max_recv_tokens) * num_local_experts * gpus_per_node * sizeof(float);

    size_t dispatch_token_aligned = align_ipc(expert_output_token_sz);
    size_t dispatch_prob_aligned  = align_ipc(expert_output_prob_sz);
    size_t combine_token_aligned  = align_ipc(expert_input_token_sz);
    size_t combine_prob_aligned   = align_ipc(expert_input_prob_sz);

    size_t mega_sz = dispatch_token_aligned + dispatch_prob_aligned
                   + combine_token_aligned + combine_prob_aligned;
    MUSA_CHECK(musaMalloc(&ep_group->ht_buffers.ipc_mega_buffer, mega_sz));
    ep_group->ht_buffers.ipc_mega_buffer_size = mega_sz;

    uint8_t* mega_base = static_cast<uint8_t*>(ep_group->ht_buffers.ipc_mega_buffer);
    ep_group->ht_buffers.ipc_dispatch_token_offset = 0;
    ep_group->ht_buffers.expert_output_token = mega_base;

    ep_group->ht_buffers.ipc_dispatch_prob_offset = dispatch_token_aligned;
    ep_group->ht_buffers.expert_output_prob = reinterpret_cast<float*>(mega_base + dispatch_token_aligned);

    ep_group->ht_buffers.ipc_combine_token_offset = dispatch_token_aligned + dispatch_prob_aligned;
    ep_group->ht_buffers.expert_input_token = reinterpret_cast<uint16_t*>(
        mega_base + dispatch_token_aligned + dispatch_prob_aligned);

    ep_group->ht_buffers.ipc_combine_prob_offset = dispatch_token_aligned + dispatch_prob_aligned + combine_token_aligned;
    ep_group->ht_buffers.expert_input_prob = reinterpret_cast<float*>(
        mega_base + dispatch_token_aligned + dispatch_prob_aligned + combine_token_aligned);

    // Host pointer arrays indexed by per-node position (one entry per node peer).
    size_t host_block_sz = sizeof(void*) * gpus_per_node
                         + sizeof(float*) * gpus_per_node
                         + sizeof(uint16_t*) * gpus_per_node
                         + sizeof(float*) * gpus_per_node;
    MUSA_CHECK(musaHostAlloc(&ep_group->ht_buffers.host_ptr_block, host_block_sz, musaHostAllocMapped));

    uint8_t* hptr = static_cast<uint8_t*>(ep_group->ht_buffers.host_ptr_block);
    ep_group->ht_buffers.dispatch_expert_output_token_buffer_ptrs = reinterpret_cast<void**>(hptr);
    hptr += sizeof(void*) * gpus_per_node;
    ep_group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs = reinterpret_cast<float**>(hptr);
    hptr += sizeof(float*) * gpus_per_node;
    ep_group->ht_buffers.combine_expert_input_token_buffer_ptrs = reinterpret_cast<uint16_t**>(hptr);
    hptr += sizeof(uint16_t*) * gpus_per_node;
    ep_group->ht_buffers.combine_expert_input_prob_buffer_ptrs = reinterpret_cast<float**>(hptr);

    // Merged completion flags: rank_in_node 0 is the primary within the node.
    if (rank_in_node == 0) {
        uint32_t* completion_flags_base;
        MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&completion_flags_base), 2 * sizeof(uint32_t)));
        MUSA_CHECK(musaMemsetAsync(completion_flags_base, 0, 2 * sizeof(uint32_t), stream));
        ep_group->ht_buffers.intra_node_write_completion_flags = completion_flags_base;
        ep_group->ht_buffers.combine_intra_node_write_completion_flags = completion_flags_base + 1;
    }

    // Dispatch grid barrier counter (local to each rank, NOT IPC-shared)
    {
        uint32_t* grid_barrier_base;
        MUSA_CHECK(ep_group->alloc_fn(
            reinterpret_cast<void**>(&grid_barrier_base), sizeof(uint32_t), ep_group->alloc_context));
        MUSA_CHECK(musaMemsetAsync(grid_barrier_base, 0, sizeof(uint32_t), stream));
        ep_group->ht_buffers.dispatch_grid_barrier_counter = grid_barrier_base;
    }

    // =========================================================================
    // Phase 2: Get IPC handles and batch-allgather in a single MCCL collective
    // Consolidated: [0] = mega buffer (token+prob+combine), [1] = completion flags
    // =========================================================================
    constexpr int NUM_IPC_HANDLES = 2;
    musaIpcMemHandle_t local_handles[NUM_IPC_HANDLES];
    memset(local_handles, 0, sizeof(local_handles));

    MUSA_CHECK(musaIpcGetMemHandle(&local_handles[0], ep_group->ht_buffers.ipc_mega_buffer));
    if (rank_in_node == 0) {
        MUSA_CHECK(musaIpcGetMemHandle(&local_handles[1], ep_group->ht_buffers.intra_node_write_completion_flags));
    }

    std::unique_ptr<uint8_t[]> all_handles_buf[NUM_IPC_HANDLES];
    for (int i = 0; i < NUM_IPC_HANDLES; i++) {
        all_handles_buf[i].reset(new uint8_t[MUSA_IPC_HANDLE_SIZE * nRanks]);
    }

    const void* local_handle_ptrs[NUM_IPC_HANDLES];
    void* all_handle_ptrs[NUM_IPC_HANDLES];
    for (int i = 0; i < NUM_IPC_HANDLES; i++) {
        local_handle_ptrs[i] = &local_handles[i];
        all_handle_ptrs[i] = all_handles_buf[i].get();
    }

    batchAllGatherIpcHandles(local_handle_ptrs, all_handle_ptrs, NUM_IPC_HANDLES,
                             rank, nRanks, node_id, gpus_per_node, rank_in_node, comm, stream);

    // =========================================================================
    // Phase 3: Open IPC handles for same-node peers (node semantics).
    // Indexed by rank_in_node; node_id identifies which physical node this rank belongs to.
    // =========================================================================

    // Track opened IPC base pointers for cleanup (one per node peer)
    MUSA_CHECK(musaHostAlloc(&ep_group->ht_buffers.peer_ipc_base_ptrs,
        sizeof(void*) * gpus_per_node, musaHostAllocMapped));
    memset(ep_group->ht_buffers.peer_ipc_base_ptrs, 0, sizeof(void*) * gpus_per_node);

    // Open 1 mega-buffer IPC handle per node peer, derive 4 pointers via offsets
    for (int i = 0; i < gpus_per_node; i++) {
        if (i == rank_in_node) {
            ep_group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[i] =
                ep_group->ht_buffers.expert_output_token;
            ep_group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs[i] =
                ep_group->ht_buffers.expert_output_prob;
            ep_group->ht_buffers.combine_expert_input_token_buffer_ptrs[i] =
                ep_group->ht_buffers.expert_input_token;
            ep_group->ht_buffers.combine_expert_input_prob_buffer_ptrs[i] =
                ep_group->ht_buffers.expert_input_prob;
        } else {
            int peer_global = node_id * gpus_per_node + i;
            musaIpcMemHandle_t peer_handle;
            memcpy(&peer_handle, all_handles_buf[0].get() + peer_global * MUSA_IPC_HANDLE_SIZE,
                   MUSA_IPC_HANDLE_SIZE);
            void* peer_base;
            MUSA_CHECK(musaIpcOpenMemHandle(&peer_base, peer_handle, musaIpcMemLazyEnablePeerAccess));
            ep_group->ht_buffers.peer_ipc_base_ptrs[i] = peer_base;

            uint8_t* pb = static_cast<uint8_t*>(peer_base);
            ep_group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[i] =
                pb + ep_group->ht_buffers.ipc_dispatch_token_offset;
            ep_group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs[i] =
                reinterpret_cast<float*>(pb + ep_group->ht_buffers.ipc_dispatch_prob_offset);
            ep_group->ht_buffers.combine_expert_input_token_buffer_ptrs[i] =
                reinterpret_cast<uint16_t*>(pb + ep_group->ht_buffers.ipc_combine_token_offset);
            ep_group->ht_buffers.combine_expert_input_prob_buffer_ptrs[i] =
                reinterpret_cast<float*>(pb + ep_group->ht_buffers.ipc_combine_prob_offset);
        }
    }

    // Merged completion flags: non-rank_in_node-0 ranks IPC-map from node-local rank 0.
    if (rank_in_node != 0) {
        int node_rank0_global = node_id * gpus_per_node;
        musaIpcMemHandle_t rank0_handle;
        memcpy(&rank0_handle, all_handles_buf[1].get() + node_rank0_global * MUSA_IPC_HANDLE_SIZE, MUSA_IPC_HANDLE_SIZE);
        void* ptr;
        MUSA_CHECK(musaIpcOpenMemHandle(&ptr, rank0_handle, musaIpcMemLazyEnablePeerAccess));
        ep_group->ht_buffers.intra_node_write_completion_flags = static_cast<uint32_t*>(ptr);
        ep_group->ht_buffers.combine_intra_node_write_completion_flags = static_cast<uint32_t*>(ptr) + 1;
    }

    ep_group->ht_buffers.initialized = true;
    MUSA_CHECK(musaDeviceSynchronize());

    return mcclSuccess;
}

// HT Intranode Cleanup
static mcclResult_t destroy_hybridep_intranode(mcclEpGroup_t ep_group) {
    if (!ep_group->ht_buffers.initialized) return mcclSuccess;

    // Node semantics: IPC cleanup mirrors Phase 3 — indexed by per-node position.
    int rank_in_node  = ep_group->rank_in_node;
    int gpus_per_node = ep_group->gpus_per_node;

    // Close IPC handles: 1 mega-buffer handle per node peer + 1 completion flag handle
    for (int i = 0; i < gpus_per_node; i++) {
        if (i != rank_in_node && ep_group->ht_buffers.peer_ipc_base_ptrs &&
            ep_group->ht_buffers.peer_ipc_base_ptrs[i]) {
            musaIpcCloseMemHandle(ep_group->ht_buffers.peer_ipc_base_ptrs[i]);
        }
    }

    // Close completion flag IPC handle (non-rank_in_node-0)
    if (rank_in_node != 0) {
        if (ep_group->ht_buffers.intra_node_write_completion_flags) {
            musaIpcCloseMemHandle(ep_group->ht_buffers.intra_node_write_completion_flags);
        }
    }

    // Free consolidated IPC mega-buffer (replaces 4 individual musaFree calls)
    if (ep_group->ht_buffers.ipc_mega_buffer) {
        musaFree(ep_group->ht_buffers.ipc_mega_buffer);
        ep_group->ht_buffers.ipc_mega_buffer = nullptr;
        ep_group->ht_buffers.expert_output_token = nullptr;
        ep_group->ht_buffers.expert_output_prob = nullptr;
        ep_group->ht_buffers.expert_input_token = nullptr;
        ep_group->ht_buffers.expert_input_prob = nullptr;
    }
    if (ep_group->ht_buffers.expert_output_scaling_factor) {
        ep_group->free_fn(ep_group->ht_buffers.expert_output_scaling_factor, ep_group->alloc_context);
        ep_group->ht_buffers.expert_output_scaling_factor = nullptr;
    }
    // Free dispatch grid barrier counter
    if (ep_group->ht_buffers.dispatch_grid_barrier_counter) {
        ep_group->free_fn(ep_group->ht_buffers.dispatch_grid_barrier_counter, ep_group->alloc_context);
    }

    // Free merged completion flags (rank_in_node 0 only; base pointer covers both dispatch and combine)
    if (rank_in_node == 0) {
        if (ep_group->ht_buffers.intra_node_write_completion_flags) {
            musaFree(ep_group->ht_buffers.intra_node_write_completion_flags);
        }
    }

    // Free consolidated host pointer block and peer IPC tracking array
    if (ep_group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs) {
        musaFreeHost(ep_group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs);
    }
    if (ep_group->ht_buffers.host_ptr_block) {
        musaFreeHost(ep_group->ht_buffers.host_ptr_block);
        ep_group->ht_buffers.host_ptr_block = nullptr;
    }
    if (ep_group->ht_buffers.peer_ipc_base_ptrs) {
        musaFreeHost(ep_group->ht_buffers.peer_ipc_base_ptrs);
        ep_group->ht_buffers.peer_ipc_base_ptrs = nullptr;
    }

    ep_group->ht_buffers.initialized = false;
    return mcclSuccess;
}

// MCCLCHECK macro for public API error checking
// Undef any existing definition from internal MCCL headers to avoid using mcclDebugLog
#ifdef MCCLCHECK
#undef MCCLCHECK
#endif
#define MCCLCHECK(cmd) do {                                 \
    mcclResult_t res = cmd;                                 \
    if (res != mcclSuccess) {                               \
        fprintf(stderr, "MCCL error %s:%d '%s'\n",          \
                __FILE__, __LINE__, mcclGetErrorString(res));\
        return res;                                          \
    }                                                        \
} while(0)

// MUSACHECK_RET macro for MUSA calls in functions returning mcclResult_t
#ifndef MUSACHECK_RET
#define MUSACHECK_RET(cmd) do {                             \
    musaError_t err = cmd;                                  \
    if (err != musaSuccess) {                               \
        fprintf(stderr, "MUSA error %s:%d '%s'\n",          \
                __FILE__, __LINE__, musaGetErrorString(err));\
        return mcclInternalError;                            \
    }                                                        \
} while(0)
#endif

// Constants for GIN configuration
[[maybe_unused]] static constexpr int HYBRIDEP_GIN_MAX_CONTEXTS = 32;
[[maybe_unused]] static constexpr int HYBRIDEP_GIN_CTXS_PER_COMM = 4;
static constexpr int MAX_BARRIER_SESSIONS = 32;

static mcclResult_t init_hybridep_internode(mcclEpGroup_t ep_group,
    const mcclEpGroupConfig_t* in_config,
    musaStream_t stream)
{
    // Initialize using public MCCL APIs
    if (!in_config || !ep_group) {
        fprintf(stderr, "init_hybridep_internode: null config or ep_group\n");
        return mcclInvalidArgument;
    }

    int nNodes = ep_group->nNodes;
    // HT internode always uses physical node semantics: RDMA groups = nNodes, IPC = gpus_per_node.
    // MNNVL (multiple nodes with NVLink fabric) is treated like regular multi-node RDMA for HT.
    int gpus_per_node    = ep_group->gpus_per_node;
    int n_ranks_per_node = gpus_per_node;
    ep_group->ht_buffers.internode_initialized = false;

    if (nNodes <= 1) {
        // Single physical node — no internode RDMA needed
        return mcclSuccess;
    }

    // =========================================================================
    // Phase 1: All local allocations (no collectives)
    // mcclMemAlloc + buffer partitioning moved here from after mcclDevCommCreate
    // to remove them from the collective critical path.
    // =========================================================================

    constexpr size_t GIN_ALIGNMENT = 4096;
    auto align_size = [](size_t sz, size_t alignment) {
        return (sz + alignment - 1) & ~(alignment - 1);
    };

    // These buffers are accessed with stride MAX_SUPPORTED_TOKENS_PER_RANK (compile-time constant
    // used as rdma_remote_node_id * MAX_SUPPORTED_TOKENS_PER_RANK + token_offset in the kernel).
    // They must be sized for that stride regardless of the runtime max_dispatch_tokens_per_rank.
    size_t rdma_intra_node_red_token_sz = align_size(static_cast<size_t>(MAX_SUPPORTED_TOKENS_PER_RANK * (nNodes - 1)) * ep_group->hidden * sizeof(uint16_t), GIN_ALIGNMENT);
    size_t combine_rdma_inter_node_group_token_sz = rdma_intra_node_red_token_sz;
    size_t rdma_intra_node_red_prob_sz = align_size(static_cast<size_t>(MAX_SUPPORTED_TOKENS_PER_RANK * (nNodes - 1)) * (ep_group->num_local_experts * n_ranks_per_node) * sizeof(float), GIN_ALIGNMENT);
    size_t combine_rdma_inter_node_group_prob_sz = rdma_intra_node_red_prob_sz;
    size_t flags_sz = align_size(static_cast<size_t>(nNodes) * sizeof(uint64_t), GIN_ALIGNMENT);
    size_t token_staging_sz = align_size(static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank) * ep_group->hidden * sizeof(uint16_t), GIN_ALIGNMENT);
    size_t dense_prob_sz = align_size(static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank) * ep_group->config.num_experts * sizeof(float), GIN_ALIGNMENT);
    size_t scaling_factor_staging_sz = align_size(static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank) * sizeof(float), GIN_ALIGNMENT);

    size_t bytes_per_token_entry = ep_group->hidden * sizeof(uint16_t);
    size_t bytes_per_prob_entry = (ep_group->num_local_experts * n_ranks_per_node) * sizeof(float);
    size_t bytes_per_sf_entry = (ep_group->hidden / 128) * sizeof(float);
    size_t bytes_per_entry = bytes_per_token_entry + bytes_per_prob_entry + bytes_per_sf_entry;
    size_t rdma_send_staging_sz = align_size(static_cast<size_t>(nNodes - 1) * ep_group->config.max_dispatch_tokens_per_rank * bytes_per_entry, GIN_ALIGNMENT);
    size_t rdma_recv_packed_sz = align_size(static_cast<size_t>(nNodes - 1) * ep_group->config.max_dispatch_tokens_per_rank * bytes_per_entry, GIN_ALIGNMENT);

    size_t total_gin_buffer_size = 0;
    total_gin_buffer_size += rdma_intra_node_red_token_sz;
    total_gin_buffer_size += combine_rdma_inter_node_group_token_sz;
    total_gin_buffer_size += rdma_intra_node_red_prob_sz;
    total_gin_buffer_size += combine_rdma_inter_node_group_prob_sz;
    total_gin_buffer_size += flags_sz * 2;
    total_gin_buffer_size += token_staging_sz;
    total_gin_buffer_size += dense_prob_sz;
    total_gin_buffer_size += scaling_factor_staging_sz;
    total_gin_buffer_size += rdma_send_staging_sz;
    total_gin_buffer_size += rdma_recv_packed_sz;

    MCCLCHECK(mcclMemAlloc(&ep_group->gin_config.gin_base_ptr, total_gin_buffer_size));

    // Partition the buffer into individual regions
    uint8_t* ptr = reinterpret_cast<uint8_t*>(ep_group->gin_config.gin_base_ptr);
    size_t offset = 0;

    ep_group->ht_buffers.rdma_intra_node_red_token = reinterpret_cast<uint16_t*>(ptr + offset);
    offset += rdma_intra_node_red_token_sz;

    ep_group->ht_buffers.combine_rdma_inter_node_group_token = reinterpret_cast<uint16_t*>(ptr + offset);
    offset += combine_rdma_inter_node_group_token_sz;

    ep_group->ht_buffers.rdma_intra_node_red_prob = reinterpret_cast<float*>(ptr + offset);
    offset += rdma_intra_node_red_prob_sz;

    ep_group->ht_buffers.combine_rdma_inter_node_group_prob = reinterpret_cast<float*>(ptr + offset);
    offset += combine_rdma_inter_node_group_prob_sz;

    ep_group->ht_buffers.rdma_inter_node_group_flags = reinterpret_cast<uint64_t*>(ptr + offset);
    MUSACHECK_RET(musaMemset(ep_group->ht_buffers.rdma_inter_node_group_flags, 0, flags_sz));
    offset += flags_sz;

    ep_group->ht_buffers.combine_rdma_inter_node_group_flags = reinterpret_cast<uint64_t*>(ptr + offset);
    MUSACHECK_RET(musaMemset(ep_group->ht_buffers.combine_rdma_inter_node_group_flags, 0, flags_sz));
    offset += flags_sz;

    ep_group->ht_buffers.token_staging_buffer = reinterpret_cast<void*>(ptr + offset);
    offset += token_staging_sz;

    ep_group->ht_buffers.dense_prob_buffer = reinterpret_cast<float*>(ptr + offset);
    offset += dense_prob_sz;

    ep_group->ht_buffers.scaling_factor_staging_buffer = reinterpret_cast<float*>(ptr + offset);
    offset += scaling_factor_staging_sz;

    offset += rdma_send_staging_sz;

    // Calculate offsets for kernel mr_info
    size_t cur_offset = 0;
    ep_group->gin_config.rdma_intra_node_red_token_offset = cur_offset;
    cur_offset += rdma_intra_node_red_token_sz;

    ep_group->gin_config.combine_rdma_inter_node_group_token_offset = cur_offset;
    cur_offset += combine_rdma_inter_node_group_token_sz;

    ep_group->gin_config.rdma_intra_node_red_prob_offset = cur_offset;
    cur_offset += rdma_intra_node_red_prob_sz;

    ep_group->gin_config.combine_rdma_inter_node_group_prob_offset = cur_offset;
    cur_offset += combine_rdma_inter_node_group_prob_sz;

    cur_offset += flags_sz * 2;

    ep_group->gin_config.token_staging_offset = cur_offset;
    cur_offset += token_staging_sz;

    ep_group->gin_config.dense_prob_offset = cur_offset;
    cur_offset += dense_prob_sz;

    ep_group->gin_config.scaling_factor_staging_offset = cur_offset;
    cur_offset += scaling_factor_staging_sz;

    ep_group->gin_config.rdma_send_staging_offset = cur_offset;
    cur_offset += rdma_send_staging_sz;

    ep_group->gin_config.rdma_inter_node_group_packed_offset = cur_offset;
    cur_offset += rdma_recv_packed_sz;

    // Use the full communicator for GIN. On this MCCL build, communicators created
    // with mcclCommSplit do not expose GIN even though the original comm does.
    ep_group->gin_config.split_comm = ep_group->comm;

    int qps_per_rank = ep_group->config.num_qp_per_rank;
    int min_required_ctx = HYBRIDEP_DISPATCH_NUM_OF_BLOCKS * HYBRIDEP_DISPATCH_N2N_WARPS;
    if (qps_per_rank == 0) qps_per_rank = min_required_ctx;
    if (qps_per_rank < min_required_ctx) {
        fprintf(stderr, "[HT GIN] Error: num_qp_per_rank(%d) must be >= %d for dedicated N2N warp contexts\n",
                qps_per_rank, min_required_ctx);
        return mcclInvalidUsage;
    }
    ep_group->gin_config.qps_per_rank = qps_per_rank;
    ep_group->gin_config.num_comms = 1;
    ep_group->gin_config.num_ctx_per_comm = qps_per_rank;

    int max_chunks_per_rank = (MAX_SUPPORTED_TOKENS_PER_RANK + HT_OF_NUM_TOKENS_PER_CHUNK - 1) / HT_OF_NUM_TOKENS_PER_CHUNK;
    int dispatch_signals = n_ranks_per_node * nNodes * max_chunks_per_rank;
    int combine_signals = n_ranks_per_node * nNodes * max_chunks_per_rank;
    int streaming_tail_signals = nNodes * nNodes * n_ranks_per_node * max_chunks_per_rank;
    int streaming_head_signals = nNodes * nNodes * n_ranks_per_node;
    ep_group->gin_config.num_total_signals = dispatch_signals + combine_signals +
                                               streaming_tail_signals + streaming_head_signals + MAX_BARRIER_SESSIONS;
    ep_group->gin_config.signals_base = 0;
    ep_group->gin_config.combine_signal_offset = dispatch_signals;
    ep_group->gin_config.signals_tail_base = dispatch_signals + combine_signals;

    // =========================================================================
    // Phase 3: split_comm setup (DevCommCreate + WindowRegister)
    // =========================================================================
    ep_group->gin_config.num_dcomms = 1;
    ep_group->gin_config.dcomms = new mcclDevComm_t[1];

    {
        mcclDevCommRequirements reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
        reqs.ginForceEnable = true;
        reqs.ginSignalCount = ep_group->gin_config.num_total_signals;
        reqs.ginContextCount = ep_group->gin_config.num_ctx_per_comm;
        MCCLCHECK(mcclDevCommCreate(ep_group->gin_config.split_comm, &reqs, &ep_group->gin_config.dcomms[0]));
    }

    MUSACHECK_RET(musaMalloc(reinterpret_cast<void**>(&ep_group->gin_config.d_dcomms),
                          sizeof(mcclDevComm_t) * ep_group->gin_config.num_dcomms));
    MUSACHECK_RET(musaMemcpy(ep_group->gin_config.d_dcomms, ep_group->gin_config.dcomms,
                          sizeof(mcclDevComm_t) * ep_group->gin_config.num_dcomms, musaMemcpyHostToDevice));

    // WindowRegister: depends on split_comm (Phase 2) and gin_base_ptr (Phase 1)
    MCCLCHECK(mcclCommWindowRegister(ep_group->gin_config.split_comm,
        ep_group->gin_config.gin_base_ptr,
        total_gin_buffer_size,
        &ep_group->gin_config.mccl_window, 0));
    (void)musaGetLastError();

    ep_group->ht_buffers.internode_initialized = true;
    return mcclSuccess;
}

static mcclResult_t destroy_hybridep_internode(mcclEpGroup_t ep_group){
    if (!ep_group->ht_buffers.internode_initialized) return mcclSuccess;

    // =========================================================================
    // Cleanup using public MCCL APIs
    // =========================================================================

    // Destroy device communicator (created on split_comm)
    if (ep_group->gin_config.dcomms != nullptr) {
        if (ep_group->gin_config.split_comm) {
            mcclResult_t res = mcclDevCommDestroy(ep_group->gin_config.split_comm, &ep_group->gin_config.dcomms[0]);
            if (res != mcclSuccess) {
                fprintf(stderr, "[HT GIN] Warning: Failed to destroy device comm: %s\n",
                        mcclGetErrorString(res));
            }
        }
        delete[] ep_group->gin_config.dcomms;
        ep_group->gin_config.dcomms = nullptr;
    }
    // Free device memory for dcomms
    if (ep_group->gin_config.d_dcomms != nullptr) {
        musaFree(ep_group->gin_config.d_dcomms);
        ep_group->gin_config.d_dcomms = nullptr;
    }

    // Deregister the single window on split_comm
    if (ep_group->gin_config.gin_base_ptr != nullptr) {
        mcclCommWindowDeregister(ep_group->gin_config.split_comm, ep_group->gin_config.mccl_window);
        ep_group->gin_config.mccl_window = {};
    }

    // Free the single GIN buffer (contains all RDMA regions)
    if (ep_group->gin_config.gin_base_ptr != nullptr) {
        mcclResult_t res = mcclMemFree(ep_group->gin_config.gin_base_ptr);
        if (res != mcclSuccess) {
            fprintf(stderr, "[HT GIN] Warning: Failed to free GIN memory: %s\n",
                    mcclGetErrorString(res));
        }
        ep_group->gin_config.gin_base_ptr = nullptr;

        // Clear buffer pointers (they pointed into gin_base_ptr)
        ep_group->ht_buffers.rdma_intra_node_red_token = nullptr;
        ep_group->ht_buffers.combine_rdma_inter_node_group_token = nullptr;
        ep_group->ht_buffers.rdma_intra_node_red_prob = nullptr;
        ep_group->ht_buffers.combine_rdma_inter_node_group_prob = nullptr;
        ep_group->ht_buffers.rdma_inter_node_group_flags = nullptr;
        ep_group->ht_buffers.combine_rdma_inter_node_group_flags = nullptr;
        ep_group->ht_buffers.token_staging_buffer = nullptr;
        ep_group->ht_buffers.dense_prob_buffer = nullptr;
        ep_group->ht_buffers.scaling_factor_staging_buffer = nullptr;
    }

    // Finalize and destroy the split communicator
    if (ep_group->gin_config.split_comm != nullptr && ep_group->gin_config.split_comm != ep_group->comm) {
        mcclCommFinalize(ep_group->gin_config.split_comm);
        mcclCommDestroy(ep_group->gin_config.split_comm);
        ep_group->gin_config.split_comm = nullptr;
    }
    ep_group->gin_config.num_comms = 0;

    ep_group->ht_buffers.internode_initialized = false;
    return mcclSuccess;
}

mcclResult_t mcclEpCreateGroup(
    mcclEpGroup_t* out_ep_group,
    mcclComm_t comm,
    const mcclEpGroupConfig_t* in_config
) {
    // Parameter validation
    assert(out_ep_group != nullptr);
    assert(in_config != nullptr);
    musaStream_t stream = nullptr;
    int nRanks;
    assert(comm != nullptr && mcclCommCount(comm, &nRanks) == mcclSuccess && nRanks > 0);
    mcclEpGroupConfig_t config_storage = *in_config;
    if (config_storage.num_experts == 0 && config_storage.num_experts_per_rank != 0) {
        config_storage.num_experts = config_storage.num_experts_per_rank * static_cast<unsigned int>(nRanks);
    }
    if (config_storage.num_experts_per_rank == 0 && config_storage.num_experts != 0) {
        config_storage.num_experts_per_rank = config_storage.num_experts / static_cast<unsigned int>(nRanks);
    }
    if (config_storage.max_recv_tokens_per_rank == MCCL_EP_AUTO) {
        config_storage.max_recv_tokens_per_rank =
            config_storage.max_dispatch_tokens_per_rank * static_cast<unsigned int>(nRanks);
    }
    if (config_storage.num_ranks_per_node == MCCL_EP_AUTO) {
        config_storage.num_ranks_per_node = static_cast<unsigned int>(mcclTeamLsa(comm).nRanks);
    }
    if (config_storage.num_nodes == MCCL_EP_AUTO && config_storage.num_ranks_per_node != 0) {
        config_storage.num_nodes =
            static_cast<unsigned int>((nRanks + config_storage.num_ranks_per_node - 1) /
                                      config_storage.num_ranks_per_node);
    }
    in_config = &config_storage;
    assert(in_config->version == 1 && "mcclEpCreateGroup: invalid config version (expected 1)");
    assert((in_config->algorithm == MCCL_EP_ALGO_LOW_LATENCY ||
            in_config->algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT) &&
           "mcclEpCreateGroup: invalid algorithm, supported: low_latency, high_throughput");

    bool low_latency_mode = (in_config->algorithm == MCCL_EP_ALGO_LOW_LATENCY);
    bool hybridep_mode = (in_config->algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT);
    assert(in_config->num_experts > 0 && "mcclEpCreateGroup: num_experts must be greater than 0");
    assert(in_config->max_token_bytes > 0 && "mcclEpCreateGroup: max_token_bytes must be greater than 0");
    assert(!(in_config->algorithm == MCCL_EP_ALGO_LOW_LATENCY && in_config->max_dispatch_tokens_per_rank == 0) &&
            "mcclEpCreateGroup: max_dispatch_tokens_per_rank must be greater than 0 for low latency mode");
    assert(!(in_config->algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT && in_config->max_dispatch_tokens_per_rank == 0) &&
             "mcclEpCreateGroup: max_dispatch_tokens_per_rank must be set for HT backend");
    assert(!(in_config->algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT &&
             in_config->max_dispatch_tokens_per_rank > MAX_SUPPORTED_TOKENS_PER_RANK) &&
             "mcclEpCreateGroup: HT max_dispatch_tokens_per_rank exceeds build-time MAX_SUPPORTED_TOKENS_PER_RANK");
    // Query LSA team size: number of ranks reachable via NVLink/LSA from this rank.
    mcclTeam lsa_team = mcclTeamLsa(comm);
    const int lsa_team_size = lsa_team.nRanks;

    if (hybridep_mode) {
        assert((nRanks % lsa_team_size) == 0 &&
               "mcclEpCreateGroup: HT requires nRanks divisible by lsa_team_size");
    }

    // Allocate EP group structure
    void* raw_memory = malloc(sizeof(mcclEpGroup));
    assert(raw_memory != nullptr && "Failed to malloc for mcclEpGroup");
    *out_ep_group = new (raw_memory) mcclEpGroup();
    mcclEpGroup_t ep_group = *out_ep_group;

    // Store configuration
    ep_group->comm = comm;
    ep_group->config = *in_config;
    ep_group->alloc_fn = in_config->alloc.alloc_fn ? in_config->alloc.alloc_fn : default_ep_alloc;
    ep_group->free_fn = in_config->alloc.free_fn ? in_config->alloc.free_fn : default_ep_free;
    ep_group->alloc_context = in_config->alloc.context;

    MCCL_CHECK_RESULT(mcclCommCount(comm, &ep_group->nRanks));
    MCCL_CHECK_RESULT(mcclCommUserRank(comm, &ep_group->rank));
    MCCL_CHECK_RESULT(mcclCommMuDevice(comm, &ep_group->musa_device_id));
    MUSA_CHECK(musaSetDevice(ep_group->musa_device_id));

    mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
    MCCL_CHECK_RESULT(mcclCommQueryProperties(ep_group->comm, &props));
    if (!props.deviceApiSupport) {
        fprintf(stderr, "Error: MCCL EP requires MCCL Device API support, but Device API is not supported\n");
        return mcclInvalidUsage;
    }

    int physical_nNodes = std::max(1, props.nLsaTeams);
    int physical_gpus_per_node = ep_group->nRanks / physical_nNodes;
    int physical_node_id = ep_group->rank / physical_gpus_per_node;
    if (hybridep_mode) {
        const char* env_local_nranks = getenv("MPI_LOCALNRANKS");
        const char* env_local_rank = getenv("MPI_LOCALRANKID");
        if (env_local_nranks != nullptr && env_local_rank != nullptr) {
            int env_gpus_per_node = atoi(env_local_nranks);
            int env_rank_in_node = atoi(env_local_rank);
            assert(env_gpus_per_node > 0 && (ep_group->nRanks % env_gpus_per_node) == 0 &&
                   "mcclEpCreateGroup: invalid MPI_LOCALNRANKS for HT");
            assert(env_rank_in_node >= 0 && env_rank_in_node < env_gpus_per_node &&
                   "mcclEpCreateGroup: invalid MPI_LOCALRANKID for HT");
            physical_gpus_per_node = env_gpus_per_node;
            physical_nNodes = ep_group->nRanks / physical_gpus_per_node;
            physical_node_id = ep_group->rank / physical_gpus_per_node;
            ep_group->musa_device_id = env_rank_in_node;
        } else {
            getPhysicalTopology(ep_group->comm, stream, ep_group->rank, ep_group->nRanks,
                                &physical_nNodes, &physical_gpus_per_node, &physical_node_id);
        }
    }
    ep_group->nNodes = physical_nNodes;

    ep_group->num_local_experts = ep_group->config.num_experts / ep_group->nRanks;
    ep_group->max_recv_tokens = ep_group->nRanks *
        static_cast<int>(ep_group->config.max_dispatch_tokens_per_rank);
    ep_group->hidden = ep_group->config.max_token_bytes / mcclTypeSize(mcclBfloat16);

    // Apply default values for auto-configured fields (when set to MCCL_EP_AUTO)
    if (ep_group->config.num_channels == MCCL_EP_AUTO) {
        ep_group->config.num_channels = 10;
    }

    if (ep_group->config.rdma_buffer_size == MCCL_EP_AUTO && ep_group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY) {
        ep_group->config.rdma_buffer_size = mccl_ep::get_low_latency_rdma_size_hint(ep_group->config.max_dispatch_tokens_per_rank, ep_group->hidden, ep_group->nRanks, ep_group->config.num_experts);
    }

    if (ep_group->config.num_qp_per_rank == MCCL_EP_AUTO) {
        ep_group->config.num_qp_per_rank = HYBRIDEP_DISPATCH_NUM_OF_BLOCKS * HYBRIDEP_DISPATCH_N2N_WARPS;
    }

    // Physical node properties. HT must use physical host boundaries for
    // IPC/TME and GIN grouping; LL keeps MCCL's LSA split above.
    ep_group->gpus_per_node = physical_gpus_per_node;
    ep_group->rank_in_node  = ep_group->musa_device_id;
    ep_group->node_id       = physical_node_id;
    ep_group->lsa_rank_count = ep_group->gpus_per_node;

    // LSA domain properties (used by LL path)
    ep_group->lsa_team_size  = lsa_team_size;
    ep_group->rdma_ranks     = std::max(1, ep_group->nRanks / lsa_team_size);
    ep_group->rdma_rank      = ep_group->rank / lsa_team_size;
    ep_group->rdma_buffer    = nullptr;

    MUSA_CHECK(musaSetDevice(ep_group->musa_device_id));
    musaDeviceProp device_prop = {};
    MUSA_CHECK(musaGetDeviceProperties(&device_prop, ep_group->musa_device_id));
    ep_group->device_sm_count = device_prop.multiProcessorCount;

    MUSA_CHECK(ep_group->alloc_fn(&ep_group->ep_workspace, NUM_WORKSPACE_BYTES, ep_group->alloc_context));
    MUSA_CHECK(musaMemsetAsync(ep_group->ep_workspace, 0, NUM_WORKSPACE_BYTES, stream));

    // Initialize HT intranode buffers (IPC handles, completion flags, etc.)
    if (hybridep_mode) {
        MCCL_CHECK_RESULT(init_hybridep_intranode(ep_group, in_config, stream));
        MCCL_CHECK_RESULT(init_hybridep_internode(ep_group, in_config, stream));
    }

    if (ep_group->config.rdma_buffer_size > 0 && low_latency_mode) {
        // Allocate RDMA buffer
        if (ep_group->rdma_ranks > 1) {
            mcclBarrier(ep_group->comm, stream, ep_group->ep_workspace);
        }
        MCCL_CHECK_RESULT(mcclMemAlloc(&ep_group->rdma_buffer, ep_group->config.rdma_buffer_size));

        // Clean buffer (mainly for low-latency mode)
        MUSA_CHECK(musaMemset(ep_group->rdma_buffer, 0, ep_group->config.rdma_buffer_size));
        // MCCL related setup - use ep_group->comm directly with all GIN contexts
        // (like DeepEP: 1 comm, N contexts, no split needed)
        ep_group->num_mccl_comms = 0;  // no split comms created

        // Cleaning up any pending MUSA error
        MUSA_CHECK(musaGetLastError());

        // Create device communicator on ep_group->comm with all GIN contexts
        mcclDevComm_t* mccl_dev_comms_host = new mcclDevComm_t[1];
        mccl_dev_comms_host[0] = mcclDevComm_t{};
        ep_group->num_dispatch_signals = ep_group->num_local_experts * ep_group->nRanks;
        int num_total_signals = ep_group->num_dispatch_signals;

        mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
        MCCLCHECK(mcclCommQueryProperties(ep_group->comm, &props));
        if (props.nLsaTeams > 1 && props.ginType == MCCL_GIN_TYPE_NONE) {
            fprintf(stderr, "[LL] Error: MCCL EP requires GIN, but GIN is not supported\n");
            return mcclInvalidUsage;
        }

        mcclDevCommRequirements reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
        if (props.nLsaTeams > 1) {
            reqs.ginContextCount = ep_group->config.num_qp_per_rank;  // all contexts in single comm
            // Signal layout: combine uses [0, num_total_signals), dispatch uses [num_total_signals, 2*num_total_signals)
            reqs.ginSignalCount = 2 * num_total_signals;
            reqs.ginForceEnable = true;
        }
        MCCL_CHECK_RESULT(mcclDevCommCreate(ep_group->comm, &reqs, &mccl_dev_comms_host[0]));

        MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&ep_group->mccl_dev_comms),
                                sizeof(mcclDevComm_t)));
        MUSA_CHECK(musaMemcpy(ep_group->mccl_dev_comms, mccl_dev_comms_host,
                                sizeof(mcclDevComm_t), musaMemcpyHostToDevice));

        // Register RDMA buffer with single MCCL window
        mcclWindow_t* mccl_wins_host = new mcclWindow_t[1];
        MCCL_CHECK_RESULT(mcclCommWindowRegister(ep_group->comm, ep_group->rdma_buffer,
                                                    ep_group->config.rdma_buffer_size, &mccl_wins_host[0], 0));

        MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&ep_group->mccl_wins),
                                sizeof(mcclWindow_t)));
        MUSA_CHECK(musaMemcpy(ep_group->mccl_wins, mccl_wins_host,
                                sizeof(mcclWindow_t), musaMemcpyHostToDevice));

        // Cleanup host memory for MCCL windows and devcomms
        delete[] mccl_wins_host;
        mccl_wins_host = nullptr;

        delete[] mccl_dev_comms_host;
        mccl_dev_comms_host = nullptr;

        if (ep_group->rdma_ranks > 1) {
            mcclBarrier(ep_group->comm, stream, ep_group->ep_workspace);
        }

        MUSA_CHECK(musaDeviceSynchronize());
    }


    return mcclSuccess;
}

mcclResult_t mcclEpGroupDestroy(mcclEpGroup_t ep_group) {
    if (ep_group == nullptr) {
        return mcclSuccess;
    }
    musaStream_t stream = nullptr;

    MUSA_CHECK(musaDeviceSynchronize());

    // Clean up HT intranode resources
    if (ep_group->config.algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT &&
        ep_group->ht_buffers.initialized) {
        destroy_hybridep_intranode(ep_group);
    }
    // Clean up HT internode resources (GIN deregistration must happen before mcclCommDestroy)
    if (ep_group->config.algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT &&
        ep_group->ht_buffers.internode_initialized) {
        destroy_hybridep_internode(ep_group);
    }
    // Clean up workspace memory
    if (ep_group->ep_workspace != nullptr) {
        MUSA_CHECK(ep_group->free_fn(ep_group->ep_workspace, ep_group->alloc_context));
    }

    // Clean up RDMA resources (single-comm path: 1 window, 1 devcomm on ep_group->comm)
    if (ep_group->config.rdma_buffer_size > 0 && MCCL_EP_ALGO_LOW_LATENCY == ep_group->config.algorithm) {
        MUSA_CHECK(musaDeviceSynchronize());
        if (ep_group->rdma_ranks > 1) {
            MCCL_CHECK_RESULT(mcclBarrier(ep_group->comm, stream));
        }

        // Deregister single MCCL window (copy back from device, deregister on ep_group->comm)
        mcclWindow_t win_host;
        MUSA_CHECK(musaMemcpy(&win_host, ep_group->mccl_wins,
                                sizeof(mcclWindow_t), musaMemcpyDeviceToHost));
        MCCL_CHECK_RESULT(mcclCommWindowDeregister(ep_group->comm, win_host));
        MUSA_CHECK(musaFree(ep_group->mccl_wins));
        ep_group->mccl_wins = nullptr;

        // Free RDMA buffer (after window deregistered)
        if (ep_group->rdma_buffer) {
            MCCL_CHECK_RESULT(mcclMemFree(ep_group->rdma_buffer));
            ep_group->rdma_buffer = nullptr;
        }

        // Destroy single MCCL device communicator (copy back from device, destroy on ep_group->comm)
        mcclDevComm_t dc_host;
        MUSA_CHECK(musaMemcpy(&dc_host, ep_group->mccl_dev_comms,
                                sizeof(mcclDevComm_t), musaMemcpyDeviceToHost));
        MCCL_CHECK_RESULT(mcclDevCommDestroy(ep_group->comm, &dc_host));
        MUSA_CHECK(musaFree(ep_group->mccl_dev_comms));
        ep_group->mccl_dev_comms = nullptr;

        // No split comms to destroy (using ep_group->comm directly)
    }
    // Invoke destructor explicitly (placement new was used)
    ep_group->~mcclEpGroup();

    // Free the group structure
    free(ep_group);

    return mcclSuccess;
}

mcclResult_t mcclEpGetVersion(int* version) {
    assert(version != nullptr);
    *version = MCCL_EP_VERSION_CODE;
    return mcclSuccess;
}

#define MCCL_EP_TENSOR_ALLOC_STATIC  MCCL_EP_TENSOR_MAGIC
#define MCCL_EP_TENSOR_ALLOC_DYNAMIC 0xBEEFBEEFu

struct mcclEpTensorInternal {
    mcclEpTensor_t pub;
    size_t* sizes_shadow;
};

static mcclEpTensorInternal* get_internal_ep_tensor(mcclEpTensor_t* tensor) {
    return reinterpret_cast<mcclEpTensorInternal*>(tensor);
}

static bool ep_tensor_allocated_dynamic(const mcclEpTensor_t* tensor) {
    if (tensor == nullptr || tensor->magic != MCCL_EP_TENSOR_ALLOC_DYNAMIC) return false;
    const mcclEpTensorInternal* internal = reinterpret_cast<const mcclEpTensorInternal*>(tensor);
    return internal->sizes_shadow == tensor->sizes;
}

mcclResult_t mcclEpTensorAlloc(
    mcclEpTensor_t** tensor,
    unsigned int ndim,
    mcclDataType_t datatype,
    const size_t* sizes,
    const mcclEpTensorAllocConfig_t* config
) {
    if (config != nullptr &&
        (config->size != sizeof(mcclEpTensorAllocConfig_t) || config->magic != MCCL_EP_MAGIC)) {
        return mcclInvalidArgument;
    }
    if (tensor == nullptr || ndim == 0 || sizes == nullptr) {
        return mcclInvalidArgument;
    }

    mcclEpTensorInternal* internal = new mcclEpTensorInternal();
    internal->pub = MCCL_EP_TENSOR_INIT;
    internal->pub.magic = MCCL_EP_TENSOR_ALLOC_DYNAMIC;
    internal->pub.ndim = ndim;
    internal->pub.datatype = datatype;
    internal->pub.sizes = new size_t[ndim];
    for (unsigned int i = 0; i < ndim; ++i) {
        internal->pub.sizes[i] = sizes[i];
    }
    internal->sizes_shadow = internal->pub.sizes;

    *tensor = &internal->pub;
    return mcclSuccess;
}

mcclResult_t mcclEpTensorDestroy(mcclEpTensor_t* tensor) {
    if (tensor == nullptr) return mcclSuccess;
    if (!ep_tensor_allocated_dynamic(tensor)) {
        return mcclInvalidArgument;
    }
    mcclEpTensorInternal* internal = get_internal_ep_tensor(tensor);
    delete[] internal->sizes_shadow;
    delete internal;
    return mcclSuccess;
}

mcclResult_t mcclEpTensorCreate(
    mcclEpGroup_t ep_group,
    mcclNDTensor_t* tensor,
    unsigned int ndim,
    mcclDataType_t datatype,
    mcclEpTensorTag_t tag,
    void* data,
    unsigned int size0,
    unsigned int size1,
    unsigned int size2,
    unsigned int size3,
    unsigned int size4
) {
    assert(ep_group != nullptr);
    assert(tensor != nullptr);
    assert(ndim > 0 && ndim <= 5);

    unsigned int dim_sizes[] = {size0, size1, size2, size3, size4};

    struct mcclNDTensor* t = new struct mcclNDTensor();
    t->version = 1;
    t->ndim = ndim;
    t->datatype = datatype;
    t->tag = tag;
    t->flags = MCCL_EP_TENSOR_FLAG_NONE;

    t->sizes = new unsigned int[ndim];
    t->strides = new unsigned int[ndim];

    unsigned int total_size = 1;
    for (unsigned int i = 0; i < ndim; i++) {
        t->sizes[i] = dim_sizes[i];
        t->strides[i] = 1;
        total_size *= dim_sizes[i];
    }

    if (data != nullptr) {
        t->data = data;
        t->owns_data = false;
    } else {
        MUSA_CHECK(ep_group->alloc_fn(
            &t->data, total_size * mcclTypeSize(datatype), ep_group->alloc_context));
        t->owns_data = true;
    }
    *tensor = t;
    return mcclSuccess;
}

mcclResult_t mcclEpNDTensorDestroy(
    mcclEpGroup_t ep_group,
    mcclNDTensor_t tensor
) {
    if (tensor == nullptr) return mcclSuccess;

    if (tensor->owns_data && tensor->data && ep_group) {
        MUSA_CHECK(ep_group->free_fn(tensor->data, ep_group->alloc_context));
    }
    delete[] tensor->sizes;
    delete[] tensor->strides;
    delete tensor;

    return mcclSuccess;
}

mcclResult_t mcclEpTensorGetData(
    mcclNDTensor_t tensor,
    void** data
) {
    assert(tensor != nullptr);
    assert(data != nullptr);
    *data = tensor->data;
    return mcclSuccess;
}

mcclResult_t mcclEpTensorGetSizes(
    mcclNDTensor_t tensor,
    const unsigned int** sizes,
    unsigned int* ndim
) {
    assert(tensor != nullptr);
    if (sizes != nullptr) *sizes = tensor->sizes;
    if (ndim != nullptr) *ndim = tensor->ndim;
    return mcclSuccess;
}

struct mcclEpHandle {
    mcclEpGroup_t group;

    mcclEpLayout_t layout;
    bool use_fp8;

    // tensor that is owned by the user, do not free this tensor!
    mcclNDTensor_t topk_idx;
    mcclNDTensor_t owned_topk_idx;
    mcclNDTensor_t owned_recv_expert_counter;
    int num_tokens, num_topk;

    bool cached_mode;
    int num_scales;
    int hidden_int4;

    union {
        struct {
            // packed tensors for LL
            mcclNDTensor_t expert_recv_source_indices;
            mcclNDTensor_t expert_dispatch_layout;

            int buffer_idx = 0;

            std::function<void(unsigned int)> continue_fn;
            mccl_ep::LowLatencyLayout layout;
        } ll;
        struct {

             // Global routing map: allgathered routing decisions from ALL ranks (bitmap format).
             // Contains complete routing information needed for preprocessing.
             // dtype: uint8_t (bitmap: 1 bit per expert, 8 experts per byte)
             // layout: [total_tokens, ceil(num_experts / 8)]
             // lifetime: valid after mcclAllGather in mcclEpCreateHandle
            uint8_t* global_routing_map;

             // =================================================================================
             // PREPROCESSING OUTPUTS - Computed once per iteration, used by dispatch & combine
             // =================================================================================

             // Sparse-to-dense map: maps each (token, source_rank) pair to its position in
             // the destination rank's expert buffer. Used by NVLink (intra-node) warps.
             // Value of -1 indicates token is not routed to that rank.
             // dtype: int32_t
             // layout: [num_nodes * max_dispatch_tokens_per_rank, num_ranks_per_node]
             // usage: dispatch S2G warp group, combine G2S warp group
             // lifetime: valid after metadata_preprocessing, constant within iteration
             // vs MCCL HT: no direct equivalent.
             //   - HT: uses is_token_in_rank (local tokens only) + atomics to compute positions
             //   - HT: precomputes positions for ALL nodes' tokens, -1 sentinel for not routed
            int32_t* sparse_to_dense_map;

             // RDMA-to-attention map: boolean mask indicating which tokens this node needs
             // to RECEIVE from RDMA (inter-node). Indexed by [node_id, token_id].
             // Primarily used during combine to know which remote tokens to wait for.
             // dtype: bool
             // layout: [num_nodes, max_dispatch_tokens_per_rank_padded_to_16]
             //        (padding to 16 required for TMA alignment)
             // usage: dispatch G2S warp (polling), combine inter-node G2S/reduction warps
             // lifetime: valid after metadata_preprocessing, constant within iteration
             // vs MCCL HT: inverse perspective of is_token_in_rank.
             //   - is_token_in_rank: outbound - "where do MY tokens go?" [my_token, dest_rank]
             //   - rdma_to_attn_map: inbound - "which remote tokens do I receive?" [src_node, token]
            bool* rdma_to_attn_map;

             // Attention-to-RDMA map: boolean mask indicating which local tokens need to be
             // SENT via RDMA (inter-node) to each remote node.
             // Only allocated when num_nodes > 1.
             // dtype: bool
             // layout: [max_dispatch_tokens_per_rank, num_nodes - 1]
             // usage: dispatch N2N (RDMA) warp group
             // lifetime: valid after metadata_preprocessing, constant within iteration
             // vs MCCL HT: closest equivalent to is_token_in_rank for inter-node RDMA.
             //   - is_token_in_rank: per-rank granularity [num_tokens, num_ranks]
             //   - attn_to_rdma_map: per-node granularity [num_tokens, num_nodes-1] (RDMA only)
            bool* attn_to_rdma_map;

            // Per-token per-rank bitmask cache produced during preprocessing.
            // dtype: uint8_t
            // layout: [num_nodes * max_dispatch_tokens_per_rank * ranks_per_node]
            uint8_t* token_rank_mask;

             // Local expert routing map: per-expert routing for tokens in this rank's buffer.
             // Used by subsequent expert MLP layers to route tokens to correct experts.
             // dtype: bool
             // layout: [max_recv_tokens, experts_per_rank]
             //        where max_recv_tokens = num_ranks * max_dispatch_tokens_per_rank
             // usage: passed to expert computation layers (not used by dispatch/combine directly)
             // lifetime: valid after metadata_preprocessing, constant within iteration
             // vs MCCL HT: similar purpose to num_tokens_per_expert but more detailed
            bool* local_expert_routing_map;

             // Number of tokens routed to local experts (total across all local experts).
             // Each token counted once even if routed to multiple local experts.
             // dtype: int32_t
             // layout: [1]
             // usage: buffer sizing, iteration control
             // lifetime: valid after metadata_preprocessing
            int32_t* num_tokens_for_experts;

            // Host-pinned mirror of num_tokens_for_experts (single scalar).
            // Filled once during handle creation on the same stream as preprocessing.
            int32_t* num_tokens_for_experts_host;

             // =================================================================================
             // CONVERSION BUFFERS - Pre-allocated to avoid dispatch/combine-time malloc
             // =================================================================================

             // Dense prob buffer: shared scratch for sparse↔dense conversions
             // dtype: float
             // layout: [max_dispatch_tokens_per_rank, num_experts]
             // usage:
             //   - dispatch forward: sparse→dense input topk_weights conversion
             //   - combine backward: dense→sparse output prob conversion
             // lifetime: allocated at handle creation, freed at handle destroy
             // note: dispatch and combine are sequential, so one buffer suffices
            // For multi-node: points to group-level pre-registered buffer
            // For single-node: handle-owned buffer
            float* dense_prob_buffer;

            // Token staging buffer: pre-registered buffer to avoid GIN registration during dispatch
            // User tokens are copied here during dispatch, then this buffer is used for RDMA
            // dtype: uint16_t (bf16) or uint8_t (fp8)
            // layout: [max_dispatch_tokens_per_rank, hidden]
            // usage: copy user tokens → use for inter-node RDMA
            // lifetime: group-owned (allocated in Group Create, freed in Group Destroy)
            void* token_staging_buffer;  // Pointer to group-level buffer (not handle-owned)

            // Scaling factor staging buffer: pre-registered buffer for FP8 scaling factors
            // User scaling factors are copied here during dispatch, then this buffer is used for RDMA
            // dtype: float
            // layout: [max_dispatch_tokens_per_rank]
            // usage: copy user scaling factors → use for inter-node RDMA
            // lifetime: group-owned (allocated in Group Create, freed in Group Destroy)
            float* scaling_factor_staging_buffer;  // Pointer to group-level buffer (not handle-owned)

            // RDMA inter-node group flags: atomic completion flags for each remote node.
            // Remote ranks increment via RDMA atomic fetch-add to signal chunk completion.
            // Only allocated when num_nodes > 1.
            // dtype: uint64_t
            // layout: [num_nodes - 1]
            // usage: dispatch N2N warp (signaling), dispatch G2S warp (polling)
            // lifetime: reset to 0 at init, incremented by remote RDMA atomics
            //uint64_t* rdma_inter_node_group_flags;

            // Per-handle preprocessing block (single allocation for all preprocessing buffers)
            void* preprocessing_block;
            bool owns_preprocessing_block;
            size_t preprocessing_zero_region_size;
            size_t preprocessing_s2d_size;
            void* preprocessing_scan_tmp;
            int32_t* per_expert_counts_tmp;
            int32_t* per_expert_counts_active;
            int64_t* expert_token_offsets;
            int32_t* expert_major_sparse_to_dense_map;
            size_t dispatch_output_per_expert_alignment;
        } hybridep;
    };

    mcclEpHandle()
        : group(nullptr),
          layout(MCCL_EP_LAYOUT_UNSET),
          use_fp8(false),
          topk_idx(nullptr),
          owned_topk_idx(nullptr),
          owned_recv_expert_counter(nullptr),
          num_tokens(0),
          num_topk(0),
          cached_mode(false),
          num_scales(0),
          hidden_int4(0) {
        constexpr size_t union_size = std::max(sizeof(ll), sizeof(hybridep));
        memset(static_cast<void*>(&ll), 0, union_size);
    }

    ~mcclEpHandle() {
    }
};

static bool tensor_is_contiguous(mcclNDTensor_t tensor) {
    for (unsigned int i = 0; i < tensor->ndim; i++)
        if (tensor->strides[i] != 1)
            return false;
    return true;
}

// static const mcclNDTensor_t* find_tensor_by_tag(const mcclNDTensor_t* const* tensors, int num_tensors, mcclEpTensorTag_t tag) {
//     for (int i = 0; i < num_tensors; i++) {
//         if (tensors[i]->tag == tag)
//             return tensors[i];
//     }
//     return nullptr;
// }

static mcclNDTensor_t find_tensor_by_tag(const mcclNDTensor_t* tensors, int num_tensors, mcclEpTensorTag_t tag) {
    for (int i = 0; i < num_tensors; i++) {
        if (tensors[i]->tag == tag)
            return tensors[i];
    }
    return nullptr;
}

static bool ep_tensor_present(const mcclEpTensor_t* tensor) {
    return tensor != nullptr && tensor->data != nullptr;
}

static size_t ep_align256(size_t size) {
    return (size + 255) & ~size_t(255);
}

static mcclNDTensor_t make_tensor_view(
    mcclNDTensor& storage,
    unsigned int* sizes,
    unsigned int ndim,
    mcclDataType_t datatype,
    mcclEpTensorTag_t tag,
    const mcclEpTensor_t* tensor
) {
    storage.version = 1;
    storage.ndim = ndim;
    storage.sizes = sizes;
    storage.strides = sizes + ndim;
    storage.datatype = datatype;
    storage.data = tensor != nullptr ? tensor->data : nullptr;
    storage.tag = tag;
    storage.flags = tensor != nullptr ? tensor->flags : MCCL_EP_TENSOR_FLAG_NONE;
    storage.owns_data = false;
    for (unsigned int i = 0; i < ndim; ++i) {
        storage.strides[i] = 1;
    }
    return &storage;
}

static mcclNDTensor_t make_owned_tensor_view(
    mcclEpTensorTag_t tag,
    const mcclEpTensor_t* tensor
) {
    assert(ep_tensor_present(tensor));
    assert(tensor->ndim > 0);
    assert(tensor->sizes != nullptr);

    mcclNDTensor_t view = new mcclNDTensor();
    view->version = 1;
    view->ndim = tensor->ndim;
    view->datatype = tensor->datatype;
    view->data = tensor->data;
    view->tag = tag;
    view->flags = tensor->flags;
    view->owns_data = false;
    view->sizes = new unsigned int[view->ndim];
    view->strides = new unsigned int[view->ndim];
    for (unsigned int i = 0; i < view->ndim; ++i) {
        view->sizes[i] = static_cast<unsigned int>(tensor->sizes[i]);
        view->strides[i] = 1;
    }
    return view;
}

static mcclEpTensorTag_t counter_tensor_tag(const mcclEpTensor_t* tensor) {
    return (tensor != nullptr && (tensor->flags & MCCL_EP_TENSOR_FLAG_HOST)) ?
        MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST :
        MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE;
}

static bool is_internode_available(mcclEpGroup_t ep_group) {
    // True when there are multiple physical nodes. HT always uses node-based RDMA across nodes,
    // including MNNVL (which has NVLink fabric but is treated as regular multi-node for HT).
    return ep_group->nNodes > 1;
}


static void tensor_free(mcclEpGroup_t group, mcclNDTensor_t t) {
    if (t == nullptr) return;
    if (t->owns_data && t->data)
        group->free_fn(t->data, group->alloc_context);
    if (t->strides)
        delete[] t->strides;
    if (t->sizes)
        delete[] t->sizes;
    delete t;
}

static size_t ll_handle_mem_size(mcclEpGroup_t ep_group) {
    const size_t recv_src = ep_align256(
        static_cast<size_t>(ep_group->num_local_experts) *
        ep_group->nRanks *
        ep_group->config.max_dispatch_tokens_per_rank *
        sizeof(int32_t));
    const size_t dispatch_layout = ep_align256(
        static_cast<size_t>(ep_group->num_local_experts) *
        ep_group->nRanks *
        sizeof(int64_t));
    return recv_src + dispatch_layout;
}

struct HtHandleBlockLayout {
    size_t sz_routing, sz_r2a, sz_a2r, sz_ler, sz_ntfe;
    size_t sz_s2d, sz_rank_mask, sz_scan_tmp, sz_prob, sz_per_expert_counts_tmp;
    size_t sz_pec_active, sz_eto;
    size_t sz_em_s2d;
    size_t zero_region, total;

    static HtHandleBlockLayout compute(mcclEpGroup_t ep_group, mcclEpLayout_t ep_layout, int num_topk = 1) {
        const int nRanks = ep_group->nRanks;
        const int num_experts = ep_group->config.num_experts;
        const int max_tokens = ep_group->config.max_dispatch_tokens_per_rank;
        const int n_ranks_per_node = ep_group->lsa_rank_count;
        const int nNodes = ep_group->nNodes;
        const int experts_per_rank = ep_group->num_local_experts;
        const bool expert_major = (ep_layout == MCCL_EP_LAYOUT_EXPERT_MAJOR);

        HtHandleBlockLayout layout = {};
        const int total_send_tokens = nRanks * max_tokens;
        const int padded_max_tokens = ((max_tokens + 15) / 16) * 16;
        const int num_experts_packed = (num_experts + 7) / 8;

        layout.sz_routing = ep_align256(static_cast<size_t>(total_send_tokens) * num_experts_packed);
        layout.sz_r2a = ep_align256(static_cast<size_t>(nNodes) * padded_max_tokens * sizeof(bool));
        layout.sz_a2r = (nNodes > 1) ? ep_align256(static_cast<size_t>(max_tokens) * (nNodes - 1) * sizeof(bool)) : 0;
        layout.sz_ler = ep_align256(static_cast<size_t>(ep_group->max_recv_tokens) * experts_per_rank * sizeof(bool));
        layout.sz_ntfe = ep_align256(sizeof(int32_t));
        layout.zero_region = layout.sz_routing + layout.sz_r2a + layout.sz_a2r + layout.sz_ler + layout.sz_ntfe;

        layout.sz_s2d = ep_align256(static_cast<size_t>(nNodes) * max_tokens * n_ranks_per_node * sizeof(int32_t));
        layout.sz_rank_mask = ep_align256(static_cast<size_t>(nNodes) * max_tokens * n_ranks_per_node * sizeof(uint8_t));
        layout.sz_scan_tmp = ep_align256(mccl_ep::hybridep::get_preprocessing_scan_tmp_size(n_ranks_per_node));
        layout.sz_prob = !is_internode_available(ep_group) ?
            ep_align256(static_cast<size_t>(max_tokens) * num_experts * sizeof(float)) : 0;
        layout.sz_per_expert_counts_tmp = ep_align256(static_cast<size_t>(experts_per_rank) * sizeof(int32_t));
        layout.sz_pec_active = expert_major ?
            ep_align256(static_cast<size_t>(experts_per_rank) * sizeof(int32_t)) : 0;
        layout.sz_eto = expert_major ?
            ep_align256(static_cast<size_t>(experts_per_rank) * sizeof(int64_t)) : 0;
        layout.sz_em_s2d = expert_major ?
            ep_align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(num_topk) * sizeof(int32_t)) : 0;
        layout.total = layout.zero_region + layout.sz_s2d + layout.sz_rank_mask +
            layout.sz_scan_tmp + layout.sz_prob + layout.sz_per_expert_counts_tmp +
            layout.sz_pec_active + layout.sz_eto + layout.sz_em_s2d;
        return layout;
    }
};

static size_t ht_handle_mem_size(mcclEpGroup_t ep_group, mcclEpLayout_t layout, int num_topk) {
    return HtHandleBlockLayout::compute(ep_group, layout, num_topk).total;
}

static mcclResult_t mcclEpCreateHandleInternal(
    mcclEpHandle_t* out_handle,
    mcclEpGroup_t ep_group,
    mcclNDTensor_t topk_idx,
    const mcclNDTensor_t* local_tensors,
    unsigned int num_local_tensors,
    const mcclEpHandleConfig_t* config,
    musaStream_t stream,
    bool use_fp8
) {
    assert(topk_idx != nullptr);
    assert(ep_group != nullptr);
    assert(out_handle != nullptr);
    assert(config == nullptr);

    // Validate communicator
    int nRanks = 0;
    assert(ep_group->comm != nullptr);
    assert(mcclCommCount(ep_group->comm, &nRanks) == mcclSuccess);
    assert(nRanks > 0);

    // Validate tensor properties
    assert(topk_idx->ndim == 2);
    assert(topk_idx->datatype == mcclInt64);
    assert(topk_idx->tag == MCCL_EP_TENSOR_TAG_TOPK_IDX);
    assert(tensor_is_contiguous(topk_idx));

    // Validate expert configuration
    assert(ep_group->config.num_experts > 0);
    assert(ep_group->config.num_experts % ep_group->nRanks == 0);

    // Create and initialize handle
    *out_handle = new mcclEpHandle();
    mcclEpHandle_t handle = *out_handle;

    handle->group = ep_group;
    handle->use_fp8 = use_fp8;
    handle->topk_idx = topk_idx;

    // Extract tensor dimensions
    const int num_tokens = static_cast<int>(topk_idx->sizes[0]);
    const int num_topk = static_cast<int>(topk_idx->sizes[1]);
    handle->num_tokens = num_tokens;
    handle->num_topk = num_topk;
    MUSA_CHECK(musaGetLastError());

    if (ep_group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY) {
        // LL mode does not accept local tensors
        assert(num_local_tensors == 0 && "LL mode does not accept local tensors in mcclEpCreateHandle");

        // Allocate packed tensors
        // packed_recv_x is the input tensor in the dispatch
        mcclEpTensorCreate(ep_group, &handle->ll.expert_recv_source_indices, 2, mcclInt32, MCCL_EP_TENSOR_TAG_NONE, nullptr, static_cast<unsigned int>(handle->group->num_local_experts), static_cast<unsigned int>(ep_group->nRanks * ep_group->config.max_dispatch_tokens_per_rank));
        mcclEpTensorCreate(ep_group, &handle->ll.expert_dispatch_layout, 2, mcclInt64, MCCL_EP_TENSOR_TAG_NONE, nullptr, static_cast<unsigned int>(handle->group->num_local_experts), static_cast<unsigned int>(ep_group->nRanks));

        assert((ep_group->config.max_dispatch_tokens_per_rank * handle->group->num_local_experts) % 4 == 0 and "TMA requires the number of tokens to be multiple of 4");

        handle->ll.layout = mccl_ep::LowLatencyLayout(handle->group->rdma_buffer, handle->group->config.max_dispatch_tokens_per_rank, handle->group->hidden, handle->group->nRanks, handle->group->config.num_experts);

        assert(handle->ll.layout.total_bytes <= handle->group->config.rdma_buffer_size);
    } else { // HT
        assert(ep_group->config.max_dispatch_tokens_per_rank > 0 && "HT requires max_dispatch_tokens_per_rank > 0");
        assert(handle->num_tokens <= static_cast<int>(ep_group->config.max_dispatch_tokens_per_rank) && "Token count exceeds HT buffer capacity");

        // Optional: per-expert token counts output
        mcclNDTensor_t recv_expert_counter = nullptr;
        if (num_local_tensors > 0) {
            recv_expert_counter = find_tensor_by_tag(local_tensors, num_local_tensors, MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST);
            if (recv_expert_counter == nullptr) {
                recv_expert_counter = find_tensor_by_tag(local_tensors, num_local_tensors, MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE);
            }
        }

        const int nRanks = ep_group->nRanks;
        const int num_experts = ep_group->config.num_experts;
        const int max_tokens = ep_group->config.max_dispatch_tokens_per_rank;
        const int n_ranks_per_node = ep_group->lsa_rank_count;
        const int nNodes = ep_group->nNodes;
        const int experts_per_rank = ep_group->num_local_experts;

        // Allocate preprocessing buffers per-handle (single block allocation)
        {
            auto align256 = [](size_t s) -> size_t { return (s + 255) & ~size_t(255); };

            const int total_send_tokens = nRanks * max_tokens;
            const int padded_max_tokens = ((max_tokens + 15) / 16) * 16;
            const int num_experts_packed = (num_experts + 7) / 8;

            size_t sz_routing   = align256(static_cast<size_t>(total_send_tokens) * num_experts_packed);
            size_t sz_r2a       = align256(static_cast<size_t>(nNodes) * padded_max_tokens * sizeof(bool));
            size_t sz_a2r       = (nNodes > 1) ? align256(static_cast<size_t>(max_tokens) * (nNodes - 1) * sizeof(bool)) : 0;
            size_t sz_ler       = align256(static_cast<size_t>(ep_group->max_recv_tokens) * experts_per_rank * sizeof(bool));
            size_t sz_ntfe      = align256(sizeof(int32_t));
            size_t zero_region  = sz_routing + sz_r2a + sz_a2r + sz_ler + sz_ntfe;

            size_t sz_s2d       = align256(static_cast<size_t>(nNodes) * max_tokens * n_ranks_per_node * sizeof(int32_t));
            size_t sz_rank_mask = align256(static_cast<size_t>(nNodes) * max_tokens * n_ranks_per_node * sizeof(uint8_t));

            size_t sz_scan_tmp  = align256(mccl_ep::hybridep::get_preprocessing_scan_tmp_size(n_ranks_per_node));
            size_t sz_prob      = !is_internode_available(ep_group) ? align256(static_cast<size_t>(max_tokens) * num_experts * sizeof(float)) : 0;
            size_t sz_per_expert_counts_tmp = align256(static_cast<size_t>(experts_per_rank) * sizeof(int32_t));
            size_t no_memset_region = sz_rank_mask + sz_scan_tmp + sz_prob + sz_per_expert_counts_tmp;

            size_t total_size = zero_region + sz_s2d + no_memset_region;

            MUSA_CHECK(ep_group->alloc_fn(
                &handle->hybridep.preprocessing_block, total_size, ep_group->alloc_context));
            MUSA_CHECK(musaGetLastError());
            handle->hybridep.owns_preprocessing_block = true;
            handle->hybridep.preprocessing_zero_region_size = zero_region;
            handle->hybridep.preprocessing_s2d_size = sz_s2d;

            char* ptr = static_cast<char*>(handle->hybridep.preprocessing_block);
            size_t offset = 0;

            handle->hybridep.global_routing_map = reinterpret_cast<uint8_t*>(ptr + offset);
            offset += sz_routing;

            handle->hybridep.rdma_to_attn_map = reinterpret_cast<bool*>(ptr + offset);
            offset += sz_r2a;

            handle->hybridep.attn_to_rdma_map = (nNodes > 1) ? reinterpret_cast<bool*>(ptr + offset) : nullptr;
            offset += sz_a2r;

            handle->hybridep.local_expert_routing_map = reinterpret_cast<bool*>(ptr + offset);
            offset += sz_ler;

            handle->hybridep.num_tokens_for_experts = reinterpret_cast<int32_t*>(ptr + offset);
            offset += sz_ntfe;

            handle->hybridep.sparse_to_dense_map = reinterpret_cast<int32_t*>(ptr + offset);
            offset += sz_s2d;

            handle->hybridep.token_rank_mask = reinterpret_cast<uint8_t*>(ptr + offset);
            offset += sz_rank_mask;

            handle->hybridep.preprocessing_scan_tmp = reinterpret_cast<void*>(ptr + offset);
            offset += sz_scan_tmp;

            if (!is_internode_available(ep_group)) {
                // Single physical node: allocate handle-local buffer
                handle->hybridep.dense_prob_buffer = reinterpret_cast<float*>(ptr + offset);
                offset += sz_prob;
            } else {
                handle->hybridep.dense_prob_buffer = nullptr;
            }

            handle->hybridep.per_expert_counts_tmp = reinterpret_cast<int32_t*>(ptr + offset);
            offset += sz_per_expert_counts_tmp;
        }

        // For multi-node: dense_prob_buffer is the group-level GIN-registered buffer
        if (is_internode_available(ep_group)) {
            handle->hybridep.dense_prob_buffer = ep_group->ht_buffers.dense_prob_buffer;
        }

        // Staging buffers (group-level, GIN-registered)
        if (is_internode_available(ep_group)) {
            handle->hybridep.token_staging_buffer = ep_group->ht_buffers.token_staging_buffer;
            handle->hybridep.scaling_factor_staging_buffer = ep_group->ht_buffers.scaling_factor_staging_buffer;
        } else {
            handle->hybridep.token_staging_buffer = nullptr;
            handle->hybridep.scaling_factor_staging_buffer = nullptr;
        }

        // Cache actual received token count on host once per handle.
        MUSA_CHECK(musaHostAlloc(
            reinterpret_cast<void**>(&handle->hybridep.num_tokens_for_experts_host),
            sizeof(int32_t),
            musaHostAllocDefault));
        *handle->hybridep.num_tokens_for_experts_host = -1;

        // Initialize only the regions touched by this handle's num_tokens.
        // Keep allocation capacities unchanged to preserve buffer layout/contracts.
        const int num_experts_packed = (num_experts + 7) / 8;
        const int padded_num_tokens = ((handle->num_tokens + 15) / 16) * 16;  // rdma_to_attn_map uint4 loads
        const size_t routing_send_bytes = static_cast<size_t>(handle->num_tokens) * num_experts_packed;
        const size_t rdma_to_attn_bytes = static_cast<size_t>(nNodes) * padded_num_tokens * sizeof(bool);
        const size_t attn_to_rdma_bytes = (nNodes > 1) ?
            static_cast<size_t>(handle->num_tokens) * (nNodes - 1) * sizeof(bool) : 0;
        const size_t local_expert_routing_bytes =
            static_cast<size_t>(ep_group->max_recv_tokens) * experts_per_rank * sizeof(bool);
        const size_t sparse_to_dense_bytes =
            static_cast<size_t>(nNodes) * handle->num_tokens * n_ranks_per_node * sizeof(int32_t);

        // convert_topk_to_routing_map uses bitwise-OR into this buffer, so local send rows must be pre-zeroed.
        uint8_t* local_routing_send_ptr =
            handle->hybridep.global_routing_map + (max_tokens * num_experts_packed) * ep_group->rank;
        if (routing_send_bytes > 0) {
            MUSA_CHECK(musaMemset(local_routing_send_ptr, 0, routing_send_bytes));
            MUSA_CHECK(musaGetLastError());
        }
        if (rdma_to_attn_bytes > 0) {
            MUSA_CHECK(musaMemset(handle->hybridep.rdma_to_attn_map, 0, rdma_to_attn_bytes));
            MUSA_CHECK(musaGetLastError());
        }
        if (attn_to_rdma_bytes > 0) {
            MUSA_CHECK(musaMemset(handle->hybridep.attn_to_rdma_map, 0, attn_to_rdma_bytes));
            MUSA_CHECK(musaGetLastError());
        }
        // Keep full clear for local_expert_routing_map to preserve current dispatch output behavior
        // when callers allocate outputs at max receive capacity.
        MUSA_CHECK(musaMemset(
            handle->hybridep.local_expert_routing_map, 0, local_expert_routing_bytes));
        MUSA_CHECK(musaGetLastError());
        MUSA_CHECK(musaMemset(
            handle->hybridep.num_tokens_for_experts, 0, sizeof(*handle->hybridep.num_tokens_for_experts)));
        MUSA_CHECK(musaGetLastError());
        if (sparse_to_dense_bytes > 0) {
            MUSA_CHECK(musaMemset(
                handle->hybridep.sparse_to_dense_map, 0xFF, sparse_to_dense_bytes));
            MUSA_CHECK(musaGetLastError());
        }
        MUSA_CHECK(musaGetLastError());

        // ===== Step 1: Convert sparse topk_idx to bitmap routing map =====
        mccl_ep::hybridep::convert_topk_to_routing_map(
            static_cast<const int64_t*>(topk_idx->data),
            local_routing_send_ptr,
            handle->num_tokens,
            handle->num_topk,
            num_experts_packed,
            stream);
        MUSA_CHECK(musaGetLastError());

        // ===== Step 2: Allgather bitmap routing maps =====
        // Use MCCL AllGather so multi-node setup does not depend on shared host files.
        {
            const size_t per_rank_size = static_cast<size_t>(handle->num_tokens) * num_experts_packed;
            MUSA_CHECK(musaStreamSynchronize(stream));
            std::unique_ptr<uint8_t[]> local_host(new uint8_t[per_rank_size]);
            std::unique_ptr<uint8_t[]> global_host(new uint8_t[per_rank_size * nRanks]);
            MUSA_CHECK(musaMemcpy(local_host.get(), local_routing_send_ptr,
                                  per_rank_size, musaMemcpyDeviceToHost));
            tcpRendezvousAllGather(local_host.get(), global_host.get(), per_rank_size,
                                   ep_group->rank, nRanks, "ht_routing");
            MUSA_CHECK(musaMemcpyAsync(handle->hybridep.global_routing_map,
                                       global_host.get(), per_rank_size * nRanks,
                                       musaMemcpyHostToDevice, stream));
        }
        MUSA_CHECK(musaGetLastError());

        // ===== Step 3: Run metadata_preprocessing =====
        int32_t* per_expert_counts_device = nullptr;
        bool copy_per_expert_counts_to_host = false;
        if (recv_expert_counter != nullptr) {
            if (recv_expert_counter != nullptr) {
                assert(recv_expert_counter->ndim == 1 && "recv_expert_counter must be 1D");
                assert(recv_expert_counter->datatype == mcclInt32 && "recv_expert_counter must be mcclInt32");
                assert(recv_expert_counter->sizes[0] >= static_cast<unsigned int>(ep_group->num_local_experts) &&
                    "recv_expert_counter size must be >= num_local_experts");
                assert(recv_expert_counter->data != nullptr && "recv_expert_counter data must not be null");
            }

            if (recv_expert_counter->tag == MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST) {
                // Fused preprocessing uses atomics; avoid atomics directly into mapped host memory.
                per_expert_counts_device = handle->hybridep.per_expert_counts_tmp;
                copy_per_expert_counts_to_host = true;
            } else {
                per_expert_counts_device = static_cast<int32_t*>(recv_expert_counter->data);
            }
        }

        mccl_ep::hybridep::call_metadata_preprocessing(
            handle->hybridep.global_routing_map,
            handle->hybridep.sparse_to_dense_map,
            handle->hybridep.rdma_to_attn_map,
            handle->hybridep.attn_to_rdma_map,
            handle->hybridep.token_rank_mask,
            handle->hybridep.num_tokens_for_experts,
            handle->hybridep.local_expert_routing_map,
            per_expert_counts_device,
            handle->hybridep.preprocessing_scan_tmp,
            ep_group->node_id,
            ep_group->rank_in_node,
            handle->num_tokens,
            ep_group->hidden,
            nNodes,
            n_ranks_per_node,
            experts_per_rank,
            stream);

        if (copy_per_expert_counts_to_host) {
            MUSA_CHECK(musaMemcpyAsync(
                recv_expert_counter->data,
                per_expert_counts_device,
                static_cast<size_t>(experts_per_rank) * sizeof(int32_t),
                musaMemcpyDeviceToHost,
                stream));
        }

        // Mirror the actual recv-token count to host once; getters can read this cached value.
        MUSA_CHECK(musaMemcpyAsync(
            handle->hybridep.num_tokens_for_experts_host,
            handle->hybridep.num_tokens_for_experts,
            sizeof(*handle->hybridep.num_tokens_for_experts_host),
            musaMemcpyDeviceToHost,
            stream));
    }

    return mcclSuccess;
    }

mcclResult_t mcclEpHandleDestroy(
    mcclEpHandle_t handle
) {
    if (!handle)
        return mcclSuccess;

    if (handle->group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY) {
        tensor_free(handle->group, handle->ll.expert_recv_source_indices);
        tensor_free(handle->group, handle->ll.expert_dispatch_layout);
    } else if (handle->group->config.algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT) {
        if (handle->hybridep.num_tokens_for_experts_host) {
            MUSA_CHECK(musaFreeHost(handle->hybridep.num_tokens_for_experts_host));
            handle->hybridep.num_tokens_for_experts_host = nullptr;
        }
        if (handle->hybridep.owns_preprocessing_block && handle->hybridep.preprocessing_block) {
            handle->group->free_fn(handle->hybridep.preprocessing_block, handle->group->alloc_context);
            handle->hybridep.preprocessing_block = nullptr;
        }
    }

    if (handle->owned_topk_idx != nullptr) {
        tensor_free(handle->group, handle->owned_topk_idx);
        handle->owned_topk_idx = nullptr;
    }
    if (handle->owned_recv_expert_counter != nullptr) {
        tensor_free(handle->group, handle->owned_recv_expert_counter);
        handle->owned_recv_expert_counter = nullptr;
    }

    delete handle;
    return mcclSuccess;
}

    // EP Operations

static mcclResult_t mcclEpDispatchInternal(
    mcclEpHandle_t handle,
    const mcclNDTensor_t* inputs,
    unsigned int num_inputs,
    const mcclNDTensor_t* outputs,
    unsigned int num_outputs,
    const mcclNDTensor_t* local_tensors,
    unsigned int num_local_tensors,
    unsigned int send_only,
    const mcclEpDispatchConfig_t* config,
    musaStream_t stream
) {
        mcclEpGroup_t group = handle->group;
    if (group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY) {
        mcclNDTensor_t x = find_tensor_by_tag(
            inputs, num_inputs, MCCL_EP_TENSOR_TAG_TOKENS
        );
        assert(x != nullptr);
        assert(x->ndim == 2);
        assert(tensor_is_contiguous(x));
        assert(x->datatype == mcclBfloat16);
        assert(x->sizes[0] == handle->num_tokens);
        assert(x->sizes[0] <= group->config.max_dispatch_tokens_per_rank);
        assert(x->sizes[1] % sizeof(int4) == 0);
        assert(x->sizes[1] % 128 == 0);
        assert(x->sizes[1] * mcclTypeSize(x->datatype) == group->config.max_token_bytes);

        // Find and validate output tensors
        mcclNDTensor_t recv_x = find_tensor_by_tag(
            outputs, num_outputs, MCCL_EP_TENSOR_TAG_TOKENS
        );
        mcclNDTensor_t scales = find_tensor_by_tag(
            outputs, num_outputs, MCCL_EP_TENSOR_TAG_SCALES
        );
        assert(recv_x != nullptr);
        assert(recv_x->ndim == 3);
        assert(tensor_is_contiguous(recv_x));
        assert(recv_x->sizes[0] == group->num_local_experts);
        assert(recv_x->sizes[1] == group->nRanks * group->config.max_dispatch_tokens_per_rank);
        assert(recv_x->sizes[2] == group->hidden);

        if (scales != nullptr) {
            constexpr int scale_block_size = 128;
            assert(group->hidden % 512 == 0);
            assert(scales->ndim == 3);
            assert(tensor_is_contiguous(scales));
            assert(scales->datatype == mcclFloat32);
            assert(scales->sizes[0] == group->num_local_experts);
            assert(scales->sizes[1] == group->config.max_dispatch_tokens_per_rank * group->nRanks);
            assert(scales->sizes[2] == group->hidden / scale_block_size);
        }

        mcclNDTensor_t recv_count = find_tensor_by_tag(
            local_tensors, num_local_tensors, MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE
        );

        assert(recv_count != nullptr);
        assert(recv_count->ndim == 1);
        assert(tensor_is_contiguous(recv_count));
        assert(recv_count->datatype == mcclInt32);
        assert(recv_count->sizes[0] == group->num_local_experts);

        const auto& buffer = handle->ll.layout.buffers[handle->ll.buffer_idx];
        auto& next_buffer = handle->ll.layout.buffers[handle->ll.buffer_idx ^= 1];
        const auto next_clean_meta = next_buffer.clean_meta();

        unsigned signal_base = group->num_dispatch_signals;
        const bool is_single_node = !is_internode_available(group);
        auto dispatch_fn = [=](int phases) {
            // Prepare data pointers
            auto* recv_x_data = recv_x->data;
            auto* scales_data = scales ? scales->data : nullptr;
            auto* expert_recv_source_indices_data = static_cast<int*>(handle->ll.expert_recv_source_indices->data);
            auto* expert_dispatch_layout_data = static_cast<int64_t*>(handle->ll.expert_dispatch_layout->data);
            auto* recv_count_data = static_cast<int*>(recv_count->data);
            auto* x_data = x->data;
            auto* topk_idx_data = static_cast<int64_t*>(handle->topk_idx->data);

            const bool use_fp8 = (scales != nullptr);
            const bool round_scale = config != nullptr && config->round_scales;
            const bool use_ue8m0 = false;

            mccl_ep::internode_ll::dispatch(
                x_data,
                topk_idx_data,
                recv_x_data,
                scales_data,
                expert_recv_source_indices_data,
                expert_dispatch_layout_data,
                recv_count_data,
                buffer.dispatch_rdma_send_buffer,
                buffer.dispatch_rdma_recv_data_buffer,
                buffer.dispatch_rdma_recv_count_buffer,
                (reinterpret_cast<uint64_t>(buffer.dispatch_rdma_send_buffer) - reinterpret_cast<uint64_t>(group->rdma_buffer)),
                (reinterpret_cast<uint64_t>(buffer.dispatch_rdma_recv_data_buffer) - reinterpret_cast<uint64_t>(group->rdma_buffer)),
                (reinterpret_cast<uint64_t>(buffer.dispatch_rdma_recv_count_buffer) - reinterpret_cast<uint64_t>(group->rdma_buffer)),
                next_clean_meta.first,
                next_clean_meta.second,
                nullptr, /*recv_send_sizes=*/
                nullptr, /*recv_send_offsets=*/
                handle->num_tokens,
                group->hidden,
                group->config.max_dispatch_tokens_per_rank,
                handle->num_topk,
                group->config.num_experts,
                group->rank,
                group->nRanks,
                use_fp8,
                round_scale,
                use_ue8m0,
                phases,
                is_single_node,
                group->num_mccl_comms,
                group->mccl_dev_comms,
                group->mccl_wins,
                signal_base,
                group->ep_workspace,
                group->device_sm_count,
                stream
            );
        };

        // Execute dispatch with appropriate phase flags
        const int dispatch_phases = send_only ?
            LOW_LATENCY_SEND_PHASE :
            (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE);
        dispatch_fn(dispatch_phases);

        if (send_only) {
            handle->ll.continue_fn = dispatch_fn;
        }
    } else { // HT

        bool is_single_node = !is_internode_available(group);

        assert(num_local_tensors == 0 && "HT dispatch does not accept local_tensors");

        mcclNDTensor_t x = find_tensor_by_tag(inputs, num_inputs, MCCL_EP_TENSOR_TAG_TOKENS);
        mcclNDTensor_t topk_idx = find_tensor_by_tag(inputs, num_inputs, MCCL_EP_TENSOR_TAG_TOPK_IDX);
        mcclNDTensor_t topk_weights = find_tensor_by_tag(inputs, num_inputs, MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS);
        mcclNDTensor_t scales = find_tensor_by_tag(inputs, num_inputs, MCCL_EP_TENSOR_TAG_SCALES);

        assert(x != nullptr);
        assert(x->ndim == 2 && tensor_is_contiguous(x));
        assert(x->sizes[0] == handle->num_tokens);
        assert(x->sizes[0] <= group->config.max_dispatch_tokens_per_rank);
        assert(x->sizes[1] == group->hidden &&
               "HT dispatch token hidden size must match group configuration");

        // For multi-node: copy user buffers to pre-registered staging buffers
        // The staging buffers were allocated and GIN-registered during Group Create
        // This avoids ~60ms GIN registration overhead on the dispatch hot path
        void* token_ptr = x->data;  // Default: use user buffer directly
        if (!is_single_node && handle->hybridep.token_staging_buffer != nullptr) {
            // Copy user tokens to pre-registered staging buffer (D2D copy is ~0.1ms vs ~30ms GIN registration)
            size_t token_size = x->sizes[0] * x->sizes[1] * mcclTypeSize(x->datatype);
            MUSA_CHECK(musaMemcpyAsync(handle->hybridep.token_staging_buffer, x->data, token_size, musaMemcpyDeviceToDevice, stream));
            token_ptr = handle->hybridep.token_staging_buffer;
        }
        // Detect FP8 mode based on datatype
        bool use_fp8 = (x->datatype == mcclFloat8e4m3 || x->datatype == mcclFloat8e5m2);

        // For FP8: copy user scaling factors to pre-registered staging buffer
        float* scales_ptr = use_fp8 ? static_cast<float*>(scales->data) : nullptr;  // Default: use user buffer directly
        if (use_fp8 && !is_single_node && handle->hybridep.scaling_factor_staging_buffer != nullptr) {
            // Copy user scaling factors to pre-registered staging buffer (D2D copy is ~0.1ms vs ~30ms GIN registration)
            size_t scales_size = x->sizes[0] * sizeof(float);  // One scale per token
            MUSA_CHECK(musaMemcpyAsync(handle->hybridep.scaling_factor_staging_buffer, scales->data, scales_size, musaMemcpyDeviceToDevice, stream));
            scales_ptr = handle->hybridep.scaling_factor_staging_buffer;
        }
        if (!use_fp8) {
            assert(x->datatype == mcclBfloat16);
        } else {
            assert(scales != nullptr && "FP8 tokens require scales input");
            assert(scales->ndim == 2 && tensor_is_contiguous(scales));
            assert(scales->datatype == mcclFloat32);
        }

        // HT dispatch kernel uses TMA for token/prob/scaling-factor payloads.
        // Keep these constraints at API-entry to fail fast on unsupported shapes.
        const int experts_per_node = group->num_local_experts * group->lsa_rank_count;
        assert((experts_per_node * static_cast<int>(sizeof(float))) % 16 == 0 &&
               "HT dispatch requires experts_per_node to be multiple of 4 (16B prob TMA alignment)");

        const size_t token_bytes_per_token =
            static_cast<size_t>(group->hidden) * mcclTypeSize(x->datatype);
        assert((token_bytes_per_token % 16) == 0 &&
               "HT dispatch requires token bytes per token to be 16B aligned for TMA");

        if (use_fp8) {
            assert((group->hidden % 128) == 0 &&
                   "HT dispatch FP8 requires hidden_dim multiple of 128");
            assert((((group->hidden / 128) * static_cast<int>(sizeof(float))) % 16) == 0 &&
                   "HT dispatch FP8 requires scaling-factor bytes per token to be 16B aligned");
        }

        // Output tensors
        mcclNDTensor_t recv_topk_weights = find_tensor_by_tag(outputs, num_outputs, MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS);
        mcclNDTensor_t recv_topk_idx = find_tensor_by_tag(outputs, num_outputs, MCCL_EP_TENSOR_TAG_TOPK_IDX);
        const bool expert_major = (handle->layout == MCCL_EP_LAYOUT_EXPERT_MAJOR);
        if (expert_major && !is_single_node) {
            return mcclInvalidUsage;
        }

        // Public HT forward dispatch gets topk_idx from the handle populated by
        // mcclEpCreateHandle/mcclEpUpdateHandle; inputs->topk_weights selects
        // forward mode.  A tagged topk_idx input is accepted for legacy local
        // helper paths but is not part of the public struct.
        bool forward_dispatch = (topk_weights != nullptr);
        if (forward_dispatch && topk_idx == nullptr) {
            topk_idx = handle->topk_idx;
        }

         // Validate topk inputs
        if (forward_dispatch) {
            assert(topk_weights != nullptr);
            assert(topk_idx != nullptr);
            assert(topk_idx->ndim == 2 && tensor_is_contiguous(topk_idx) && topk_idx->datatype == mcclInt64);
            assert(topk_weights->ndim == 2 && tensor_is_contiguous(topk_weights) && topk_weights->datatype == mcclFloat32);
            assert(topk_weights->sizes[0] == handle->num_tokens);
            assert(topk_weights->sizes[1] == handle->num_topk);
        } else {
            assert(topk_weights == nullptr);
            assert(recv_topk_weights == nullptr);
            assert(recv_topk_idx == nullptr);
        }

        /* ===== Convert sparse topk_weights → dense prob (sparse→dense format) ===== */
        // MCCL HT uses sparse format: topk_idx[token][k] = expert_id, topk_weights[token][k] = weight
        // HT uses dense format: prob[token][expert] = weight (0 if not routed)
        float* dense_prob = handle->hybridep.dense_prob_buffer;
        if (forward_dispatch) {
            size_t dense_prob_size = static_cast<size_t>(handle->num_tokens) * group->config.num_experts * sizeof(float);
            MUSA_CHECK(musaMemsetAsync(dense_prob, 0, dense_prob_size, stream));

            mccl_ep::hybridep::sparse_to_dense_prob(
                static_cast<const int64_t*>(topk_idx->data),
                static_cast<const float*>(topk_weights->data),
                dense_prob,
                handle->num_tokens,
                handle->num_topk,
                group->config.num_experts,
                stream);
        }

        /* ===== Build DispatchParams ===== */
        // DispatchParams encapsulates all buffers and metadata needed by HT dispatch kernel:
        //   - Input buffers: attn_input_token, attn_input_prob, attn_input_scaling_factor
        //   - IPC output buffers: expert_output_token_ptrs, expert_output_prob_ptrs (per-rank pointers)
        //   - RDMA staging buffers: rdma_inter_node_group_* (for multi-node only)
        //   - Metadata: sparse_to_dense_map, rdma_to_attn_map, attn_to_rdma_map
        //   - Sync flags: expected_*_flag_value, intra_node_write_completion_flags
        mccl_ep::hybridep::DispatchParams params{};
        params.hidden_dim = group->hidden;
        params.experts_per_rank = group->num_local_experts;
        params.num_ranks_per_node = group->lsa_rank_count;
        params.attn_input_token = token_ptr;
        params.attn_input_prob = forward_dispatch ? dense_prob : nullptr;
        params.attn_input_scaling_factor = use_fp8 ? static_cast<const float*>(scales_ptr) : nullptr;
        // Use HOST pointer arrays - these get copied into the kernel param struct for fast __grid_constant__ access
        params.expert_output_token_ptrs = group->ht_buffers.dispatch_expert_output_token_buffer_ptrs;
        params.expert_output_prob_ptrs = group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs;
        params.expert_output_scaling_factor_ptrs = use_fp8 ? group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs : nullptr;
        params.rdma_to_attn_map = handle->hybridep.rdma_to_attn_map;
        params.attn_to_rdma_map = handle->hybridep.attn_to_rdma_map;
        params.sparse_to_dense_map = handle->hybridep.sparse_to_dense_map;
        group->ht_buffers.host_dispatch_expected_rdma += 1;
        group->ht_buffers.host_dispatch_expected_intra += group->lsa_rank_count;
        params.expected_rdma_flag_value = is_single_node ? 0 : group->ht_buffers.host_dispatch_expected_rdma;
        params.rdma_inter_node_group_flags = is_single_node ? nullptr : group->ht_buffers.rdma_inter_node_group_flags;
        params.expected_intra_node_flag_value = group->ht_buffers.host_dispatch_expected_intra;
        params.intra_node_write_completion_flags = group->ht_buffers.intra_node_write_completion_flags;
        params.dispatch_grid_barrier_counter = group->ht_buffers.dispatch_grid_barrier_counter;
        // Pass device communicators and windows
        params.dcomms = is_single_node ? nullptr : group->gin_config.d_dcomms;
        params.mccl_window = is_single_node ? mcclWindow_t{} : group->gin_config.mccl_window;
        params.num_gin_comms = is_single_node ? 0 : group->gin_config.num_comms;
        params.num_ctx_per_comm = is_single_node ? 0 : group->gin_config.num_ctx_per_comm;
        params.gin_base_ptr = is_single_node ? nullptr : group->gin_config.gin_base_ptr;
        params.signals_base = group->gin_config.signals_base;
        // Use offsets relative to gin_base_ptr
        // All buffers are part of one large registered window
        // Calculate bytes_per_entry for batched staging
        size_t bytes_per_token_entry = group->hidden * sizeof(uint16_t);  // token data
        size_t bytes_per_prob_entry = (group->num_local_experts * group->lsa_rank_count) * sizeof(float);  // prob data
        size_t bytes_per_sf_entry = (group->hidden / 128) * sizeof(float);  // scaling factor (FP8)
        size_t bytes_per_entry = bytes_per_token_entry + bytes_per_prob_entry + bytes_per_sf_entry;

        params.mr_info = {
            .attn_input_token_offset = is_single_node ? 0 : group->gin_config.token_staging_offset,
            .attn_input_prob_offset = is_single_node ? 0 : group->gin_config.dense_prob_offset,
            .attn_input_scaling_factor_offset = is_single_node ? 0 : group->gin_config.scaling_factor_staging_offset,
            // Batched staging parameters (packed layout)
            .rdma_send_staging_offset = is_single_node ? 0 : group->gin_config.rdma_send_staging_offset,
            .rdma_inter_node_group_packed_offset = is_single_node ? 0 : group->gin_config.rdma_inter_node_group_packed_offset,
            .bytes_per_entry = bytes_per_entry,
            .max_tokens_per_dest = static_cast<size_t>(group->config.max_dispatch_tokens_per_rank),
            // Streaming signal parameters
            .signals_tail_base = is_single_node ? 0 : static_cast<unsigned>(group->gin_config.signals_tail_base),
            .num_max_rdma_chunked_send_tokens = is_single_node ? 0 : group->gin_config.num_max_rdma_chunked_send_tokens,
        };
        params.local_rank = group->rank_in_node;
        params.node_rank = group->node_id;
        params.num_tokens_per_rank = handle->num_tokens;

        mccl_ep::hybridep::call_dispatch(
            params,
            group->config.max_dispatch_tokens_per_rank,
            group->nNodes,
            use_fp8,
            forward_dispatch,
            stream
        );
        if (is_single_node) {
            mccl_ep::hybridep::call_intranode_barrier(
                params.intra_node_write_completion_flags,
                params.expected_intra_node_flag_value,
                stream);
        }

        /* ===== Copy IPC staging → caller outputs ===== */
        // HT kernel writes to IPC-mapped buffers (dispatch_expert_output_*_buffer_ptrs)
        // Copy results to user-provided output tensors
        mcclNDTensor_t recv_x = find_tensor_by_tag(outputs, num_outputs, MCCL_EP_TENSOR_TAG_TOKENS);
        int dispatch_output_rows = 0;
        if (recv_x != nullptr) {
            assert(recv_x->ndim == 2 && tensor_is_contiguous(recv_x));
            int actual_recv_tokens = group->max_recv_tokens;
            if (handle->hybridep.num_tokens_for_experts_host != nullptr &&
                *handle->hybridep.num_tokens_for_experts_host >= 0) {
                actual_recv_tokens = *handle->hybridep.num_tokens_for_experts_host;
            }
            if (static_cast<int>(recv_x->sizes[0]) < actual_recv_tokens) {
                return mcclInvalidArgument;
            }
            dispatch_output_rows = actual_recv_tokens;
            if (expert_major) {
                if (forward_dispatch) {
                    if (recv_topk_weights == nullptr || recv_topk_idx != nullptr) {
                        return mcclInvalidArgument;
                    }
                    assert(recv_topk_weights->ndim == 1 && tensor_is_contiguous(recv_topk_weights));
                    assert(recv_topk_weights->datatype == mcclFloat32);
                    if (static_cast<int>(recv_topk_weights->sizes[0]) < dispatch_output_rows) {
                        return mcclInvalidArgument;
                    }
                }
                mccl_ep::hybridep::pack_expert_major_dispatch_output(
                    group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[group->rank_in_node],
                    recv_x->data,
                    forward_dispatch ?
                        group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs[group->rank_in_node] :
                        nullptr,
                    (forward_dispatch && recv_topk_weights != nullptr) ?
                        static_cast<float*>(recv_topk_weights->data) : nullptr,
                    handle->hybridep.local_expert_routing_map,
                    handle->hybridep.expert_token_offsets,
                    handle->hybridep.per_expert_counts_tmp,
                    group->max_recv_tokens,
                    dispatch_output_rows,
                    static_cast<int>(recv_x->sizes[1] * mcclTypeSize(recv_x->datatype)),
                    group->num_local_experts,
                    experts_per_node,
                    group->rank_in_node,
                    stream);
            } else {
                size_t copy_size = static_cast<size_t>(dispatch_output_rows) *
                    recv_x->sizes[1] * mcclTypeSize(recv_x->datatype);

                MUSA_CHECK(musaMemcpyAsync(recv_x->data,
                    group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[group->rank_in_node],
                    copy_size,
                    musaMemcpyDeviceToDevice,
                    stream));
            }
        }

        /* ===== Convert dense output → sparse format ===== */
        if (forward_dispatch) {
            if (expert_major) {
                assert(recv_topk_weights != nullptr && recv_topk_idx == nullptr);
            } else {
            // Convert outputs - both recv_topk_weights and recv_topk_idx must be provided together
            if (recv_topk_weights != nullptr && recv_topk_idx != nullptr) {
                // Validate formats for both outputs
            assert(recv_topk_weights->ndim == 2 && tensor_is_contiguous(recv_topk_weights));
            assert(recv_topk_weights->datatype == mcclFloat32);
            assert(recv_topk_idx->ndim == 2 && tensor_is_contiguous(recv_topk_idx));
            assert(recv_topk_idx->datatype == mcclInt64);
            assert(recv_topk_weights->sizes[0] == recv_topk_idx->sizes[0]);

            int num_recv_tokens = std::min<int>(
                static_cast<int>(recv_topk_weights->sizes[0]), group->max_recv_tokens);
            int experts_per_node = group->num_local_experts * group->lsa_rank_count;

            if (static_cast<int>(recv_topk_weights->sizes[0]) > num_recv_tokens) {
                size_t valid_weight_bytes =
                    static_cast<size_t>(num_recv_tokens) * handle->num_topk * sizeof(float);
                size_t tail_weight_bytes =
                    (static_cast<size_t>(recv_topk_weights->sizes[0]) - num_recv_tokens) *
                    handle->num_topk * sizeof(float);
                MUSA_CHECK(musaMemsetAsync(
                    static_cast<uint8_t*>(recv_topk_weights->data) + valid_weight_bytes,
                    0, tail_weight_bytes, stream));

                size_t valid_idx_bytes =
                    static_cast<size_t>(num_recv_tokens) * handle->num_topk * sizeof(int64_t);
                size_t tail_idx_bytes =
                    (static_cast<size_t>(recv_topk_idx->sizes[0]) - num_recv_tokens) *
                    handle->num_topk * sizeof(int64_t);
                MUSA_CHECK(musaMemsetAsync(
                    static_cast<uint8_t*>(recv_topk_idx->data) + valid_idx_bytes,
                    0xFF, tail_idx_bytes, stream));
            }

            mccl_ep::hybridep::dense_to_sparse_prob(
                group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs[group->rank_in_node],
                handle->hybridep.local_expert_routing_map,
                static_cast<float*>(recv_topk_weights->data),
                static_cast<int64_t*>(recv_topk_idx->data),
                num_recv_tokens,
                handle->num_topk,
                group->num_local_experts,
                experts_per_node,
                group->rank_in_node,
                stream);
             } else {
                 // Both outputs must be provided together or neither
                 assert(recv_topk_weights == nullptr && recv_topk_idx == nullptr);
             }
            }
        }

        // Copy FP8 scales output
        if (use_fp8) {
            mcclNDTensor_t recv_scales = find_tensor_by_tag(outputs, num_outputs, MCCL_EP_TENSOR_TAG_SCALES);
            if (recv_scales != nullptr) {
                assert(recv_scales->ndim == 2 && tensor_is_contiguous(recv_scales));
                size_t copy_size = static_cast<size_t>(recv_scales->sizes[0]) * recv_scales->sizes[1] * mcclTypeSize(recv_scales->datatype);

                MUSA_CHECK(musaMemcpyAsync(recv_scales->data,
                    group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs[group->rank_in_node],
                    copy_size,
                    musaMemcpyDeviceToDevice,
                    stream));
            }
        }
    }
    return mcclSuccess;
}

static mcclResult_t mcclEpCombineInternal(
    mcclEpHandle_t handle,
    const mcclNDTensor_t* inputs,
    unsigned int num_inputs,
    const mcclNDTensor_t* outputs,
    unsigned int num_outputs,
    const mcclNDTensor_t* local_tensors,
    unsigned int num_local_tensors,
    unsigned int send_only,
    const mcclEpCombineConfig_t* config,
    musaStream_t stream
) {
    if (handle->group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY) {
        // Find and validate input tensors
        mcclNDTensor_t x = find_tensor_by_tag(
            inputs, num_inputs, MCCL_EP_TENSOR_TAG_TOKENS
        );
            assert(x != nullptr);

        mcclNDTensor_t topk_idx = handle->topk_idx;
        mcclNDTensor_t src_info = handle->ll.expert_recv_source_indices;
        mcclNDTensor_t layout_range = handle->ll.expert_dispatch_layout;

        // Find and validate local tensors
        mcclNDTensor_t topk_weights = find_tensor_by_tag(
            local_tensors, num_local_tensors, MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS
        );
            assert(topk_weights != nullptr);

        // Extract configuration values
        const int num_experts = handle->group->config.num_experts;
        const int num_ranks = handle->group->nRanks;
        const int num_max_dispatch_tokens_per_rank = handle->group->config.max_dispatch_tokens_per_rank;

        // Validate input tensor x
        assert(x->ndim == 3);
        assert(tensor_is_contiguous(x));
        assert(x->datatype == mcclBfloat16);
            assert(x->sizes[0] == num_experts / num_ranks);
            assert(x->sizes[1] == num_ranks * num_max_dispatch_tokens_per_rank);
        assert(x->sizes[2] % sizeof(int4) == 0);
        assert(x->sizes[2] % 128 == 0);

            // Validate topk_idx tensor
        assert(topk_idx->ndim == 2);
        assert(tensor_is_contiguous(topk_idx));
        assert(topk_idx->datatype == mcclInt64);

            // Validate src_info tensor
        assert(src_info->ndim == 2);
        assert(tensor_is_contiguous(src_info));
        assert(src_info->datatype == mcclInt32);
        assert(x->sizes[0] == src_info->sizes[0]);

            // Validate topk_weights tensor
        assert(topk_weights->ndim == 2);
        assert(tensor_is_contiguous(topk_weights));
        assert(topk_weights->sizes[0] == topk_idx->sizes[0]);
        assert(topk_weights->sizes[1] == topk_idx->sizes[1]);
        assert(topk_weights->datatype == mcclFloat32);
        assert(topk_weights->sizes[0] <= num_max_dispatch_tokens_per_rank);

        // Extract dimensions
        const int hidden = static_cast<int>(x->sizes[2]);
        const int num_topk = static_cast<int>(topk_weights->sizes[1]);
        const int num_combined_tokens = static_cast<int>(topk_weights->sizes[0]);

        // Manage double-buffering
        const auto& buffer = handle->ll.layout.buffers[handle->ll.buffer_idx];
        auto& next_buffer = handle->ll.layout.buffers[handle->ll.buffer_idx ^= 1];
        const auto next_clean_meta = next_buffer.clean_meta();

        // Validate buffer layout
        assert(handle->ll.layout.total_bytes <= handle->group->config.rdma_buffer_size);

        // Find and validate output tensor
        mcclNDTensor_t out = find_tensor_by_tag(
            outputs, num_outputs, MCCL_EP_TENSOR_TAG_TOKENS
        );

        assert(out != nullptr);
        assert(out->ndim == 2);
        assert(tensor_is_contiguous(out));
        assert(out->sizes[0] == num_combined_tokens);
        assert(out->sizes[1] == hidden);
        assert(out->datatype == x->datatype);

        // Define combine lambda
        // LL reserves two GIN signal ranges in mcclEpCreateGroup:
        //   combine:  [0, num_dispatch_signals)
        //   dispatch: [num_dispatch_signals, 2 * num_dispatch_signals)
        // Combine signal IDs are indexed by global expert id, so the whole first
        // range must remain available regardless of the RDMA data buffer index.
        unsigned signal_base = 0;
        auto combine_fn = [=](int phases) {
            // Prepare data pointers
            auto* out_data = out->data;
            auto* x_data = x->data;
            auto* topk_idx_data = static_cast<int64_t*>(topk_idx->data);
            auto* topk_weights_data = static_cast<float*>(topk_weights->data);
            auto* src_info_data = static_cast<int*>(src_info->data);
            auto* layout_range_data = static_cast<int64_t*>(layout_range->data);

            const bool use_fp8 = handle->use_fp8;
            const bool zero_copy = false;

            mccl_ep::internode_ll::combine(
                x_data,
                src_info_data,
                layout_range_data,
                topk_idx_data,
                topk_weights_data,
                out_data,
                buffer.combine_rdma_send_buffer,
                buffer.combine_rdma_recv_data_buffer,
                buffer.combine_rdma_recv_flag_buffer,
                (reinterpret_cast<uint64_t>(buffer.combine_rdma_send_buffer) - reinterpret_cast<uint64_t>(handle->group->rdma_buffer)),
                (reinterpret_cast<uint64_t>(buffer.combine_rdma_recv_data_buffer) - reinterpret_cast<uint64_t>(handle->group->rdma_buffer)),
                (reinterpret_cast<uint64_t>(buffer.combine_rdma_recv_flag_buffer) - reinterpret_cast<uint64_t>(handle->group->rdma_buffer)),
                next_clean_meta.first,
                next_clean_meta.second,
                nullptr, /*recv_topk_idx=*/
                num_combined_tokens,
                hidden,
                num_max_dispatch_tokens_per_rank,
                num_topk,
                num_experts,
                handle->group->rank,
                handle->group->nRanks,
                use_fp8,
                phases,
                zero_copy,
                handle->group->num_mccl_comms,
                handle->group->mccl_dev_comms,
                handle->group->mccl_wins,
                signal_base,
                handle->group->ep_workspace,
                handle->group->device_sm_count,
                stream
            );
        };

        // Execute combine with appropriate phase flags
        const int combine_phases = send_only ?
            LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE);
        combine_fn(combine_phases);

        if (send_only) {
                handle->ll.continue_fn = combine_fn;
            }
    } else if (handle->group->config.algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT) {
        // ===== HT mode =====
        // Combine: gather expert outputs back to original token positions
        // Forward combine: just tokens (inference)
        // Backward combine: tokens + gradients (training, topk_weights provided)
        mcclEpGroup_t group = handle->group;
        bool is_single_node = !is_internode_available(group);
        const bool expert_major = (handle->layout == MCCL_EP_LAYOUT_EXPERT_MAJOR);
        if (expert_major && (!is_single_node || send_only)) {
            return mcclInvalidUsage;
        }
             //assert(is_single_node && "HT mode only supports single-node");

        /* ===== Inputs validation ===== */
        mcclNDTensor_t x = find_tensor_by_tag(inputs, num_inputs, MCCL_EP_TENSOR_TAG_TOKENS);
        assert(x != nullptr);
        assert(x->ndim == 2 && tensor_is_contiguous(x));
        assert(x->datatype == mcclBfloat16); // HT combine only supports BF16

        // Get dimensions from input tensor
        auto num_tokens = static_cast<int>(x->sizes[0]);
        auto hidden = static_cast<int>(x->sizes[1]);

        // Validate int4 alignment for TMA
        assert((hidden * mcclTypeSize(x->datatype)) % sizeof(int4) == 0);

        // Number of tokens to combine back (original token count from this rank)
        auto num_combined_tokens = handle->num_tokens;

        // Top-k checks (for backward mode)
        int num_topk = 0;
        mcclNDTensor_t topk_weights = find_tensor_by_tag(inputs, num_inputs, MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS);
        mcclNDTensor_t combined_topk_weights = find_tensor_by_tag(outputs, num_outputs, MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS);

        // Determine if this is backward mode (topk_weights provided = backward combine)
        bool backward_combine = (topk_weights != nullptr);

        if (backward_combine) {
            if (expert_major) {
                assert(topk_weights->ndim == 1 && tensor_is_contiguous(topk_weights));
                assert(topk_weights->datatype == mcclFloat32);
                num_topk = handle->num_topk;
            } else {
                assert(topk_weights->ndim == 2 && tensor_is_contiguous(topk_weights));
                assert(topk_weights->datatype == mcclFloat32);
                num_topk = static_cast<int>(topk_weights->sizes[1]);
            }

            assert(combined_topk_weights != nullptr);
            assert(combined_topk_weights->ndim == 2 && tensor_is_contiguous(combined_topk_weights));
            assert(combined_topk_weights->sizes[0] == num_combined_tokens);
            assert(combined_topk_weights->sizes[1] == num_topk);
            assert(combined_topk_weights->datatype == mcclFloat32);
        }

        // HT combine doesn't use local tensors, so hybridep should not use local tensors either
        assert(num_local_tensors == 0);

        /* ===== Output tensors ===== */
        mcclNDTensor_t combined_x = find_tensor_by_tag(outputs, num_outputs, MCCL_EP_TENSOR_TAG_TOKENS);
        assert(combined_x != nullptr);
        assert(combined_x->ndim == 2 && tensor_is_contiguous(combined_x));
        assert(combined_x->sizes[0] == num_combined_tokens); // Output should match original token count
        assert(combined_x->sizes[1] == hidden);              // Should match input hidden dimension

        /* ===== Copy input to IPC staging buffers ===== */
        // Expert MLP output needs to be in IPC buffer so other ranks can read it
        int num_token_rows_to_stage = std::min(num_tokens, group->max_recv_tokens);
        size_t token_copy_size = static_cast<size_t>(num_token_rows_to_stage) * hidden * sizeof(uint16_t); // BF16 = uint16_t
        MUSA_CHECK(musaMemcpyAsync(
            group->ht_buffers.expert_input_token,
            x->data,
            token_copy_size,
            musaMemcpyDeviceToDevice,
            stream));

        /* ===== Convert sparse topk_weights to dense prob for backward combine ===== */
        // For backward combine, convert sparse input weights to dense format for HT kernel
        if (backward_combine && expert_major) {
            MUSA_CHECK(musaMemcpyAsync(
                group->ht_buffers.combine_expert_input_prob_buffer_ptrs[group->rank_in_node],
                topk_weights->data,
                static_cast<size_t>(num_token_rows_to_stage) * sizeof(float),
                musaMemcpyDeviceToDevice,
                stream));
        } else if (backward_combine) {
            int experts_per_node = group->num_local_experts * group->lsa_rank_count;
            size_t dense_prob_size = static_cast<size_t>(num_tokens) * experts_per_node * sizeof(float);

            // Zero-initialize the dense prob buffer before scattering
            MUSA_CHECK(musaMemsetAsync(
                group->ht_buffers.combine_expert_input_prob_buffer_ptrs[group->rank_in_node],
                0, dense_prob_size, stream));

            // Convert sparse [num_tokens, topk] to dense [num_tokens, experts_per_node]
            // Uses local_expert_routing_map to determine expert positions (matches dispatch output order)
            mccl_ep::hybridep::sparse_to_dense_prob_combine(
                static_cast<const float*>(topk_weights->data),
                handle->hybridep.local_expert_routing_map,
                group->ht_buffers.combine_expert_input_prob_buffer_ptrs[group->rank_in_node],
                num_tokens,
                num_topk,
                group->num_local_experts, // experts_per_rank
                experts_per_node,
                group->rank_in_node,
                stream);
        }

        if (expert_major) {
            group->ht_buffers.host_combine_expected_intra += group->lsa_rank_count;
            mccl_ep::hybridep::call_intranode_barrier(
                group->ht_buffers.combine_intra_node_write_completion_flags,
                group->ht_buffers.host_combine_expected_intra,
                stream);
            mccl_ep::hybridep::combine_expert_major_single_node(
                group->ht_buffers.combine_expert_input_token_buffer_ptrs,
                backward_combine ? group->ht_buffers.combine_expert_input_prob_buffer_ptrs : nullptr,
                static_cast<const int64_t*>(handle->topk_idx->data),
                handle->hybridep.global_routing_map,
                combined_x->data,
                backward_combine ? static_cast<float*>(combined_topk_weights->data) : nullptr,
                num_combined_tokens,
                handle->num_topk,
                hidden,
                group->lsa_rank_count,
                group->rank_in_node,
                group->num_local_experts,
                (group->config.num_experts + 7) / 8,
                handle->hybridep.dispatch_output_per_expert_alignment,
                stream);
            handle->cached_mode = true;
            return mcclSuccess;
        }

        // Use pre-allocated dense prob buffer for backward combine
        float* dense_output_prob = handle->hybridep.dense_prob_buffer;
        if (backward_combine) {
            size_t dense_output_prob_size = static_cast<size_t>(num_combined_tokens) * group->config.num_experts * sizeof(float);
            MUSA_CHECK(musaMemsetAsync(dense_output_prob, 0, dense_output_prob_size, stream));
        }

        /* ===== Build CombineParams ===== */
        // CombineParams encapsulates all buffers and metadata needed by HT combine kernel:
        //   - IPC input buffers: expert_input_token_ptrs, expert_input_prob_ptrs (per-rank pointers)
        //   - Output buffers: attn_output_token, attn_output_prob (user-provided)
        //   - RDMA buffers: rdma_intra_node_red_*, combine_rdma_inter_node_group_* (for multi-node)
        //   - Metadata: sparse_to_dense_map, rdma_to_attn_map, attn_to_rdma_map, local_expert_routing_map
        //   - Sync flags: combine_expected_*_flag_value, combine_intra_node_write_completion_flags
        mccl_ep::hybridep::CombineParams params;
        params.hidden_dim = group->hidden;
        params.experts_per_rank = group->num_local_experts;
        params.num_ranks_per_node = group->lsa_rank_count;
        // Use HOST pointer arrays - these get copied into the kernel param struct for fast __grid_constant__ access
        params.expert_input_token_ptrs = group->ht_buffers.combine_expert_input_token_buffer_ptrs;
        params.expert_input_prob_ptrs = backward_combine ? group->ht_buffers.combine_expert_input_prob_buffer_ptrs : nullptr;
        params.attn_output_token = combined_x->data;
        params.attn_output_prob = backward_combine ? dense_output_prob : nullptr;
        params.rdma_intra_node_red_token = is_single_node ? nullptr : group->ht_buffers.rdma_intra_node_red_token;
        params.rdma_intra_node_red_prob = (!is_single_node && backward_combine) ? group->ht_buffers.rdma_intra_node_red_prob : nullptr;
        params.combine_rdma_inter_node_group_token = is_single_node ? nullptr : group->ht_buffers.combine_rdma_inter_node_group_token;
        params.combine_rdma_inter_node_group_prob = (!is_single_node && backward_combine) ? group->ht_buffers.combine_rdma_inter_node_group_prob : nullptr;
        params.sparse_to_dense_map = handle->hybridep.sparse_to_dense_map;
        params.rdma_to_attn_map = handle->hybridep.rdma_to_attn_map;
        params.attn_to_rdma_map = handle->hybridep.attn_to_rdma_map;
        params.local_expert_routing_map = handle->hybridep.local_expert_routing_map;
        group->ht_buffers.host_combine_expected_rdma += 1;
        group->ht_buffers.host_combine_expected_intra += group->lsa_rank_count;
        params.combine_expected_rdma_flag_value = is_single_node ? 0 : group->ht_buffers.host_combine_expected_rdma;
        params.combine_rdma_inter_node_group_flags = is_single_node ? nullptr : group->ht_buffers.combine_rdma_inter_node_group_flags;
        params.combine_expected_intra_node_flag_value = group->ht_buffers.host_combine_expected_intra;
        params.combine_intra_node_write_completion_flags = group->ht_buffers.combine_intra_node_write_completion_flags;
        // Pass device communicators and windows
        params.dcomms = is_single_node ? nullptr : group->gin_config.d_dcomms;
        params.mccl_window = is_single_node ? mcclWindow_t{} : group->gin_config.mccl_window;
        params.num_gin_comms = is_single_node ? 0 : group->gin_config.num_comms;
        params.num_ctx_per_comm = is_single_node ? 0 : group->gin_config.num_ctx_per_comm;
        params.gin_base_ptr = is_single_node ? nullptr : group->gin_config.gin_base_ptr;
        params.signals_base = group->gin_config.signals_base;
        params.combine_signal_offset = group->gin_config.combine_signal_offset;
        // Use offsets relative to gin_base_ptr
        params.mr_info = {
            .rdma_intra_node_red_token_offset = is_single_node ? 0 : group->gin_config.rdma_intra_node_red_token_offset,
            .combine_rdma_inter_node_group_token_offset = is_single_node ? 0 : group->gin_config.combine_rdma_inter_node_group_token_offset,
            .rdma_intra_node_red_prob_offset = is_single_node ? 0 : group->gin_config.rdma_intra_node_red_prob_offset,
            .combine_rdma_inter_node_group_prob_offset = is_single_node ? 0 : group->gin_config.combine_rdma_inter_node_group_prob_offset,
        };
        params.local_rank = group->rank_in_node;
        params.node_rank = group->node_id;
        params.num_tokens_per_rank = num_combined_tokens;
        params.num_recv_tokens = num_tokens;

        /* ===== Call combine kernel ===== */
        mccl_ep::hybridep::call_intranode_barrier(
            params.combine_intra_node_write_completion_flags,
            params.combine_expected_intra_node_flag_value,
            stream);
        mccl_ep::hybridep::call_combine(
            params,
            group->config.max_dispatch_tokens_per_rank, // max_dispatch_tokens_per_rank
            group->nNodes, // num_nodes (RDMA domain size)
            backward_combine, // backward mode flag
            stream
        );
        /* ===== Convert dense output prob to sparse format ===== */
        // For backward combine, convert kernel's dense output to sparse format
        // HT outputs dense [num_tokens, num_experts], MCCL expects sparse [num_tokens, topk]
        if (backward_combine && combined_topk_weights != nullptr) {
            mccl_ep::hybridep::dense_to_sparse_prob_combine(
                dense_output_prob,
                handle->hybridep.global_routing_map + (num_combined_tokens * ((group->config.num_experts + 7) / 8))*group->rank,
                static_cast<float*>(combined_topk_weights->data),
                nullptr,  // No need to output topk_idx for combine
                num_combined_tokens,
                num_topk,
                group->config.num_experts,
                stream);
        }

        handle->cached_mode = true;
    }

    return mcclSuccess;
}

mcclResult_t mcclEpHandleMemSize(
    mcclEpGroup_t ep_group,
    mcclEpLayout_t layout,
    const mcclEpHandleConfig_t* config,
    size_t* size_out,
    int num_topk
) {
    if (ep_group == nullptr || size_out == nullptr) return mcclInvalidArgument;
    if (config != nullptr &&
        (config->size != sizeof(mcclEpHandleConfig_t) || config->magic != MCCL_EP_MAGIC)) {
        return mcclInvalidArgument;
    }
    if (layout == MCCL_EP_LAYOUT_UNSET || num_topk <= 0) return mcclInvalidArgument;

    if (ep_group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY) {
        if (layout != MCCL_EP_LAYOUT_EXPERT_MAJOR && layout != MCCL_EP_LAYOUT_RANK_MAJOR) {
            return mcclInvalidUsage;
        }
        *size_out = ll_handle_mem_size(ep_group);
    } else if (ep_group->config.algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT) {
        if (layout != MCCL_EP_LAYOUT_FLAT && layout != MCCL_EP_LAYOUT_EXPERT_MAJOR) {
            return mcclInvalidUsage;
        }
        *size_out = ht_handle_mem_size(ep_group, layout, num_topk);
    } else {
        return mcclInvalidUsage;
    }
    return mcclSuccess;
}

mcclResult_t mcclEpInitHandle(
    mcclEpHandle_t* handle,
    mcclEpGroup_t ep_group,
    mcclEpLayout_t layout,
    const mcclEpHandleConfig_t* config,
    int num_topk,
    const mcclEpTensor_t* handle_mem
) {
    if (handle == nullptr || ep_group == nullptr) return mcclInvalidArgument;
    if (config != nullptr &&
        (config->size != sizeof(mcclEpHandleConfig_t) || config->magic != MCCL_EP_MAGIC)) {
        return mcclInvalidArgument;
    }
    if (layout == MCCL_EP_LAYOUT_UNSET || num_topk <= 0) return mcclInvalidArgument;

    *handle = nullptr;
    mcclEpHandle_t h = new mcclEpHandle();
    h->group = ep_group;
    h->layout = layout;
    h->use_fp8 = config != nullptr ? (config->use_fp8 != 0) : (ep_group->config.use_fp8 != 0);
    h->num_topk = num_topk;

    if (ep_group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY) {
        if (layout != MCCL_EP_LAYOUT_EXPERT_MAJOR && layout != MCCL_EP_LAYOUT_RANK_MAJOR) {
            delete h;
            return mcclInvalidUsage;
        }

        const size_t required_size = ll_handle_mem_size(ep_group);
        char* base = nullptr;
        if (handle_mem != nullptr) {
            if (!ep_tensor_present(handle_mem) || handle_mem->ndim != 1 ||
                handle_mem->datatype != mcclUint8 || handle_mem->sizes == nullptr ||
                handle_mem->sizes[0] < required_size) {
                delete h;
                return mcclInvalidArgument;
            }
            base = static_cast<char*>(handle_mem->data);
        }

        const size_t recv_src_size = ep_align256(
            static_cast<size_t>(ep_group->num_local_experts) *
            ep_group->nRanks *
            ep_group->config.max_dispatch_tokens_per_rank *
            sizeof(int32_t));
        mcclResult_t res = mcclEpTensorCreate(
            ep_group, &h->ll.expert_recv_source_indices, 2, mcclInt32,
            MCCL_EP_TENSOR_TAG_NONE, base,
            static_cast<unsigned int>(ep_group->num_local_experts),
            static_cast<unsigned int>(ep_group->nRanks * ep_group->config.max_dispatch_tokens_per_rank));
        if (res != mcclSuccess) {
            delete h;
            return res;
        }
        res = mcclEpTensorCreate(
            ep_group, &h->ll.expert_dispatch_layout, 2, mcclInt64,
            MCCL_EP_TENSOR_TAG_NONE, base != nullptr ? base + recv_src_size : nullptr,
            static_cast<unsigned int>(ep_group->num_local_experts),
            static_cast<unsigned int>(ep_group->nRanks));
        if (res != mcclSuccess) {
            tensor_free(ep_group, h->ll.expert_recv_source_indices);
            delete h;
            return res;
        }

        assert((ep_group->config.max_dispatch_tokens_per_rank * h->group->num_local_experts) % 4 == 0 &&
               "TMA requires the number of tokens to be multiple of 4");
        h->ll.layout = mccl_ep::LowLatencyLayout(
            h->group->rdma_buffer, h->group->config.max_dispatch_tokens_per_rank,
            h->group->hidden, h->group->nRanks, h->group->config.num_experts);
        assert(h->ll.layout.total_bytes <= h->group->config.rdma_buffer_size);
    } else if (ep_group->config.algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT) {
        if (layout != MCCL_EP_LAYOUT_FLAT && layout != MCCL_EP_LAYOUT_EXPERT_MAJOR) {
            delete h;
            return mcclInvalidUsage;
        }
        const size_t em_align = (layout == MCCL_EP_LAYOUT_EXPERT_MAJOR &&
                                 config != nullptr &&
                                 config->dispatch_output_per_expert_alignment > 1) ?
            config->dispatch_output_per_expert_alignment : 1;
        if ((em_align & (em_align - 1)) != 0) {
            delete h;
            return mcclInvalidArgument;
        }
        assert(ep_group->config.max_dispatch_tokens_per_rank > 0 && "HT requires max_dispatch_tokens_per_rank > 0");

        const HtHandleBlockLayout L = HtHandleBlockLayout::compute(ep_group, layout, num_topk);
        if (handle_mem != nullptr) {
            if (!ep_tensor_present(handle_mem) || handle_mem->ndim != 1 ||
                handle_mem->datatype != mcclUint8 || handle_mem->sizes == nullptr ||
                handle_mem->sizes[0] < L.total) {
                delete h;
                return mcclInvalidArgument;
            }
            h->hybridep.preprocessing_block = handle_mem->data;
            h->hybridep.owns_preprocessing_block = false;
        } else {
            MUSA_CHECK(ep_group->alloc_fn(
                &h->hybridep.preprocessing_block, L.total, ep_group->alloc_context));
            h->hybridep.owns_preprocessing_block = true;
        }
        h->hybridep.preprocessing_zero_region_size = L.zero_region;
        h->hybridep.preprocessing_s2d_size = L.sz_s2d;

        char* ptr = static_cast<char*>(h->hybridep.preprocessing_block);
        size_t offset = 0;
        h->hybridep.global_routing_map = reinterpret_cast<uint8_t*>(ptr + offset);
        offset += L.sz_routing;
        h->hybridep.rdma_to_attn_map = reinterpret_cast<bool*>(ptr + offset);
        offset += L.sz_r2a;
        h->hybridep.attn_to_rdma_map = (ep_group->nNodes > 1) ? reinterpret_cast<bool*>(ptr + offset) : nullptr;
        offset += L.sz_a2r;
        h->hybridep.local_expert_routing_map = reinterpret_cast<bool*>(ptr + offset);
        offset += L.sz_ler;
        h->hybridep.num_tokens_for_experts = reinterpret_cast<int32_t*>(ptr + offset);
        offset += L.sz_ntfe;
        h->hybridep.sparse_to_dense_map = reinterpret_cast<int32_t*>(ptr + offset);
        offset += L.sz_s2d;
        h->hybridep.token_rank_mask = reinterpret_cast<uint8_t*>(ptr + offset);
        offset += L.sz_rank_mask;
        h->hybridep.preprocessing_scan_tmp = reinterpret_cast<void*>(ptr + offset);
        offset += L.sz_scan_tmp;
        if (!is_internode_available(ep_group)) {
            h->hybridep.dense_prob_buffer = reinterpret_cast<float*>(ptr + offset);
            offset += L.sz_prob;
        } else {
            h->hybridep.dense_prob_buffer = ep_group->ht_buffers.dense_prob_buffer;
        }
        h->hybridep.per_expert_counts_tmp = reinterpret_cast<int32_t*>(ptr + offset);
        offset += L.sz_per_expert_counts_tmp;
        h->hybridep.per_expert_counts_active = (L.sz_pec_active > 0) ?
            reinterpret_cast<int32_t*>(ptr + offset) : nullptr;
        offset += L.sz_pec_active;
        h->hybridep.expert_token_offsets = (L.sz_eto > 0) ?
            reinterpret_cast<int64_t*>(ptr + offset) : nullptr;
        offset += L.sz_eto;
        h->hybridep.expert_major_sparse_to_dense_map = (L.sz_em_s2d > 0) ?
            reinterpret_cast<int32_t*>(ptr + offset) : nullptr;
        offset += L.sz_em_s2d;
        h->hybridep.dispatch_output_per_expert_alignment = em_align;
        (void)offset;

        if (is_internode_available(ep_group)) {
            h->hybridep.token_staging_buffer = ep_group->ht_buffers.token_staging_buffer;
            h->hybridep.scaling_factor_staging_buffer = ep_group->ht_buffers.scaling_factor_staging_buffer;
        } else {
            h->hybridep.token_staging_buffer = nullptr;
            h->hybridep.scaling_factor_staging_buffer = nullptr;
        }

        MUSA_CHECK(musaHostAlloc(
            reinterpret_cast<void**>(&h->hybridep.num_tokens_for_experts_host),
            sizeof(int32_t),
            musaHostAllocDefault));
        *h->hybridep.num_tokens_for_experts_host = -1;
    } else {
        delete h;
        return mcclInvalidUsage;
    }

    *handle = h;
    return mcclSuccess;
}

mcclResult_t mcclEpUpdateHandle(
    mcclEpHandle_t handle,
    const mcclEpTensor_t* topk_idx,
    const mcclEpLayoutInfo_t* layout_info,
    musaStream_t stream
) {
    if (handle == nullptr || !ep_tensor_present(topk_idx) ||
        topk_idx->ndim != 2 || topk_idx->datatype != mcclInt64 ||
        topk_idx->sizes == nullptr) {
        return mcclInvalidArgument;
    }
    if (layout_info != nullptr &&
        (layout_info->size != sizeof(mcclEpLayoutInfo_t) || layout_info->magic != MCCL_EP_MAGIC)) {
        return mcclInvalidArgument;
    }

    mcclEpGroup_t ep_group = handle->group;
    if (ep_group == nullptr) return mcclInvalidArgument;

    mcclNDTensor_t new_topk_idx = make_owned_tensor_view(MCCL_EP_TENSOR_TAG_TOPK_IDX, topk_idx);
    mcclNDTensor_t new_recv_expert_counter = nullptr;
    if (layout_info != nullptr && ep_tensor_present(layout_info->expert_counters)) {
        new_recv_expert_counter = make_owned_tensor_view(
            counter_tensor_tag(layout_info->expert_counters), layout_info->expert_counters);
    }

    if (handle->owned_topk_idx != nullptr) tensor_free(ep_group, handle->owned_topk_idx);
    if (handle->owned_recv_expert_counter != nullptr) tensor_free(ep_group, handle->owned_recv_expert_counter);
    handle->owned_topk_idx = new_topk_idx;
    handle->owned_recv_expert_counter = new_recv_expert_counter;
    handle->topk_idx = new_topk_idx;
    handle->num_tokens = static_cast<int>(new_topk_idx->sizes[0]);
    const int new_num_topk = static_cast<int>(new_topk_idx->sizes[1]);
    if (handle->num_topk > 0 && handle->num_topk != new_num_topk) return mcclInvalidArgument;
    handle->num_topk = new_num_topk;
    handle->cached_mode = false;

    if (ep_group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY) {
        return mcclSuccess;
    }
    if (ep_group->config.algorithm != MCCL_EP_ALGO_HIGH_THROUGHPUT ||
        handle->hybridep.preprocessing_block == nullptr) {
        return mcclInvalidUsage;
    }
    assert(handle->num_tokens <= static_cast<int>(ep_group->config.max_dispatch_tokens_per_rank) &&
           "Token count exceeds HT buffer capacity");

    mcclNDTensor_t recv_expert_counter = new_recv_expert_counter;
    const bool expert_major = (handle->layout == MCCL_EP_LAYOUT_EXPERT_MAJOR);
    const mcclEpTensor_t* recv_expert_offsets_tensor =
        (layout_info != nullptr && ep_tensor_present(layout_info->expert_offsets)) ?
        layout_info->expert_offsets : nullptr;
    const mcclEpTensor_t* recv_total_counter_tensor =
        (layout_info != nullptr && ep_tensor_present(layout_info->recv_total_counter)) ?
        layout_info->recv_total_counter : nullptr;
    auto check_int32_or_int64 = [](const mcclEpTensor_t* t, const char* name, size_t min_size) {
        assert(t != nullptr && t->ndim == 1 && t->sizes != nullptr && t->data != nullptr);
        assert((t->datatype == mcclInt32 || t->datatype == mcclInt64) &&
               "layout_info integer outputs must be mcclInt32 or mcclInt64");
        assert(t->sizes[0] >= min_size && "layout_info output tensor is too small");
        (void)name;
    };
    bool out_is_int64 = true;
    bool out_dtype_set = false;
    auto track_out_dtype = [&](mcclDataType_t dtype) {
        const bool is64 = (dtype == mcclInt64);
        if (!out_dtype_set) {
            out_is_int64 = is64;
            out_dtype_set = true;
        } else {
            assert(out_is_int64 == is64 && "layout_info integer outputs must share dtype");
        }
    };
    void* padded_out_counts = nullptr;
    void* out_offsets = nullptr;
    void* recv_total_counter = nullptr;
    const int nRanks = ep_group->nRanks;
    const int num_experts = ep_group->config.num_experts;
    const int max_tokens = ep_group->config.max_dispatch_tokens_per_rank;
    const int n_ranks_per_node = ep_group->lsa_rank_count;
    const int nNodes = ep_group->nNodes;
    const int experts_per_rank = ep_group->num_local_experts;
    const int num_experts_packed = (num_experts + 7) / 8;
    const int padded_num_tokens = ((handle->num_tokens + 15) / 16) * 16;

    const size_t routing_send_bytes = static_cast<size_t>(handle->num_tokens) * num_experts_packed;
    const size_t rdma_to_attn_bytes = static_cast<size_t>(nNodes) * padded_num_tokens * sizeof(bool);
    const size_t attn_to_rdma_bytes = (nNodes > 1) ?
        static_cast<size_t>(handle->num_tokens) * (nNodes - 1) * sizeof(bool) : 0;
    const size_t local_expert_routing_bytes =
        static_cast<size_t>(ep_group->max_recv_tokens) * experts_per_rank * sizeof(bool);
    const size_t sparse_to_dense_bytes =
        static_cast<size_t>(nNodes) * handle->num_tokens * n_ranks_per_node * sizeof(int32_t);

    uint8_t* local_routing_send_ptr =
        handle->hybridep.global_routing_map + (max_tokens * num_experts_packed) * ep_group->rank;
    if (routing_send_bytes > 0) {
        MUSA_CHECK(musaMemset(local_routing_send_ptr, 0, routing_send_bytes));
        MUSA_CHECK(musaGetLastError());
    }
    if (rdma_to_attn_bytes > 0) {
        MUSA_CHECK(musaMemset(handle->hybridep.rdma_to_attn_map, 0, rdma_to_attn_bytes));
        MUSA_CHECK(musaGetLastError());
    }
    if (attn_to_rdma_bytes > 0) {
        MUSA_CHECK(musaMemset(handle->hybridep.attn_to_rdma_map, 0, attn_to_rdma_bytes));
        MUSA_CHECK(musaGetLastError());
    }
    MUSA_CHECK(musaMemset(
        handle->hybridep.local_expert_routing_map, 0, local_expert_routing_bytes));
    MUSA_CHECK(musaGetLastError());
    MUSA_CHECK(musaMemset(
        handle->hybridep.num_tokens_for_experts, 0, sizeof(*handle->hybridep.num_tokens_for_experts)));
    MUSA_CHECK(musaGetLastError());
    if (sparse_to_dense_bytes > 0) {
        MUSA_CHECK(musaMemset(
            handle->hybridep.sparse_to_dense_map, 0xFF, sparse_to_dense_bytes));
        MUSA_CHECK(musaGetLastError());
    }
    MUSA_CHECK(musaGetLastError());

    mccl_ep::hybridep::convert_topk_to_routing_map(
        static_cast<const int64_t*>(new_topk_idx->data),
        local_routing_send_ptr,
        handle->num_tokens,
        handle->num_topk,
        num_experts_packed,
        stream);
    MUSA_CHECK(musaGetLastError());

    {
        const size_t per_rank_size = static_cast<size_t>(handle->num_tokens) * num_experts_packed;
        MUSA_CHECK(musaStreamSynchronize(stream));
        std::unique_ptr<uint8_t[]> local_host(new uint8_t[per_rank_size]);
        std::unique_ptr<uint8_t[]> global_host(new uint8_t[per_rank_size * nRanks]);
        MUSA_CHECK(musaMemcpy(local_host.get(), local_routing_send_ptr,
                              per_rank_size, musaMemcpyDeviceToHost));
        tcpRendezvousAllGather(local_host.get(), global_host.get(), per_rank_size,
                               ep_group->rank, nRanks, "ht_routing");
        MUSA_CHECK(musaMemcpyAsync(handle->hybridep.global_routing_map,
                                   global_host.get(), per_rank_size * nRanks,
                                   musaMemcpyHostToDevice, stream));
    }
    MUSA_CHECK(musaGetLastError());

    if (expert_major) {
        if (recv_expert_counter != nullptr) {
            assert(!(recv_expert_counter->flags & MCCL_EP_TENSOR_FLAG_HOST) &&
                   "HT expert-major layout_info outputs must be device tensors");
            assert(recv_expert_counter->ndim == 1 && recv_expert_counter->data != nullptr);
            assert((recv_expert_counter->datatype == mcclInt32 ||
                    recv_expert_counter->datatype == mcclInt64) &&
                   "HT expert-major expert_counters must be int32 or int64");
            assert(recv_expert_counter->sizes[0] >= static_cast<unsigned int>(experts_per_rank));
            padded_out_counts = recv_expert_counter->data;
            track_out_dtype(recv_expert_counter->datatype);
        }
        if (recv_expert_offsets_tensor != nullptr) {
            assert(!(recv_expert_offsets_tensor->flags & MCCL_EP_TENSOR_FLAG_HOST) &&
                   "HT expert-major layout_info outputs must be device tensors");
            check_int32_or_int64(recv_expert_offsets_tensor, "expert_offsets", experts_per_rank);
            out_offsets = recv_expert_offsets_tensor->data;
            track_out_dtype(recv_expert_offsets_tensor->datatype);
        }
    }
    if (recv_total_counter_tensor != nullptr) {
        assert(!(recv_total_counter_tensor->flags & MCCL_EP_TENSOR_FLAG_HOST) &&
               "HT recv_total_counter must be a device tensor");
        check_int32_or_int64(recv_total_counter_tensor, "recv_total_counter", 1);
        recv_total_counter = recv_total_counter_tensor->data;
        track_out_dtype(recv_total_counter_tensor->datatype);
    }

    int32_t* per_expert_counts_device = nullptr;
    bool copy_per_expert_counts_to_host = false;
    if (expert_major) {
        per_expert_counts_device = handle->hybridep.per_expert_counts_active;
        assert(per_expert_counts_device != nullptr);
    } else if (recv_expert_counter != nullptr) {
        assert(recv_expert_counter->ndim == 1 && "recv_expert_counter must be 1D");
        assert(recv_expert_counter->datatype == mcclInt32 && "recv_expert_counter must be mcclInt32");
        assert(recv_expert_counter->sizes[0] >= static_cast<unsigned int>(ep_group->num_local_experts) &&
            "recv_expert_counter size must be >= num_local_experts");
        assert(recv_expert_counter->data != nullptr && "recv_expert_counter data must not be null");

        if (recv_expert_counter->tag == MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST) {
            per_expert_counts_device = handle->hybridep.per_expert_counts_tmp;
            copy_per_expert_counts_to_host = true;
        } else {
            per_expert_counts_device = static_cast<int32_t*>(recv_expert_counter->data);
        }
    }

    mccl_ep::hybridep::call_metadata_preprocessing(
        handle->hybridep.global_routing_map,
        handle->hybridep.sparse_to_dense_map,
        handle->hybridep.rdma_to_attn_map,
        handle->hybridep.attn_to_rdma_map,
        handle->hybridep.token_rank_mask,
        handle->hybridep.num_tokens_for_experts,
        handle->hybridep.local_expert_routing_map,
        per_expert_counts_device,
        handle->hybridep.preprocessing_scan_tmp,
        ep_group->node_id,
        ep_group->rank_in_node,
        handle->num_tokens,
        ep_group->hidden,
        nNodes,
        n_ranks_per_node,
        experts_per_rank,
        stream);

    if (expert_major) {
        mccl_ep::hybridep::compute_expert_major_metadata(
            per_expert_counts_device,
            handle->hybridep.expert_token_offsets,
            padded_out_counts,
            out_offsets,
            recv_total_counter,
            handle->hybridep.num_tokens_for_experts,
            experts_per_rank,
            handle->hybridep.dispatch_output_per_expert_alignment,
            out_is_int64,
            stream);
        mccl_ep::hybridep::build_expert_major_sparse_to_dense_map(
            static_cast<const int64_t*>(new_topk_idx->data),
            handle->hybridep.global_routing_map,
            handle->hybridep.expert_token_offsets,
            handle->hybridep.expert_major_sparse_to_dense_map,
            ep_group->rank,
            nRanks,
            handle->num_tokens,
            max_tokens,
            handle->num_topk,
            experts_per_rank,
            num_experts_packed,
            stream);
    } else {
        mccl_ep::hybridep::write_total_counter(
            handle->hybridep.num_tokens_for_experts,
            recv_total_counter,
            out_is_int64,
            stream);
    }

    if (copy_per_expert_counts_to_host) {
        MUSA_CHECK(musaMemcpyAsync(
            recv_expert_counter->data,
            per_expert_counts_device,
            static_cast<size_t>(experts_per_rank) * sizeof(int32_t),
            musaMemcpyDeviceToHost,
            stream));
    }

    if (handle->hybridep.num_tokens_for_experts_host != nullptr) {
        MUSA_CHECK(musaMemcpyAsync(
            handle->hybridep.num_tokens_for_experts_host,
            handle->hybridep.num_tokens_for_experts,
            sizeof(*handle->hybridep.num_tokens_for_experts_host),
            musaMemcpyDeviceToHost,
            stream));
    }

    return mcclSuccess;
}

mcclResult_t mcclEpCreateHandle(
    mcclEpHandle_t* out_handle,
    mcclEpGroup_t ep_group,
    mcclEpLayout_t layout,
    const mcclEpTensor_t* topk_idx_desc,
    const mcclEpLayoutInfo_t* layout_info,
    const mcclEpHandleConfig_t* config,
    musaStream_t stream
) {
    assert(out_handle != nullptr);
    assert(ep_group != nullptr);
    assert(ep_tensor_present(topk_idx_desc));

    mcclResult_t res = mcclEpInitHandle(
        out_handle, ep_group, layout, config,
        static_cast<int>(topk_idx_desc->sizes[1]), nullptr);
    if (res != mcclSuccess) {
        return res;
    }
    res = mcclEpUpdateHandle(*out_handle, topk_idx_desc, layout_info, stream);
    if (res != mcclSuccess) {
        mcclEpHandleDestroy(*out_handle);
        *out_handle = nullptr;
    }
    return res;
}

mcclResult_t mcclEpDispatch(
    mcclEpHandle_t handle,
    const mcclEpDispatchInputs_t* input,
    const mcclEpDispatchOutputs_t* output,
    const mcclEpLayoutInfo_t* layout_info,
    const mcclEpDispatchConfig_t* config,
    musaStream_t stream
) {
    assert(handle != nullptr);
    assert(input != nullptr);
    assert(output != nullptr);

    mcclEpGroup_t group = handle->group;
    mcclNDTensor_t inputs[4] = {};
    mcclNDTensor_t outputs[4] = {};
    mcclNDTensor_t local_tensors[1] = {};
    mcclNDTensor_t owned[10] = {};
    unsigned int num_inputs = 0;
    unsigned int num_outputs = 0;
    unsigned int num_local_tensors = 0;
    unsigned int num_owned = 0;

    auto add_owned = [&](mcclNDTensor_t tensor) {
        owned[num_owned++] = tensor;
        return tensor;
    };

    if (ep_tensor_present(input->tokens)) {
        inputs[num_inputs++] = add_owned(make_owned_tensor_view(MCCL_EP_TENSOR_TAG_TOKENS, input->tokens));
    }
    if (ep_tensor_present(input->topk_weights)) {
        inputs[num_inputs++] = add_owned(make_owned_tensor_view(MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS, input->topk_weights));
    }
    if (ep_tensor_present(input->scales)) {
        inputs[num_inputs++] = add_owned(make_owned_tensor_view(MCCL_EP_TENSOR_TAG_SCALES, input->scales));
    }

    if (ep_tensor_present(output->tokens)) {
        outputs[num_outputs++] = add_owned(make_owned_tensor_view(MCCL_EP_TENSOR_TAG_TOKENS, output->tokens));
    }
    if (ep_tensor_present(output->topk_weights)) {
        outputs[num_outputs++] = add_owned(make_owned_tensor_view(MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS, output->topk_weights));
    }
    if (ep_tensor_present(output->scales)) {
        outputs[num_outputs++] = add_owned(make_owned_tensor_view(MCCL_EP_TENSOR_TAG_SCALES, output->scales));
    }
    if (ep_tensor_present(output->topk_idx)) {
        outputs[num_outputs++] = add_owned(make_owned_tensor_view(MCCL_EP_TENSOR_TAG_TOPK_IDX, output->topk_idx));
    }
    if (group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY &&
        layout_info != nullptr && ep_tensor_present(layout_info->expert_counters)) {
        local_tensors[num_local_tensors++] = add_owned(make_owned_tensor_view(
            counter_tensor_tag(layout_info->expert_counters), layout_info->expert_counters));
    }

    unsigned int send_only = config != nullptr ? config->send_only : 0;
    mcclResult_t res = mcclEpDispatchInternal(
        handle, inputs, num_inputs, outputs, num_outputs, local_tensors,
        num_local_tensors, send_only, config, stream);

    for (unsigned int i = 0; i < num_owned; ++i) tensor_free(group, owned[i]);
    return res;
}

mcclResult_t mcclEpCombine(
    mcclEpHandle_t handle,
    const mcclEpCombineInputs_t* input,
    const mcclEpCombineOutputs_t* output,
    const mcclEpCombineConfig_t* config,
    musaStream_t stream
) {
    assert(handle != nullptr);
    assert(input != nullptr);
    assert(output != nullptr);

    mcclEpGroup_t group = handle->group;
    mcclNDTensor_t inputs[2] = {};
    mcclNDTensor_t outputs[2] = {};
    mcclNDTensor_t local_tensors[1] = {};
    mcclNDTensor_t owned[4] = {};
    unsigned int num_inputs = 0;
    unsigned int num_outputs = 0;
    unsigned int num_local_tensors = 0;
    unsigned int num_owned = 0;

    auto add_owned = [&](mcclNDTensor_t tensor) {
        owned[num_owned++] = tensor;
        return tensor;
    };

    if (ep_tensor_present(input->tokens)) {
        inputs[num_inputs++] = add_owned(make_owned_tensor_view(MCCL_EP_TENSOR_TAG_TOKENS, input->tokens));
    }
    if (ep_tensor_present(input->topk_weights)) {
        mcclNDTensor_t topk_weights = add_owned(make_owned_tensor_view(
            MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS, input->topk_weights));
        if (group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY) {
            local_tensors[num_local_tensors++] = topk_weights;
        } else {
            inputs[num_inputs++] = topk_weights;
        }
    }

    if (ep_tensor_present(output->tokens)) {
        outputs[num_outputs++] = add_owned(make_owned_tensor_view(MCCL_EP_TENSOR_TAG_TOKENS, output->tokens));
    }
    if (ep_tensor_present(output->topk_weights)) {
        outputs[num_outputs++] = add_owned(make_owned_tensor_view(MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS, output->topk_weights));
    }

    unsigned int send_only = config != nullptr ? config->send_only : 0;
    mcclResult_t res = mcclEpCombineInternal(
        handle, inputs, num_inputs, outputs, num_outputs, local_tensors,
        num_local_tensors, send_only, config, stream);

    for (unsigned int i = 0; i < num_owned; ++i) tensor_free(group, owned[i]);
    return res;
}

mcclResult_t mcclEpComplete(
    mcclEpHandle_t handle,
    const mcclEpCompleteConfig_t* config,
    musaStream_t stream
) {
    if (handle->group->config.algorithm == MCCL_EP_ALGO_LOW_LATENCY) {
        if (handle->ll.continue_fn) {
                handle->ll.continue_fn(LOW_LATENCY_RECV_PHASE);
                handle->ll.continue_fn = nullptr;
        }
    } else if (handle->group->config.algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT) {
        // HT mode - no continue needed (synchronous)
        }
        return mcclSuccess;
    }

mcclResult_t mcclEpMaskQuery(
    mcclEpGroup_t ep_group,
    int* mask_status,
    musaStream_t stream
) {
    (void)ep_group;
    (void)mask_status;
    (void)stream;
    return mcclInvalidUsage;
}

mcclResult_t mcclEpMaskUpdate(
    mcclEpGroup_t ep_group,
    const int* mask,
    musaStream_t stream
) {
    (void)ep_group;
    (void)mask;
    (void)stream;
    return mcclInvalidUsage;
}

mcclResult_t mcclEpMaskClean(
    mcclEpGroup_t ep_group,
    musaStream_t stream
) {
    (void)ep_group;
    (void)stream;
    return mcclInvalidUsage;
}

mcclResult_t mcclEpGetAsyncError(
    mcclEpGroup_t ep_group,
    int* error_out
) {
    (void)ep_group;
    if (error_out != nullptr) *error_out = 0;
    return mcclInvalidUsage;
}

mcclResult_t mcclEpErrorClear(
    mcclEpGroup_t ep_group
) {
    (void)ep_group;
    return mcclInvalidUsage;
}

mcclResult_t mcclEpHandleGetNumRecvTokens(
        mcclEpHandle_t handle,
    unsigned int* num_recv_tokens
) {
    if (handle->group->config.algorithm == MCCL_EP_ALGO_HIGH_THROUGHPUT) {
        int32_t actual_recv_tokens =
            (handle->hybridep.num_tokens_for_experts_host != nullptr) ?
            *handle->hybridep.num_tokens_for_experts_host : -1;

        // Fallback for callers that query before stream synchronization.
        if (actual_recv_tokens < 0) {
            MUSA_CHECK(musaMemcpy(
                &actual_recv_tokens,
                handle->hybridep.num_tokens_for_experts,
                sizeof(actual_recv_tokens),
                musaMemcpyDeviceToHost));
            if (handle->hybridep.num_tokens_for_experts_host != nullptr) {
                *handle->hybridep.num_tokens_for_experts_host = actual_recv_tokens;
            }
        }

        assert(actual_recv_tokens >= 0);
        assert(actual_recv_tokens <= handle->group->max_recv_tokens);
        *num_recv_tokens = static_cast<unsigned int>(actual_recv_tokens);
    } else { // LL
        return mcclInvalidUsage;
    }
    return mcclSuccess;
}

const int32_t* mcclEpHandle_test_getSparseToDenseMap(mcclEpHandle_t handle) {
    if (handle == nullptr || handle->group == nullptr ||
        handle->group->config.algorithm != MCCL_EP_ALGO_HIGH_THROUGHPUT) {
        return nullptr;
    }
    if (handle->layout == MCCL_EP_LAYOUT_EXPERT_MAJOR &&
        handle->hybridep.expert_major_sparse_to_dense_map != nullptr) {
        return handle->hybridep.expert_major_sparse_to_dense_map;
    }
    return handle->hybridep.sparse_to_dense_map;
}

int mcclEpHandle_test_getNumTopk(mcclEpHandle_t handle) {
    return handle != nullptr ? handle->num_topk : 0;
}

int mcclEpHandle_test_getMaxTokensPerRank(mcclEpHandle_t handle) {
    return (handle != nullptr && handle->group != nullptr) ?
        static_cast<int>(handle->group->config.max_dispatch_tokens_per_rank) : 0;
}

int mcclEpHandle_test_getNRanksPerNode(mcclEpHandle_t handle) {
    return (handle != nullptr && handle->group != nullptr) ?
        handle->group->lsa_rank_count : 0;
}

int mcclEpHandle_test_getExpertsPerRank(mcclEpHandle_t handle) {
    return (handle != nullptr && handle->group != nullptr) ?
        handle->group->num_local_experts : 0;
}

mcclResult_t mcclEpHandle_test_getNumRecvTokens(
    mcclEpHandle_t handle,
    unsigned int* num_recv_tokens
) {
    return mcclEpHandleGetNumRecvTokens(handle, num_recv_tokens);
}

void mcclEpHandle_test_clearTopkIdx(mcclEpHandle_t handle) {
    if (handle != nullptr) {
        handle->topk_idx = nullptr;
    }
}
