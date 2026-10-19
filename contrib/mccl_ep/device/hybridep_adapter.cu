/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * Portions of this file are adapted from DeepEP (https://github.com/deepseek-ai/DeepEP).
 * Copyright (c) 2025 DeepSeek. Licensed under the MIT License.
 * SPDX-License-Identifier: MIT
 */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include "mccl_device.h"
#include "hybridep_adapter.cuh"
#include "hybridep_configs.cuh"
#include "hybrid_ep.cuh"
#include "include/common.hpp"

#ifndef MCCL_EP_HT_DIRECT_BLOCK_SIZE
// Single-node direct HT kernels are configurable so block-size tuning can be
// measured without changing the algorithm or communication protocol.
#define MCCL_EP_HT_DIRECT_BLOCK_SIZE 256
#endif

namespace mccl_ep {
namespace hybridep {

// ============================================================================
// Kernel: Convert sparse topk_idx to dense routing map
// ============================================================================
__global__ void convert_topk_to_routing_map_kernel(
    const int64_t* __restrict__ topk_idx,    // [num_tokens, num_topk]
    uint8_t* __restrict__ routing_bitmap,     // [num_tokens, num_experts_packed]
    int num_tokens,
    int num_topk,
    int num_experts_packed                    // = ceil(num_experts / 8)
) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= num_tokens) return;

    // Buffer is pre-zeroed by per-iteration memset; just OR in set bits.
    // Each thread exclusively owns its row -- no atomics needed.
    uint8_t* row = routing_bitmap + token * num_experts_packed;
    for (int k = 0; k < num_topk; k++) {
        int expert = static_cast<int>(topk_idx[token * num_topk + k]);
        if (expert >= 0) {
            row[expert / 8] |= (1u << (expert % 8));
        }
    }
}

// ============================================================================
// Convert topk to bitmap routing map
// ============================================================================
void convert_topk_to_routing_map(
    const int64_t* topk_idx,
    uint8_t* routing_bitmap,
    int num_tokens,
    int num_topk,
    int num_experts_packed,
    musaStream_t stream
) {
    int block_size = 256;
    int grid_size = (num_tokens + block_size - 1) / block_size;

    convert_topk_to_routing_map_kernel<<<grid_size, block_size, 0, stream>>>(
        topk_idx, routing_bitmap, num_tokens, num_topk, num_experts_packed);
}

// ============================================================================
// Kernel: Convert sparse topk_weights to dense prob
// ============================================================================
__global__ void sparse_to_dense_prob_kernel(
    const int64_t* __restrict__ topk_idx,      // [num_tokens, topk]
    const float* __restrict__ topk_weights,    // [num_tokens, topk]
    float* __restrict__ dense_prob,            // [num_tokens, num_experts]
    int num_tokens,
    int num_topk,
    int num_experts
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int token = tid / num_topk;
    int k = tid % num_topk;

    if (token >= num_tokens) return;

    int64_t expert = topk_idx[token * num_topk + k];
    float weight = topk_weights[token * num_topk + k];

    // Scatter weight to the correct expert position
    if (expert >= 0 && expert < num_experts) {
        dense_prob[token * num_experts + expert] = weight;
    }
}

// ============================================================================
// Convert sparse to dense prob
// ============================================================================
void sparse_to_dense_prob(
    const int64_t* topk_idx,
    const float* topk_weights,
    float* dense_prob,
    int num_tokens,
    int num_topk,
    int num_experts,
    musaStream_t stream
) {
    int total_elements = num_tokens * num_topk;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    sparse_to_dense_prob_kernel<<<grid_size, block_size, 0, stream>>>(
        topk_idx, topk_weights, dense_prob, num_tokens, num_topk, num_experts);
}

// ============================================================================
// Kernel: Convert sparse topk_weights to dense prob for combine input
// ============================================================================
// Used for combine backward pass. Uses local_expert_routing_map to determine
// which experts each token is routed to, matching the order from dispatch output.
// Each thread handles one token.
__global__ void sparse_to_dense_prob_combine_kernel(
    const float* __restrict__ topk_weights,           // [num_tokens, topk]
    const bool* __restrict__ local_expert_routing_map, // [num_tokens, experts_per_rank]
    float* __restrict__ dense_prob,                   // [num_tokens, experts_per_node]
    int num_tokens,
    int num_topk,
    int experts_per_rank,
    int experts_per_node,
    int local_rank
) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= num_tokens) return;

    // Scan local experts in order (matches dense_to_sparse_prob output order)
    int k_in = 0;
    for (int e = 0; e < experts_per_rank && k_in < num_topk; e++) {
        if (local_expert_routing_map[token * experts_per_rank + e]) {
            // This expert is active for this token - take next weight from sparse input
            float weight = topk_weights[token * num_topk + k_in];

            // Place at correct position in dense matrix
            // Local expert e on local_rank maps to: local_rank * experts_per_rank + e
            int dense_idx = token * experts_per_node + local_rank * experts_per_rank + e;
            dense_prob[dense_idx] = weight;

            k_in++;
        }
    }
}

// ============================================================================
// Convert sparse to dense prob for combine input
// ============================================================================
void sparse_to_dense_prob_combine(
    const float* topk_weights,
    const bool* local_expert_routing_map,
    float* dense_prob,
    int num_tokens,
    int num_topk,
    int experts_per_rank,
    int experts_per_node,
    int local_rank,
    musaStream_t stream
) {
    int block_size = 256;
    int grid_size = (num_tokens + block_size - 1) / block_size;

    sparse_to_dense_prob_combine_kernel<<<grid_size, block_size, 0, stream>>>(
        topk_weights, local_expert_routing_map, dense_prob, num_tokens, num_topk,
        experts_per_rank, experts_per_node, local_rank);
}

// ============================================================================
// Kernel: Convert dense prob output to sparse format
// ============================================================================
// Each thread handles one token, scans for non-zero experts
__global__ void dense_to_sparse_prob_kernel(
    const float* __restrict__ dense_prob,              // [num_recv_tokens, experts_per_node]
    const bool* __restrict__ local_expert_routing_map, // [num_recv_tokens, experts_per_rank]
    float* __restrict__ recv_topk_weights,             // [num_recv_tokens, topk]
    int64_t* __restrict__ recv_topk_idx,               // [num_recv_tokens, topk]
    int num_recv_tokens,
    int topk,
    int experts_per_rank,
    int experts_per_node,
    int local_rank
) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= num_recv_tokens) return;

    int k_out = 0;

    // Scan local experts (the ones this rank is responsible for)
    for (int e = 0; e < experts_per_rank && k_out < topk; e++) {
        // Check if this token is routed to expert e
        if (local_expert_routing_map[token * experts_per_rank + e]) {
            // Use local expert id for MCCL API compatibility (expects 0-based local indices)
            int64_t local_expert = static_cast<int64_t>(e);

            // Get weight from dense output (indexed by local expert within node)
            // dense_prob layout: [token, experts_per_node] where experts_per_node = experts_per_rank * ranks_per_node
            // Local rank's experts are at offset: local_rank * experts_per_rank
            int dense_idx = token * experts_per_node + local_rank * experts_per_rank + e;
            float weight = dense_prob[dense_idx];

            // Write both outputs
            recv_topk_idx[token * topk + k_out] = local_expert;
            recv_topk_weights[token * topk + k_out] = weight;
            k_out++;
        }
    }

    // Zero-fill remaining topk slots if fewer than topk experts found
    for (; k_out < topk; k_out++) {
        recv_topk_idx[token * topk + k_out] = -1;  // Invalid expert marker
        recv_topk_weights[token * topk + k_out] = 0.0f;
    }
}

// ============================================================================
// Kernel: Convert dense prob output to sparse format for combine output
// ============================================================================
// Used for combine backward pass. Converts kernel's dense output to sparse format
// with GLOBAL expert indices (matching original dispatch input format).
// Each thread handles one token.
__global__ void dense_to_sparse_prob_combine_kernel(
    const float* __restrict__ dense_prob,         // [num_tokens, num_experts]
    const uint8_t* __restrict__ routing_bitmap,   // [num_tokens, ceil(num_experts / 8)]
    float* __restrict__ combined_topk_weights,    // [num_tokens, topk]
    int64_t* __restrict__ combined_topk_idx,      // [num_tokens, topk] (optional, can be nullptr)
    int num_tokens,
    int topk,
    int num_experts
) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= num_tokens) return;

    int packed_cols = (num_experts + 7) / 8;
    int k_out = 0;

    // Scan all experts in order (matches original dispatch input order)
    for (int e = 0; e < num_experts && k_out < topk; e++) {
        if ((routing_bitmap[token * packed_cols + e / 8] >> (e % 8)) & 1) {
            // This expert is active for this token
            float weight = dense_prob[token * num_experts + e];

            combined_topk_weights[token * topk + k_out] = weight;
            if (combined_topk_idx != nullptr) {
                combined_topk_idx[token * topk + k_out] = static_cast<int64_t>(e);  // GLOBAL expert ID
            }
            k_out++;
        }
    }

    // Zero-fill remaining topk slots
    for (; k_out < topk; k_out++) {
        combined_topk_weights[token * topk + k_out] = 0.0f;
        if (combined_topk_idx != nullptr) {
            combined_topk_idx[token * topk + k_out] = -1;
        }
    }
}

// ============================================================================
// Convert dense prob output to sparse format for combine output
// ============================================================================
void dense_to_sparse_prob_combine(
    const float* dense_prob,
    const uint8_t* routing_bitmap,
    float* combined_topk_weights,
    int64_t* combined_topk_idx,
    int num_tokens,
    int topk,
    int num_experts,
    musaStream_t stream
) {
    int block_size = 256;
    int grid_size = (num_tokens + block_size - 1) / block_size;

    dense_to_sparse_prob_combine_kernel<<<grid_size, block_size, 0, stream>>>(
        dense_prob, routing_bitmap, combined_topk_weights, combined_topk_idx,
        num_tokens, topk, num_experts);
}

__device__ __forceinline__ int em_align_count(int count, size_t alignment) {
    const int a = alignment > 1 ? static_cast<int>(alignment) : 1;
    return ((count + a - 1) / a) * a;
}

__global__ void compute_expert_major_metadata_kernel(
    const int32_t* __restrict__ actual_counts,
    int64_t* __restrict__ expert_offsets,
    void* padded_counts_out,
    void* offsets_out,
    void* recv_total_counter,
    int32_t* total_recv_tokens,
    int experts_per_rank,
    size_t alignment,
    bool out_is_int64
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    int64_t offset = 0;
    for (int e = 0; e < experts_per_rank; ++e) {
        const int32_t actual = actual_counts[e];
        const int32_t padded = em_align_count(actual, alignment);
        expert_offsets[e] = offset;
        if (padded_counts_out != nullptr) {
            if (out_is_int64) {
                static_cast<int64_t*>(padded_counts_out)[e] = static_cast<int64_t>(padded);
            } else {
                static_cast<int32_t*>(padded_counts_out)[e] = padded;
            }
        }
        if (offsets_out != nullptr) {
            if (out_is_int64) {
                static_cast<int64_t*>(offsets_out)[e] = offset;
            } else {
                static_cast<int32_t*>(offsets_out)[e] = static_cast<int32_t>(offset);
            }
        }
        offset += padded;
    }

    const int32_t total = static_cast<int32_t>(offset);
    *total_recv_tokens = total;
    if (recv_total_counter != nullptr) {
        if (out_is_int64) {
            *static_cast<int64_t*>(recv_total_counter) = static_cast<int64_t>(total);
        } else {
            *static_cast<int32_t*>(recv_total_counter) = total;
        }
    }
}

void compute_expert_major_metadata(
    const int32_t* actual_counts,
    int64_t* expert_offsets,
    void* padded_counts_out,
    void* offsets_out,
    void* recv_total_counter,
    int32_t* total_recv_tokens,
    int experts_per_rank,
    size_t alignment,
    bool out_is_int64,
    musaStream_t stream
) {
    compute_expert_major_metadata_kernel<<<1, 1, 0, stream>>>(
        actual_counts, expert_offsets, padded_counts_out, offsets_out,
        recv_total_counter, total_recv_tokens, experts_per_rank, alignment,
        out_is_int64);
    MUSA_CHECK(musaGetLastError());
}

__global__ void write_total_counter_kernel(
    const int32_t* __restrict__ total_recv_tokens,
    void* recv_total_counter,
    bool out_is_int64
) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || recv_total_counter == nullptr) return;
    const int32_t total = *total_recv_tokens;
    if (out_is_int64) {
        *static_cast<int64_t*>(recv_total_counter) = static_cast<int64_t>(total);
    } else {
        *static_cast<int32_t*>(recv_total_counter) = total;
    }
}

void write_total_counter(
    const int32_t* total_recv_tokens,
    void* recv_total_counter,
    bool out_is_int64,
    musaStream_t stream
) {
    if (recv_total_counter == nullptr) return;
    write_total_counter_kernel<<<1, 1, 0, stream>>>(
        total_recv_tokens, recv_total_counter, out_is_int64);
    MUSA_CHECK(musaGetLastError());
}

__global__ void pack_expert_major_dispatch_output_kernel(
    const uint8_t* __restrict__ flat_tokens,
    uint8_t* __restrict__ expert_major_tokens,
    const float* __restrict__ flat_probs,
    float* __restrict__ expert_major_weights,
    const bool* __restrict__ local_expert_routing_map,
    const int64_t* __restrict__ expert_offsets,
    int32_t* __restrict__ per_expert_counters_tmp,
    int flat_rows,
    int padded_total_rows,
    int hidden_bytes,
    int experts_per_rank,
    int experts_per_node,
    int local_rank
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    for (int row = 0; row < flat_rows; ++row) {
        const uint8_t* token_src = flat_tokens + static_cast<size_t>(row) * hidden_bytes;
        for (int e = 0; e < experts_per_rank; ++e) {
            if (!local_expert_routing_map[row * experts_per_rank + e]) continue;
            const int slot_in_expert = per_expert_counters_tmp[e]++;
            const int64_t dst_row64 = expert_offsets[e] + slot_in_expert;
            if (dst_row64 < 0 || dst_row64 >= padded_total_rows) continue;
            const int dst_row = static_cast<int>(dst_row64);
            uint8_t* token_dst = expert_major_tokens + static_cast<size_t>(dst_row) * hidden_bytes;
            for (int b = 0; b < hidden_bytes; ++b) {
                token_dst[b] = token_src[b];
            }
            if (flat_probs != nullptr && expert_major_weights != nullptr) {
                const int dense_idx =
                    row * experts_per_node + local_rank * experts_per_rank + e;
                expert_major_weights[dst_row] = flat_probs[dense_idx];
            }
        }
    }
}

void pack_expert_major_dispatch_output(
    const void* flat_tokens,
    void* expert_major_tokens,
    const float* flat_probs,
    float* expert_major_weights,
    const bool* local_expert_routing_map,
    const int64_t* expert_offsets,
    int32_t* per_expert_counters_tmp,
    int flat_rows,
    int padded_total_rows,
    int hidden_bytes,
    int experts_per_rank,
    int experts_per_node,
    int local_rank,
    musaStream_t stream
) {
    if (padded_total_rows > 0 && expert_major_tokens != nullptr) {
        MUSA_CHECK(musaMemsetAsync(
            expert_major_tokens, 0,
            static_cast<size_t>(padded_total_rows) * hidden_bytes, stream));
    }
    if (padded_total_rows > 0 && expert_major_weights != nullptr) {
        MUSA_CHECK(musaMemsetAsync(
            expert_major_weights, 0,
            static_cast<size_t>(padded_total_rows) * sizeof(float), stream));
    }
    if (experts_per_rank > 0) {
        MUSA_CHECK(musaMemsetAsync(
            per_expert_counters_tmp, 0,
            static_cast<size_t>(experts_per_rank) * sizeof(int32_t), stream));
    }

    pack_expert_major_dispatch_output_kernel<<<1, 1, 0, stream>>>(
        static_cast<const uint8_t*>(flat_tokens),
        static_cast<uint8_t*>(expert_major_tokens),
        flat_probs,
        expert_major_weights,
        local_expert_routing_map,
        expert_offsets,
        per_expert_counters_tmp,
        flat_rows,
        padded_total_rows,
        hidden_bytes,
        experts_per_rank,
        experts_per_node,
        local_rank);
    MUSA_CHECK(musaGetLastError());
}

__device__ __forceinline__ bool em_routed_to_expert(
    const uint8_t* global_routing_map,
    int global_row,
    int expert,
    int num_experts_packed
) {
    const uint8_t* row = global_routing_map +
        static_cast<size_t>(global_row) * num_experts_packed;
    return ((row[expert / 8] >> (expert % 8)) & 1u) != 0;
}

__device__ int em_count_expert(
    const uint8_t* global_routing_map,
    int total_rows,
    int expert,
    int num_experts_packed
) {
    int count = 0;
    for (int row = 0; row < total_rows; ++row) {
        count += em_routed_to_expert(
            global_routing_map, row, expert, num_experts_packed) ? 1 : 0;
    }
    return count;
}

__device__ int em_slot_for_global_row(
    const uint8_t* global_routing_map,
    int global_row,
    int expert,
    int num_tokens,
    int num_ranks_per_node,
    int experts_per_rank,
    int num_experts_packed,
    size_t alignment
) {
    const int total_rows = num_tokens * num_ranks_per_node;
    const int expert_rank = expert / experts_per_rank;
    const int local_expert = expert - expert_rank * experts_per_rank;

    int offset = 0;
    for (int e = 0; e < local_expert; ++e) {
        const int global_expert = expert_rank * experts_per_rank + e;
        offset += em_align_count(
            em_count_expert(global_routing_map, total_rows, global_expert,
                            num_experts_packed),
            alignment);
    }

    int prefix = 0;
    for (int row = 0; row < global_row; ++row) {
        prefix += em_routed_to_expert(
            global_routing_map, row, expert, num_experts_packed) ? 1 : 0;
    }
    return offset + prefix;
}

__global__ void build_expert_major_sparse_to_dense_map_kernel(
    const int64_t* __restrict__ topk_idx,
    const uint8_t* __restrict__ global_routing_map,
    const int64_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_major_s2d,
    int rank,
    int num_ranks,
    int num_tokens,
    int max_tokens_per_rank,
    int topk,
    int experts_per_rank,
    int num_experts_packed
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_tokens * topk;
    if (idx >= total) return;

    const int token = idx / topk;
    const int k = idx - token * topk;
    const int64_t expert64 = topk_idx[idx];
    int32_t packed = -1;
    if (expert64 >= 0) {
        const int expert = static_cast<int>(expert64);
        const int dst_rank = expert / experts_per_rank;
        const int local_expert = expert - dst_rank * experts_per_rank;
        if (dst_rank >= 0 && dst_rank < num_ranks &&
            local_expert >= 0 && local_expert < experts_per_rank) {
            const int global_row = rank * num_tokens + token;
            int prefix = 0;
            for (int row = 0; row < global_row; ++row) {
                prefix += em_routed_to_expert(
                    global_routing_map, row, expert, num_experts_packed) ? 1 : 0;
            }
            const int slot = static_cast<int>(expert_offsets[local_expert]) + prefix;
            packed = static_cast<int32_t>(
                (static_cast<uint32_t>(dst_rank) << 22) |
                (static_cast<uint32_t>(slot) & ((1u << 22) - 1u)));
        }
    }
    expert_major_s2d[token * topk + k] = packed;

    for (int row = num_tokens + idx; row < max_tokens_per_rank * topk; row += total) {
        expert_major_s2d[row] = -1;
    }
}

void build_expert_major_sparse_to_dense_map(
    const int64_t* topk_idx,
    const uint8_t* global_routing_map,
    const int64_t* expert_offsets,
    int32_t* expert_major_s2d,
    int rank,
    int num_ranks,
    int num_tokens,
    int max_tokens_per_rank,
    int topk,
    int experts_per_rank,
    int num_experts_packed,
    musaStream_t stream
) {
    if (expert_major_s2d == nullptr || topk_idx == nullptr || expert_offsets == nullptr) return;
    const int entries = max_tokens_per_rank * topk;
    if (entries > 0) {
        MUSA_CHECK(musaMemsetAsync(
            expert_major_s2d, 0xFF, static_cast<size_t>(entries) * sizeof(int32_t), stream));
    }
    const int active_entries = num_tokens * topk;
    if (active_entries <= 0) return;
    const int block = 256;
    const int grid = (active_entries + block - 1) / block;
    build_expert_major_sparse_to_dense_map_kernel<<<grid, block, 0, stream>>>(
        topk_idx, global_routing_map, expert_offsets, expert_major_s2d,
        rank, num_ranks, num_tokens, max_tokens_per_rank, topk,
        experts_per_rank, num_experts_packed);
    MUSA_CHECK(musaGetLastError());
}

template<int LSA_TEAM_SIZE>
struct ExpertMajorSingleNodeCombineParams {
    uint16_t* input_token[LSA_TEAM_SIZE];
    float* input_weight[LSA_TEAM_SIZE];
    const int64_t* topk_idx;
    const uint8_t* global_routing_map;
    uint16_t* combined_tokens;
    float* combined_topk_weights;
    int num_tokens;
    int topk;
    int hidden;
    int local_rank;
    int experts_per_rank;
    int num_experts_packed;
    size_t alignment;
};

template<int LSA_TEAM_SIZE>
__global__ void combine_expert_major_single_node_kernel(
    const __grid_constant__ ExpertMajorSingleNodeCombineParams<LSA_TEAM_SIZE> p
) {
    const int token = blockIdx.x;
    if (token >= p.num_tokens) return;

    const int hidden_pairs = p.hidden / 2;
    auto* dst = reinterpret_cast<__mt_bfloat162*>(
        p.combined_tokens + static_cast<size_t>(token) * p.hidden);

    for (int elem = threadIdx.x; elem < hidden_pairs; elem += blockDim.x) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int k = 0; k < p.topk; ++k) {
            const int64_t expert64 = p.topk_idx[token * p.topk + k];
            if (expert64 < 0) continue;
            const int expert = static_cast<int>(expert64);
            const int dst_rank = expert / p.experts_per_rank;
            if (dst_rank < 0 || dst_rank >= LSA_TEAM_SIZE) continue;
            const int global_row = p.local_rank * p.num_tokens + token;
            const int slot = em_slot_for_global_row(
                p.global_routing_map, global_row, expert, p.num_tokens,
                LSA_TEAM_SIZE, p.experts_per_rank, p.num_experts_packed,
                p.alignment);
            const uint16_t* src_base =
                p.input_token[dst_rank] + static_cast<size_t>(slot) * p.hidden;
            const auto* src = reinterpret_cast<const __mt_bfloat162*>(src_base);
            const float2 v = __bfloat1622float2(src[elem]);
            acc.x += v.x;
            acc.y += v.y;
        }
        dst[elem] = __float22bfloat162_rn(acc);
    }

    if (threadIdx.x == 0 && p.combined_topk_weights != nullptr) {
        for (int k = 0; k < p.topk; ++k) {
            float weight = 0.0f;
            const int64_t expert64 = p.topk_idx[token * p.topk + k];
            if (expert64 >= 0) {
                const int expert = static_cast<int>(expert64);
                const int dst_rank = expert / p.experts_per_rank;
                if (dst_rank >= 0 && dst_rank < LSA_TEAM_SIZE &&
                    p.input_weight[dst_rank] != nullptr) {
                    const int global_row = p.local_rank * p.num_tokens + token;
                    const int slot = em_slot_for_global_row(
                        p.global_routing_map, global_row, expert, p.num_tokens,
                        LSA_TEAM_SIZE, p.experts_per_rank,
                        p.num_experts_packed, p.alignment);
                    weight = p.input_weight[dst_rank][slot];
                }
            }
            p.combined_topk_weights[token * p.topk + k] = weight;
        }
    }
}

void combine_expert_major_single_node(
    uint16_t* const* expert_input_token_ptrs,
    float* const* expert_input_weight_ptrs,
    const int64_t* topk_idx,
    const uint8_t* global_routing_map,
    void* combined_tokens,
    float* combined_topk_weights,
    int num_tokens,
    int topk,
    int hidden,
    int num_ranks_per_node,
    int local_rank,
    int experts_per_rank,
    int num_experts_packed,
    size_t alignment,
    musaStream_t stream
) {
    assert(hidden % 2 == 0);
    HYBRIDEP_SWITCH_LSA_TEAM_SIZE(num_ranks_per_node, {
        ExpertMajorSingleNodeCombineParams<LSA_TEAM_SIZE> p{};
        for (int i = 0; i < num_ranks_per_node; ++i) {
            p.input_token[i] = expert_input_token_ptrs[i];
            p.input_weight[i] = expert_input_weight_ptrs ? expert_input_weight_ptrs[i] : nullptr;
        }
        p.topk_idx = topk_idx;
        p.global_routing_map = global_routing_map;
        p.combined_tokens = static_cast<uint16_t*>(combined_tokens);
        p.combined_topk_weights = combined_topk_weights;
        p.num_tokens = num_tokens;
        p.topk = topk;
        p.hidden = hidden;
        p.local_rank = local_rank;
        p.experts_per_rank = experts_per_rank;
        p.num_experts_packed = num_experts_packed;
        p.alignment = alignment;
        constexpr int kBlockSize = 256;
        combine_expert_major_single_node_kernel<LSA_TEAM_SIZE>
            <<<num_tokens, kBlockSize, 0, stream>>>(p);
        MUSA_CHECK(musaGetLastError());
    });
}


// ============================================================================
// Dense to sparse prob
// ============================================================================
void dense_to_sparse_prob(
    const float* dense_prob,
    const bool* local_expert_routing_map,
    float* recv_topk_weights,
    int64_t* recv_topk_idx,
    int num_recv_tokens,
    int topk,
    int experts_per_rank,
    int experts_per_node,
    int local_rank,
    musaStream_t stream
) {
    int block_size = 256;
    int grid_size = (num_recv_tokens + block_size - 1) / block_size;

    dense_to_sparse_prob_kernel<<<grid_size, block_size, 0, stream>>>(
        dense_prob, local_expert_routing_map, recv_topk_weights, recv_topk_idx,
        num_recv_tokens, topk, experts_per_rank, experts_per_node, local_rank);
}

__global__ void simple_intranode_barrier_kernel(uint32_t* flag, uint32_t expected) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        atomicAdd(flag, 1u);
        __threadfence_system();
        while (*reinterpret_cast<volatile uint32_t*>(flag) != expected) {
        }
    }
}

void call_intranode_barrier(
    uint32_t* flag,
    uint32_t expected,
    musaStream_t stream
) {
    simple_intranode_barrier_kernel<<<1, 1, 0, stream>>>(flag, expected);
    MUSA_CHECK(musaGetLastError());
}

// ============================================================================
// Call metadata preprocessing
// ============================================================================
void call_metadata_preprocessing(
    const uint8_t* global_routing_map,
    int32_t* sparse_to_dense_map,
    bool* rdma_to_attn_map,
    bool* attn_to_rdma_map,
    uint8_t* token_rank_mask,
    int32_t* num_tokens_for_experts,
    bool* local_expert_routing_map,
    int32_t* per_expert_token_counts,
    void* scan_tmp,
    int node_rank,
    int local_rank,
    int num_tokens_per_rank,
    int hidden_dim,
    int num_nodes,
    int num_ranks_per_node,
    int experts_per_rank,
    musaStream_t stream
) {
    if (per_expert_token_counts != nullptr) {
        // Fused scan path accumulates counts with atomicAdd.
        MUSA_CHECK(musaMemsetAsync(
            per_expert_token_counts, 0, experts_per_rank * sizeof(int32_t), stream));
    }

    // MNNVL configurations (> 32 GPUs per LSA domain) are not yet supported: the scan
    // kernel uses warp-reduction (LSA_TEAM_SIZE <= 32) and HYBRIDEP_SWITCH_LSA_TEAM_SIZE
    // is only instantiated up to 32. Extend both when adding MNNVL support.
    EP_HOST_ASSERT(num_ranks_per_node <= 32 && "metadata_preprocessing: LSA team size > 32 not yet supported (MNNVL)");

    HYBRIDEP_SWITCH_NUM_LSA_TEAMS(num_nodes, {
        HYBRIDEP_SWITCH_LSA_TEAM_SIZE(num_ranks_per_node, {
            using HybridEPType = ::hybrid_ep::hybrid_ep<MAX_SUPPORTED_TOKENS_PER_RANK, NUM_LSA_TEAMS, LSA_TEAM_SIZE>;
            HybridEPType::template metadata_preprocessing<
                HYBRIDEP_NUM_THREADS_PER_BLOCK_PREPROCESSING, HYBRIDEP_NUM_BLOCKS_PREPROCESSING>(
                global_routing_map,
                reinterpret_cast<::hybrid_ep::tmp_state_t*>(scan_tmp),
                sparse_to_dense_map,
                rdma_to_attn_map,
                attn_to_rdma_map,
                token_rank_mask,
                num_tokens_for_experts,
                local_expert_routing_map,
                per_expert_token_counts,
                node_rank,
                local_rank,
                num_tokens_per_rank,
                num_ranks_per_node,
                experts_per_rank,
                stream
            );
        });
    });
}

size_t get_preprocessing_scan_tmp_size(int num_ranks_per_node) {
    return HYBRIDEP_NUM_BLOCKS_PREPROCESSING * num_ranks_per_node * sizeof(::hybrid_ep::tmp_state_t);
}

// ============================================================================
// Dispatch wrapper implementation
// ============================================================================

// Helper to populate dispatch_kernel_param_t from DispatchParams
template<typename TOKEN_DATA_TYPE, int LSA_TEAM_SIZE>
::hybrid_ep::dispatch_kernel_param_t<TOKEN_DATA_TYPE, LSA_TEAM_SIZE>
build_dispatch_param(const DispatchParams& params) {
    ::hybrid_ep::dispatch_kernel_param_t<TOKEN_DATA_TYPE, LSA_TEAM_SIZE> kp{};
    // Model configuration
    kp.hidden_dim = params.hidden_dim;
    kp.experts_per_rank = params.experts_per_rank;
    kp.num_of_ranks_per_node = params.num_ranks_per_node;
    // User input buffers
    kp.attn_input_token = reinterpret_cast<const TOKEN_DATA_TYPE*>(params.attn_input_token);
    kp.attn_input_prob = params.attn_input_prob;
    kp.attn_input_token_scaling_factor = params.attn_input_scaling_factor;

    // Copy IPC buffer pointers from HOST arrays into embedded param struct arrays.
    // This allows fast __grid_constant__ access in the kernel (vs slow global memory indirection).
    for (int i = 0; i < params.num_ranks_per_node; i++) {
        kp.expert_output_token[i] =
            reinterpret_cast<TOKEN_DATA_TYPE*>(params.expert_output_token_ptrs[i]);
        kp.expert_output_prob[i] = params.expert_output_prob_ptrs ?
            params.expert_output_prob_ptrs[i] : nullptr;
        kp.expert_output_scaling_factor[i] = params.expert_output_scaling_factor_ptrs ?
            params.expert_output_scaling_factor_ptrs[i] : nullptr;
    }

    // Metadata and sync flags
    kp.rdma_to_attn_map = params.rdma_to_attn_map;
    kp.attn_to_rdma_map = params.attn_to_rdma_map;
    kp.sparse_to_dense_map = params.sparse_to_dense_map;
    kp.expected_rdma_flag_value = params.expected_rdma_flag_value;
    kp.expected_intra_node_flag_value = params.expected_intra_node_flag_value;
    kp.rdma_inter_node_group_flags = params.rdma_inter_node_group_flags;
    kp.intra_node_write_completion_flags = params.intra_node_write_completion_flags;
    kp.dispatch_grid_barrier_counter = params.dispatch_grid_barrier_counter;

    // Runtime config
    kp.local_rank = params.local_rank;
    kp.node_rank = params.node_rank;
    kp.num_of_tokens_per_rank = params.num_tokens_per_rank;

    // Pass device communicators and windows
    kp.dcomms = params.dcomms;
    kp.mccl_window = params.mccl_window;
    kp.num_gin_comms = params.num_gin_comms;
    kp.num_ctx_per_comm = params.num_ctx_per_comm;
    kp.gin_base_ptr = params.gin_base_ptr;
    kp.signals_base = params.signals_base;
    // Use offsets relative to gin_base_ptr
    kp.mr_info = {
               .attn_input_token_offset = params.mr_info.attn_input_token_offset,
               .attn_input_prob_offset = params.mr_info.attn_input_prob_offset,
               .attn_input_scaling_factor_offset = params.mr_info.attn_input_scaling_factor_offset,
               // Batched staging parameters (packed layout)
               .rdma_send_staging_offset = params.mr_info.rdma_send_staging_offset,
               .rdma_inter_node_group_packed_offset = params.mr_info.rdma_inter_node_group_packed_offset,
               .bytes_per_entry = params.mr_info.bytes_per_entry,
               .max_tokens_per_dest = params.mr_info.max_tokens_per_dest,
               // Streaming signal parameters
               .signals_tail_base = params.mr_info.signals_tail_base,
               .num_max_rdma_chunked_send_tokens = params.mr_info.num_max_rdma_chunked_send_tokens
            };

    return kp;
}

__device__ __forceinline__ void ht_copy_bytes_16b(void* dst, const void* src, int bytes) {
    auto* dst_vec = reinterpret_cast<uint4*>(dst);
    const auto* src_vec = reinterpret_cast<const uint4*>(src);
    const int vec_count = bytes / static_cast<int>(sizeof(uint4));
    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        dst_vec[i] = src_vec[i];
    }

    const int tail = bytes - vec_count * static_cast<int>(sizeof(uint4));
    if (tail != 0) {
        auto* dst_bytes = reinterpret_cast<uint8_t*>(dst) +
            vec_count * static_cast<int>(sizeof(uint4));
        const auto* src_bytes = reinterpret_cast<const uint8_t*>(src) +
            vec_count * static_cast<int>(sizeof(uint4));
        for (int i = threadIdx.x; i < tail; i += blockDim.x) {
            dst_bytes[i] = src_bytes[i];
        }
    }
}

template<typename TOKEN_DATA_TYPE, int LSA_TEAM_SIZE, bool FORWARD_DISPATCH>
__global__ void ht_dispatch_single_node_direct_kernel(
    const __grid_constant__ ::hybrid_ep::dispatch_kernel_param_t<TOKEN_DATA_TYPE, LSA_TEAM_SIZE> param) {
    const int pair_idx = blockIdx.x;
    const int token_idx = pair_idx / param.num_of_ranks_per_node;
    const int dst_rank = pair_idx - token_idx * param.num_of_ranks_per_node;
    if (token_idx >= param.num_of_tokens_per_rank || dst_rank >= param.num_of_ranks_per_node) {
        return;
    }

    const int s2d_idx =
        (param.node_rank * param.num_of_tokens_per_rank + token_idx) *
        param.num_of_ranks_per_node + dst_rank;
    const int output_idx = param.sparse_to_dense_map[s2d_idx];
    if (output_idx < 0) {
        return;
    }

    const int token_bytes = param.hidden_dim * static_cast<int>(sizeof(TOKEN_DATA_TYPE));
    const TOKEN_DATA_TYPE* token_src =
        param.attn_input_token + static_cast<size_t>(token_idx) * param.hidden_dim;
    TOKEN_DATA_TYPE* token_dst =
        param.expert_output_token[dst_rank] + static_cast<size_t>(output_idx) * param.hidden_dim;
    ht_copy_bytes_16b(token_dst, token_src, token_bytes);

    if constexpr (FORWARD_DISPATCH) {
        if (param.attn_input_prob != nullptr && param.expert_output_prob[dst_rank] != nullptr) {
            const int prob_elems = param.experts_per_rank * param.num_of_ranks_per_node;
            const int prob_bytes = prob_elems * static_cast<int>(sizeof(float));
            const float* prob_src =
                param.attn_input_prob + static_cast<size_t>(token_idx) * prob_elems;
            float* prob_dst =
                param.expert_output_prob[dst_rank] + static_cast<size_t>(output_idx) * prob_elems;
            ht_copy_bytes_16b(prob_dst, prob_src, prob_bytes);
        }
    }

    if constexpr (std::is_same_v<TOKEN_DATA_TYPE, uint8_t>) {
        if (param.attn_input_token_scaling_factor != nullptr &&
            param.expert_output_scaling_factor[dst_rank] != nullptr) {
            const int scale_elems = param.hidden_dim / 128;
            const int scale_bytes = scale_elems * static_cast<int>(sizeof(float));
            const float* scale_src =
                param.attn_input_token_scaling_factor +
                static_cast<size_t>(token_idx) * scale_elems;
            float* scale_dst =
                param.expert_output_scaling_factor[dst_rank] +
                static_cast<size_t>(output_idx) * scale_elems;
            ht_copy_bytes_16b(scale_dst, scale_src, scale_bytes);
        }
    }
}

// Template dispatch launcher for forward/backward and sync modes
template<bool FORWARD_DISPATCH>
void dispatch_impl(
    const DispatchParams& params,
    int max_tokens_per_rank,
    int num_nodes,
    bool use_fp8,
    musaStream_t stream
) {
    HYBRIDEP_SWITCH_DATATYPE(use_fp8, {
        HYBRIDEP_SWITCH_NUM_LSA_TEAMS(num_nodes, {
            HYBRIDEP_SWITCH_LSA_TEAM_SIZE(params.num_ranks_per_node, {
                // TMA requires prob buffer (experts_per_node * sizeof(float)) to be 16B aligned
                // Check alignment at runtime now that experts_per_rank is dynamic
                const int experts_per_node = params.experts_per_rank * params.num_ranks_per_node;
                assert((experts_per_node * sizeof(float)) % 16 == 0 &&
                       "experts_per_node must be multiple of 4 for TMA alignment");

                using HybridEPType = ::hybrid_ep::hybrid_ep<
                    MAX_SUPPORTED_TOKENS_PER_RANK,
                    NUM_LSA_TEAMS,
                    LSA_TEAM_SIZE>;

                auto kp = build_dispatch_param<TOKEN_DATA_TYPE, LSA_TEAM_SIZE>(params);

                if constexpr (NUM_LSA_TEAMS == 1) {
                    constexpr int kBlockSize = MCCL_EP_HT_DIRECT_BLOCK_SIZE;
                    const int grid_size = params.num_tokens_per_rank * params.num_ranks_per_node;
                    ht_dispatch_single_node_direct_kernel<TOKEN_DATA_TYPE, LSA_TEAM_SIZE, FORWARD_DISPATCH>
                        <<<grid_size, kBlockSize, 0, stream>>>(kp);
                    MUSA_CHECK(musaGetLastError());
                    return;
                }

                HybridEPType::template dispatch<
                    TOKEN_DATA_TYPE,
                    HYBRIDEP_DISPATCH_NUM_OF_STAGES,
                    HYBRIDEP_DISPATCH_NUM_OF_IN_FLIGHT_S2G,
                    HT_OF_NUM_TOKENS_PER_CHUNK,
                    HYBRIDEP_DISPATCH_NUM_OF_BLOCKS,
                    FORWARD_DISPATCH>(kp, stream);
            });
        });
    });
}

void call_dispatch(
    const DispatchParams& params,
    int max_tokens_per_rank,
    int num_nodes,
    bool use_fp8,
    bool forward_dispatch,
    musaStream_t stream
) {
    // Dispatch based on forward/backward and sync mode
    if (forward_dispatch) {
        dispatch_impl<true>(
            params, max_tokens_per_rank,
            num_nodes, use_fp8, stream);

    } else {
        dispatch_impl<false>(
            params, max_tokens_per_rank,
            num_nodes, use_fp8, stream);

    }
}

// ============================================================================
// Combine wrapper implementation
// ============================================================================

// Helper to populate combine_kernel_param_t from CombineParams
template<int LSA_TEAM_SIZE>
::hybrid_ep::combine_kernel_param_t<LSA_TEAM_SIZE>
build_combine_param(const CombineParams& params) {
    ::hybrid_ep::combine_kernel_param_t<LSA_TEAM_SIZE> kp{};

    // Copy IPC buffer pointers from HOST arrays into embedded param struct arrays.
    // This allows fast __grid_constant__ access in the kernel (vs slow global memory indirection).
    for (int i = 0; i < params.num_ranks_per_node; i++) {
        kp.expert_input_token[i] = params.expert_input_token_ptrs[i];
        kp.expert_input_prob[i] = params.expert_input_prob_ptrs ?
            params.expert_input_prob_ptrs[i] : nullptr;
    }

    // Model configuration
    kp.hidden_dim = params.hidden_dim;
    kp.experts_per_rank = params.experts_per_rank;
    kp.num_of_ranks_per_node = params.num_ranks_per_node;
    // User output buffers
    kp.attn_output_token = reinterpret_cast<uint16_t*>(params.attn_output_token);
    kp.attn_output_prob = params.attn_output_prob;

    // RDMA buffers (multi-node only)
    kp.rdma_intra_node_red_token = params.rdma_intra_node_red_token;
    kp.rdma_intra_node_red_prob = params.rdma_intra_node_red_prob;
    kp.rdma_inter_node_group_token = params.combine_rdma_inter_node_group_token;
    kp.rdma_inter_node_group_prob = params.combine_rdma_inter_node_group_prob;

    // Metadata
    kp.sparse_to_dense_map = params.sparse_to_dense_map;
    kp.rdma_to_attn_map = params.rdma_to_attn_map;
    kp.attn_to_rdma_map = params.attn_to_rdma_map;

    // Sync flags
    kp.expected_rdma_flag_value = params.combine_expected_rdma_flag_value;
    kp.expected_intra_node_flag_value = params.combine_expected_intra_node_flag_value;
    kp.rdma_inter_node_group_flags = params.combine_rdma_inter_node_group_flags;
    kp.intra_node_write_completion_flags = params.combine_intra_node_write_completion_flags;

    // Runtime config
    kp.local_rank = params.local_rank;
    kp.node_rank = params.node_rank;
    kp.num_of_tokens_per_rank = params.num_tokens_per_rank;

    // Pass device communicators and windows
    kp.dcomms = params.dcomms;
    kp.mccl_window = params.mccl_window;
    kp.num_gin_comms = params.num_gin_comms;
    kp.num_ctx_per_comm = params.num_ctx_per_comm;
    kp.gin_base_ptr = params.gin_base_ptr;
    kp.signals_base = params.signals_base;
    kp.combine_signal_offset = params.combine_signal_offset;
    // Use offsets relative to gin_base_ptr
    kp.mr_info = {
               .rdma_intra_node_red_token_offset = params.mr_info.rdma_intra_node_red_token_offset,
               .combine_rdma_inter_node_group_token_offset = params.mr_info.combine_rdma_inter_node_group_token_offset,
               .rdma_intra_node_red_prob_offset = params.mr_info.rdma_intra_node_red_prob_offset,
               .combine_rdma_inter_node_group_prob_offset = params.mr_info.combine_rdma_inter_node_group_prob_offset
    };

    return kp;
}

template<int LSA_TEAM_SIZE, bool BACKWARD_COMBINE>
__global__ void ht_combine_single_node_direct_kernel(
    const __grid_constant__ ::hybrid_ep::combine_kernel_param_t<LSA_TEAM_SIZE> param) {
    const int token_idx = blockIdx.x;
    if (token_idx >= param.num_of_tokens_per_rank) {
        return;
    }

    const int s2d_base =
        (param.node_rank * param.num_of_tokens_per_rank + token_idx) *
        param.num_of_ranks_per_node;
    const int hidden_bf16x2 = param.hidden_dim / 2;
    auto* token_dst = reinterpret_cast<__mt_bfloat162*>(
        param.attn_output_token + static_cast<size_t>(token_idx) * param.hidden_dim);

    // Every hidden element reuses the same source row for a given rank.  The
    // old loop re-read this routing metadata from global memory for every
    // element (3.5K elements at hidden=7168).  Cache the small route once per
    // block; the direct kernel is one block per token, so this is race-free
    // and also reused by the backward probability combine below.
    __shared__ int route_idx_cache[32];
    if (threadIdx.x < param.num_of_ranks_per_node) {
        route_idx_cache[threadIdx.x] = param.sparse_to_dense_map[s2d_base + threadIdx.x];
    }
    __syncthreads();

    for (int elem = threadIdx.x; elem < hidden_bf16x2; elem += blockDim.x) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int rank = 0; rank < param.num_of_ranks_per_node; ++rank) {
            const int src_idx = route_idx_cache[rank];
            if (src_idx < 0) {
                continue;
            }

            const uint16_t* src_base =
                param.expert_input_token[rank] + static_cast<size_t>(src_idx) * param.hidden_dim;
            const auto* src_bf16x2 = reinterpret_cast<const __mt_bfloat162*>(src_base);
            const float2 src = __bfloat1622float2(src_bf16x2[elem]);
            acc.x += src.x;
            acc.y += src.y;
        }
        token_dst[elem] = __float22bfloat162_rn(acc);
    }

    if constexpr (BACKWARD_COMBINE) {
        if (param.attn_output_prob != nullptr) {
            const int prob_elems = param.experts_per_rank * param.num_of_ranks_per_node;
            float* prob_dst =
                param.attn_output_prob + static_cast<size_t>(token_idx) * prob_elems;
            for (int elem = threadIdx.x; elem < prob_elems; elem += blockDim.x) {
                float acc = 0.0f;
                for (int rank = 0; rank < param.num_of_ranks_per_node; ++rank) {
                    const int src_idx = route_idx_cache[rank];
                    if (src_idx < 0 || param.expert_input_prob[rank] == nullptr) {
                        continue;
                    }

                    const float* src_base =
                        param.expert_input_prob[rank] +
                        static_cast<size_t>(src_idx) * prob_elems;
                    acc += src_base[elem];
                }
                prob_dst[elem] = acc;
            }
        }
    }
}

template<int MAX_TOKENS_PER_RANK, int NUM_LSA_TEAMS, int LSA_TEAM_SIZE,
         bool BACKWARD_COMBINE>
__global__ void ht_combine_multinode_local_reduce_kernel(
    const __grid_constant__ ::hybrid_ep::combine_kernel_param_t<LSA_TEAM_SIZE> param) {
    const int remote_slot = blockIdx.x / param.num_of_tokens_per_rank;
    const int token_idx = blockIdx.x % param.num_of_tokens_per_rank;
    if (remote_slot >= NUM_LSA_TEAMS - 1) {
        return;
    }

    const int dst_node = remote_slot < param.node_rank ? remote_slot : remote_slot + 1;
    const int s2d_base =
        (dst_node * param.num_of_tokens_per_rank + token_idx) *
        param.num_of_ranks_per_node;
    const int hidden_bf16x2 = param.hidden_dim / 2;
    auto* token_dst = reinterpret_cast<__mt_bfloat162*>(
        param.rdma_intra_node_red_token +
        (static_cast<size_t>(remote_slot) * MAX_TOKENS_PER_RANK + token_idx) *
            param.hidden_dim);

    for (int elem = threadIdx.x; elem < hidden_bf16x2; elem += blockDim.x) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int rank = 0; rank < param.num_of_ranks_per_node; ++rank) {
            const int src_idx = param.sparse_to_dense_map[s2d_base + rank];
            if (src_idx < 0) {
                continue;
            }
            const auto* src = reinterpret_cast<const __mt_bfloat162*>(
                param.expert_input_token[rank] +
                static_cast<size_t>(src_idx) * param.hidden_dim);
            const float2 value = __bfloat1622float2(src[elem]);
            acc.x += value.x;
            acc.y += value.y;
        }
        token_dst[elem] = __float22bfloat162_rn(acc);
    }

    if constexpr (BACKWARD_COMBINE) {
        const int prob_elems = param.experts_per_rank * param.num_of_ranks_per_node;
        float* prob_dst = param.rdma_intra_node_red_prob +
            (static_cast<size_t>(remote_slot) * MAX_TOKENS_PER_RANK + token_idx) *
                prob_elems;
        for (int elem = threadIdx.x; elem < prob_elems; elem += blockDim.x) {
            float acc = 0.0f;
            for (int rank = 0; rank < param.num_of_ranks_per_node; ++rank) {
                const int src_idx = param.sparse_to_dense_map[s2d_base + rank];
                if (src_idx >= 0 && param.expert_input_prob[rank] != nullptr) {
                    acc += param.expert_input_prob[rank][
                        static_cast<size_t>(src_idx) * prob_elems + elem];
                }
            }
            prob_dst[elem] = acc;
        }
    }
}

template<int MAX_TOKENS_PER_RANK, int NUM_LSA_TEAMS, int LSA_TEAM_SIZE,
         bool BACKWARD_COMBINE>
__global__ void ht_combine_multinode_exchange_kernel(
    const __grid_constant__ ::hybrid_ep::combine_kernel_param_t<LSA_TEAM_SIZE> param) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    mcclGin net(param.dcomms[0], 0);
    mcclTeam world = mcclTeamWorld(param.dcomms[0]);
    const size_t token_bytes = static_cast<size_t>(param.hidden_dim) * sizeof(uint16_t);
    const int prob_elems = param.experts_per_rank * param.num_of_ranks_per_node;
    const size_t prob_bytes = static_cast<size_t>(prob_elems) * sizeof(float);

    for (int dst_node = 0; dst_node < NUM_LSA_TEAMS; ++dst_node) {
        if (dst_node == param.node_rank) {
            continue;
        }
        const int src_slot = dst_node < param.node_rank ? dst_node : dst_node - 1;
        const int dst_slot = param.node_rank < dst_node ? param.node_rank : param.node_rank - 1;
        const int remote_rank = dst_node * param.num_of_ranks_per_node + param.local_rank;

        for (int token_idx = 0; token_idx < param.num_of_tokens_per_rank; ++token_idx) {
            const size_t src_token_offset =
                param.mr_info.rdma_intra_node_red_token_offset +
                (static_cast<size_t>(src_slot) * MAX_TOKENS_PER_RANK + token_idx) *
                    token_bytes;
            const size_t dst_token_offset =
                param.mr_info.combine_rdma_inter_node_group_token_offset +
                (static_cast<size_t>(dst_slot) * MAX_TOKENS_PER_RANK + token_idx) *
                    token_bytes;
            net.put(world, remote_rank,
                    param.mccl_window, dst_token_offset,
                    param.mccl_window, src_token_offset,
                    token_bytes, mcclGin_None{}, mcclGin_None{}, mcclCoopThread());

            if constexpr (BACKWARD_COMBINE) {
                const size_t src_prob_offset =
                    param.mr_info.rdma_intra_node_red_prob_offset +
                    (static_cast<size_t>(src_slot) * MAX_TOKENS_PER_RANK + token_idx) *
                        prob_bytes;
                const size_t dst_prob_offset =
                    param.mr_info.combine_rdma_inter_node_group_prob_offset +
                    (static_cast<size_t>(dst_slot) * MAX_TOKENS_PER_RANK + token_idx) *
                        prob_bytes;
                net.put(world, remote_rank,
                        param.mccl_window, dst_prob_offset,
                        param.mccl_window, src_prob_offset,
                        prob_bytes, mcclGin_None{}, mcclGin_None{}, mcclCoopThread());
            }
        }

        constexpr int kMaxChunksPerRank =
            MAX_TOKENS_PER_RANK / HT_OF_NUM_TOKENS_PER_CHUNK;
        const unsigned signal_id = param.signals_base + param.combine_signal_offset +
            param.local_rank * (NUM_LSA_TEAMS * kMaxChunksPerRank) +
            param.node_rank * kMaxChunksPerRank;
        net.signal(world, remote_rank, mcclGin_SignalAdd{signal_id, 1},
                   mcclCoopThread(), mcclGin_None{},
                   musa::thread_scope_thread, musa::thread_scope_thread);
        net.flush(mcclCoopThread(), musa::memory_order_acquire);
    }
}

template<int MAX_TOKENS_PER_RANK, int NUM_LSA_TEAMS, int LSA_TEAM_SIZE>
__global__ void ht_combine_multinode_wait_kernel(
    const __grid_constant__ ::hybrid_ep::combine_kernel_param_t<LSA_TEAM_SIZE> param) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    mcclGin net(param.dcomms[0], 0);
    constexpr int kMaxChunksPerRank =
        MAX_TOKENS_PER_RANK / HT_OF_NUM_TOKENS_PER_CHUNK;
    for (int src_node = 0; src_node < NUM_LSA_TEAMS; ++src_node) {
        if (src_node == param.node_rank) {
            continue;
        }
        const unsigned signal_id = param.signals_base + param.combine_signal_offset +
            param.local_rank * (NUM_LSA_TEAMS * kMaxChunksPerRank) +
            src_node * kMaxChunksPerRank;
        net.waitSignal(mcclCoopThread(), signal_id, param.expected_rdma_flag_value);
    }
}

template<int MAX_TOKENS_PER_RANK, int NUM_LSA_TEAMS, int LSA_TEAM_SIZE,
         bool BACKWARD_COMBINE>
__global__ void ht_combine_multinode_final_reduce_kernel(
    const __grid_constant__ ::hybrid_ep::combine_kernel_param_t<LSA_TEAM_SIZE> param) {
    const int token_idx = blockIdx.x;
    if (token_idx >= param.num_of_tokens_per_rank) {
        return;
    }

    const int s2d_base =
        (param.node_rank * param.num_of_tokens_per_rank + token_idx) *
        param.num_of_ranks_per_node;
    const int hidden_bf16x2 = param.hidden_dim / 2;
    auto* token_dst = reinterpret_cast<__mt_bfloat162*>(
        param.attn_output_token + static_cast<size_t>(token_idx) * param.hidden_dim);

    for (int elem = threadIdx.x; elem < hidden_bf16x2; elem += blockDim.x) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int rank = 0; rank < param.num_of_ranks_per_node; ++rank) {
            const int src_idx = param.sparse_to_dense_map[s2d_base + rank];
            if (src_idx < 0) {
                continue;
            }
            const auto* src = reinterpret_cast<const __mt_bfloat162*>(
                param.expert_input_token[rank] +
                static_cast<size_t>(src_idx) * param.hidden_dim);
            const float2 value = __bfloat1622float2(src[elem]);
            acc.x += value.x;
            acc.y += value.y;
        }
        for (int src_node = 0; src_node < NUM_LSA_TEAMS; ++src_node) {
            if (src_node == param.node_rank) {
                continue;
            }
            const int src_slot = src_node < param.node_rank ? src_node : src_node - 1;
            const auto* src = reinterpret_cast<const __mt_bfloat162*>(
                param.rdma_inter_node_group_token +
                (static_cast<size_t>(src_slot) * MAX_TOKENS_PER_RANK + token_idx) *
                    param.hidden_dim);
            const float2 value = __bfloat1622float2(src[elem]);
            acc.x += value.x;
            acc.y += value.y;
        }
        token_dst[elem] = __float22bfloat162_rn(acc);
    }

    if constexpr (BACKWARD_COMBINE) {
        const int prob_elems = param.experts_per_rank * param.num_of_ranks_per_node;
        float* prob_dst = param.attn_output_prob + static_cast<size_t>(token_idx) * prob_elems;
        for (int elem = threadIdx.x; elem < prob_elems; elem += blockDim.x) {
            float acc = 0.0f;
            for (int rank = 0; rank < param.num_of_ranks_per_node; ++rank) {
                const int src_idx = param.sparse_to_dense_map[s2d_base + rank];
                if (src_idx >= 0 && param.expert_input_prob[rank] != nullptr) {
                    acc += param.expert_input_prob[rank][
                        static_cast<size_t>(src_idx) * prob_elems + elem];
                }
            }
            for (int src_node = 0; src_node < NUM_LSA_TEAMS; ++src_node) {
                if (src_node == param.node_rank) {
                    continue;
                }
                const int src_slot = src_node < param.node_rank ? src_node : src_node - 1;
                acc += param.rdma_inter_node_group_prob[
                    (static_cast<size_t>(src_slot) * MAX_TOKENS_PER_RANK + token_idx) *
                        prob_elems + elem];
            }
            prob_dst[elem] = acc;
        }
    }
}

// Template combine launcher for forward/backward
template<bool BACKWARD_COMBINE>
void combine_impl(
    const CombineParams& params,
    int max_tokens_per_rank,
    int num_nodes,
    musaStream_t stream
) {
    // HT combine doesn't support FP8, only BF16
    using TOKEN_DATA_TYPE = uint16_t;

        HYBRIDEP_SWITCH_NUM_LSA_TEAMS(num_nodes, {
            HYBRIDEP_SWITCH_LSA_TEAM_SIZE(params.num_ranks_per_node, {
                // TMA requires prob buffer (experts_per_node * sizeof(float)) to be 16B aligned
                const int experts_per_node = params.experts_per_rank * params.num_ranks_per_node;
                assert((experts_per_node * sizeof(float)) % 16 == 0 &&
                       "experts_per_node must be multiple of 4 for TMA alignment");

                using HybridEPType = ::hybrid_ep::hybrid_ep<
                    MAX_SUPPORTED_TOKENS_PER_RANK,
                    NUM_LSA_TEAMS,
                    LSA_TEAM_SIZE>;

                auto kp = build_combine_param<LSA_TEAM_SIZE>(params);

                if constexpr (NUM_LSA_TEAMS == 1) {
                    constexpr int kBlockSize = MCCL_EP_HT_DIRECT_BLOCK_SIZE;
                    ht_combine_single_node_direct_kernel<LSA_TEAM_SIZE, BACKWARD_COMBINE>
                        <<<params.num_tokens_per_rank, kBlockSize, 0, stream>>>(kp);
                    MUSA_CHECK(musaGetLastError());
                    return;
                }

                const char* fused_multinode = std::getenv("MCCL_EP_HT_FUSED_COMBINE");
                if (fused_multinode == nullptr || std::strcmp(fused_multinode, "1") != 0) {
                    // The CUDA-derived fused multi-node kernel relies on a TMA/mbarrier
                    // producer-consumer state machine that is not semantically preserved by
                    // the current MUSA barrier shims.  Keep the transport asynchronous, but
                    // put kernel boundaries between local reduction, RDMA exchange, signal
                    // wait, and final reduction so visibility and progress are unambiguous.
                    // The old fused path remains opt-in for targeted bring-up experiments.
                    constexpr int kBlockSize = 256;
                    const int local_reduce_blocks =
                        (NUM_LSA_TEAMS - 1) * params.num_tokens_per_rank;
                    ht_combine_multinode_local_reduce_kernel<
                        MAX_SUPPORTED_TOKENS_PER_RANK, NUM_LSA_TEAMS,
                        LSA_TEAM_SIZE, BACKWARD_COMBINE>
                        <<<local_reduce_blocks, kBlockSize, 0, stream>>>(kp);
                    ht_combine_multinode_exchange_kernel<
                        MAX_SUPPORTED_TOKENS_PER_RANK, NUM_LSA_TEAMS,
                        LSA_TEAM_SIZE, BACKWARD_COMBINE>
                        <<<1, 1, 0, stream>>>(kp);
                    ht_combine_multinode_wait_kernel<
                        MAX_SUPPORTED_TOKENS_PER_RANK, NUM_LSA_TEAMS, LSA_TEAM_SIZE>
                        <<<1, 1, 0, stream>>>(kp);
                    ht_combine_multinode_final_reduce_kernel<
                        MAX_SUPPORTED_TOKENS_PER_RANK, NUM_LSA_TEAMS,
                        LSA_TEAM_SIZE, BACKWARD_COMBINE>
                        <<<params.num_tokens_per_rank, kBlockSize, 0, stream>>>(kp);
                    MUSA_CHECK(musaGetLastError());
                    return;
                }

                // Select config based on NUM_LSA_TEAMS (single-node: 12 stages/2 pipelines, multi-node: 5 stages/1 pipeline)
                constexpr int num_stages_g2s = (NUM_LSA_TEAMS == 1)
                    ? HYBRIDEP_COMBINE_SINGLENODE_NUM_OF_STAGES_G2S
                    : HYBRIDEP_COMBINE_MULTINODE_NUM_OF_STAGES_G2S;
                constexpr int num_stages_s2g = (NUM_LSA_TEAMS == 1)
                    ? HYBRIDEP_COMBINE_SINGLENODE_NUM_OF_STAGES_S2G
                    : HYBRIDEP_COMBINE_MULTINODE_NUM_OF_STAGES_S2G;

                HybridEPType::template combine<
                    num_stages_g2s,
                    num_stages_s2g,
                    HT_OF_NUM_TOKENS_PER_CHUNK,
                    HYBRIDEP_COMBINE_NUM_OF_TOKENS_PER_GROUP,
                    HYBRIDEP_COMBINE_NUM_OF_BLOCKS,
                    HYBRIDEP_COMBINE_NUM_OF_ADDITIONAL_IN_FLIGHT_S2G,
                    BACKWARD_COMBINE>(kp, stream);
            });
        });
}

void call_combine(
    const CombineParams& params,
    int max_tokens_per_rank,
    int num_nodes,
    bool backward_combine,
    musaStream_t stream
) {
    if (backward_combine) {
        combine_impl<true>(
            params, max_tokens_per_rank,
            num_nodes, stream);
    } else {
        combine_impl<false>(
            params, max_tokens_per_rank,
            num_nodes, stream);
    }
}

} // namespace hybridep
} // namespace mccl_ep
