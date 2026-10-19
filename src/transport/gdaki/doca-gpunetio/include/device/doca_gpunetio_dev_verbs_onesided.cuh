/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/**
 * @file doca_gpunetio_dev_verbs_onesided.cuh
 * @brief GDAKI CUDA device functions for One-sided Shared QP ops
 *
 * @{
 */

#ifndef DOCA_GPUNETIO_DEV_VERBS_ONESIDED_CUH
#define DOCA_GPUNETIO_DEV_VERBS_ONESIDED_CUH

#include "doca_gpunetio_dev_verbs_qp.cuh"
#include "doca_gpunetio_dev_verbs_cq.cuh"

/* WQE payload must reach the NIC-visible domain before ready is published. */
__device__ __forceinline__ void doca_gpunetio_wqe_seq_fence() {
    mccl::utility::fenceReleaseSystem();
}

/**
 * Prepare one thread-scoped RDMA write in an already reserved WQE range.
 *
 * These prepare-only helpers let a warp reserve one contiguous range for several
 * independent callers. The caller remains responsible for publishing the full
 * range and submitting the final producer index.
 */
__device__ static __forceinline__ uint32_t doca_gpu_dev_verbs_put_wqe_count(size_t size) {
    uint32_t count = doca_gpu_dev_verbs_div_ceil_aligned_pow2_32bits(
        size, DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE_SHIFT);
    return count > 1 ? count : 1;
}

__device__ static __forceinline__ uint64_t doca_gpu_dev_verbs_prepare_put_reserved(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size, uint64_t base_wqe_idx) {
    size_t remaining_size = size;
    const uint32_t num_chunks = doca_gpu_dev_verbs_put_wqe_count(size);
    uint64_t wqe_idx = base_wqe_idx;

#pragma unroll 1
    for (uint64_t i = 0; i < num_chunks; i++) {
        wqe_idx = base_wqe_idx + i;
        const size_t chunk_size = remaining_size > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE
                                      ? DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE
                                      : remaining_size;
        struct doca_gpu_dev_verbs_wqe *wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);
        if (chunk_size > 0) {
            doca_gpu_dev_verbs_wqe_prepare_write(
                qp, wqe_ptr, wqe_idx, DOCA_GPUNETIO_IB_MLX5_OPCODE_RDMA_WRITE,
                DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE, 0,
                raddr.addr + (i * DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE), raddr.key,
                laddr.addr + (i * DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE), laddr.key,
                chunk_size);
        } else {
            doca_gpu_dev_verbs_wqe_prepare_nop(qp, wqe_ptr, wqe_idx,
                                               DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE);
        }
        remaining_size -= chunk_size;
    }
    return wqe_idx;
}

template <typename T>
__device__ static __forceinline__ uint64_t doca_gpu_dev_verbs_prepare_p_reserved(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr, T value,
    uint64_t wqe_idx) {
    struct doca_gpu_dev_verbs_wqe *wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);
    doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_header(
        qp, wqe_ptr, wqe_idx, DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE, raddr.addr, raddr.key,
        sizeof(T));
    doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_data<T>(qp, wqe_ptr, value);
    return wqe_idx;
}

template <enum doca_gpu_dev_verbs_signal_op sig_op>
__device__ static __forceinline__ uint64_t doca_gpu_dev_verbs_prepare_signal_reserved(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr sig_raddr,
    struct doca_gpu_dev_verbs_addr sig_laddr, uint64_t sig_val, uint64_t wqe_idx) {
    (void)sig_op;
    struct doca_gpu_dev_verbs_wqe *wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);
    doca_gpu_dev_verbs_wqe_prepare_atomic(
        qp, wqe_ptr, wqe_idx, DOCA_GPUNETIO_IB_MLX5_OPCODE_ATOMIC_FA,
        DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE, sig_raddr.addr, sig_raddr.key, sig_laddr.addr,
        sig_laddr.key, sizeof(uint64_t), sig_val, 0);
    return wqe_idx;
}

/* **************************************** PUT **************************************** */
template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_put_thread(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size, doca_gpu_dev_verbs_ticket_t *out_ticket) {
    struct doca_gpu_dev_verbs_wqe *wqe_ptr;
    uint64_t base_wqe_idx;
    uint64_t wqe_idx;
    size_t remaining_size = size;
    size_t size_;
    uint32_t num_chunks = doca_gpu_dev_verbs_div_ceil_aligned_pow2_32bits(
        size, DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE_SHIFT);
    num_chunks = num_chunks > 1 ? num_chunks : 1;

    DOCA_GPUNETIO_VERBS_ASSERT(out_ticket != NULL);
    DOCA_GPUNETIO_VERBS_ASSERT(qp != NULL);
    // DOCA_GPUNETIO_VERBS_ASSERT(qp->mem_type == DOCA_GPUNETIO_VERBS_MEM_TYPE_GPU);

    doca_gpunetio_wqe_seq_fence();
    base_wqe_idx = doca_gpu_dev_verbs_reserve_wq_slots<resource_sharing_mode>(qp, num_chunks);
#pragma unroll 1
    for (uint64_t i = 0; i < num_chunks; i++) {
        wqe_idx = base_wqe_idx + i;
        size_ = remaining_size > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE
                    ? DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE
                    : remaining_size;
        wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);

        [[likely]] if (size_ > 0) {
            doca_gpu_dev_verbs_wqe_prepare_write(
                qp, wqe_ptr, wqe_idx, DOCA_GPUNETIO_IB_MLX5_OPCODE_RDMA_WRITE,
                DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE, 0,
                raddr.addr + (i * DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE), raddr.key,
                laddr.addr + (i * DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE), laddr.key, size_);
        } else {
            doca_gpu_dev_verbs_wqe_prepare_nop(qp, wqe_ptr, wqe_idx,
                                               DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE);
        }
        remaining_size -= size_;
    }

    doca_gpunetio_wqe_seq_fence();
    doca_gpu_dev_verbs_mark_wqes_ready_and_submit<resource_sharing_mode,
                                                  DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                                  nic_handler, DOCA_GPUNETIO_VERBS_QP_SQ,
                                                  submission_mode>(qp, base_wqe_idx, wqe_idx);
    doca_gpunetio_wqe_seq_fence();

    *out_ticket = wqe_idx;
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_put_warp(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size, doca_gpu_dev_verbs_ticket_t *out_ticket) {
#if __MUSA_ARCH__ >= 510
    struct doca_gpu_dev_verbs_wqe *wqe_ptr;
    uint64_t base_wqe_idx = 0, wqe_idx;
    uint32_t base_wqe_idx_0 = 0, base_wqe_idx_1 = 0;
    uint32_t lane_idx = doca_gpu_dev_verbs_get_lane_id();

    DOCA_GPUNETIO_VERBS_ASSERT(size <= DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE);
    DOCA_GPUNETIO_VERBS_ASSERT(out_ticket != NULL);
    DOCA_GPUNETIO_VERBS_ASSERT(qp != NULL);

    if (lane_idx == 0) {
        base_wqe_idx = doca_gpu_dev_verbs_reserve_wq_slots<resource_sharing_mode>(
            qp, DOCA_GPUNETIO_VERBS_WARP_SIZE);
        base_wqe_idx_0 = (uint32_t)base_wqe_idx;
        base_wqe_idx_1 = (uint32_t)(base_wqe_idx >> 32);
    }
    __syncwarp();

    base_wqe_idx_0 = __reduce_max_sync(DOCA_GPUNETIO_VERBS_WARP_FULL_MASK, base_wqe_idx_0);
    base_wqe_idx_1 = __reduce_max_sync(DOCA_GPUNETIO_VERBS_WARP_FULL_MASK, base_wqe_idx_1);
    base_wqe_idx = ((uint64_t)base_wqe_idx_1) << 32 | base_wqe_idx_0;

    wqe_idx = base_wqe_idx + lane_idx;
    wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);

    doca_gpu_dev_verbs_wqe_prepare_write(qp, wqe_ptr, wqe_idx,
                                         DOCA_GPUNETIO_IB_MLX5_OPCODE_RDMA_WRITE,
                                         DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE, 0, raddr.addr,
                                         raddr.key, laddr.addr, laddr.key, size);

    __syncwarp();
    if (lane_idx == 0) {
        doca_gpu_dev_verbs_mark_wqes_ready_and_submit<
            resource_sharing_mode, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU, nic_handler,
            DOCA_GPUNETIO_VERBS_QP_SQ, submission_mode>(
            qp, base_wqe_idx, base_wqe_idx + DOCA_GPUNETIO_VERBS_WARP_SIZE - 1);
    }
    __syncwarp();

    *out_ticket = wqe_idx;
#else
    printf("__MUSA_ARCH__ < 510, WARP mode not enabled\n");
    *out_ticket = 0;
#endif
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_exec_scope exec_scope = DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_put(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size, doca_gpu_dev_verbs_ticket_t *out_ticket) {
    if (exec_scope == DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD)
        doca_gpu_dev_verbs_put_thread<resource_sharing_mode, nic_handler, submission_mode>(
            qp, raddr, laddr, size, out_ticket);
    if (exec_scope == DOCA_GPUNETIO_VERBS_EXEC_SCOPE_WARP)
        doca_gpu_dev_verbs_put_warp<resource_sharing_mode, nic_handler, submission_mode>(
            qp, raddr, laddr, size, out_ticket);
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_exec_scope exec_scope = DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_put(struct doca_gpu_dev_verbs_qp *qp,
                                                              struct doca_gpu_dev_verbs_addr raddr,
                                                              struct doca_gpu_dev_verbs_addr laddr,
                                                              size_t size) {
    uint64_t ticket;
    doca_gpu_dev_verbs_put<resource_sharing_mode, nic_handler, exec_scope, submission_mode>(
        qp, raddr, laddr, size, &ticket);
}

/* **************************************** GET **************************************** */
template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_get_thread(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size,
    doca_gpu_dev_verbs_ticket_t *out_ticket) {
    uint32_t num_chunks = doca_gpu_dev_verbs_div_ceil_aligned_pow2_32bits(
        size, DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE_SHIFT);
    num_chunks = num_chunks > 1 ? num_chunks : 1;

    DOCA_GPUNETIO_VERBS_ASSERT(out_ticket != NULL);
    DOCA_GPUNETIO_VERBS_ASSERT(qp != NULL);

    doca_gpunetio_wqe_seq_fence();
    const uint64_t base_wqe_idx =
        doca_gpu_dev_verbs_reserve_wq_slots<resource_sharing_mode>(qp, num_chunks);
    uint64_t wqe_idx = base_wqe_idx;
    size_t remaining_size = size;
#pragma unroll 1
    for (uint32_t i = 0; i < num_chunks; i++) {
        wqe_idx = base_wqe_idx + i;
        const size_t chunk_size = remaining_size > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE
                                      ? DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE
                                      : remaining_size;
        struct doca_gpu_dev_verbs_wqe *wqe_ptr =
            doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);
        if (chunk_size > 0) {
            doca_gpu_dev_verbs_wqe_prepare_read(
                qp, wqe_ptr, wqe_idx, DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE,
                raddr.addr + i * DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE, raddr.key,
                laddr.addr + i * DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE, laddr.key,
                chunk_size);
        } else {
            doca_gpu_dev_verbs_wqe_prepare_nop(
                qp, wqe_ptr, wqe_idx, DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE);
        }
        remaining_size -= chunk_size;
    }

    doca_gpunetio_wqe_seq_fence();
    doca_gpu_dev_verbs_mark_wqes_ready_and_submit<resource_sharing_mode,
                                                  DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                                  nic_handler, DOCA_GPUNETIO_VERBS_QP_SQ,
                                                  submission_mode>(qp, base_wqe_idx, wqe_idx);
    doca_gpunetio_wqe_seq_fence();
    *out_ticket = wqe_idx;
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_get(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size,
    doca_gpu_dev_verbs_ticket_t *out_ticket) {
    doca_gpu_dev_verbs_get_thread<resource_sharing_mode, nic_handler, submission_mode>(
        qp, raddr, laddr, size, out_ticket);
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_get(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size) {
    doca_gpu_dev_verbs_ticket_t ticket;
    doca_gpu_dev_verbs_get<resource_sharing_mode, nic_handler, submission_mode>(
        qp, raddr, laddr, size, &ticket);
}

/* **************************************** PUT INLINE **************************************** */

template <typename T,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_p_thread(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr, T value,
    doca_gpu_dev_verbs_ticket_t *out_ticket) {
    uint64_t wqe_idx;
    struct doca_gpu_dev_verbs_wqe *wqe_ptr;

    DOCA_GPUNETIO_VERBS_ASSERT(out_ticket != NULL);
    DOCA_GPUNETIO_VERBS_ASSERT(qp != NULL);
    // DOCA_GPUNETIO_VERBS_ASSERT(qp->mem_type == DOCA_GPUNETIO_VERBS_MEM_TYPE_GPU);

    wqe_idx = doca_gpu_dev_verbs_reserve_wq_slots<resource_sharing_mode>(qp, 1);
    wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);

    doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_header(qp, wqe_ptr, wqe_idx,
                                                         DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE,
                                                         raddr.addr, raddr.key, sizeof(T));
    doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_data<T>(qp, wqe_ptr, value);
    doca_gpu_dev_verbs_mark_wqes_ready_and_submit<resource_sharing_mode,
                                                  DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                                  nic_handler, DOCA_GPUNETIO_VERBS_QP_SQ,
                                                  submission_mode>(qp, wqe_idx, wqe_idx);

    *out_ticket = wqe_idx;
}

template <typename T,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_p_warp(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr, T value,
    doca_gpu_dev_verbs_ticket_t *out_ticket) {
    *out_ticket = 0;
}

template <typename T,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_exec_scope exec_scope = DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_p(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr, T value,
    doca_gpu_dev_verbs_ticket_t *out_ticket) {
    if (exec_scope == DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD)
        doca_gpu_dev_verbs_p_thread<T, resource_sharing_mode, nic_handler, submission_mode>(
            qp, raddr, value, out_ticket);
    if (exec_scope == DOCA_GPUNETIO_VERBS_EXEC_SCOPE_WARP)
        doca_gpu_dev_verbs_p_warp<T, resource_sharing_mode, nic_handler, submission_mode>(
            qp, raddr, value, out_ticket);
}

template <typename T,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_exec_scope exec_scope = DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_p(struct doca_gpu_dev_verbs_qp *qp,
                                                            struct doca_gpu_dev_verbs_addr raddr,
                                                            T value) {
    uint64_t ticket;
    doca_gpu_dev_verbs_p<T, resource_sharing_mode, nic_handler, exec_scope, submission_mode>(
        qp, raddr, value, &ticket);
}

/* **************************************** PUT SIGNAL **************************************** */

template <enum doca_gpu_dev_verbs_signal_op sig_op,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_put_signal_thread(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size, struct doca_gpu_dev_verbs_addr sig_raddr,
    struct doca_gpu_dev_verbs_addr sig_laddr, uint64_t sig_val,
    doca_gpu_dev_verbs_ticket_t *out_ticket) {
    struct doca_gpu_dev_verbs_wqe *wqe_ptr;
    uint64_t base_wqe_idx;
    uint64_t wqe_idx;
    size_t remaining_size = size;
    size_t size_;

    uint32_t num_chunks = doca_gpu_dev_verbs_div_ceil_aligned_pow2_32bits(
        size, DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE_SHIFT);
    num_chunks = num_chunks > 1 ? num_chunks : 1;

    DOCA_GPUNETIO_VERBS_ASSERT(out_ticket != NULL);
    DOCA_GPUNETIO_VERBS_ASSERT(qp != NULL);
    DOCA_GPUNETIO_VERBS_ASSERT(qp->mem_type == DOCA_GPUNETIO_VERBS_MEM_TYPE_GPU);

    doca_gpunetio_wqe_seq_fence();
    base_wqe_idx = doca_gpu_dev_verbs_reserve_wq_slots<resource_sharing_mode>(qp, num_chunks + 1);

#pragma unroll 1
    for (uint64_t i = 0; i < num_chunks; i++) {
        wqe_idx = base_wqe_idx + i;
        size_ = remaining_size > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE
                    ? DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE
                    : remaining_size;

        wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);

        [[likely]] if (size_ > 0) {
            doca_gpu_dev_verbs_wqe_prepare_write(
                qp, wqe_ptr, wqe_idx, DOCA_GPUNETIO_IB_MLX5_OPCODE_RDMA_WRITE,
                DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE, 0,
                raddr.addr + (i * DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE), raddr.key,
                laddr.addr + (i * DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE), laddr.key, size_);
        } else {
            doca_gpu_dev_verbs_wqe_prepare_nop(qp, wqe_ptr, wqe_idx,
                                               DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE);
        }
        remaining_size -= size_;
    }

    ++wqe_idx;

    wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);

    doca_gpu_dev_verbs_wqe_prepare_atomic(
        qp, wqe_ptr, wqe_idx, DOCA_GPUNETIO_IB_MLX5_OPCODE_ATOMIC_FA,
        DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE, sig_raddr.addr, sig_raddr.key, sig_laddr.addr,
        sig_laddr.key, sizeof(uint64_t), sig_val, 0);

    doca_gpunetio_wqe_seq_fence();
    doca_gpu_dev_verbs_mark_wqes_ready_and_submit<resource_sharing_mode,
                                                  DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                                  nic_handler, DOCA_GPUNETIO_VERBS_QP_SQ,
                                                  submission_mode>(qp, base_wqe_idx, wqe_idx);
    doca_gpunetio_wqe_seq_fence();

    *out_ticket = wqe_idx;
}

template <enum doca_gpu_dev_verbs_signal_op sig_op,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_put_signal_warp(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size, struct doca_gpu_dev_verbs_addr sig_raddr,
    struct doca_gpu_dev_verbs_addr sig_laddr, uint64_t sig_val,
    doca_gpu_dev_verbs_ticket_t *out_ticket) {
    *out_ticket = 0;
}

template <enum doca_gpu_dev_verbs_signal_op sig_op,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_exec_scope exec_scope = DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_put_signal(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size, struct doca_gpu_dev_verbs_addr sig_raddr,
    struct doca_gpu_dev_verbs_addr sig_laddr, uint64_t sig_val,
    doca_gpu_dev_verbs_ticket_t *out_ticket) {
    if (exec_scope == DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD)
        doca_gpu_dev_verbs_put_signal_thread<sig_op, resource_sharing_mode, nic_handler,
                                             submission_mode>(
            qp, raddr, laddr, size, sig_raddr, sig_laddr, sig_val, out_ticket);
    if (exec_scope == DOCA_GPUNETIO_VERBS_EXEC_SCOPE_WARP)
        doca_gpu_dev_verbs_put_signal_warp<sig_op, resource_sharing_mode, nic_handler,
                                           submission_mode>(
            qp, raddr, laddr, size, sig_raddr, sig_laddr, sig_val, out_ticket);
}

template <enum doca_gpu_dev_verbs_signal_op sig_op,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_exec_scope exec_scope = DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_put_signal(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr,
    struct doca_gpu_dev_verbs_addr laddr, size_t size, struct doca_gpu_dev_verbs_addr sig_raddr,
    struct doca_gpu_dev_verbs_addr sig_laddr, uint64_t sig_val) {
    uint64_t ticket;
    doca_gpu_dev_verbs_put_signal<sig_op, resource_sharing_mode, nic_handler, exec_scope,
                                  submission_mode>(
        qp, raddr, laddr, size, sig_raddr, sig_laddr, sig_val, &ticket);
}

template <typename T, enum doca_gpu_dev_verbs_signal_op sig_op,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_p_signal(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr, T value,
    struct doca_gpu_dev_verbs_addr sig_raddr, struct doca_gpu_dev_verbs_addr sig_laddr,
    uint64_t sig_val, doca_gpu_dev_verbs_ticket_t *out_ticket) {
    struct doca_gpu_dev_verbs_wqe *wqe_ptr;
    uint64_t base_wqe_idx;
    uint64_t wqe_idx;

    DOCA_GPUNETIO_VERBS_ASSERT(out_ticket != NULL);
    DOCA_GPUNETIO_VERBS_ASSERT(qp != NULL);
    // DOCA_GPUNETIO_VERBS_ASSERT(qp->mem_type == DOCA_GPUNETIO_VERBS_MEM_TYPE_GPU);

    base_wqe_idx = doca_gpu_dev_verbs_reserve_wq_slots<resource_sharing_mode>(qp, 2);
    wqe_idx = base_wqe_idx;
    wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);

    doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_header(qp, wqe_ptr, wqe_idx,
                                                         DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE,
                                                         raddr.addr, raddr.key, sizeof(T));
    doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_data<T>(qp, wqe_ptr, value);

    ++wqe_idx;
    wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);
    doca_gpu_dev_verbs_wqe_prepare_atomic(
        qp, wqe_ptr, wqe_idx, DOCA_GPUNETIO_IB_MLX5_OPCODE_ATOMIC_FA,
        DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE, sig_raddr.addr, sig_raddr.key, sig_laddr.addr,
        sig_laddr.key, sizeof(uint64_t), sig_val, 0);

    doca_gpu_dev_verbs_mark_wqes_ready_and_submit<resource_sharing_mode,
                                                  DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                                  nic_handler, DOCA_GPUNETIO_VERBS_QP_SQ,
                                                  submission_mode>(qp, base_wqe_idx, wqe_idx);

    *out_ticket = wqe_idx;
}

template <typename T, enum doca_gpu_dev_verbs_signal_op sig_op,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_p_signal(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr raddr, T value,
    struct doca_gpu_dev_verbs_addr sig_raddr, struct doca_gpu_dev_verbs_addr sig_laddr,
    uint64_t sig_val) {
    uint64_t ticket;
    doca_gpu_dev_verbs_p_signal<T, sig_op, resource_sharing_mode, nic_handler, submission_mode>(
        qp, raddr, value, sig_raddr, sig_laddr, sig_val, &ticket);
}

/* **************************************** SIGNAL **************************************** */

template <enum doca_gpu_dev_verbs_signal_op sig_op,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_signal_thread(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr sig_raddr,
    struct doca_gpu_dev_verbs_addr sig_laddr, uint64_t sig_val,
    doca_gpu_dev_verbs_ticket_t *out_ticket, int32_t mccl_rank, int32_t mccl_peer,
    uint32_t mccl_sig_id) {
    uint64_t wqe_idx;
    struct doca_gpu_dev_verbs_wqe *wqe_ptr;

    DOCA_GPUNETIO_VERBS_ASSERT(out_ticket != NULL);
    DOCA_GPUNETIO_VERBS_ASSERT(qp != NULL);

    (void)mccl_rank;
    (void)mccl_peer;
    (void)mccl_sig_id;

    doca_gpunetio_wqe_seq_fence();
    wqe_idx = doca_gpu_dev_verbs_reserve_wq_slots<resource_sharing_mode>(qp, 1);
    wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);
    doca_gpunetio_wqe_seq_fence();
    doca_gpu_dev_verbs_wqe_prepare_atomic(
        qp, wqe_ptr, wqe_idx, DOCA_GPUNETIO_IB_MLX5_OPCODE_ATOMIC_FA,
        DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE, sig_raddr.addr, sig_raddr.key, sig_laddr.addr,
        sig_laddr.key, sizeof(uint64_t), sig_val, 0);
    doca_gpunetio_wqe_seq_fence();
    doca_gpu_dev_verbs_mark_wqes_ready_and_submit<resource_sharing_mode,
                                                  DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                                  nic_handler, DOCA_GPUNETIO_VERBS_QP_SQ,
                                                  submission_mode>(qp, wqe_idx, wqe_idx);
    doca_gpunetio_wqe_seq_fence();
    *out_ticket = wqe_idx;
}

template <enum doca_gpu_dev_verbs_signal_op sig_op,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_signal_warp(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr sig_raddr,
    struct doca_gpu_dev_verbs_addr sig_laddr, uint64_t sig_val,
    doca_gpu_dev_verbs_ticket_t *out_ticket) {
    *out_ticket = 0;
}

template <enum doca_gpu_dev_verbs_signal_op sig_op,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_exec_scope exec_scope = DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_signal(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr sig_raddr,
    struct doca_gpu_dev_verbs_addr sig_laddr, uint64_t sig_val,
    doca_gpu_dev_verbs_ticket_t *out_ticket, int32_t mccl_rank, int32_t mccl_peer,
    uint32_t mccl_sig_id) {
    if (exec_scope == DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD)
        doca_gpu_dev_verbs_signal_thread<sig_op, resource_sharing_mode, nic_handler,
                                         submission_mode>(
            qp, sig_raddr, sig_laddr, sig_val, out_ticket, mccl_rank, mccl_peer, mccl_sig_id);
    if (exec_scope == DOCA_GPUNETIO_VERBS_EXEC_SCOPE_WARP)
        doca_gpu_dev_verbs_signal_warp<sig_op, resource_sharing_mode, nic_handler,
                                       submission_mode>(
            qp, sig_raddr, sig_laddr, sig_val, out_ticket);
}

template <enum doca_gpu_dev_verbs_signal_op sig_op,
          enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO,
          enum doca_gpu_dev_verbs_submission_mode submission_mode =
              DOCA_GPUNETIO_VERBS_SUBMISSION_MODE_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_signal(
    struct doca_gpu_dev_verbs_qp *qp, struct doca_gpu_dev_verbs_addr sig_raddr,
    struct doca_gpu_dev_verbs_addr sig_laddr, uint64_t sig_val, int32_t mccl_rank,
    int32_t mccl_peer, uint32_t mccl_sig_id) {
    uint64_t ticket;
    doca_gpu_dev_verbs_signal<sig_op, resource_sharing_mode, nic_handler,
                              DOCA_GPUNETIO_VERBS_EXEC_SCOPE_THREAD, submission_mode>(
        qp, sig_raddr, sig_laddr, sig_val, &ticket, mccl_rank, mccl_peer, mccl_sig_id);
}

/* **************************************** OTHERS **************************************** */

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_wait(struct doca_gpu_dev_verbs_qp *qp,
                                                               doca_gpu_dev_verbs_ticket_t ticket) {
    doca_gpu_dev_verbs_poll_cq_at<resource_sharing_mode>(doca_gpu_dev_verbs_qp_get_cq_sq(qp),
                                                         ticket);
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_wait(struct doca_gpu_dev_verbs_qp *qp) {
    uint64_t ticket =
        doca_gpu_dev_verbs_atomic_read<uint64_t, resource_sharing_mode>(&qp->sq_rsvd_index);
    [[unlikely]] if (ticket == 0)
        return;
    --ticket;
    doca_gpu_dev_verbs_poll_cq_at<resource_sharing_mode>(doca_gpu_dev_verbs_qp_get_cq_sq(qp),
                                                         ticket);
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode =
              DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
          enum doca_gpu_dev_verbs_nic_handler nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO>
__device__ static __forceinline__ void doca_gpu_dev_verbs_fence(struct doca_gpu_dev_verbs_qp *qp) {
    // This is no-op in the current implementation
    return;
}

#endif /* DOCA_GPUNETIO_DEV_VERBS_ONESIDED_CUH */
