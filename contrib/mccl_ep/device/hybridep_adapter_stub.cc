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

#include "hybridep_adapter.cuh"

namespace mccl_ep {
namespace hybridep {

void convert_topk_to_routing_map(
    const int64_t*, uint8_t*, int, int, int, musaStream_t) {}

void sparse_to_dense_prob(
    const int64_t*, const float*, float*, int, int, int, musaStream_t) {}

void sparse_to_dense_prob_combine(
    const float*, const bool*, float*, int, int, int, int, int, musaStream_t) {}

void dense_to_sparse_prob(
    const float*, const bool*, float*, int64_t*, int, int, int, int, int, musaStream_t) {}

void dense_to_sparse_prob_combine(
    const float*, const uint8_t*, float*, int64_t*, int, int, int, musaStream_t) {}

void call_metadata_preprocessing(
    const uint8_t*, int32_t*, bool*, bool*, uint8_t*, int32_t*, bool*, int32_t*,
    void*, int, int, int, int, int, int, int, musaStream_t) {}

size_t get_preprocessing_scan_tmp_size(int) {
  return 0;
}

void call_dispatch(
    const DispatchParams&, int, int, bool, bool, musaStream_t) {}

void call_combine(
    const CombineParams&, int, int, bool, musaStream_t) {}

} // namespace hybridep
} // namespace mccl_ep
