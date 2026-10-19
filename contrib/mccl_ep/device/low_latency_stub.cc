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

#include "include/common.hpp"

namespace mccl_ep {
namespace internode_ll {

void clean_low_latency_buffer(int*, int, int*, int, musaStream_t) {}

void dispatch(const void*, const int64_t*, void*, void*, int*, int64_t*, int*,
              void*, void*, int*, size_t, size_t, size_t, int*, int, int*,
              int64_t*, int, int, int, int, int, int, int, bool, bool, bool,
              int, bool, int, mcclDevComm*, const mcclWindow_t*, unsigned, void*,
              int, musaStream_t) {}

void combine(const void*, const int*, const int64_t*, const int64_t*,
             const float*, void*, void*, void*, int*, size_t, size_t, size_t,
             int*, int, int64_t*, int, int, int, int, int, int, int, bool, int,
             bool, int, mcclDevComm*, const mcclWindow_t*, unsigned, void*,
             int, musaStream_t) {}

} // namespace internode_ll
} // namespace mccl_ep
