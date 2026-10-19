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

#pragma once

#include <exception>
#include <string>
#include <musa_runtime.h>

//==============================================================================
// Static Assert
//==============================================================================

#ifndef EP_STATIC_ASSERT
#define EP_STATIC_ASSERT(cond, reason) static_assert(cond, reason)
#endif

//==============================================================================
// Exception Handling
//==============================================================================

class EPException: public std::exception {
private:
    std::string message = {};

public:
    explicit EPException(const char *name, const char* file, const int line, const std::string& error) {
        message = std::string("Failed: ") + name + " error " + file + ":" + std::to_string(line) + " '" + error + "'";
    }

    const char *what() const noexcept override { return message.c_str(); }
};

#ifndef MUSA_CHECK
#define MUSA_CHECK(cmd) \
do { \
    musaError_t e = (cmd); \
    if (e != musaSuccess) { \
        throw EPException("MUSA", __FILE__, __LINE__, musaGetErrorString(e)); \
    } \
} while (0)
#endif

#ifndef EP_HOST_ASSERT
#define EP_HOST_ASSERT(cond) \
do { \
    if (not (cond)) { \
        throw EPException("Assertion", __FILE__, __LINE__, #cond); \
    } \
} while (0)
#endif

#ifndef EP_DEVICE_ASSERT
#ifndef EP_DEVICE_ASSERT_TRAP
#define EP_DEVICE_ASSERT_TRAP 0
#endif
#define EP_DEVICE_ASSERT(cond) \
do { \
    if (!(cond)) { \
        printf("Assertion failed: %s:%d, condition: %s\n", __FILE__, __LINE__, #cond); \
        if (EP_DEVICE_ASSERT_TRAP) \
            __trap(); \
    } \
} while (0)
#endif

//==============================================================================
// Kernel Launch Configuration
//==============================================================================

#ifndef SETUP_LAUNCH_CONFIG
#define SETUP_LAUNCH_CONFIG(sms, threads, stream) \
    int __num_sms = (sms); \
    int __num_threads = (threads); \
    auto __stream = (stream); \
    size_t __dynamic_smem_bytes = 0
#endif

#ifndef LAUNCH_KERNEL
#define LAUNCH_KERNEL(config, kernel, ...) \
do { \
    kernel<<<__num_sms, __num_threads, __dynamic_smem_bytes, __stream>>>(__VA_ARGS__); \
    musaError_t e = musaGetLastError(); \
    if (e != musaSuccess) { \
        EPException musa_exception("MUSA", __FILE__, __LINE__, musaGetErrorString(e)); \
        fprintf(stderr, "%s\n", musa_exception.what()); \
        throw musa_exception; \
    } \
} while (0)
#endif

#ifndef SET_SHARED_MEMORY_FOR_TMA
#define SET_SHARED_MEMORY_FOR_TMA(kernel) __dynamic_smem_bytes = smem_size
#endif

//==============================================================================
// Switch Macros for Template Dispatch
//==============================================================================

#define SWITCH_RANKS(case_macro) \
    switch (num_ranks) { \
        case 2: case_macro(2); \
        case 4: case_macro(4); \
        case 8: case_macro(8); \
        default: EP_HOST_ASSERT(false and "Unsupported ranks"); \
    } while(0)
#define SWITCH_RDMA_RANKS(rdma_ranks_val, case_macro) \
    do { switch (rdma_ranks_val) { \
        case 1:  case_macro(1);  break; \
        case 2:  case_macro(2);  break; \
        case 4:  case_macro(4);  break; \
        case 8:  case_macro(8);  break; \
        case 16: case_macro(16); break; \
        case 18: case_macro(18); break; \
        case 20: case_macro(20); break; \
        default: EP_HOST_ASSERT(false and "Unsupported RDMA ranks"); \
    } } while(0)

#define SWITCH_RANKS_WITH_DTYPE(dtype, case_macro) \
    switch (num_ranks) { \
        case 2: case_macro(dtype, 2); \
        case 4: case_macro(dtype, 4); \
        case 8: case_macro(dtype, 8); \
        default: EP_HOST_ASSERT(false and "Unsupported ranks"); \
    } while(0)

#define SWITCH_TYPES(case_macro) \
    switch (type) { \
        case MUSA_R_16BF: case_macro(mt_bfloat16); \
        default: EP_HOST_ASSERT(false and "Unsupported type"); \
    } while(0)

#define SWITCH_HIDDEN(case_macro) \
    switch (hidden) { \
        case 2048: case_macro(2048); \
        case 2560: case_macro(2560); \
        case 4096: case_macro(4096); \
        case 5120: case_macro(5120); \
        case 6144: case_macro(6144); /* For qwen3 coder */ \
        case 7168: case_macro(7168); \
        case 8192: case_macro(8192); \
        default: EP_HOST_ASSERT(false and "Unsupported hidden"); \
    } while(0)
