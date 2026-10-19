/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2024  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

/**
 * NVTX semantic headers require nvToolsExtPayload.h to be included beforehand.
 */

#ifndef MTTX_SEMANTIC_ID_COUNTERS_V1
#define MTTX_SEMANTIC_ID_COUNTERS_V1 2

/**
 * Flags to extend the semantics of counters.
 */
#define MTTX_COUNTERS_FLAGS_NONE  0

/**
 * Convert the fixed point value to a normalized floating point value.
 * Unsigned [0f : 1f] or signed [-1f : 1f] is determined by the underlying type
 * this flag is applied to.
 */
#define MTTX_COUNTERS_FLAG_NORMALIZE    (1 << 1)

/**
 *  Visual tools should apply scale and limits when graphing.
 */
#define MTTX_COUNTERS_FLAG_LIMIT_MIN    (1 << 2)
#define MTTX_COUNTERS_FLAG_LIMIT_MAX    (1 << 3)
#define MTTX_COUNTERS_FLAG_LIMITS \
    (MTTX_COUNTERS_FLAG_LIMIT_MIN | MTTX_COUNTERS_FLAG_LIMIT_MAX)

/**
 * Counter time scopes.
 */
#define MTTX_COUNTERS_FLAG_TIMESCOPE_POINT        (1 << 5)
#define MTTX_COUNTERS_FLAG_TIMESCOPE_SINCE_LAST   (2 << 5)
#define MTTX_COUNTERS_FLAG_TIMESCOPE_UNTIL_NEXT   (3 << 5)
#define MTTX_COUNTERS_FLAG_TIMESCOPE_SINCE_START  (4 << 5)

/**
 * Counter value types.
 */
#define MTTX_COUNTERS_FLAG_VALUETYPE_ABSOLUTE (1 << 10)
/** Delta to previous value of same counter type. */
#define MTTX_COUNTERS_FLAG_VALUETYPE_DELTA    (2 << 10)

/**
 * Datatypes for the `limits` union.
 */
#define MTTX_COUNTERS_LIMIT_I64 0
#define MTTX_COUNTERS_LIMIT_U64 1
#define MTTX_COUNTERS_LIMIT_F64 2

/**
 *\brief Specify counter semantics.
 */
typedef struct mttxSemanticsCounter_v1 {
    /** Header of the semantic extensions (with identifier, version, etc.). */
    struct mttxSemanticsHeader_v1 header;

    /** Flags to provide more context about the counter value. */
    uint64_t flags;

    /** Unit of the counter value (case-insensitive). */
    const char*  unit;

    /** Should be 1 if not used. */
    uint64_t unitScaleNumerator;

    /** Should be 1 if not used. */
    uint64_t unitScaleDenominator;

    /** Determines the used union member. Use defines `MTTX_COUNTER_LIMIT_*`. */
    int64_t limitType;

    /** Graph limits {minimum, maximum}. */
    union limits_t {
        int64_t  i64[2];
        uint64_t u64[2];
        double   d[2];
    } limits;
} mttxSemanticsCounter_t;

#endif /* MTTX_SEMANTIC_ID_COUNTERS_V1 */
