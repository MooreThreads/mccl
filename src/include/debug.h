/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_INT_DEBUG_H_
#define MCCL_INT_DEBUG_H_

#include "mccl.h"
#include "mccl_common.h"
#include <stdio.h>

#include <pthread.h>

// Conform to pthread and MTTX standard
#define MCCL_THREAD_NAMELEN 16

extern int mcclDebugLevel;
extern uint64_t mcclDebugMask;
extern FILE *mcclDebugFile;

void mcclDebugLog(mcclDebugLogLevel level, unsigned long flags, const char *filefunc, int line, const char *fmt, ...) __attribute__ ((format (printf, 5, 6)));
void mcclDebugEvent(mcclLogEventSeverity severity, mcclErrorDomain domain,
                    unsigned long flags, const char *filefunc, int line,
                    const char *fmt, ...) __attribute__ ((format (printf, 6, 7)));
extern __thread bool env_plugin_finalize;  // 用于避免 finalize 的时候调用 musa api

// Let code temporarily downgrade WARN into INFO
extern thread_local int mcclDebugNoWarn;
extern char mcclLastError[];

#define VERSION(...) mcclDebugLog(MCCL_LOG_VERSION, MCCL_ALL, __FILE__, __LINE__, __VA_ARGS__)
#define WARN(...) mcclDebugLog(MCCL_LOG_WARN, MCCL_ALL, __FILE__, __LINE__, __VA_ARGS__)
#define MCCL_ERROR_EVENT(DOMAIN, ...) \
  mcclDebugEvent(MCCL_LOG_SEVERE, (DOMAIN), MCCL_ALL, __FILE__, __LINE__, __VA_ARGS__)
#define MCCL_WARN_EVENT(DOMAIN, FLAGS, ...) \
  mcclDebugEvent(MCCL_LOG_EVENT_WARN, (DOMAIN), (FLAGS), __FILE__, __LINE__, __VA_ARGS__)
#define MCCL_FALLBACK_EVENT(DOMAIN, FLAGS, ...) \
  mcclDebugEvent(MCCL_LOG_FALLBACK, (DOMAIN), (FLAGS), __FILE__, __LINE__, __VA_ARGS__)

#define NOWARN(EXPR, FLAGS) \
  do { \
    int oldNoWarn = mcclDebugNoWarn; \
    mcclDebugNoWarn = FLAGS; \
    (EXPR); \
    mcclDebugNoWarn = oldNoWarn; \
  } while(0)

#define INFO(FLAGS, ...) \
    do{ \
        int level = __atomic_load_n(&mcclDebugLevel, __ATOMIC_ACQUIRE); \
        if((level >= MCCL_LOG_INFO && ((unsigned long)(FLAGS) & mcclDebugMask)) || (level < 0)) \
            mcclDebugLog(MCCL_LOG_INFO, (unsigned long)(FLAGS), __func__, __LINE__, __VA_ARGS__); \
    } while(0)

#define TRACE_CALL(...) \
    do { \
        int level = __atomic_load_n(&mcclDebugLevel, __ATOMIC_ACQUIRE); \
        if((level >= MCCL_LOG_TRACE && (MCCL_CALL & mcclDebugMask)) || (level < 0)) { \
            mcclDebugLog(MCCL_LOG_TRACE, MCCL_CALL, __func__, __LINE__, __VA_ARGS__); \
        } \
    } while (0)

#ifdef ENABLE_TRACE
#define TRACE(FLAGS, ...) \
    do { \
        int level = __atomic_load_n(&mcclDebugLevel, __ATOMIC_ACQUIRE); \
        if ((level >= MCCL_LOG_TRACE && ((unsigned long)(FLAGS) & mcclDebugMask)) || (level < 0)) { \
            mcclDebugLog(MCCL_LOG_TRACE, (unsigned long)(FLAGS), __func__, __LINE__, __VA_ARGS__); \
        } \
    } while (0)
#else
#define TRACE(...)
#endif

void mcclSetThreadName(pthread_t thread, const char *fmt, ...);

void mcclResetDebugInit();

#endif
