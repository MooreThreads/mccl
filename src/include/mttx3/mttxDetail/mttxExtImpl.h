/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2009-2020  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

#ifndef MTTX_EXT_IMPL_GUARD
#error Never include this file directly -- it is automatically included by mtToolsExt.h (except when MTTX_NO_IMPL is defined).
#endif

#ifndef MTTX_EXT_IMPL_H
#define MTTX_EXT_IMPL_H
/* ---- Include required platform headers ---- */

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>

#if defined(_WIN32)

#include <Windows.h>

#else
#include <unistd.h>

#if defined(__ANDROID__)
#include <android/api-level.h>
#endif

#if defined(__linux__) || defined(__CYGWIN__)
#include <sched.h>
#endif

#include <sys/types.h>
#include <limits.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <errno.h>
#include <pthread.h>

#endif

/* ---- Define macros used in this file ---- */

#ifdef MTTX_DEBUG_PRINT
#ifdef __ANDROID__
#include <android/log.h>
#define MTTX_ERR(...) __android_log_print(ANDROID_LOG_ERROR, "NVTOOLSEXT", __VA_ARGS__);
#define MTTX_INFO(...) __android_log_print(ANDROID_LOG_INFO, "NVTOOLSEXT", __VA_ARGS__);
#else
#include <stdio.h>
#define MTTX_ERR(...) fprintf(stderr, "MTTX_ERROR: " __VA_ARGS__)
#define MTTX_INFO(...) fprintf(stderr, "MTTX_INFO: " __VA_ARGS__)
#endif
#else /* !defined(MTTX_DEBUG_PRINT) */
#define MTTX_ERR(...)
#define MTTX_INFO(...)
#endif

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */
/*
#ifdef __GNUC__
#pragma GCC visibility push(hidden)
#endif
*/
#define MTTX_EXTENSION_FRESH 0
#define MTTX_EXTENSION_DISABLED 1
#define MTTX_EXTENSION_STARTING 2
#define MTTX_EXTENSION_LOADED 3

/* Function slots are local to each extension */
typedef struct mttxExtGlobals1_t
{
    NvtxExtInitializeInjectionFunc_t injectionFnPtr;
} mttxExtGlobals1_t;

MTTX_LINKONCE_DEFINE_GLOBAL mttxExtGlobals1_t MTTX_VERSIONED_IDENTIFIER(mttxExtGlobals1) =
{
    (NvtxExtInitializeInjectionFunc_t)0
};

#define MTTX_EXT_INIT_GUARD
#include "mttxExtInit.h"
#undef MTTX_EXT_INIT_GUARD
/*
#ifdef __GNUC__
#pragma GCC visibility pop
#endif
*/
#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */

#endif /* MTTX_EXT_IMPL_H */
