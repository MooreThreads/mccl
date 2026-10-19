/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef COMMON_H_
#define COMMON_H_

/* typedef enum {MCCL_LOG_NONE=0, MCCL_LOG_VERSION=1, MCCL_LOG_WARN=2, MCCL_LOG_INFO=3, MCCL_LOG_ABORT=4, MCCL_LOG_TRACE=5} mcclDebugLogLevel; */
/* typedef enum {MCCL_INIT=1, MCCL_COLL=2, MCCL_P2P=4, MCCL_SHM=8, MCCL_NET=16, MCCL_GRAPH=32, MCCL_TUNING=64, MCCL_ENV=128, MCCL_ALLOC=256, MCCL_CALL=512, MCCL_PROXY=1024, MCCL_MTLS=2048, MCCL_BOOTSTRAP=4096, MCCL_REG=8192, MCCL_ALL=~0} mcclDebugLogSubSys; */

/* Data types */
typedef enum { mcclInt8       = 0, mcclChar       = 0,
               mcclUint8      = 1,
               mcclInt32      = 2, mcclInt        = 2,
               mcclUint32     = 3,
               mcclInt64      = 4,
               mcclUint64     = 5,
               mcclFloat16    = 6, mcclHalf       = 6,
               mcclFloat32    = 7, mcclFloat      = 7,
               mcclFloat64    = 8, mcclDouble     = 8,
               mcclBfloat16   = 9,
               mcclFloat8e4m3 = 10,
               mcclFloat8e5m2 = 11,
               mcclNumTypes   = 12
} mcclDataType_t;

typedef enum {
  MCCL_LOG_NONE = 0,
  MCCL_LOG_VERSION = 1,
  MCCL_LOG_WARN = 2,
  MCCL_LOG_INFO = 3,
  MCCL_LOG_ABORT = 4,
  MCCL_LOG_TRACE = 5
} mcclDebugLogLevel;

typedef enum { mcclSuccess                 =  0,
               mcclUnhandledMusaError      =  1,
               mcclSystemError             =  2,
               mcclInternalError           =  3,
               mcclInvalidArgument         =  4,
               mcclInvalidUsage            =  5,
               mcclRemoteError             =  6,
               mcclInProgress              =  7,
               mcclNumResults              =  8 } mcclResult_t;


typedef enum {
  MCCL_INIT = 0x1,
  MCCL_COLL = 0x2,
  MCCL_P2P = 0x4,
  MCCL_SHM = 0x8,
  MCCL_NET = 0x10,
  MCCL_GRAPH = 0x20,
  MCCL_TUNING = 0x40,
  MCCL_ENV = 0x80,
  MCCL_ALLOC = 0x100,
  MCCL_CALL = 0x200,
  MCCL_PROXY = 0x400,
  MCCL_MTLS = 0x800,
  MCCL_BOOTSTRAP = 0x1000,
  MCCL_REG = 0x2000,
  MCCL_PROFILE = 0x4000,
  MCCL_RAS = 0x8000,
  MCCL_INSPECTOR = 0x100000, // big number to avoid short-term conflicts
  MCCL_ALL = ~0
} mcclDebugLogSubSys;


typedef void (*mcclDebugLogger_t)(mcclDebugLogLevel level, unsigned long flags, const char *file, int line, const char *fmt, ...);

#endif
