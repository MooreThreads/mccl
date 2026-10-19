/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef _MCCL_DEVICE_GIN_GDAKI_PERF_H_
#define _MCCL_DEVICE_GIN_GDAKI_PERF_H_

#ifndef MCCL_DEVICE_GIN_GDAKI_ENABLE_PERF_COUNTERS
#define MCCL_DEVICE_GIN_GDAKI_ENABLE_PERF_COUNTERS 0
#endif

#if MCCL_DEVICE_GIN_GDAKI_ENABLE_PERF_COUNTERS
enum mcclGinGdakiPerfCounter {
  mcclGinGdakiPerfWqeReserveCalls,
  mcclGinGdakiPerfWqesReserved,
  mcclGinGdakiPerfReadyPublishCalls,
  mcclGinGdakiPerfWqesPublished,
  mcclGinGdakiPerfDbrUpdates,
  mcclGinGdakiPerfDoorbells,
  mcclGinGdakiPerfNoDbrHwSubmits,
  mcclGinGdakiPerfNoDbrSwSubmits,
  mcclGinGdakiPerfRingOnlySubmits,
  mcclGinGdakiPerfCqPolls,
  mcclGinGdakiPerfSubmitLockAcquires,
  mcclGinGdakiPerfSubmitLockRetries,
  mcclGinGdakiPerfSubmitLockBypasses,
  mcclGinGdakiPerfCounterCount,
};

static __device__ unsigned long long
    mcclGinGdakiPerfCounters[mcclGinGdakiPerfCounterCount];
#endif

#endif /* _MCCL_DEVICE_GIN_GDAKI_PERF_H_ */
