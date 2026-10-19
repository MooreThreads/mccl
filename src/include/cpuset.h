/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_CPUSET_H_
#define MCCL_CPUSET_H_

#include "mccl.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sched.h>

// Convert local_cpus, e.g. 0003ff,f0003fff to cpu_set_t.
// The bitmask is divided into chunks of 32 bits, each of them represented by 8 hex number.
#define U32_LEN 32 // using uint32_t
#define CPU_SET_N_U32 (CPU_SETSIZE / U32_LEN)

static mcclResult_t mcclStrToCpuset(const char* maskStr, cpu_set_t* set) {
  uint32_t cpumasks[CPU_SET_N_U32] = {0};

  // transform the string into an array of 32 bit masks, starting with the highest mask
  int m = CPU_SET_N_U32;
  char* str = strdup(maskStr);
  char* token = strtok(str, ",");
  while (token != NULL && m > 0) {
    cpumasks[--m] = strtoul(token, NULL, /*base = hex*/ 16);
    token = strtok(NULL, ",");
  }
  free(str);

  // list all the CPUs as part of the CPU set, starting with the lowest mask (= current value of m)
  CPU_ZERO(set);
  for (int a = 0; (a + m) < CPU_SET_N_U32; a++) {
    // each mask is U32_LEN CPUs, list them all if the bit is on
    for (int i = 0; i < U32_LEN; ++i) {
      if (cpumasks[a + m] & (1UL << i)) CPU_SET(i + a * U32_LEN, set);
    }
  }
  return mcclSuccess;
}

static char* mcclCpusetToRangeStr(cpu_set_t* mask, char* str, size_t len) {
  int c = 0;
  int start = -1;
  // Iterate through all possible CPU bits plus one extra position
  for (int cpu = 0; cpu <= CPU_SETSIZE; cpu++) {
    int isSet = (cpu == CPU_SETSIZE) ? 0 : CPU_ISSET(cpu, mask);
    // Start of a new range
    if (isSet && start == -1) {
      start = cpu;
    }
    // End of a range, add comma between ranges
    if (!isSet && start != -1) {
      if (cpu-1 == start) {
        c += snprintf(str+c, len-c, "%s%d", c ? "," : "", start);
      } else {
        c += snprintf(str+c, len-c, "%s%d-%d", c ? "," : "", start, cpu-1);
      }
      if (c >= len-1) break;
      start = -1;
    }
  }
  if (c == 0) str[0] = '\0';
  return str;
}

static mcclResult_t mcclStrListToCpuset(const char* userStr, cpu_set_t* mask) {
  // reset the CPU set
  CPU_ZERO(mask);
  const char delim[] = ",";
  char* str = strdup(userStr);
  char* token = strtok(str, delim);
  while (token != NULL) {
    uint64_t cpu = strtoull(token, NULL, 0);
    CPU_SET(cpu, mask);
    token = strtok(NULL, delim);
  }
  free(str);
  return mcclSuccess;
}

static mcclResult_t mcclCpusetToStrList(cpu_set_t* mask, char* str, size_t len) {
  if (len == 0) return mcclSuccess;
  str[0] = '\0';
  int count = 0;
  for (uint64_t id = 0; id < CPU_SETSIZE; ++id) {
    if (CPU_ISSET(id, mask)) {
      snprintf(str + strlen(str), len - strlen(str), "%s%lu", (count++ == 0) ? "" : ",", id);
    }
  }
  return mcclSuccess;
}

#endif
