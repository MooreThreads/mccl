/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef MCCL_HOST_OVERLAY_H_
#define MCCL_HOST_OVERLAY_H_
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

// Linux overlay compatibility contract, not a MUSA HOST_NUMA property query.
// Fail closed if procfs is unavailable. The caller owns the mapping and must
// not remap/unlock it until all windows/RDMA users have been torn down.
static inline bool mcclHostOverlayRangeValid(void* base, size_t offset, size_t size) {
  const uintptr_t start = reinterpret_cast<uintptr_t>(base);
  if (!base || !size || offset > UINTPTR_MAX - start) return false;
  const uintptr_t addr = start + offset;
  if (size > UINTPTR_MAX - addr) return false;
  const uintptr_t end = addr + size;
  FILE* maps = fopen("/proc/self/smaps", "r");
  if (!maps) return false;
  char line[1024];
  uintptr_t cursor = addr, coveredEnd = addr;
  bool candidate = false, valid = false;
  while (fgets(line, sizeof(line), maps)) {
    unsigned long long lo, hi, fileOffset, inode;
    unsigned major, minor;
    char perms[5] = {};
    if (sscanf(line, "%llx-%llx %4s %llx %x:%x %llu",
               &lo, &hi, perms, &fileOffset, &major, &minor, &inode) == 7) {
      // A candidate must reach VmFlags before another VMA starts.
      if (candidate) break;
      if (hi <= cursor) continue;
      if (lo > cursor || perms[0] != 'r' || perms[1] != 'w' ||
          perms[3] != 's' || inode == 0) break;
      candidate = true;
      coveredEnd = hi < end ? uintptr_t(hi) : end;
    } else if (candidate && strncmp(line, "VmFlags:", 8) == 0) {
      bool locked = false;
      char* save = nullptr;
      for (char* flag = strtok_r(line + 8, " \t\n", &save); flag;
           flag = strtok_r(nullptr, " \t\n", &save)) {
        if (strcmp(flag, "lo") == 0) locked = true;
      }
      if (!locked) break;
      cursor = coveredEnd;
      candidate = false;
      if (cursor == end) { valid = true; break; }
    }
  }
  fclose(maps);
  if (!valid) return false;
  const long page = sysconf(_SC_PAGESIZE);
  if (page <= 0) return false;
  const uintptr_t pageAddr = addr - addr % size_t(page);
  const size_t len = end - pageAddr;
  const size_t pages = len / size_t(page) + (len % size_t(page) != 0);
  unsigned char* vec = static_cast<unsigned char*>(calloc(pages, 1));
  if (!vec) return false;
  valid = mincore(reinterpret_cast<void*>(pageAddr), len, vec) == 0;
  for (size_t i = 0; valid && i < pages; ++i) valid = (vec[i] & 1) != 0;
  free(vec);
  return valid;
}
#endif
