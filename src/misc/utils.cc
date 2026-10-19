/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "utils.h"
#include "core.h"

#include "mtmlwrap.h"

#include <stdlib.h>
#include <string.h>
#include <mutex>

static inline mcclResult_t validateIntruAddressMapArgs(
    struct mcclIntruAddressMap_untyped* map, int keySize) {
  if (map == nullptr) {
    WARN("mcclIntruAddressMap: map must not be NULL");
    return mcclInvalidUsage;
  }
  if (keySize <= 0 || keySize > (int)sizeof(uintptr_t)) {
    WARN("mcclIntruAddressMap: keySize must satisfy 0 < keySize <= sizeof(uintptr_t)");
    return mcclInvalidUsage;
  }
  return mcclSuccess;
}

static uint64_t mcclHashPointer(int hbits, uintptr_t key) {
  uintptr_t h = key;
  h ^= h >> 32;
  h *= 0x9e3779b97f4a7c13;
  return (uint64_t)h >> (64 - hbits);
}

static uintptr_t mcclIntruAddressMapReadKey(void* object, int keySize, int keyFieldOffset) {
  uintptr_t key = 0;
  memcpy(&key, (char*)object + keyFieldOffset, keySize);
  return key;
}

static void* mcclIntruAddressMapReadNext(void* object, int nextFieldOffset) {
  void* next;
  memcpy(&next, (char*)object + nextFieldOffset, sizeof(next));
  return next;
}

static void mcclIntruAddressMapWriteNext(void* object, int nextFieldOffset, void* next) {
  memcpy((char*)object + nextFieldOffset, &next, sizeof(next));
}

mcclResult_t mcclIntruAddressMapInsert_untyped(
    struct mcclIntruAddressMap_untyped* map, int keySize, int keyFieldOffset,
    int nextFieldOffset, uintptr_t key, void* object) {
  MCCLCHECK(validateIntruAddressMapArgs(map, keySize));
  if (object == nullptr) {
    WARN("mcclIntruAddressMapInsert: object must not be NULL");
    return mcclInvalidUsage;
  }

  if (map->hbits == 0) {
    map->hbits = 4;
    map->table = (void**)calloc(1 << map->hbits, sizeof(void*));
    if (map->table == nullptr) {
      map->hbits = 0;
      return mcclSystemError;
    }
  }

  if (map->count + 1 > 2 << map->hbits) {
    int oldHbits = map->hbits;
    int newHbits = oldHbits + 1;
    void** oldTable = map->table;
    void** newTable = (void**)calloc(1 << newHbits, sizeof(void*));
    if (newTable == nullptr) return mcclSystemError;

    for (int i = 0; i < (1 << oldHbits); i++) {
      void* cur = oldTable[i];
      while (cur != nullptr) {
        void* next = mcclIntruAddressMapReadNext(cur, nextFieldOffset);
        uintptr_t curKey = mcclIntruAddressMapReadKey(cur, keySize, keyFieldOffset);
        uint64_t bucket = mcclHashPointer(newHbits, curKey);
        mcclIntruAddressMapWriteNext(cur, nextFieldOffset, newTable[bucket]);
        newTable[bucket] = cur;
        cur = next;
      }
    }

    free(oldTable);
    map->table = newTable;
    map->hbits = newHbits;
  }

  uint64_t bucket = mcclHashPointer(map->hbits, key);
  mcclIntruAddressMapWriteNext(object, nextFieldOffset, map->table[bucket]);
  map->table[bucket] = object;
  map->count++;
  return mcclSuccess;
}

mcclResult_t mcclIntruAddressMapFind_untyped(
    struct mcclIntruAddressMap_untyped* map, int keySize, int keyFieldOffset,
    int nextFieldOffset, uintptr_t key, void** object) {
  MCCLCHECK(validateIntruAddressMapArgs(map, keySize));
  if (object == nullptr) {
    WARN("mcclIntruAddressMapFind: object output must not be NULL");
    return mcclInvalidUsage;
  }
  *object = nullptr;
  if (map->hbits == 0) return mcclSuccess;

  uint64_t bucket = mcclHashPointer(map->hbits, key);
  for (void* cur = map->table[bucket]; cur != nullptr; cur = mcclIntruAddressMapReadNext(cur, nextFieldOffset)) {
    if (mcclIntruAddressMapReadKey(cur, keySize, keyFieldOffset) == key) {
      *object = cur;
      return mcclSuccess;
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclIntruAddressMapRemove_untyped(
    struct mcclIntruAddressMap_untyped* map, int keySize, int keyFieldOffset,
    int nextFieldOffset, uintptr_t key) {
  MCCLCHECK(validateIntruAddressMapArgs(map, keySize));
  if (map->hbits == 0) return mcclSuccess;

  uint64_t bucket = mcclHashPointer(map->hbits, key);
  void* prev = nullptr;
  void* cur = map->table[bucket];
  while (cur != nullptr) {
    void* next = mcclIntruAddressMapReadNext(cur, nextFieldOffset);
    if (mcclIntruAddressMapReadKey(cur, keySize, keyFieldOffset) == key) {
      if (prev == nullptr) {
        map->table[bucket] = next;
      } else {
        mcclIntruAddressMapWriteNext(prev, nextFieldOffset, next);
      }
      mcclIntruAddressMapWriteNext(cur, nextFieldOffset, nullptr);
      map->count--;
      if (map->count == 0) {
        free(map->table);
        map->table = nullptr;
        map->hbits = 0;
      }
      return mcclSuccess;
    }
    prev = cur;
    cur = next;
  }
  return mcclSuccess;
}

// Get current Compute Capability
int mcclMusaCompCap() {
  int musaDev;
  if (musaGetDevice(&musaDev) != musaSuccess) return 0;
  int ccMajor, ccMinor;
  if (musaDeviceGetAttribute(&ccMajor, musaDevAttrComputeCapabilityMajor, musaDev) != musaSuccess) return 0;
  if (musaDeviceGetAttribute(&ccMinor, musaDevAttrComputeCapabilityMinor, musaDev) != musaSuccess) return 0;
  return ccMajor*10+ccMinor;
}

mcclResult_t int64ToBusId(int64_t id, char* busId) {
  sprintf(busId, "%04lx:%02lx:%02lx.%01lx", (id) >> 20, (id & 0xff000) >> 12, (id & 0xff0) >> 4, (id & 0xf));
  return mcclSuccess;
}

mcclResult_t busIdToInt64(const char* busId, int64_t* id) {
  char hexStr[17];  // Longest possible int64 hex string + null terminator.
  int hexOffset = 0;
  for (int i = 0; hexOffset < sizeof(hexStr) - 1; i++) {
    char c = busId[i];
    if (c == '.' || c == ':') continue;
    if ((c >= '0' && c <= '9') ||
        (c >= 'A' && c <= 'F') ||
        (c >= 'a' && c <= 'f')) {
      hexStr[hexOffset++] = busId[i];
    } else break;
  }
  hexStr[hexOffset] = '\0';
  *id = strtol(hexStr, NULL, 16);
  return mcclSuccess;
}

// Convert a logical musaDev index to the MTML device minor number
mcclResult_t getBusId(int musaDev, int64_t *busId) {
  // On most systems, the PCI bus ID comes back as in the 0000:00:00.0
  // format. Still need to allocate proper space in case PCI domain goes
  // higher.
  char busIdStr[] = "00000000:00:00.0";
  MUSACHECK(musaDeviceGetPCIBusId(busIdStr, sizeof(busIdStr), musaDev));
  MCCLCHECK(busIdToInt64(busIdStr, busId));
  return mcclSuccess;
}

mcclResult_t getHostName(char* hostname, int maxlen, const char delim) {
  if (gethostname(hostname, maxlen) != 0) {
    strncpy(hostname, "unknown", maxlen);
    return mcclSystemError;
  }
  int i = 0;
  while ((hostname[i] != delim) && (hostname[i] != '\0') && (i < maxlen-1)) i++;
  hostname[i] = '\0';
  return mcclSuccess;
}

static uint64_t hostHashValue = 0;
/* Generate a hash of the unique identifying string for this host
 * that will be unique for both bare-metal and container instances
 * Equivalent of a hash of;
 *
 * $(hostname)$(cat /proc/sys/kernel/random/boot_id)
 *
 * This string can be overridden by using the MCCL_HOSTID env var.
 */
#define HOSTID_FILE "/proc/sys/kernel/random/boot_id"
static void getHostHashOnce() {
  char hostHash[1024];
  const char *hostId;

  // Fall back is the full hostname if something fails
  (void) getHostName(hostHash, sizeof(hostHash), '\0');
  int offset = strlen(hostHash);

  if ((hostId = mcclGetEnv("MCCL_HOSTID")) != NULL) {
    INFO(MCCL_ENV, "MCCL_HOSTID set by environment to %s", hostId);
    strncpy(hostHash, hostId, sizeof(hostHash)-1);
    hostHash[sizeof(hostHash)-1] = '\0';
  } else {
    FILE *file = fopen(HOSTID_FILE, "r");
    if (file != NULL) {
      char *p;
      if (fscanf(file, "%ms", &p) == 1) {
        strncpy(hostHash+offset, p, sizeof(hostHash)-offset-1);
        free(p);
      }
      fclose(file);
    }
  }

  // Make sure the string is terminated
  hostHash[sizeof(hostHash)-1]='\0';

  TRACE(MCCL_INIT,"unique hostname '%s'", hostHash);

  hostHashValue = getHash(hostHash, strlen(hostHash));
}
uint64_t getHostHash(void) {
  static std::once_flag once;
  std::call_once(once, getHostHashOnce);
  return hostHashValue;
}

uint64_t hashCombine(uint64_t baseHash, uint64_t value) {
  uint64_t hacc[2] = {1, 1};
  eatHash(hacc, &baseHash);
  eatHash(hacc, &value);
  return digestHash(hacc);
}

/* Generate a hash of the unique identifying string for this process
 * that will be unique for both bare-metal and container instances
 * Equivalent of a hash of;
 *
 * $$ $(readlink /proc/self/ns/pid)
 */
uint64_t getPidHash(void) {
  char pname[1024];
  // Start off with our pid ($$)
  sprintf(pname, "%ld", (long) getpid());
  int plen = strlen(pname);
  int len = readlink("/proc/self/ns/pid", pname+plen, sizeof(pname)-1-plen);
  if (len < 0) len = 0;

  pname[plen+len]='\0';
  TRACE(MCCL_INIT,"unique PID '%s'", pname);

  return getHash(pname, strlen(pname));
}

int parseStringList(const char* string, struct netIf* ifList, int maxList) {
  if (!string) return 0;

  const char* ptr = string;

  int ifNum = 0;
  int ifC = 0;
  char c;
  do {
    c = *ptr;
    if (c == ':') {
      if (ifC > 0) {
        ifList[ifNum].prefix[ifC] = '\0';
        ifList[ifNum].port = atoi(ptr+1);
        ifNum++; ifC = 0;
      }
      while (c != ',' && c != '\0') c = *(++ptr);
    } else if (c == ',' || c == '\0') {
      if (ifC > 0) {
        ifList[ifNum].prefix[ifC] = '\0';
        ifList[ifNum].port = -1;
        ifNum++; ifC = 0;
      }
    } else {
      ifList[ifNum].prefix[ifC] = c;
      ifC++;
    }
    ptr++;
  } while (ifNum < maxList && c);
  return ifNum;
}

static bool matchIf(const char* string, const char* ref, bool matchExact) {
  // Make sure to include '\0' in the exact case
  int matchLen = matchExact ? strlen(string) + 1 : strlen(ref);
  return strncmp(string, ref, matchLen) == 0;
}

static bool matchPort(const int port1, const int port2) {
  if (port1 == -1) return true;
  if (port2 == -1) return true;
  if (port1 == port2) return true;
  return false;
}


bool matchIfList(const char* string, int port, struct netIf* ifList, int listSize, bool matchExact) {
  // Make an exception for the case where no user list is defined
  if (listSize == 0) return true;

  for (int i=0; i<listSize; i++) {
    if (matchIf(string, ifList[i].prefix, matchExact)
        && matchPort(port, ifList[i].port)) {
      return true;
    }
  }
  return false;
}

__thread struct mcclThreadSignal mcclThreadSignalLocalInstance = mcclThreadSignalStaticInitializer();

void* mcclMemoryStack::allocateSpilled(struct mcclMemoryStack* me, size_t size, size_t align) {
  // `me->hunks` points to the top of the stack non-empty hunks. Hunks above
  // this (reachable via `->above`) are empty.
  struct Hunk* top = me->topFrame.hunk;
  size_t mallocSize = 0;

  // If we have lots of space left in hunk but that wasn't enough then we'll
  // allocate the object unhunked.
  if (me->topFrame.end - me->topFrame.bumper >= 8<<10)
    goto unhunked;

  // If we have another hunk (which must be empty) waiting above this one and
  // the object fits then use that.
  if (top && top->above) {
    struct Hunk* top1 = top->above;
    uintptr_t uobj = (reinterpret_cast<uintptr_t>(top1) + sizeof(struct Hunk) + align-1) & -uintptr_t(align);
    if (uobj + size <= reinterpret_cast<uintptr_t>(top1) + top1->size) {
      me->topFrame.hunk = top1;
      me->topFrame.bumper = uobj + size;
      me->topFrame.end = reinterpret_cast<uintptr_t>(top1) + top1->size;
      return reinterpret_cast<void*>(uobj);
    }
  }

  { // If the next hunk we're going to allocate wouldn't be big enough but the
    // Unhunk proxy fits in the current hunk then go allocate as unhunked.
    size_t nextSize = (top ? top->size : 0) + (64<<10);
    constexpr size_t maxAlign = 64;
    if (nextSize < sizeof(struct Hunk) + maxAlign + size) {
      uintptr_t uproxy = (me->topFrame.bumper + alignof(Unhunk)-1) & -uintptr_t(alignof(Unhunk));
      if (uproxy + sizeof(struct Unhunk) <= me->topFrame.end)
        goto unhunked;
    }

    // At this point we must need another hunk, either to fit the object
    // itself or its Unhunk proxy.
    mallocSize = nextSize;
    INFO(MCCL_ALLOC, "%s:%d memory stack hunk malloc(%llu)", __FILE__, __LINE__, (unsigned long long)mallocSize);
    struct Hunk *top1 = (struct Hunk*)malloc(mallocSize);
    if (top1 == nullptr) goto malloc_exhausted;
    top1->size = nextSize;
    top1->above = nullptr;
    if (top) top->above = top1;
    top = top1;
    me->topFrame.hunk = top;
    me->topFrame.end = reinterpret_cast<uintptr_t>(top) + nextSize;
    me->topFrame.bumper = reinterpret_cast<uintptr_t>(top) + sizeof(struct Hunk);
  }

  { // Try to fit object in the new top hunk.
    uintptr_t uobj = (me->topFrame.bumper + align-1) & -uintptr_t(align);
    if (uobj + size <= me->topFrame.end) {
      me->topFrame.bumper = uobj + size;
      return reinterpret_cast<void*>(uobj);
    }
  }

unhunked:
  { // We need to allocate the object out-of-band and put an Unhunk proxy in-band
    // to keep track of it.
    uintptr_t uproxy = (me->topFrame.bumper + alignof(Unhunk)-1) & -uintptr_t(alignof(Unhunk));
    Unhunk* proxy = reinterpret_cast<Unhunk*>(uproxy);
    me->topFrame.bumper = uproxy + sizeof(Unhunk);
    proxy->next = me->topFrame.unhunks;
    me->topFrame.unhunks = proxy;
    mallocSize = size;
    proxy->obj = malloc(mallocSize);
    INFO(MCCL_ALLOC, "%s:%d memory stack non-hunk malloc(%llu)", __FILE__, __LINE__, (unsigned long long)mallocSize);
    if (proxy->obj == nullptr) goto malloc_exhausted;
    return proxy->obj;
  }

malloc_exhausted:
  WARN("%s:%d Unrecoverable error detected: malloc(size=%llu) returned null.", __FILE__, __LINE__, (unsigned long long)mallocSize);
  abort();
}

void mcclMemoryStackDestruct(struct mcclMemoryStack* me) {
  // Free unhunks first because both the frames and unhunk proxies lie within the hunks.
  struct mcclMemoryStack::Frame* f = &me->topFrame;
  while (f != nullptr) {
    struct mcclMemoryStack::Unhunk* u = f->unhunks;
    while (u != nullptr) {
      free(u->obj);
      u = u->next;
    }
    f = f->below;
  }
  // Free hunks
  struct mcclMemoryStack::Hunk* h = me->stub.above;
  while (h != nullptr) {
    struct mcclMemoryStack::Hunk *h1 = h->above;
    free(h);
    h = h1;
  }
}

/* return concatenated string representing each set bit */
mcclResult_t mcclBitsToString(uint32_t bits, uint32_t mask, const char* (*toStr)(int), char *buf, size_t bufLen, const char *wildcard) {
  if (!buf || !bufLen)
    return mcclInvalidArgument;

  bits &= mask;

  // print wildcard value if all bits set
  if (wildcard && bits == mask) {
    snprintf(buf, bufLen, "%s", wildcard);
    return mcclSuccess;
  }

  // Add each set bit to string
  int pos = 0;
  for (int i = 0; bits; i++, bits >>= 1) {
    if (bits & 1) {
      if (pos > 0) pos += snprintf(buf + pos, bufLen - pos, "|");
      pos += snprintf(buf + pos, bufLen - pos, "%s", toStr(i));
    }
  }

  return mcclSuccess;
}
