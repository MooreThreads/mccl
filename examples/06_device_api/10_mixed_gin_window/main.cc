/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * This executable checks the public registration contract.  A real mixed VA
 * producer must reserve a contiguous VA, map a MUSA device prefix, and place
 * its Linux/memfd host overlay immediately after that prefix before calling
 * mcclCommWindowRegister(..., MCCL_WIN_GIN_ONLY).
 */
#include "musa_runtime.h"
#include "musa.h"
#include "mccl.h"
#include "utils.h"

#include <fcntl.h>
#include <linux/memfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int make_memfd(const char* name) {
  return (int)syscall(SYS_memfd_create, name, MFD_CLOEXEC);
}

static void failRank(int rank, const char* message) {
  fprintf(stderr, "rank %d: %s\n", rank, message);
  exit(EXIT_FAILURE);
}

static void driver_check(int rank, MUresult result, const char* what) {
  if (result != MUSA_SUCCESS) {
    fprintf(stderr, "rank %d: %s failed (%d)\n", rank, what, (int)result);
    exit(EXIT_FAILURE);
  }
}

static void probe_vmm_gap(int rank, int dev) {
  MUmemAllocationProp prop = {};
  prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  prop.requestedHandleTypes = MU_MEM_HANDLE_TYPE_NONE;
  size_t segmentBytes = 0;
  driver_check(rank, muMemGetAllocationGranularity(&segmentBytes, &prop,
                                                   MU_MEM_ALLOC_GRANULARITY_MINIMUM),
               "muMemGetAllocationGranularity");
  MUmemGenericAllocationHandle leftHandle = 0, rightHandle = 0;
  MUdeviceptr base = 0;
  size_t reserveBytes = 3 * segmentBytes;
  driver_check(rank, muMemCreate(&leftHandle, segmentBytes, &prop, 0), "muMemCreate(left)");
  driver_check(rank, muMemCreate(&rightHandle, segmentBytes, &prop, 0), "muMemCreate(right)");
  driver_check(rank, muMemAddressReserve(&base, reserveBytes, 0, 0, 0), "muMemAddressReserve");
  driver_check(rank, muMemMap(base, segmentBytes, 0, leftHandle, 0), "muMemMap(left)");
  driver_check(rank, muMemMap(base + 2 * segmentBytes, segmentBytes, 0, rightHandle, 0),
               "muMemMap(right)");

  MUdeviceptr leftBase = 0, rightBase = 0;
  size_t leftSize = 0, rightSize = 0;
  MUresult leftResult = muMemGetAddressRange(&leftBase, &leftSize, base);
  MUresult rightResult = muMemGetAddressRange(&rightBase, &rightSize,
                                               base + 3 * segmentBytes - 1);
  printf("VMM gap probe: reserve=[%p,%p) segment=%zu hole=[%p,%p)\n",
         (void*)base, (void*)(base + reserveBytes), segmentBytes,
         (void*)(base + segmentBytes), (void*)(base + 2 * segmentBytes));
  printf("VMM gap probe: left result=%d range=[%p,%p) right result=%d range=[%p,%p)\n",
         (int)leftResult, (void*)leftBase, (void*)(leftBase + leftSize),
         (int)rightResult, (void*)rightBase, (void*)(rightBase + rightSize));
  if (leftResult != MUSA_SUCCESS || rightResult != MUSA_SUCCESS ||
      leftBase != base || leftSize != segmentBytes ||
      rightBase != base + 2 * segmentBytes || rightSize != segmentBytes) {
    failRank(rank, "VMM gap probe did not expose both mapped segments");
  }
  driver_check(rank, muMemUnmap(base, segmentBytes), "muMemUnmap(left)");
  driver_check(rank, muMemUnmap(base + 2 * segmentBytes, segmentBytes), "muMemUnmap(right)");
  driver_check(rank, muMemAddressFree(base, reserveBytes), "muMemAddressFree");
  driver_check(rank, muMemRelease(leftHandle), "muMemRelease(left)");
  driver_check(rank, muMemRelease(rightHandle), "muMemRelease(right)");
}

static void* mixedGinWindow(int rank, int nranks, int dev, int) {
  if (nranks != 1) {
    if (rank == 0) printf("SKIP: producer wiring is process-owned; use the README overlay harness\n");
    return NULL;
  }
  mcclUniqueId id;
  mcclComm_t comm = NULL;
  if (rank == 0) MCCLCHECK(mcclGetUniqueId(&id));
  util_broadcast(0, rank, &id);
  MUSACHECK(musaSetDevice(dev));
  if (getenv("MCCL_VMM_GAP_PROBE") != NULL) {
    probe_vmm_gap(rank, dev);
    return NULL;
  }
  MCCLCHECK(mcclCommInitRank(&comm, nranks, id, rank));

  size_t deviceBytes = 0;
  size_t hostBytes = 0;
  size_t totalBytes = 0;
  MUdeviceptr base = 0;
  MUmemGenericAllocationHandle handle = 0;
  int fd = -1;
  mcclWindow_t win = NULL;
  MUmemAllocationProp prop = {};
  prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  prop.requestedHandleTypes = MU_MEM_HANDLE_TYPE_NONE;
  driver_check(rank,
               muMemGetAllocationGranularity(
                   &deviceBytes, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM),
               "muMemGetAllocationGranularity");
  hostBytes = deviceBytes;
  totalBytes = deviceBytes + hostBytes;
  driver_check(rank, muMemCreate(&handle, deviceBytes, &prop, 0), "muMemCreate");
  driver_check(rank, muMemAddressReserve(&base, totalBytes, 0, 0, 0), "muMemAddressReserve");
  driver_check(rank, muMemMap(base, deviceBytes, 0, handle, 0), "muMemMap");
  fd = make_memfd("mccl-mixed-host");
  if (fd < 0 || ftruncate(fd, (off_t)hostBytes) != 0)
    failRank(rank, "memfd/ftruncate failed");
  void* host = mmap((void*)(base + deviceBytes), hostBytes,
                    PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
  if (host == MAP_FAILED) failRank(rank, "host overlay mmap failed");
  memset(host, 0, hostBytes);
  if (mlock(host, hostBytes) != 0)
    printf("warning: mlock(host overlay) failed; continuing\n");

  mcclResult_t result = mcclCommWindowRegister(
      comm, (void*)base, totalBytes, &win, MCCL_WIN_GIN_ONLY);
  printf("mixed GIN-only registration: %s\n", mcclGetErrorString(result));
  if (result != mcclSuccess || win == NULL)
    failRank(rank, "mixed GIN-only registration failed");
  if (win != NULL) MCCLCHECK(mcclCommWindowDeregister(comm, win));
  munlock(host, hostBytes);
  munmap(host, hostBytes);
  close(fd);
  driver_check(rank, muMemUnmap(base, deviceBytes), "muMemUnmap");
  driver_check(rank, muMemAddressFree(base, totalBytes), "muMemAddressFree");
  driver_check(rank, muMemRelease(handle), "muMemRelease");
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));
  return NULL;
}

int main(int argc, char** argv) { return run_example(argc, argv, mixedGinWindow); }
