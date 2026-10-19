/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_DEVICE_RUNTIME_H_
#define MCCL_DEVICE_RUNTIME_H_
#include "mccl.h"
#include "mccl_device.h"
#include "mccl_common.h"
#include "allocator.h"
#include "bitops.h"
#include "utils.h"

////////////////////////////////////////////////////////////////////////////////
// mcclDevr[_]: runtime implements for symmetric API.

struct mcclDevrMemory;
struct mcclDevrWindow {
  struct mcclComm* comm;
  struct mcclDevrMemory* memory;
  void* userPtr;
  size_t size;
  size_t bigOffset; // Offset in big VA space.
  void* trackedMemAddr; // Persistent tracking range base for this window.
  size_t trackedMemSize; // Persistent tracking range size for this window.
  bool trackedPersist; // True only if the persist tracking entry was created.
  int winFlags;
  void* localRegHandle;
  struct mcclWindow_vidmem* vidmem;
  struct mcclDevrWindow* next;
  size_t ginOffset;
  void* ginHostWins[MCCL_GIN_MAX_CONTEXTS];
  uint32_t devCommGinSignalBase, devCommGinCounterBase;
  int devCommGinSignalCount, devCommGinCounterCount;
};
struct mcclDevrWindowSorted;
struct mcclDevrTeam;

struct mcclDevrRegTask {
  struct mcclDevrRegTask *next;
  void* userPtr;
  size_t userSize;
  int winFlags;
  mcclWindow_t* outWinDev;
};

struct mcclDevrCommCreateTask {
  struct mcclDevrCommCreateTask *next;
  struct mcclDevCommRequirements* reqs;
  struct mcclDevComm* outDevComm;
};

struct mcclDevrState {
  // Like localRank/localRanks except "lsa" ranks must be consecutive in the world
  // and all lsa subsets have the same number of ranks. If any condition is
  // false then the lsa team is just the singleton of self.
  int lsaSelf;
  int lsaSize;
  int* lsaRankList;
  int nLsaTeams;

  size_t granularity; // muMemGetAllocationGranularity
  // Whether muMemGetAddressRange returned a correct base/size for a mapped VMM
  // allocation during the one-time runtime capability probe.
  bool addressRangeSupported;
  bool ginEnabled;
  struct mcclDevrMemory* memHead;
  struct mcclDevrWindowSorted* winSorted;
  int winSortedCapacity, winSortedCount;
  struct mcclDevrTeam* teamHead;
  size_t bigSize; // size of our big logical space (128GB?)
  struct mcclSpace bigSpace; // allocates our big VA space.
  void* lsaFlatBase; // base ptr for all lsa ranks big VA's concatenated together: size = lsaRanks*bigSize
  struct mcclShadowPool shadows;
  struct mcclDevCommWindowTable* windowTable;

  struct mcclIntruQueue<struct mcclDevrRegTask, &mcclDevrRegTask::next> regTaskQueue;
  struct mcclIntruQueue<struct mcclDevrCommCreateTask, &mcclDevrCommCreateTask::next> commCreateTaskQueue;
};

// Check if there is only one LSA team. This function uses the cached value of comm or computes the
// value from the comm topology.
bool mcclDevrIsOneLsaTeam(struct mcclComm* comm);

// We assume mcclComm has a `mcclDevrState symState` member.
mcclResult_t mcclDevrInitOnce(struct mcclComm* comm);
mcclResult_t mcclDevrFinalize(struct mcclComm* comm);

// If found *outWinHost will be populated and *outWinId >= 0, otherwise *outWinId == -1
mcclResult_t mcclDevrFindWindow(struct mcclComm* comm, void const* userPtr, struct mcclDevrWindow** outWin);

mcclResult_t mcclDevrWindowRegisterInGroup(
  struct mcclComm* comm, void* ptr, size_t size, int winFlags, mcclWindow_t* outWinDev
);

mcclResult_t mcclDevrCommCreateInternal(
  struct mcclComm* comm, struct mcclDevCommRequirements const* reqs,
  struct mcclDevComm* outDevComm
);
mcclResult_t mcclDevrEnableGin(struct mcclComm* comm);
void freeDevCommRequirements(
  struct mcclDevCommRequirements* reqs
);

// Get the corresponding pointer in another lsa rank's symmetric memory window
mcclResult_t mcclDevrGetLsaRankPtr(struct mcclComm* comm, struct mcclDevrWindow* winHost, size_t offset, int lsaRank, void** outPtr);

// Convert a world rank to an LSA rank.
mcclResult_t mcclDevrWorldToLsaRank(struct mcclComm* comm, int peerWorldRank, int* peerLsaRank);

// Get the multicast address for a given team
mcclResult_t mcclDevrGetLsaTeamPtrMC(struct mcclComm* comm, struct mcclDevrWindow* winHost, size_t offset, struct mcclTeam lsaTeam, void** outPtr);
void* mcclDevrWindowGetRmaHostWin(struct mcclDevrWindow* winHost, int ctx);
#endif
