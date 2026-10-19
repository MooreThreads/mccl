/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mccl.h"
#include "musa_runtime.h"
#include "utils.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const size_t kTrackedBytes = MCCL_WIN_REQUIRED_ALIGNMENT;

enum ExampleSyncFlags {
  kExampleSyncFail = 1 << 0,
  kExampleSyncSkip = 1 << 1,
};

#ifndef MPI_SUPPORT
extern pthread_barrier_t barrier;
static int gExampleSyncFlags = 0;

static bool waitExampleBarrier() {
  int barrier_err = pthread_barrier_wait(&barrier);
  if (barrier_err != 0 && barrier_err != PTHREAD_BARRIER_SERIAL_THREAD) {
    fprintf(stderr, "pthread_barrier_wait failed with error code %d\n",
            barrier_err);
    return false;
  }
  return true;
}
#endif

static bool syncExampleFlags(int my_rank, int local_flags, int* global_flags) {
  if (global_flags == NULL) return false;
#ifdef MPI_SUPPORT
  int mpi_ret =
      MPI_Allreduce(&local_flags, global_flags, 1, MPI_INT, MPI_BOR,
                    MPI_COMM_WORLD);
  if (mpi_ret != MPI_SUCCESS) {
    char err_str[MPI_MAX_ERROR_STRING] = {};
    int err_len = 0;
    MPI_Error_string(mpi_ret, err_str, &err_len);
    fprintf(stderr, "Rank %d: MPI_Allreduce failed: %.*s\n", my_rank, err_len,
            err_str);
    return false;
  }
#else
  if (my_rank == 0) {
    __atomic_store_n(&gExampleSyncFlags, 0, __ATOMIC_RELEASE);
  }
  if (!waitExampleBarrier()) return false;
  __atomic_fetch_or(&gExampleSyncFlags, local_flags, __ATOMIC_ACQ_REL);
  if (!waitExampleBarrier()) return false;
  *global_flags = __atomic_load_n(&gExampleSyncFlags, __ATOMIC_ACQUIRE);
  if (!waitExampleBarrier()) return false;
#endif
  return true;
}

static bool syncStepResult(int my_rank, bool local_ok, bool local_skip,
                           int* global_flags) {
  int local_flags = 0;
  if (!local_ok) local_flags |= kExampleSyncFail;
  if (local_skip) local_flags |= kExampleSyncSkip;
  return syncExampleFlags(my_rank, local_flags, global_flags);
}

struct MemStatsSnapshot {
  uint64_t total;
  uint64_t persist;
  uint64_t suspendable;
  uint64_t suspended;
};

static bool checkMcclResult(mcclResult_t result, const char* expr) {
  if (result == mcclSuccess) return true;
  fprintf(stderr, "Failed MCCL operation %s: %s\n", expr,
          mcclGetErrorString(result));
  return false;
}

static bool checkMusaResult(musaError_t result, const char* expr) {
  if (result == musaSuccess) return true;
  fprintf(stderr, "Failed MUSA operation %s: %s\n", expr,
          musaGetErrorString(result));
  return false;
}

static bool queryStat(mcclComm_t comm, mcclCommMemStat_t stat, uint64_t* value) {
  return checkMcclResult(mcclCommMemStats(comm, stat, value),
                         "mcclCommMemStats(comm, stat, value)");
}

static bool collectStatsIfSupported(mcclComm_t comm, MemStatsSnapshot* stats,
                                    bool* supported) {
  mcclResult_t ret = mcclCommMemStats(comm, mcclStatGpuMemTotal, &stats->total);
  if (ret == mcclInvalidUsage) {
    if (supported != NULL) *supported = false;
    memset(stats, 0, sizeof(*stats));
    return true;
  }
  if (!checkMcclResult(ret, "mcclCommMemStats(comm, stat, value)")) {
    return false;
  }
  if (supported != NULL) *supported = true;
  return queryStat(comm, mcclStatGpuMemPersist, &stats->persist) &&
         queryStat(comm, mcclStatGpuMemSuspend, &stats->suspendable) &&
         queryStat(comm, mcclStatGpuMemSuspended, &stats->suspended);
}

static bool collectStats(mcclComm_t comm, MemStatsSnapshot* stats) {
  return queryStat(comm, mcclStatGpuMemTotal, &stats->total) &&
         queryStat(comm, mcclStatGpuMemPersist, &stats->persist) &&
         queryStat(comm, mcclStatGpuMemSuspend, &stats->suspendable) &&
         queryStat(comm, mcclStatGpuMemSuspended, &stats->suspended);
}

static bool checkStatsConsistency(const MemStatsSnapshot& stats, int my_rank,
                                  const char* phase) {
  if (stats.total != stats.persist + stats.suspendable) {
    fprintf(stderr,
            "Rank %d: inconsistent stats after %s "
            "(total=%llu persist=%llu suspendable=%llu)\n",
            my_rank, phase, (unsigned long long)stats.total,
            (unsigned long long)stats.persist,
            (unsigned long long)stats.suspendable);
    return false;
  }
  return true;
}

static bool checkSuspendedState(const MemStatsSnapshot& stats, uint64_t expected,
                                int my_rank, const char* phase) {
  if (stats.suspended == expected) return true;
  fprintf(stderr,
          "Rank %d: expected suspended=%llu after %s, got %llu\n", my_rank,
          (unsigned long long)expected, phase,
          (unsigned long long)stats.suspended);
  return false;
}

static bool checkLogicalStatsStable(const MemStatsSnapshot& expected,
                                    const MemStatsSnapshot& actual, int my_rank,
                                    const char* phase) {
  if (expected.total == actual.total &&
      expected.persist == actual.persist &&
      expected.suspendable == actual.suspendable) {
    return true;
  }
  fprintf(stderr,
          "Rank %d: logical mem stats changed unexpectedly after %s "
          "(expected total=%llu persist=%llu suspendable=%llu, "
          "got total=%llu persist=%llu suspendable=%llu)\n",
          my_rank, phase, (unsigned long long)expected.total,
          (unsigned long long)expected.persist,
          (unsigned long long)expected.suspendable,
          (unsigned long long)actual.total,
          (unsigned long long)actual.persist,
          (unsigned long long)actual.suspendable);
  return false;
}

static void printStats(const MemStatsSnapshot& stats, int my_rank,
                       const char* phase) {
  printf("Rank %d %s stats: total=%llu persist=%llu suspendable=%llu "
         "suspended=%llu\n",
         my_rank, phase, (unsigned long long)stats.total,
         (unsigned long long)stats.persist,
         (unsigned long long)stats.suspendable,
         (unsigned long long)stats.suspended);
}

static void* exampleFailure() {
  return reinterpret_cast<void*>(static_cast<uintptr_t>(1));
}

void* commManageMemory(int my_rank, int total_ranks, int local_device,
                       int devices_per_rank) {
  (void)devices_per_rank;

  mcclComm_t comm = NULL;
  mcclWindow_t tracked_win = NULL;
  void* tracked_buffer = NULL;
  int status = 1;
  bool skipped = false;
  bool mem_manager_supported = true;
  bool destroy_only = false;
  bool suspend_active = false;
  bool local_ok = false;
  bool local_skip = false;
  mcclUniqueId mccl_unique_id;
  int global_flags = 0;
  MemStatsSnapshot before_register = {};
  MemStatsSnapshot after_register = {};
  MemStatsSnapshot after_suspend = {};
  MemStatsSnapshot after_resume = {};

  memset(&mccl_unique_id, 0, sizeof(mccl_unique_id));

  if (my_rank == 0) {
    printf("Starting Communicator Memory Management example\n");
  }
  local_ok = my_rank != 0 ||
             checkMcclResult(mcclGetUniqueId(&mccl_unique_id),
                             "mcclGetUniqueId(&mccl_unique_id)");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;
  util_broadcast(0, my_rank, &mccl_unique_id);

  if (!syncStepResult(
          my_rank,
          checkMusaResult(musaSetDevice(local_device),
                          "musaSetDevice(local_device)"),
          false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;
  printf("  Rank %d using GPU device %d\n", my_rank, local_device);

  if (!syncStepResult(
          my_rank,
          checkMcclResult(
              mcclCommInitRank(&comm, total_ranks, mccl_unique_id, my_rank),
              "mcclCommInitRank(&comm, total_ranks, mccl_unique_id, my_rank)"),
          false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;
  printf("  Rank %d initialized communicator for %d total ranks\n",
         my_rank, total_ranks);

  local_ok = collectStatsIfSupported(comm, &before_register,
                                     &mem_manager_supported);
  local_skip = local_ok && !mem_manager_supported;
  if (!syncStepResult(my_rank, local_ok, local_skip, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;
  if (global_flags & kExampleSyncSkip) {
    if (my_rank == 0) {
      fprintf(stderr,
              "SKIP: Communicator memory management is unavailable on at least "
              "one rank of this communicator\n");
    }
    skipped = true;
    status = 0;
    goto cleanup;
  }

  local_ok = checkStatsConsistency(before_register, my_rank, "initial query") &&
             checkSuspendedState(before_register, 0, my_rank, "initial query");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;
  printStats(before_register, my_rank, "initial");

  local_ok =
      checkMcclResult(mcclMemAlloc(&tracked_buffer, kTrackedBytes),
                      "mcclMemAlloc(&tracked_buffer, kTrackedBytes)") &&
      checkMusaResult(musaMemset(tracked_buffer, my_rank & 0xff, kTrackedBytes),
                      "musaMemset(tracked_buffer, my_rank & 0xff, kTrackedBytes)");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;

  local_ok = checkMcclResult(
      mcclCommWindowRegister(comm, tracked_buffer, kTrackedBytes, &tracked_win,
                             0),
      "mcclCommWindowRegister(comm, tracked_buffer, kTrackedBytes, &tracked_win, 0)");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    destroy_only = true;
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) {
    destroy_only = true;
    goto cleanup;
  }

  local_ok = collectStats(comm, &after_register) &&
             checkStatsConsistency(after_register, my_rank,
                                   "window registration");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;
  printStats(after_register, my_rank, "after registration");
  local_ok = true;
  if (after_register.total < before_register.total ||
      after_register.persist < before_register.persist) {
    fprintf(stderr,
            "Rank %d: tracked registration decreased logical stats unexpectedly "
            "(before total=%llu persist=%llu, after total=%llu persist=%llu)\n",
            my_rank, (unsigned long long)before_register.total,
            (unsigned long long)before_register.persist,
            (unsigned long long)after_register.total,
            (unsigned long long)after_register.persist);
    local_ok = false;
  }
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;
  if (my_rank == 0 && after_register.suspendable == 0) {
    printf("  NOTE: communicator currently exposes no tracked suspendable "
           "bytes; this example will validate state transitions and logical "
           "stats consistency.\n");
  }

  local_ok = checkMcclResult(mcclCommSuspend(comm, MCCL_SUSPEND_MEM),
                             "mcclCommSuspend(comm, MCCL_SUSPEND_MEM)");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    destroy_only = true;
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) {
    destroy_only = true;
    goto cleanup;
  }
  suspend_active = true;

  local_ok = collectStats(comm, &after_suspend) &&
             checkStatsConsistency(after_suspend, my_rank, "mcclCommSuspend") &&
             checkLogicalStatsStable(after_register, after_suspend, my_rank,
                                     "mcclCommSuspend") &&
             checkSuspendedState(after_suspend, 1, my_rank, "mcclCommSuspend");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    destroy_only = true;
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) {
    destroy_only = true;
    goto cleanup;
  }
  printStats(after_suspend, my_rank, "after suspend");

  local_ok = checkMcclResult(mcclCommResume(comm), "mcclCommResume(comm)");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    destroy_only = true;
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) {
    destroy_only = true;
    goto cleanup;
  }
  suspend_active = false;

  local_ok = collectStats(comm, &after_resume) &&
             checkStatsConsistency(after_resume, my_rank, "mcclCommResume") &&
             checkLogicalStatsStable(after_register, after_resume, my_rank,
                                     "mcclCommResume") &&
             checkSuspendedState(after_resume, 0, my_rank, "mcclCommResume");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;
  printStats(after_resume, my_rank, "after resume");

  status = 0;
cleanup:
  bool cleanup_destroy_only = destroy_only || suspend_active;
  if (tracked_win != NULL && !cleanup_destroy_only) {
    if (!checkMcclResult(mcclCommWindowDeregister(comm, tracked_win),
                         "mcclCommWindowDeregister(comm, tracked_win)")) {
      status = 1;
    } else {
      tracked_win = NULL;
    }
  }
  bool defer_buffer_free = tracked_buffer != NULL && tracked_win != NULL;
  if (tracked_buffer != NULL && tracked_win == NULL) {
    if (!checkMcclResult(mcclMemFree(tracked_buffer),
                         "mcclMemFree(tracked_buffer)")) {
      status = 1;
    } else {
      tracked_buffer = NULL;
    }
  }
  bool comm_destroyed = false;
  if (comm != NULL) {
    if (!cleanup_destroy_only &&
        !checkMcclResult(mcclCommFinalize(comm), "mcclCommFinalize(comm)")) {
      status = 1;
    }
    if (!checkMcclResult(mcclCommDestroy(comm), "mcclCommDestroy(comm)")) {
      status = 1;
    } else {
      comm_destroyed = true;
    }
  }
  if (defer_buffer_free && tracked_buffer != NULL && comm_destroyed) {
    if (!checkMcclResult(mcclMemFree(tracked_buffer),
                         "mcclMemFree(tracked_buffer)")) {
      status = 1;
    } else {
      tracked_buffer = NULL;
    }
  }
  if (my_rank == 0) {
    if (status == 0 && !skipped) {
      printf("OK: mcclCommSuspend/mcclCommResume/mcclCommMemStats\n");
    }
  }

  if (status != 0) {
    fflush(stdout);
    fflush(stderr);
    return exampleFailure();
  }
  return NULL;
}

int main(int argc, char* argv[]) {
  return run_example(argc, argv, commManageMemory);
}
