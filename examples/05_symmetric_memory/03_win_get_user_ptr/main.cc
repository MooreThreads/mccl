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

static const size_t kWindowBytes = MCCL_WIN_REQUIRED_ALIGNMENT;

enum ExampleSyncFlags {
  kExampleSyncFail = 1 << 0,
  kExampleSyncSkip = 1 << 1,
  kExampleSyncSupported = 1 << 2,
  kExampleSyncUnsupported = 1 << 3,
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

static bool validateNullWindowRejected(mcclComm_t comm, int my_rank) {
  void* out_user_ptr = (void*)(uintptr_t)0x1;
  mcclResult_t ret = mcclWinGetUserPtr(comm, NULL, &out_user_ptr);
  if (ret != mcclInvalidArgument) {
    fprintf(stderr,
            "Rank %d: expected mcclInvalidArgument from mcclWinGetUserPtr "
            "with NULL window on a supported communicator, got %d\n",
            my_rank, ret);
    return false;
  }
  return true;
}

static bool validateUnsupportedPath(mcclComm_t comm, int my_rank) {
  void* out_user_ptr = (void*)(uintptr_t)0x1;
  if (!checkMcclResult(mcclWinGetUserPtr(comm, NULL, &out_user_ptr),
                       "mcclWinGetUserPtr(comm, NULL, &out_user_ptr)")) {
    return false;
  }
  if (out_user_ptr != NULL) {
    fprintf(stderr,
            "Rank %d: expected nullptr from mcclWinGetUserPtr when "
            "symmetric window host API support is unavailable, got %p\n",
            my_rank, out_user_ptr);
    return false;
  }

  printf("  Rank %d validated the nullptr fallback path\n", my_rank);
  return true;
}

static bool validateRegisteredWindowPath(mcclComm_t comm, int my_rank,
                                         bool* skipped, bool* destroy_only,
                                         void** deferred_user_ptr) {
  void* user_ptr = NULL;
  void* out_user_ptr = NULL;
  mcclWindow_t win = NULL;
  mcclResult_t ret = mcclSuccess;
  bool ok = false;
  bool local_ok = false;
  int local_flags = 0;
  int global_flags = 0;

  if (skipped == NULL || destroy_only == NULL || deferred_user_ptr == NULL) {
    return false;
  }
  *skipped = false;
  *destroy_only = false;
  *deferred_user_ptr = NULL;

  local_ok = checkMcclResult(mcclMemAlloc(&user_ptr, kWindowBytes),
                             "mcclMemAlloc(&user_ptr, kWindowBytes)") &&
             checkMusaResult(musaMemset(user_ptr, my_rank & 0xff, kWindowBytes),
                             "musaMemset(user_ptr, my_rank & 0xff, kWindowBytes)") &&
             checkMusaResult(musaDeviceSynchronize(), "musaDeviceSynchronize()");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;

  ret = mcclCommWindowRegister(comm, user_ptr, kWindowBytes, &win,
                               MCCL_WIN_COLL_SYMMETRIC);
  local_flags = 0;
  if (ret == mcclUnhandledMusaError) {
    local_flags |= kExampleSyncSkip;
  } else if (ret != mcclSuccess) {
    local_flags |= kExampleSyncFail;
  }
  if (!syncExampleFlags(my_rank, local_flags, &global_flags)) {
    *destroy_only = true;
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) {
    *destroy_only = true;
    goto cleanup;
  }
  if (global_flags & kExampleSyncSkip) {
    if (my_rank == 0) {
      fprintf(stderr,
              "SKIP: Get Window User Pointer requires symmetric VMM window "
              "registration, but at least one rank could not retain the "
              "mcclMemAlloc buffer as a symmetric window\n");
    }
    *skipped = true;
    *destroy_only = true;
    ok = true;
    goto cleanup;
  }

  local_ok =
      checkMcclResult(
          ret,
          "mcclCommWindowRegister(comm, user_ptr, kWindowBytes, &win, MCCL_WIN_COLL_SYMMETRIC)") &&
      checkMcclResult(mcclWinGetUserPtr(comm, win, &out_user_ptr),
                      "mcclWinGetUserPtr(comm, win, &out_user_ptr)");
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;

  local_ok = true;
  if (out_user_ptr != user_ptr) {
    fprintf(stderr,
            "Rank %d: mcclWinGetUserPtr returned %p, expected %p\n",
            my_rank, out_user_ptr, user_ptr);
    local_ok = false;
  }
  if (!syncStepResult(my_rank, local_ok, false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;

  printf("  Rank %d received user pointer %p from mcclWinGetUserPtr\n",
         my_rank, out_user_ptr);
  ok = true;
cleanup:
  if (win != NULL && !*destroy_only &&
      !checkMcclResult(mcclCommWindowDeregister(comm, win),
                       "mcclCommWindowDeregister(comm, win)")) {
    ok = false;
  } else if (win != NULL && !*destroy_only) {
    win = NULL;
  }
  if (user_ptr != NULL) {
    if (win == NULL) {
      if (!checkMcclResult(mcclMemFree(user_ptr), "mcclMemFree(user_ptr)")) {
        ok = false;
      }
    } else {
      *deferred_user_ptr = user_ptr;
    }
  }
  return ok;
}

static void* exampleFailure() {
  return reinterpret_cast<void*>(static_cast<uintptr_t>(1));
}

void* winGetUserPtr(int my_rank, int total_ranks, int local_device,
                    int devices_per_rank) {
  (void)devices_per_rank;

  mcclComm_t comm = NULL;
  int status = 1;
  bool skipped = false;
  bool destroy_only = false;
  void* deferred_user_ptr = NULL;
  mcclUniqueId mccl_unique_id;
  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  int capability_flags = 0;
  int global_flags = 0;
  bool local_ok = false;

  memset(&mccl_unique_id, 0, sizeof(mccl_unique_id));

  if (my_rank == 0) {
    printf("Starting Get Window User Pointer example\n");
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

  if (!syncStepResult(
          my_rank,
          checkMcclResult(mcclCommQueryProperties(comm, &props),
                          "mcclCommQueryProperties(comm, &props)"),
          false, &global_flags)) {
    goto cleanup;
  }
  if (global_flags & kExampleSyncFail) goto cleanup;

  // deviceApiSupport is the public communicator capability that reports
  // whether symmetric-window host APIs such as mcclWinGetUserPtr are
  // available on this communicator.
  capability_flags =
      props.deviceApiSupport ? kExampleSyncSupported : kExampleSyncUnsupported;
  if (!syncExampleFlags(my_rank, capability_flags, &global_flags)) {
    goto cleanup;
  }
  if ((global_flags & kExampleSyncSupported) &&
      (global_flags & kExampleSyncUnsupported)) {
    fprintf(stderr,
            "Rank %d: inconsistent deviceApiSupport across communicator "
            "ranks\n",
            my_rank);
    goto cleanup;
  }

  if (global_flags & kExampleSyncSupported) {
    if (!syncStepResult(my_rank, validateNullWindowRejected(comm, my_rank),
                        false, &global_flags)) {
      goto cleanup;
    }
    if (global_flags & kExampleSyncFail) goto cleanup;
    if (!validateRegisteredWindowPath(comm, my_rank, &skipped,
                                      &destroy_only, &deferred_user_ptr)) {
      goto cleanup;
    }
    if (skipped) {
      status = 0;
      goto cleanup;
    }
  } else {
    if (!syncStepResult(my_rank, validateUnsupportedPath(comm, my_rank), false,
                        &global_flags)) {
      goto cleanup;
    }
    if (global_flags & kExampleSyncFail) goto cleanup;
    skipped = true;
  }

  status = 0;
cleanup:
  bool comm_destroyed = false;
  if (comm != NULL) {
    if (!destroy_only &&
        !checkMcclResult(mcclCommFinalize(comm), "mcclCommFinalize(comm)")) {
      status = 1;
    }
    if (!checkMcclResult(mcclCommDestroy(comm), "mcclCommDestroy(comm)")) {
      status = 1;
    } else {
      comm_destroyed = true;
    }
  }
  if (deferred_user_ptr != NULL && comm_destroyed) {
    if (!checkMcclResult(mcclMemFree(deferred_user_ptr),
                         "mcclMemFree(deferred_user_ptr)")) {
      status = 1;
    }
  }
  if (my_rank == 0) {
    if (status == 0 && !skipped) {
      printf("OK: mcclWinGetUserPtr\n");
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
  return run_example(argc, argv, winGetUserPtr);
}
