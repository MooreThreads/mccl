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

enum ExampleSyncFlags {
  kExampleSyncFail = 1 << 0,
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

static bool syncStepResult(int my_rank, bool local_ok, int* global_flags) {
  int local_flags = local_ok ? 0 : kExampleSyncFail;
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

static uint64_t fnv1a64(const void* data, size_t size) {
  const unsigned char* bytes = (const unsigned char*)data;
  uint64_t hash = 1469598103934665603ULL;
  for (size_t i = 0; i < size; ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

static bool allZero(const mcclUniqueId& id) {
  for (int i = 0; i < MCCL_UNIQUE_ID_BYTES; ++i) {
    if (id.internal[i] != 0) return false;
  }
  return true;
}

static void* exampleFailure() {
  return reinterpret_cast<void*>(static_cast<uintptr_t>(1));
}

void* commGetUniqueId(int my_rank, int total_ranks, int local_device,
                      int devices_per_rank) {
  (void)devices_per_rank;

  mcclComm_t comm = NULL;
  int status = 1;
  mcclUniqueId init_id;
  mcclUniqueId comm_id;
  bool non_zero = false;
  bool local_ok = false;
  int global_flags = 0;

  memset(&init_id, 0, sizeof(init_id));
  memset(&comm_id, 0, sizeof(comm_id));

  if (my_rank == 0) {
    printf("Starting Communicator Get Unique ID example\n");
  }
  local_ok = my_rank != 0 ||
             checkMcclResult(mcclGetUniqueId(&init_id),
                             "mcclGetUniqueId(&init_id)");
  if (!syncStepResult(my_rank, local_ok, &global_flags)) goto cleanup;
  if (global_flags & kExampleSyncFail) goto cleanup;
  util_broadcast(0, my_rank, &init_id);

  if (!checkMusaResult(musaSetDevice(local_device),
                       "musaSetDevice(local_device)")) {
    goto cleanup;
  }
  printf("  Rank %d using GPU device %d\n", my_rank, local_device);

  local_ok =
      checkMcclResult(mcclCommInitRank(&comm, total_ranks, init_id, my_rank),
                      "mcclCommInitRank(&comm, total_ranks, init_id, my_rank)");
  if (!syncStepResult(my_rank, local_ok, &global_flags)) goto cleanup;
  if (global_flags & kExampleSyncFail) goto cleanup;
  printf("  Rank %d initialized communicator for %d total ranks\n",
         my_rank, total_ranks);

  if (my_rank == 0) {
    local_ok = checkMcclResult(mcclCommGetUniqueId(comm, &comm_id),
                               "mcclCommGetUniqueId(comm, &comm_id)");
    if (local_ok) {
      printf("  Rank 0 called mcclCommGetUniqueId successfully\n");
      printf("  initId hash: 0x%016llx\n",
             (unsigned long long)fnv1a64(&init_id, sizeof(init_id)));
      printf("  commId hash: 0x%016llx\n",
             (unsigned long long)fnv1a64(&comm_id, sizeof(comm_id)));
    }
  }
  if (my_rank != 0) local_ok = true;
  if (!syncStepResult(my_rank, local_ok, &global_flags)) goto cleanup;
  if (global_flags & kExampleSyncFail) goto cleanup;

  util_broadcast(0, my_rank, &comm_id);

  non_zero = !allZero(comm_id);
  if (!non_zero) {
    fprintf(stderr,
            "Rank %d: mcclCommGetUniqueId validation failed (nonZero=%d)\n",
            my_rank, non_zero);
    goto cleanup;
  }
  if (my_rank == 0 &&
      memcmp(&init_id, &comm_id, sizeof(mcclUniqueId)) == 0) {
    printf("  NOTE: returned communicator unique ID matches the initialization "
           "ID bytes; this example only requires the returned ID to be valid "
           "and non-zero.\n");
  }

  status = 0;
cleanup:
  if (comm != NULL) {
    if (!checkMcclResult(mcclCommFinalize(comm), "mcclCommFinalize(comm)")) {
      status = 1;
    }
    if (!checkMcclResult(mcclCommDestroy(comm), "mcclCommDestroy(comm)")) {
      status = 1;
    }
  }
  if (my_rank == 0) {
    if (status == 0) {
      printf("OK: mcclCommGetUniqueId\n");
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
  return run_example(argc, argv, commGetUniqueId);
}
