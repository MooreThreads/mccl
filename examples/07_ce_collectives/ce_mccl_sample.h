/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __MCCL_CE_EXAMPLE_CE_MCCL_SAMPLE_H__
#define __MCCL_CE_EXAMPLE_CE_MCCL_SAMPLE_H__

#include <mpi.h>
#include <mccl.h>
#include <musa_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <cassert>

#define CHECK_MPI(cmd)                                                 \
  do {                                                                 \
    int e = (cmd);                                                     \
    if (e != MPI_SUCCESS) {                                            \
      char errstr[MPI_MAX_ERROR_STRING];                               \
      int len = 0;                                                     \
      MPI_Error_string(e, errstr, &len);                               \
      fprintf(stderr, "MPI error '%s' at %s:%d\n", errstr, __FILE__,  \
              __LINE__);                                               \
      MPI_Abort(MPI_COMM_WORLD, e);                                    \
    }                                                                  \
  } while (0)

#define CHECK_MUSA(cmd)                                                \
  do {                                                                 \
    musaError_t e = (cmd);                                             \
    if (e != musaSuccess) {                                            \
      fprintf(stderr, "MUSA error %s:%d '%s'\n", __FILE__, __LINE__,  \
              musaGetErrorString(e));                                  \
      exit(EXIT_FAILURE);                                              \
    }                                                                  \
  } while (0)

#define CHECK_MCCL(cmd)                                               \
  do {                                                                 \
    mcclResult_t r = (cmd);                                           \
    if (r != mcclSuccess) {                                           \
      fprintf(stderr, "MCCL error %s:%d '%s'\n", __FILE__, __LINE__, \
              mcclGetErrorString(r));                                 \
      MPI_Abort(MPI_COMM_WORLD, -1);                                   \
    }                                                                  \
  } while (0)

#endif  // __MCCL_CE_EXAMPLE_CE_MCCL_SAMPLE_H__
