<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Get Window User Pointer

This example demonstrates `mcclWinGetUserPtr`, a **host-side** API that
returns the original user pointer associated with an MCCL window.

Each rank/thread creates a communicator using the common `run_example` launch
framework. When `mcclCommQueryProperties(...).deviceApiSupport` reports that
the host-side symmetric-window APIs are available, the rank first verifies that
`mcclWinGetUserPtr(comm, NULL, ...)` is rejected on the supported path, then
registers an `MCCL_WIN_COLL_SYMMETRIC` window and checks that
`mcclWinGetUserPtr` returns the original user pointer. When that capability is
unavailable, the example validates that the API returns `nullptr` on the
documented fallback path. That fallback is a capability path only: this example
intentionally passes `NULL`, and it does not claim that an arbitrary non-null
window handle would be validated on an unsupported communicator. If the
communicator reports support but `mcclMemAlloc` still falls back to a
non-registrable allocation, the example prints `SKIP` after the NULL-window
check instead of failing the run.

## Build

```shell
make [MPI=1] [MPI_HOME=<path>] [MCCL_HOME=<path>] [MUSA_HOME=<path>]
```

## Run

```shell
# pthread (default) - all visible GPUs
./win_get_user_ptr_sm

# pick number of pthreads
NTHREADS=2 ./win_get_user_ptr_sm

# MPI
mpirun -np 2 ./win_get_user_ptr_sm
```
