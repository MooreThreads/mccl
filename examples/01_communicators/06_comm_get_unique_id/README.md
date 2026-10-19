<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Get Communicator Unique ID

This example demonstrates `mcclCommGetUniqueId`, a **host-side** API that
extracts a new unique ID from an already initialized communicator.

Each rank/thread creates a communicator using the common `run_example` launch
framework (pthread by default, MPI when `MPI=1`). Rank 0 then calls
`mcclCommGetUniqueId`, broadcasts the returned ID, and validates that it is
non-zero. If the returned bytes match the original initialization ID, the
example prints a note and still treats the ID as valid.

## Build

```shell
make [MPI=1] [MPI_HOME=<path>] [MCCL_HOME=<path>] [MUSA_HOME=<path>]
```

## Run

```shell
# pthread (default) - all visible GPUs
./comm_get_unique_id

# pick number of pthreads
NTHREADS=2 ./comm_get_unique_id

# MPI
mpirun -np 2 ./comm_get_unique_id
```
