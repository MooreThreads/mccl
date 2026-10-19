<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Get LSA Device Pointer

This example demonstrates `mcclGetLsaDevicePointer`, a **host-side** API that
returns a device pointer for an LSA-accessible symmetric memory window.

Each rank registers its own `MCCL_WIN_COLL_SYMMETRIC` window inside its own
pthread (or MPI process) using the common `run_example` launch framework, and
queries the LSA device pointer for every peer rank. If the communicator does
not expose device API support on the current platform, the rank prints `SKIP`
and exits cleanly.

## Build

```shell
make [MPI=1] [MPI_HOME=<path>] [MCCL_HOME=<path>] [MUSA_HOME=<path>]
```

## Run

```shell
# pthread (default) - all visible GPUs
./get_lsa_device_pointer_sm

# pick number of pthreads
NTHREADS=2 ./get_lsa_device_pointer_sm

# MPI
mpirun -np 2 ./get_lsa_device_pointer_sm
```
