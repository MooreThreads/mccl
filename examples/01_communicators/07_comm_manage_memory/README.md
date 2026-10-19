<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Manage Communicator Memory

This example demonstrates the **host-side** communicator memory management
APIs:

- `mcclCommSuspend`
- `mcclCommResume`
- `mcclCommMemStats`

Each rank/thread creates a communicator using the common `run_example` launch
framework, records the initial memory statistics, registers a small window to
exercise the best-effort tracked-registration path, and then suspends
communicator memory with `mcclCommSuspend(comm, MCCL_SUSPEND_MEM)`. The example
always verifies the `mcclStatGpuMemSuspended` state transition and the logical
stats consistency. On platforms where the communicator exposes tracked
suspendable bytes, those bytes remain logically visible across suspend/resume;
on platforms where no suspendable bytes are tracked yet, the example reports
that it is validating the state machine only. A failed registration check means
the logical stats decreased unexpectedly; it does not require the counters to
increase on every platform. If suspend/resume fails, the communicator memory
state is treated as destroy-only and the example does not attempt further
memory-management operations on that communicator.

## Build

```shell
make [MPI=1] [MPI_HOME=<path>] [MCCL_HOME=<path>] [MUSA_HOME=<path>]
```

## Run

```shell
# pthread (default) - all visible GPUs
./comm_manage_memory

# pick number of pthreads
NTHREADS=2 ./comm_manage_memory

# MPI
mpirun -np 2 ./comm_manage_memory
```
