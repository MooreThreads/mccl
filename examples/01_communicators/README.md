<!--
  This file has been modified by Moore Threads Technology Co., Ltd.
  Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
-->

<!--
  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# MCCL Communicator Examples

## Overview
This directory contains minimal examples that demonstrate MCCL communicator
lifecycle management (creation, query, and destruction) using different
initialization patterns.

## Examples

### [01_multiple_devices_single_process](01_multiple_devices_single_process/)
**Multiple Devices Single Process**
- **Pattern**: Single process manages all GPUs
- **API**: `mcclCommInitAll` (no external coordination)
- **Use case**: Simple single-node applications
- **Key features**:
  - Simplest initialization method
  - No MPI or threading required
  - Automatic rank assignment (0 to n-1)
  - Cannot span multiple nodes

**Run command:**
```shell
./01_multiple_devices_single_process/multiple_devices_single_process
```

### [02_one_device_per_pthread](02_one_device_per_pthread/)
**One Device per Thread with pthreads**
- **Pattern**: One thread per GPU within single process
- **API**: `mcclCommInitRank` with pthread coordination
- **Use case**: Single-node multi-GPU, thread-based parallelism
- **Key features**:
  - pthread barriers for synchronization
  - Shared memory for unique ID
  - Lower overhead than multi-process
  - Cannot span multiple nodes

**Run command:**
```shell
[NTHREADS=n] ./02_one_device_per_pthread/one_device_per_pthread
```

### [03_one_device_per_process_mpi](03_one_device_per_process_mpi/)
**One Device per Process with MPI**
- **Pattern**: One MPI process per GPU
- **API**: `mcclCommInitRank` with MPI coordination
- **Use case**: Multi-node clusters, distributed training
- **Key features**:
  - MPI broadcast for unique ID distribution
  - Process-to-GPU mapping by local MPI ranks
  - Scalable to multiple nodes

**Run command:**
```shell
mpirun -np <num_processes> ./03_one_device_per_process_mpi/one_device_per_process_mpi
```

### [04_comm_query_properties](04_comm_query_properties/)
**Query Communicator Properties (Host API)**
- **Pattern**: Each rank queries its own communicator capabilities from the host
- **API**: `mcclCommQueryProperties`, `MCCL_COMM_PROPERTIES_INITIALIZER`
- **Use case**: Discover device API, LSA, and GIN support before selecting a communication path
- **Key features**:
  - Built on the pthread / MPI `run_example` framework (one device per rank)
  - Validates `rank` / `nRanks` / `musaDev` returned by the query
  - Prints `deviceApiSupport`, `multimemSupport`, `nLsaTeams`, `ginType`,
    `railedGinType`, `hostRmaSupport`

**Run command:**
```shell
# pthread (default)
[NTHREADS=n] ./04_comm_query_properties/comm_query_properties
# MPI
mpirun -np <num_processes> ./04_comm_query_properties/comm_query_properties
```

### [05_comm_grow](05_comm_grow/)
**Grow Communicator**
- **Pattern**: Start with `N-1` ranks, add one new rank, and create an `N` rank communicator
- **API**: `mcclCommGetUniqueId`, `mcclCommGrow`
- **Use case**: Dynamic communicator membership
- **Key features**:
  - Existing ranks call `mcclCommGrow` with the parent communicator
  - New ranks join with the grow unique ID
  - Verifies the grown communicator with AllReduce

**Run command:**
```shell
[NTHREADS=n] ./05_comm_grow/comm_grow
```

### [06_comm_get_unique_id](06_comm_get_unique_id/)
**Get Communicator Unique ID (Host API)**
- **Pattern**: Each rank builds a communicator, then rank 0 extracts a new
  unique ID from it and shares it back to all participants
- **API**: `mcclCommGetUniqueId`
- **Use case**: Validate communicator-derived bootstrap IDs before handing
  them to follow-on communicator management flows
- **Key features**:
  - Built on the pthread / MPI `run_example` framework (one device per rank)
  - Prints hashes of the initialization ID and communicator-derived ID
  - Verifies that the returned ID is non-zero and prints a note if it matches
    the original initialization ID bytes

**Run command:**
```shell
# pthread (default)
[NTHREADS=n] ./06_comm_get_unique_id/comm_get_unique_id
# MPI
mpirun -np <num_processes> ./06_comm_get_unique_id/comm_get_unique_id
```

### [07_comm_manage_memory](07_comm_manage_memory/)
**Manage Communicator Memory (Host API)**
- **Pattern**: Each rank creates a communicator, queries memory statistics,
  suspends communicator memory, then resumes it
- **API**: `mcclCommSuspend`, `mcclCommResume`, `mcclCommMemStats`
- **Use case**: Validate communicator memory statistics together with
  suspend/resume state transitions from the host
- **Key features**:
  - Built on the pthread / MPI `run_example` framework (one device per rank)
  - Prints total, persistent, suspendable, and suspended memory statistics
  - Registers a small window so `mcclCommMemStats` can exercise the
    best-effort tracked-registration path when the platform exposes it
  - Verifies `mcclStatGpuMemSuspended` transitions from `0` to `1` and back to
    `0`, while tolerating platforms that currently expose no suspendable bytes

**Run command:**
```shell
# pthread (default)
[NTHREADS=n] ./07_comm_manage_memory/comm_manage_memory
# MPI
mpirun -np <num_processes> ./07_comm_manage_memory/comm_manage_memory
```

## Choosing the Right Approach

| Feature                | mcclCommInitAll | pthread          | MPI      |
|------------------------|-----------------|------------------|----------|
| **Multi-node support** | ✗               | ✗                | ✓        |
| **Process isolation**  | ✗               | ✗                | ✓        |
| **Setup complexity**   | Low             | Medium           | High     |
| **Memory overhead**    | Low             | Medium           | High     |
| **Best for**           | Simple test     | Single-node apps | Clusters |

### When to use each:
- **mcclCommInitAll**: Development, testing, simple single-node apps
- **pthread**: Single-node with thread-based parallelism needs
- **MPI**: Production distributed training, multi-node setups

## Building

### **Quick Start**
```shell
# Build all examples [or single directory]
make [directory]

# Test all examples
make test
```

### **Individual Examples**
```shell
# Build specific example
make 01_multiple_devices_single_process
make 02_one_device_per_pthread
make 03_one_device_per_process_mpi
make 04_comm_query_properties
make 05_comm_grow
make 06_comm_get_unique_id
make 07_comm_manage_memory

# Test individual example
cd 01_multiple_devices_single_process && make test
cd 02_one_device_per_pthread && make test
cd 03_one_device_per_process_mpi && make test
cd 04_comm_query_properties && make test
cd 05_comm_grow && make test
cd 06_comm_get_unique_id && make test
cd 07_comm_manage_memory && make test
```

## References
- [Moore Threads MCCL User Guide
  Examples](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/examples)
- [MCCL API
  Reference](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/api_reference/)
- [MUSA Programming
  Guide](https://docs.mthreads.com/musa-sdk/version-5.2.0/tags/programming-guide)
- [MPI Standard](https://www.mpi-forum.org/docs/)
