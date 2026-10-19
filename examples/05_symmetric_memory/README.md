<!--
  This file has been modified by Moore Threads Technology Co., Ltd.
  Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
-->

<!--
  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# MCCL Symmetric Memory Examples

## Overview
This directory contains minimal examples that demonstrate MCCL symmetric memory
windows for improving performance of collective operations when all ranks use
consistent memory layouts.

## Examples

### [01_allreduce](01_allreduce/)
**AllReduce with Symmetric Memory Windows**
- **Pattern**: Register symmetric windows per rank and use them for collectives
- **API**: `mcclCommWindowRegister`, `mcclCommWindowDeregister`, `mcclMemAlloc`,
  `mcclAllReduce`
- **Use case**: Large-scale collectives with consistent buffer layouts across
  ranks
- **Key features**:
  - Buffers allocated via `mcclMemAlloc` for symmetric compatibility
  - Windows registered as `MCCL_WIN_COLL_SYMMETRIC`
  - Collective operations executed on symmetric windows
  - Correct deregistration and cleanup

### [02_get_lsa_device_pointer](02_get_lsa_device_pointer/)
**Query LSA Device Pointer (Host API)**
- **Pattern**: Register a symmetric window and query its LSA device pointer
  from the host for every peer in the LSA team
- **API**: `mcclCommWindowRegister`, `mcclGetLsaDevicePointer`,
  `mcclCommQueryProperties`
- **Use case**: Validate and demonstrate host-side access to the device pointer
  used by LSA-accessible symmetric windows (skips gracefully on platforms
  without device API support)
- **Key features**:
  - Built on the pthread / MPI `run_example` framework (one device per rank)
  - Iterates over all peers in the LSA team and prints the resulting pointers

### [03_win_get_user_ptr](03_win_get_user_ptr/)
**Get Window User Pointer (Host API)**
- **Pattern**: Register a symmetric window and retrieve its original user
  pointer from the host
- **API**: `mcclWinGetUserPtr`, `mcclCommWindowRegister`,
  `mcclCommQueryProperties`
- **Use case**: Validate that MCCL preserves the application-owned pointer
  associated with a symmetric window
- **Key features**:
  - Built on the pthread / MPI `run_example` framework (one device per rank)
  - Verifies that `mcclWinGetUserPtr(comm, NULL, ...)` is rejected on the
    supported path
  - Registers an `MCCL_WIN_COLL_SYMMETRIC` window and checks the returned user
    pointer matches the original allocation
  - Validates the documented `nullptr` fallback path with `win == NULL` when
    host-side symmetric window support is unavailable

## Choosing the Right Pattern

*Scenario* : Large-scale training with consistent memory patterns
*Addresses* : Low-latency, high-bandwidth collectives on supported systems
*Dependencies* : pthread or MPI

### Why Symmetric Windows?
Symmetric windows enable MCCL to apply optimized collective protocols when all
ranks use consistent layouts. The memory needs to be allocated through the MUSA
Virtual Memory Management (VMM) API and registered with MCCL.

```c
// Allocate using MCCL provided convenience function and register symmetric windows
MCCLCHECK(mcclMemAlloc(&buffer, size_bytes));
MCCLCHECK(mcclCommWindowRegister(comm, buffer, size_bytes, &win, MCCL_WIN_COLL_SYMMETRIC));

// Collective using symmetric windows
MCCLCHECK(mcclAllReduce(buffer, buffer, count, mcclFloat, mcclSum, comm, stream));

// Deregister and free
MCCLCHECK(mcclCommWindowDeregister(comm, win));
MCCLCHECK(mcclMemFree(buffer));
```

## Building

### **Quick Start**
```shell
# Build example by directory name
make 01_allreduce
make 02_get_lsa_device_pointer
make 03_win_get_user_ptr
```

### **Individual Examples**
```shell
# Build and run AllReduce with symmetric windows
cd 01_allreduce && make
./allreduce_sm

# Build and run LSA device pointer query example
cd 02_get_lsa_device_pointer && make
./get_lsa_device_pointer_sm

# Build and run window user pointer query example
cd 03_win_get_user_ptr && make
./win_get_user_ptr_sm
```

## References
- [MCCL User Guide:
  Examples](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/examples)
- [MCCL API
  Reference](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/api_reference/)
- [MUSA Programming
  Guide](https://docs.mthreads.com/musa-sdk/version-5.2.0/tags/programming-guide)
