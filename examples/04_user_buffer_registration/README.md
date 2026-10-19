<!--
  This file has been modified by Moore Threads Technology Co., Ltd.
  Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
-->

<!--
  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# MCCL User Buffer Registration Examples

## Overview
This directory contains minimal examples that demonstrate MCCL user buffer
registration for improving performance by allowing MCCL to operate directly on
user-allocated buffers.

## Examples

### [01_allreduce](01_allreduce/)
**AllReduce with User Buffer Registration**
- **Pattern**: Register communication buffers once and reuse across operations
- **API**: `mcclCommRegister`, `mcclCommDeregister`, `mcclMemAlloc`,
  `mcclAllReduce`
- **Use case**: Repeated collectives on the same buffers; performance-critical
  workloads
- **Key features**:
  - Buffers allocated via `mcclMemAlloc` for registration compatibility
  - Registration handles managed explicitly (register → use → deregister)
  - Collective operations executed on registered buffers
  - Correct cleanup and verification

## Choosing the Right Pattern

*Scenario* : Optimize performance for repeated collectives on same buffers
*Addresses* : Throughput-sensitive training loops
*Dependencies* : pthread or MPI

### Why Buffer Registration?
Pre-registering buffers eliminates per-call registration overhead and enables
direct access. It can accelerate collectives and greatly reduce the resource
usage (e.g. #channel usage). Also, this is a prerequisite for advanced features
such as symmetric memory or device API calls.

```c
// Allocate using MCCL convenience function and register buffers
MCCLCHECK(mcclMemAlloc((void**)&d_send, size_bytes));
MCCLCHECK(mcclCommRegister(comm, d_send, size_bytes, &send_handle));

// Use in collectives
MCCLCHECK(mcclAllReduce(d_send, d_recv, count, mcclFloat, mcclSum, comm, stream));

// Deregister and free
MCCLCHECK(mcclCommDeregister(comm, send_handle));
MCCLCHECK(mcclMemFree(d_send));
```

## Building

### **Quick Start**
```shell
# Build example by directory name
make 01_allreduce
```

### **Individual Examples**
```shell
# Build and run AllReduce with user buffer registration
cd 01_allreduce && make
./allreduce_ub
```

## References
- [MCCL User Guide:
  Examples](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/examples)
- [MCCL API
  Reference](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/api_reference/)
- [MUSA Programming
  Guide](https://docs.mthreads.com/musa-sdk/version-5.2.0/tags/programming-guide)
