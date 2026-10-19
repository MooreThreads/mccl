<!--
  This file has been modified by Moore Threads Technology Co., Ltd.
  Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
-->

<!--
  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# MCCL Point-to-Point Communication Examples

## Overview
This directory contains minimal examples that demonstrate MCCL point-to-point
(P2P) communication patterns on a single node. These examples focus on clarity
and correct communicator usage, resource management, and verification.

## Examples

### [01_ring_pattern](01_ring_pattern/)
**Ring Communication Pattern**
- **Pattern**: Circular data flow among all GPUs
- **API**: `mcclCommInitAll` with P2P operations (`mcclSend`/`mcclRecv`)
- **Use case**: Learning P2P communication; pipeline/data movement patterns on a
  single node
- **Key features**:
  - Initializes all GPUs in a single process
  - Computes ring neighbors with modulo arithmetic
  - Uses `mcclGroupStart/End` to prevent deadlocks
  - Verifies data correctness after transfers

## Choosing the Right Pattern

*Scenario* : Pipeline parallel training needs to send data from one GPU to
another
*Addresses* : Individual transfers between two ranks
*Dependencies* : A functional MCCL library and its dependencies

### Why `mcclCommInitAll` here?
For single-node collective examples we use `mcclCommInitAll` as it creates a
clique of communicators in one call.

```c
// Initialize all GPUs in one call
mcclComm_t* comms;
int num_gpus;
MCCLCHECK(mcclCommInitAll(comms, num_gpus, NULL));
```

## Building

### **Quick Start**
```shell
# Build example by directory name
make 01_ring_pattern
```

### **Individual Examples**
```shell
# Build and run the ring pattern
cd 01_ring_pattern && make
./ring_pattern
```

## References
- [MCCL User Guide:
  Examples](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/examples)
- [MCCL API
  Reference](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/api_reference/)
- [MUSA Programming
  Guide](https://docs.mthreads.com/musa-sdk/version-5.2.0/tags/programming-guide)
