<!--
  This file has been modified by Moore Threads Technology Co., Ltd.
  Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
-->

<!--
  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# MCCL Example: One Device per Thread (pthread)

This example demonstrates MCCL communicator lifecycle management using pthreads, with one GPU per
thread.

## Overview

This example shows how to use MCCL in a multi-threaded environment where each pthread manages one
GPU device. It demonstrates the proper initialization and cleanup sequence for MCCL communicators
within threads.

## What This Example Does

1. **Thread Creation**:
   - Creates one pthread per available GPU or `NTHREADS` if set
   - Each thread manages its own MUSA device context

2. **Communicator Creation**:
   - Uses `mcclCommInitRank` with unique ID across threads
   - Each thread initializes its own communicator
   - Demonstrates thread-safe MCCL initialization

3. **Verification**:
   - Queries communicator properties (rank, size, device)
   - Confirms successful initialization across all threads

4. **Cleanup**:
   - Proper resource cleanup order within each thread
   - Demonstrates correct MCCL and MUSA resource management

## Building and Running

### Build
```shell
make  [MCCL_HOME=<path-to-mccl>] [MUSA_HOME=<path-to-musa>]
```

### Run with specific thread count (number of GPUs)
```shell
[NTHREADS=n] ./one_device_per_pthread
```

### Run with MCCL debug output
```shell
MCCL_DEBUG=INFO ./one_device_per_pthread
```

## Code Walk-through

### Key Function: mcclCommInitRank in threads
```c
// Each thread creates it's own copy of struct `threadData_t`.
typedef struct {
  int thread_id; // thread_id is set when thread is created
  int num_gpus; // num_gpus is set by querying the MUSA devices
  mcclUniqueId commId; // commId is set by mcclGetUniqueId
  mcclComm_t* comms;
} threadData_t;
threadData_t* data;

// Each thread initializes its own communicator
MCCLCHECK(mcclCommInitRank(&data->comms[thread_id], data->num_gpus, data->commId, data->thread_id));
```

In this approach:
- Each thread gets its own MCCL rank (0, 1, 2...)
- Does not need explicit distribution of `uniqueId` since it uses a global variable.

## Expected Output

```
Using 4 devices with pthreads
Creating 4 threads for MCCL communicators
  Thread 0: Set device 0 and created stream
  Thread 1: Set device 1 and created stream
  Thread 2: Set device 2 and created stream
  Thread 3: Set device 3 and created stream
  Thread 0: MCCL communicator initialized
  Thread 1: MCCL communicator initialized
  Thread 2: MCCL communicator initialized
  Thread 3: MCCL communicator initialized
All threads synchronized - communicators ready
  Thread 0: Communicator rank 0 of 4
  Thread 1: Communicator rank 1 of 4
  Thread 2: Communicator rank 2 of 4
  Thread 3: Communicator rank 3 of 4
  Thread 0: Destroyed MCCL communicator
  Thread 1: Destroyed MCCL communicator
  Thread 2: Destroyed MCCL communicator
  Thread 3: Destroyed MCCL communicator
  Thread 0: Resources cleaned up
  Thread 1: Resources cleaned up
  Thread 2: Resources cleaned up
  Thread 3: Resources cleaned up
All threads completed
Success
```

## When to Use pthread Approach

### Ideal Use Cases
- **Thread-based applications**: When your application is already threaded
- **Single-node workloads**: All GPUs on one machine
- **Shared memory**: Need to share data structures between GPU contexts

### When NOT to Use
- **Multi-node clusters**: Cannot scale beyond one node
- **Process isolation**: When GPU contexts should be isolated
- **Complex applications**: Multi-process approach may be cleaner

## Performance Considerations

- **Advantages**:
  - Shared address space between threads
  - Easier data sharing between GPU contexts
  - No MPI overhead

- **Disadvantages**:
  - Thread synchronization complexity
  - Limited to single node

## Common Issues and Solutions

1. **Thread synchronization errors**:
   - Ensure all threads use the same MCCL unique ID
   - Proper pthread synchronization (barriers, joins)

2. **MUSA context conflicts**:
   - Each thread must call `musaSetDevice()` before MUSA operations
   - Don't share MUSA streams between threads

3. **Resource cleanup order**:
   - Always destroy MCCL communicators before MUSA resources
   - Synchronize streams before destroying communicators

## Error Handling

The example uses simplified error handling with CHECK macros:
- **MUSACHECK**: Exits immediately on MUSA errors
- **MCCLCHECK**: Exits immediately on MCCL errors
- **No async error checking**: Simplified for clarity
- **Thread safety**: Each thread handles its own errors

## Highlighted Environment Variables

- `NTHREADS`: Number of threads to create (defaults to number of GPUs)

See examples/README.md for the full list.

## Next Steps

After understanding this example:
1. Try using the collective examples and add the pthread approach
2. Compare with MPI-based multi-process approach
