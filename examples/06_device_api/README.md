<!--
  This file has been modified by Moore Threads Technology Co., Ltd.
  Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
-->

<!--
  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# MCCL Device API Examples

## Overview
This directory contains minimal examples that demonstrate MCCL's device API,
enabling users to perform inter-GPU communication within their own kernels.

## Examples

### [01_allreduce_lsa](01_allreduce_lsa/)
**AllReduce with Device Kernel Implementation**
- **Pattern**: GPU kernel performs collectives using device communicators
- **API**: `mcclDevCommCreate`, `mcclCommWindowRegister`, device-side LSA
  barriers, `mcclAllReduce`
- **Use case**: Allreduce operations with custom operations, fusing allreduce
  operation with previous/next compute operation.
- **Key features**:
  - Device communicator creation with LSA barrier support
  - Symmetric memory windows for peer memory access
  - Device kernels coordinating via LSA barriers
  - Host launches kernel; kernel performs AllReduce on-device

### [02_alltoall_gin](02_alltoall_gin/)
**Pure GIN AlltoAll - Network-Only Communication**
- **Pattern**: GPU kernel performs AlltoAll using only GIN for all peers
- **API**: `mcclDevCommCreate` with GIN support, `mcclGin`, GIN barriers and signals
- **Use case**: Multi-node AlltoAll with consistent network-based communication
- **Key features**:
  - Pure GIN implementation (no LSA optimizations)
  - Network barriers for cross-node synchronization
  - Signal-based completion detection
  - Baseline network performance measurements

### [03_alltoall_hybrid](03_alltoall_hybrid/)
**Hybrid AlltoAll - Optimized Communication**
- **Pattern**: GPU kernel performs AlltoAll using LSA for local peers, GIN for remote
- **API**: `mcclDevCommCreate` with both LSA and GIN support, peer classification
- **Use case**: Multi-node AlltoAll with optimal performance across topologies
- **Key features**:
  - Hybrid implementation for optimal performance
  - Intelligent peer classification (local vs remote)
  - Combined LSA and GIN synchronization
  - Production-ready optimized communication patterns

### [04_runtime_properties](04_runtime_properties/)
**Device API Runtime Properties and Lifecycle**
- **Pattern**: Host creates a communicator, queries Device API capabilities,
  registers a symmetric window, queries device pointers, and creates/destroys a
  `mcclDevComm`.
- **API**: `mcclCommQueryProperties`, `mcclGetLsaDevicePointer`,
  `mcclGetPeerDevicePointer`, `mcclDevCommCreate`, `mcclDevCommDestroy`
- **Use case**: Guard public header, host-only include, devComm ABI, runtime
  lifecycle, and S5000 multimem unsupported behavior.

### [05_reduce_copy_lsa](05_reduce_copy_lsa/)
**reduce_copy LSA and Local Device Primitives**
- **Pattern**: User device kernel validates reduce/copy helpers on registered
  LSA windows and local buffers.
- **API**: `mcclLsaReduceSum`, `mcclLsaCopy`, `mcclLsaReduceSumCopy`,
  `mcclLocalReduceSum`, `mcclLocalCopy`, `mcclLocalReduceSumCopy`
- **Use case**: Guard NCCL 2.30.4-style reduce_copy Device API support while
  keeping S5000 multimem native paths explicitly unsupported.

### [06_symmetric_fallback](06_symmetric_fallback/)
**Symmetric Registered Collective Fallback**
- **Pattern**: Registers symmetric collective buffers and validates
  `mcclAllGather` / `mcclReduceScatter` correctness with symmetric GIN kernels
  disabled by default.
- **API**: `mcclCommWindowRegister`, `mcclAllGather`, `mcclReduceScatter`
- **Use case**: 验证 S5000 上的 symmetric GIN 原生 rail-ring / rail-A2A
  数据路径；未声明 GIN 能力或资源申请失败时，自动回退到 LSA。

原生路径说明：
- 设置 `MCCL_SYM_GIN_KERNELS_ENABLE=1` 后，只有 communicator 宣告
  `MCCL_GIN_CONNECTION_RAIL` 或 `FULL` 时才会选择 GIN kernel。
- S5000 通过 MTX `cp.async`/`asyncbar` 包装器启用 TMA 能力门控；
  `fence.proxy.async` 和 multimem 没有 S5000 等价接口，因此保持显式
  no-op/回退路径。
- outbox/inbox scratch session、rail signal、counter 和 barrier 一起申请；
  可选 GIN 资源申请失败不会关闭 LSA。

### [07_gin_flushasync_smoke](07_gin_flushasync_smoke/)
**GIN put/get + flushAsync/wait smoke test**
- **Pattern**: A minimal single-kernel peer exchange that issues one `put()`, one
  `get()`, then uses `flushAsync()` + `wait()` to close the peer completion
  boundary before host-side verification.
- **API**: `mcclDevCommCreate`, `mcclCommWindowRegister`, `mcclGin::put`,
  `mcclGin::get`, `mcclGin::flushAsync`, `mcclGin::wait`
- **Use case**: Smoke-test the new per-peer asynchronous flush request flow with
  directly checkable correctness results.

> Note: The host-side helpers `mcclCommQueryProperties` and
> `mcclGetLsaDevicePointer` previously lived here as
> `04_comm_query_properties` and `05_get_lsa_device_pointer`. They have been
> moved to the directories that match their host API category:
> - [`../01_communicators/04_comm_query_properties`](../01_communicators/04_comm_query_properties/)
> - [`../05_symmetric_memory/02_get_lsa_device_pointer`](../05_symmetric_memory/02_get_lsa_device_pointer/)

## Choosing the Right Pattern

*Scenario* : Custom kernels fusing computation and communication.
*Addresses* : Schedule communication from inside a MUSA kernel.
*Dependencies* : pthread or MPI

### Why the Device API?
The device API allows MCCL communication within MUSA kernels, fusing communication and computation steps:
```cpp
// Host:
// 1) Create device communicator + requirements
// 2) Register symmetric memory window for peer access
mcclDevComm devComm; mcclDevCommRequirements reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
reqs.lsaBarrierCount = MCCL_DEVICE_CTA_COUNT;
MCCLCHECK(mcclDevCommCreate(comm, &reqs, &devComm));
MCCLCHECK(mcclCommWindowRegister(comm, buffer, size, &win, MCCL_WIN_COLL_SYMMETRIC));

// Device:
// - Use barriers for cross-GPU synchronization
// - Access peers via symmetric window (LSA pointers)
myAllReduceKernel<<<grid, block>>>(win, devComm);
```

## Building

### **Quick Start**
```shell
# Build example by directory name
make 01_allreduce_lsa
make 02_alltoall_gin
make 03_alltoall_hybrid
make 04_runtime_properties
make 05_reduce_copy_lsa
make 06_symmetric_fallback
make 07_gin_flushasync_smoke
```

### **Individual Examples**
```shell
# Build and run the device API AllReduce
cd 01_allreduce_lsa && make
./allreduce_lsa

# Build and run the Pure GIN AlltoAll example
cd 02_alltoall_gin && make
./alltoall_gin

# Build and run the Hybrid AlltoAll example
cd 03_alltoall_hybrid && make
./alltoall_hybrid

# Build and run Device API runtime checks
cd 04_runtime_properties && make
./runtime_properties

# Build and run reduce_copy primitive checks
cd 05_reduce_copy_lsa && make
./reduce_copy_lsa

# Build and run symmetric fallback checks
cd 06_symmetric_fallback && make
./symmetric_fallback

# Build and run the GIN flushAsync/wait smoke test
cd 07_gin_flushasync_smoke && make
./gin_flushasync_smoke
```

## References
- [MCCL User Guide:
  Examples](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/examples)
- [MCCL API
  Reference](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/api_reference/)
- [MUSA Programming
  Guide](https://docs.mthreads.com/musa-sdk/version-5.2.0/tags/programming-guide)
