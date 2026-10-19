<!--
  This file has been modified by Moore Threads Technology Co., Ltd.
  Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
-->

<!--
  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# MCCL Library Examples

Welcome to the MCCL examples directory. This collection of MCCL (Moore Threads
Collective Communications Library) examples is designed to teach developers how
to effectively use MCCL in their applications. The examples progress from basic
concepts to advanced usage patterns, with each example featuring a detailed
README file. The APIs and features covered here are far from the complete set of
what MCCL provides. The [MCCL
Documentation](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/user-guide/docs/index.html)
includes a detailed description of MCCL features and APIs.

These examples showcase individual features but are not intended to maximize the
performance for an individual communication pattern. For a performance
implementation please refer to the
[mccl-tests](https://github.com/MooreThreads/mccl-tests/) GitHub repository.

## Basic Examples
We start with the most basic MCCL operations. All examples in this section are
self-contained, meaning you can copy-paste one file and compile it on its own.
The only dependencies are the MCCL library itself and, in the MPI case, an MPI
implementation. These templates tend to new users coming up to speed with MCCL
for GPU communication.

### [Communicators](01_communicators/)

This section teaches you how to create, test, and destroy a communicator. We
have provided 3 examples using a single thread, multiple threads, and multiple
processes. This section shows the different options of launching an MCCL
application.

### [Point 2 Point](02_point_to_point/)

This sample send/recv implementation uses point to point communication to
communicate in a simple ring pattern.

### [Collectives](03_collectives/)

This sample implementation shows the most basic MCCL collective communication
call.

## Advanced Features

These examples are intended for experienced users looking for best practices to
use a specific feature. For complete end-to-end templates please use the basic
examples.

Since MCCL does not include its own launcher, we have provided two popular
bootstrap mechanisms. By default these examples will be launched as separate
threads, one thread per GPU. Users can set `MPI=1` to build an MPI parallel
version which can run across multiple compute nodes. Users can optionally
provide a valid MPI installation under `MPI_HOME`.

Each example can be run individually. By default you can run each executable via
```
[NTHREADS=<number of threads>] ./<example_name>
```

If `NTHREADS` is unset, the examples will use the number of visible GPUs as
number threads. If the applications are built with `MPI` support, you can run
each executable as

```
mpirun -np <number of MPI ranks> ./<example_name>
```

To ease the readability of these examples we have moved the bootstrap and
broadcast part to the [common](common/) directory. Completely self-contained
examples are provided in the sections above.

### [User Buffer Registration](04_user_buffer_registration/)

User Buffer Registration eliminates the overhead of copying data between user
buffers and internal MCCL buffers. This folder provides sample implementation
using User Buffer Registration with common collectives.

### [Symmetric Memory Registration](05_symmetric_memory/)

Since 2.27, MCCL supports window registration, which allows users to register
local buffers into MCCL window and enables extreme low latency and high
bandwidth communication in MCCL. This folder provides sample implementation
using Symmetric Memory Registration with common collectives.

### [Device APIs](06_device_api/)

Device API enables GPU kernels to directly perform inter-GPU communication. This
enables applications to perform communication from within MUSA kernels and fuse
computation and communication, and fine-grained control over collective
implementation. This folder demonstrates how to implement collectives using
device-side kernels.


## Prerequisites

- The same prerequisites as building MCCL from source.
- Users can optionally add `MPI_HOME` for an MPI library in a non-standard
  location.

## Build Steps
The examples can be built while building the MCCL library from source. Users can
choose to build the examples with MPI support (`MPI=1`).

```
git clone https://github.com/MooreThreads/mccl.git
cd mccl
make -j examples [MPI=1]
```

or, if MCCL has already been built, the user can optionally add a non-standard
MCCL installation location:

```
cd examples
make MCCL_HOME=<path-to-mccl> [MPI=1]
```
## Environment Variables

### Build Stage
Users can use these optional variables to choose which libraries are used to
build these examples:
- `MCCL_HOME=<path>`: Local base directory of a MCCL installation.
- `MPI` : [0,1] Build the examples with MPI support.
- `MPI_HOME=<path>` : Local base directory of a MPI installation.
- `MUSA_HOME=<path>` : Local base directory of a MUSA installation.

### Run Stage
- `NTHREADS=<n>`: Number of threads to create for the threaded examples.
  Defaults to number of visible GPUs.
- `MUSA_VISIBLE_DEVICES`: Comma delimited list of GPUs visible to the
  application.
- All other MCCL [environment
  variables](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/user-guide/docs/env.html)
  apply.

## Supported OS
Linux

## Troubleshooting
Each example includes a /Common Issues and Solutions/ section for the individual
tests. For general runtime issues use the debug output enabled by setting
`MCCL_DEBUG=INFO` for detailed logging. The
[Troubleshooting](https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/user-guide/docs/troubleshooting.html)
section of the MCCL documentation also includes many helpful tips.
