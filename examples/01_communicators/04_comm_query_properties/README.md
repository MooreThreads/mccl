<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Query Communicator Properties

This example demonstrates `mcclCommQueryProperties`, a **host-side** API that
reports communicator capabilities such as rank information, device API support,
LSA team count, and GIN backend type.

Each rank performs the query inside its own pthread (or MPI process) using the
common `run_example` launch framework (one device per rank).

## Build

```shell
make [MPI=1] [MPI_HOME=<path>] [MCCL_HOME=<path>] [MUSA_HOME=<path>]
```

## Run

```shell
# pthread (default) - all visible GPUs
./comm_query_properties

# pick number of pthreads
NTHREADS=2 ./comm_query_properties

# MPI
mpirun -np 2 ./comm_query_properties
```
