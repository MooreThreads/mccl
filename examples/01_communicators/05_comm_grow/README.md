<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Grow Communicator

This example demonstrates `mcclCommGrow`.

It creates an initial communicator with `N-1` ranks, generates a grow unique ID
from the existing communicator with `mcclCommGetUniqueId`, then has all existing
and new ranks call `mcclCommGrow` to form an `N` rank communicator. The grown
communicator is verified with a one-element AllReduce.

## Build

```shell
make
```

## Run

```shell
./comm_grow
NTHREADS=4 ./comm_grow
```

The example requires at least two MUSA devices.
