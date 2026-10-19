<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# GIN flushAsync/wait smoke test

This example is a minimal Device API smoke test for the new `mcclGin`
`flushAsync()` / `wait()` flow.

It launches one kernel that:
- issues a `put()` to the next rank in a ring,
- issues a `get()` from that same peer,
- calls `flushAsync()` for that peer,
- later calls `wait()` on the returned request.

The host then validates two results:
- the peer-visible `put()` landed in the expected slot,
- the local `get()` buffer contains the expected value fetched from the peer.

This is a correctness smoke test, not a performance example.

## Build

```shell
make
```

## Run

```shell
make test
```

- The test target forces `MCCL_GIN_TYPE=2` so the example runs on the proxy GIN backend.
- MPI mode runs with `mpirun -np 2`.
- pthread mode forces `NTHREADS=2` so the example exercises a two-rank peer path.
