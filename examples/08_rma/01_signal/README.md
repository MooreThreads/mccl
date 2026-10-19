<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# MCCL PutSignal/Signal/WaitSignal Example

This example demonstrates the RMA signal APIs:

- `mcclPutSignal`
- `mcclSignal`
- `mcclWaitSignal`

Each rank writes a small symmetric-memory buffer to the next rank with
`mcclPutSignal`, sends one extra `mcclSignal`, and waits for two signals from
the previous rank before verifying the received data.

Build and run:

```bash
make
NTHREADS=2 make test
```
