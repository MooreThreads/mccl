<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# DevComm resource-window lifecycle

This regression exercises the internal resource windows owned by device
communicators:

- `mcclCommWindowRegister(..., MCCL_WIN_COLL_SYMMETRIC)` lazily creates the
  symmetric-kernel DevComm.
- `mcclDevCommCreate` creates a second DevComm for the example itself.
- Both DevComms are repeatedly created and destroyed while a user window is
  registered.

Every window destroy calls the best-effort persist untrack path. An internal
resource window is not registered in the memory manager, so teardown must not
untrack it blindly. The test runs with `MCCL_DEBUG=WARN` and fails if the MCCL
log contains `MemManager: cannot untrack ... entry not found`.

When `mcclStatGpuMemPersist` is available, the test also verifies that
registering the user window raises persist accounting. This prevents a future
change from hiding the warning by skipping persistence tracking altogether.

## Build and run

```shell
make
make test
```

`make test` runs a single-rank lifecycle. The internal resource-window path is
process-local and does not require MPI.
