<!--
  Copyright (c) 2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Large symmetric-window registration (2 GiB boundary)

This example registers symmetric windows whose sizes straddle `INT_MAX`
(2 GiB). It is aimed at RMA proxy registration, where the window size travels
through `mcclRmaProxyRegister()` -> `regMrSym(size_t)` -> RMA backend -> IB
memory registration. A 32-bit truncation on that path stays hidden for small
windows and starts failing (or silently under-registering) once the window is
larger than 2 GiB.

The default sweep is:

- 2048M - 4M
- 2048M
- 2048M + 4M
- 2560M

For every size the example registers the whole buffer as a symmetric window,
then writes 4 bytes with `mcclPutSignal` into the last 4 bytes of the peer
window and reads them back. The tail write is the important part: if the memory
registration was truncated, the registration call may still succeed but the
remote write at the end of the window fails or is dropped.

Build and run with two local ranks:

```bash
make
NTHREADS=2 ./large_window_register
```

Custom sizes accept `K`/`M`/`G` suffixes:

```bash
NTHREADS=2 ./large_window_register --sizes 1G,2047M,2048M,2049M,2560M
```

Useful environment:

- `MCCL_DEBUG=INFO MCCL_DEBUG_SUBSYS=INIT,NET` prints the IB registration size
  (`RMA/IB NEWPATH: regMrSym ... size=%zu`) and any proxy registration failure.
- A two-rank single-node run defaults to GDAKI GIN, which skips RMA proxy
  window registration. Set `MCCL_RMA_PLUGIN` to a non-empty value to force the
  RMA proxy path; `MCCL_RMA_PLUGIN=mccl-internal-ib` (a name that does not
  resolve) falls back to MCCL's in-tree `RMA_IB_PROXY` backend and keeps the
  test independent of any external RMA plugin.
- Pointing `MCCL_RMA_PLUGIN` at a real plugin path runs the same window sizes
  through that plugin instead.

The program exits non-zero if any allocation, registration, or tail write
fails, and prints one `RESULT size=... alloc=... register=... tail=...` line
per size.
