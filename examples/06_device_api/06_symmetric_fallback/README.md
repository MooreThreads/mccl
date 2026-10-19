<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Symmetric Kernel Fallback

This example guards the current MCCL 2.30.4 Device API fallback policy for
symmetric registered collectives. Host scheduling keeps symmetric GIN kernels
disabled by default, while registered buffers must still produce correct legacy
collective results.

Run:

```bash
make -C examples/06_device_api/06_symmetric_fallback test
```
