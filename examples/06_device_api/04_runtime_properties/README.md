<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Device API Runtime Properties

This example guards the host-visible Device API runtime surface:

- `MCCL_HOSTLIB_ONLY` include of `mccl_device.h`
- `mcclCommQueryProperties`
- `mcclDevCommCreate` / `mcclDevCommDestroy`
- symmetric window pointer query APIs
- explicit S5000 multimem unsupported reporting

Run:

```bash
make -C examples/06_device_api/04_runtime_properties test
```
