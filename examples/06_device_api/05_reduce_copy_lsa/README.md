<!--
  Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Device API reduce_copy LSA

This example guards the NCCL 2.30.4-style `reduce_copy` Device API surface in
MCCL. It runs one custom device kernel per rank and validates:

- `mcclLsaReduceSum`
- `mcclLsaCopy`
- `mcclLsaReduceSumCopy`
- `mcclLocalReduceSum`
- `mcclLocalCopy`
- `mcclLocalReduceSumCopy`
- S5000 multimem native reduce-copy unsupported reporting

Run:

```bash
make -C examples/06_device_api/05_reduce_copy_lsa test
```
