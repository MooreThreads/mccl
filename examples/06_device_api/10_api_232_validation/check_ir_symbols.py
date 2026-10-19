#
# Copyright (c) 2026 Moore Threads Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
#!/usr/bin/env python3
"""Check C-linkage device exports against NCCL v2.32.3-1 declarations."""
import argparse
from pathlib import Path
import re
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--nccl', type=Path, required=True)
p.add_argument('--symbols', type=Path, required=True, help='llvm-nm --defined-only --format=posix output')
p.add_argument('--require-cft', action='store_true', help='Also require the separately planned CFT helpers')
a = p.parse_args()
version = subprocess.check_output(['git', '-C', str(a.nccl), 'rev-parse', 'HEAD'], text=True).strip()
if version != '12df1a11afad322be5a204a2db890161cbf8131d':
    raise SystemExit('Expected NCCL v2.32.3-1')
expected = set()
for path in ['bindings/ir/nccl_device_wrapper.h', 'src/include/nccl_device/core.h',
             'src/include/nccl_device/comm.h', 'src/include/nccl_device/gin.h']:
    source = (a.nccl / path).read_text()
    source = re.sub(r'/\*.*?\*/|//[^\n]*', '', source, flags=re.S)
    names = re.findall(r'NCCL_IR_EXTERN_C\s+[^;{}]*?\b(nccl\w+)\s*\(', source)
    expected.update(name.replace('nccl', 'mccl', 1) for name in names)
actual = {line.split()[0] for line in a.symbols.read_text().splitlines() if line.strip()}
cft = {
    'mcclGetCftLeInfo', 'mcclGetMultimemLeInfo', 'mcclGetPeerLeInfo',
    'mcclGetResourceBufferCftLeInfo', 'mcclGetResourceBufferMultimemLeInfo',
    'mcclGetResourceBufferPeerLeInfo', 'mcclTeamCft', 'mcclTeamCftMultimem',
}
required = expected if a.require_cft else expected - cft
missing = sorted(required - actual)
if missing:
    raise SystemExit('Missing exports: ' + ', '.join(missing))
print(f'PASS {len(required)} NCCL 2.32.3 C/IR exports, including typed ReduceCopy')
if not a.require_cft:
    print('Deferred CFT helpers: ' + ', '.join(sorted(cft - actual)))
