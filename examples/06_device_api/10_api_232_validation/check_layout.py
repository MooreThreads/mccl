#
# Copyright (c) 2026 Moore Threads Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
#!/usr/bin/env python3
"""Compare public device layouts with an actual NCCL v2.32.3-1 checkout.

Only platform/type names are mapped. sizeof, alignof and every field offset
are checked by the C++ compiler. MCCL's pool-offset and capability tails are explicit.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

p = argparse.ArgumentParser()
p.add_argument('--nccl', type=Path, required=True)
p.add_argument('--mccl-include', type=Path, required=True)
p.add_argument('--musa', type=Path, default=Path('/usr/local/musa'))
p.add_argument('--cxx', default='g++')
p.add_argument('--emit-cpp', type=Path, help='emit assertions for compilation on another host')
a = p.parse_args()
baseline = subprocess.check_output(['git', '-C', str(a.nccl), 'rev-parse', 'HEAD'], text=True).strip()
if baseline != '12df1a11afad322be5a204a2db890161cbf8131d':
    raise SystemExit('Expected NCCL v2.32.3-1 (12df1a11), got ' + baseline)

specs = [
    ('impl/core__types.h', 'ResourceWindow_vidmem'),
    ('impl/lsa_barrier__types.h', 'LsaBarrierHandle'),
    ('impl/gin_barrier__types.h', 'GinBarrierHandle'),
    ('impl/ll_a2a__types.h', 'LLA2AHandle'),
    ('host.h', 'DevResourceRequirements'),
    ('host.h', 'TeamRequirements'),
    ('host.h', 'DevCommRequirements'),
    ('host.h', 'CommProperties'),
    ('impl/comm__types.h', 'DevComm'),
]
code = '#include <mccl_device/host.h>\n#include <cstddef>\n#include <cstdio>\n'
checks = ''
field_count = 0
for file, name in specs:
    text = (a.nccl / 'src/include/nccl_device' / file).read_text()
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', text, flags=re.S)
    body = re.search(r'\bstruct nccl' + name + r'\s*\{([^}]+)\}', text).group(1)
    body = body.replace('nccl', 'mccl').replace('NCCL', 'MCCL').replace('cudaDev', 'musaDev')
    code += 'struct reference' + name + ' {' + body + '};\n'
    for declaration in body.split(';'):
        if not declaration.strip():
            continue
        for part in declaration.split(','):
            field = re.search(r'(\w+)\s*(?:\[[^]]+\])?\s*$', part).group(1)
            checks += f'static_assert(offsetof(mccl{name}, {field}) == offsetof(reference{name}, {field}), "{name}.{field}");\n'
            field_count += 1
    checks += f'static_assert(alignof(mccl{name}) == alignof(reference{name}), "{name} alignment");\n'
    if name == 'DevComm':
        checks += 'static_assert(offsetof(mcclDevComm, ginSignalBase) == sizeof(referenceDevComm), "MCCL pool offset tail");\n'
        checks += 'static_assert(sizeof(mcclDevComm) == sizeof(referenceDevComm) + 8, "MCCL pool tail size");\n'
    elif name == 'CommProperties':
        checks += 'static_assert(offsetof(mcclCommProperties, ginSupportsStrongSignals) == sizeof(referenceCommProperties), "MCCL capability tail");\n'
        checks += 'static_assert(sizeof(mcclCommProperties) == sizeof(referenceCommProperties) + 32, "MCCL capability tail size");\n'
    else:
        checks += f'static_assert(sizeof(mccl{name}) == sizeof(reference{name}), "{name} size");\n'
code += checks + f'int main() {{ printf("PASS NCCL 2.32.3: {len(specs)} layouts, {field_count} field offsets; DevComm %zu-byte prefix + 8-byte MCCL tail\\n", sizeof(referenceDevComm)); }}\n'
if a.emit_cpp:
    a.emit_cpp.write_text(code)
    raise SystemExit(0)
with tempfile.TemporaryDirectory() as temp:
    source, output = Path(temp) / 'layout.cc', Path(temp) / 'layout'
    source.write_text(code)
    subprocess.run([a.cxx, '-std=c++17', '-I' + str(a.mccl_include.resolve()),
                    '-I' + str(a.musa / 'include'), str(source), '-o', str(output)], check=True)
    subprocess.run([str(output)], check=True)
