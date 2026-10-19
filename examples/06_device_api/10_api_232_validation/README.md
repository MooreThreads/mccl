# NCCL 2.32.3 Device API validation

Baseline: NCCL tag `v2.32.3-1`, commit
`12df1a11afad322be5a204a2db890161cbf8131d`.
Legacy MCCL compatibility uses the installed headers from develop `2bcab267`.

The suite validates public host layouts, AOT/runtime-sized DevComm, old compiled
device code, GIN C++/C v2/v3, CoopAny, LSA/LLA2A, all-context/hybrid barriers,
missing-peer timeout/abort, MTRTC JIT, and an independent LLVM bitcode consumer.

Build the library first. Run from this directory (Open MPI and MUSA are required):

```sh
make MCCL_HOME=/path/to/mccl/build all host_validation jit_validation
./host_validation
python3 check_layout.py --nccl /path/to/nccl-2.32.3 --mccl-include /path/to/mccl/build/include
MUSA_VISIBLE_DEVICES=0,1 timeout 120s mpirun -np 2 ./api_232_validation
MUSA_VISIBLE_DEVICES=0,1 timeout 120s mpirun -np 2 ./api_232_validation gin
MUSA_VISIBLE_DEVICES=0,1 MCCL_GIN_TYPE=2 timeout 120s mpirun -np 2 ./api_232_validation gin
MUSA_VISIBLE_DEVICES=0,1 timeout 180s mpirun -np 2 ./jit_validation /path/to/mccl/build/include
```

`gin` defaults to the selected GIN backend; `MCCL_GIN_TYPE=2` selects Proxy.
`gin-rail` selects RAIL connectivity; use two hosts with two ranks per host.
The default mode tests LSA/LLA2A. Rank-to-device mapping uses the node-local MPI
rank, so the same executables can run on two hosts. Select at least two ranks
per host for the LSA missing-peer case. Timeout values are GPU clock cycles.

Build the old application with a frozen include tree, then run it with the new library:

```sh
make MCCL_HOME=/path/to/mccl/build LEGACY_INCLUDE=/path/to/frozen/include legacy_validation
MUSA_VISIBLE_DEVICES=0,1 timeout 120s mpirun -np 2 ./legacy_validation
MUSA_VISIBLE_DEVICES=0,1 timeout 120s mpirun -np 2 ./legacy_validation gin
MUSA_VISIBLE_DEVICES=0,1 MCCL_DEV_API_JIT=1 timeout 120s mpirun -np 2 ./legacy_validation
MUSA_VISIBLE_DEVICES=0,1 MCCL_DEV_API_JIT=1 timeout 120s mpirun -np 2 ./legacy_validation gin
```

Old headers do not carry `useRuntimeVersion`, so the global JIT hint must not
change their output layout. The legacy test checks actual field offsets as
well as canaries, since an incorrect layout can fit inside an older buffer.

The IR test compiles only declarations in the application, links the exported
bitcode library, lowers the result with the matching MUSA LLVM tools, then loads
and runs that module. Its kernel calls GIN v2, CoopAny and barrier wrappers.

```sh
make -C ../../../bindings/ir BUILDDIR=/path/to/mccl/build ARCH=mp_31
make MCCL_HOME=/path/to/mccl/build ARCH=mp_31 ir-test-build
MUSA_VISIBLE_DEVICES=0,1 timeout 120s mpirun -np 2 ./ir_validation ./ir_module.out
```

IR artifacts are architecture-specific (`libmccl_device_mp_31.bc`, etc.). Use
the same MUSA LLVM version for producer and consumer. The wrapper covers GIN,
CoopAny, pointers/team helpers, barrier sessions and the full typed ReduceCopy
family. The IR runtime test checks all 12 scalar types on the non-multimem paths;
native multimem still requires the platform capability to be implemented.
Eight CFT team/LE helpers belong to the separate CFT implementation and are
reported as deferred by the export checker (`--require-cft` makes them required).

```sh
/usr/local/musa/bin/llvm-nm --defined-only --format=posix /path/to/mccl/build/lib/libmccl_device_mp_31.bc > ir-symbols.txt
python3 check_ir_symbols.py --nccl /path/to/nccl-2.32.3 --symbols ir-symbols.txt
```

For a two-host FULL/RAIL run (the same build must be installed at the same path
on both hosts), select the management network used by MPI and MCCL bootstrap:

```sh
export MUSA_VISIBLE_DEVICES=0,1 MCCL_SOCKET_IFNAME=bond0
export LD_LIBRARY_PATH=/path/to/mccl/build/lib:/usr/local/musa/lib
for mode in gin gin-rail; do
  timeout -k 15 180 mpirun --mca pml ob1 --mca btl self,vader,tcp \
    --mca btl_tcp_if_include bond0 --mca oob_tcp_if_include bond0 \
    --host HOST_A:2,HOST_B:2 --map-by ppr:2:node -np 4 --bind-to none \
    -x MUSA_VISIBLE_DEVICES -x MCCL_SOCKET_IFNAME -x LD_LIBRARY_PATH \
    /path/to/mccl/examples/06_device_api/10_api_232_validation/api_232_validation "$mode"
done
```

The public `get` operation follows NCCL 2.32: **remote source first, local
destination second**. Existing MCCL source callers must update argument order
when recompiling. Already compiled legacy kernels keep their original behavior.
New host code includes `mccl_device/host.h` (or `mccl_device.h`).

CommProperties retains the NCCL 152-byte prefix and adds a 32-byte MCCL
capability tail. The runtime also accepts the older 56/88-byte MCCL property
layouts and 92/96/104-byte requirement layouts, converting them to their
matching legacy device layout.

DevComm has the NCCL 248-byte prefix and an 8-byte MCCL pool-offset extension on
64-bit hosts. Allocate `devCommRuntimeVersionSize` for runtime/JIT use. Capability
queries report CFT and native multimem unavailable; optimization flags currently
retain the existing checked, immediate submission path.
