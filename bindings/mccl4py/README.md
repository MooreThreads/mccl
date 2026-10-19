# mccl4py: Python Bindings for MCCL

`mccl4py` provides Python bindings for Moore Threads Collective Communications
Library (MCCL), including low-level Cython bindings and a Pythonic API for MCCL
collective and point-to-point communication on MUSA devices.

The package uses the MUSA runtime (`libmusart`) for device, stream, and
MCCL-backed buffer helpers.

## Requirements

### System Dependencies

- MUSA toolkit with headers and `libmusart`
- MCCL build or installation with headers and `libmccl.so`
- Python 3.10 or later
- C++ compiler compatible with the Python extension ABI

Set the runtime paths before building or running:

```bash
export MUSA_HOME=/usr/local/musa
export MUSA_PATH=$MUSA_HOME
export MCCL_HOME=/path/to/mccl/build
export PATH=$MUSA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$MCCL_HOME/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:$LD_LIBRARY_PATH
```

### Python Dependencies

Runtime:

```text
numpy
packaging
```

Build:

```text
Cython>=3.1
setuptools
wheel, if packaging wheels
```

Optional and not covered by the current MUSA validation:

```text
torch
mpi4py
```

The current basic examples avoid `torch` and `mpi4py`; they validate MCCL4Py
directly through MUSA runtime APIs and MCCL-allocated buffers.

## Verified Environment

The current port was verified with:

| Component | Version / Path |
| --- | --- |
| Host | Linux x86_64, 8 MT GPUs |
| MUSA | `/usr/local/musa -> musa-5.1.0` |
| `mcc` | `mcc version 5.1.0` |
| MCCL | `libmccl.so.2.28.9`, reported by mccl4py as `MCCL version: 22809` |
| Python | `Python 3.10.12` |
| Cython | `3.2.5` |
| NumPy | `2.2.1` |
| packaging | `26.2` |
| Devices | `/dev/mtgpu.0` through `/dev/mtgpu.7` |

The validation host has the required Python build dependencies available in
the default `sudo su -` Python environment.

## Build

From this directory:

```bash
cd <path-to-mccl>/bindings/mccl4py

export MUSA_HOME=/usr/local/musa
export MUSA_PATH=$MUSA_HOME
export MCCL_HOME=<path-to-mccl>/build
export PATH=$MUSA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$MCCL_HOME/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:$LD_LIBRARY_PATH

python3 setup.py build_ext --inplace
```

`build_ext` compiles the Cython extensions. `--inplace` copies the generated
extension modules back into the source package so examples can run with
`PYTHONPATH=.` without installing a wheel.

For packaging, build a wheel instead:

```bash
python3 setup.py bdist_wheel
```

The wheel contains the `mccl4py` Python package and its compiled extension
modules. It still expects compatible MUSA and MCCL runtime libraries to be
available on the target system.

To validate the packaged form directly:

```bash
python3 setup.py bdist_wheel
python3 -m pip install --force-reinstall --no-deps dist/mccl4py-*.whl
python3 -c "import mccl4py; import mccl4py.bindings.cymccl"
```

## Validation

Use the same environment variables as the build step.

Smoke test:

```bash
PYTHONPATH=.:$PYTHONPATH python3 examples/00_smoke/version.py
```

Expected output:

```text
MCCL version: 22809
```

AllReduce example:

```bash
PYTHONPATH=.:$PYTHONPATH python3 examples/01_basic/01_allreduce.py
```

Verified output:

```text
Running AllReduce with 8 local MUSA rank(s)...
Rank 0: AllReduce result = 28 (expected 28)
Rank 1: AllReduce result = 28 (expected 28)
Rank 2: AllReduce result = 28 (expected 28)
Rank 3: AllReduce result = 28 (expected 28)
Rank 4: AllReduce result = 28 (expected 28)
Rank 5: AllReduce result = 28 (expected 28)
Rank 6: AllReduce result = 28 (expected 28)
Rank 7: AllReduce result = 28 (expected 28)
SUCCESS!
```

Send/Recv example:

```bash
PYTHONPATH=.:$PYTHONPATH python3 examples/01_basic/02_send_recv.py
```

Verified output:

```text
Running Send/Recv between 2 local MUSA ranks...
Rank 0: Received 101 (expected 101)
Rank 1: Received 100 (expected 100)
SUCCESS!
```

## Current Scope

Validated:

- MCCL dynamic loading through `libmccl.so`
- MUSA runtime loading through `libmusart`
- `Communicator.init_all()`
- MCCL memory allocation/free
- AllReduce on 8 local MUSA devices
- Send/Recv between 2 local MUSA devices

Not yet validated:

- `Communicator.init()` multi-process initialization
- MPI-based examples
- Torch tensor interop on MUSA
- CuPy interop
- RMA/window, signal, custom reduction op, and device communicator APIs

## Cython Usage

The Cython bindings expose MCCL APIs to Python and allow Cython callers to use
the low-level MCCL wrapper directly:

```python
from mccl4py.bindings cimport cymccl
```

The `cymccl.pxd` file is included in the package distribution for direct Cython
integration.

## References

- [MCCL Repository](https://github.com/MooreThreads/mccl)
