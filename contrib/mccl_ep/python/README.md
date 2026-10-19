# MCCL EP Low-Level Python Bindings

Low-level Python (ctypes) bindings for the MCCL EP C API.

**Package:** Install as `mccl_ep` (pip). Use in Python as `import mccl_ep`.

## Features

- **Pure Python**: No compilation required, uses ctypes for direct C API bindings
- **Low-level access**: Direct wrapper around MCCL EP C API

## Prerequisites

Build MCCL and the mccl_ep library first so that `$MCCL_HOME/lib` contains `libmccl_ep.so` and `libmccl.so`:

```bash
cd /path/to/mccl
make src.build

# Default MCCL output directory is ./build.
# Optional: build into a custom directory instead of ./build
# make src.build BUILDDIR=$PWD/build_rel

# If MCCL was built into ./build (default):
make -C contrib/mccl_ep

# If MCCL was built into a custom directory, pass BUILDDIR as an absolute path.
# Example:
# make -C contrib/mccl_ep BUILDDIR=$PWD/build_rel
```

For custom MCCL build directories, use an absolute `BUILDDIR` path when invoking `make -C contrib/mccl_ep` (for example, `$PWD/build_rel`).

## Installation

```bash
pip install -e /path/to/mccl/mccl_ep/python
# or, for a non-editable install:
# pip install /path/to/mccl/mccl_ep/python
```

## Environment Setup

```bash
# Point to the MCCL build directory (contains lib/libmccl_ep.so and lib/libmccl.so)
export MCCL_HOME=/path/to/mccl/build
export LD_LIBRARY_PATH=$MCCL_HOME/lib:$LD_LIBRARY_PATH

# Optional: Force PyTorch to use this MCCL build (set BEFORE importing torch).
export LD_PRELOAD=$MCCL_HOME/lib/libmccl.so.2${LD_PRELOAD:+:$LD_PRELOAD}
```

## Quick Start

This package provides low-level ctypes bindings to the MCCL EP C API.

```python
from mccl_ep import (
    MCCLLibrary,
    mcclEpAlgorithm_t,
    HAVE_MCCL_EP,
    MCCL_EP_ALGO_HIGH_THROUGHPUT
)

# Check if MCCL EP is available
if HAVE_MCCL_EP:
    mccl_lib = MCCLLibrary()
    # Use mccl_lib.mcclEpDispatch, mcclEpCombine, etc.
    # See mccl_wrapper.py for full C API bindings
```

## API Reference

This package provides low-level ctypes bindings to the MCCL EP C library.
See `mccl_ep/mccl_wrapper.py` for the complete C API interface.

### Constants

- `HAVE_MCCL_EP` - `True` if MCCL EP library is available
- `MCCL_EP_ALGO_LOW_LATENCY` (0) - Low-latency algorithm
- `MCCL_EP_ALGO_HIGH_THROUGHPUT` (1) - High-throughput algorithm

## Usage

This is a low-level bindings package. It provides direct ctypes access to the MCCL EP C API functions such as:

- `mcclEpDispatch` - Dispatch tokens to experts
- `mcclEpCombine` - Combine expert outputs
- `mcclEpHandleCreate` / `mcclEpHandleDestroy` - Handle management
- `mcclEpSetTensor` - Configure input/output tensors

For API documentation, see the docstrings in `mccl_ep/mccl_wrapper.py`.

## License

The MCCL EP Python source files are distributed under Apache-2.0. Related
third-party notices, including DeepEP MIT and MTTX (derived from NVIDIA NVTX)
Apache-2.0 WITH LLVM-exception text, are listed separately in
`ThirdPartyNotices.txt`
and do not relicense the Python source files.

Redistribute `LICENSE.txt` and `ThirdPartyNotices.txt` together; the original
copyright, attribution, license, and disclaimer notices must be retained.
