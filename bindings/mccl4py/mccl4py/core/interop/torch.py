#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""
PyTorch interoperability for MCCL4Py.

This module provides utilities for creating PyTorch tensors backed by MCCL-allocated
memory, enabling zero-copy integration between MCCL operations and PyTorch workflows.
"""

from __future__ import annotations

import numpy as np
from typing import Literal

from mccl4py.core.buffer import mem_alloc
from mccl4py.core.typing import (
    McclInvalid,
    McclDataType,
    FLOAT16,
    FLOAT32,
    FLOAT64,
    INT8,
    INT32,
    INT64,
    UINT8,
    BFLOAT16,
    FLOAT8E4M3,
    FLOAT8E5M2,
)

__all__ = ["empty", "resolve_tensor"]


try:
    import torch

    _torch_enabled = True
except ImportError:
    _torch_enabled = False


def _to_mccl_dtype(torch_dtype) -> McclDataType:
    """
    Converts PyTorch dtype to McclDataType.

    Args:
        - torch_dtype (torch.dtype): PyTorch data type.

    Returns:
        ``McclDataType``: Corresponding MCCL data type (global constant).

    Raises:
        - ``ModuleNotFoundError``: If PyTorch is not installed.
        - ``McclInvalid``: If torch_dtype has no MCCL equivalent.
    """
    if not _torch_enabled:
        raise ModuleNotFoundError("PyTorch is not installed")

    _torch_to_mccl = {
        # Float types (all MCCL-supported)
        torch.float16: FLOAT16,
        torch.half: FLOAT16,  # Alias
        torch.float32: FLOAT32,
        torch.float: FLOAT32,  # Alias
        torch.float64: FLOAT64,
        torch.double: FLOAT64,  # Alias
        torch.bfloat16: BFLOAT16,
        # Signed integer types
        torch.int8: INT8,
        torch.int32: INT32,
        torch.int64: INT64,
        torch.long: INT64,  # Alias
        # Unsigned types
        torch.uint8: UINT8,
        torch.bool: UINT8,  # Map bool to uint8 for convenience
    }

    # Add float8 types if available (PyTorch 2.1+)
    if hasattr(torch, "float8_e4m3fn"):
        _torch_to_mccl[torch.float8_e4m3fn] = FLOAT8E4M3
    if hasattr(torch, "float8_e5m2"):
        _torch_to_mccl[torch.float8_e5m2] = FLOAT8E5M2

    # Explicitly unsupported PyTorch dtypes (no MCCL equivalent)
    _unsupported_dtypes = set()

    # Integer types not in MCCL
    if hasattr(torch, "int16"):
        _unsupported_dtypes.add(torch.int16)
    if hasattr(torch, "short"):
        _unsupported_dtypes.add(torch.short)

    # Complex types (MCCL doesn't support)
    if hasattr(torch, "complex64"):
        _unsupported_dtypes.add(torch.complex64)
        _unsupported_dtypes.add(torch.cfloat)
    if hasattr(torch, "complex128"):
        _unsupported_dtypes.add(torch.complex128)
        _unsupported_dtypes.add(torch.cdouble)

    # Quantized types (MCCL doesn't support)
    for qtype in ["qint8", "quint8", "qint32", "quint4x2", "quint2x4"]:
        if hasattr(torch, qtype):
            _unsupported_dtypes.add(getattr(torch, qtype))

    # Check if dtype is explicitly unsupported
    if torch_dtype in _unsupported_dtypes:
        raise McclInvalid(
            f"Unsupported data type: torch dtype {torch_dtype} has no MCCL equivalent. "
            f"MCCL does not support complex, int16, or quantized types."
        )

    # Check if dtype is supported
    if torch_dtype in _torch_to_mccl:
        return _torch_to_mccl[torch_dtype]
    else:
        # Unknown dtype - list what we do support
        supported_list = [str(dt) for dt in sorted(_torch_to_mccl.keys(), key=str)]
        raise McclInvalid(
            f"Unknown torch dtype {torch_dtype}. "
            f"Supported types: {', '.join(supported_list[:12])}..."
        )


def _parse_device(device: torch.device | int | str | None) -> int:
    """
    Parses device specification into device index.

    Args:
        - device (torch.device | int | str, optional): Device specification.

    Returns:
        ``int``: MUSA device index.

    Raises:
        - ``ModuleNotFoundError``: If PyTorch is not installed.
        - ``McclInvalid``: If device is not a MUSA-compatible torch device.
    """
    if not _torch_enabled:
        raise ModuleNotFoundError("PyTorch is not installed")

    def current_device() -> int:
        if hasattr(torch, "musa"):
            return torch.musa.current_device()
        return torch.cuda.current_device()

    valid_device_types = {"musa"}
    if hasattr(torch, "cuda"):
        valid_device_types.add("cuda")

    if device is None:
        return current_device()
    elif isinstance(device, torch.device):
        if device.type not in valid_device_types:
            raise McclInvalid(f"MCCL tensors must be on a MUSA-compatible torch device, got {device}")
        return device.index if device.index is not None else current_device()
    elif isinstance(device, str):
        device_obj = torch.device(device)
        if device_obj.type not in valid_device_types:
            raise McclInvalid(f"MCCL tensors must be on a MUSA-compatible torch device, got {device}")
        return device_obj.index if device_obj.index is not None else current_device()
    else:
        # device is int, use it directly
        return device


def _allocate_mccl_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, device: int, morder: str
) -> torch.Tensor:
    """
    Allocates MCCL-backed tensor with specified parameters.

    Args:
        - shape (tuple[int, ...]): Shape of tensor.
        - dtype (torch.dtype): Data type.
        - device (int): MUSA device index.
        - morder (str): Memory order ("C" or "F").

    Returns:
        ``torch.Tensor``: Allocated tensor with MCCL-backed memory.

    Raises:
        - ``ModuleNotFoundError``: If PyTorch is not installed.
    """
    if not _torch_enabled:
        raise ModuleNotFoundError("PyTorch is not installed")

    # Get itemsize for the dtype
    itemsize = torch.tensor([], dtype=dtype).element_size()
    size_bytes = int(np.prod(shape) * itemsize)

    # Allocate buffer on the specified device
    buf = mem_alloc(size_bytes, device=device)

    # Create tensor via DLPack
    torch_tensor = torch.from_dlpack(buf)  # type: ignore[attr-defined]
    view = torch_tensor.view(dtype).view(shape)

    # Handle Fortran order if requested
    if morder == "F":
        # Compute Fortran-style (column-major) strides
        if len(shape) > 0:
            strides = [1]
            for dim in shape[:-1]:
                strides.append(strides[-1] * dim)
            view = view.as_strided(size=shape, stride=strides)

    return view


def empty(
    *size,
    dtype: torch.dtype | None = None,
    device: torch.device | int | str | None = None,
    morder: Literal["C", "F"] = "C",
) -> torch.Tensor:
    """
    Creates an uninitialized PyTorch tensor backed by MCCL-allocated memory.

    Returns a tensor filled with uninitialized data using MCCL's memory allocator.
    This provides a PyTorch-compatible interface while using MCCL's memory allocator
    for efficient GPU memory management in distributed scenarios.

    Args:
        - *size (int...): A sequence of integers defining the shape of the output tensor. Can be a variable number of arguments or a collection like a list or tuple.
        - dtype (torch.dtype, optional): The desired data type of returned tensor. If None, uses global default (see ``torch.set_default_dtype()``). Defaults to None.
        - device (torch.device | int | str, optional): The device of the constructed tensor. If None, uses the current torch device. Defaults to None.
        - morder (Literal["C", "F"], optional): Memory layout - "C" for row-major (C-style), "F" for column-major (Fortran-style). Defaults to "C".

    Returns:
        ``torch.Tensor``: An uninitialized PyTorch tensor backed by MCCL-allocated memory.

    Raises:
        - ``McclInvalid``: If morder is invalid (must be "C" or "F"), or device is not a MUSA-compatible torch device.
        - ``ModuleNotFoundError``: If PyTorch is not installed.

    Notes:
        - Unlike ``torch.empty()``, this allocates memory using MCCL's memory allocator.
        - For zero-copy optimization, register using ``Communicator.register_buffer()`` or ``Communicator.register_window()``.
        - Memory is automatically freed when the tensor is garbage collected. No explicit free call is required.
    """
    if not _torch_enabled:
        raise ModuleNotFoundError("PyTorch is not installed")

    # Validate morder parameter
    if morder not in ("C", "F"):
        raise McclInvalid(f"Invalid memory order: must be 'C' or 'F', got '{morder}'")

    # Parse size arguments (can be *args or a single tuple/list)
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        shape = tuple(size[0])
    else:
        shape = size

    # Handle dtype - use PyTorch's default if not specified
    if dtype is None:
        dtype = torch.get_default_dtype()

    # Parse device specification
    device_idx = _parse_device(device)

    # Allocate MCCL-backed tensor
    view = _allocate_mccl_tensor(shape, dtype, device_idx, morder)

    return view


def resolve_tensor(tensor: torch.Tensor) -> tuple[int, int, McclDataType, int]:
    """
    Resolves a PyTorch tensor to a tuple of (ptr, count, dtype, device_id).

    Args:
        - tensor (torch.Tensor): PyTorch tensor to resolve.

    Returns:
        ``tuple[int, int, McclDataType, int]``: Tuple of (ptr, count, dtype, device_id).
    """
    if not _torch_enabled:
        raise ModuleNotFoundError("PyTorch is not installed")

    if not isinstance(tensor, torch.Tensor):
        raise McclInvalid(f"tensor must be a PyTorch tensor, got {type(tensor).__name__}")

    return (tensor.data_ptr(), tensor.numel(), _to_mccl_dtype(tensor.dtype), tensor.device.index)
