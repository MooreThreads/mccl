#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""
Type definitions, protocols, and type aliases for MCCL4Py.

This module defines all type specifications used throughout MCCL4Py including
data types, reduction operators, buffer specifications, and protocol classes
for DLPack and device array interface compatibility. It provides type-safe
interfaces for MCCL operations with comprehensive type hints.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable, TypeAlias

import numpy as _np
from mccl4py.core.musa import Buffer, Device, Stream, IsStreamT


from mccl4py.bindings import (
    DataType,
    RedOp,
    GinType as McclGinType,
    GinConnectionType as McclGinConnectionType,
    CommMemStat as McclCommMemStat,
)

__all__ = [
    "McclDataType",
    "McclRedOp",
    "McclGinType",
    "McclGinConnectionType",
    "McclCommMemStat",
    "McclBufferSpec",
    "McclScalarSpec",
    "McclDeviceSpec",
    "McclStreamSpec",
    "McclInvalid",
    # Data type constants
    "INT8",
    "CHAR",
    "UINT8",
    "INT32",
    "INT",
    "UINT32",
    "INT64",
    "UINT64",
    "FLOAT16",
    "HALF",
    "FLOAT32",
    "FLOAT",
    "FLOAT64",
    "DOUBLE",
    "BFLOAT16",
    "FLOAT8E4M3",
    "FLOAT8E5M2",
    # Reduction op constants
    "SUM",
    "PROD",
    "MAX",
    "MIN",
    "AVG",
]

_PyCapsule: TypeAlias = object
_DeviceType: TypeAlias = int
_DeviceID: TypeAlias = int


class McclInvalid(Exception):
    def __init__(self, msg):
        self.msg = msg
        super().__init__(msg)

    def __reduce__(self):
        return (type(self), (self.msg,))

    def __repr__(self):
        return f"<McclInvalid: {self.msg}>"


class McclDataType:
    def __init__(self, datatype: int | _np.dtype):
        if isinstance(datatype, _np.dtype):
            # First try name-based mapping for ml-dtypes (has higher priority)
            _name_mapping = {
                "bfloat16": DataType.Bfloat16,
                "float8_e4m3fn": DataType.Float8e4m3,
                "float8_e5m2": DataType.Float8e5m2,
            }
            if datatype.name in _name_mapping:
                self._datatype = _name_mapping[datatype.name]
            else:
                # Fall back to kind+size mapping for standard NumPy types
                _mapping = {
                    ("f", 2): DataType.Float16,
                    ("f", 4): DataType.Float32,
                    ("f", 8): DataType.Float64,
                    ("i", 1): DataType.Int8,
                    ("i", 4): DataType.Int32,
                    ("i", 8): DataType.Int64,
                    ("u", 1): DataType.Uint8,
                    ("u", 4): DataType.Uint32,
                    ("u", 8): DataType.Uint64,
                }
                kind_size = (datatype.kind, datatype.itemsize)
                if kind_size in _mapping:
                    self._datatype = _mapping[kind_size]
                else:
                    raise McclInvalid(
                        f"Unsupported data type: numpy dtype {datatype} (kind={datatype.kind}, "
                        f"itemsize={datatype.itemsize}, name={datatype.name}) has no MCCL equivalent"
                    )
        else:
            try:
                self._datatype = DataType(int(datatype))
            except Exception:
                raise McclInvalid(
                    f"Unsupported data type: MCCL datatype value {datatype} is invalid"
                )

    def __int__(self) -> int:
        return int(self._datatype)

    def __str__(self) -> str:
        return self._datatype.name

    def __repr__(self) -> str:
        return f"McclDataType({self._datatype.name})"

    def __eq__(self, other: object) -> bool:
        """
        Compares two McclDataType instances for equality.

        Returns:
            ``bool``: True if data types are equal.
        """
        if not isinstance(other, McclDataType):
            return NotImplemented
        return self._datatype == other._datatype

    def __hash__(self) -> int:
        """
        Makes McclDataType hashable.

        Returns:
            ``int``: Hash value.
        """
        return hash(self._datatype)

    @property
    def value(self) -> int:
        """
        Integer value of the MCCL data type.

        Returns:
            ``int``: Data type value.
        """
        return int(self._datatype)

    @property
    def name(self) -> str:
        """
        Name of the MCCL data type.

        Returns:
            ``str``: Data type name (e.g., "Float32", "Int64").
        """
        return self._datatype.name

    @property
    def itemsize(self) -> int:
        """
        Size in bytes of this data type.

        Returns:
            ``int``: Byte size (1, 2, 4, or 8).

        Raises:
            - ``McclInvalid``: If data type is unsupported.
        """
        if self._datatype in [
            DataType.Int8,
            DataType.Char,
            DataType.Uint8,
            DataType.Float8e4m3,
            DataType.Float8e5m2,
        ]:
            return 1
        elif self._datatype in [DataType.Float16, DataType.Half, DataType.Bfloat16]:
            return 2
        elif self._datatype in [
            DataType.Int32,
            DataType.Int,
            DataType.Uint32,
            DataType.Float32,
            DataType.Float,
        ]:
            return 4
        elif self._datatype in [DataType.Int64, DataType.Uint64, DataType.Float64, DataType.Double]:
            return 8
        else:
            raise McclInvalid(
                f"Unsupported data type: MCCL datatype {self._datatype} has no byte size mapping"
            )

    @property
    def numpy_dtype(self) -> _np.dtype:
        """
        NumPy dtype corresponding to this MCCL data type.

        Returns:
            ``np.dtype``: Equivalent NumPy data type.

        Raises:
            - ``McclInvalid``: If data type is unsupported.
        """
        # Mapping from MCCL DataType to numpy dtype string
        _dtype_to_numpy = {
            DataType.Int8: "int8",
            DataType.Char: "int8",
            DataType.Uint8: "uint8",
            DataType.Int32: "int32",
            DataType.Int: "int32",
            DataType.Uint32: "uint32",
            DataType.Int64: "int64",
            DataType.Uint64: "uint64",
            DataType.Float16: "float16",
            DataType.Half: "float16",
            DataType.Float32: "float32",
            DataType.Float: "float32",
            DataType.Float64: "float64",
            DataType.Double: "float64",
            # ml-dtypes
            DataType.Bfloat16: "bfloat16",
            DataType.Float8e4m3: "float8_e4m3fn",
            DataType.Float8e5m2: "float8_e5m2",
        }

        if self._datatype not in _dtype_to_numpy:
            raise McclInvalid(
                f"Unsupported data type: MCCL datatype {self._datatype} has no numpy dtype mapping"
            )

        dtype_str = _dtype_to_numpy[self._datatype]

        # For ml-dtypes, provide helpful error if package is missing (optional dependency)
        if dtype_str in ("bfloat16", "float8_e4m3fn", "float8_e5m2"):
            try:
                return _np.dtype(dtype_str)
            except TypeError as e:
                raise McclInvalid(
                    f"Cannot create numpy dtype '{dtype_str}': ml-dtypes package is not installed. "
                    f"ml-dtypes is required for bfloat16 and float8 support. "
                    f"Install with: pip install ml-dtypes"
                ) from e
        else:
            return _np.dtype(dtype_str)


INT8 = McclDataType(DataType.Int8)
CHAR = McclDataType(DataType.Char)
UINT8 = McclDataType(DataType.Uint8)
INT32 = McclDataType(DataType.Int32)
INT = McclDataType(DataType.Int)
UINT32 = McclDataType(DataType.Uint32)
INT64 = McclDataType(DataType.Int64)
UINT64 = McclDataType(DataType.Uint64)
FLOAT16 = McclDataType(DataType.Float16)
HALF = McclDataType(DataType.Half)
FLOAT32 = McclDataType(DataType.Float32)
FLOAT = McclDataType(DataType.Float)
FLOAT64 = McclDataType(DataType.Float64)
DOUBLE = McclDataType(DataType.Double)
BFLOAT16 = McclDataType(DataType.Bfloat16)
FLOAT8E4M3 = McclDataType(DataType.Float8e4m3)
FLOAT8E5M2 = McclDataType(DataType.Float8e5m2)


class McclRedOp:
    """
    MCCL reduction operator wrapper with validation.

    Wraps MCCL reduction operator values and validates them against
    the built-in operators (Sum, Prod, Max, Min, Avg).
    """

    def __init__(self, value: int):
        """
        Initializes McclRedOp with validation.

        Args:
            - value (int): Integer value of the reduction operator.

        Raises:
            - ``McclInvalid``: If the reduction operator value is invalid.
        """
        # Validate that the value corresponds to a valid reduction operator
        try:
            self._redop_value = RedOp(value)
        except Exception:
            raise McclInvalid(
                f"Invalid reduction operator: value {value} is not a valid MCCL reduction operator"
            )

    def __int__(self) -> int:
        return int(self._redop_value)

    def __str__(self) -> str:
        return self._redop_value.name

    def __repr__(self) -> str:
        return f"<McclRedOp: {self._redop_value.name}>"

    @property
    def value(self) -> int:
        """
        Integer value of the reduction operator.

        Returns:
            ``int``: Operator value.
        """
        return int(self._redop_value)

    @property
    def name(self) -> str:
        """
        Gets the name of the reduction operator.

        Returns:
            ``str``: Operator name (e.g., "Sum", "Max").
        """
        return self._redop_value.name


SUM = McclRedOp(RedOp.Sum)
PROD = McclRedOp(RedOp.Prod)
MAX = McclRedOp(RedOp.Max)
MIN = McclRedOp(RedOp.Min)
AVG = McclRedOp(RedOp.Avg)


class SupportsDLPack(Protocol):
    def __dlpack__(self, /, *, stream: Any | None = None) -> _PyCapsule: ...
    def __dlpack_device__(self) -> tuple[_DeviceType, _DeviceID]: ...


class SupportsCAI(Protocol):
    @property
    def __cuda_array_interface__(self) -> dict[str, Any]: ...


McclSupportedBuffer: TypeAlias = Buffer | SupportsDLPack | SupportsCAI

McclBufferSpec: TypeAlias = McclSupportedBuffer

McclScalarSpec: TypeAlias = (
    int
    | float
    | _np.ndarray  # NumPy array for host scalars
    | McclSupportedBuffer  # Device buffer (Buffer, DLPack, or device array interface)
)

McclDeviceSpec: TypeAlias = Device | int
McclStreamSpec: TypeAlias = Stream | IsStreamT | int
