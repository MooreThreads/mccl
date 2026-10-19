#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""
Utility functions and classes for MCCL operations.

This module provides version information, unique identifiers for communicator
initialization, and error string utilities for MCCL operations.
"""

from __future__ import annotations

import numpy as _np
from packaging.version import Version as _Version

from mccl4py._version import __version__
from mccl4py import bindings as _mccl_bindings

__all__ = ["Version", "get_version", "UniqueId", "get_unique_id", "get_error_string"]


_version_cache = None


class Version:
    """
    Version information for MCCL4Py and MCCL library.

    Attributes:
        mccl_version (Version): MCCL library version.
        mccl4py_version (Version): MCCL4Py package version.
    """

    def __init__(self, mccl_version: int) -> None:
        """
        Initializes Version object from MCCL version integer.

        Args:
            - mccl_version (int): MCCL version as an integer.
        """
        v = mccl_version
        if v >= 10000:
            major = v // 10000
            minor = (v % 10000) // 100
            patch = v % 100
        else:
            major = v // 1000
            minor = (v % 1000) // 100
            patch = v % 100

        self.mccl_version = _Version(f"{major}.{minor}.{patch}")
        self.mccl4py_version = _Version(__version__)

    def __repr__(self) -> str:
        return f"""
Versions:
    MCCL4Py version: {self.mccl4py_version}
    MCCL Library version: {self.mccl_version}
"""


def get_version() -> Version:
    """
    Gets the version information for MCCL and MCCL4Py.

    Returns:
        ``Version``: Version object containing MCCL and MCCL4Py version information.
    """
    global _version_cache
    if _version_cache is None:
        _version_cache = Version(int(_mccl_bindings.get_version()))
    return _version_cache


class UniqueId:
    """
    MCCL unique identifier for communicator initialization.

    A UniqueId is used to coordinate communicator initialization across multiple ranks.
    All ranks must use the same UniqueId to form a communicator.

    Attributes:
        ptr (int): Pointer to the internal MCCL unique ID structure.
        as_ndarray (np.ndarray): NumPy array representation of the unique ID.
        as_bytes (bytes): Bytes representation of the unique ID.
    """

    def __init__(self) -> None:
        """
        Initializes an empty UniqueId.

        Notes:
            Use ``get_unique_id()`` to generate a valid unique ID for communicator initialization.
        """
        self._internal: _mccl_bindings.UniqueId = _mccl_bindings.UniqueId()

    def __repr__(self) -> str:
        """
        Returns truncated bytes representation of UniqueId.

        Returns:
            ``str``: Hex representation showing first and last 8 bytes.
        """
        # Show first 8 and last 8 bytes in hex
        bytes_data = self.as_bytes
        if len(bytes_data) <= 32:
            hex_str = bytes_data.hex()
        else:
            hex_str = bytes_data[:8].hex() + "..." + bytes_data[-8:].hex()
        return f"<UniqueId: {hex_str}>"

    def __bytes__(self) -> bytes:
        return bytes(self._internal)

    @staticmethod
    def from_bytes(b: bytes | bytearray | memoryview) -> UniqueId:
        """
        Creates a UniqueId from bytes.

        Args:
            - b (bytes | bytearray | memoryview): Bytes representation of a UniqueId.

        Returns:
            ``UniqueId``: Reconstructed UniqueId object.
        """
        uid = UniqueId.__new__(UniqueId)
        uid._internal = _mccl_bindings.UniqueId.from_buffer(b)
        return uid

    @property
    def ptr(self) -> int:
        """
        Pointer to the internal MCCL unique ID structure.

        Returns:
            ``int``: Internal structure pointer.
        """
        return self._internal.ptr

    @property
    def as_ndarray(self) -> _np.ndarray:
        """
        NumPy array representation of the unique ID.

        Returns:
            ``np.ndarray``: Array containing the unique ID data.
        """
        return _np.ndarray((1,), dtype=_mccl_bindings.unique_id_dtype, buffer=self._internal).view(
            _np.recarray
        )

    @property
    def as_bytes(self) -> bytes:
        """
        Bytes representation of the unique ID.

        Returns:
            ``bytes``: Unique ID as bytes (for serialization/broadcast).
        """
        return bytes(self)


def get_unique_id(empty: bool = False) -> UniqueId:
    """
    Generates a new MCCL unique identifier for communicator initialization.

    Args:
        - empty (bool, optional): If True, return an empty UniqueId without calling MCCL. Defaults to False.

    Returns:
        ``UniqueId``: A new unique identifier to be shared across ranks.

    Notes:
        This should be called by one rank (typically rank 0) and the resulting
        UniqueId should be broadcast to all other ranks.
    """
    uid = UniqueId()
    if empty:
        return uid
    _mccl_bindings.get_unique_id(uid.ptr)
    return uid


def get_error_string(mccl_result: _mccl_bindings.Result | int) -> str:
    """
    Gets the error string for an MCCL result code.

    Args:
        - mccl_result (Result | int): MCCL result code.

    Returns:
        ``str``: Human-readable error message corresponding to the result code.
    """
    return _mccl_bindings.get_error_string(int(mccl_result))
