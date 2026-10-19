#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""
MCCL-backed memory resource management.

This module provides McclMemoryResource, a MemoryResource implementation that uses
MCCL's memory allocation functions to allocate device memory optimized for MCCL operations.
Memory resources are thread-local and device-specific.
"""

from __future__ import annotations

import threading

from mccl4py import bindings as _mccl_bindings

from mccl4py.core.cuda import MusaDeviceContext
from mccl4py.core.musa import Buffer, Device, DevicePointerT, MemoryResource, Stream


__all__ = ["McclMemoryResource", "get_memory_resource"]

_mr_instances = threading.local()


class McclMemoryResource(MemoryResource):
    """
    MCCL-backed device memory resource for Buffer allocations.

    This memory resource uses MCCL's memory allocation functions to allocate
    device memory that is optimized for MCCL operations. The resource is tied
    to a specific MUSA device and ensures proper device context during allocation.
    """

    def __init__(self, device_id: int) -> None:
        """
        Initializes MCCL memory resource for a specific device.

        Args:
            - device_id (int): MUSA device ID to allocate memory on.
        """
        self.device = Device(device_id)

    def allocate(self, size: int, stream: Stream | None = None) -> Buffer:
        """
        Allocates device memory using MCCL.

        Args:
            - size (int): Number of bytes to allocate.
            - stream (Stream, optional): MUSA stream for allocation (currently unused). Defaults to None.

        Returns:
            ``Buffer``: Buffer object wrapping the allocated memory.

        Raises:
            - ``MCCLError``: If allocation fails.
        """
        with MusaDeviceContext(self.device):
            ptr = _mccl_bindings.mem_alloc(size)  # mem_alloc raises MCCLError if ptr is 0
            buf = Buffer.from_handle(ptr=ptr, size=size, mr=self)
            return buf

    def deallocate(self, ptr: DevicePointerT, size: int, stream: Stream | None = None) -> None:
        """
        Deallocates device memory using MCCL.

        Args:
            - ptr (DevicePointerT): Device pointer to deallocate.
            - size (int): Size of the allocation (for compatibility).
            - stream (Stream, optional): MUSA stream for deallocation (currently unused). Defaults to None.
        """
        with MusaDeviceContext(self.device):
            _mccl_bindings.mem_free(int(ptr))

    @property
    def device_id(self) -> int:
        """
        MUSA device ID this resource is associated with.

        Returns:
            ``int``: Device ID.
        """
        return self.device.device_id

    @property
    def is_device_accessible(self) -> bool:
        """
        Whether this memory is accessible from device code.

        Returns:
            ``bool``: Always True for MCCL-allocated memory.
        """
        return True

    @property
    def is_host_accessible(self) -> bool:
        """
        Whether this memory is accessible from host code.

        Returns:
            ``bool``: Always False for device memory.
        """
        return False


def get_memory_resource(device_id: int) -> McclMemoryResource:
    """
    Gets a thread-local ``McclMemoryResource`` for the given device.

    This function provides a cached, thread-local memory resource for each device.
    Multiple calls with the same device will return the same resource instance,
    ensuring efficient memory management.

    Args:
        - device_id (int): MUSA device ID to get memory resource for.

    Returns:
        ``McclMemoryResource``: Thread-local McclMemoryResource for the device.
    """
    if not hasattr(_mr_instances, "memory_resources"):
        _mr_instances.memory_resources = {}

    if device_id not in _mr_instances.memory_resources:
        _mr_instances.memory_resources[device_id] = McclMemoryResource(device_id)

    return _mr_instances.memory_resources[device_id]
