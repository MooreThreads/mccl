#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""
Buffer specification and memory allocation for MCCL operations.

This module provides utilities for allocating MCCL-optimized device memory and
resolving various buffer specifications (arrays, tensors, tuples) into the raw
pointers, counts, and dtypes required by MCCL operations.
"""

from __future__ import annotations
import math

from mccl4py.core.cuda import get_device_id, get_stream_ptr
from mccl4py.core.memory import get_memory_resource
from mccl4py.core.musa import Buffer, StridedMemoryView, args_viewable_as_strided_memory
from mccl4py.core.typing import (
    McclBufferSpec,
    McclDataType,
    McclDeviceSpec,
    McclInvalid,
    McclStreamSpec,
)


__all__ = ["mem_alloc", "mem_free"]


def mem_alloc(size: int, device: McclDeviceSpec | None = None) -> Buffer:
    """
    Allocates MUSA device buffer memory using MCCL's memory allocator.

    The actual allocated size may be larger than requested due to buffer granularity
    requirements from MCCL optimizations.

    Args:
        - size (int): Number of bytes to allocate.
        - device (McclDeviceSpec, optional): Target MUSA device. Defaults to current device.

    Returns:
        ``Buffer``: A MUSA buffer object backed by MCCL-managed memory.

    Notes:
        - The returned buffer size may exceed the requested size due to alignment requirements.
        - Buffer is allocated on the specified device, if provided; current device is restored after allocation.

    Memory Lifecycle:
        Memory can be explicitly freed using ``mem_free(buf)`` or automatically freed when
        the Buffer object is garbage collected.

    See Also:
        https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/api_reference/comms.zh-CN#mcclmemalloc
    """
    device_id = get_device_id(device)

    mr = get_memory_resource(device_id)
    return mr.allocate(size)


def mem_free(buf: Buffer) -> None:
    """
    Frees memory allocated by ``mem_alloc()``.

    Args:
        - buf (Buffer): The buffer to free.

    Notes:
        Explicit deallocation is optional. Memory is automatically freed when the Buffer
        object is garbage collected.

    See Also:
        https://docs.mthreads.com/musa-sdk/version-5.2.0/libraries/mccl/mccl_user_guide_2.4/api_reference/comms.zh-CN#mcclmemfree
    """
    buf.close()


@args_viewable_as_strided_memory((0,))
def _resolve_buffer(buffer, stream_ptr: int | None) -> StridedMemoryView:
    if isinstance(buffer, tuple):
        if len(buffer) == 2:
            buffer, dtype = buffer
            return buffer.typed(dtype).view(stream_ptr)
        if len(buffer) == 3:
            buffer, dtype, shape = buffer
            return buffer.typed(dtype, tuple(shape)).view(stream_ptr)
        raise McclInvalid("buffer tuple must be (buffer, dtype) or (buffer, dtype, shape)")
    return buffer.view(stream_ptr)


class McclBuffer:
    """
    Resolves user-provided buffer specifications to raw pointer, count, dtype, and device.

    This class handles various buffer input formats and extracts the necessary metadata
    for MCCL operations.

    Buffer specifications can be:
        - An object supporting DLPack or a device array interface
        - A ``Buffer`` object
        - A tuple: ``(buffer, dtype)``

    Stream Handling:
        When stream is None, the special sentinel value -1 is used internally.
        This sentinel value (-1) is used by buffer views to indicate that no stream
        synchronization should be performed between the producer stream and the
        consumer stream where MCCL operations will use it.
        This avoids implicit synchronization overhead when the user is managing
        stream dependencies manually.

        When a stream is provided, its handle (typically 0 for default stream or
        a valid stream pointer) is used for proper synchronization.

    Notes:
        - Element count is automatically derived from buffer size and dtype. Use slicing to control element count.

    Attributes:
        ptr (int): Raw device pointer address.
        count (int): Number of elements in the buffer.
        dtype (McclDataType): Data type of buffer elements.
        device_id (int): MUSA device ID where buffer resides.
    """

    def __init__(self, buffer: McclBufferSpec, stream: McclStreamSpec | None = None) -> None:
        """
        Initializes an McclBuffer from a buffer specification.

        Args:
            - buffer (McclBufferSpec): Buffer specification to resolve.
            - stream (McclStreamSpec, optional): MUSA stream for synchronization. Defaults to None.

        Raises:
            - ``McclInvalid``: If the buffer specification is invalid or malformed.
        """
        self.stream_ptr = -1 if stream is None else get_stream_ptr(stream)

        resolved = None

        try:
            from mccl4py.core.interop.torch import resolve_tensor

            resolved = resolve_tensor(buffer)
        except (ImportError, ModuleNotFoundError, McclInvalid):
            pass

        if resolved is None:
            try:
                from mccl4py.core.interop.cupy import resolve_array

                resolved = resolve_array(buffer)
            except (ImportError, ModuleNotFoundError, McclInvalid):
                pass

        if resolved is not None:
            self._ptr = resolved[0]
            self._count = resolved[1]
            self._dtype = resolved[2]
            self._device_id = resolved[3]
        else:
            view = _resolve_buffer(buffer, self.stream_ptr)
            self._ptr = view.ptr
            self._count = math.prod(view.shape)
            self._dtype = McclDataType(view.dtype)
            self._device_id = view.device_id

    @property
    def ptr(self) -> int:
        """
        Raw device pointer address.

        Returns:
            ``int``: Device memory pointer.
        """
        return self._ptr

    @property
    def count(self) -> int:
        """
        Number of elements in the buffer.

        Returns:
            ``int``: Element count.
        """
        return self._count

    @property
    def dtype(self) -> McclDataType:
        """
        Data type of buffer elements.

        Returns:
            ``McclDataType``: MCCL data type.
        """
        return self._dtype

    @property
    def device_id(self) -> int:
        """
        MUSA device ID where buffer resides.

        Returns:
            ``int``: Device ID.
        """
        return self._device_id
