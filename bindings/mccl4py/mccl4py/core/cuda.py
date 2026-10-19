#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""
MUSA device and stream utilities for MCCL operations.

This module keeps the historical ``mccl4py.core.cuda`` import path for
compatibility, but the implementation targets MUSA.
"""

from __future__ import annotations

from mccl4py.core.typing import McclDeviceSpec, McclStreamSpec
from mccl4py.core.musa import Device, Stream


class MusaDeviceContext:
    def __init__(self, device: Device) -> None:
        self._device = device
        self._old_device = Device()

    def __enter__(self):
        if self._device.device_id != self._old_device.device_id:
            self._device.set_current()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._device.device_id != self._old_device.device_id:
            self._old_device.set_current()
        return False  # Re-raise any exception


CudaDeviceContext = MusaDeviceContext


def get_musa_device(device: McclDeviceSpec | None = None) -> Device:
    if device is None:
        return Device()
    elif isinstance(device, Device):
        return device
    else:
        return Device(device)


get_cuda_device = get_musa_device


def get_device_id(device: McclDeviceSpec | None = None) -> int:
    if isinstance(device, int):
        return device
    else:
        return get_musa_device(device).device_id


def get_musa_stream(
    stream: McclStreamSpec | None = None, device: McclDeviceSpec | None = None
) -> Stream:
    if stream is None:
        device = get_musa_device(device)
        return device.default_stream
    elif isinstance(stream, Stream):
        return stream
    elif isinstance(stream, int):
        return Stream.from_handle(handle=stream)
    else:
        device = get_musa_device(device)
        return device.create_stream(stream)


get_cuda_stream = get_musa_stream


def get_stream_ptr(stream: McclStreamSpec | None = None) -> int:
    if stream is None:
        return 0
    elif isinstance(stream, int):
        return stream
    elif isinstance(stream, Stream):
        return int(stream.handle)
    elif hasattr(stream, "__musa_stream__"):
        return int(stream.__musa_stream__()[1])
    else:
        return int(stream.__cuda_stream__()[1])
