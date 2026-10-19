#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable


DevicePointerT = int


def _load_musart() -> ctypes.CDLL:
    for name in (
        ctypes.util.find_library("musart"),
        "libmusart.so",
        "libmusart.so.5",
    ):
        if not name:
            continue
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
    raise RuntimeError(
        "libmusart.so is not found. Set LD_LIBRARY_PATH to include the MUSA runtime lib directory."
    )


def _musart() -> ctypes.CDLL:
    if not hasattr(_musart, "_handle"):
        _musart._handle = _load_musart()  # type: ignore[attr-defined]
    return _musart._handle  # type: ignore[attr-defined]


def _check(status: int, func: str) -> None:
    if status != 0:
        raise RuntimeError(f"{func} failed with MUSA runtime status {status}")


def _call(name: str, *args) -> int:
    fn = getattr(_musart(), name)
    return int(fn(*args))


class _System:
    def get_num_devices(self) -> int:
        count = ctypes.c_int()
        _check(_call("musaGetDeviceCount", ctypes.byref(count)), "musaGetDeviceCount")
        return int(count.value)

    def synchronize(self) -> None:
        _check(_call("musaDeviceSynchronize"), "musaDeviceSynchronize")


system = _System()


class Stream:
    def __init__(self, handle: int = 0, *, owner: bool = False) -> None:
        self.handle = int(handle)
        self._owner = owner

    @classmethod
    def from_handle(cls, handle: int) -> "Stream":
        return cls(handle)

    def __int__(self) -> int:
        return self.handle

    def __musa_stream__(self) -> tuple[int, int]:
        return (0, self.handle)

    def __cuda_stream__(self) -> tuple[int, int]:
        # Some Python device-array protocols keep this legacy method name even
        # when the underlying stream handle is runtime-compatible with MUSA.
        return (0, self.handle)

    def close(self) -> None:
        if self._owner and self.handle:
            _check(_call("musaStreamDestroy", ctypes.c_void_p(self.handle)), "musaStreamDestroy")
            self.handle = 0
            self._owner = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Device:
    def __init__(self, device_id: int | None = None) -> None:
        if device_id is None:
            current = ctypes.c_int()
            _check(_call("musaGetDevice", ctypes.byref(current)), "musaGetDevice")
            device_id = int(current.value)
        self.device_id = int(device_id)

    @property
    def default_stream(self) -> Stream:
        return Stream.from_handle(0)

    def set_current(self) -> None:
        _check(_call("musaSetDevice", ctypes.c_int(self.device_id)), "musaSetDevice")

    def create_stream(self, stream: Any = None) -> Stream:
        if isinstance(stream, Stream):
            return stream
        if isinstance(stream, int):
            return Stream.from_handle(stream)
        handle = ctypes.c_void_p()
        _check(_call("musaStreamCreate", ctypes.byref(handle)), "musaStreamCreate")
        return Stream(int(handle.value or 0), owner=True)


class MemoryResource:
    def allocate(self, size: int, stream: Stream | None = None) -> "Buffer":
        raise NotImplementedError

    def deallocate(self, ptr: DevicePointerT, size: int, stream: Stream | None = None) -> None:
        raise NotImplementedError


@dataclass
class StridedMemoryView:
    ptr: int
    size: int
    dtype: Any
    shape: tuple[int, ...]
    device_id: int


class Buffer:
    def __init__(
        self,
        ptr: int,
        size: int,
        mr: MemoryResource | None = None,
        *,
        dtype: Any = "uint8",
        shape: tuple[int, ...] | None = None,
    ) -> None:
        import numpy as np

        self.ptr = int(ptr)
        self.size = int(size)
        self._mr = mr
        self._closed = False
        self._dtype = np.dtype(dtype)
        if shape is None:
            if self.size % self._dtype.itemsize != 0:
                raise ValueError(
                    f"buffer size {self.size} is not divisible by dtype itemsize "
                    f"{self._dtype.itemsize}"
                )
            shape = (self.size // self._dtype.itemsize,)
        self._shape = tuple(int(dim) for dim in shape)

    @classmethod
    def from_handle(
        cls,
        ptr: int,
        size: int,
        mr: MemoryResource | None = None,
        *,
        dtype: Any = "uint8",
        shape: tuple[int, ...] | None = None,
    ) -> "Buffer":
        return cls(ptr, size, mr, dtype=dtype, shape=shape)

    def typed(self, dtype: Any, shape: tuple[int, ...] | None = None) -> "Buffer":
        import numpy as np

        self._dtype = np.dtype(dtype)
        if shape is None:
            if self.size % self._dtype.itemsize != 0:
                raise ValueError(
                    f"buffer size {self.size} is not divisible by dtype itemsize "
                    f"{self._dtype.itemsize}"
                )
            shape = (self.size // self._dtype.itemsize,)
        self._shape = tuple(int(dim) for dim in shape)
        return self

    def view(self, stream_ptr: int | None = None) -> StridedMemoryView:
        return StridedMemoryView(
            ptr=self.ptr,
            size=self.size,
            dtype=self._dtype,
            shape=self._shape,
            device_id=self._mr.device_id if self._mr is not None and hasattr(self._mr, "device_id") else 0,
        )

    def close(self) -> None:
        if not self._closed and self._mr is not None:
            self._mr.deallocate(self.ptr, self.size)
        self._closed = True
        self.ptr = 0

    def __enter__(self) -> "Buffer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def args_viewable_as_strided_memory(_arg_positions) -> Callable:
    def decorator(func: Callable) -> Callable:
        return func

    return decorator


MUSA_MEMCPY_HOST_TO_DEVICE = 1
MUSA_MEMCPY_DEVICE_TO_HOST = 2


def memcpy_host_to_device(dst_ptr: int, src: Any, size: int | None = None) -> None:
    import numpy as np

    host = np.ascontiguousarray(src)
    nbytes = int(host.nbytes if size is None else size)
    _check(
        _call(
            "musaMemcpy",
            ctypes.c_void_p(int(dst_ptr)),
            ctypes.c_void_p(host.ctypes.data),
            ctypes.c_size_t(nbytes),
            ctypes.c_int(MUSA_MEMCPY_HOST_TO_DEVICE),
        ),
        "musaMemcpyHostToDevice",
    )


def memcpy_device_to_host(dst: Any, src_ptr: int, size: int | None = None) -> None:
    import numpy as np

    host = np.ascontiguousarray(dst)
    nbytes = int(host.nbytes if size is None else size)
    _check(
        _call(
            "musaMemcpy",
            ctypes.c_void_p(host.ctypes.data),
            ctypes.c_void_p(int(src_ptr)),
            ctypes.c_size_t(nbytes),
            ctypes.c_int(MUSA_MEMCPY_DEVICE_TO_HOST),
        ),
        "musaMemcpyDeviceToHost",
    )
    if host is not dst:
        np.copyto(dst, host.reshape(dst.shape))


def synchronize() -> None:
    system.synchronize()


@runtime_checkable
class IsStreamT(Protocol):
    def __cuda_stream__(self) -> tuple[int, int]:
        ...
