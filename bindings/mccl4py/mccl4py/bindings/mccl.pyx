#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 2.30.0. Do not modify it directly.

cimport cython  # NOQA
from libcpp.vector cimport vector

from ._internal.utils cimport (nested_resource, nullable_unique_ptr, get_buffer_pointer,
                              get_resource_ptr, get_nested_resource_ptr)

from enum import IntEnum as _IntEnum


from libc.stdlib cimport calloc, free, malloc
from libc.limits cimport INT_MIN
from cython cimport view
cimport cpython.buffer
cimport cpython.memoryview
cimport cpython
from libc.string cimport memcmp, memcpy
import numpy as _numpy
import pickle


cdef __from_data(data, dtype_name, expected_dtype, lowpp_type):
    # _numpy.recarray is a subclass of _numpy.ndarray, so implicitly handled here.
    if isinstance(data, lowpp_type):
        return data
    if not isinstance(data, _numpy.ndarray):
        raise TypeError("data argument must be a NumPy ndarray")
    if data.size != 1:
        raise ValueError("data array must have a size of 1")
    if data.dtype != expected_dtype:
        raise ValueError(f"data array must be of dtype {dtype_name}")
    return lowpp_type.from_ptr(data.ctypes.data, not data.flags.writeable, data)


cdef __from_buffer(buffer, size, lowpp_type):
    cdef Py_buffer view
    if cpython.PyObject_GetBuffer(buffer, &view, cpython.PyBUF_SIMPLE) != 0:
        raise TypeError("buffer argument does not support the buffer protocol")
    try:
        if view.itemsize != 1:
            raise ValueError("buffer itemsize must be 1 byte")
        if view.len != size:
            raise ValueError(f"buffer length must be {size} bytes")
        return lowpp_type.from_ptr(<intptr_t><void *>view.buf, not view.readonly, buffer)
    finally:
        cpython.PyBuffer_Release(&view)


cdef __getbuffer(object self, cpython.Py_buffer *buffer, void *ptr, int size, bint readonly):
    buffer.buf = <char *>ptr
    buffer.format = 'b'
    buffer.internal = NULL
    buffer.itemsize = 1
    buffer.len = size
    buffer.ndim = 1
    buffer.obj = self
    buffer.readonly = readonly
    buffer.shape = &buffer.len
    buffer.strides = &buffer.itemsize
    buffer.suboffsets = NULL


###############################################################################
# POD
###############################################################################

cdef _get_unique_id_dtype_offsets():
    cdef mcclUniqueId pod = mcclUniqueId()
    return _numpy.dtype({
        'names': ['internal'],
        'formats': [(_numpy.int8, 128)],
        'offsets': [
            (<intptr_t>&(pod.internal)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclUniqueId),
    })

unique_id_dtype = _get_unique_id_dtype_offsets()

cdef class UniqueId:
    """Empty-initialize an instance of `mcclUniqueId`.


    .. seealso:: `mcclUniqueId`
    """
    cdef:
        mcclUniqueId *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclUniqueId *>calloc(1, sizeof(mcclUniqueId))
        if self._ptr == NULL:
            raise MemoryError("Error allocating UniqueId")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclUniqueId *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.UniqueId object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef UniqueId other_
        if not isinstance(other, UniqueId):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclUniqueId)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclUniqueId), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclUniqueId *>malloc(sizeof(mcclUniqueId))
            if self._ptr == NULL:
                raise MemoryError("Error allocating UniqueId")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclUniqueId))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    def __getstate__(self):
        return cpython.PyBytes_FromStringAndSize(<char *><void *>self._ptr, sizeof(mcclUniqueId))

    def __setstate__(self, state):
        if not isinstance(state, bytes):
            raise TypeError(f"Invalid state type for UniqueId, expected bytes, got {type(state).__name__}")
        if len(state) != sizeof(mcclUniqueId):
            raise ValueError(f"Invalid state length for UniqueId, expected sizeof(mcclUniqueId), got {len(state)}")
        cdef char *state_ptr = cpython.PyBytes_AsString(state)
        self._ptr = <mcclUniqueId *>malloc(sizeof(mcclUniqueId))
        memcpy(<void *>self._ptr, <void *>state_ptr, sizeof(mcclUniqueId))

    @staticmethod
    def from_buffer(buffer):
        """Create an UniqueId instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclUniqueId), UniqueId)

    @staticmethod
    def from_data(data):
        """Create an UniqueId instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `unique_id_dtype` holding the data.
        """
        return __from_data(data, "unique_id_dtype", unique_id_dtype, UniqueId)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an UniqueId instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef UniqueId obj = UniqueId.__new__(UniqueId)
        if owner is None:
            obj._ptr = <mcclUniqueId *>malloc(sizeof(mcclUniqueId))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating UniqueId")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclUniqueId))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclUniqueId *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_config_dtype_offsets():
    cdef mcclConfig_t pod = mcclConfig_t()
    return _numpy.dtype({
        'names': ['size_', 'magic', 'version', 'blocking', 'cga_cluster_size', 'min_ctas', 'max_ctas', 'net_name', 'split_share', 'traffic_class', 'comm_name', 'collnet_enable', 'cta_policy', 'shrink_share', 'nvls_ctas', 'n_channels_per_net_peer', 'nvlink_centric_sched', 'graph_usage_mode', 'num_rma_ctx', 'max_p2p_peers', 'graph_stream_ordering', 'launch_order_implicit', 'num_rma_sig', 'rma_eager_init', 'host_cft_mode', 'mtls_host_mode'],
        'formats': [_numpy.uint64, _numpy.uint32, _numpy.uint32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.intp, _numpy.int32, _numpy.int32, _numpy.intp, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.magic)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.version)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.blocking)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.cgaClusterSize)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.minCTAs)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.maxCTAs)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.netName)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.splitShare)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.trafficClass)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.commName)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.collnetEnable)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.CTAPolicy)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.shrinkShare)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.nvlsCTAs)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.nChannelsPerNetPeer)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.nvlinkCentricSched)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.graphUsageMode)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.numRmaCtx)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.maxP2pPeers)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.graphStreamOrdering)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.launchOrderImplicit)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.numRmaSig)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.rmaEagerInit)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.hostCftMode)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.mtlsHostMode)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclConfig_t),
    })

config_dtype = _get_config_dtype_offsets()

cdef class Config:
    """Initialize an instance with `MCCL_CONFIG_INITIALIZER`.


    .. seealso:: `mcclConfig_t`
    """
    cdef:
        mcclConfig_t *_ptr
        object _owner
        bint _owned
        bint _readonly
        dict _refs

    def __init__(self):
        self._ptr = <mcclConfig_t *>calloc(1, sizeof(mcclConfig_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating Config")
        # This binding declares its own C structs; keep this in sync with
        # MCCL_CONFIG_INITIALIZER, including the schema (not runtime) version.
        self._ptr[0].size = sizeof(mcclConfig_t)
        self._ptr[0].magic = 0xcafebeef
        self._ptr[0].version = 23203
        self._ptr[0].blocking = INT_MIN
        self._ptr[0].cgaClusterSize = INT_MIN
        self._ptr[0].minCTAs = INT_MIN
        self._ptr[0].maxCTAs = INT_MIN
        self._ptr[0].splitShare = INT_MIN
        self._ptr[0].trafficClass = INT_MIN
        self._ptr[0].collnetEnable = INT_MIN
        self._ptr[0].CTAPolicy = INT_MIN
        self._ptr[0].shrinkShare = INT_MIN
        self._ptr[0].nvlsCTAs = INT_MIN
        self._ptr[0].nChannelsPerNetPeer = INT_MIN
        self._ptr[0].nvlinkCentricSched = INT_MIN
        self._ptr[0].graphUsageMode = INT_MIN
        self._ptr[0].numRmaCtx = INT_MIN
        self._ptr[0].maxP2pPeers = INT_MIN
        self._ptr[0].graphStreamOrdering = INT_MIN
        self._ptr[0].launchOrderImplicit = INT_MIN
        self._ptr[0].numRmaSig = INT_MIN
        self._ptr[0].rmaEagerInit = INT_MIN
        self._ptr[0].hostCftMode = INT_MIN
        self._ptr[0].mtlsHostMode = INT_MIN
        self._owner = None
        self._owned = True
        self._readonly = False
        self._refs = {}

    def __dealloc__(self):
        cdef mcclConfig_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.Config object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef Config other_
        if not isinstance(other, Config):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclConfig_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclConfig_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclConfig_t *>malloc(sizeof(mcclConfig_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating Config")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclConfig_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def size_(self):
        """int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].size = val

    @property
    def magic(self):
        """int: """
        return self._ptr[0].magic

    @magic.setter
    def magic(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].magic = val

    @property
    def version(self):
        """int: """
        return self._ptr[0].version

    @version.setter
    def version(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].version = val

    @property
    def blocking(self):
        """int: """
        return self._ptr[0].blocking

    @blocking.setter
    def blocking(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].blocking = val

    @property
    def cga_cluster_size(self):
        """int: """
        return self._ptr[0].cgaClusterSize

    @cga_cluster_size.setter
    def cga_cluster_size(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].cgaClusterSize = val

    @property
    def min_ctas(self):
        """int: """
        return self._ptr[0].minCTAs

    @min_ctas.setter
    def min_ctas(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].minCTAs = val

    @property
    def max_ctas(self):
        """int: """
        return self._ptr[0].maxCTAs

    @max_ctas.setter
    def max_ctas(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].maxCTAs = val

    @property
    def net_name(self):
        """str: """
        cdef char* ptr = <char*>self._ptr[0].netName
        if ptr:
            return ptr.decode()
        return ""

    @net_name.setter
    def net_name(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        cdef bytes buf = val.encode()
        cdef char *ptr = buf
        self._refs["net_name"] = buf
        self._ptr.netName = <char *><intptr_t>ptr

    @property
    def split_share(self):
        """int: """
        return self._ptr[0].splitShare

    @split_share.setter
    def split_share(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].splitShare = val

    @property
    def traffic_class(self):
        """int: """
        return self._ptr[0].trafficClass

    @traffic_class.setter
    def traffic_class(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].trafficClass = val

    @property
    def comm_name(self):
        """str: """
        cdef char* ptr = <char*>self._ptr[0].commName
        if ptr:
            return ptr.decode()
        return ""

    @comm_name.setter
    def comm_name(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        cdef bytes buf = val.encode()
        cdef char *ptr = buf
        self._refs["comm_name"] = buf
        self._ptr.commName = <char *><intptr_t>ptr

    @property
    def collnet_enable(self):
        """int: """
        return self._ptr[0].collnetEnable

    @collnet_enable.setter
    def collnet_enable(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].collnetEnable = val

    @property
    def cta_policy(self):
        """int: """
        return self._ptr[0].CTAPolicy

    @cta_policy.setter
    def cta_policy(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].CTAPolicy = val

    @property
    def shrink_share(self):
        """int: """
        return self._ptr[0].shrinkShare

    @shrink_share.setter
    def shrink_share(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].shrinkShare = val

    @property
    def nvls_ctas(self):
        """int: """
        return self._ptr[0].nvlsCTAs

    @nvls_ctas.setter
    def nvls_ctas(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].nvlsCTAs = val

    @property
    def n_channels_per_net_peer(self):
        """int: """
        return self._ptr[0].nChannelsPerNetPeer

    @n_channels_per_net_peer.setter
    def n_channels_per_net_peer(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].nChannelsPerNetPeer = val

    @property
    def nvlink_centric_sched(self):
        """int: """
        return self._ptr[0].nvlinkCentricSched

    @nvlink_centric_sched.setter
    def nvlink_centric_sched(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].nvlinkCentricSched = val

    @property
    def graph_usage_mode(self):
        """int: """
        return self._ptr[0].graphUsageMode

    @graph_usage_mode.setter
    def graph_usage_mode(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].graphUsageMode = val

    @property
    def num_rma_ctx(self):
        """int: """
        return self._ptr[0].numRmaCtx

    @num_rma_ctx.setter
    def num_rma_ctx(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].numRmaCtx = val

    @property
    def max_p2p_peers(self):
        """int: """
        return self._ptr[0].maxP2pPeers

    @max_p2p_peers.setter
    def max_p2p_peers(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].maxP2pPeers = val

    def __getstate__(self):
        raise pickle.PicklingError("Pickle not supported for Config")

    @staticmethod
    def from_buffer(buffer):
        """Create an Config instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclConfig_t), Config)

    @staticmethod
    def from_data(data):
        """Create an Config instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `config_dtype` holding the data.
        """
        return __from_data(data, "config_dtype", config_dtype, Config)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an Config instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef Config obj = Config.__new__(Config)
        if owner is None:
            obj._ptr = <mcclConfig_t *>malloc(sizeof(mcclConfig_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating Config")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclConfig_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclConfig_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        obj._refs = {}
        return obj


cdef _get_sim_info_dtype_offsets():
    cdef mcclSimInfo_t pod = mcclSimInfo_t()
    return _numpy.dtype({
        'names': ['size_', 'magic', 'version', 'estimated_time'],
        'formats': [_numpy.uint64, _numpy.uint32, _numpy.uint32, _numpy.float32],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.magic)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.version)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.estimatedTime)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclSimInfo_t),
    })

sim_info_dtype = _get_sim_info_dtype_offsets()

cdef class SimInfo:
    """Empty-initialize an instance of `mcclSimInfo_t`.


    .. seealso:: `mcclSimInfo_t`
    """
    cdef:
        mcclSimInfo_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclSimInfo_t *>calloc(1, sizeof(mcclSimInfo_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating SimInfo")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclSimInfo_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.SimInfo object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef SimInfo other_
        if not isinstance(other, SimInfo):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclSimInfo_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclSimInfo_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclSimInfo_t *>malloc(sizeof(mcclSimInfo_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating SimInfo")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclSimInfo_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def size_(self):
        """int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This SimInfo instance is read-only")
        self._ptr[0].size = val

    @property
    def magic(self):
        """int: """
        return self._ptr[0].magic

    @magic.setter
    def magic(self, val):
        if self._readonly:
            raise ValueError("This SimInfo instance is read-only")
        self._ptr[0].magic = val

    @property
    def version(self):
        """int: """
        return self._ptr[0].version

    @version.setter
    def version(self, val):
        if self._readonly:
            raise ValueError("This SimInfo instance is read-only")
        self._ptr[0].version = val

    @property
    def estimated_time(self):
        """float: """
        return self._ptr[0].estimatedTime

    @estimated_time.setter
    def estimated_time(self, val):
        if self._readonly:
            raise ValueError("This SimInfo instance is read-only")
        self._ptr[0].estimatedTime = val

    def __getstate__(self):
        return cpython.PyBytes_FromStringAndSize(<char *><void *>self._ptr, sizeof(mcclSimInfo_t))

    def __setstate__(self, state):
        if not isinstance(state, bytes):
            raise TypeError(f"Invalid state type for SimInfo, expected bytes, got {type(state).__name__}")
        if len(state) != sizeof(mcclSimInfo_t):
            raise ValueError(f"Invalid state length for SimInfo, expected sizeof(mcclSimInfo_t), got {len(state)}")
        cdef char *state_ptr = cpython.PyBytes_AsString(state)
        self._ptr = <mcclSimInfo_t *>malloc(sizeof(mcclSimInfo_t))
        memcpy(<void *>self._ptr, <void *>state_ptr, sizeof(mcclSimInfo_t))

    @staticmethod
    def from_buffer(buffer):
        """Create an SimInfo instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclSimInfo_t), SimInfo)

    @staticmethod
    def from_data(data):
        """Create an SimInfo instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `sim_info_dtype` holding the data.
        """
        return __from_data(data, "sim_info_dtype", sim_info_dtype, SimInfo)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an SimInfo instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef SimInfo obj = SimInfo.__new__(SimInfo)
        if owner is None:
            obj._ptr = <mcclSimInfo_t *>malloc(sizeof(mcclSimInfo_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating SimInfo")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclSimInfo_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclSimInfo_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_wait_signal_desc_dtype_offsets():
    cdef mcclWaitSignalDesc_t pod = mcclWaitSignalDesc_t()
    return _numpy.dtype({
        'names': ['op_cnt', 'peer', 'sig_idx', 'ctx'],
        'formats': [_numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32],
        'offsets': [
            (<intptr_t>&(pod.opCnt)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.peer)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.sigIdx)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ctx)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclWaitSignalDesc_t),
    })

wait_signal_desc_dtype = _get_wait_signal_desc_dtype_offsets()

cdef class WaitSignalDesc:
    """Empty-initialize an instance of `mcclWaitSignalDesc_t`.


    .. seealso:: `mcclWaitSignalDesc_t`
    """
    cdef:
        mcclWaitSignalDesc_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclWaitSignalDesc_t *>calloc(1, sizeof(mcclWaitSignalDesc_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating WaitSignalDesc")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclWaitSignalDesc_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.WaitSignalDesc object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef WaitSignalDesc other_
        if not isinstance(other, WaitSignalDesc):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclWaitSignalDesc_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclWaitSignalDesc_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclWaitSignalDesc_t *>malloc(sizeof(mcclWaitSignalDesc_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating WaitSignalDesc")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclWaitSignalDesc_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def op_cnt(self):
        """int: """
        return self._ptr[0].opCnt

    @op_cnt.setter
    def op_cnt(self, val):
        if self._readonly:
            raise ValueError("This WaitSignalDesc instance is read-only")
        self._ptr[0].opCnt = val

    @property
    def peer(self):
        """int: """
        return self._ptr[0].peer

    @peer.setter
    def peer(self, val):
        if self._readonly:
            raise ValueError("This WaitSignalDesc instance is read-only")
        self._ptr[0].peer = val

    @property
    def sig_idx(self):
        """int: """
        return self._ptr[0].sigIdx

    @sig_idx.setter
    def sig_idx(self, val):
        if self._readonly:
            raise ValueError("This WaitSignalDesc instance is read-only")
        self._ptr[0].sigIdx = val

    @property
    def ctx(self):
        """int: """
        return self._ptr[0].ctx

    @ctx.setter
    def ctx(self, val):
        if self._readonly:
            raise ValueError("This WaitSignalDesc instance is read-only")
        self._ptr[0].ctx = val

    def __getstate__(self):
        return cpython.PyBytes_FromStringAndSize(<char *><void *>self._ptr, sizeof(mcclWaitSignalDesc_t))

    def __setstate__(self, state):
        if not isinstance(state, bytes):
            raise TypeError(f"Invalid state type for WaitSignalDesc, expected bytes, got {type(state).__name__}")
        if len(state) != sizeof(mcclWaitSignalDesc_t):
            raise ValueError(f"Invalid state length for WaitSignalDesc, expected sizeof(mcclWaitSignalDesc_t), got {len(state)}")
        cdef char *state_ptr = cpython.PyBytes_AsString(state)
        self._ptr = <mcclWaitSignalDesc_t *>malloc(sizeof(mcclWaitSignalDesc_t))
        memcpy(<void *>self._ptr, <void *>state_ptr, sizeof(mcclWaitSignalDesc_t))

    @staticmethod
    def from_buffer(buffer):
        """Create an WaitSignalDesc instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclWaitSignalDesc_t), WaitSignalDesc)

    @staticmethod
    def from_data(data):
        """Create an WaitSignalDesc instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `wait_signal_desc_dtype` holding the data.
        """
        return __from_data(data, "wait_signal_desc_dtype", wait_signal_desc_dtype, WaitSignalDesc)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an WaitSignalDesc instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef WaitSignalDesc obj = WaitSignalDesc.__new__(WaitSignalDesc)
        if owner is None:
            obj._ptr = <mcclWaitSignalDesc_t *>malloc(sizeof(mcclWaitSignalDesc_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating WaitSignalDesc")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclWaitSignalDesc_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclWaitSignalDesc_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_comm_properties_dtype_offsets():
    cdef mcclCommProperties_t pod = mcclCommProperties_t()
    return _numpy.dtype({
        'names': ['size_', 'magic', 'version', 'rank', 'n_ranks', 'cuda_dev', 'nvml_dev', 'device_api_support', 'multimem_support', 'gin_type', 'n_lsa_teams', 'host_rma_support', 'railed_gin_type', 'gin_supports_strong_signals', 'gin_supports_va_signals', 'gin_supports_custom_stride', 'gin_backend_version', 'gin_rank_stride', 'gin_flushes_all_puts_on_any_signal', 'gin_supports_cft'],
        'formats': [_numpy.uint64, _numpy.uint32, _numpy.uint32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.uint8, _numpy.uint8, _numpy.int32, _numpy.int32, _numpy.uint8, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.magic)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.version)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.rank)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.nRanks)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.musaDev)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.nvmlDev)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.deviceApiSupport)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.multimemSupport)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginType)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.nLsaTeams)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.hostRmaSupport)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.railedGinType)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginSupportsStrongSignals)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginSupportsVASignals)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginSupportsCustomStride)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginBackendVersion)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginRankStride)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginFlushesAllPutsOnAnySignal)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginSupportsCFT)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclCommProperties_t),
    })

comm_properties_dtype = _get_comm_properties_dtype_offsets()

cdef class CommProperties:
    """Empty-initialize an instance of `mcclCommProperties_t`.


    .. seealso:: `mcclCommProperties_t`
    """
    cdef:
        mcclCommProperties_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclCommProperties_t *>calloc(1, sizeof(mcclCommProperties_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating CommProperties")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclCommProperties_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.CommProperties object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef CommProperties other_
        if not isinstance(other, CommProperties):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclCommProperties_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclCommProperties_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclCommProperties_t *>malloc(sizeof(mcclCommProperties_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating CommProperties")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclCommProperties_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def size_(self):
        """int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].size = val

    @property
    def magic(self):
        """int: """
        return self._ptr[0].magic

    @magic.setter
    def magic(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].magic = val

    @property
    def version(self):
        """int: """
        return self._ptr[0].version

    @version.setter
    def version(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].version = val

    @property
    def rank(self):
        """int: """
        return self._ptr[0].rank

    @rank.setter
    def rank(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].rank = val

    @property
    def n_ranks(self):
        """int: """
        return self._ptr[0].nRanks

    @n_ranks.setter
    def n_ranks(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].nRanks = val

    @property
    def cuda_dev(self):
        """int: """
        return self._ptr[0].musaDev

    @cuda_dev.setter
    def cuda_dev(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].musaDev = val

    @property
    def nvml_dev(self):
        """int: """
        return self._ptr[0].nvmlDev

    @nvml_dev.setter
    def nvml_dev(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].nvmlDev = val

    @property
    def device_api_support(self):
        """int: """
        return self._ptr[0].deviceApiSupport

    @device_api_support.setter
    def device_api_support(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].deviceApiSupport = val

    @property
    def multimem_support(self):
        """int: """
        return self._ptr[0].multimemSupport

    @multimem_support.setter
    def multimem_support(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].multimemSupport = val

    @property
    def gin_type(self):
        """int: """
        return <int>(self._ptr[0].ginType)

    @gin_type.setter
    def gin_type(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].ginType = <mcclGinType_t><int>val

    @property
    def n_lsa_teams(self):
        """int: """
        return self._ptr[0].nLsaTeams

    @n_lsa_teams.setter
    def n_lsa_teams(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].nLsaTeams = val

    @property
    def host_rma_support(self):
        """int: """
        return self._ptr[0].hostRmaSupport

    @host_rma_support.setter
    def host_rma_support(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].hostRmaSupport = val

    @property
    def railed_gin_type(self):
        """int: """
        return <int>(self._ptr[0].railedGinType)

    @railed_gin_type.setter
    def railed_gin_type(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].railedGinType = <mcclGinType_t><int>val

    @property
    def gin_supports_strong_signals(self):
        """int: """
        return self._ptr[0].ginSupportsStrongSignals

    @gin_supports_strong_signals.setter
    def gin_supports_strong_signals(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].ginSupportsStrongSignals = val

    @property
    def gin_supports_va_signals(self):
        """int: """
        return self._ptr[0].ginSupportsVASignals

    @gin_supports_va_signals.setter
    def gin_supports_va_signals(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].ginSupportsVASignals = val

    @property
    def gin_supports_custom_stride(self):
        """int: """
        return self._ptr[0].ginSupportsCustomStride

    @gin_supports_custom_stride.setter
    def gin_supports_custom_stride(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].ginSupportsCustomStride = val

    @property
    def gin_backend_version(self):
        """int: """
        return self._ptr[0].ginBackendVersion

    @gin_backend_version.setter
    def gin_backend_version(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].ginBackendVersion = val

    @property
    def gin_rank_stride(self):
        """int: """
        return self._ptr[0].ginRankStride

    @gin_rank_stride.setter
    def gin_rank_stride(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].ginRankStride = val

    @property
    def gin_flushes_all_puts_on_any_signal(self):
        """int: """
        return self._ptr[0].ginFlushesAllPutsOnAnySignal

    @gin_flushes_all_puts_on_any_signal.setter
    def gin_flushes_all_puts_on_any_signal(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].ginFlushesAllPutsOnAnySignal = val

    @property
    def gin_supports_cft(self):
        """int: """
        return self._ptr[0].ginSupportsCFT

    @gin_supports_cft.setter
    def gin_supports_cft(self, val):
        if self._readonly:
            raise ValueError("This CommProperties instance is read-only")
        self._ptr[0].ginSupportsCFT = val

    def __getstate__(self):
        raise pickle.PicklingError("Pickle not supported for CommProperties")

    @staticmethod
    def from_buffer(buffer):
        """Create an CommProperties instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclCommProperties_t), CommProperties)

    @staticmethod
    def from_data(data):
        """Create an CommProperties instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `comm_properties_dtype` holding the data.
        """
        return __from_data(data, "comm_properties_dtype", comm_properties_dtype, CommProperties)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an CommProperties instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef CommProperties obj = CommProperties.__new__(CommProperties)
        if owner is None:
            obj._ptr = <mcclCommProperties_t *>malloc(sizeof(mcclCommProperties_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating CommProperties")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclCommProperties_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclCommProperties_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_dev_resource_requirements_dtype_offsets():
    cdef mcclDevResourceRequirements_t pod = mcclDevResourceRequirements_t()
    return _numpy.dtype({
        'names': ['next', 'buffer_size', 'buffer_align', 'out_buffer_handle', 'gin_signal_count', 'gin_counter_count', 'out_gin_signal_start', 'out_gin_counter_start'],
        'formats': [_numpy.intp, _numpy.uint64, _numpy.uint64, _numpy.intp, _numpy.int32, _numpy.int32, _numpy.intp, _numpy.intp],
        'offsets': [
            (<intptr_t>&(pod.next)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.bufferSize)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.bufferAlign)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.outBufferHandle)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginSignalCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginCounterCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.outGinSignalStart)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.outGinCounterStart)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclDevResourceRequirements_t),
    })

dev_resource_requirements_dtype = _get_dev_resource_requirements_dtype_offsets()

cdef class DevResourceRequirements:
    """Empty-initialize an instance of `mcclDevResourceRequirements_t`.


    .. seealso:: `mcclDevResourceRequirements_t`
    """
    cdef:
        mcclDevResourceRequirements_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclDevResourceRequirements_t *>calloc(1, sizeof(mcclDevResourceRequirements_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating DevResourceRequirements")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclDevResourceRequirements_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.DevResourceRequirements object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef DevResourceRequirements other_
        if not isinstance(other, DevResourceRequirements):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclDevResourceRequirements_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclDevResourceRequirements_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclDevResourceRequirements_t *>malloc(sizeof(mcclDevResourceRequirements_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating DevResourceRequirements")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclDevResourceRequirements_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def next(self):
        """int: """
        return <intptr_t>(self._ptr[0].next)

    @next.setter
    def next(self, val):
        if self._readonly:
            raise ValueError("This DevResourceRequirements instance is read-only")
        self._ptr[0].next = <void *><intptr_t>val

    @property
    def buffer_size(self):
        """int: """
        return self._ptr[0].bufferSize

    @buffer_size.setter
    def buffer_size(self, val):
        if self._readonly:
            raise ValueError("This DevResourceRequirements instance is read-only")
        self._ptr[0].bufferSize = val

    @property
    def buffer_align(self):
        """int: """
        return self._ptr[0].bufferAlign

    @buffer_align.setter
    def buffer_align(self, val):
        if self._readonly:
            raise ValueError("This DevResourceRequirements instance is read-only")
        self._ptr[0].bufferAlign = val

    @property
    def out_buffer_handle(self):
        """int: """
        return <intptr_t>(self._ptr[0].outBufferHandle)

    @out_buffer_handle.setter
    def out_buffer_handle(self, val):
        if self._readonly:
            raise ValueError("This DevResourceRequirements instance is read-only")
        self._ptr[0].outBufferHandle = <mcclDevResourceHandle_t*><intptr_t>val

    @property
    def gin_signal_count(self):
        """int: """
        return self._ptr[0].ginSignalCount

    @gin_signal_count.setter
    def gin_signal_count(self, val):
        if self._readonly:
            raise ValueError("This DevResourceRequirements instance is read-only")
        self._ptr[0].ginSignalCount = val

    @property
    def gin_counter_count(self):
        """int: """
        return self._ptr[0].ginCounterCount

    @gin_counter_count.setter
    def gin_counter_count(self, val):
        if self._readonly:
            raise ValueError("This DevResourceRequirements instance is read-only")
        self._ptr[0].ginCounterCount = val

    @property
    def out_gin_signal_start(self):
        """int: """
        return <intptr_t>(self._ptr[0].outGinSignalStart)

    @out_gin_signal_start.setter
    def out_gin_signal_start(self, val):
        if self._readonly:
            raise ValueError("This DevResourceRequirements instance is read-only")
        self._ptr[0].outGinSignalStart = <mcclGinSignal_t*><intptr_t>val

    @property
    def out_gin_counter_start(self):
        """int: """
        return <intptr_t>(self._ptr[0].outGinCounterStart)

    @out_gin_counter_start.setter
    def out_gin_counter_start(self, val):
        if self._readonly:
            raise ValueError("This DevResourceRequirements instance is read-only")
        self._ptr[0].outGinCounterStart = <mcclGinCounter_t*><intptr_t>val

    def __getstate__(self):
        raise pickle.PicklingError("Pickle not supported for DevResourceRequirements")

    @staticmethod
    def from_buffer(buffer):
        """Create an DevResourceRequirements instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclDevResourceRequirements_t), DevResourceRequirements)

    @staticmethod
    def from_data(data):
        """Create an DevResourceRequirements instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `dev_resource_requirements_dtype` holding the data.
        """
        return __from_data(data, "dev_resource_requirements_dtype", dev_resource_requirements_dtype, DevResourceRequirements)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an DevResourceRequirements instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef DevResourceRequirements obj = DevResourceRequirements.__new__(DevResourceRequirements)
        if owner is None:
            obj._ptr = <mcclDevResourceRequirements_t *>malloc(sizeof(mcclDevResourceRequirements_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating DevResourceRequirements")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclDevResourceRequirements_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclDevResourceRequirements_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_team_dtype_offsets():
    cdef mcclTeam_t pod = mcclTeam_t()
    return _numpy.dtype({
        'names': ['n_ranks', 'rank', 'stride'],
        'formats': [_numpy.int32, _numpy.int32, _numpy.int32],
        'offsets': [
            (<intptr_t>&(pod.nRanks)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.rank)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.stride)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclTeam_t),
    })

team_dtype = _get_team_dtype_offsets()

cdef class Team:
    """Empty-initialize an instance of `mcclTeam_t`.


    .. seealso:: `mcclTeam_t`
    """
    cdef:
        mcclTeam_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclTeam_t *>calloc(1, sizeof(mcclTeam_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating Team")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclTeam_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.Team object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef Team other_
        if not isinstance(other, Team):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclTeam_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclTeam_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclTeam_t *>malloc(sizeof(mcclTeam_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating Team")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclTeam_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def n_ranks(self):
        """int: """
        return self._ptr[0].nRanks

    @n_ranks.setter
    def n_ranks(self, val):
        if self._readonly:
            raise ValueError("This Team instance is read-only")
        self._ptr[0].nRanks = val

    @property
    def rank(self):
        """int: """
        return self._ptr[0].rank

    @rank.setter
    def rank(self, val):
        if self._readonly:
            raise ValueError("This Team instance is read-only")
        self._ptr[0].rank = val

    @property
    def stride(self):
        """int: """
        return self._ptr[0].stride

    @stride.setter
    def stride(self, val):
        if self._readonly:
            raise ValueError("This Team instance is read-only")
        self._ptr[0].stride = val

    def __getstate__(self):
        return cpython.PyBytes_FromStringAndSize(<char *><void *>self._ptr, sizeof(mcclTeam_t))

    def __setstate__(self, state):
        if not isinstance(state, bytes):
            raise TypeError(f"Invalid state type for Team, expected bytes, got {type(state).__name__}")
        if len(state) != sizeof(mcclTeam_t):
            raise ValueError(f"Invalid state length for Team, expected sizeof(mcclTeam_t), got {len(state)}")
        cdef char *state_ptr = cpython.PyBytes_AsString(state)
        self._ptr = <mcclTeam_t *>malloc(sizeof(mcclTeam_t))
        memcpy(<void *>self._ptr, <void *>state_ptr, sizeof(mcclTeam_t))

    @staticmethod
    def from_buffer(buffer):
        """Create an Team instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclTeam_t), Team)

    @staticmethod
    def from_data(data):
        """Create an Team instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `team_dtype` holding the data.
        """
        return __from_data(data, "team_dtype", team_dtype, Team)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an Team instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef Team obj = Team.__new__(Team)
        if owner is None:
            obj._ptr = <mcclTeam_t *>malloc(sizeof(mcclTeam_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating Team")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclTeam_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclTeam_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_multimem_handle_dtype_offsets():
    cdef mcclMultimemHandle_t pod = mcclMultimemHandle_t()
    return _numpy.dtype({
        'names': ['mc_base_ptr'],
        'formats': [_numpy.intp],
        'offsets': [
            (<intptr_t>&(pod.mcBasePtr)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclMultimemHandle_t),
    })

multimem_handle_dtype = _get_multimem_handle_dtype_offsets()

cdef class MultimemHandle:
    """Empty-initialize an instance of `mcclMultimemHandle_t`.


    .. seealso:: `mcclMultimemHandle_t`
    """
    cdef:
        mcclMultimemHandle_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclMultimemHandle_t *>calloc(1, sizeof(mcclMultimemHandle_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating MultimemHandle")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclMultimemHandle_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.MultimemHandle object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef MultimemHandle other_
        if not isinstance(other, MultimemHandle):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclMultimemHandle_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclMultimemHandle_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclMultimemHandle_t *>malloc(sizeof(mcclMultimemHandle_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating MultimemHandle")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclMultimemHandle_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def mc_base_ptr(self):
        """int: """
        return <intptr_t>(self._ptr[0].mcBasePtr)

    @mc_base_ptr.setter
    def mc_base_ptr(self, val):
        if self._readonly:
            raise ValueError("This MultimemHandle instance is read-only")
        self._ptr[0].mcBasePtr = <void *><intptr_t>val

    def __getstate__(self):
        raise pickle.PicklingError("Pickle not supported for MultimemHandle")

    @staticmethod
    def from_buffer(buffer):
        """Create an MultimemHandle instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclMultimemHandle_t), MultimemHandle)

    @staticmethod
    def from_data(data):
        """Create an MultimemHandle instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `multimem_handle_dtype` holding the data.
        """
        return __from_data(data, "multimem_handle_dtype", multimem_handle_dtype, MultimemHandle)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an MultimemHandle instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef MultimemHandle obj = MultimemHandle.__new__(MultimemHandle)
        if owner is None:
            obj._ptr = <mcclMultimemHandle_t *>malloc(sizeof(mcclMultimemHandle_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating MultimemHandle")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclMultimemHandle_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclMultimemHandle_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_window_vidmem_dtype_offsets():
    cdef mcclWindow_vidmem_t pod = mcclWindow_vidmem_t()
    return _numpy.dtype({
        'names': ['win_host', 'lsa_flat_base', 'lsa_rank', 'world_rank', 'stride4g', 'mc_offset4k', 'gin_offset4k', 'gin_wins'],
        'formats': [_numpy.intp, _numpy.intp, _numpy.int32, _numpy.int32, _numpy.uint32, _numpy.uint32, _numpy.uint32, (_numpy.intp, 4)],
        'offsets': [
            (<intptr_t>&(pod.winHost)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaFlatBase)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaRank)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.worldRank)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.stride4G)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.mcOffset4K)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginOffset4K)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginWins)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclWindow_vidmem_t),
    })

window_vidmem_dtype = _get_window_vidmem_dtype_offsets()

cdef class Window_vidmem:
    """Empty-initialize an instance of `mcclWindow_vidmem_t`.


    .. seealso:: `mcclWindow_vidmem_t`
    """
    cdef:
        mcclWindow_vidmem_t *_ptr
        object _owner
        bint _owned
        bint _readonly
        dict _refs

    def __init__(self):
        self._ptr = <mcclWindow_vidmem_t *>calloc(1, sizeof(mcclWindow_vidmem_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating Window_vidmem")
        self._owner = None
        self._owned = True
        self._readonly = False
        self._refs = {}

    def __dealloc__(self):
        cdef mcclWindow_vidmem_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.Window_vidmem object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef Window_vidmem other_
        if not isinstance(other, Window_vidmem):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclWindow_vidmem_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclWindow_vidmem_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclWindow_vidmem_t *>malloc(sizeof(mcclWindow_vidmem_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating Window_vidmem")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclWindow_vidmem_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def win_host(self):
        """int: """
        return <intptr_t>(self._ptr[0].winHost)

    @win_host.setter
    def win_host(self, val):
        if self._readonly:
            raise ValueError("This Window_vidmem instance is read-only")
        self._ptr[0].winHost = <void *><intptr_t>val

    @property
    def lsa_flat_base(self):
        """str: """
        cdef char* ptr = <char*>self._ptr[0].lsaFlatBase
        if ptr:
            return ptr.decode()
        return ""

    @lsa_flat_base.setter
    def lsa_flat_base(self, val):
        if self._readonly:
            raise ValueError("This Window_vidmem instance is read-only")
        cdef bytes buf = val.encode()
        cdef char *ptr = buf
        self._refs["lsa_flat_base"] = buf
        self._ptr.lsaFlatBase = <char *><intptr_t>ptr

    @property
    def lsa_rank(self):
        """int: """
        return self._ptr[0].lsaRank

    @lsa_rank.setter
    def lsa_rank(self, val):
        if self._readonly:
            raise ValueError("This Window_vidmem instance is read-only")
        self._ptr[0].lsaRank = val

    @property
    def world_rank(self):
        """int: """
        return self._ptr[0].worldRank

    @world_rank.setter
    def world_rank(self, val):
        if self._readonly:
            raise ValueError("This Window_vidmem instance is read-only")
        self._ptr[0].worldRank = val

    @property
    def stride4g(self):
        """int: """
        return self._ptr[0].stride4G

    @stride4g.setter
    def stride4g(self, val):
        if self._readonly:
            raise ValueError("This Window_vidmem instance is read-only")
        self._ptr[0].stride4G = val

    @property
    def mc_offset4k(self):
        """int: """
        return self._ptr[0].mcOffset4K

    @mc_offset4k.setter
    def mc_offset4k(self, val):
        if self._readonly:
            raise ValueError("This Window_vidmem instance is read-only")
        self._ptr[0].mcOffset4K = val

    @property
    def gin_offset4k(self):
        """int: """
        return self._ptr[0].ginOffset4K

    @gin_offset4k.setter
    def gin_offset4k(self, val):
        if self._readonly:
            raise ValueError("This Window_vidmem instance is read-only")
        self._ptr[0].ginOffset4K = val

    @property
    def gin_wins(self):
        """~_numpy.intp: (array of length 4)."""
        cdef view.array arr = view.array(shape=(4,), itemsize=sizeof(intptr_t), format="q", mode="c", allocate_buffer=False)
        arr.data = <char *>(&(self._ptr[0].ginWins))
        return _numpy.asarray(arr)

    @gin_wins.setter
    def gin_wins(self, val):
        if self._readonly:
            raise ValueError("This Window_vidmem instance is read-only")
        if len(val) != 4:
            raise ValueError(f"Expected length { 4 } for field gin_wins, got {len(val)}")
        cdef view.array arr = view.array(shape=(4,), itemsize=sizeof(intptr_t), format="q", mode="c")
        arr[:] = _numpy.asarray(val, dtype=_numpy.intp)
        memcpy(<void *>(&(self._ptr[0].ginWins)), <void *>(arr.data), sizeof(intptr_t) * len(val))

    def __getstate__(self):
        raise pickle.PicklingError("Pickle not supported for Window_vidmem")

    @staticmethod
    def from_buffer(buffer):
        """Create an Window_vidmem instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclWindow_vidmem_t), Window_vidmem)

    @staticmethod
    def from_data(data):
        """Create an Window_vidmem instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `window_vidmem_dtype` holding the data.
        """
        return __from_data(data, "window_vidmem_dtype", window_vidmem_dtype, Window_vidmem)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an Window_vidmem instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef Window_vidmem obj = Window_vidmem.__new__(Window_vidmem)
        if owner is None:
            obj._ptr = <mcclWindow_vidmem_t *>malloc(sizeof(mcclWindow_vidmem_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating Window_vidmem")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclWindow_vidmem_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclWindow_vidmem_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        obj._refs = {}
        return obj


cdef _get_lsa_barrier_handle_dtype_offsets():
    cdef mcclLsaBarrierHandle_t pod = mcclLsaBarrierHandle_t()
    return _numpy.dtype({
        'names': ['buf_handle', 'n_barriers'],
        'formats': [_numpy.uint32, _numpy.int32],
        'offsets': [
            (<intptr_t>&(pod.bufHandle)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.nBarriers)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclLsaBarrierHandle_t),
    })

lsa_barrier_handle_dtype = _get_lsa_barrier_handle_dtype_offsets()

cdef class LsaBarrierHandle:
    """Empty-initialize an instance of `mcclLsaBarrierHandle_t`.


    .. seealso:: `mcclLsaBarrierHandle_t`
    """
    cdef:
        mcclLsaBarrierHandle_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclLsaBarrierHandle_t *>calloc(1, sizeof(mcclLsaBarrierHandle_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating LsaBarrierHandle")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclLsaBarrierHandle_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.LsaBarrierHandle object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef LsaBarrierHandle other_
        if not isinstance(other, LsaBarrierHandle):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclLsaBarrierHandle_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclLsaBarrierHandle_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclLsaBarrierHandle_t *>malloc(sizeof(mcclLsaBarrierHandle_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating LsaBarrierHandle")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclLsaBarrierHandle_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def buf_handle(self):
        """int: """
        return <uint32_t>(self._ptr[0].bufHandle)

    @buf_handle.setter
    def buf_handle(self, val):
        if self._readonly:
            raise ValueError("This LsaBarrierHandle instance is read-only")
        self._ptr[0].bufHandle = <mcclDevResourceHandle_t><uint32_t>val

    @property
    def n_barriers(self):
        """int: """
        return self._ptr[0].nBarriers

    @n_barriers.setter
    def n_barriers(self, val):
        if self._readonly:
            raise ValueError("This LsaBarrierHandle instance is read-only")
        self._ptr[0].nBarriers = val

    def __getstate__(self):
        raise pickle.PicklingError("Pickle not supported for LsaBarrierHandle")

    @staticmethod
    def from_buffer(buffer):
        """Create an LsaBarrierHandle instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclLsaBarrierHandle_t), LsaBarrierHandle)

    @staticmethod
    def from_data(data):
        """Create an LsaBarrierHandle instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `lsa_barrier_handle_dtype` holding the data.
        """
        return __from_data(data, "lsa_barrier_handle_dtype", lsa_barrier_handle_dtype, LsaBarrierHandle)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an LsaBarrierHandle instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef LsaBarrierHandle obj = LsaBarrierHandle.__new__(LsaBarrierHandle)
        if owner is None:
            obj._ptr = <mcclLsaBarrierHandle_t *>malloc(sizeof(mcclLsaBarrierHandle_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating LsaBarrierHandle")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclLsaBarrierHandle_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclLsaBarrierHandle_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_gin_barrier_handle_dtype_offsets():
    cdef mcclGinBarrierHandle_t pod = mcclGinBarrierHandle_t()
    return _numpy.dtype({
        'names': ['signal0', 'unused'],
        'formats': [_numpy.uint32, _numpy.uint32],
        'offsets': [
            (<intptr_t>&(pod.signal0)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.unused)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclGinBarrierHandle_t),
    })

gin_barrier_handle_dtype = _get_gin_barrier_handle_dtype_offsets()

cdef class GinBarrierHandle:
    """Empty-initialize an instance of `mcclGinBarrierHandle_t`.


    .. seealso:: `mcclGinBarrierHandle_t`
    """
    cdef:
        mcclGinBarrierHandle_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclGinBarrierHandle_t *>calloc(1, sizeof(mcclGinBarrierHandle_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating GinBarrierHandle")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclGinBarrierHandle_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.GinBarrierHandle object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef GinBarrierHandle other_
        if not isinstance(other, GinBarrierHandle):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclGinBarrierHandle_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclGinBarrierHandle_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclGinBarrierHandle_t *>malloc(sizeof(mcclGinBarrierHandle_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating GinBarrierHandle")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclGinBarrierHandle_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def signal0(self):
        """int: """
        return <uint32_t>(self._ptr[0].signal0)

    @signal0.setter
    def signal0(self, val):
        if self._readonly:
            raise ValueError("This GinBarrierHandle instance is read-only")
        self._ptr[0].signal0 = <mcclGinSignal_t><uint32_t>val

    @property
    def unused(self):
        """int: """
        return <uint32_t>(self._ptr[0].unused)

    @unused.setter
    def unused(self, val):
        if self._readonly:
            raise ValueError("This GinBarrierHandle instance is read-only")
        self._ptr[0].unused = <mcclDevResourceHandle_t><uint32_t>val

    def __getstate__(self):
        raise pickle.PicklingError("Pickle not supported for GinBarrierHandle")

    @staticmethod
    def from_buffer(buffer):
        """Create an GinBarrierHandle instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclGinBarrierHandle_t), GinBarrierHandle)

    @staticmethod
    def from_data(data):
        """Create an GinBarrierHandle instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `gin_barrier_handle_dtype` holding the data.
        """
        return __from_data(data, "gin_barrier_handle_dtype", gin_barrier_handle_dtype, GinBarrierHandle)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an GinBarrierHandle instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef GinBarrierHandle obj = GinBarrierHandle.__new__(GinBarrierHandle)
        if owner is None:
            obj._ptr = <mcclGinBarrierHandle_t *>malloc(sizeof(mcclGinBarrierHandle_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating GinBarrierHandle")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclGinBarrierHandle_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclGinBarrierHandle_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_team_requirements_dtype_offsets():
    cdef mcclTeamRequirements_t pod = mcclTeamRequirements_t()
    return _numpy.dtype({
        'names': ['next', 'team', 'multimem', 'out_multimem_handle'],
        'formats': [_numpy.intp, team_dtype, _numpy.uint8, _numpy.intp],
        'offsets': [
            (<intptr_t>&(pod.next)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.team)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.multimem)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.outMultimemHandle)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclTeamRequirements_t),
    })

team_requirements_dtype = _get_team_requirements_dtype_offsets()

cdef class TeamRequirements:
    """Empty-initialize an instance of `mcclTeamRequirements_t`.


    .. seealso:: `mcclTeamRequirements_t`
    """
    cdef:
        mcclTeamRequirements_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclTeamRequirements_t *>calloc(1, sizeof(mcclTeamRequirements_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating TeamRequirements")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclTeamRequirements_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.TeamRequirements object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef TeamRequirements other_
        if not isinstance(other, TeamRequirements):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclTeamRequirements_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclTeamRequirements_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclTeamRequirements_t *>malloc(sizeof(mcclTeamRequirements_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating TeamRequirements")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclTeamRequirements_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def team(self):
        """Team: """
        return Team.from_ptr(<intptr_t>&(self._ptr[0].team), self._readonly, self)

    @team.setter
    def team(self, val):
        if self._readonly:
            raise ValueError("This TeamRequirements instance is read-only")
        cdef Team val_ = val
        memcpy(<void *>&(self._ptr[0].team), <void *>(val_._get_ptr()), sizeof(mcclTeam_t) * 1)

    @property
    def next(self):
        """int: """
        return <intptr_t>(self._ptr[0].next)

    @next.setter
    def next(self, val):
        if self._readonly:
            raise ValueError("This TeamRequirements instance is read-only")
        self._ptr[0].next = <void *><intptr_t>val

    @property
    def multimem(self):
        """int: """
        return self._ptr[0].multimem

    @multimem.setter
    def multimem(self, val):
        if self._readonly:
            raise ValueError("This TeamRequirements instance is read-only")
        self._ptr[0].multimem = val

    @property
    def out_multimem_handle(self):
        """int: """
        return <intptr_t>(self._ptr[0].outMultimemHandle)

    @out_multimem_handle.setter
    def out_multimem_handle(self, val):
        if self._readonly:
            raise ValueError("This TeamRequirements instance is read-only")
        self._ptr[0].outMultimemHandle = <mcclMultimemHandle_t*><intptr_t>val

    def __getstate__(self):
        raise pickle.PicklingError("Pickle not supported for TeamRequirements")

    @staticmethod
    def from_buffer(buffer):
        """Create an TeamRequirements instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclTeamRequirements_t), TeamRequirements)

    @staticmethod
    def from_data(data):
        """Create an TeamRequirements instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `team_requirements_dtype` holding the data.
        """
        return __from_data(data, "team_requirements_dtype", team_requirements_dtype, TeamRequirements)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an TeamRequirements instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef TeamRequirements obj = TeamRequirements.__new__(TeamRequirements)
        if owner is None:
            obj._ptr = <mcclTeamRequirements_t *>malloc(sizeof(mcclTeamRequirements_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating TeamRequirements")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclTeamRequirements_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclTeamRequirements_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_dev_comm_dtype_offsets():
    cdef mcclDevComm_t pod = mcclDevComm_t()
    return _numpy.dtype({
        'names': ['rank', 'n_ranks', 'n_ranks_rcp32', 'lsa_rank', 'lsa_size', 'lsa_size_rcp32', 'window_table', 'resource_window', 'resource_window_inlined', 'lsa_multimem', 'lsa_barrier', 'rail_gin_barrier', 'gin_connection_count', 'gin_net_device_types', 'gin_handles', 'gin_signal_base', 'gin_signal_count', 'gin_counter_base', 'gin_counter_count', 'gin_signal_shadows', 'gin_context_count', 'gin_context_base', 'gin_is_railed', 'abort_flag', 'hybrid_lsa_barrier', 'hybrid_rail_gin_barrier', 'world_gin_barrier'],
        'formats': [_numpy.int32, _numpy.int32, _numpy.uint32, _numpy.int32, _numpy.int32, _numpy.uint32, _numpy.intp, _numpy.intp, window_vidmem_dtype, multimem_handle_dtype, lsa_barrier_handle_dtype, gin_barrier_handle_dtype, _numpy.uint8, (_numpy.uint8, 4), (_numpy.int64, 4), _numpy.uint32, _numpy.int32, _numpy.uint32, _numpy.int32, _numpy.intp, _numpy.uint32, _numpy.uint32, _numpy.uint8, _numpy.intp, lsa_barrier_handle_dtype, gin_barrier_handle_dtype, gin_barrier_handle_dtype],
        'offsets': [
            (<intptr_t>&(pod.rank)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.nRanks)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.nRanks_rcp32)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaRank)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaSize)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaSize_rcp32)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.windowTable)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.resourceWindow)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.resourceWindow_inlined)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaMultimem)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaBarrier)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.railGinBarrier)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginConnectionCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginNetDeviceTypes)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginHandles)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginSignalBase)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginSignalCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginCounterBase)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginCounterCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginSignalShadows)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginContextCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginContextBase)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginIsRailed)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.abortFlag)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.hybridLsaBarrier)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.hybridRailGinBarrier)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.worldGinBarrier)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclDevComm_t),
    })

dev_comm_dtype = _get_dev_comm_dtype_offsets()

cdef class DevComm:
    """Empty-initialize an instance of `mcclDevComm_t`.


    .. seealso:: `mcclDevComm_t`
    """
    cdef:
        mcclDevComm_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclDevComm_t *>calloc(1, sizeof(mcclDevComm_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating DevComm")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclDevComm_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.DevComm object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef DevComm other_
        if not isinstance(other, DevComm):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclDevComm_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclDevComm_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclDevComm_t *>malloc(sizeof(mcclDevComm_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating DevComm")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclDevComm_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def resource_window_inlined(self):
        """Window_vidmem: """
        return Window_vidmem.from_ptr(<intptr_t>&(self._ptr[0].resourceWindow_inlined), self._readonly, self)

    @resource_window_inlined.setter
    def resource_window_inlined(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        cdef Window_vidmem val_ = val
        memcpy(<void *>&(self._ptr[0].resourceWindow_inlined), <void *>(val_._get_ptr()), sizeof(mcclWindow_vidmem_t) * 1)

    @property
    def lsa_multimem(self):
        """MultimemHandle: """
        return MultimemHandle.from_ptr(<intptr_t>&(self._ptr[0].lsaMultimem), self._readonly, self)

    @lsa_multimem.setter
    def lsa_multimem(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        cdef MultimemHandle val_ = val
        memcpy(<void *>&(self._ptr[0].lsaMultimem), <void *>(val_._get_ptr()), sizeof(mcclMultimemHandle_t) * 1)

    @property
    def lsa_barrier(self):
        """LsaBarrierHandle: """
        return LsaBarrierHandle.from_ptr(<intptr_t>&(self._ptr[0].lsaBarrier), self._readonly, self)

    @lsa_barrier.setter
    def lsa_barrier(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        cdef LsaBarrierHandle val_ = val
        memcpy(<void *>&(self._ptr[0].lsaBarrier), <void *>(val_._get_ptr()), sizeof(mcclLsaBarrierHandle_t) * 1)

    @property
    def rail_gin_barrier(self):
        """GinBarrierHandle: """
        return GinBarrierHandle.from_ptr(<intptr_t>&(self._ptr[0].railGinBarrier), self._readonly, self)

    @rail_gin_barrier.setter
    def rail_gin_barrier(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        cdef GinBarrierHandle val_ = val
        memcpy(<void *>&(self._ptr[0].railGinBarrier), <void *>(val_._get_ptr()), sizeof(mcclGinBarrierHandle_t) * 1)

    @property
    def hybrid_lsa_barrier(self):
        """LsaBarrierHandle: """
        return LsaBarrierHandle.from_ptr(<intptr_t>&(self._ptr[0].hybridLsaBarrier), self._readonly, self)

    @hybrid_lsa_barrier.setter
    def hybrid_lsa_barrier(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        cdef LsaBarrierHandle val_ = val
        memcpy(<void *>&(self._ptr[0].hybridLsaBarrier), <void *>(val_._get_ptr()), sizeof(mcclLsaBarrierHandle_t) * 1)

    @property
    def hybrid_rail_gin_barrier(self):
        """GinBarrierHandle: """
        return GinBarrierHandle.from_ptr(<intptr_t>&(self._ptr[0].hybridRailGinBarrier), self._readonly, self)

    @hybrid_rail_gin_barrier.setter
    def hybrid_rail_gin_barrier(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        cdef GinBarrierHandle val_ = val
        memcpy(<void *>&(self._ptr[0].hybridRailGinBarrier), <void *>(val_._get_ptr()), sizeof(mcclGinBarrierHandle_t) * 1)

    @property
    def world_gin_barrier(self):
        """GinBarrierHandle: """
        return GinBarrierHandle.from_ptr(<intptr_t>&(self._ptr[0].worldGinBarrier), self._readonly, self)

    @world_gin_barrier.setter
    def world_gin_barrier(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        cdef GinBarrierHandle val_ = val
        memcpy(<void *>&(self._ptr[0].worldGinBarrier), <void *>(val_._get_ptr()), sizeof(mcclGinBarrierHandle_t) * 1)

    @property
    def rank(self):
        """int: """
        return self._ptr[0].rank

    @rank.setter
    def rank(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].rank = val

    @property
    def n_ranks(self):
        """int: """
        return self._ptr[0].nRanks

    @n_ranks.setter
    def n_ranks(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].nRanks = val

    @property
    def n_ranks_rcp32(self):
        """int: """
        return self._ptr[0].nRanks_rcp32

    @n_ranks_rcp32.setter
    def n_ranks_rcp32(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].nRanks_rcp32 = val

    @property
    def lsa_rank(self):
        """int: """
        return self._ptr[0].lsaRank

    @lsa_rank.setter
    def lsa_rank(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].lsaRank = val

    @property
    def lsa_size(self):
        """int: """
        return self._ptr[0].lsaSize

    @lsa_size.setter
    def lsa_size(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].lsaSize = val

    @property
    def lsa_size_rcp32(self):
        """int: """
        return self._ptr[0].lsaSize_rcp32

    @lsa_size_rcp32.setter
    def lsa_size_rcp32(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].lsaSize_rcp32 = val

    @property
    def window_table(self):
        """int: """
        return <intptr_t>(self._ptr[0].windowTable)

    @window_table.setter
    def window_table(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].windowTable = <mcclDevCommWindowTable_t><intptr_t>val

    @property
    def resource_window(self):
        """int: """
        return <intptr_t>(self._ptr[0].resourceWindow)

    @resource_window.setter
    def resource_window(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].resourceWindow = <mcclWindow_t><intptr_t>val

    @property
    def gin_connection_count(self):
        """int: """
        return self._ptr[0].ginConnectionCount

    @gin_connection_count.setter
    def gin_connection_count(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].ginConnectionCount = val

    @property
    def gin_net_device_types(self):
        """~_numpy.uint8: (array of length 4)."""
        cdef view.array arr = view.array(shape=(4,), itemsize=sizeof(uint8_t), format="B", mode="c", allocate_buffer=False)
        arr.data = <char *>(&(self._ptr[0].ginNetDeviceTypes))
        return _numpy.asarray(arr)

    @gin_net_device_types.setter
    def gin_net_device_types(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        if len(val) != 4:
            raise ValueError(f"Expected length { 4 } for field gin_net_device_types, got {len(val)}")
        cdef view.array arr = view.array(shape=(4,), itemsize=sizeof(uint8_t), format="B", mode="c")
        arr[:] = _numpy.asarray(val, dtype=_numpy.uint8)
        memcpy(<void *>(&(self._ptr[0].ginNetDeviceTypes)), <void *>(arr.data), sizeof(uint8_t) * len(val))

    @property
    def gin_handles(self):
        """~_numpy.int64: (array of length 4)."""
        cdef view.array arr = view.array(shape=(4,), itemsize=sizeof(intptr_t), format="q", mode="c", allocate_buffer=False)
        arr.data = <char *>(&(self._ptr[0].ginHandles))
        return _numpy.asarray(arr)

    @gin_handles.setter
    def gin_handles(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        if len(val) != 4:
            raise ValueError(f"Expected length { 4 } for field gin_handles, got {len(val)}")
        cdef view.array arr = view.array(shape=(4,), itemsize=sizeof(intptr_t), format="q", mode="c")
        arr[:] = _numpy.asarray(val, dtype=_numpy.intp)
        memcpy(<void *>(&(self._ptr[0].ginHandles)), <void *>(arr.data), sizeof(intptr_t) * len(val))

    @property
    def gin_signal_base(self):
        """int: """
        return self._ptr[0].ginSignalBase

    @gin_signal_base.setter
    def gin_signal_base(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].ginSignalBase = val

    @property
    def gin_signal_count(self):
        """int: """
        return self._ptr[0].ginSignalCount

    @gin_signal_count.setter
    def gin_signal_count(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].ginSignalCount = val

    @property
    def gin_counter_base(self):
        """int: """
        return self._ptr[0].ginCounterBase

    @gin_counter_base.setter
    def gin_counter_base(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].ginCounterBase = val

    @property
    def gin_counter_count(self):
        """int: """
        return self._ptr[0].ginCounterCount

    @gin_counter_count.setter
    def gin_counter_count(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].ginCounterCount = val

    @property
    def gin_signal_shadows(self):
        """int: """
        return <intptr_t>(self._ptr[0].ginSignalShadows)

    @gin_signal_shadows.setter
    def gin_signal_shadows(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].ginSignalShadows = <uint64_t*><intptr_t>val

    @property
    def gin_context_count(self):
        """int: """
        return self._ptr[0].ginContextCount

    @gin_context_count.setter
    def gin_context_count(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].ginContextCount = val

    @property
    def gin_context_base(self):
        """int: """
        return self._ptr[0].ginContextBase

    @gin_context_base.setter
    def gin_context_base(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].ginContextBase = val

    @property
    def gin_is_railed(self):
        """int: """
        return self._ptr[0].ginIsRailed

    @gin_is_railed.setter
    def gin_is_railed(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].ginIsRailed = val

    @property
    def abort_flag(self):
        """int: """
        return <intptr_t>(self._ptr[0].abortFlag)

    @abort_flag.setter
    def abort_flag(self, val):
        if self._readonly:
            raise ValueError("This DevComm instance is read-only")
        self._ptr[0].abortFlag = <uint32_t*><intptr_t>val

    def __getstate__(self):
        raise pickle.PicklingError("Pickle not supported for DevComm")

    @staticmethod
    def from_buffer(buffer):
        """Create an DevComm instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclDevComm_t), DevComm)

    @staticmethod
    def from_data(data):
        """Create an DevComm instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `dev_comm_dtype` holding the data.
        """
        return __from_data(data, "dev_comm_dtype", dev_comm_dtype, DevComm)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an DevComm instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef DevComm obj = DevComm.__new__(DevComm)
        if owner is None:
            obj._ptr = <mcclDevComm_t *>malloc(sizeof(mcclDevComm_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating DevComm")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclDevComm_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclDevComm_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_dev_comm_requirements_dtype_offsets():
    cdef mcclDevCommRequirements_t pod = mcclDevCommRequirements_t()
    return _numpy.dtype({
        'names': ['size_', 'magic', 'version', 'resource_requirements_list', 'team_requirements_list', 'lsa_multimem', 'barrier_count', 'lsa_barrier_count', 'rail_gin_barrier_count', 'lsa_ll_a2a_block_count', 'lsa_ll_a2a_slot_count', 'gin_force_enable', 'gin_context_count', 'gin_signal_count', 'gin_counter_count', 'gin_connection_type', 'gin_exclusive_contexts', 'gin_queue_depth', 'gin_traffic_class', 'world_gin_barrier_count', 'gin_strong_signals_required', 'gin_va_signals_required', 'gin_custom_stride', 'gin_cft_required'],
        'formats': [_numpy.uint64, _numpy.uint32, _numpy.uint32, _numpy.intp, _numpy.intp, _numpy.uint8, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.uint8, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.uint8, _numpy.int32, _numpy.int32, _numpy.int32, _numpy.uint8, _numpy.uint8, _numpy.int32, _numpy.uint8],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.magic)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.version)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.resourceRequirementsList)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.teamRequirementsList)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaMultimem)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.barrierCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaBarrierCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.railGinBarrierCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaLLA2ABlockCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.lsaLLA2ASlotCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginForceEnable)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginContextCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginSignalCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginCounterCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginConnectionType)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginExclusiveContexts)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginQueueDepth)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginTrafficClass)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.worldGinBarrierCount)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginStrongSignalsRequired)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginVASignalsRequired)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginCustomStride)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ginCFTRequired)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(mcclDevCommRequirements_t),
    })

dev_comm_requirements_dtype = _get_dev_comm_requirements_dtype_offsets()

cdef class DevCommRequirements:
    """Empty-initialize an instance of `mcclDevCommRequirements_t`.


    .. seealso:: `mcclDevCommRequirements_t`
    """
    cdef:
        mcclDevCommRequirements_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <mcclDevCommRequirements_t *>calloc(1, sizeof(mcclDevCommRequirements_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating DevCommRequirements")
        self._owner = None
        self._owned = True
        self._readonly = False

    def __dealloc__(self):
        cdef mcclDevCommRequirements_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            free(ptr)

    def __repr__(self):
        return f"<{__name__}.DevCommRequirements object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef DevCommRequirements other_
        if not isinstance(other, DevCommRequirements):
            return False
        other_ = other
        return (memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(mcclDevCommRequirements_t)) == 0)

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        __getbuffer(self, buffer, <void *>self._ptr, sizeof(mcclDevCommRequirements_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            if self._ptr != NULL and self._owned:
                free(self._ptr)
            self._ptr = <mcclDevCommRequirements_t *>malloc(sizeof(mcclDevCommRequirements_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating DevCommRequirements")
            memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(mcclDevCommRequirements_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def size_(self):
        """int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].size = val

    @property
    def magic(self):
        """int: """
        return self._ptr[0].magic

    @magic.setter
    def magic(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].magic = val

    @property
    def version(self):
        """int: """
        return self._ptr[0].version

    @version.setter
    def version(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].version = val

    @property
    def resource_requirements_list(self):
        """int: """
        return <intptr_t>(self._ptr[0].resourceRequirementsList)

    @resource_requirements_list.setter
    def resource_requirements_list(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].resourceRequirementsList = <mcclDevResourceRequirements_t*><intptr_t>val

    @property
    def team_requirements_list(self):
        """int: """
        return <intptr_t>(self._ptr[0].teamRequirementsList)

    @team_requirements_list.setter
    def team_requirements_list(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].teamRequirementsList = <mcclTeamRequirements_t*><intptr_t>val

    @property
    def lsa_multimem(self):
        """int: """
        return self._ptr[0].lsaMultimem

    @lsa_multimem.setter
    def lsa_multimem(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].lsaMultimem = val

    @property
    def barrier_count(self):
        """int: """
        return self._ptr[0].barrierCount

    @barrier_count.setter
    def barrier_count(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].barrierCount = val

    @property
    def lsa_barrier_count(self):
        """int: """
        return self._ptr[0].lsaBarrierCount

    @lsa_barrier_count.setter
    def lsa_barrier_count(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].lsaBarrierCount = val

    @property
    def rail_gin_barrier_count(self):
        """int: """
        return self._ptr[0].railGinBarrierCount

    @rail_gin_barrier_count.setter
    def rail_gin_barrier_count(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].railGinBarrierCount = val

    @property
    def lsa_ll_a2a_block_count(self):
        """int: """
        return self._ptr[0].lsaLLA2ABlockCount

    @lsa_ll_a2a_block_count.setter
    def lsa_ll_a2a_block_count(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].lsaLLA2ABlockCount = val

    @property
    def lsa_ll_a2a_slot_count(self):
        """int: """
        return self._ptr[0].lsaLLA2ASlotCount

    @lsa_ll_a2a_slot_count.setter
    def lsa_ll_a2a_slot_count(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].lsaLLA2ASlotCount = val

    @property
    def gin_force_enable(self):
        """int: """
        return self._ptr[0].ginForceEnable

    @gin_force_enable.setter
    def gin_force_enable(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginForceEnable = val

    @property
    def gin_context_count(self):
        """int: """
        return self._ptr[0].ginContextCount

    @gin_context_count.setter
    def gin_context_count(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginContextCount = val

    @property
    def gin_signal_count(self):
        """int: """
        return self._ptr[0].ginSignalCount

    @gin_signal_count.setter
    def gin_signal_count(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginSignalCount = val

    @property
    def gin_counter_count(self):
        """int: """
        return self._ptr[0].ginCounterCount

    @gin_counter_count.setter
    def gin_counter_count(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginCounterCount = val

    @property
    def gin_connection_type(self):
        """int: """
        return <int>(self._ptr[0].ginConnectionType)

    @gin_connection_type.setter
    def gin_connection_type(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginConnectionType = <mcclGinConnectionType_t><int>val

    @property
    def gin_exclusive_contexts(self):
        """int: """
        return self._ptr[0].ginExclusiveContexts

    @gin_exclusive_contexts.setter
    def gin_exclusive_contexts(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginExclusiveContexts = val

    @property
    def gin_queue_depth(self):
        """int: """
        return self._ptr[0].ginQueueDepth

    @gin_queue_depth.setter
    def gin_queue_depth(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginQueueDepth = val

    @property
    def gin_traffic_class(self):
        """int: """
        return self._ptr[0].ginTrafficClass

    @gin_traffic_class.setter
    def gin_traffic_class(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginTrafficClass = val

    @property
    def world_gin_barrier_count(self):
        """int: """
        return self._ptr[0].worldGinBarrierCount

    @world_gin_barrier_count.setter
    def world_gin_barrier_count(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].worldGinBarrierCount = val

    @property
    def gin_strong_signals_required(self):
        """int: """
        return self._ptr[0].ginStrongSignalsRequired

    @gin_strong_signals_required.setter
    def gin_strong_signals_required(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginStrongSignalsRequired = val

    @property
    def gin_va_signals_required(self):
        """int: """
        return self._ptr[0].ginVASignalsRequired

    @gin_va_signals_required.setter
    def gin_va_signals_required(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginVASignalsRequired = val

    @property
    def gin_custom_stride(self):
        """int: """
        return self._ptr[0].ginCustomStride

    @gin_custom_stride.setter
    def gin_custom_stride(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginCustomStride = val

    @property
    def gin_cft_required(self):
        """int: """
        return self._ptr[0].ginCFTRequired

    @gin_cft_required.setter
    def gin_cft_required(self, val):
        if self._readonly:
            raise ValueError("This DevCommRequirements instance is read-only")
        self._ptr[0].ginCFTRequired = val

    def __getstate__(self):
        raise pickle.PicklingError("Pickle not supported for DevCommRequirements")

    @staticmethod
    def from_buffer(buffer):
        """Create an DevCommRequirements instance with the memory from the given buffer."""
        return __from_buffer(buffer, sizeof(mcclDevCommRequirements_t), DevCommRequirements)

    @staticmethod
    def from_data(data):
        """Create an DevCommRequirements instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `dev_comm_requirements_dtype` holding the data.
        """
        return __from_data(data, "dev_comm_requirements_dtype", dev_comm_requirements_dtype, DevCommRequirements)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an DevCommRequirements instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef DevCommRequirements obj = DevCommRequirements.__new__(DevCommRequirements)
        if owner is None:
            obj._ptr = <mcclDevCommRequirements_t *>malloc(sizeof(mcclDevCommRequirements_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating DevCommRequirements")
            memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(mcclDevCommRequirements_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <mcclDevCommRequirements_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj



###############################################################################
# Enum
###############################################################################

class Result(_IntEnum):
    """
    See `mcclResult_t`.
    """
    Success = mcclSuccess
    UnhandledMusaError = mcclUnhandledMusaError
    SystemError = mcclSystemError
    InternalError = mcclInternalError
    InvalidArgument = mcclInvalidArgument
    InvalidUsage = mcclInvalidUsage
    RemoteError = mcclRemoteError
    InProgress = mcclInProgress
    Timeout = mcclTimeout
    NumResults = mcclNumResults

class CommMemStat(_IntEnum):
    """
    See `mcclCommMemStat_t`.
    """
    GpuMemSuspend = mcclStatGpuMemSuspend
    GpuMemSuspended = mcclStatGpuMemSuspended
    GpuMemPersist = mcclStatGpuMemPersist
    GpuMemTotal = mcclStatGpuMemTotal

class RedOp_dummy(_IntEnum):
    """
    See `mcclRedOp_dummy_t`.
    """
    NumOps_dummy = mcclNumOps_dummy

class RedOp(_IntEnum):
    """
    See `mcclRedOp_t`.
    """
    Sum = mcclSum
    Prod = mcclProd
    Max = mcclMax
    Min = mcclMin
    Avg = mcclAvg
    NumOps = mcclNumOps
    MaxRedOp = mcclMaxRedOp

class DataType(_IntEnum):
    """
    See `mcclDataType_t`.
    """
    Int8 = mcclInt8
    Char = mcclChar
    Uint8 = mcclUint8
    Int32 = mcclInt32
    Int = mcclInt
    Uint32 = mcclUint32
    Int64 = mcclInt64
    Uint64 = mcclUint64
    Float16 = mcclFloat16
    Half = mcclHalf
    Float32 = mcclFloat32
    Float = mcclFloat
    Float64 = mcclFloat64
    Double = mcclDouble
    Bfloat16 = mcclBfloat16
    Float8e4m3 = mcclFloat8e4m3
    Float8e5m2 = mcclFloat8e5m2
    NumTypes = mcclNumTypes

class ScalarResidence(_IntEnum):
    """
    See `mcclScalarResidence_t`.
    """
    Device = mcclScalarDevice
    HostImmediate = mcclScalarHostImmediate

class GinType(_IntEnum):
    """
    See `mcclGinType_t`.
    """
    NONE = MCCL_GIN_TYPE_NONE
    PROXY = MCCL_GIN_TYPE_PROXY
    GDAKI = MCCL_GIN_TYPE_GDAKI

class GinConnectionType(_IntEnum):
    """
    See `mcclGinConnectionType_t`.
    """
    NONE = MCCL_GIN_CONNECTION_NONE
    FULL = MCCL_GIN_CONNECTION_FULL
    RAIL = MCCL_GIN_CONNECTION_RAIL


###############################################################################
# Error handling
###############################################################################

class MCCLError(Exception):

    def __init__(self, status):
        self.status = status
        s = Result(status)
        cdef str err = f"{s.name} ({s.value}): {get_error_string(status)}"
        super(MCCLError, self).__init__(err)

    def __reduce__(self):
        return (type(self), (self.status,))


@cython.profile(False)
cpdef inline check_status(int status):
    if status != Result.Success and status != Result.InProgress:
        raise MCCLError(status)


###############################################################################
# Wrapper functions
###############################################################################

cpdef intptr_t mem_alloc(size_t size) except?  0:
    cdef void* ptr
    with nogil:
        __status__ = mcclMemAlloc(&ptr, size)
    check_status(__status__)
    return <intptr_t>ptr


cpdef mem_free(intptr_t ptr):
    with nogil:
        __status__ = mcclMemFree(<void*>ptr)
    check_status(__status__)


cpdef int get_version() except?  -1:
    cdef int version
    with nogil:
        __status__ = mcclGetVersion(&version)
    check_status(__status__)
    return version


cpdef get_unique_id(intptr_t unique_id):
    with nogil:
        __status__ = mcclGetUniqueId(<mcclUniqueId*>unique_id)
    check_status(__status__)


cpdef intptr_t comm_init_rank_config(int nranks, comm_id, int rank, intptr_t config) except?  0:
    cdef void* _comm_id_ = get_buffer_pointer(comm_id, -1, readonly=False)
    cdef Comm comm
    with nogil:
        __status__ = mcclCommInitRankConfig(&comm, nranks, (<mcclUniqueId*>(_comm_id_))[0], rank, <mcclConfig_t*>config)
    check_status(__status__)
    return <intptr_t>comm


cpdef intptr_t comm_init_rank(int nranks, comm_id, int rank) except?  0:
    cdef void* _comm_id_ = get_buffer_pointer(comm_id, -1, readonly=False)
    cdef Comm comm
    with nogil:
        __status__ = mcclCommInitRank(&comm, nranks, (<mcclUniqueId*>(_comm_id_))[0], rank)
    check_status(__status__)
    return <intptr_t>comm


cpdef object comm_init_all(int ndev, devlist):
    cdef nullable_unique_ptr[ vector[int] ] _devlist_
    get_resource_ptr[int](_devlist_, devlist, <int*>NULL)
    if ndev == 0:
        return view.array(shape=(1,), itemsize=sizeof(intptr_t), format="q", mode="c")[:0]
    cdef view.array comm = view.array(shape=(ndev,), itemsize=sizeof(intptr_t), format="q", mode="c")
    cdef intptr_t *comm_ptr = <intptr_t *>(comm.data)
    with nogil:
        __status__ = mcclCommInitAll(<mcclComm_t*>comm_ptr, ndev, <const int*>(_devlist_.data()))
    check_status(__status__)
    return comm


cpdef comm_finalize(intptr_t comm):
    with nogil:
        __status__ = mcclCommFinalize(<Comm>comm)
    check_status(__status__)


cpdef comm_destroy(intptr_t comm):
    with nogil:
        __status__ = mcclCommDestroy(<Comm>comm)
    check_status(__status__)


cpdef comm_abort(intptr_t comm):
    with nogil:
        __status__ = mcclCommAbort(<Comm>comm)
    check_status(__status__)


cpdef comm_revoke(intptr_t comm, int revoke_flags):
    with nogil:
        __status__ = mcclCommRevoke(<Comm>comm, revoke_flags)
    check_status(__status__)


cpdef intptr_t comm_split(intptr_t comm, int color, int key, intptr_t config) except?  0:
    cdef Comm newcomm
    with nogil:
        __status__ = mcclCommSplit(<Comm>comm, color, key, &newcomm, <mcclConfig_t*>config)
    check_status(__status__)
    return <intptr_t>newcomm


cpdef intptr_t comm_shrink(intptr_t comm, exclude_ranks_list, int exclude_ranks_count, intptr_t config, int shrink_flags) except?  0:
    cdef nullable_unique_ptr[ vector[int] ] _exclude_ranks_list_
    get_resource_ptr[int](_exclude_ranks_list_, exclude_ranks_list, <int*>NULL)
    cdef Comm newcomm
    with nogil:
        __status__ = mcclCommShrink(<Comm>comm, <int*>(_exclude_ranks_list_.data()), exclude_ranks_count, &newcomm, <mcclConfig_t*>config, shrink_flags)
    check_status(__status__)
    return <intptr_t>newcomm


cpdef comm_get_unique_id(intptr_t comm, intptr_t unique_id):
    with nogil:
        __status__ = mcclCommGetUniqueId(<Comm>comm, <mcclUniqueId*>unique_id)
    check_status(__status__)


cpdef intptr_t comm_grow(intptr_t comm, int n_ranks, intptr_t unique_id, int rank, intptr_t config) except?  0:
    cdef Comm newcomm
    with nogil:
        __status__ = mcclCommGrow(<Comm>comm, n_ranks, <const mcclUniqueId*>unique_id, rank, &newcomm, <mcclConfig_t*>config)
    check_status(__status__)
    return <intptr_t>newcomm


cpdef intptr_t comm_init_rank_scalable(int nranks, int myrank, int n_id, comm_ids, intptr_t config) except?  0:
    cdef void* _comm_ids_ = get_buffer_pointer(comm_ids, -1, readonly=False)
    cdef Comm newcomm
    with nogil:
        __status__ = mcclCommInitRankScalable(&newcomm, nranks, myrank, n_id, <mcclUniqueId*>_comm_ids_, <mcclConfig_t*>config)
    check_status(__status__)
    return <intptr_t>newcomm


cpdef str get_error_string(int result):
    cdef bytes _output_
    _output_ = mcclGetErrorString(<_Result>result)
    return _output_.decode()


cpdef str get_last_error(intptr_t comm):
    cdef bytes _output_
    _output_ = mcclGetLastError(<Comm>comm)
    return _output_.decode()


cpdef int comm_get_async_error(intptr_t comm) except?  -1:
    cdef _Result async_error
    with nogil:
        __status__ = mcclCommGetAsyncError(<Comm>comm, &async_error)
    check_status(__status__)
    return <int>async_error


cpdef int comm_count(intptr_t comm) except?  -1:
    cdef int count
    with nogil:
        __status__ = mcclCommCount(<const Comm>comm, &count)
    check_status(__status__)
    return count


cpdef int comm_musa_device(intptr_t comm) except?  -1:
    cdef int device
    with nogil:
        __status__ = mcclCommMusaDevice(<const Comm>comm, &device)
    check_status(__status__)
    return device


cpdef int comm_user_rank(intptr_t comm) except?  -1:
    cdef int rank
    with nogil:
        __status__ = mcclCommUserRank(<const Comm>comm, &rank)
    check_status(__status__)
    return rank


cpdef intptr_t comm_register(intptr_t comm, intptr_t buff, size_t size) except?  0:
    cdef void* handle
    with nogil:
        __status__ = mcclCommRegister(<const Comm>comm, <void*>buff, size, &handle)
    check_status(__status__)
    return <intptr_t>handle


cpdef comm_deregister(intptr_t comm, intptr_t handle):
    with nogil:
        __status__ = mcclCommDeregister(<const Comm>comm, <void*>handle)
    check_status(__status__)


cpdef comm_suspend(intptr_t comm, int flags):
    with nogil:
        __status__ = mcclCommSuspend(<Comm>comm, flags)
    check_status(__status__)


cpdef comm_resume(intptr_t comm):
    with nogil:
        __status__ = mcclCommResume(<Comm>comm)
    check_status(__status__)


cpdef uint64_t comm_mem_stats(intptr_t comm, int stat) except?  -1:
    cdef uint64_t value
    with nogil:
        __status__ = mcclCommMemStats(<Comm>comm, <_CommMemStat>stat, &value)
    check_status(__status__)
    return value


cpdef intptr_t comm_window_register(intptr_t comm, intptr_t buff, size_t size, int win_flags) except?  0:
    cdef Window win
    with nogil:
        __status__ = mcclCommWindowRegister(<Comm>comm, <void*>buff, size, &win, win_flags)
    check_status(__status__)
    return <intptr_t>win


cpdef comm_window_deregister(intptr_t comm, intptr_t win):
    with nogil:
        __status__ = mcclCommWindowDeregister(<Comm>comm, <Window>win)
    check_status(__status__)


cpdef intptr_t win_get_user_ptr(intptr_t comm, intptr_t win) except?  0:
    cdef void* out_user_ptr
    with nogil:
        __status__ = mcclWinGetUserPtr(<Comm>comm, <Window>win, &out_user_ptr)
    check_status(__status__)
    return <intptr_t>out_user_ptr


cpdef int red_op_create_pre_mul_sum(intptr_t scalar, int datatype, int residence, intptr_t comm) except?  -1:
    cdef _RedOp op
    with nogil:
        __status__ = mcclRedOpCreatePreMulSum(&op, <void*>scalar, <_DataType>datatype, <_ScalarResidence>residence, <Comm>comm)
    check_status(__status__)
    return <int>op


cpdef red_op_destroy(int op, intptr_t comm):
    with nogil:
        __status__ = mcclRedOpDestroy(<_RedOp>op, <Comm>comm)
    check_status(__status__)


cpdef reduce(intptr_t sendbuff, intptr_t recvbuff, size_t count, int datatype, int op, int root, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclReduce(<const void*>sendbuff, <void*>recvbuff, count, <_DataType>datatype, <_RedOp>op, root, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef bcast(intptr_t buff, size_t count, int datatype, int root, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclBcast(<void*>buff, count, <_DataType>datatype, root, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef broadcast(intptr_t sendbuff, intptr_t recvbuff, size_t count, int datatype, int root, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclBroadcast(<const void*>sendbuff, <void*>recvbuff, count, <_DataType>datatype, root, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef all_reduce(intptr_t sendbuff, intptr_t recvbuff, size_t count, int datatype, int op, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclAllReduce(<const void*>sendbuff, <void*>recvbuff, count, <_DataType>datatype, <_RedOp>op, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef reduce_scatter(intptr_t sendbuff, intptr_t recvbuff, size_t recvcount, int datatype, int op, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclReduceScatter(<const void*>sendbuff, <void*>recvbuff, recvcount, <_DataType>datatype, <_RedOp>op, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef all_gather(intptr_t sendbuff, intptr_t recvbuff, size_t sendcount, int datatype, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclAllGather(<const void*>sendbuff, <void*>recvbuff, sendcount, <_DataType>datatype, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef allto_all(intptr_t sendbuff, intptr_t recvbuff, size_t count, int datatype, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclAlltoAll(<const void*>sendbuff, <void*>recvbuff, count, <_DataType>datatype, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef gather(intptr_t sendbuff, intptr_t recvbuff, size_t count, int datatype, int root, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclGather(<const void*>sendbuff, <void*>recvbuff, count, <_DataType>datatype, root, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef scatter(intptr_t sendbuff, intptr_t recvbuff, size_t count, int datatype, int root, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclScatter(<const void*>sendbuff, <void*>recvbuff, count, <_DataType>datatype, root, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef send(intptr_t sendbuff, size_t count, int datatype, int peer, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclSend(<const void*>sendbuff, count, <_DataType>datatype, peer, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef recv(intptr_t recvbuff, size_t count, int datatype, int peer, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclRecv(<void*>recvbuff, count, <_DataType>datatype, peer, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef put_signal(intptr_t localbuff, size_t count, int datatype, int peer, intptr_t peer_win, size_t peer_win_offset, int sig_idx, int ctx, unsigned int flags, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclPutSignal(<const void*>localbuff, count, <_DataType>datatype, peer, <Window>peer_win, peer_win_offset, sig_idx, ctx, flags, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef signal(int peer, int sig_idx, int ctx, unsigned int flags, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclSignal(peer, sig_idx, ctx, flags, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef wait_signal(int n_desc, intptr_t signal_descs, intptr_t comm, intptr_t stream):
    with nogil:
        __status__ = mcclWaitSignal(n_desc, <mcclWaitSignalDesc_t*>signal_descs, <Comm>comm, <Stream>stream)
    check_status(__status__)


cpdef group_start():
    with nogil:
        __status__ = mcclGroupStart()
    check_status(__status__)


cpdef group_end():
    with nogil:
        __status__ = mcclGroupEnd()
    check_status(__status__)


cpdef group_simulate_end(intptr_t sim_info):
    with nogil:
        __status__ = mcclGroupSimulateEnd(<mcclSimInfo_t*>sim_info)
    check_status(__status__)


cpdef comm_query_properties(intptr_t comm, intptr_t props):
    with nogil:
        __status__ = mcclCommQueryProperties(<Comm>comm, <mcclCommProperties_t*>props)
    check_status(__status__)


cpdef dev_comm_create(intptr_t comm, intptr_t reqs, intptr_t out_dev_comm):
    with nogil:
        __status__ = mcclDevCommCreate(<Comm>comm, <const mcclDevCommRequirements_t*>reqs, <mcclDevComm_t*>out_dev_comm)
    check_status(__status__)


cpdef dev_comm_destroy(intptr_t comm, intptr_t dev_comm):
    with nogil:
        __status__ = mcclDevCommDestroy(<Comm>comm, <const mcclDevComm_t*>dev_comm)
    check_status(__status__)


cpdef intptr_t get_lsa_multimem_device_pointer(intptr_t window, size_t offset) except?  0:
    cdef void* out_ptr
    with nogil:
        __status__ = mcclGetLsaMultimemDevicePointer(<Window>window, offset, &out_ptr)
    check_status(__status__)
    return <intptr_t>out_ptr


cpdef intptr_t get_lsa_device_pointer(intptr_t window, size_t offset, int lsa_rank) except?  0:
    cdef void* out_ptr
    with nogil:
        __status__ = mcclGetLsaDevicePointer(<Window>window, offset, lsa_rank, &out_ptr)
    check_status(__status__)
    return <intptr_t>out_ptr


cpdef intptr_t get_peer_device_pointer(intptr_t window, size_t offset, int peer) except?  0:
    cdef void* out_ptr
    with nogil:
        __status__ = mcclGetPeerDevicePointer(<Window>window, offset, peer, &out_ptr)
    check_status(__status__)
    return <intptr_t>out_ptr
