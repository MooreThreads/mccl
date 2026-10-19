#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 2.30.0. Do not modify it directly.

from libc.stdint cimport intptr_t, uintptr_t

import os
import threading

from .utils import FunctionNotFoundError, NotSupportedError


###############################################################################
# Extern
###############################################################################

# You must 'from .utils import NotSupportedError' before using this template

cdef extern from "<dlfcn.h>" nogil:
    void* dlopen(const char*, int)
    char* dlerror()
    void* dlsym(void*, const char*)
    int dlclose(void*)

    enum:
        RTLD_LAZY
        RTLD_NOW
        RTLD_GLOBAL
        RTLD_LOCAL

    const void* RTLD_DEFAULT 'RTLD_DEFAULT'

###############################################################################
# Wrapper init
###############################################################################

cdef object __symbol_lock = threading.Lock()
cdef bint __py_mccl_init = False

cdef void* __mcclMemAlloc = NULL
cdef void* __mcclMemFree = NULL
cdef void* __mcclGetVersion = NULL
cdef void* __mcclGetUniqueId = NULL
cdef void* __mcclCommInitRankConfig = NULL
cdef void* __mcclCommInitRank = NULL
cdef void* __mcclCommInitAll = NULL
cdef void* __mcclCommFinalize = NULL
cdef void* __mcclCommDestroy = NULL
cdef void* __mcclCommAbort = NULL
cdef void* __mcclCommRevoke = NULL
cdef void* __mcclCommSplit = NULL
cdef void* __mcclCommShrink = NULL
cdef void* __mcclCommGetUniqueId = NULL
cdef void* __mcclCommGrow = NULL
cdef void* __mcclCommInitRankScalable = NULL
cdef void* __mcclGetErrorString = NULL
cdef void* __mcclGetLastError = NULL
cdef void* __mcclCommGetAsyncError = NULL
cdef void* __mcclCommCount = NULL
cdef void* __mcclCommMusaDevice = NULL
cdef void* __mcclCommUserRank = NULL
cdef void* __mcclCommRegister = NULL
cdef void* __mcclCommDeregister = NULL
cdef void* __mcclCommSuspend = NULL
cdef void* __mcclCommResume = NULL
cdef void* __mcclCommMemStats = NULL
cdef void* __mcclCommWindowRegister = NULL
cdef void* __mcclCommWindowDeregister = NULL
cdef void* __mcclWinGetUserPtr = NULL
cdef void* __mcclRedOpCreatePreMulSum = NULL
cdef void* __mcclRedOpDestroy = NULL
cdef void* __mcclReduce = NULL
cdef void* __mcclBcast = NULL
cdef void* __mcclBroadcast = NULL
cdef void* __mcclAllReduce = NULL
cdef void* __mcclReduceScatter = NULL
cdef void* __mcclAllGather = NULL
cdef void* __mcclAlltoAll = NULL
cdef void* __mcclGather = NULL
cdef void* __mcclScatter = NULL
cdef void* __mcclSend = NULL
cdef void* __mcclRecv = NULL
cdef void* __mcclPutSignal = NULL
cdef void* __mcclSignal = NULL
cdef void* __mcclWaitSignal = NULL
cdef void* __mcclGroupStart = NULL
cdef void* __mcclGroupEnd = NULL
cdef void* __mcclGroupSimulateEnd = NULL
cdef void* __mcclCommQueryProperties = NULL
cdef void* __mcclDevCommCreate = NULL
cdef void* __mcclDevCommDestroy = NULL
cdef void* __mcclGetLsaMultimemDevicePointer = NULL
cdef void* __mcclGetLsaDevicePointer = NULL
cdef void* __mcclGetPeerDevicePointer = NULL


cdef void* load_library() except * with gil:
    cdef void* handle = NULL
    candidates = []
    for env_name in ("MCCL_LIBRARY",):
        value = os.environ.get(env_name)
        if value:
            candidates.append(value)
    for env_name in ("MCCL_HOME",):
        value = os.environ.get(env_name)
        if value:
            candidates.append(os.path.join(value, "lib", "libmccl.so"))
            candidates.append(os.path.join(value, "lib64", "libmccl.so"))
    candidates.extend(["libmccl.so", "libmccl.so.2"])

    for candidate in candidates:
        handle = dlopen(candidate.encode(), RTLD_LAZY | RTLD_GLOBAL)
        if handle != NULL:
            return handle

    err_msg = dlerror()
    if err_msg != NULL:
        raise NotSupportedError(f'libmccl.so is not found ({err_msg.decode()})')
    raise NotSupportedError('libmccl.so is not found')


cdef int _check_or_init_mccl() nogil except -1:
    global __py_mccl_init
    if __py_mccl_init:
        return 0

    cdef void* handle = NULL

    with gil, __symbol_lock:
        # Recheck the flag after obtaining the locks
        if __py_mccl_init:
            return 0

        # Load function
        global __mcclMemAlloc
        __mcclMemAlloc = dlsym(RTLD_DEFAULT, 'mcclMemAlloc')
        if __mcclMemAlloc == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclMemAlloc = dlsym(handle, 'mcclMemAlloc')

        global __mcclMemFree
        __mcclMemFree = dlsym(RTLD_DEFAULT, 'mcclMemFree')
        if __mcclMemFree == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclMemFree = dlsym(handle, 'mcclMemFree')

        global __mcclGetVersion
        __mcclGetVersion = dlsym(RTLD_DEFAULT, 'mcclGetVersion')
        if __mcclGetVersion == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGetVersion = dlsym(handle, 'mcclGetVersion')

        global __mcclGetUniqueId
        __mcclGetUniqueId = dlsym(RTLD_DEFAULT, 'mcclGetUniqueId')
        if __mcclGetUniqueId == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGetUniqueId = dlsym(handle, 'mcclGetUniqueId')

        global __mcclCommInitRankConfig
        __mcclCommInitRankConfig = dlsym(RTLD_DEFAULT, 'mcclCommInitRankConfig')
        if __mcclCommInitRankConfig == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommInitRankConfig = dlsym(handle, 'mcclCommInitRankConfig')

        global __mcclCommInitRank
        __mcclCommInitRank = dlsym(RTLD_DEFAULT, 'mcclCommInitRank')
        if __mcclCommInitRank == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommInitRank = dlsym(handle, 'mcclCommInitRank')

        global __mcclCommInitAll
        __mcclCommInitAll = dlsym(RTLD_DEFAULT, 'mcclCommInitAll')
        if __mcclCommInitAll == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommInitAll = dlsym(handle, 'mcclCommInitAll')

        global __mcclCommFinalize
        __mcclCommFinalize = dlsym(RTLD_DEFAULT, 'mcclCommFinalize')
        if __mcclCommFinalize == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommFinalize = dlsym(handle, 'mcclCommFinalize')

        global __mcclCommDestroy
        __mcclCommDestroy = dlsym(RTLD_DEFAULT, 'mcclCommDestroy')
        if __mcclCommDestroy == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommDestroy = dlsym(handle, 'mcclCommDestroy')

        global __mcclCommAbort
        __mcclCommAbort = dlsym(RTLD_DEFAULT, 'mcclCommAbort')
        if __mcclCommAbort == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommAbort = dlsym(handle, 'mcclCommAbort')

        global __mcclCommRevoke
        __mcclCommRevoke = dlsym(RTLD_DEFAULT, 'mcclCommRevoke')
        if __mcclCommRevoke == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommRevoke = dlsym(handle, 'mcclCommRevoke')

        global __mcclCommSplit
        __mcclCommSplit = dlsym(RTLD_DEFAULT, 'mcclCommSplit')
        if __mcclCommSplit == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommSplit = dlsym(handle, 'mcclCommSplit')

        global __mcclCommShrink
        __mcclCommShrink = dlsym(RTLD_DEFAULT, 'mcclCommShrink')
        if __mcclCommShrink == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommShrink = dlsym(handle, 'mcclCommShrink')

        global __mcclCommGetUniqueId
        __mcclCommGetUniqueId = dlsym(RTLD_DEFAULT, 'mcclCommGetUniqueId')
        if __mcclCommGetUniqueId == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommGetUniqueId = dlsym(handle, 'mcclCommGetUniqueId')

        global __mcclCommGrow
        __mcclCommGrow = dlsym(RTLD_DEFAULT, 'mcclCommGrow')
        if __mcclCommGrow == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommGrow = dlsym(handle, 'mcclCommGrow')

        global __mcclCommInitRankScalable
        __mcclCommInitRankScalable = dlsym(RTLD_DEFAULT, 'mcclCommInitRankScalable')
        if __mcclCommInitRankScalable == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommInitRankScalable = dlsym(handle, 'mcclCommInitRankScalable')

        global __mcclGetErrorString
        __mcclGetErrorString = dlsym(RTLD_DEFAULT, 'mcclGetErrorString')
        if __mcclGetErrorString == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGetErrorString = dlsym(handle, 'mcclGetErrorString')

        global __mcclGetLastError
        __mcclGetLastError = dlsym(RTLD_DEFAULT, 'mcclGetLastError')
        if __mcclGetLastError == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGetLastError = dlsym(handle, 'mcclGetLastError')

        global __mcclCommGetAsyncError
        __mcclCommGetAsyncError = dlsym(RTLD_DEFAULT, 'mcclCommGetAsyncError')
        if __mcclCommGetAsyncError == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommGetAsyncError = dlsym(handle, 'mcclCommGetAsyncError')

        global __mcclCommCount
        __mcclCommCount = dlsym(RTLD_DEFAULT, 'mcclCommCount')
        if __mcclCommCount == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommCount = dlsym(handle, 'mcclCommCount')

        global __mcclCommMusaDevice
        __mcclCommMusaDevice = dlsym(RTLD_DEFAULT, 'mcclCommMusaDevice')
        if __mcclCommMusaDevice == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommMusaDevice = dlsym(handle, 'mcclCommMusaDevice')

        global __mcclCommUserRank
        __mcclCommUserRank = dlsym(RTLD_DEFAULT, 'mcclCommUserRank')
        if __mcclCommUserRank == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommUserRank = dlsym(handle, 'mcclCommUserRank')

        global __mcclCommRegister
        __mcclCommRegister = dlsym(RTLD_DEFAULT, 'mcclCommRegister')
        if __mcclCommRegister == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommRegister = dlsym(handle, 'mcclCommRegister')

        global __mcclCommDeregister
        __mcclCommDeregister = dlsym(RTLD_DEFAULT, 'mcclCommDeregister')
        if __mcclCommDeregister == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommDeregister = dlsym(handle, 'mcclCommDeregister')

        global __mcclCommSuspend
        __mcclCommSuspend = dlsym(RTLD_DEFAULT, 'mcclCommSuspend')
        if __mcclCommSuspend == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommSuspend = dlsym(handle, 'mcclCommSuspend')

        global __mcclCommResume
        __mcclCommResume = dlsym(RTLD_DEFAULT, 'mcclCommResume')
        if __mcclCommResume == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommResume = dlsym(handle, 'mcclCommResume')

        global __mcclCommMemStats
        __mcclCommMemStats = dlsym(RTLD_DEFAULT, 'mcclCommMemStats')
        if __mcclCommMemStats == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommMemStats = dlsym(handle, 'mcclCommMemStats')

        global __mcclCommWindowRegister
        __mcclCommWindowRegister = dlsym(RTLD_DEFAULT, 'mcclCommWindowRegister')
        if __mcclCommWindowRegister == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommWindowRegister = dlsym(handle, 'mcclCommWindowRegister')

        global __mcclCommWindowDeregister
        __mcclCommWindowDeregister = dlsym(RTLD_DEFAULT, 'mcclCommWindowDeregister')
        if __mcclCommWindowDeregister == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommWindowDeregister = dlsym(handle, 'mcclCommWindowDeregister')

        global __mcclWinGetUserPtr
        __mcclWinGetUserPtr = dlsym(RTLD_DEFAULT, 'mcclWinGetUserPtr')
        if __mcclWinGetUserPtr == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclWinGetUserPtr = dlsym(handle, 'mcclWinGetUserPtr')

        global __mcclRedOpCreatePreMulSum
        __mcclRedOpCreatePreMulSum = dlsym(RTLD_DEFAULT, 'mcclRedOpCreatePreMulSum')
        if __mcclRedOpCreatePreMulSum == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclRedOpCreatePreMulSum = dlsym(handle, 'mcclRedOpCreatePreMulSum')

        global __mcclRedOpDestroy
        __mcclRedOpDestroy = dlsym(RTLD_DEFAULT, 'mcclRedOpDestroy')
        if __mcclRedOpDestroy == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclRedOpDestroy = dlsym(handle, 'mcclRedOpDestroy')

        global __mcclReduce
        __mcclReduce = dlsym(RTLD_DEFAULT, 'mcclReduce')
        if __mcclReduce == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclReduce = dlsym(handle, 'mcclReduce')

        global __mcclBcast
        __mcclBcast = dlsym(RTLD_DEFAULT, 'mcclBcast')
        if __mcclBcast == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclBcast = dlsym(handle, 'mcclBcast')

        global __mcclBroadcast
        __mcclBroadcast = dlsym(RTLD_DEFAULT, 'mcclBroadcast')
        if __mcclBroadcast == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclBroadcast = dlsym(handle, 'mcclBroadcast')

        global __mcclAllReduce
        __mcclAllReduce = dlsym(RTLD_DEFAULT, 'mcclAllReduce')
        if __mcclAllReduce == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclAllReduce = dlsym(handle, 'mcclAllReduce')

        global __mcclReduceScatter
        __mcclReduceScatter = dlsym(RTLD_DEFAULT, 'mcclReduceScatter')
        if __mcclReduceScatter == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclReduceScatter = dlsym(handle, 'mcclReduceScatter')

        global __mcclAllGather
        __mcclAllGather = dlsym(RTLD_DEFAULT, 'mcclAllGather')
        if __mcclAllGather == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclAllGather = dlsym(handle, 'mcclAllGather')

        global __mcclAlltoAll
        __mcclAlltoAll = dlsym(RTLD_DEFAULT, 'mcclAlltoAll')
        if __mcclAlltoAll == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclAlltoAll = dlsym(handle, 'mcclAlltoAll')

        global __mcclGather
        __mcclGather = dlsym(RTLD_DEFAULT, 'mcclGather')
        if __mcclGather == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGather = dlsym(handle, 'mcclGather')

        global __mcclScatter
        __mcclScatter = dlsym(RTLD_DEFAULT, 'mcclScatter')
        if __mcclScatter == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclScatter = dlsym(handle, 'mcclScatter')

        global __mcclSend
        __mcclSend = dlsym(RTLD_DEFAULT, 'mcclSend')
        if __mcclSend == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclSend = dlsym(handle, 'mcclSend')

        global __mcclRecv
        __mcclRecv = dlsym(RTLD_DEFAULT, 'mcclRecv')
        if __mcclRecv == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclRecv = dlsym(handle, 'mcclRecv')

        global __mcclPutSignal
        __mcclPutSignal = dlsym(RTLD_DEFAULT, 'mcclPutSignal')
        if __mcclPutSignal == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclPutSignal = dlsym(handle, 'mcclPutSignal')

        global __mcclSignal
        __mcclSignal = dlsym(RTLD_DEFAULT, 'mcclSignal')
        if __mcclSignal == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclSignal = dlsym(handle, 'mcclSignal')

        global __mcclWaitSignal
        __mcclWaitSignal = dlsym(RTLD_DEFAULT, 'mcclWaitSignal')
        if __mcclWaitSignal == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclWaitSignal = dlsym(handle, 'mcclWaitSignal')

        global __mcclGroupStart
        __mcclGroupStart = dlsym(RTLD_DEFAULT, 'mcclGroupStart')
        if __mcclGroupStart == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGroupStart = dlsym(handle, 'mcclGroupStart')

        global __mcclGroupEnd
        __mcclGroupEnd = dlsym(RTLD_DEFAULT, 'mcclGroupEnd')
        if __mcclGroupEnd == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGroupEnd = dlsym(handle, 'mcclGroupEnd')

        global __mcclGroupSimulateEnd
        __mcclGroupSimulateEnd = dlsym(RTLD_DEFAULT, 'mcclGroupSimulateEnd')
        if __mcclGroupSimulateEnd == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGroupSimulateEnd = dlsym(handle, 'mcclGroupSimulateEnd')

        global __mcclCommQueryProperties
        __mcclCommQueryProperties = dlsym(RTLD_DEFAULT, 'mcclCommQueryProperties')
        if __mcclCommQueryProperties == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclCommQueryProperties = dlsym(handle, 'mcclCommQueryProperties')

        global __mcclDevCommCreate
        __mcclDevCommCreate = dlsym(RTLD_DEFAULT, 'mcclDevCommCreate')
        if __mcclDevCommCreate == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclDevCommCreate = dlsym(handle, 'mcclDevCommCreate')

        global __mcclDevCommDestroy
        __mcclDevCommDestroy = dlsym(RTLD_DEFAULT, 'mcclDevCommDestroy')
        if __mcclDevCommDestroy == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclDevCommDestroy = dlsym(handle, 'mcclDevCommDestroy')

        global __mcclGetLsaMultimemDevicePointer
        __mcclGetLsaMultimemDevicePointer = dlsym(RTLD_DEFAULT, 'mcclGetLsaMultimemDevicePointer')
        if __mcclGetLsaMultimemDevicePointer == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGetLsaMultimemDevicePointer = dlsym(handle, 'mcclGetLsaMultimemDevicePointer')

        global __mcclGetLsaDevicePointer
        __mcclGetLsaDevicePointer = dlsym(RTLD_DEFAULT, 'mcclGetLsaDevicePointer')
        if __mcclGetLsaDevicePointer == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGetLsaDevicePointer = dlsym(handle, 'mcclGetLsaDevicePointer')

        global __mcclGetPeerDevicePointer
        __mcclGetPeerDevicePointer = dlsym(RTLD_DEFAULT, 'mcclGetPeerDevicePointer')
        if __mcclGetPeerDevicePointer == NULL:
            if handle == NULL:
                handle = load_library()
            __mcclGetPeerDevicePointer = dlsym(handle, 'mcclGetPeerDevicePointer')
        __py_mccl_init = True
        return 0


cdef dict func_ptrs = None


cpdef dict _inspect_function_pointers():
    global func_ptrs
    if func_ptrs is not None:
        return func_ptrs

    _check_or_init_mccl()
    cdef dict data = {}

    global __mcclMemAlloc
    data["__mcclMemAlloc"] = <intptr_t>__mcclMemAlloc

    global __mcclMemFree
    data["__mcclMemFree"] = <intptr_t>__mcclMemFree

    global __mcclGetVersion
    data["__mcclGetVersion"] = <intptr_t>__mcclGetVersion

    global __mcclGetUniqueId
    data["__mcclGetUniqueId"] = <intptr_t>__mcclGetUniqueId

    global __mcclCommInitRankConfig
    data["__mcclCommInitRankConfig"] = <intptr_t>__mcclCommInitRankConfig

    global __mcclCommInitRank
    data["__mcclCommInitRank"] = <intptr_t>__mcclCommInitRank

    global __mcclCommInitAll
    data["__mcclCommInitAll"] = <intptr_t>__mcclCommInitAll

    global __mcclCommFinalize
    data["__mcclCommFinalize"] = <intptr_t>__mcclCommFinalize

    global __mcclCommDestroy
    data["__mcclCommDestroy"] = <intptr_t>__mcclCommDestroy

    global __mcclCommAbort
    data["__mcclCommAbort"] = <intptr_t>__mcclCommAbort

    global __mcclCommRevoke
    data["__mcclCommRevoke"] = <intptr_t>__mcclCommRevoke

    global __mcclCommSplit
    data["__mcclCommSplit"] = <intptr_t>__mcclCommSplit

    global __mcclCommShrink
    data["__mcclCommShrink"] = <intptr_t>__mcclCommShrink

    global __mcclCommGetUniqueId
    data["__mcclCommGetUniqueId"] = <intptr_t>__mcclCommGetUniqueId

    global __mcclCommGrow
    data["__mcclCommGrow"] = <intptr_t>__mcclCommGrow

    global __mcclCommInitRankScalable
    data["__mcclCommInitRankScalable"] = <intptr_t>__mcclCommInitRankScalable

    global __mcclGetErrorString
    data["__mcclGetErrorString"] = <intptr_t>__mcclGetErrorString

    global __mcclGetLastError
    data["__mcclGetLastError"] = <intptr_t>__mcclGetLastError

    global __mcclCommGetAsyncError
    data["__mcclCommGetAsyncError"] = <intptr_t>__mcclCommGetAsyncError

    global __mcclCommCount
    data["__mcclCommCount"] = <intptr_t>__mcclCommCount

    global __mcclCommMusaDevice
    data["__mcclCommMusaDevice"] = <intptr_t>__mcclCommMusaDevice

    global __mcclCommUserRank
    data["__mcclCommUserRank"] = <intptr_t>__mcclCommUserRank

    global __mcclCommRegister
    data["__mcclCommRegister"] = <intptr_t>__mcclCommRegister

    global __mcclCommDeregister
    data["__mcclCommDeregister"] = <intptr_t>__mcclCommDeregister

    global __mcclCommSuspend
    data["__mcclCommSuspend"] = <intptr_t>__mcclCommSuspend

    global __mcclCommResume
    data["__mcclCommResume"] = <intptr_t>__mcclCommResume

    global __mcclCommMemStats
    data["__mcclCommMemStats"] = <intptr_t>__mcclCommMemStats

    global __mcclCommWindowRegister
    data["__mcclCommWindowRegister"] = <intptr_t>__mcclCommWindowRegister

    global __mcclCommWindowDeregister
    data["__mcclCommWindowDeregister"] = <intptr_t>__mcclCommWindowDeregister

    global __mcclWinGetUserPtr
    data["__mcclWinGetUserPtr"] = <intptr_t>__mcclWinGetUserPtr

    global __mcclRedOpCreatePreMulSum
    data["__mcclRedOpCreatePreMulSum"] = <intptr_t>__mcclRedOpCreatePreMulSum

    global __mcclRedOpDestroy
    data["__mcclRedOpDestroy"] = <intptr_t>__mcclRedOpDestroy

    global __mcclReduce
    data["__mcclReduce"] = <intptr_t>__mcclReduce

    global __mcclBcast
    data["__mcclBcast"] = <intptr_t>__mcclBcast

    global __mcclBroadcast
    data["__mcclBroadcast"] = <intptr_t>__mcclBroadcast

    global __mcclAllReduce
    data["__mcclAllReduce"] = <intptr_t>__mcclAllReduce

    global __mcclReduceScatter
    data["__mcclReduceScatter"] = <intptr_t>__mcclReduceScatter

    global __mcclAllGather
    data["__mcclAllGather"] = <intptr_t>__mcclAllGather

    global __mcclAlltoAll
    data["__mcclAlltoAll"] = <intptr_t>__mcclAlltoAll

    global __mcclGather
    data["__mcclGather"] = <intptr_t>__mcclGather

    global __mcclScatter
    data["__mcclScatter"] = <intptr_t>__mcclScatter

    global __mcclSend
    data["__mcclSend"] = <intptr_t>__mcclSend

    global __mcclRecv
    data["__mcclRecv"] = <intptr_t>__mcclRecv

    global __mcclPutSignal
    data["__mcclPutSignal"] = <intptr_t>__mcclPutSignal

    global __mcclSignal
    data["__mcclSignal"] = <intptr_t>__mcclSignal

    global __mcclWaitSignal
    data["__mcclWaitSignal"] = <intptr_t>__mcclWaitSignal

    global __mcclGroupStart
    data["__mcclGroupStart"] = <intptr_t>__mcclGroupStart

    global __mcclGroupEnd
    data["__mcclGroupEnd"] = <intptr_t>__mcclGroupEnd

    global __mcclGroupSimulateEnd
    data["__mcclGroupSimulateEnd"] = <intptr_t>__mcclGroupSimulateEnd

    global __mcclCommQueryProperties
    data["__mcclCommQueryProperties"] = <intptr_t>__mcclCommQueryProperties

    global __mcclDevCommCreate
    data["__mcclDevCommCreate"] = <intptr_t>__mcclDevCommCreate

    global __mcclDevCommDestroy
    data["__mcclDevCommDestroy"] = <intptr_t>__mcclDevCommDestroy

    global __mcclGetLsaMultimemDevicePointer
    data["__mcclGetLsaMultimemDevicePointer"] = <intptr_t>__mcclGetLsaMultimemDevicePointer

    global __mcclGetLsaDevicePointer
    data["__mcclGetLsaDevicePointer"] = <intptr_t>__mcclGetLsaDevicePointer

    global __mcclGetPeerDevicePointer
    data["__mcclGetPeerDevicePointer"] = <intptr_t>__mcclGetPeerDevicePointer

    func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global func_ptrs
    if func_ptrs is None:
        func_ptrs = _inspect_function_pointers()
    return func_ptrs[name]


###############################################################################
# Wrapper functions
###############################################################################

cdef mcclResult_t _mcclMemAlloc(void** ptr, size_t size) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclMemAlloc
    _check_or_init_mccl()
    if __mcclMemAlloc == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclMemAlloc is not found")
    return (<mcclResult_t (*)(void**, size_t) nogil>__mcclMemAlloc)(
        ptr, size)


cdef mcclResult_t _mcclMemFree(void* ptr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclMemFree
    _check_or_init_mccl()
    if __mcclMemFree == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclMemFree is not found")
    return (<mcclResult_t (*)(void*) nogil>__mcclMemFree)(
        ptr)


cdef mcclResult_t _mcclGetVersion(int* version) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclGetVersion
    _check_or_init_mccl()
    if __mcclGetVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGetVersion is not found")
    return (<mcclResult_t (*)(int*) nogil>__mcclGetVersion)(
        version)


cdef mcclResult_t _mcclGetUniqueId(mcclUniqueId* uniqueId) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclGetUniqueId
    _check_or_init_mccl()
    if __mcclGetUniqueId == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGetUniqueId is not found")
    return (<mcclResult_t (*)(mcclUniqueId*) nogil>__mcclGetUniqueId)(
        uniqueId)


cdef mcclResult_t _mcclCommInitRankConfig(mcclComm_t* comm, int nranks, mcclUniqueId commId, int rank, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommInitRankConfig
    _check_or_init_mccl()
    if __mcclCommInitRankConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommInitRankConfig is not found")
    return (<mcclResult_t (*)(mcclComm_t*, int, mcclUniqueId, int, mcclConfig_t*) nogil>__mcclCommInitRankConfig)(
        comm, nranks, commId, rank, config)


cdef mcclResult_t _mcclCommInitRank(mcclComm_t* comm, int nranks, mcclUniqueId commId, int rank) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommInitRank
    _check_or_init_mccl()
    if __mcclCommInitRank == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommInitRank is not found")
    return (<mcclResult_t (*)(mcclComm_t*, int, mcclUniqueId, int) nogil>__mcclCommInitRank)(
        comm, nranks, commId, rank)


cdef mcclResult_t _mcclCommInitAll(mcclComm_t* comm, int ndev, const int* devlist) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommInitAll
    _check_or_init_mccl()
    if __mcclCommInitAll == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommInitAll is not found")
    return (<mcclResult_t (*)(mcclComm_t*, int, const int*) nogil>__mcclCommInitAll)(
        comm, ndev, devlist)


cdef mcclResult_t _mcclCommFinalize(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommFinalize
    _check_or_init_mccl()
    if __mcclCommFinalize == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommFinalize is not found")
    return (<mcclResult_t (*)(mcclComm_t) nogil>__mcclCommFinalize)(
        comm)


cdef mcclResult_t _mcclCommDestroy(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommDestroy
    _check_or_init_mccl()
    if __mcclCommDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommDestroy is not found")
    return (<mcclResult_t (*)(mcclComm_t) nogil>__mcclCommDestroy)(
        comm)


cdef mcclResult_t _mcclCommAbort(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommAbort
    _check_or_init_mccl()
    if __mcclCommAbort == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommAbort is not found")
    return (<mcclResult_t (*)(mcclComm_t) nogil>__mcclCommAbort)(
        comm)


cdef mcclResult_t _mcclCommRevoke(mcclComm_t comm, int revokeFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommRevoke
    _check_or_init_mccl()
    if __mcclCommRevoke == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommRevoke is not found")
    return (<mcclResult_t (*)(mcclComm_t, int) nogil>__mcclCommRevoke)(
        comm, revokeFlags)


cdef mcclResult_t _mcclCommSplit(mcclComm_t comm, int color, int key, mcclComm_t* newcomm, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommSplit
    _check_or_init_mccl()
    if __mcclCommSplit == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommSplit is not found")
    return (<mcclResult_t (*)(mcclComm_t, int, int, mcclComm_t*, mcclConfig_t*) nogil>__mcclCommSplit)(
        comm, color, key, newcomm, config)


cdef mcclResult_t _mcclCommShrink(mcclComm_t comm, int* excludeRanksList, int excludeRanksCount, mcclComm_t* newcomm, mcclConfig_t* config, int shrinkFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommShrink
    _check_or_init_mccl()
    if __mcclCommShrink == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommShrink is not found")
    return (<mcclResult_t (*)(mcclComm_t, int*, int, mcclComm_t*, mcclConfig_t*, int) nogil>__mcclCommShrink)(
        comm, excludeRanksList, excludeRanksCount, newcomm, config, shrinkFlags)


cdef mcclResult_t _mcclCommGetUniqueId(mcclComm_t comm, mcclUniqueId* uniqueId) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommGetUniqueId
    _check_or_init_mccl()
    if __mcclCommGetUniqueId == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommGetUniqueId is not found")
    return (<mcclResult_t (*)(mcclComm_t, mcclUniqueId*) nogil>__mcclCommGetUniqueId)(
        comm, uniqueId)


cdef mcclResult_t _mcclCommGrow(mcclComm_t comm, int nRanks, const mcclUniqueId* uniqueId, int rank, mcclComm_t* newcomm, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommGrow
    _check_or_init_mccl()
    if __mcclCommGrow == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommGrow is not found")
    return (<mcclResult_t (*)(mcclComm_t, int, const mcclUniqueId*, int, mcclComm_t*, mcclConfig_t*) nogil>__mcclCommGrow)(
        comm, nRanks, uniqueId, rank, newcomm, config)


cdef mcclResult_t _mcclCommInitRankScalable(mcclComm_t* newcomm, int nranks, int myrank, int nId, mcclUniqueId* commIds, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommInitRankScalable
    _check_or_init_mccl()
    if __mcclCommInitRankScalable == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommInitRankScalable is not found")
    return (<mcclResult_t (*)(mcclComm_t*, int, int, int, mcclUniqueId*, mcclConfig_t*) nogil>__mcclCommInitRankScalable)(
        newcomm, nranks, myrank, nId, commIds, config)


cdef const char* _mcclGetErrorString(mcclResult_t result) nogil except? NULL:
    global __mcclGetErrorString
    _check_or_init_mccl()
    if __mcclGetErrorString == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGetErrorString is not found")
    return (<const char* (*)(mcclResult_t) nogil>__mcclGetErrorString)(
        result)


cdef const char* _mcclGetLastError(mcclComm_t comm) nogil except? NULL:
    global __mcclGetLastError
    _check_or_init_mccl()
    if __mcclGetLastError == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGetLastError is not found")
    return (<const char* (*)(mcclComm_t) nogil>__mcclGetLastError)(
        comm)


cdef mcclResult_t _mcclCommGetAsyncError(mcclComm_t comm, mcclResult_t* asyncError) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommGetAsyncError
    _check_or_init_mccl()
    if __mcclCommGetAsyncError == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommGetAsyncError is not found")
    return (<mcclResult_t (*)(mcclComm_t, mcclResult_t*) nogil>__mcclCommGetAsyncError)(
        comm, asyncError)


cdef mcclResult_t _mcclCommCount(const mcclComm_t comm, int* count) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommCount
    _check_or_init_mccl()
    if __mcclCommCount == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommCount is not found")
    return (<mcclResult_t (*)(const mcclComm_t, int*) nogil>__mcclCommCount)(
        comm, count)


cdef mcclResult_t _mcclCommMusaDevice(const mcclComm_t comm, int* device) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommMusaDevice
    _check_or_init_mccl()
    if __mcclCommMusaDevice == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommMusaDevice is not found")
    return (<mcclResult_t (*)(const mcclComm_t, int*) nogil>__mcclCommMusaDevice)(
        comm, device)


cdef mcclResult_t _mcclCommUserRank(const mcclComm_t comm, int* rank) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommUserRank
    _check_or_init_mccl()
    if __mcclCommUserRank == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommUserRank is not found")
    return (<mcclResult_t (*)(const mcclComm_t, int*) nogil>__mcclCommUserRank)(
        comm, rank)


cdef mcclResult_t _mcclCommRegister(const mcclComm_t comm, void* buff, size_t size, void** handle) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommRegister
    _check_or_init_mccl()
    if __mcclCommRegister == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommRegister is not found")
    return (<mcclResult_t (*)(const mcclComm_t, void*, size_t, void**) nogil>__mcclCommRegister)(
        comm, buff, size, handle)


cdef mcclResult_t _mcclCommDeregister(const mcclComm_t comm, void* handle) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommDeregister
    _check_or_init_mccl()
    if __mcclCommDeregister == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommDeregister is not found")
    return (<mcclResult_t (*)(const mcclComm_t, void*) nogil>__mcclCommDeregister)(
        comm, handle)


cdef mcclResult_t _mcclCommSuspend(mcclComm_t comm, int flags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommSuspend
    _check_or_init_mccl()
    if __mcclCommSuspend == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommSuspend is not found")
    return (<mcclResult_t (*)(mcclComm_t, int) nogil>__mcclCommSuspend)(
        comm, flags)


cdef mcclResult_t _mcclCommResume(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommResume
    _check_or_init_mccl()
    if __mcclCommResume == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommResume is not found")
    return (<mcclResult_t (*)(mcclComm_t) nogil>__mcclCommResume)(
        comm)


cdef mcclResult_t _mcclCommMemStats(mcclComm_t comm, mcclCommMemStat_t stat, uint64_t* value) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommMemStats
    _check_or_init_mccl()
    if __mcclCommMemStats == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommMemStats is not found")
    return (<mcclResult_t (*)(mcclComm_t, mcclCommMemStat_t, uint64_t*) nogil>__mcclCommMemStats)(
        comm, stat, value)


cdef mcclResult_t _mcclCommWindowRegister(mcclComm_t comm, void* buff, size_t size, mcclWindow_t* win, int winFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommWindowRegister
    _check_or_init_mccl()
    if __mcclCommWindowRegister == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommWindowRegister is not found")
    return (<mcclResult_t (*)(mcclComm_t, void*, size_t, mcclWindow_t*, int) nogil>__mcclCommWindowRegister)(
        comm, buff, size, win, winFlags)


cdef mcclResult_t _mcclCommWindowDeregister(mcclComm_t comm, mcclWindow_t win) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommWindowDeregister
    _check_or_init_mccl()
    if __mcclCommWindowDeregister == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommWindowDeregister is not found")
    return (<mcclResult_t (*)(mcclComm_t, mcclWindow_t) nogil>__mcclCommWindowDeregister)(
        comm, win)


cdef mcclResult_t _mcclWinGetUserPtr(mcclComm_t comm, mcclWindow_t win, void** outUserPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclWinGetUserPtr
    _check_or_init_mccl()
    if __mcclWinGetUserPtr == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclWinGetUserPtr is not found")
    return (<mcclResult_t (*)(mcclComm_t, mcclWindow_t, void**) nogil>__mcclWinGetUserPtr)(
        comm, win, outUserPtr)


cdef mcclResult_t _mcclRedOpCreatePreMulSum(mcclRedOp_t* op, void* scalar, mcclDataType_t datatype, mcclScalarResidence_t residence, mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclRedOpCreatePreMulSum
    _check_or_init_mccl()
    if __mcclRedOpCreatePreMulSum == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclRedOpCreatePreMulSum is not found")
    return (<mcclResult_t (*)(mcclRedOp_t*, void*, mcclDataType_t, mcclScalarResidence_t, mcclComm_t) nogil>__mcclRedOpCreatePreMulSum)(
        op, scalar, datatype, residence, comm)


cdef mcclResult_t _mcclRedOpDestroy(mcclRedOp_t op, mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclRedOpDestroy
    _check_or_init_mccl()
    if __mcclRedOpDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclRedOpDestroy is not found")
    return (<mcclResult_t (*)(mcclRedOp_t, mcclComm_t) nogil>__mcclRedOpDestroy)(
        op, comm)


cdef mcclResult_t _mcclReduce(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclRedOp_t op, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclReduce
    _check_or_init_mccl()
    if __mcclReduce == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclReduce is not found")
    return (<mcclResult_t (*)(const void*, void*, size_t, mcclDataType_t, mcclRedOp_t, int, mcclComm_t, musaStream_t) nogil>__mcclReduce)(
        sendbuff, recvbuff, count, datatype, op, root, comm, stream)


cdef mcclResult_t _mcclBcast(void* buff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclBcast
    _check_or_init_mccl()
    if __mcclBcast == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclBcast is not found")
    return (<mcclResult_t (*)(void*, size_t, mcclDataType_t, int, mcclComm_t, musaStream_t) nogil>__mcclBcast)(
        buff, count, datatype, root, comm, stream)


cdef mcclResult_t _mcclBroadcast(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclBroadcast
    _check_or_init_mccl()
    if __mcclBroadcast == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclBroadcast is not found")
    return (<mcclResult_t (*)(const void*, void*, size_t, mcclDataType_t, int, mcclComm_t, musaStream_t) nogil>__mcclBroadcast)(
        sendbuff, recvbuff, count, datatype, root, comm, stream)


cdef mcclResult_t _mcclAllReduce(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclRedOp_t op, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclAllReduce
    _check_or_init_mccl()
    if __mcclAllReduce == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclAllReduce is not found")
    return (<mcclResult_t (*)(const void*, void*, size_t, mcclDataType_t, mcclRedOp_t, mcclComm_t, musaStream_t) nogil>__mcclAllReduce)(
        sendbuff, recvbuff, count, datatype, op, comm, stream)


cdef mcclResult_t _mcclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount, mcclDataType_t datatype, mcclRedOp_t op, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclReduceScatter
    _check_or_init_mccl()
    if __mcclReduceScatter == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclReduceScatter is not found")
    return (<mcclResult_t (*)(const void*, void*, size_t, mcclDataType_t, mcclRedOp_t, mcclComm_t, musaStream_t) nogil>__mcclReduceScatter)(
        sendbuff, recvbuff, recvcount, datatype, op, comm, stream)


cdef mcclResult_t _mcclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount, mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclAllGather
    _check_or_init_mccl()
    if __mcclAllGather == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclAllGather is not found")
    return (<mcclResult_t (*)(const void*, void*, size_t, mcclDataType_t, mcclComm_t, musaStream_t) nogil>__mcclAllGather)(
        sendbuff, recvbuff, sendcount, datatype, comm, stream)


cdef mcclResult_t _mcclAlltoAll(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclAlltoAll
    _check_or_init_mccl()
    if __mcclAlltoAll == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclAlltoAll is not found")
    return (<mcclResult_t (*)(const void*, void*, size_t, mcclDataType_t, mcclComm_t, musaStream_t) nogil>__mcclAlltoAll)(
        sendbuff, recvbuff, count, datatype, comm, stream)


cdef mcclResult_t _mcclGather(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclGather
    _check_or_init_mccl()
    if __mcclGather == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGather is not found")
    return (<mcclResult_t (*)(const void*, void*, size_t, mcclDataType_t, int, mcclComm_t, musaStream_t) nogil>__mcclGather)(
        sendbuff, recvbuff, count, datatype, root, comm, stream)


cdef mcclResult_t _mcclScatter(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclScatter
    _check_or_init_mccl()
    if __mcclScatter == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclScatter is not found")
    return (<mcclResult_t (*)(const void*, void*, size_t, mcclDataType_t, int, mcclComm_t, musaStream_t) nogil>__mcclScatter)(
        sendbuff, recvbuff, count, datatype, root, comm, stream)


cdef mcclResult_t _mcclSend(const void* sendbuff, size_t count, mcclDataType_t datatype, int peer, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclSend
    _check_or_init_mccl()
    if __mcclSend == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclSend is not found")
    return (<mcclResult_t (*)(const void*, size_t, mcclDataType_t, int, mcclComm_t, musaStream_t) nogil>__mcclSend)(
        sendbuff, count, datatype, peer, comm, stream)


cdef mcclResult_t _mcclRecv(void* recvbuff, size_t count, mcclDataType_t datatype, int peer, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclRecv
    _check_or_init_mccl()
    if __mcclRecv == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclRecv is not found")
    return (<mcclResult_t (*)(void*, size_t, mcclDataType_t, int, mcclComm_t, musaStream_t) nogil>__mcclRecv)(
        recvbuff, count, datatype, peer, comm, stream)


cdef mcclResult_t _mcclPutSignal(const void* localbuff, size_t count, mcclDataType_t datatype, int peer, mcclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclPutSignal
    _check_or_init_mccl()
    if __mcclPutSignal == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclPutSignal is not found")
    return (<mcclResult_t (*)(const void*, size_t, mcclDataType_t, int, mcclWindow_t, size_t, int, int, unsigned int, mcclComm_t, musaStream_t) nogil>__mcclPutSignal)(
        localbuff, count, datatype, peer, peerWin, peerWinOffset, sigIdx, ctx, flags, comm, stream)


cdef mcclResult_t _mcclSignal(int peer, int sigIdx, int ctx, unsigned int flags, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclSignal
    _check_or_init_mccl()
    if __mcclSignal == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclSignal is not found")
    return (<mcclResult_t (*)(int, int, int, unsigned int, mcclComm_t, musaStream_t) nogil>__mcclSignal)(
        peer, sigIdx, ctx, flags, comm, stream)


cdef mcclResult_t _mcclWaitSignal(int nDesc, mcclWaitSignalDesc_t* signalDescs, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclWaitSignal
    _check_or_init_mccl()
    if __mcclWaitSignal == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclWaitSignal is not found")
    return (<mcclResult_t (*)(int, mcclWaitSignalDesc_t*, mcclComm_t, musaStream_t) nogil>__mcclWaitSignal)(
        nDesc, signalDescs, comm, stream)


cdef mcclResult_t _mcclGroupStart() nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclGroupStart
    _check_or_init_mccl()
    if __mcclGroupStart == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGroupStart is not found")
    return (<mcclResult_t (*)() nogil>__mcclGroupStart)(
        )


cdef mcclResult_t _mcclGroupEnd() nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclGroupEnd
    _check_or_init_mccl()
    if __mcclGroupEnd == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGroupEnd is not found")
    return (<mcclResult_t (*)() nogil>__mcclGroupEnd)(
        )


cdef mcclResult_t _mcclGroupSimulateEnd(mcclSimInfo_t* simInfo) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclGroupSimulateEnd
    _check_or_init_mccl()
    if __mcclGroupSimulateEnd == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGroupSimulateEnd is not found")
    return (<mcclResult_t (*)(mcclSimInfo_t*) nogil>__mcclGroupSimulateEnd)(
        simInfo)


cdef mcclResult_t _mcclCommQueryProperties(mcclComm_t comm, mcclCommProperties_t* props) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclCommQueryProperties
    _check_or_init_mccl()
    if __mcclCommQueryProperties == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclCommQueryProperties is not found")
    return (<mcclResult_t (*)(mcclComm_t, mcclCommProperties_t*) nogil>__mcclCommQueryProperties)(
        comm, props)


cdef mcclResult_t _mcclDevCommCreate(mcclComm_t comm, const mcclDevCommRequirements_t* reqs, mcclDevComm_t* outDevComm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclDevCommCreate
    _check_or_init_mccl()
    if __mcclDevCommCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclDevCommCreate is not found")
    return (<mcclResult_t (*)(mcclComm_t, const mcclDevCommRequirements_t*, mcclDevComm_t*) nogil>__mcclDevCommCreate)(
        comm, reqs, outDevComm)


cdef mcclResult_t _mcclDevCommDestroy(mcclComm_t comm, const mcclDevComm_t* devComm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclDevCommDestroy
    _check_or_init_mccl()
    if __mcclDevCommDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclDevCommDestroy is not found")
    return (<mcclResult_t (*)(mcclComm_t, const mcclDevComm_t*) nogil>__mcclDevCommDestroy)(
        comm, devComm)


cdef mcclResult_t _mcclGetLsaMultimemDevicePointer(mcclWindow_t window, size_t offset, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclGetLsaMultimemDevicePointer
    _check_or_init_mccl()
    if __mcclGetLsaMultimemDevicePointer == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGetLsaMultimemDevicePointer is not found")
    return (<mcclResult_t (*)(mcclWindow_t, size_t, void**) nogil>__mcclGetLsaMultimemDevicePointer)(
        window, offset, outPtr)


cdef mcclResult_t _mcclGetLsaDevicePointer(mcclWindow_t window, size_t offset, int lsaRank, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclGetLsaDevicePointer
    _check_or_init_mccl()
    if __mcclGetLsaDevicePointer == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGetLsaDevicePointer is not found")
    return (<mcclResult_t (*)(mcclWindow_t, size_t, int, void**) nogil>__mcclGetLsaDevicePointer)(
        window, offset, lsaRank, outPtr)


cdef mcclResult_t _mcclGetPeerDevicePointer(mcclWindow_t window, size_t offset, int peer, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    global __mcclGetPeerDevicePointer
    _check_or_init_mccl()
    if __mcclGetPeerDevicePointer == NULL:
        with gil:
            raise FunctionNotFoundError("function mcclGetPeerDevicePointer is not found")
    return (<mcclResult_t (*)(mcclWindow_t, size_t, int, void**) nogil>__mcclGetPeerDevicePointer)(
        window, offset, peer, outPtr)
