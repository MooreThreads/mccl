#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 2.30.0. Do not modify it directly.

from ._internal cimport mccl as _mccl


###############################################################################
# Wrapper functions
###############################################################################

cdef mcclResult_t mcclMemAlloc(void** ptr, size_t size) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclMemAlloc(ptr, size)


cdef mcclResult_t mcclMemFree(void* ptr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclMemFree(ptr)


cdef mcclResult_t mcclGetVersion(int* version) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclGetVersion(version)


cdef mcclResult_t mcclGetUniqueId(mcclUniqueId* uniqueId) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclGetUniqueId(uniqueId)


cdef mcclResult_t mcclCommInitRankConfig(mcclComm_t* comm, int nranks, mcclUniqueId commId, int rank, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommInitRankConfig(comm, nranks, commId, rank, config)


cdef mcclResult_t mcclCommInitRank(mcclComm_t* comm, int nranks, mcclUniqueId commId, int rank) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommInitRank(comm, nranks, commId, rank)


cdef mcclResult_t mcclCommInitAll(mcclComm_t* comm, int ndev, const int* devlist) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommInitAll(comm, ndev, devlist)


cdef mcclResult_t mcclCommFinalize(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommFinalize(comm)


cdef mcclResult_t mcclCommDestroy(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommDestroy(comm)


cdef mcclResult_t mcclCommAbort(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommAbort(comm)


cdef mcclResult_t mcclCommRevoke(mcclComm_t comm, int revokeFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommRevoke(comm, revokeFlags)


cdef mcclResult_t mcclCommSplit(mcclComm_t comm, int color, int key, mcclComm_t* newcomm, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommSplit(comm, color, key, newcomm, config)


cdef mcclResult_t mcclCommShrink(mcclComm_t comm, int* excludeRanksList, int excludeRanksCount, mcclComm_t* newcomm, mcclConfig_t* config, int shrinkFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommShrink(comm, excludeRanksList, excludeRanksCount, newcomm, config, shrinkFlags)


cdef mcclResult_t mcclCommGetUniqueId(mcclComm_t comm, mcclUniqueId* uniqueId) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommGetUniqueId(comm, uniqueId)


cdef mcclResult_t mcclCommGrow(mcclComm_t comm, int nRanks, const mcclUniqueId* uniqueId, int rank, mcclComm_t* newcomm, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommGrow(comm, nRanks, uniqueId, rank, newcomm, config)


cdef mcclResult_t mcclCommInitRankScalable(mcclComm_t* newcomm, int nranks, int myrank, int nId, mcclUniqueId* commIds, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommInitRankScalable(newcomm, nranks, myrank, nId, commIds, config)


cdef const char* mcclGetErrorString(mcclResult_t result) nogil except? NULL:
    return _mccl._mcclGetErrorString(result)


cdef const char* mcclGetLastError(mcclComm_t comm) nogil except? NULL:
    return _mccl._mcclGetLastError(comm)


cdef mcclResult_t mcclCommGetAsyncError(mcclComm_t comm, mcclResult_t* asyncError) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommGetAsyncError(comm, asyncError)


cdef mcclResult_t mcclCommCount(const mcclComm_t comm, int* count) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommCount(comm, count)


cdef mcclResult_t mcclCommMusaDevice(const mcclComm_t comm, int* device) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommMusaDevice(comm, device)


cdef mcclResult_t mcclCommUserRank(const mcclComm_t comm, int* rank) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommUserRank(comm, rank)


cdef mcclResult_t mcclCommRegister(const mcclComm_t comm, void* buff, size_t size, void** handle) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommRegister(comm, buff, size, handle)


cdef mcclResult_t mcclCommDeregister(const mcclComm_t comm, void* handle) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommDeregister(comm, handle)


cdef mcclResult_t mcclCommSuspend(mcclComm_t comm, int flags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommSuspend(comm, flags)


cdef mcclResult_t mcclCommResume(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommResume(comm)


cdef mcclResult_t mcclCommMemStats(mcclComm_t comm, mcclCommMemStat_t stat, uint64_t* value) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommMemStats(comm, stat, value)


cdef mcclResult_t mcclCommWindowRegister(mcclComm_t comm, void* buff, size_t size, mcclWindow_t* win, int winFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommWindowRegister(comm, buff, size, win, winFlags)


cdef mcclResult_t mcclCommWindowDeregister(mcclComm_t comm, mcclWindow_t win) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommWindowDeregister(comm, win)


cdef mcclResult_t mcclWinGetUserPtr(mcclComm_t comm, mcclWindow_t win, void** outUserPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclWinGetUserPtr(comm, win, outUserPtr)


cdef mcclResult_t mcclRedOpCreatePreMulSum(mcclRedOp_t* op, void* scalar, mcclDataType_t datatype, mcclScalarResidence_t residence, mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclRedOpCreatePreMulSum(op, scalar, datatype, residence, comm)


cdef mcclResult_t mcclRedOpDestroy(mcclRedOp_t op, mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclRedOpDestroy(op, comm)


cdef mcclResult_t mcclReduce(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclRedOp_t op, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclReduce(sendbuff, recvbuff, count, datatype, op, root, comm, stream)


cdef mcclResult_t mcclBcast(void* buff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclBcast(buff, count, datatype, root, comm, stream)


cdef mcclResult_t mcclBroadcast(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream)


cdef mcclResult_t mcclAllReduce(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclRedOp_t op, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream)


cdef mcclResult_t mcclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount, mcclDataType_t datatype, mcclRedOp_t op, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclReduceScatter(sendbuff, recvbuff, recvcount, datatype, op, comm, stream)


cdef mcclResult_t mcclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount, mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclAllGather(sendbuff, recvbuff, sendcount, datatype, comm, stream)


cdef mcclResult_t mcclAlltoAll(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclAlltoAll(sendbuff, recvbuff, count, datatype, comm, stream)


cdef mcclResult_t mcclGather(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclGather(sendbuff, recvbuff, count, datatype, root, comm, stream)


cdef mcclResult_t mcclScatter(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclScatter(sendbuff, recvbuff, count, datatype, root, comm, stream)


cdef mcclResult_t mcclSend(const void* sendbuff, size_t count, mcclDataType_t datatype, int peer, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclSend(sendbuff, count, datatype, peer, comm, stream)


cdef mcclResult_t mcclRecv(void* recvbuff, size_t count, mcclDataType_t datatype, int peer, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclRecv(recvbuff, count, datatype, peer, comm, stream)


cdef mcclResult_t mcclPutSignal(const void* localbuff, size_t count, mcclDataType_t datatype, int peer, mcclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclPutSignal(localbuff, count, datatype, peer, peerWin, peerWinOffset, sigIdx, ctx, flags, comm, stream)


cdef mcclResult_t mcclSignal(int peer, int sigIdx, int ctx, unsigned int flags, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclSignal(peer, sigIdx, ctx, flags, comm, stream)


cdef mcclResult_t mcclWaitSignal(int nDesc, mcclWaitSignalDesc_t* signalDescs, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclWaitSignal(nDesc, signalDescs, comm, stream)


cdef mcclResult_t mcclGroupStart() nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclGroupStart()


cdef mcclResult_t mcclGroupEnd() nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclGroupEnd()


cdef mcclResult_t mcclGroupSimulateEnd(mcclSimInfo_t* simInfo) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclGroupSimulateEnd(simInfo)


cdef mcclResult_t mcclCommQueryProperties(mcclComm_t comm, mcclCommProperties_t* props) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclCommQueryProperties(comm, props)


cdef mcclResult_t mcclDevCommCreate(mcclComm_t comm, const mcclDevCommRequirements_t* reqs, mcclDevComm_t* outDevComm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclDevCommCreate(comm, reqs, outDevComm)


cdef mcclResult_t mcclDevCommDestroy(mcclComm_t comm, const mcclDevComm_t* devComm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclDevCommDestroy(comm, devComm)


cdef mcclResult_t mcclGetLsaMultimemDevicePointer(mcclWindow_t window, size_t offset, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclGetLsaMultimemDevicePointer(window, offset, outPtr)


cdef mcclResult_t mcclGetLsaDevicePointer(mcclWindow_t window, size_t offset, int lsaRank, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclGetLsaDevicePointer(window, offset, lsaRank, outPtr)


cdef mcclResult_t mcclGetPeerDevicePointer(mcclWindow_t window, size_t offset, int peer, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR:
    return _mccl._mcclGetPeerDevicePointer(window, offset, peer, outPtr)
