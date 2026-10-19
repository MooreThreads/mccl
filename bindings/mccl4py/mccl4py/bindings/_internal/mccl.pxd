#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 2.30.0. Do not modify it directly.

from ..cymccl cimport *


###############################################################################
# Wrapper functions
###############################################################################

cdef mcclResult_t _mcclMemAlloc(void** ptr, size_t size) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclMemFree(void* ptr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclGetVersion(int* version) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclGetUniqueId(mcclUniqueId* uniqueId) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommInitRankConfig(mcclComm_t* comm, int nranks, mcclUniqueId commId, int rank, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommInitRank(mcclComm_t* comm, int nranks, mcclUniqueId commId, int rank) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommInitAll(mcclComm_t* comm, int ndev, const int* devlist) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommFinalize(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommDestroy(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommAbort(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommRevoke(mcclComm_t comm, int revokeFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommSplit(mcclComm_t comm, int color, int key, mcclComm_t* newcomm, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommShrink(mcclComm_t comm, int* excludeRanksList, int excludeRanksCount, mcclComm_t* newcomm, mcclConfig_t* config, int shrinkFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommGetUniqueId(mcclComm_t comm, mcclUniqueId* uniqueId) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommGrow(mcclComm_t comm, int nRanks, const mcclUniqueId* uniqueId, int rank, mcclComm_t* newcomm, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommInitRankScalable(mcclComm_t* newcomm, int nranks, int myrank, int nId, mcclUniqueId* commIds, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef const char* _mcclGetErrorString(mcclResult_t result) nogil except? NULL
cdef const char* _mcclGetLastError(mcclComm_t comm) nogil except? NULL
cdef mcclResult_t _mcclCommGetAsyncError(mcclComm_t comm, mcclResult_t* asyncError) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommCount(const mcclComm_t comm, int* count) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommMusaDevice(const mcclComm_t comm, int* device) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommUserRank(const mcclComm_t comm, int* rank) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommRegister(const mcclComm_t comm, void* buff, size_t size, void** handle) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommDeregister(const mcclComm_t comm, void* handle) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommSuspend(mcclComm_t comm, int flags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommResume(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommMemStats(mcclComm_t comm, mcclCommMemStat_t stat, uint64_t* value) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommWindowRegister(mcclComm_t comm, void* buff, size_t size, mcclWindow_t* win, int winFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommWindowDeregister(mcclComm_t comm, mcclWindow_t win) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclWinGetUserPtr(mcclComm_t comm, mcclWindow_t win, void** outUserPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclRedOpCreatePreMulSum(mcclRedOp_t* op, void* scalar, mcclDataType_t datatype, mcclScalarResidence_t residence, mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclRedOpDestroy(mcclRedOp_t op, mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclReduce(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclRedOp_t op, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclBcast(void* buff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclBroadcast(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclAllReduce(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclRedOp_t op, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount, mcclDataType_t datatype, mcclRedOp_t op, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount, mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclAlltoAll(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclGather(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclScatter(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclSend(const void* sendbuff, size_t count, mcclDataType_t datatype, int peer, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclRecv(void* recvbuff, size_t count, mcclDataType_t datatype, int peer, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclPutSignal(const void* localbuff, size_t count, mcclDataType_t datatype, int peer, mcclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclSignal(int peer, int sigIdx, int ctx, unsigned int flags, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclWaitSignal(int nDesc, mcclWaitSignalDesc_t* signalDescs, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclGroupStart() nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclGroupEnd() nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclGroupSimulateEnd(mcclSimInfo_t* simInfo) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclCommQueryProperties(mcclComm_t comm, mcclCommProperties_t* props) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclDevCommCreate(mcclComm_t comm, const mcclDevCommRequirements_t* reqs, mcclDevComm_t* outDevComm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclDevCommDestroy(mcclComm_t comm, const mcclDevComm_t* devComm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclGetLsaMultimemDevicePointer(mcclWindow_t window, size_t offset, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclGetLsaDevicePointer(mcclWindow_t window, size_t offset, int lsaRank, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t _mcclGetPeerDevicePointer(mcclWindow_t window, size_t offset, int peer, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
