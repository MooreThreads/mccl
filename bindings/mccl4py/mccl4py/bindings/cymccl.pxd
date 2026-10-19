#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 2.30.0. Do not modify it directly.

from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t


###############################################################################
# Types (structs, enums, ...)
###############################################################################

# enums
ctypedef enum mcclResult_t "mcclResult_t":
    mcclSuccess "mcclSuccess" = 0
    mcclUnhandledMusaError "mcclUnhandledMusaError" = 1
    mcclSystemError "mcclSystemError" = 2
    mcclInternalError "mcclInternalError" = 3
    mcclInvalidArgument "mcclInvalidArgument" = 4
    mcclInvalidUsage "mcclInvalidUsage" = 5
    mcclRemoteError "mcclRemoteError" = 6
    mcclInProgress "mcclInProgress" = 7
    mcclTimeout "mcclTimeout" = 8
    mcclNumResults "mcclNumResults" = 9
    _MCCLRESULT_T_INTERNAL_LOADING_ERROR "_MCCLRESULT_T_INTERNAL_LOADING_ERROR" = -42

ctypedef enum mcclCommMemStat_t "mcclCommMemStat_t":
    mcclStatGpuMemSuspend "mcclStatGpuMemSuspend" = 0
    mcclStatGpuMemSuspended "mcclStatGpuMemSuspended" = 1
    mcclStatGpuMemPersist "mcclStatGpuMemPersist" = 2
    mcclStatGpuMemTotal "mcclStatGpuMemTotal" = 3

ctypedef enum mcclRedOp_dummy_t "mcclRedOp_dummy_t":
    mcclNumOps_dummy "mcclNumOps_dummy" = 5

ctypedef enum mcclRedOp_t "mcclRedOp_t":
    mcclSum "mcclSum" = 0
    mcclProd "mcclProd" = 1
    mcclMax "mcclMax" = 2
    mcclMin "mcclMin" = 3
    mcclAvg "mcclAvg" = 4
    mcclNumOps "mcclNumOps" = 5
    mcclMaxRedOp "mcclMaxRedOp" = (0x7fffffff >> (32 - (8 * sizeof(mcclRedOp_dummy_t))))

ctypedef enum mcclDataType_t "mcclDataType_t":
    mcclInt8 "mcclInt8" = 0
    mcclChar "mcclChar" = 0
    mcclUint8 "mcclUint8" = 1
    mcclInt32 "mcclInt32" = 2
    mcclInt "mcclInt" = 2
    mcclUint32 "mcclUint32" = 3
    mcclInt64 "mcclInt64" = 4
    mcclUint64 "mcclUint64" = 5
    mcclFloat16 "mcclFloat16" = 6
    mcclHalf "mcclHalf" = 6
    mcclFloat32 "mcclFloat32" = 7
    mcclFloat "mcclFloat" = 7
    mcclFloat64 "mcclFloat64" = 8
    mcclDouble "mcclDouble" = 8
    mcclBfloat16 "mcclBfloat16" = 9
    mcclFloat8e4m3 "mcclFloat8e4m3" = 10
    mcclFloat8e5m2 "mcclFloat8e5m2" = 11
    mcclNumTypes "mcclNumTypes" = 12

ctypedef enum mcclScalarResidence_t "mcclScalarResidence_t":
    mcclScalarDevice "mcclScalarDevice" = 0
    mcclScalarHostImmediate "mcclScalarHostImmediate" = 1

ctypedef enum mcclGinType_t "mcclGinType_t":
    MCCL_GIN_TYPE_NONE "MCCL_GIN_TYPE_NONE" = 0
    MCCL_GIN_TYPE_PROXY "MCCL_GIN_TYPE_PROXY" = 2
    MCCL_GIN_TYPE_GDAKI "MCCL_GIN_TYPE_GDAKI" = 3

ctypedef enum mcclGinConnectionType_t "mcclGinConnectionType_t":
    MCCL_GIN_CONNECTION_NONE "MCCL_GIN_CONNECTION_NONE" = 0
    MCCL_GIN_CONNECTION_FULL "MCCL_GIN_CONNECTION_FULL" = 1
    MCCL_GIN_CONNECTION_RAIL "MCCL_GIN_CONNECTION_RAIL" = 2


# types
cdef extern from *:
    """
    #include <musa_runtime.h>
    """
    ctypedef void* musaStream_t 'musaStream_t'


ctypedef uint32_t mcclDevResourceHandle_t 'mcclDevResourceHandle_t'
ctypedef uint32_t mcclGinSignal_t 'mcclGinSignal_t'
ctypedef uint32_t mcclGinCounter_t 'mcclGinCounter_t'
ctypedef void* mcclComm_t 'mcclComm_t'
ctypedef void* mcclWindow_t 'mcclWindow_t'
ctypedef void* mcclDevCommWindowTable_t 'mcclDevCommWindowTable_t'
ctypedef void* mcclGinWindow_t 'mcclGinWindow_t'
ctypedef struct mcclUniqueId 'mcclUniqueId':
    char internal[128]

ctypedef struct mcclConfig_t 'mcclConfig_t':
    size_t size
    unsigned int magic
    unsigned int version
    int blocking
    int cgaClusterSize
    int minCTAs
    int maxCTAs
    char* netName
    int splitShare
    int trafficClass
    char* commName
    int collnetEnable
    int CTAPolicy
    int shrinkShare
    int nvlsCTAs "mtlsCTAs"
    int nChannelsPerNetPeer
    int nvlinkCentricSched "mtlinkCentricSched"
    int graphUsageMode
    int numRmaCtx
    int maxP2pPeers
    int graphStreamOrdering
    int launchOrderImplicit
    int numRmaSig
    int rmaEagerInit
    int hostCftMode
    int mtlsHostMode

ctypedef struct mcclSimInfo_t 'mcclSimInfo_t':
    size_t size
    unsigned int magic
    unsigned int version
    float estimatedTime

ctypedef struct mcclWaitSignalDesc_t 'mcclWaitSignalDesc_t':
    int opCnt
    int peer
    int sigIdx
    int ctx

ctypedef struct mcclCommProperties_t 'mcclCommProperties_t':
    size_t size
    unsigned int magic
    unsigned int version
    int rank
    int nRanks
    int musaDev
    int nvmlDev
    uint8_t deviceApiSupport
    uint8_t multimemSupport
    mcclGinType_t ginType
    int nLsaTeams
    uint8_t hostRmaSupport
    mcclGinType_t railedGinType
    int ginSupportsStrongSignals
    int ginSupportsVASignals
    int ginSupportsCustomStride
    int ginBackendVersion
    int ginRankStride
    int ginFlushesAllPutsOnAnySignal
    int ginSupportsCFT

ctypedef struct mcclTeam_t 'mcclTeam_t':
    int nRanks
    int rank
    int stride

ctypedef struct mcclMultimemHandle_t 'mcclMultimemHandle_t':
    void* mcBasePtr

ctypedef struct mcclLsaBarrierHandle_t 'mcclLsaBarrierHandle_t':
    mcclDevResourceHandle_t bufHandle
    int nBarriers

ctypedef struct mcclGinBarrierHandle_t 'mcclGinBarrierHandle_t':
    mcclGinSignal_t signal0
    mcclDevResourceHandle_t unused

ctypedef struct mcclDevResourceRequirements_t 'mcclDevResourceRequirements_t':
    void* next
    size_t bufferSize
    size_t bufferAlign
    mcclDevResourceHandle_t* outBufferHandle
    int ginSignalCount
    int ginCounterCount
    mcclGinSignal_t* outGinSignalStart
    mcclGinCounter_t* outGinCounterStart

ctypedef struct mcclWindow_vidmem_t 'mcclWindow_vidmem_t':
    void* winHost
    char* lsaFlatBase
    int lsaRank
    int worldRank
    uint32_t stride4G
    uint32_t mcOffset4K
    uint32_t ginOffset4K
    mcclGinWindow_t ginWins[4]

ctypedef struct mcclTeamRequirements_t 'mcclTeamRequirements_t':
    void* next
    mcclTeam_t team
    uint8_t multimem
    mcclMultimemHandle_t* outMultimemHandle

ctypedef struct mcclDevComm_t 'mcclDevComm_t':
    int rank
    int nRanks
    uint32_t nRanks_rcp32
    int lsaRank
    int lsaSize
    uint32_t lsaSize_rcp32
    mcclDevCommWindowTable_t windowTable
    mcclWindow_t resourceWindow
    mcclWindow_vidmem_t resourceWindow_inlined
    mcclMultimemHandle_t lsaMultimem
    mcclLsaBarrierHandle_t lsaBarrier
    mcclGinBarrierHandle_t railGinBarrier
    uint8_t ginConnectionCount
    uint8_t ginNetDeviceTypes[4]
    void* ginHandles[4]
    uint32_t ginSignalBase
    int ginSignalCount
    uint32_t ginCounterBase
    int ginCounterCount
    uint64_t* ginSignalShadows
    uint32_t ginContextCount
    uint32_t ginContextBase
    uint8_t ginIsRailed
    uint32_t* abortFlag
    mcclLsaBarrierHandle_t hybridLsaBarrier
    mcclGinBarrierHandle_t hybridRailGinBarrier
    mcclGinBarrierHandle_t worldGinBarrier

ctypedef struct mcclDevCommRequirements_t 'mcclDevCommRequirements_t':
    size_t size
    unsigned int magic
    unsigned int version
    mcclDevResourceRequirements_t* resourceRequirementsList
    mcclTeamRequirements_t* teamRequirementsList
    uint8_t lsaMultimem
    int barrierCount
    int lsaBarrierCount
    int railGinBarrierCount
    int lsaLLA2ABlockCount
    int lsaLLA2ASlotCount
    uint8_t ginForceEnable
    int ginContextCount
    int ginSignalCount
    int ginCounterCount
    mcclGinConnectionType_t ginConnectionType
    uint8_t ginExclusiveContexts
    int ginQueueDepth
    int ginTrafficClass
    int worldGinBarrierCount
    uint8_t ginStrongSignalsRequired
    uint8_t ginVASignalsRequired
    int ginCustomStride
    uint8_t ginCFTRequired



###############################################################################
# Functions
###############################################################################

cdef mcclResult_t mcclMemAlloc(void** ptr, size_t size) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclMemFree(void* ptr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclGetVersion(int* version) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclGetUniqueId(mcclUniqueId* uniqueId) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommInitRankConfig(mcclComm_t* comm, int nranks, mcclUniqueId commId, int rank, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommInitRank(mcclComm_t* comm, int nranks, mcclUniqueId commId, int rank) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommInitAll(mcclComm_t* comm, int ndev, const int* devlist) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommFinalize(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommDestroy(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommAbort(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommRevoke(mcclComm_t comm, int revokeFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommSplit(mcclComm_t comm, int color, int key, mcclComm_t* newcomm, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommShrink(mcclComm_t comm, int* excludeRanksList, int excludeRanksCount, mcclComm_t* newcomm, mcclConfig_t* config, int shrinkFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommGetUniqueId(mcclComm_t comm, mcclUniqueId* uniqueId) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommGrow(mcclComm_t comm, int nRanks, const mcclUniqueId* uniqueId, int rank, mcclComm_t* newcomm, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommInitRankScalable(mcclComm_t* newcomm, int nranks, int myrank, int nId, mcclUniqueId* commIds, mcclConfig_t* config) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef const char* mcclGetErrorString(mcclResult_t result) nogil except? NULL
cdef const char* mcclGetLastError(mcclComm_t comm) nogil except? NULL
cdef mcclResult_t mcclCommGetAsyncError(mcclComm_t comm, mcclResult_t* asyncError) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommCount(const mcclComm_t comm, int* count) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommMusaDevice(const mcclComm_t comm, int* device) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommUserRank(const mcclComm_t comm, int* rank) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommRegister(const mcclComm_t comm, void* buff, size_t size, void** handle) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommDeregister(const mcclComm_t comm, void* handle) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommSuspend(mcclComm_t comm, int flags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommResume(mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommMemStats(mcclComm_t comm, mcclCommMemStat_t stat, uint64_t* value) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommWindowRegister(mcclComm_t comm, void* buff, size_t size, mcclWindow_t* win, int winFlags) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommWindowDeregister(mcclComm_t comm, mcclWindow_t win) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclWinGetUserPtr(mcclComm_t comm, mcclWindow_t win, void** outUserPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclRedOpCreatePreMulSum(mcclRedOp_t* op, void* scalar, mcclDataType_t datatype, mcclScalarResidence_t residence, mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclRedOpDestroy(mcclRedOp_t op, mcclComm_t comm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclReduce(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclRedOp_t op, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclBcast(void* buff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclBroadcast(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclAllReduce(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclRedOp_t op, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount, mcclDataType_t datatype, mcclRedOp_t op, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount, mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclAlltoAll(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclGather(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclScatter(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclSend(const void* sendbuff, size_t count, mcclDataType_t datatype, int peer, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclRecv(void* recvbuff, size_t count, mcclDataType_t datatype, int peer, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclPutSignal(const void* localbuff, size_t count, mcclDataType_t datatype, int peer, mcclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclSignal(int peer, int sigIdx, int ctx, unsigned int flags, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclWaitSignal(int nDesc, mcclWaitSignalDesc_t* signalDescs, mcclComm_t comm, musaStream_t stream) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclGroupStart() nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclGroupEnd() nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclGroupSimulateEnd(mcclSimInfo_t* simInfo) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclCommQueryProperties(mcclComm_t comm, mcclCommProperties_t* props) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclDevCommCreate(mcclComm_t comm, const mcclDevCommRequirements_t* reqs, mcclDevComm_t* outDevComm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclDevCommDestroy(mcclComm_t comm, const mcclDevComm_t* devComm) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclGetLsaMultimemDevicePointer(mcclWindow_t window, size_t offset, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclGetLsaDevicePointer(mcclWindow_t window, size_t offset, int lsaRank, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
cdef mcclResult_t mcclGetPeerDevicePointer(mcclWindow_t window, size_t offset, int peer, void** outPtr) nogil except? _MCCLRESULT_T_INTERNAL_LOADING_ERROR
