/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _MCCL_DEVICE_HOST_H_
#define _MCCL_DEVICE_HOST_H_

#include "impl/comm__types.h"

typedef struct mcclDevResourceRequirements {
  struct mcclDevResourceRequirements* next;
  size_t bufferSize, bufferAlign;
  mcclDevResourceHandle_t* outBufferHandle; // If non-null, target assigned during mcclDevCommCreate.
  int ginSignalCount;
  int ginCounterCount;
  mcclGinSignal_t* outGinSignalStart;
  mcclGinCounter_t* outGinCounterStart;
} mcclDevResourceRequirements_t;

typedef struct mcclTeamRequirements {
  struct mcclTeamRequirements* next;
  mcclTeam_t team;
  bool multimem;
  mcclMultimemHandle_t* outMultimemHandle; // If non-null, target assigned during mcclDevCommCreate.
} mcclTeamRequirements_t;

typedef struct mcclDevCommRequirements {
  /* attributes that users should never touch. */
  size_t size;
  unsigned int magic;
  unsigned int version;

  /* attributes that users are able to customize. */
  mcclDevResourceRequirements_t* resourceRequirementsList;
  mcclTeamRequirements_t* teamRequirementsList;

  bool lsaMultimem; // Enable multimem on lsa team

  int barrierCount;
  int lsaBarrierCount;
  int railGinBarrierCount;

  int lsaLLA2ABlockCount, lsaLLA2ASlotCount;

  bool ginForceEnable;

  int ginContextCount; // This is a hint, the actual context count in the devcomm may not match.
  int ginSignalCount; // Guaranteed to start at id=0
  int ginCounterCount; // Guaranteed to start at id=0
  mcclGinConnectionType_t ginConnectionType;
  bool ginExclusiveContexts;
  int ginQueueDepth;
  int ginTrafficClass;

  int worldGinBarrierCount;

  // Set to false if GIN strong signals will not be needed by the kernels using this devComm (defaults to true).
  // When false, the use of GIN strong signals results in undefined behavior.
  bool ginStrongSignalsRequired;

  // Set to false if GIN VA signals will not be needed by the kernels using this devComm (defaults to true).
  // When false, the use of GIN VA signals results in undefined behavior.
  union {
    bool ginVaSignalsRequired;
    bool ginVASignalsRequired; // MCCL capability-negotiation spelling.
  };

  // Stride of ranks to connect for GIN if ginConnectionType is MCCL_GIN_CONNECTION_CUSTOM_STRIDE.
  int ginCustomStride;

  mcclGinType_t ginType;
  // If true, initialize the devComm assuming the version of the device code is the same
  // as the runtime version of the MCCL library (i.e., the device code is JIT-compiled).
  // When true, the DevComm must be allocated according to devCommRuntimeVersionSize.
  bool useRuntimeVersion;

  union {
    int cftCaps; // Bitmask of mcclCftCap_t values.
    bool ginCFTRequired; // Legacy MCCL spelling; true requests MCCL_CFT.
  };
  int cftBarrierCount;
} mcclDevCommRequirements_t;

#define MCCL_DEV_COMM_REQUIREMENTS_V1_SIZE offsetof(mcclDevCommRequirements, ginStrongSignalsRequired)
#define MCCL_DEV_COMM_REQUIREMENTS_V2_SIZE sizeof(mcclDevCommRequirements)
#define MCCL_DEV_COMM_REQUIREMENTS_V2_MIN_VERSION MCCL_VERSION(2, 32, 3)

// clang-format off: maintain hand-formatted code
#define MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER {                               \
    sizeof(mcclDevCommRequirements_t),           /* size */                    \
    MCCL_API_MAGIC,                              /* magic */                   \
    MCCL_VERSION_CODE,                           /* version */                 \
    NULL,                                        /* resourceRequirementsList*/ \
    NULL,                                        /* teamRequirementsList */    \
    false,                                       /* lsaMultimem */             \
    0,                                           /* barrierCount */            \
    0,                                           /* lsaBarrierCount */         \
    0,                                           /* railGinBarrierCount */     \
    0,                                           /* lsaLLA2ABlockCount */      \
    0,                                           /* lsaLLA2ASlotCount */       \
    false,                                       /* ginForceEnable */          \
    4,                                           /* ginContextCount */         \
    0,                                           /* ginSignalCount */          \
    0,                                           /* ginCounterCount */         \
    MCCL_GIN_CONNECTION_NONE,                    /* ginConnectionType */       \
    false,                                       /* ginExclusiveContexts */    \
    0,                                           /* ginQueueDepth */           \
    MCCL_CONFIG_UNDEF_INT,                       /* ginTrafficClass */         \
    0,                                           /* worldGinBarrierCount */    \
    true,                                        /* ginStrongSignalsRequired */ \
    true,                                        /* ginVaSignalsRequired */     \
    1,                                           /* ginCustomStride      */     \
    MCCL_GIN_TYPE_NONE,                          /* ginType */                  \
    false,                                       /* useRuntimeVersion */        \
    MCCL_CFT_NONE,                               /* cftCaps */                 \
    0,                                           /* cftBarrierCount */         \
}
// clang-format on

////////////////////////////////////////////////////////////////////////////////
// Device communicator API:

MCCL_EXTERN_C mcclResult_t mcclCommQueryProperties(mcclComm_t comm, mcclCommProperties_t* props);
MCCL_EXTERN_C mcclResult_t mcclDevCommCreate(mcclComm_t comm, mcclDevCommRequirements_t const* reqs,
                                             mcclDevComm_t* outDevComm);
MCCL_EXTERN_C mcclResult_t mcclDevCommDestroy(mcclComm_t comm, mcclDevComm_t const* devComm);

////////////////////////////////////////////////////////////////////////////////
// Window API:

// VA pointer based query functions for host code
MCCL_EXTERN_C mcclResult_t mcclGetLsaMultimemDevicePointer(mcclWindow_t window, size_t offset, void** outPtr);
MCCL_EXTERN_C mcclResult_t mcclGetMultimemDevicePointer(mcclWindow_t window, size_t offset,
                                                        mcclMultimemHandle_t multimem, void** outPtr);
MCCL_EXTERN_C mcclResult_t mcclGetLsaDevicePointer(mcclWindow_t window, size_t offset, int lsaRank, void** outPtr);
MCCL_EXTERN_C mcclResult_t mcclGetPeerDevicePointer(mcclWindow_t window, size_t offset, int peer, void** outPtr);

////////////////////////////////////////////////////////////////////////////////
// Team API:
#ifndef __clang_llvm_bitcode_lib__

MCCL_EXTERN_C mcclTeam_t mcclTeamWorld(mcclComm_t comm);
MCCL_EXTERN_C mcclTeam_t mcclTeamLsa(mcclComm_t comm);
MCCL_EXTERN_C int mcclTeamRankToWorld(mcclComm_t comm, mcclTeam_t team, int rank);
MCCL_EXTERN_C int mcclTeamRankToLsa(mcclComm_t comm, mcclTeam_t team, int rank);
MCCL_EXTERN_C mcclTeam_t mcclTeamRail(mcclComm_t comm);

////////////////////////////////////////////////////////////////////////////////
#endif // !__clang_llvm_bitcode_lib__
// Device resource requirement API:

MCCL_EXTERN_C mcclResult_t mcclLsaBarrierCreateRequirement(
  mcclTeam_t team, int nBarriers, mcclLsaBarrierHandle_t* outHandle, mcclDevResourceRequirements_t* outReq);
MCCL_EXTERN_C mcclResult_t mcclGinBarrierCreateRequirement(mcclComm_t comm, mcclTeam_t team, int nBarriers,
                                                           mcclGinBarrierHandle_t* outHandle,
                                                           mcclDevResourceRequirements_t* outReq);
MCCL_EXTERN_C int mcclLLA2ACalcSlots(int maxElts, int maxEltSize);
MCCL_EXTERN_C mcclResult_t mcclLLA2ACreateRequirement(int nBlocks, int nSlots, mcclLLA2AHandle_t* outHandle,
                                                      mcclDevResourceRequirements_t* outReq);

#if defined(MCCL_OS_WINDOWS)
MCCL_EXTERN_C mcclResult_t mcclGinOutboxCreateRequirement(int nBlocks, int size_log2, mcclGinOutboxHandle* outHandle,
                                                          mcclDevResourceRequirements* outReq);
MCCL_EXTERN_C mcclResult_t mcclGinInboxA2ACreateRequirement(
  mcclTeam peers, int nBlocks, int size_log2, mcclGinInboxA2AHandle* outHandle, mcclDevResourceRequirements* outReq);
#endif

#endif // _MCCL_DEVICE_HOST_H_
