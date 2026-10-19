/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _MCCL_DEVICE_CORE_H_
#define _MCCL_DEVICE_CORE_H_
#include <mccl.h>
#include "coop.h"
#include "utility.h"

#ifndef MCCL_GIN_MAX_CONTEXTS
#define MCCL_GIN_MAX_CONTEXTS MCCL_GIN_MAX_CONNECTIONS
#endif

struct mcclDevComm;
typedef struct mcclDevComm mcclDevComm_t;

struct mcclTeam;
typedef struct mcclTeam mcclTeam_t;

// typedef struct mcclWindow_vidmem* mcclWindow_t; // in mccl.h
typedef struct mcclWindow_vidmem mcclWindow_vidmem_t;

struct mcclMultimemHandle;
typedef struct mcclMultimemHandle mcclMultimemHandle_t;

typedef uint32_t mcclDevResourceHandle;
typedef mcclDevResourceHandle mcclDevResourceHandle_t;

typedef uint32_t mcclGinSignal_t;
typedef uint32_t mcclGinCounter_t;

#if __cplusplus
typedef struct alignas(uint64_t) {
  char opaque[16];
} mcclGinRequest_t;
#else
typedef struct {
  uint64_t opaque[2];
} mcclGinRequest_t;
#endif

struct mcclLsaBarrierHandle;
typedef struct mcclLsaBarrierHandle mcclLsaBarrierHandle_t;

struct mcclGinBarrierHandle;
typedef struct mcclGinBarrierHandle mcclGinBarrierHandle_t;

struct mcclLLA2AHandle;
typedef struct mcclLLA2AHandle mcclLLA2AHandle_t;

struct mcclTeam {
  int nRanks, rank, stride;
};

#if __cplusplus
template<typename T> struct mcclSymPtr;
#endif

#if __cplusplus
struct mcclTeamTagWorld {};
struct mcclTeamTagLsa {};
struct mcclTeamTagRail {};
#endif

struct mcclDevResourceRequirements;
typedef struct mcclDevResourceRequirements mcclDevResourceRequirements_t;
struct mcclTeamRequirements;
typedef struct mcclTeamRequirements mcclTeamRequirements_t;
struct mcclDevCommRequirements;
typedef struct mcclDevCommRequirements mcclDevCommRequirements_t;
// Host-side requirements and entry points are declared in host.h.
typedef uint32_t mcclCftLeId;
typedef mcclCftLeId mcclCftLeId_t;
typedef struct mcclCftBarrierHandle {
  mcclDevResourceHandle_t bufHandle;
  int nBarriers;
} mcclCftBarrierHandle_t;

typedef enum {
  MCCL_CFT_TEAM_FLAT, MCCL_CFT_TEAM_HIER_MULTIMEM, MCCL_CFT_TEAM_HIER_LSA,
} mcclCftTeamMode_t;
typedef enum { MCCL_CFT_NONE = 0, MCCL_CFT = 1, MCCL_CFT_MULTIMEM = 2 } mcclCftCap_t;
#define MCCL_GIN_MAX_ACTIVE_BACKENDS 4

////////////////////////////////////////////////////////////////////////////////
// Team API:

#if __cplusplus
MCCL_IR_EXTERN_C MCCL_HOST_DEVICE_INLINE mcclTeam mcclTeamWorld(mcclDevComm const&);
#endif
#ifndef __clang_llvm_bitcode_lib__
MCCL_EXTERN_C __host__ mcclTeam_t mcclTeamWorld(mcclComm_t);
#endif

#if __cplusplus
MCCL_IR_EXTERN_C MCCL_HOST_DEVICE_INLINE mcclTeam mcclTeamLsa(mcclDevComm const&);
#endif
#ifndef __clang_llvm_bitcode_lib__
MCCL_EXTERN_C __host__ mcclTeam_t mcclTeamLsa(mcclComm_t);
#endif

MCCL_EXTERN_C MCCL_HOST_DEVICE_INLINE bool mcclTeamRankIsMember(mcclTeam_t a, mcclTeam_t b, int bPeer);
MCCL_EXTERN_C MCCL_HOST_DEVICE_INLINE int mcclTeamRankToTeam(mcclTeam_t a, mcclTeam_t b, int bPeer);

#if __cplusplus
MCCL_IR_EXTERN_C MCCL_HOST_DEVICE_INLINE int mcclTeamRankToWorld(mcclDevComm const&, mcclTeam, int rank);
#endif
#ifndef __clang_llvm_bitcode_lib__
MCCL_EXTERN_C __host__ int mcclTeamRankToWorld(mcclComm_t, mcclTeam_t, int rank);
#endif

#if __cplusplus
MCCL_IR_EXTERN_C MCCL_HOST_DEVICE_INLINE int mcclTeamRankToLsa(mcclDevComm const&, mcclTeam, int rank);
#endif
#ifndef __clang_llvm_bitcode_lib__
MCCL_EXTERN_C __host__ int mcclTeamRankToLsa(mcclComm_t, mcclTeam_t, int rank);
#endif

MCCL_EXTERN_C MCCL_HOST_DEVICE_INLINE mcclTeam_t mcclTeamInnerFactor(mcclTeam_t parent, int innerSize);
MCCL_EXTERN_C MCCL_HOST_DEVICE_INLINE mcclTeam_t mcclTeamOuterFactor(mcclTeam_t parent, int innerSize);

// Interpret each team as a set of ranks. This function assumes that `subset`
// is a subset of `parent`. Thus the number of ranks in the set difference of
// `parent` minus `subset` is `super.nRanks - subset.nRanks`. Given `index` this
// function returns the index'th element of `parent` minus `subset`.
MCCL_EXTERN_C MCCL_HOST_DEVICE_INLINE int mcclTeamRankInDifference(mcclTeam_t parent, mcclTeam_t subset, int index);

// Equivalent to mcclTeamOuterFactor of lsa team.
#if __cplusplus
MCCL_IR_EXTERN_C MCCL_HOST_DEVICE_INLINE mcclTeam mcclTeamRail(mcclDevComm const&);
#endif
#ifndef __clang_llvm_bitcode_lib__
MCCL_EXTERN_C __host__ mcclTeam_t mcclTeamRail(mcclComm_t);
#endif

// Get offset of resource buffer within `comm.resourceWindow`.
MCCL_EXTERN_C MCCL_HOST_DEVICE_INLINE size_t mcclGetResourceBufferOffset(mcclDevResourceHandle_t);

#if MCCL_CHECK_MUSACC
MCCL_DEVICE_INLINE mcclSymPtr<char> mcclGetResourceBuffer(mcclDevComm const&, mcclDevResourceHandle);
#endif

////////////////////////////////////////////////////////////////////////////////
// Window API:

#if MCCL_CHECK_MUSACC
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void* mcclGetLocalPointer(mcclWindow_t w, size_t offset);
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void* mcclGetLsaPointer(mcclWindow_t w, size_t offset, int peer);
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void* mcclGetPeerPointer(mcclWindow_t w, size_t offset, int peer);
MCCL_DEVICE_INLINE void* mcclGetPeerPointer(mcclWindow_t w, size_t offset, mcclTeam tm, int peer);
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void* mcclGetMultimemPointer(mcclWindow_t w, size_t offset, mcclMultimemHandle mmHandle);
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void* mcclGetLsaMultimemPointer(mcclWindow_t w, size_t offset, mcclDevComm const&);
#endif

#if MCCL_CHECK_MUSACC
// Convenience for combining mcclGet***Pointer() with resource handle.
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void* mcclGetResourceBufferLocalPointer(mcclDevComm const&, mcclDevResourceHandle);
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void* mcclGetResourceBufferLsaPointer(mcclDevComm const&, mcclDevResourceHandle, int peer);
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void* mcclGetResourceBufferPeerPointer(mcclDevComm const&, mcclDevResourceHandle, mcclTeam, int peer);
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void* mcclGetResourceBufferMultimemPointer(mcclDevComm const&, mcclDevResourceHandle, mcclMultimemHandle);
MCCL_IR_EXTERN_C MCCL_DEVICE_INLINE void* mcclGetResourceBufferLsaMultimemPointer(mcclDevComm const&, mcclDevResourceHandle);
#endif

#endif // _MCCL_DEVICE_CORE_H_
