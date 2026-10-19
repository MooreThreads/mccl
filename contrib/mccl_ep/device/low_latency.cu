/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * Portions of this file are adapted from DeepEP (https://github.com/deepseek-ai/DeepEP).
 * Copyright (c) 2025 DeepSeek. Licensed under the MIT License.
 * SPDX-License-Identifier: MIT
 */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include "mccl_device.h"
#include "device_primitives.cuh"
#include <musa.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#ifndef MCCL_EP_LL_SPLIT_LOGFMT_SEND
#define MCCL_EP_LL_SPLIT_LOGFMT_SEND 1
#endif

#ifndef MCCL_EP_LL_SCALAR_COMBINE_RECV
#define MCCL_EP_LL_SCALAR_COMBINE_RECV 1
#endif

#ifndef MCCL_EP_LL_SPLIT_FOR_TME_RECV
#define MCCL_EP_LL_SPLIT_FOR_TME_RECV 1
#endif

#ifndef MCCL_EP_LL_COMBINE_SCALAR_RECV_TOKEN_GRID
#define MCCL_EP_LL_COMBINE_SCALAR_RECV_TOKEN_GRID 1
#endif

#ifndef MCCL_EP_LL_COMBINE_VECTOR_RECV
#define MCCL_EP_LL_COMBINE_VECTOR_RECV 1
#endif

#ifndef MCCL_EP_LL_DISPATCH_COUNT_FROM_SEND
#define MCCL_EP_LL_DISPATCH_COUNT_FROM_SEND 1
#endif

#ifndef MCCL_EP_LL_DISPATCH_SMALL_TOKEN_MAX_WARPS
#define MCCL_EP_LL_DISPATCH_SMALL_TOKEN_MAX_WARPS 12
#endif


#ifndef MCCL_EP_LL_DISPATCH_P2P_COPY_UNROLL
#define MCCL_EP_LL_DISPATCH_P2P_COPY_UNROLL 8
#endif

#ifndef MCCL_EP_LL_DISPATCH_P2P_VECTOR_STORE
#define MCCL_EP_LL_DISPATCH_P2P_VECTOR_STORE 1
#endif

#ifndef MCCL_EP_LL_DISPATCH_RECV_VECTOR_STORE
#define MCCL_EP_LL_DISPATCH_RECV_VECTOR_STORE 1
#endif

#ifndef MCCL_EP_LL_DISPATCH_WEAK_P2P_COUNT_STORE
#define MCCL_EP_LL_DISPATCH_WEAK_P2P_COUNT_STORE 0
#endif

#ifndef MCCL_EP_LL_DISPATCH_FORCE_P2P_FAST_PATH
#define MCCL_EP_LL_DISPATCH_FORCE_P2P_FAST_PATH 0
#endif

#ifndef MCCL_EP_LL_DISPATCH_SKIP_PRE_RECV_GRID_SYNC
#define MCCL_EP_LL_DISPATCH_SKIP_PRE_RECV_GRID_SYNC 0
#endif

#ifndef MCCL_EP_LL_DISPATCH_P2P_COALESCED_TOPK_COPY
#define MCCL_EP_LL_DISPATCH_P2P_COALESCED_TOPK_COPY 0
#endif

#ifndef MCCL_EP_LL_DISPATCH_COUNT_FROM_SEND_MAX_TOKENS
#define MCCL_EP_LL_DISPATCH_COUNT_FROM_SEND_MAX_TOKENS 256
#endif

#ifndef MCCL_EP_LL_COMBINE_SCALAR_RECV_MAX_WARPS
#define MCCL_EP_LL_COMBINE_SCALAR_RECV_MAX_WARPS 2
#endif

#ifndef MCCL_EP_LL_COMBINE_SPLIT_RECV_WAIT_REDUCE
#define MCCL_EP_LL_COMBINE_SPLIT_RECV_WAIT_REDUCE 1
#endif

#ifndef MCCL_EP_LL_COMBINE_RECV_WAIT_MAX_WARPS
#define MCCL_EP_LL_COMBINE_RECV_WAIT_MAX_WARPS 2
#endif

#ifndef MCCL_EP_LL_COMBINE_SCALAR_RECV_REDUCE_MAX_WARPS
#define MCCL_EP_LL_COMBINE_SCALAR_RECV_REDUCE_MAX_WARPS 8
#endif

#ifndef MCCL_EP_LL_COMBINE_P2P_COPY_UNROLL
#define MCCL_EP_LL_COMBINE_P2P_COPY_UNROLL 8
#endif

#ifndef MCCL_EP_LL_COMBINE_P2P_VECTOR_STORE
#define MCCL_EP_LL_COMBINE_P2P_VECTOR_STORE 1
#endif

namespace mccl_ep {

__forceinline__ __device__ void grid_sync(int* barrier, int num_blocks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        int phase = ld_acquire_global(barrier + 1);
        int arrived = atomicAdd(barrier, 1);
        if (arrived == num_blocks - 1) {
            st_release_sys_global(barrier, 0);
            memory_fence();
            atomic_add_release_global(barrier + 1, 1);
        } else {
            while (ld_acquire_global(barrier + 1) == phase) {}
        }
    }
    __syncthreads();
}

namespace internode_ll {

static inline bool llCombineFusedCooperativeEnabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("MCCL_EP_LL_COMBINE_FUSED_COOPERATIVE");
        return value == nullptr or std::atoi(value) != 0;
    }();
    return enabled;
}

static inline int llCombineFusedMaxWarps(int numCombinedTokens, int numExperts) {
    static const int requestedWarps = []() {
        const char* value = std::getenv("MCCL_EP_LL_COMBINE_FUSED_MAX_WARPS");
        const int requested = value == nullptr ? 0 : std::atoi(value);
        return requested >= 2 && requested <= 16 && requested % 2 == 0 ? requested : 0;
    }();
    if (requestedWarps != 0)
        return requestedWarps;

    // Small-token Combine benefits from a 128-block token grid with 8 warps.
    // Once recv-reduce work reaches the expert count, more warps with the
    // automatic expert grid provide better sustained reduction throughput.
    return numCombinedTokens >= numExperts ? 16 : 8;
}

static inline int llCombineFusedWarpGroups(int autoWarpGroups, int maxWarps) {
    static const int requested = []() {
        const char* value = std::getenv("MCCL_EP_LL_COMBINE_FUSED_WARP_GROUPS");
        return value == nullptr ? 2 : std::atoi(value);
    }();
    if (requested > 0 && requested <= 15 && maxWarps % requested == 0 &&
        maxWarps / requested >= 2)
        return requested;
    return autoWarpGroups;
}

static inline bool llCooperativeLaunchSupported() {
    static const bool supported = []() {
        int device = 0;
        int value = 0;
        return musaGetDevice(&device) == musaSuccess &&
            musaDeviceGetAttribute(&value, musaDevAttrCooperativeLaunch, device) == musaSuccess &&
            value != 0;
    }();
    return supported;
}

template <typename Kernel, typename... Args>
static inline musaError_t launchCooperativeKernel(
    Kernel kernel, dim3 grid, dim3 block, size_t smem, musaStream_t stream, Args... args) {
    void* params[] = {static_cast<void*>(&args)...};
    return musaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(kernel), grid, block, params, smem, stream);
}

static inline int calcWarpGroups(int numExperts, int numDeviceSms,
                                 int maxNumWarps, int maxWarpGroups) {
    int numWarpGroups = ceil_div(numExperts, numDeviceSms);
    const int maxGroupsByWarps = maxNumWarps / 2;
    if (numWarpGroups > maxGroupsByWarps)
        numWarpGroups = maxGroupsByWarps;
    if (numWarpGroups > maxWarpGroups)
        numWarpGroups = maxWarpGroups;
    if (numWarpGroups < 1)
        numWarpGroups = 1;
    return numWarpGroups;
}

__forceinline__ __device__ void tmeStoreDesc1dInline(
    const void* smemPtr, const MUtensorDescriptor& desc, int numBytes, int byteOffset) {
    __musa::memcpy(smemPtr, &desc, numBytes, byteOffset);
}

__forceinline__ __device__ void warpGroupSync(int* counters,
                                              int* phases,
                                              int warpGroupId,
                                              int laneId,
                                              int numWarpsPerGroup) {
    __syncwarp();
    if (laneId == 0) {
        volatile int* volatilePhases = phases;
        const int phase = volatilePhases[warpGroupId];
        const int count = atomicAdd(counters + warpGroupId, 1);
        if (count == numWarpsPerGroup - 1) {
            counters[warpGroupId] = 0;
            __threadfence_block();
            volatilePhases[warpGroupId] = phase ^ 1;
        } else {
            while (volatilePhases[warpGroupId] == phase) {
            }
        }
    }
    __syncwarp();
}

template <bool useWarpSync = false>
__forceinline__ __device__ bool isRankMasked(int* rankMask, int rank) {
    if (rankMask == nullptr) {
        return false;
    }
    if constexpr (useWarpSync) {
        return __shfl_sync(0xffffffff, ld_acquire_global(rankMask + rank), 0) != 0;
    } else {
        return ld_acquire_global(rankMask + rank) != 0;
    }
}
__device__ __constant__ bool dP2pDisabled = false;

__forceinline__ __device__ uint64_t mcclGetP2pPtr(const uint64_t& dstPtr,
    const size_t& offset,
    const int& rank,
    const int& dstRank,
    const int& expertIdx,
    const mcclWindow_t* mcclWindows,
    mcclDevComm* devComms) {
    // Local rank, no need for peer mapping
    if (rank == dstRank) {
        return dstPtr;
    }

    // If P2P is globally disabled, always use RDMA path
    if (dP2pDisabled) {
        return 0;
    }

    // P2P/NVLink only works between ranks on the same node (LSA team)
    // Use MCCL team APIs to check if dstRank is in the same LSA team.
    // Always use commId=0: single devComm with all GIN contexts (1-comm N-context design).
    constexpr int commId = 0;
    mcclTeam lsa = mcclTeamLsa(devComms[commId]);
    mcclTeam world = mcclTeamWorld(devComms[commId]);
    if (!mcclTeamRankIsMember(lsa, world, dstRank))
        return 0;  // Different nodes (not in same LSA team), must use RDMA

    auto const p2pPtr = reinterpret_cast<uint64_t>(mcclGetPeerPointer(mcclWindows[commId],
                                                                       offset, dstRank));

    return p2pPtr ? p2pPtr : 0;
}

__forceinline__ __device__ bool allRanksP2pReachable(
    size_t recvOff,
    int currRank,
    int numRanks,
    const mcclWindow_t* windows,
    mcclDevComm* devComms) {
    #pragma unroll 1
    for (int rank = 0; rank < numRanks; ++rank) {
        if (mcclGetP2pPtr(0x1, recvOff, currRank, rank, 0, windows, devComms) == 0)
            return false;
    }
    return true;
}

__forceinline__ __device__ uint64_t mcclGetSingleNodeP2pPtr(uint64_t dstPtr,
                                                            size_t offset,
                                                            int currRank,
                                                            int dstRank,
                                                            const mcclWindow_t* windows) {
    if (currRank == dstRank)
        return dstPtr;
    constexpr int commId = 0;
    return reinterpret_cast<uint64_t>(
        mcclGetPeerPointer(windows[commId], offset, dstRank));
}

template<int kUnroll>
__forceinline__ __device__ void warpCopyInt4VectorStore(
    int laneId,
    size_t numInt4,
    int4* __restrict__ dst,
    const int4* __restrict__ src) {
    constexpr int kLoopStride = 32 * kUnroll;
    int4 values[kUnroll];
    for (int i = laneId; i < static_cast<int>((numInt4 / kLoopStride) * kLoopStride); i += kLoopStride) {
        #pragma unroll
        for (int j = 0; j < kUnroll; ++j)
            values[j] = src[i + j * 32];
        #pragma unroll
        for (int j = 0; j < kUnroll; ++j)
            dst[i + j * 32] = values[j];
    }
    const int tailBase = static_cast<int>((numInt4 / kLoopStride) * kLoopStride) + laneId;
    #pragma unroll
    for (int j = 0; j < kUnroll; ++j) {
        if (tailBase + j * 32 < static_cast<int>(numInt4))
            values[j] = src[tailBase + j * 32];
    }
    #pragma unroll
    for (int j = 0; j < kUnroll; ++j) {
        if (tailBase + j * 32 < static_cast<int>(numInt4))
            dst[tailBase + j * 32] = values[j];
    }
}

// ============================================================================
// Helper functions for dispatch kernel modularization
// ============================================================================

// Cast BF16 data to FP8 and write to send buffer, or copy BF16 data directly
template<bool kUseFP8>
__forceinline__ __device__ void castAndWriteToSendBuf(
    const int4* srcDataInt4,
    typename std::conditional<kUseFP8, int2, int4>::type* sendBufVec,
    float* sendBufScales,
    int threadId,
    int numThreads,
    int laneId,
    int hiddenBf16Int4,
    bool roundScale) {
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(mt_bfloat16);
    constexpr int kNumPerChannels = 128;

    #pragma unroll
    for (int i = threadId; i < hiddenBf16Int4; i += numThreads) {
        auto dataInt4 = __ldg(srcDataInt4 + i);

        if constexpr (kUseFP8) {
            // Calculate local amax
            auto bf16Data = reinterpret_cast<mt_bfloat16*>(&dataInt4);
            float fp32Data[kNumElemsPerRead];
            float amax = kFP8Margin, scale, scaleInv;
            #pragma unroll
            for (int j = 0; j < kNumElemsPerRead; ++j) {
                fp32Data[j] = static_cast<float>(bf16Data[j]);
                amax = fmaxf(amax, fabsf(fp32Data[j]));
            }

            // Reduce amax and scale
            EP_STATIC_ASSERT(kNumElemsPerRead * 32 / kNumPerChannels == 2, "Invalid vectorization");
            amax = warp_reduce_max<16>(amax);
            calculate_fp8_scales(amax, scale, scaleInv, roundScale);
            if (laneId == 0 or laneId == 16)
                sendBufScales[i * kNumElemsPerRead / 128] = scaleInv;

            // Cast into send buffer
            typename std::conditional<kUseFP8, int2, int4>::type dataInt2;
            auto fp8x2Data = reinterpret_cast<__mt_fp8x2_storage_t*>(&dataInt2);
            #pragma unroll
            for (int j = 0; j < kNumElemsPerRead; j += 2) {
                float2 fp32x2 = {fp32Data[j] * scale, fp32Data[j + 1] * scale};
                fp8x2Data[j / 2] = __musa_cvt_float2_to_fp8x2(fp32x2, __MT_SATFINITE, __MT_E4M3);
            }
            sendBufVec[i] = dataInt2;
        } else {
            // Reinterpret-cast is for C++14 compatibility
            sendBufVec[i] = *reinterpret_cast<typename std::conditional<kUseFP8, int2, int4>::type*>(&dataInt4);
        }
    }
}

// Send a token directly through the single-node P2P path. This keeps the hot
// BF16 dispatch path out of the RDMA/send-buffer fallback code shape.
__forceinline__ __device__ void sendTokenP2pDirect(
    const int4* directSrcDataInt4,
    uint64_t recvPtr,
    size_t expectedDstOffset,
    int tokenIdx,
    int dstRank,
    int dstExpertLocalIdx,
    int currRank,
    const mcclWindow_t* windows,
    mcclDevComm* devComms,
    int laneId,
    size_t directPayloadInt4) {
    const auto dstP2pPtr = mcclGetP2pPtr(recvPtr, expectedDstOffset, currRank,
                                         dstRank, dstExpertLocalIdx, windows, devComms);
    if (dstP2pPtr == 0)
        return;

    auto* recvDataInt4 = reinterpret_cast<int4*>(dstP2pPtr);
    if (laneId == 0) {
        const int4 header = {tokenIdx, 0, 0, 0};
        st_na_global(recvDataInt4, header);
    }
#if MCCL_EP_LL_DISPATCH_P2P_VECTOR_STORE
    warpCopyInt4VectorStore<MCCL_EP_LL_DISPATCH_P2P_COPY_UNROLL>(
        laneId, directPayloadInt4, recvDataInt4 + 1, directSrcDataInt4);
#else
    UNROLLED_WARP_COPY(MCCL_EP_LL_DISPATCH_P2P_COPY_UNROLL, laneId,
                       directPayloadInt4, recvDataInt4 + 1,
                       directSrcDataInt4, ld_nc_global, st_na_global);
#endif
    __syncwarp();
}

__forceinline__ __device__ void sendTokenP2pDirectPtr(
    const int4* directSrcDataInt4,
    uint64_t dstP2pPtr,
    int tokenIdx,
    int laneId,
    size_t directPayloadInt4) {
    auto* recvDataInt4 = reinterpret_cast<int4*>(dstP2pPtr);
    if (laneId == 0) {
        const int4 header = {tokenIdx, 0, 0, 0};
        st_na_global(recvDataInt4, header);
    }
#if MCCL_EP_LL_DISPATCH_P2P_VECTOR_STORE
    warpCopyInt4VectorStore<MCCL_EP_LL_DISPATCH_P2P_COPY_UNROLL>(
        laneId, directPayloadInt4, recvDataInt4 + 1, directSrcDataInt4);
#else
    UNROLLED_WARP_COPY(MCCL_EP_LL_DISPATCH_P2P_COPY_UNROLL, laneId,
                       directPayloadInt4, recvDataInt4 + 1,
                       directSrcDataInt4, ld_nc_global, st_na_global);
#endif
    __syncwarp();
}

// Send a token via RDMA or P2P
__forceinline__ __device__ void sendToken(
    const int* sendBufSrcIdx,
    const int4* directSrcDataInt4,
    uint64_t recvPtr,
    size_t expectedDstOffset,
    int tokenIdx,
    size_t sendOff,
    size_t numBytesPerMsg,
    int dstRank,
    int dstExpertLocalIdx,
    int currRank,
    int* rankMask,
    const mcclWindow_t* windows,
    mcclDevComm* devComms,
    int laneId,
    size_t numInt4PerMsg,
    size_t directPayloadInt4) {
    const auto dstP2pPtr = mcclGetP2pPtr(recvPtr, expectedDstOffset, currRank,
                                         dstRank, dstExpertLocalIdx, windows, devComms);

    if (not isRankMasked<true>(rankMask, dstRank)) {
        if (dstP2pPtr == 0) {
            if (laneId == 0) {
                size_t expectedSrcOffset = sendOff + tokenIdx * numBytesPerMsg;
                constexpr int commId = 0;
                auto ctxId = dstExpertLocalIdx % MAX_MCCL_GIN_CTX_PER_COMM;
                mcclGin net(devComms[commId], ctxId);
                mcclTeam world = mcclTeamWorld(devComms[commId]);
                auto mcclWindow = windows[commId];
                net.put(world,
                        dstRank,
                        mcclWindow,
                        expectedDstOffset,
                        mcclWindow,
                        expectedSrcOffset,
                        numBytesPerMsg,
                        mcclGin_None{},  // no signal
                        mcclGin_None{},  // no counter
                        mcclCoopThread());             
            }
        } else {
            // NOTES: only 2 load iterations for 7K hidden with 8 unrolls
            // Copy entire message including index from sendBufSrcIdx to dstP2pPtr
            const auto* sendDataInt4 = reinterpret_cast<const int4*>(sendBufSrcIdx);
            auto* recvDataInt4 = reinterpret_cast<int4*>(dstP2pPtr);
            if (directSrcDataInt4 != nullptr) {
                if (laneId == 0) {
                    const int4 header = {tokenIdx, 0, 0, 0};
                    st_na_global(recvDataInt4, header);
                }
#if MCCL_EP_LL_DISPATCH_P2P_VECTOR_STORE
                warpCopyInt4VectorStore<MCCL_EP_LL_DISPATCH_P2P_COPY_UNROLL>(
                    laneId, directPayloadInt4, recvDataInt4 + 1, directSrcDataInt4);
#else
                UNROLLED_WARP_COPY(MCCL_EP_LL_DISPATCH_P2P_COPY_UNROLL, laneId,
                                   directPayloadInt4, recvDataInt4 + 1,
                                   directSrcDataInt4, ld_nc_global, st_na_global);
#endif
            } else {
                UNROLLED_WARP_COPY(MCCL_EP_LL_DISPATCH_P2P_COPY_UNROLL, laneId,
                                   numInt4PerMsg, recvDataInt4, sendDataInt4,
                                   ld_nc_global, st_na_global);
            }
            __syncwarp();
            if (directSrcDataInt4 == nullptr) {
                memory_fence();
                __syncwarp();
            }
        }
    }
}

// Clean next receive count buffer
__forceinline__ __device__ void cleanNextRecvCntBuf(
    int* nextRecvCntBuf,
    int nextRecvCntBufSize,
    int laneId) {
    if (!dP2pDisabled) {
        #pragma unroll
        for (int i = laneId; i < nextRecvCntBufSize; i += 32)
            nextRecvCntBuf[i] = 0;
        __syncwarp();
        if (laneId == 0)
            memory_fence();
    }
}

// Count tokens per expert from topk indices
__forceinline__ __device__ void countTokensPerExpert(
    const int64_t* inTopkIdx,
    int numTokens,
    int numTopk,
    int expertBeginIdx,
    int expertEndIdx,
    int* expertCount,
    int* sharedNumTokensSentPerExpert,
    int* expertDone,
    int laneId) {

    // Per lane count
    #pragma unroll 8
    for (int i = laneId; i < numTokens * numTopk; i += 32) {
        auto idx = static_cast<int>(__ldg(inTopkIdx + i));
        if (idx >= expertBeginIdx and idx < expertEndIdx)
            expertCount[idx - expertBeginIdx]++;
    }

    // Warp reduce
    #pragma unroll
    for (int i = expertBeginIdx; i < expertEndIdx; ++i) {
        auto sum = warp_reduce_sum(expertCount[i - expertBeginIdx]);
        if (laneId == 0) {
            sharedNumTokensSentPerExpert[i - expertBeginIdx] = sum;
            atomic_add_release_global(expertDone + i, FINISHED_SUM_TAG - sum);
        }
    }
}

// Send expert count to destination rank
__forceinline__ __device__ void sendExpertCount(
    int numTokensSent,
    int dstRank,
    int dstExpertLocalIdx,
    int currRank,
    int numRanks,
    uint64_t recvCntPtr,
    size_t recvCntOffset,
    int* recvCntBuf,
    int* rankMask,
    unsigned signalsBase,
    const mcclWindow_t* windows,
    mcclDevComm* devComms) {
    const auto dstP2pPtr = mcclGetP2pPtr(recvCntPtr, recvCntOffset, currRank, dstRank,
                                          dstExpertLocalIdx, windows, devComms);

    if (not isRankMasked(rankMask, dstRank)) {
        if (dstP2pPtr == 0) {
            constexpr int commId = 0;
            auto ctxId = dstExpertLocalIdx % MAX_MCCL_GIN_CTX_PER_COMM;
            auto signalId = signalsBase + dstExpertLocalIdx * numRanks + currRank;
            mcclGin net(devComms[commId], ctxId);
            mcclTeam world = mcclTeamWorld(devComms[commId]);
            auto mcclWindow = windows[commId];
            net.put(world,
                    dstRank,
                    mcclWindow,
                    recvCntOffset,
                    mcclWindow,
                    0,
                    0,  // 0 bytes transfer
                    mcclGin_SignalAdd{signalId, static_cast<uint64_t>(numTokensSent) + 1},
                    mcclGin_None{},  // no counter
                    mcclCoopThread());
        } else {
#if MCCL_EP_LL_DISPATCH_WEAK_P2P_COUNT_STORE
            st_na_global(reinterpret_cast<int*>(dstP2pPtr), -numTokensSent - 1);
#else
            st_release_sys_global(reinterpret_cast<int*>(dstP2pPtr), -numTokensSent - 1);
#endif
        }
    }
}

// Wait for receive tokens to arrive and return count
__forceinline__ __device__ int waitForRecvTokens(
    int srcRank,
    int localExpertIdx,
    int currRank,
    int numRanks,
    size_t recvCntOff,
    int* recvCntBuf,
    int* rankMask,
    unsigned signalsBase,
    const mcclWindow_t* windows,
    mcclDevComm* devComms,
    int* recvStats,
    int64_t* waitStats) {
    auto startTime = clock64();
    uint64_t waitRecvCost = 0;
    int numRecvTokens = 0;

    if (not isRankMasked(rankMask, srcRank)) {
        size_t srcOffset = recvCntOff + (localExpertIdx * numRanks + srcRank) * sizeof(int);
        auto srcP2pPtr = (srcRank == currRank)
            ? reinterpret_cast<uint64_t>(recvCntBuf + localExpertIdx * numRanks + srcRank)
            : mcclGetP2pPtr(0x01, srcOffset, currRank, srcRank, localExpertIdx, windows, devComms);

        if (srcP2pPtr == 0) {
            constexpr int commId = 0;
            auto ctxId = localExpertIdx % MAX_MCCL_GIN_CTX_PER_COMM;
            mcclGin net(devComms[commId], ctxId);
            uint64_t curValue;
            do {
                curValue = net.readSignal(signalsBase + localExpertIdx * numRanks + srcRank);
            } while (curValue < 1                                                       // data not arrived
                     && (waitRecvCost = clock64() - startTime) <= NUM_TIMEOUT_CYCLES  // not timeout
            );
            net.resetSignal(signalsBase + localExpertIdx * numRanks + srcRank);
            numRecvTokens = -(int)curValue;
        } else {
            while ((numRecvTokens = ld_acquire_sys_global((recvCntBuf + localExpertIdx * numRanks + srcRank))) ==
                       0                                                               // data not arrived
                   && (waitRecvCost = clock64() - startTime) <= NUM_TIMEOUT_CYCLES  // not timeout
                  );
        }
    }

    // Do not receive tokens if rank timeout or masked
    if (numRecvTokens == 0)
        numRecvTokens = -1;

    // Mask rank if timeout
    if (waitRecvCost > NUM_TIMEOUT_CYCLES) {
        if (rankMask != nullptr)
            atomicExch(rankMask + srcRank, 1);
    }

    numRecvTokens = -numRecvTokens - 1;

    // Add stats for diagnosis
    if (recvStats != nullptr)
        atomicAdd(recvStats + localExpertIdx, numRecvTokens);
    if (waitStats != nullptr)
        atomicAdd(reinterpret_cast<unsigned long long*>(waitStats + srcRank), waitRecvCost);

    return numRecvTokens;
}

// Copy received token data and scales
template<bool kUseFP8, bool kUseUE8M0>
__forceinline__ __device__ void copyRecvTokenData(
    const uint8_t* recvBufUint8,
    int tokenIdx,
    int recvTokenBeginIdx,
    int4* outDataInt4,
    int* outSrcInfo,
    typename std::conditional<kUseUE8M0, uint8_t, float>::type* outScales,
    int hiddenInt4,
    int hiddenBytes,
    int numScales,
    int numBytesPerMsg,
    int maxTokensPerRank,
    int numRanks,
    int laneId) {
    using scale_t = std::conditional_t<kUseUE8M0, uint8_t, float>;
    using packed_t = std::conditional_t<kUseUE8M0, uint32_t, float>;

    // Copy source info
    const auto recvBufSrcIdx = reinterpret_cast<const int*>(recvBufUint8 + tokenIdx * numBytesPerMsg);
    if (laneId == 0)
        outSrcInfo[recvTokenBeginIdx + tokenIdx] = ld_nc_global(recvBufSrcIdx);
    __syncwarp();

    // Copy data
    // NOTES: only 2 load iterations for 7K hidden with 7 unrolls
    const auto recvDataInt4 = reinterpret_cast<const int4*>(reinterpret_cast<const uint8_t*>(recvBufSrcIdx) + sizeof(int4));
    const auto outDataInt4Ptr = outDataInt4 + (recvTokenBeginIdx + tokenIdx) * hiddenInt4;
#if MCCL_EP_LL_DISPATCH_RECV_VECTOR_STORE
    if constexpr (!kUseFP8) {
        warpCopyInt4VectorStore<7>(laneId, hiddenInt4, outDataInt4Ptr, recvDataInt4);
    } else
#endif
    UNROLLED_WARP_COPY(7, laneId, hiddenInt4, outDataInt4Ptr, recvDataInt4, ld_nc_global, st_na_global);

    // Copy scales
    if constexpr (kUseFP8) {
        // Equivalent CuTe layout:
        //   (num_tokens, (num_packed, num_elems_per_pack)):(num_elems_per_pack, (num_tokens * num_elems_per_pack, 1))
        const auto recvScales = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(recvDataInt4) + hiddenBytes);
        const auto numElemsPerPack = static_cast<int>(sizeof(packed_t) / sizeof(scale_t));
        const auto tokenIdxFinal = recvTokenBeginIdx + tokenIdx;
        const auto tokenStride = numElemsPerPack;
        const auto packStride = numRanks * maxTokensPerRank * numElemsPerPack;
        if (laneId < numScales) {
            const auto packIdx = laneId / numElemsPerPack;
            const auto elemIdx = laneId % numElemsPerPack;
            auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(recvScales + laneId));
            outScales[tokenIdxFinal * tokenStride + packIdx * packStride + elemIdx] = scale;
        }
        if (laneId + 32 < numScales) {
            const auto packIdx = (laneId + 32) / numElemsPerPack;
            const auto elemIdx = (laneId + 32) % numElemsPerPack;
            auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(recvScales + laneId + 32));
            outScales[tokenIdxFinal * tokenStride + packIdx * packStride + elemIdx] = scale;
        }
    }
}

template <bool kUseFP8, bool kUseUE8M0, int kHidden, bool kP2pOnly = false>
__global__ __launch_bounds__(1024, 1) void dispatch(// INPUT
                                                    const void* inData,
                                                    const int64_t* inTopkIdx,
                                                    int* rankMask,
                                                    // OUTPUT
                                                    void* outDataBuf,
                                                    void* outScalesBuf,
                                                    int* outSrcInfo,
                                                    int64_t* outLayout,
                                                    int* outCnt,
                                                    // INTERMEDIATE
                                                    void* sendBuf,
                                                    void* recvBuf,
                                                    int* recvCntBuf,
                                                    size_t sendOff,
                                                    size_t recvOff,
                                                    size_t recvCntOff,
                                                    int* expertCnt,
                                                    int* expertDone,
                                                    int* nextRecvCntBuf,
                                                    int nextRecvCntBufSize,
                                                    int* recvStats,
                                                    int64_t* waitStats,
                                                    // CONFIG
                                                    int numTokens,
                                                    int maxTokensPerRank,
                                                    int numTopk,
                                                    int numExperts,
                                                    int currRank,
                                                    int numRanks,
                                                    int numWarpGroups,
                                                    int numWarpsPerGroup,
                                                    bool roundScale,
                                                    int phases,
                                                    int numComms,
                                                    mcclDevComm* devComms,
                                                    const mcclWindow_t* windows,
                                                    unsigned signalsBase) {
    const auto smId = static_cast<int>(blockIdx.x);
    const auto threadId = static_cast<int>(threadIdx.x);
    const auto warpId = threadId / 32, laneId = get_lane_id();
    const auto numSms = static_cast<int>(gridDim.x);
    const auto numWarps = numWarpGroups * numWarpsPerGroup;
    const auto numLocalExperts = numExperts / numRanks;
    const auto warpGroupId = warpId / numWarpsPerGroup;
    const auto subWarpId = warpId % numWarpsPerGroup;
    const auto responsibleExpertIdx = smId * numWarpGroups + warpGroupId;

    // May extract UE8M0 from the scales
    using scale_t = std::conditional_t<kUseUE8M0, uint8_t, float>;
    using packed_t = std::conditional_t<kUseUE8M0, uint32_t, float>;
    EP_STATIC_ASSERT(sizeof(packed_t) % sizeof(scale_t) == 0, "Invalid vector length");

    // FP8 staffs
    constexpr int kNumPerChannels = 128;
    const int numScales = kHidden / kNumPerChannels;
    const size_t hiddenBytes = kHidden * (kUseFP8 ? sizeof(__mt_fp8_storage_t) : sizeof(mt_bfloat16));
    const size_t hiddenInt4 = hiddenBytes / sizeof(int4);

    // Message package: index at source (int), 3 reserved int fields, hidden data, FP8 scales
    // NOTES: currently we have 3 reserved int fields for future use
    using vec_t = std::conditional_t<kUseFP8, int2, int4>;
    const size_t numBytesPerMsg = sizeof(int4) + (kUseFP8 ? (kHidden + numScales * sizeof(float)) : (kHidden * sizeof(mt_bfloat16)));
    const size_t numInt4PerMsg = numBytesPerMsg / sizeof(int4);
    // Expert counts
    constexpr int kNumMaxWarpGroups = 32;
    constexpr int kNumMaxDispatchTopK = 9;
    __shared__ int sharedNumTokensSentPerExpert[kNumMaxWarpGroups];
    const bool countFromSend =
        MCCL_EP_LL_DISPATCH_COUNT_FROM_SEND && !kUseFP8 &&
        numTokens <= MCCL_EP_LL_DISPATCH_COUNT_FROM_SEND_MAX_TOKENS;
    __shared__ int sharedP2pAllRanks;
    bool p2pAllRanks = false;

    // Sending phase
    if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_DISPATCH_RECV;

    if (threadId == 0) {
        if constexpr (kP2pOnly) {
            sharedP2pAllRanks = 1;
        } else {
#if MCCL_EP_LL_DISPATCH_FORCE_P2P_FAST_PATH
            sharedP2pAllRanks = !kUseFP8 ? 1 : 0;
#else
            sharedP2pAllRanks = (!kUseFP8 && allRanksP2pReachable(recvOff, currRank, numRanks, windows, devComms)) ? 1 : 0;
#endif
        }
    }
    __syncthreads();
    p2pAllRanks = sharedP2pAllRanks != 0;

    if (smId == 0) {
        for (int i = threadId; i < numExperts * 2; i += static_cast<int>(blockDim.x))
            expertCnt[i] = 0;
        memory_fence();
    }
    grid_sync(expertDone + numExperts, numSms);

    __shared__ int sendCastSyncCounter, sendCastSyncPhase;
    if (threadId == 0) {
        sendCastSyncCounter = 0;
        sendCastSyncPhase = 0;
    }
    __syncthreads();

    // There are 2 kinds of warps in this part:
    // 1. The first-kind warps for FP8 cast and sending top-k tokens
    // 2. The last warp for reading `topk_idx` and count for per-expert information
    if (warpId < numWarps - 1) {
        constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(mt_bfloat16);
        EP_STATIC_ASSERT(kHidden % (32 * kNumElemsPerRead) == 0, "Invalid hidden");
        EP_STATIC_ASSERT(kNumElemsPerRead * 32 % kNumPerChannels == 0, "Invalid vectorization");
        const auto numThreads = (numWarps - 1) * 32;
        const size_t hiddenBf16Int4 = kHidden / kNumElemsPerRead;

        if (MCCL_EP_LL_DISPATCH_P2P_COALESCED_TOPK_COPY && p2pAllRanks && !kUseFP8) {
            if (warpId == 0) {
                constexpr int kNumMaxDispatchTopK = 9;
                for (int tokenIdx = smId; tokenIdx < numTokens; tokenIdx += numSms) {
                    const auto srcDataInt4 =
                        static_cast<const int4*>(inData) + tokenIdx * hiddenBf16Int4;
                    int dstExpertIdxs[kNumMaxDispatchTopK];
                    int4* dstPayloadPtrs[kNumMaxDispatchTopK];
                    int numValidDsts = 0;

                    for (int k = 0; k < kNumMaxDispatchTopK; ++k) {
                        dstExpertIdxs[k] = -1;
                        dstPayloadPtrs[k] = nullptr;
                    }

                    for (int k = 0; k < numTopk; ++k) {
                        const int dstExpertIdx =
                            static_cast<int>(__ldg(inTopkIdx + tokenIdx * numTopk + k));
                        dstExpertIdxs[k] = dstExpertIdx;
                        if (dstExpertIdx < 0)
                            continue;

                        int slotIdx = laneId == 0 ? atomicAdd(expertCnt + dstExpertIdx, 1) : 0;
                        slotIdx = __shfl_sync(0xffffffff, slotIdx, 0);

                        const int dstRank = dstExpertIdx / numLocalExperts;
                        const int dstExpertLocalIdx = dstExpertIdx % numLocalExperts;
                        const auto recvPtr = reinterpret_cast<uint64_t>(recvBuf) +
                                             dstExpertLocalIdx * numRanks * maxTokensPerRank * numBytesPerMsg +
                                             currRank * maxTokensPerRank * numBytesPerMsg +
                                             slotIdx * numBytesPerMsg;
                        const size_t expectedDstOffset =
                            recvOff +
                            dstExpertLocalIdx * numRanks * maxTokensPerRank * numBytesPerMsg +
                            currRank * maxTokensPerRank * numBytesPerMsg +
                            slotIdx * numBytesPerMsg;
                        const auto dstP2pPtr = mcclGetP2pPtr(
                            recvPtr, expectedDstOffset, currRank, dstRank,
                            dstExpertLocalIdx, windows, devComms);
                        if (dstP2pPtr == 0)
                            continue;

                        auto* recvDataInt4 = reinterpret_cast<int4*>(dstP2pPtr);
                        if (laneId == 0) {
                            const int4 header = {tokenIdx, 0, 0, 0};
                            st_na_global(recvDataInt4, header);
                        }
                        dstPayloadPtrs[k] = recvDataInt4 + 1;
                        ++numValidDsts;
                    }

                    for (size_t elem = laneId; elem < hiddenBf16Int4; elem += 32) {
                        const int4 data = ld_nc_global(srcDataInt4 + elem);
                        #pragma unroll
                        for (int k = 0; k < kNumMaxDispatchTopK; ++k) {
                            if (k < numTopk && dstPayloadPtrs[k] != nullptr)
                                st_na_global(dstPayloadPtrs[k] + elem, data);
                        }
                    }
                    __syncwarp();

                    if (numValidDsts > 0) {
                        memory_fence();
                        __syncwarp();
                    }

                    if (laneId == 0 && (!countFromSend || !p2pAllRanks)) {
                        for (int k = 0; k < numTopk; ++k) {
                            if (dstExpertIdxs[k] >= 0 && dstPayloadPtrs[k] != nullptr)
                                atomic_add_release_global(expertDone + dstExpertIdxs[k], 1);
                        }
                    }
                }
            }
        } else if constexpr (kP2pOnly) {
            for (int tokenIdx = smId; tokenIdx < numTokens; tokenIdx += numSms) {
                const auto srcDataInt4 = static_cast<const int4*>(inData) + tokenIdx * hiddenBf16Int4;
                const int dstExpertIdx =
                    warpId < numTopk ? static_cast<int>(__ldg(inTopkIdx + tokenIdx * numTopk + warpId)) : -1;

                if (dstExpertIdx >= 0) {
                    int slotIdx = laneId == 0 ? atomicAdd(expertCnt + dstExpertIdx, 1) : 0;
                    slotIdx = __shfl_sync(0xffffffff, slotIdx, 0);

                    const int dstRank = dstExpertIdx / numLocalExperts;
                    const int dstExpertLocalIdx = dstExpertIdx % numLocalExperts;
                    const auto recvPtr = reinterpret_cast<uint64_t>(recvBuf) +
                                         dstExpertLocalIdx * numRanks * maxTokensPerRank * numBytesPerMsg +
                                         currRank * maxTokensPerRank * numBytesPerMsg +
                                         slotIdx * numBytesPerMsg;
                    const size_t expectedDstOffset =
                        recvOff +
                        dstExpertLocalIdx * numRanks * maxTokensPerRank * numBytesPerMsg +
                                             currRank * maxTokensPerRank * numBytesPerMsg +
                                             slotIdx * numBytesPerMsg;
                    const auto dstP2pPtr = mcclGetSingleNodeP2pPtr(
                        recvPtr, expectedDstOffset, currRank, dstRank, windows);

                    sendTokenP2pDirectPtr(
                        srcDataInt4, dstP2pPtr, tokenIdx, laneId, hiddenBf16Int4);

                    __syncwarp();

                    if (laneId == 0 && !countFromSend)
                        atomic_add_release_global(expertDone + dstExpertIdx, 1);
                }
            }
        } else for (int tokenIdx = smId; tokenIdx < numTokens; tokenIdx += numSms) {
            const auto srcDataInt4 = static_cast<const int4*>(inData) + tokenIdx * hiddenBf16Int4;
            const auto sendBufSrcIdx = reinterpret_cast<int*>(static_cast<uint8_t*>(sendBuf) + tokenIdx * numBytesPerMsg);
            const auto sendBufVec = reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(sendBufSrcIdx) + sizeof(int4));
            const auto sendBufScales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sendBufVec) + hiddenBytes);

            // Overlap top-k index read and source token index writes
            auto dstExpertIdx = warpId < numTopk ? static_cast<int>(__ldg(inTopkIdx + tokenIdx * numTopk + warpId)) : -1;
            if (!p2pAllRanks)
                threadId == 0 ? (*sendBufSrcIdx = tokenIdx) : 0;

            // Cast and write data to send buffer
            if (!p2pAllRanks) {
                castAndWriteToSendBuf<kUseFP8>(
                    srcDataInt4, sendBufVec, sendBufScales,
                    threadId, numThreads, laneId, hiddenBf16Int4, roundScale);
                warpGroupSync(&sendCastSyncCounter, &sendCastSyncPhase, 0, laneId, numWarps - 1);
            }

            // Issue IBGDA sends
            if (dstExpertIdx >= 0) {
                int slotIdx = laneId == 0 ? atomicAdd(expertCnt + dstExpertIdx, 1) : 0;
                slotIdx = __shfl_sync(0xffffffff, slotIdx, 0);
                const int dstRank = dstExpertIdx / numLocalExperts;
                const int dstExpertLocalIdx = dstExpertIdx % numLocalExperts;
                const auto recvPtr = reinterpret_cast<uint64_t>(recvBuf) +
                                     dstExpertLocalIdx * numRanks * maxTokensPerRank * numBytesPerMsg +
                                     currRank * maxTokensPerRank * numBytesPerMsg +
                                     slotIdx * numBytesPerMsg;
                size_t expectedDstOffset = recvOff +
                                             dstExpertLocalIdx * numRanks * maxTokensPerRank * numBytesPerMsg +
                                             currRank * maxTokensPerRank * numBytesPerMsg + slotIdx * numBytesPerMsg;

                if (p2pAllRanks) {
                    sendTokenP2pDirect(
                        srcDataInt4, recvPtr, expectedDstOffset, tokenIdx,
                        dstRank, dstExpertLocalIdx, currRank, windows, devComms,
                        laneId, hiddenBf16Int4);
                } else {
                    sendToken(
                        sendBufSrcIdx, nullptr,
                        recvPtr, expectedDstOffset, tokenIdx,
                        sendOff, numBytesPerMsg, dstRank, dstExpertLocalIdx,
                        currRank, rankMask, windows, devComms, laneId, numInt4PerMsg, hiddenBf16Int4);
                }

                // Increase counter after finishing
                __syncwarp();
                laneId == 0 && (!countFromSend || !p2pAllRanks) ?
                    atomic_add_release_global(expertDone + dstExpertIdx, 1) : 0;
            }
        }
        if (p2pAllRanks) {
            __syncwarp();
            memory_fence();
            __syncwarp();
        }
    }
    if (warpId == numWarps - 1) {
        if (smId == 0) {
            cleanNextRecvCntBuf(nextRecvCntBuf, nextRecvCntBufSize, laneId);
            if (!countFromSend) {
                // Notify before executing `int_p`
                __syncwarp();
                #pragma unroll
                for (int i = laneId; i < numExperts; i += 32)
                    atomic_add_release_global(expertDone + i, FINISHED_SUM_TAG);
            }
        }

        // Count tokens per expert from topk indices
        if (!countFromSend) {
            int expertCount[kNumMaxWarpGroups] = {0};
            const auto expertBeginIdx = smId * numWarpGroups;
            const auto expertEndIdx = min(expertBeginIdx + numWarpGroups, numExperts);
            countTokensPerExpert(
                inTopkIdx, numTokens, numTopk, expertBeginIdx, expertEndIdx,
                expertCount, sharedNumTokensSentPerExpert, expertDone, laneId);
        }
    }
    if (countFromSend) {
        grid_sync(expertDone + numExperts, numSms);
    } else {
        __syncthreads();
    }

    // Issue count sends
    if (responsibleExpertIdx < numExperts and subWarpId == 0 and laneId == 0) {
        const int dstRank = responsibleExpertIdx / numLocalExperts;
        const int dstExpertLocalIdx = responsibleExpertIdx % numLocalExperts;
        const auto numTokensSent = countFromSend ?
            ld_acquire_global(expertCnt + responsibleExpertIdx) :
            sharedNumTokensSentPerExpert[responsibleExpertIdx - smId * numWarpGroups];

        // Wait local sends issued and send expert counts
        if (!countFromSend) {
            int doneValue = FINISHED_SUM_TAG * 2;
            while (numRanks > 1 &&
                   (doneValue = ld_acquire_global(expertDone + responsibleExpertIdx)) < FINISHED_SUM_TAG * 2);
        }
        auto recvCntPtr = reinterpret_cast<uint64_t>(recvCntBuf + dstExpertLocalIdx * numRanks + currRank);
        size_t recvCntOffset = recvCntOff + (dstExpertLocalIdx * numRanks + currRank) * sizeof(int);

        sendExpertCount(
            numTokensSent, dstRank, dstExpertLocalIdx, currRank, numRanks,
            recvCntPtr, recvCntOffset, recvCntBuf, rankMask, signalsBase,
            windows, devComms);

        // Clean workspace for next use
        expertCnt[responsibleExpertIdx] = 0;
        expertDone[responsibleExpertIdx] = 0;

        // Clean `packed_recv_count`
        if (dstRank == currRank)
            outCnt[dstExpertLocalIdx] = 0;
    }
    __syncwarp();

// Receiving phase
LOW_LATENCY_DISPATCH_RECV:
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        return;

    // For send-and-recv kernels, we need a grid sync for making `packed_recv_count` visible
    if ((phases & LOW_LATENCY_SEND_PHASE) && numRanks > 1 &&
        !MCCL_EP_LL_DISPATCH_SKIP_PRE_RECV_GRID_SYNC) {
        auto gridBarrier = expertDone + numExperts;
        grid_sync(gridBarrier, numSms);
    }

    // Shared between sub-warps in warp groups.
    __shared__ int sharedNumRecvTokens[kNumMaxWarpGroups], sharedRecvTokenBeginIdx[kNumMaxWarpGroups];
    __shared__ int recvGroupSyncCounters[kNumMaxWarpGroups], recvGroupSyncPhases[kNumMaxWarpGroups];
    if (threadId < numWarpGroups) {
        recvGroupSyncCounters[threadId] = 0;
        recvGroupSyncPhases[threadId] = 0;
    }
    __syncthreads();

    // Receiving and packing
    if (responsibleExpertIdx < numExperts) {
        const int srcRank = responsibleExpertIdx / numLocalExperts;
        const int localExpertIdx = responsibleExpertIdx % numLocalExperts;
        const auto recvRange = outLayout + localExpertIdx * numRanks;

        // Wait tokens to arrive
        // NOTES: using sub-warp 1 to overlap with sub-warp 0
        if (subWarpId == 1 and laneId == 0) {
            const auto numRecvTokens = waitForRecvTokens(
                srcRank, localExpertIdx, currRank, numRanks, recvCntOff,
                recvCntBuf, rankMask, signalsBase, windows, devComms,
                recvStats, waitStats);
            const auto recvTokenBeginIdx = atomicAdd(outCnt + localExpertIdx, numRecvTokens);
            sharedNumRecvTokens[warpGroupId] = numRecvTokens;
            sharedRecvTokenBeginIdx[warpGroupId] = recvTokenBeginIdx;
            recvRange[srcRank] = pack2<int, int64_t>(numRecvTokens, recvTokenBeginIdx);
        }
        warpGroupSync(recvGroupSyncCounters, recvGroupSyncPhases, warpGroupId, laneId, numWarpsPerGroup);

        const auto recvBufUint8 = static_cast<uint8_t*>(recvBuf) +
                localExpertIdx * numRanks * maxTokensPerRank * numBytesPerMsg +
                srcRank * maxTokensPerRank * numBytesPerMsg;
        const auto outDataInt4 = static_cast<int4*>(outDataBuf) +
                localExpertIdx * numRanks * maxTokensPerRank * hiddenInt4;
        const auto recvSrcInfo = outSrcInfo + localExpertIdx * numRanks * maxTokensPerRank;
        const auto numAlignedScales = align<int>(numScales, sizeof(float) / sizeof(scale_t));
        const auto outScales = static_cast<scale_t*>(outScalesBuf) + localExpertIdx * numRanks * maxTokensPerRank * numAlignedScales;
        const auto numRecvTokens = sharedNumRecvTokens[warpGroupId];
        const auto recvTokenBeginIdx = sharedRecvTokenBeginIdx[warpGroupId];

        // Copy tokens
        for (int i = subWarpId; i < numRecvTokens; i += numWarpsPerGroup) {
                copyRecvTokenData<kUseFP8, kUseUE8M0>(
                    recvBufUint8, i, recvTokenBeginIdx, outDataInt4, recvSrcInfo, outScales,
                hiddenInt4, hiddenBytes, numScales, numBytesPerMsg,
                maxTokensPerRank, numRanks, laneId);
        }
    }
}

void dispatch(const void* inData,
              const int64_t* inTopkIdx,
              void* outDataBuf,
              void* outScalesBuf,
              int* outSrcInfo,
              int64_t* outLayout,
              int* outCnt,
              void* sendBuf,
              void* recvBuf,
              int* recvCntBuf,
              size_t sendOff,
              size_t recvOff,
              size_t recvCntOff,
              int* nextRecvCntBuf,
              int nextRecvCntBufSize,
              int* recvStats,
              int64_t* waitStats,
              int numTokens,
              int hidden,
              int maxTokensPerRank,
              int numTopk,
              int numExperts,
              int currRank,
              int numRanks,
              bool useFp8,
              bool roundScale,
              bool useUe8m0,
              int phases,
              bool isSingleNode,
              int numComms,
              mcclDevComm* devComms,
              const mcclWindow_t* windows,
              unsigned signalsBase,
              void* workspace,
              int numDeviceSms,
              musaStream_t stream) {
    const bool hasSendPhase = (phases & LOW_LATENCY_SEND_PHASE) != 0;
    const bool hasRecvPhase = (phases & LOW_LATENCY_RECV_PHASE) != 0;

    constexpr int kNumMaxTopK = 9;
    const int kMaxNumWarps =
        !useFp8 ? MCCL_EP_LL_DISPATCH_SMALL_TOKEN_MAX_WARPS : 32;
    const int numWarpGroups = calcWarpGroups(numExperts, numDeviceSms, kMaxNumWarps, 14);
    const int numWarpsPerGroup = kMaxNumWarps / numWarpGroups;
    EP_HOST_ASSERT(numWarpGroups > 0 and numWarpsPerGroup > 0);
    EP_HOST_ASSERT(kNumMaxTopK + 1 <= numWarpGroups * numWarpsPerGroup);

    const auto numWarps = numWarpGroups * numWarpsPerGroup;
    const auto numSms = max(2, ceil_div(numExperts, numWarpGroups));
    EP_HOST_ASSERT(numTopk <= kNumMaxTopK);

    // Workspace checks
    auto expertCnt = static_cast<int*>(workspace);
    auto expertDone = expertCnt + numExperts;
    auto gridBarrier = expertDone + numExperts;
    EP_HOST_ASSERT((numExperts * 2 + 2) * sizeof(int) <= NUM_WORKSPACE_BYTES);

    // FP8 checks
    if (useUe8m0)
        EP_HOST_ASSERT(roundScale and "UE8M0 SF requires `round_scale=True`");

#define DISPATCH_LAUNCH_KERNEL(dispatch_kernel) \
	LAUNCH_KERNEL(&cfg, dispatch_kernel, \
	              inData, \
	              inTopkIdx, \
	              /*rankMask=*/nullptr, \
              outDataBuf, \
              outScalesBuf, \
              outSrcInfo, \
              outLayout, \
              outCnt, \
              sendBuf, \
              recvBuf, \
              recvCntBuf, \
              sendOff, \
              recvOff, \
              recvCntOff, \
              expertCnt, \
              expertDone, \
              nextRecvCntBuf, \
              nextRecvCntBufSize, \
              recvStats, \
              waitStats, \
              numTokens, \
              maxTokensPerRank, \
              numTopk, \
              numExperts, \
              currRank, \
              numRanks, \
              numWarpGroups, \
              numWarpsPerGroup, \
              roundScale, \
              phases, \
	              numComms, \
	              devComms, \
	              windows, \
	              signalsBase)
#define DISPATCH_LAUNCH_CASE(hidden) { \
	if (useFp8 and not useUe8m0) { \
	    DISPATCH_LAUNCH_KERNEL((dispatch<true, false, hidden>)); \
	} else if (useFp8 and useUe8m0) { \
	    DISPATCH_LAUNCH_KERNEL((dispatch<true, true, hidden>)); \
	} else if (isSingleNode) { \
	    DISPATCH_LAUNCH_KERNEL((dispatch<false, false, hidden, true>)); \
	} else { \
	    DISPATCH_LAUNCH_KERNEL((dispatch<false, false, hidden>)); \
	} } break

    SETUP_LAUNCH_CONFIG(numSms, numWarps * 32, stream);
    SWITCH_HIDDEN(DISPATCH_LAUNCH_CASE);
#undef DISPATCH_LAUNCH_CASE
#undef DISPATCH_LAUNCH_KERNEL
}

template <int kNumSendUnrolls>
__forceinline__ __device__ int logfmtEncode(void* buffer, mt_bfloat162 *sharedAmaxmin, const int& laneId) {
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(mt_bfloat16);
    constexpr float kLogThreshold = 0;
    constexpr float kMinClip = 32; // `== log_2(2 ^ (2 ^ 5))`
    constexpr int kNumBits = 10;
    constexpr int kNumValues = 1 << (kNumBits - 1);

    int4 int4Data[kNumSendUnrolls];
    const auto& uint32Data = reinterpret_cast<uint32_t*>(int4Data);
    const auto& bf162Data = reinterpret_cast<mt_bfloat162*>(int4Data);

    // Calculate lane offset
    const auto& loadBuf = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(buffer) + laneId * (kNumSendUnrolls * sizeof(int4)));
    const auto& storeBuf = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(buffer) + laneId * (kNumSendUnrolls * sizeof(int4) * 10 / 16));

    // Local log amax
    auto bf162Amax = __mt_bfloat162(__float2bfloat16(0.0f), __float2bfloat16(0.0f));
    auto bf162Amin = __mt_bfloat162(__float2bfloat16(__builtin_inff()), __float2bfloat16(__builtin_inff()));
    uint32_t localSigns = 0;
    #pragma unroll
    for (int k = 0; k < kNumSendUnrolls * kNumElemsPerInt4 / 2; ++ k) {
        uint32Data[k] = loadBuf[k];
        localSigns |= ((uint32Data[k] >> 15) & 1) << (k * 2);
        localSigns |= ((uint32Data[k] >> 31) & 1) << (k * 2 + 1);
        uint32Data[k] &= 0x7fff7fff;

        bf162Amax = __hmax2(bf162Amax, bf162Data[k]);
        bf162Amin = __hmin2(bf162Amin, bf162Data[k]);
    }

    // Reduce per 128 channels
    auto amax = std::max(static_cast<float>(bf162Amax.x), static_cast<float>(bf162Amax.y));
    auto amin = std::min(static_cast<float>(bf162Amin.x), static_cast<float>(bf162Amin.y));
    constexpr static int kNumLanesToReduce = 128 * sizeof(mt_bfloat16) / (kNumSendUnrolls * sizeof(int4));
    amax = warp_reduce_max<kNumLanesToReduce>(amax);
    amin = warp_reduce_min<kNumLanesToReduce>(amin);

    // Write min/max into the shared memory
    if (sharedAmaxmin != nullptr)
        *sharedAmaxmin = __mt_bfloat162(amax, amin);
    __syncwarp();

    // Calculate log amin/amax float
    const auto& logAmax = log2f_approx(amax);
    const auto& logAmin = fmaxf(log2f_approx(amin), logAmax - kMinClip);
    const bool& enableCast = warp_reduce_and<kNumLanesToReduce, true>(logAmax < kLogThreshold and logAmin < logAmax);

    // Case into LogFMT-10 if satisfied
    if (enableCast) {
        const auto step = (logAmax - logAmin) / static_cast<float>(kNumValues - 2);
        const auto stepInv = 1.0f / step;
        const auto rounding = 2.0f - log2f_approx((1.0f + exp2f_approx(step)) * 0.5f) * stepInv;
        const auto fusedRounding = rounding - logAmin * stepInv;

        // Pack every 256 bits into 160 bits
        EP_STATIC_ASSERT(kNumSendUnrolls == 2 or kNumSendUnrolls == 4, "kNumSendUnrolls == 2 or 4 only");
        uint32_t encodedData[kNumElemsPerInt4 * 2];
        #pragma unroll 1
        for (int i = 0; i < kNumSendUnrolls / 2; ++ i) {
            #pragma unroll
            for (int k = 0; k < kNumElemsPerInt4; ++ k) {
                const auto& [x, y] = __bfloat1622float2(bf162Data[i * kNumElemsPerInt4 + k]);
                encodedData[k * 2 + 0] = __float2uint_rd(fmaxf(log2f_approx(x) * stepInv + fusedRounding, 0));
                encodedData[k * 2 + 1] = __float2uint_rd(fmaxf(log2f_approx(y) * stepInv + fusedRounding, 0));
            }
            storeBuf[i * 5 + 0] = (encodedData[ 0] >> 0) | (encodedData[ 1] << 9) | (encodedData[ 2] << 18) | (encodedData[ 3] << 27);
            storeBuf[i * 5 + 1] = (encodedData[ 3] >> 5) | (encodedData[ 4] << 4) | (encodedData[ 5] << 13) | (encodedData[ 6] << 22) | (encodedData[7]  << 31);
            storeBuf[i * 5 + 2] = (encodedData[ 7] >> 1) | (encodedData[ 8] << 8) | (encodedData[ 9] << 17) | (encodedData[10] << 26);
            storeBuf[i * 5 + 3] = (encodedData[10] >> 6) | (encodedData[11] << 3) | (encodedData[12] << 12) | (encodedData[13] << 21) | (encodedData[14] << 30);
            storeBuf[i * 5 + 4] = (encodedData[14] >> 2) | (encodedData[15] << 7) | ((i == 0) ? (localSigns << 16) : (localSigns & 0xffff0000u));
        }
        tma_store_fence();
        __syncwarp();
    }

    // Return TMA copy bytes
    return enableCast ? (32 * (kNumSendUnrolls * sizeof(int4) * 8 * 10 / 16 / 8)):
                         (32 * (kNumSendUnrolls * sizeof(int4)));
}

template <int kNumLanes, int kNumSendUnrolls, int kNumRecvUnrolls>
__forceinline__ __device__ void logfmtCheckAmaxmin(uint8_t* metaBuffer, float2* sharedLogAmax,
                                                   float2* sharedLogAmin, int* sharedCastInfo,
                                                   const int laneId) {
    constexpr float kLogThreshold = 0;
    constexpr float kMinClip = 32; // `== log_2(2 ^ (2 ^ 5))`

    bool enableCast = true;
    if (laneId < kNumLanes) {
        // Calculate log amin/amax float
        auto amaxminData = reinterpret_cast<uint64_t*>(metaBuffer)[laneId];
        const auto& bf162Amaxmin = reinterpret_cast<__mt_bfloat162*>(&amaxminData);
        float logAmax[2], logAmin[2];
        #pragma unroll
        for (int i = 0; i < 2; ++ i) {
            auto amax = static_cast<float>(bf162Amaxmin[i].x);
            auto amin = static_cast<float>(bf162Amaxmin[i].y);
            logAmax[i] = log2f_approx(amax);
            logAmin[i] = amin == 0 ? logAmax[i] - kMinClip : fmaxf(log2f_approx(amin), logAmax[i] - kMinClip);
            enableCast = enableCast and logAmax[i] < kLogThreshold and logAmin[i] < logAmax[i];
        }
        sharedLogAmax[laneId] = make_float2(logAmax[0], logAmax[1]);
        sharedLogAmin[laneId] = make_float2(logAmin[0], logAmin[1]);
    }

    const auto& casted = warp_reduce_and<kNumSendUnrolls>(enableCast) ? 1u << (laneId / kNumRecvUnrolls): 0u;
    const auto& numCastedPrefix = __popc(warp_reduce_or<kNumRecvUnrolls, true>(casted) & ((1u << (laneId / kNumRecvUnrolls)) - 1));

    if (laneId < kNumLanes and laneId % kNumRecvUnrolls == 0)
        sharedCastInfo[laneId / kNumRecvUnrolls] = (numCastedPrefix << 1) | (casted ? 1u : 0u);
    __syncwarp();
}

template <int kNumRecvUnrolls>
__forceinline__ __device__ void decodeAndAccumulate(uint32_t* ldBuffer, float* accum,
                                                    const float& logAmax, const float& logAmin,
                                                    const bool& enableCast, const float& weight) {
    if (enableCast) {
        constexpr int kNumBits = 10;
        constexpr int kNumValues = 1 << (kNumBits - 1);

        const auto& step = (logAmax - logAmin) / static_cast<float>(kNumValues - 2);
        auto decode = [=](const uint32_t &encoded, const uint32_t &sign) {
            const auto decoded = encoded == 0 ? .0f : exp2f_approx((encoded - 1) * step + logAmin);
            return sign ? -decoded : decoded;
        };

        EP_STATIC_ASSERT(kNumRecvUnrolls == 2 or kNumRecvUnrolls == 4, "kNumRecvUnrolls == 2 or 4 only");
        #pragma unroll
        for (int i = 0; i < kNumRecvUnrolls / 2; ++ i) {
            uint32_t concatData[6];
            concatData[0] = ldBuffer[i * 5];
            #pragma unroll
            for (int k = 1; k < 5; ++ k)
                concatData[k] = (ldBuffer[i * 5 + k - 1] >> (32 - k * 5)) | (ldBuffer[i * 5 + k] << (k * 5));
            concatData[5] = ldBuffer[i * 5 + 4] >> 7;

            const uint32_t& localSigns = ldBuffer[i * 5 + 4] >> 16;
            #pragma unroll
            for (int k = 0; k < 5; ++ k) {
                accum[i * 16 + k * 3 + 0] += decode((concatData[k] >>  0) & 0x1ff, (localSigns >> (k * 3 + 0)) & 1) * weight;
                accum[i * 16 + k * 3 + 1] += decode((concatData[k] >>  9) & 0x1ff, (localSigns >> (k * 3 + 1)) & 1) * weight;
                accum[i * 16 + k * 3 + 2] += decode((concatData[k] >> 18) & 0x1ff, (localSigns >> (k * 3 + 2)) & 1) * weight;
            }
            accum[i * 16 + 15] += decode(concatData[5] & 0x1ff, (localSigns >> 15) & 1) * weight;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < kNumRecvUnrolls * 4; ++ k) {
            auto bf16Pack = *reinterpret_cast<__mt_bfloat162*>(ldBuffer + k);
            accum[k * 2 + 0] += static_cast<float>(bf16Pack.x) * weight;
            accum[k * 2 + 1] += static_cast<float>(bf16Pack.y) * weight;
        }
    }
}

// Clean next receive count buffer and notify atomic clean flag
__forceinline__ __device__ void cleanNextRecvCntBufAndNotify(
    int* nextRecvCntBuf,
    int nextRecvCntBufSize,
    int* atomicCleanFlag,
    int numExperts,
    int laneId) {
    if (!dP2pDisabled) {
        #pragma unroll
        for (int i = laneId; i < nextRecvCntBufSize; i += 32)
            nextRecvCntBuf[i] = 0;
        __syncwarp();
        if (laneId == 0)
            memory_fence();
    }
    // Notify before executing `int_p`
    __syncwarp();
    if (laneId == 0)
        atomic_add_release_global(atomicCleanFlag, numExperts);
}

// Send finish flag to destination rank
__forceinline__ __device__ void sendFinishFlag(
    int globalExpertIdx,
    int dstRank,
    int localExpertIdx,
    int currRank,
    int numLocalExperts,
    uint64_t recvFlagPtr,
    size_t recvFlagOffset,
    int* recvFlagBuf,
    int* rankMask,
    unsigned signalsBase,
    const mcclWindow_t* windows,
    mcclDevComm* devComms) {
    auto dstP2pPtr = mcclGetP2pPtr(
        recvFlagPtr, recvFlagOffset, currRank, dstRank, localExpertIdx, windows, devComms);

    if (not isRankMasked(rankMask, dstRank)) {
        if (dstP2pPtr == 0) {
            auto signalId = signalsBase + globalExpertIdx;
            constexpr int commId = 0;
            auto ctxId = localExpertIdx % MAX_MCCL_GIN_CTX_PER_COMM;

            mcclGin net(devComms[commId], ctxId);
            mcclTeam world = mcclTeamWorld(devComms[commId]);
            auto mcclWindow = windows[commId];

            net.put(world,
                    dstRank,
                    mcclWindow,
                    recvFlagOffset,
                    mcclWindow,
                    0,
                    0,  // 0 bytes transfer
                    mcclGin_SignalAdd{signalId, 1},
                    mcclGin_None{},  // no counter
                    mcclCoopThread());
        } else {
            st_release_sys_global(reinterpret_cast<int*>(dstP2pPtr), 1);
        }
    }
}

// Wait for receive flag to arrive
__forceinline__ __device__ void waitForRecvFlag(
    int responsibleExpertIdx,
    int srcRank,
    int currRank,
    int numLocalExperts,
    size_t recvFlagOff,
    int* recvFlagBuf,
    int* rankMask,
    unsigned signalsBase,
    const mcclWindow_t* windows,
    mcclDevComm* devComms,
    int64_t* waitStats) {
    auto startTime = clock64();
    uint64_t waitRecvCost = 0;

    size_t srcOffset = recvFlagOff + responsibleExpertIdx * sizeof(int);
    auto srcP2pPtr = (srcRank == currRank)
        ? reinterpret_cast<uint64_t>(recvFlagBuf + responsibleExpertIdx)
        : mcclGetP2pPtr(
            0x01, srcOffset, currRank, srcRank, (responsibleExpertIdx % numLocalExperts), windows, devComms);
    if (not isRankMasked(rankMask, srcRank)) {
        if (srcP2pPtr == 0) {
            uint64_t curValue;
            auto localExpertIdxWait = responsibleExpertIdx % numLocalExperts;
            constexpr int commIdWait = 0;
            auto ctxIdWait = localExpertIdxWait % MAX_MCCL_GIN_CTX_PER_COMM;
            mcclGin net(devComms[commIdWait], ctxIdWait);
            do {
                curValue = net.readSignal(signalsBase + responsibleExpertIdx);
            } while (curValue < 1                                                       // signal not arrived
                     && (waitRecvCost = clock64() - startTime) <= NUM_TIMEOUT_CYCLES  // not timeout
            );
            net.resetSignal(signalsBase + responsibleExpertIdx);
        } else {
            while (ld_acquire_sys_global(recvFlagBuf + responsibleExpertIdx) == 0  // recv not ready
                   && (waitRecvCost = clock64() - startTime) <= NUM_TIMEOUT_CYCLES   // not timeout
            );
        }
    }
    // Mask rank if timeout
    if (waitRecvCost > NUM_TIMEOUT_CYCLES) {
        if (rankMask != nullptr)
            atomicExch(rankMask + srcRank, 1);
    }

    if (waitStats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(waitStats + srcRank), waitRecvCost);
    }
}

template <bool kUseRankMask = false>
__global__ __launch_bounds__(1024, 1) void combineRecvWaitOnly(int* rankMask,
                                                               int* recvFlagBuf,
                                                               size_t recvFlagOff,
                                                               int* atomicCleanFlag,
                                                               int64_t* waitStats,
                                                               int numExperts,
                                                               int currRank,
                                                               int numRanks,
                                                               int numWarpGroups,
                                                               int numWarpsPerGroup,
                                                               mcclDevComm* devComms,
                                                               const mcclWindow_t* windows,
                                                               unsigned signalsBase) {
    const auto smId = __shfl_sync(0xffffffff, static_cast<int>(blockIdx.x), 0);
    const auto numSms = __shfl_sync(0xffffffff, static_cast<int>(gridDim.x), 0);
    const auto threadId = static_cast<int>(threadIdx.x);
    const auto warpId = __shfl_sync(0xffffffff, threadId / 32, 0), laneId = get_lane_id();
    const auto numLocalExperts = numExperts / numRanks;
    const auto warpGroupId = warpId / numWarpsPerGroup;
    const auto subWarpId = warpId % numWarpsPerGroup;
    const auto responsibleExpertIdx = smId * numWarpGroups + warpGroupId;

    for (int waitExpertIdx = responsibleExpertIdx;
         waitExpertIdx < numExperts;
         waitExpertIdx += numSms * numWarpGroups) {
        if (subWarpId == 0 and laneId == 0) {
            const auto srcRank = waitExpertIdx / numLocalExperts;
            waitForRecvFlag(
                waitExpertIdx, srcRank, currRank, numLocalExperts,
                recvFlagOff, recvFlagBuf,
                kUseRankMask ? rankMask : nullptr, signalsBase,
                windows, devComms, waitStats);
        }
    }

    if (numRanks > 1) {
        auto gridBarrier = atomicCleanFlag + 1;
        grid_sync(gridBarrier, numSms);
    }
}

// Send token via RDMA
__forceinline__ __device__ void sendTokenViaRdma(
    int globalExpertIdx,
    int dstRank,
    int localExpertIdx,
    int currRank,
    int numRanks,
    int maxTokensPerRank,
    int tokenIdx,
    int srcIdx,
    size_t sendOff,
    size_t recvOff,
    size_t numBytesPerSlot,
    size_t numBytesToSend,
    mcclDevComm* devComms,
    const mcclWindow_t* windows) {
    const auto expectedDstOffset = recvOff + (globalExpertIdx * maxTokensPerRank + srcIdx) * numBytesPerSlot;
    const auto expectedBufOffset = sendOff +
        (localExpertIdx * numRanks * maxTokensPerRank * numBytesPerSlot) +
        tokenIdx * numBytesPerSlot;

    constexpr int commId = 0;
    auto ctxId = localExpertIdx % MAX_MCCL_GIN_CTX_PER_COMM;
    mcclGin net(devComms[commId], ctxId);
    mcclTeam world = mcclTeamWorld(devComms[commId]);
    auto mcclWindow = windows[commId];
    net.put(world,
            dstRank,
            mcclWindow,
            expectedDstOffset,
            mcclWindow,
            expectedBufOffset,
            numBytesToSend,
            mcclGin_None{},  // no signal
            mcclGin_None{},  // no counter
            mcclCoopThread());
    net.flush(mcclCoopThread(), musa::memory_order_acquire);
}

// Process and send a single token with TMA copy and optional RDMA
template<bool kUseLogFMT, int kHidden, int kNumSendUnrolls, int kNumStages, int kNumPrefetch,
         typename TmaBuffersT, typename FullBarriersT, typename TmaLoadAndArriveT, typename GetNumTmaBytesT>
__forceinline__ __device__ void processAndSendToken(
    int tokenIdx,
    int srcIdx,
    const int4* srcDataInt4Ptr,
    int64_t sendBufPtr,
    uint64_t recvPtr,
    size_t recvOff,
    size_t sendOff,
    int globalExpertIdx,
    int dstRank,
    int localExpertIdx,
    const MUtensorDescriptor* sendBufTmeDesc,
    int currRank,
    int numRanks,
    int maxTokensPerRank,
    size_t numBytesPerSlot,
    int hidden,
    int hiddenBf16Int4,
    int hiddenBf16Int4Pad,
    int kNumMetaBytes,
    int kDataOffsetBytes,
    int kNumTMABufferBytes,
    bool zeroCopy,
    uint64_t dstP2pPtr,
    TmaBuffersT tmaBuffers,
    FullBarriersT fullBarriers,
    mt_bfloat162* metaBuffers,
    uint32_t& tmaPhase,
    TmaLoadAndArriveT& tmaLoadAndArrive,
    GetNumTmaBytesT& getNumTmaBytes,
    int laneId,
    mcclDevComm* devComms,
    const mcclWindow_t* windows) {
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(mt_bfloat16);
    const int kNumIters = hiddenBf16Int4Pad / (32 * kNumSendUnrolls);

    if constexpr (!kUseLogFMT) {
        if (not zeroCopy or dstP2pPtr != 0) {
            const auto copySrcPtr = zeroCopy ? reinterpret_cast<int4*>(sendBufPtr) : srcDataInt4Ptr;
            const auto copyDstPtr =
                dstP2pPtr == 0 ? reinterpret_cast<int4*>(sendBufPtr) : reinterpret_cast<int4*>(dstP2pPtr);
#if MCCL_EP_LL_COMBINE_P2P_VECTOR_STORE
            if (dstP2pPtr != 0) {
                warpCopyInt4VectorStore<MCCL_EP_LL_COMBINE_P2P_COPY_UNROLL>(
                    laneId, hiddenBf16Int4, copyDstPtr, copySrcPtr);
            } else
#endif
            UNROLLED_WARP_COPY(4, laneId, hiddenBf16Int4, copyDstPtr, copySrcPtr, ld_nc_global, st_na_global);
            if (dstP2pPtr == 0)
                memory_fence();
        }

        if (dstP2pPtr == 0) {
            if (laneId == 0) {
                sendTokenViaRdma(
                    globalExpertIdx, dstRank, localExpertIdx, currRank, numRanks,
                    maxTokensPerRank, tokenIdx, srcIdx, sendOff, recvOff,
                    numBytesPerSlot, hidden * sizeof(mt_bfloat16), devComms, windows);
            }
        }
        return;
    }

#if MCCL_EP_LL_SPLIT_LOGFMT_SEND
    // Compatibility fallback: keep the older non-fused LogFMT staging path for
    // toolchains that cannot compile the fused TMA/encode/send kernel.
    if constexpr (kUseLogFMT) {
        if (not zeroCopy or dstP2pPtr != 0) {
            const auto copySrcPtr = zeroCopy ? reinterpret_cast<int4*>(sendBufPtr) : srcDataInt4Ptr;
            const auto copyDstPtr =
                dstP2pPtr == 0 ? reinterpret_cast<int4*>(sendBufPtr) : reinterpret_cast<int4*>(dstP2pPtr);
            const auto payloadDstPtr = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(copyDstPtr) + kDataOffsetBytes);
            const int numMetaInt4 = kDataOffsetBytes / static_cast<int>(sizeof(int4));
            const int4 zero = {0, 0, 0, 0};
            for (int elem = laneId; elem < numMetaInt4; elem += 32)
                st_na_global(copyDstPtr + elem, zero);
            UNROLLED_WARP_COPY(4, laneId, hiddenBf16Int4, payloadDstPtr, copySrcPtr, ld_nc_global, st_na_global);
            if (dstP2pPtr == 0)
                memory_fence();
        }

        if (dstP2pPtr == 0) {
            if (laneId == 0) {
                sendTokenViaRdma(
                    globalExpertIdx, dstRank, localExpertIdx, currRank, numRanks,
                    maxTokensPerRank, tokenIdx, srcIdx, sendOff, recvOff,
                    numBytesPerSlot, numBytesPerSlot, devComms, windows);
            }
        }
        return;
    }
#endif

    if (not zeroCopy or dstP2pPtr != 0) {
        // Read from `copySrcPtr` and copy into `copyDstPtr`
        const auto copySrcPtr = zeroCopy ? reinterpret_cast<int4*>(sendBufPtr) : srcDataInt4Ptr;
        const bool useDirectP2p = dstP2pPtr != 0;
        const bool useTmeStore = dstP2pPtr == 0;
        const size_t sendBufSlotOffset =
            (static_cast<size_t>(localExpertIdx) * numRanks * maxTokensPerRank + tokenIdx) * numBytesPerSlot;
        const auto copyDstPtr =
            useDirectP2p ? reinterpret_cast<int4*>(dstP2pPtr) : reinterpret_cast<int4*>(sendBufPtr);

        // Prefetch
        if (elect_one_sync())
            tmaLoadAndArrive(0, copySrcPtr, getNumTmaBytes(0));
        __syncwarp();

        int tmaOffsetBytes = kDataOffsetBytes;
        #pragma unroll
        for (int i = laneId * kNumSendUnrolls, iterIdx = 0; i < hiddenBf16Int4Pad; i += 32 * kNumSendUnrolls, ++iterIdx) {
            // Load the next iteration
            const int& stageIdx = iterIdx % kNumStages;
            const int& nextStageIdx = (iterIdx + 1) % kNumStages;
            if (iterIdx + 1 < kNumIters and elect_one_sync()) {
                if constexpr (!kUseLogFMT)
                    tma_store_wait<kNumStages - kNumPrefetch - 1>();
                const auto& offsetInt4 = i + 32 * kNumSendUnrolls;
                tmaLoadAndArrive(nextStageIdx, copySrcPtr + offsetInt4, getNumTmaBytes(offsetInt4));
            }
            __syncwarp();

            // Wait the current TMA arrival
            EP_STATIC_ASSERT(kNumStages < 32, "Too many stages");
            mbarrier_wait<true>(fullBarriers[stageIdx], tmaPhase, stageIdx);
            if constexpr (kUseLogFMT) {
                // Cast if possible
                constexpr int kNumInt4PerDivision = 128 / kNumElemsPerInt4;
                int numTmaBytes = logfmtEncode<kNumSendUnrolls>(
                    tmaBuffers[stageIdx],
                    // NOTES: only the leader lane will write the result
                    (i % kNumInt4PerDivision == 0) ? metaBuffers + i / kNumInt4PerDivision : nullptr,
                    laneId);
                if (useTmeStore or useDirectP2p) {
                    const auto dstInt4 = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(copyDstPtr) + tmaOffsetBytes);
                    const auto srcInt4 = reinterpret_cast<int4*>(tmaBuffers[stageIdx]);
                    #pragma unroll
                    for (int j = 0; j < kNumSendUnrolls; ++j) {
                        const int elem = laneId * kNumSendUnrolls + j;
                        if (elem * static_cast<int>(sizeof(int4)) < numTmaBytes)
                            st_na_global(dstInt4 + elem, srcInt4[elem]);
                    }
                }
                tmaOffsetBytes += numTmaBytes;
            } else {
                // BF16 original values
                if (elect_one_sync())
                    tma_store_1d(tmaBuffers[stageIdx], copyDstPtr + i, getNumTmaBytes(i));
            }
            __syncwarp();
        }

        // Store metadata (min/max values) for LogFMT
        if constexpr (kUseLogFMT) {
            if (useTmeStore or useDirectP2p) {
                const auto dstInt4 = reinterpret_cast<int4*>(copyDstPtr);
                const auto srcInt4 = reinterpret_cast<int4*>(metaBuffers);
                for (int elem = laneId; elem < kDataOffsetBytes / static_cast<int>(sizeof(int4)); elem += 32)
                    st_na_global(dstInt4 + elem, srcInt4[elem]);
            }
        }

        // Flush all stores
        if constexpr (kUseLogFMT)
            tma_store_fence();
        else
            tma_store_wait<0>();
        __syncwarp();
    }

    // Issue RDMA
    // NOTES: for zero-copy mode, we assume the data is already in the send buffer
    if (dstP2pPtr == 0) {
        if (laneId == 0) {
            sendTokenViaRdma(
                globalExpertIdx, dstRank, localExpertIdx, currRank, numRanks,
                maxTokensPerRank, tokenIdx, srcIdx, sendOff, recvOff,
                numBytesPerSlot, kUseLogFMT ? numBytesPerSlot : hidden * sizeof(mt_bfloat16),
                devComms, windows);
        }
    }
}

template <int kHidden, int kNumMaxUnrolls>
__global__ __launch_bounds__(256, 1) void combineLogfmtSendTme(
                                                   const void* inData,
                                                   const int* srcInfo,
                                                   const int64_t* layoutRange,
                                                   void* sendBuf,
                                                   void* recvBuf,
                                                   int* recvFlagBuf,
                                                   size_t sendOff,
                                                   size_t recvOff,
                                                   size_t recvFlagOff,
                                                   int* atomicCleanFlag,
                                                   int* nextRecvCntBuf,
                                                   int nextRecvCntBufSize,
                                                   int maxTokensPerRank,
                                                   int numExperts,
                                                   int currRank,
                                                   int numRanks,
                                                   int numWarpGroups,
                                                   int numWarpsPerGroup,
                                                   int numComms,
                                                   mcclDevComm* devComms,
                                                   const mcclWindow_t* windows,
                                                   MUtensorDescriptor sendBufTmeDesc,
                                                   unsigned signalsBase) {
    const auto smId = static_cast<int>(blockIdx.x);
    const auto threadId = static_cast<int>(threadIdx.x);
    const auto warpId = threadId / 32, laneId = get_lane_id();
    const auto numLocalExperts = numExperts / numRanks;
    const auto warpGroupId = warpId / numWarpsPerGroup;
    const auto subWarpId = warpId % numWarpsPerGroup;
    const auto responsibleExpertIdx = smId * numWarpGroups + warpGroupId;
    (void)sendBuf;
    (void)recvBuf;
    (void)recvFlagBuf;
    (void)sendOff;
    (void)recvOff;
    (void)recvFlagOff;
    (void)atomicCleanFlag;
    (void)nextRecvCntBuf;
    (void)nextRecvCntBufSize;
    (void)currRank;
    (void)numComms;
    (void)devComms;
    (void)windows;
    (void)signalsBase;

    extern __shared__ __align__(1024) uint8_t smemBuffer[];

    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(mt_bfloat16);
    constexpr int64_t hiddenBf16Int4 = kHidden / kNumElemsPerInt4;
    constexpr int kNumSendUnrolls = kHidden % (32 * 4 * sizeof(int4) / sizeof(mt_bfloat16)) == 0 ? 4 : 2;
    constexpr int hiddenBf16Int4Pad = align(static_cast<int>(hiddenBf16Int4), 32 * kNumSendUnrolls);
    constexpr int kTMAAlignment = 128;
    constexpr int kNumDivisions = kHidden / 128;
    constexpr int kNumMetaBytes = kNumDivisions * sizeof(mt_bfloat162);
    constexpr int kAlignedNumMetaBytes = align(kNumMetaBytes, kTMAAlignment);
    constexpr size_t numBytesPerSlot = kHidden * sizeof(mt_bfloat16) + kAlignedNumMetaBytes;
    constexpr int kNumMaxWarpGroups = 16;
    constexpr int kNumTMABufferBytes = sizeof(int4) * 32 * kNumSendUnrolls;
    constexpr int kAlignedTMABufferBytes = align(kNumTMABufferBytes, kTMAAlignment);
    constexpr int kWarpTMABytes = align(kAlignedTMABufferBytes + kAlignedNumMetaBytes, kTMAAlignment);
    (void)kNumElemsPerInt4;
    (void)hiddenBf16Int4Pad;
    (void)kNumDivisions;
    (void)kNumMetaBytes;
    (void)kAlignedNumMetaBytes;
    (void)numBytesPerSlot;

    EP_STATIC_ASSERT(kNumSendUnrolls <= kNumMaxUnrolls, "Invalid unrolls");
    EP_STATIC_ASSERT(kHidden % (32 * 2 * sizeof(int4) / sizeof(mt_bfloat16)) == 0, "Invalid hidden");
    EP_STATIC_ASSERT(numBytesPerSlot % kTMAAlignment == 0, "Invalid TME slot alignment");

    __musa::async_barrier tmeLoadBarrier(warpId + 1);
    if (laneId == 0)
        tmeLoadBarrier.init_arrival(1);
    __syncthreads();

    const auto dstRank = responsibleExpertIdx / numLocalExperts;
    const auto localExpertIdx = responsibleExpertIdx % numLocalExperts;
    (void)kNumMaxWarpGroups;

    if (responsibleExpertIdx < numExperts) {
        const auto layout = __ldg(layoutRange + localExpertIdx * numRanks + dstRank);
        const auto srcDataInt4 = static_cast<const int4*>(inData) +
                localExpertIdx * numRanks * maxTokensPerRank * hiddenBf16Int4;
        (void)srcInfo;

        int offset, numTokensToSend;
        unpack2(layout, numTokensToSend, offset);

        auto smemPtr = smemBuffer + warpId * kWarpTMABytes;
        auto tmeLoadBuffer = reinterpret_cast<int4*>(smemPtr);
        auto metaBuffers = reinterpret_cast<mt_bfloat162*>(smemPtr + kAlignedTMABufferBytes);

        for (int tokenIdx = offset + subWarpId; tokenIdx < offset + numTokensToSend; tokenIdx += numWarpsPerGroup) {
            const auto srcDataInt4Ptr = srcDataInt4 + tokenIdx * hiddenBf16Int4;
            const size_t sendBufSlotOffset =
                (static_cast<size_t>(localExpertIdx) * numRanks * maxTokensPerRank + tokenIdx) * numBytesPerSlot;
            const int4 zero = {0, 0, 0, 0};
            auto metaInt4 = reinterpret_cast<int4*>(metaBuffers);
            for (int elem = laneId; elem < kAlignedNumMetaBytes / static_cast<int>(sizeof(int4)); elem += 32)
                metaInt4[elem] = zero;
            __syncwarp();

            for (int tileOffsetInt4 = 0; tileOffsetInt4 < hiddenBf16Int4; tileOffsetInt4 += 32 * kNumSendUnrolls) {
                const int numLoadBytes = min(kNumTMABufferBytes, static_cast<int>((hiddenBf16Int4 - tileOffsetInt4) * sizeof(int4)));
                if (laneId == 0) {
                    __musa::memcpy_async_blk(tmeLoadBuffer, srcDataInt4Ptr + tileOffsetInt4,
                                             static_cast<uint32_t>(numLoadBytes), tmeLoadBarrier);
                    unsigned phase = tmeLoadBarrier.arrive();
                    tmeLoadBarrier.wait(phase);
                }
                __syncwarp();

                if (elect_one_sync()) {
                    tmeStoreDesc1dInline(tmeLoadBuffer, sendBufTmeDesc, numLoadBytes,
                                         static_cast<int>(sendBufSlotOffset + kAlignedNumMetaBytes +
                                                         tileOffsetInt4 * static_cast<int>(sizeof(int4))));
                }
                __syncwarp();
            }

            if (elect_one_sync())
                tmeStoreDesc1dInline(metaBuffers, sendBufTmeDesc, kAlignedNumMetaBytes,
                                     static_cast<int>(sendBufSlotOffset));
            tma_store_fence();
            __syncwarp();
        }
        tma_store_fence();
        __syncwarp();
    }
}

template <int kHidden, int kNumMaxUnrolls>
__global__ __launch_bounds__(256, 1) void combineLogfmtEncodeInplace(
                                                   void* sendBuf,
                                                   const int64_t* layoutRange,
                                                   int maxTokensPerRank,
                                                   int numExperts,
                                                   int numRanks,
                                                   int numWarpGroups,
                                                   int numWarpsPerGroup) {
    const auto smId = static_cast<int>(blockIdx.x);
    const auto threadId = static_cast<int>(threadIdx.x);
    const auto warpId = threadId / 32, laneId = get_lane_id();
    const auto numLocalExperts = numExperts / numRanks;
    const auto warpGroupId = warpId / numWarpsPerGroup;
    const auto subWarpId = warpId % numWarpsPerGroup;
    const auto responsibleExpertIdx = smId * numWarpGroups + warpGroupId;

    extern __shared__ __align__(1024) uint8_t smemBuffer[];

    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(mt_bfloat16);
    constexpr int64_t hiddenBf16Int4 = kHidden / kNumElemsPerInt4;
    constexpr int kNumSendUnrolls = 2;
    constexpr int kTMAAlignment = 128;
    constexpr int kNumDivisions = kHidden / 128;
    constexpr int kNumMetaBytes = kNumDivisions * sizeof(mt_bfloat162);
    constexpr int kAlignedNumMetaBytes = align(kNumMetaBytes, kTMAAlignment);
    constexpr size_t numBytesPerSlot = kHidden * sizeof(mt_bfloat16) + kAlignedNumMetaBytes;
    constexpr int kNumTMABufferBytes = sizeof(int4) * 32 * kNumSendUnrolls;
    constexpr int kAlignedTMABufferBytes = align(kNumTMABufferBytes, kTMAAlignment);
    constexpr int kWarpEncodeBytes = align(kAlignedTMABufferBytes + kAlignedNumMetaBytes, kTMAAlignment);
    EP_STATIC_ASSERT(kNumSendUnrolls <= kNumMaxUnrolls, "Invalid unrolls");
    EP_STATIC_ASSERT(kHidden % (32 * kNumSendUnrolls * sizeof(int4) / sizeof(mt_bfloat16)) == 0, "Invalid hidden");

    const auto dstRank = responsibleExpertIdx / numLocalExperts;
    const auto localExpertIdx = responsibleExpertIdx % numLocalExperts;
    if (responsibleExpertIdx >= numExperts)
        return;

    const auto layout = __ldg(layoutRange + localExpertIdx * numRanks + dstRank);
    int offset, numTokensToSend;
    unpack2(layout, numTokensToSend, offset);

    auto smemPtr = smemBuffer + warpId * kWarpEncodeBytes;
    auto encodeBuffer = reinterpret_cast<int4*>(smemPtr);
    auto metaBuffers = reinterpret_cast<mt_bfloat162*>(smemPtr + kAlignedTMABufferBytes);
    auto sendBufUint8 = static_cast<uint8_t*>(sendBuf) +
        static_cast<size_t>(localExpertIdx) * numRanks * maxTokensPerRank * numBytesPerSlot;

    for (int tokenIdx = offset + subWarpId; tokenIdx < offset + numTokensToSend; tokenIdx += numWarpsPerGroup) {
        auto slotPtr = sendBufUint8 + static_cast<size_t>(tokenIdx) * numBytesPerSlot;
        const int4 zero = {0, 0, 0, 0};
        auto metaInt4 = reinterpret_cast<int4*>(metaBuffers);
        for (int elem = laneId; elem < kAlignedNumMetaBytes / static_cast<int>(sizeof(int4)); elem += 32)
            metaInt4[elem] = zero;
        __syncwarp();

        int tmeStoreOffsetBytes = kAlignedNumMetaBytes;
        for (int tileOffsetInt4 = 0; tileOffsetInt4 < hiddenBf16Int4; tileOffsetInt4 += 32 * kNumSendUnrolls) {
            const auto srcInt4 = reinterpret_cast<const int4*>(slotPtr + kAlignedNumMetaBytes) + tileOffsetInt4;
            #pragma unroll
            for (int j = 0; j < kNumSendUnrolls; ++j)
                encodeBuffer[laneId * kNumSendUnrolls + j] = ld_nc_global(srcInt4 + laneId * kNumSendUnrolls + j);
            __syncwarp();

            constexpr int kNumInt4PerDivision = 128 / kNumElemsPerInt4;
            const int logicalOffsetInt4 = tileOffsetInt4 + laneId * kNumSendUnrolls;
            const int numTmeBytes = logfmtEncode<kNumSendUnrolls>(
                encodeBuffer,
                (logicalOffsetInt4 % kNumInt4PerDivision == 0) ?
                    metaBuffers + logicalOffsetInt4 / kNumInt4PerDivision : nullptr,
                laneId);
            const auto dstInt4 = reinterpret_cast<int4*>(slotPtr + tmeStoreOffsetBytes);
            for (int elem = laneId; elem < ceil_div(numTmeBytes, static_cast<int>(sizeof(int4))); elem += 32)
                st_na_global(dstInt4 + elem, encodeBuffer[elem]);
            tmeStoreOffsetBytes += numTmeBytes;
            __syncwarp();
        }

        const auto dstMetaInt4 = reinterpret_cast<int4*>(slotPtr);
        const auto srcMetaInt4 = reinterpret_cast<int4*>(metaBuffers);
        for (int elem = laneId; elem < kAlignedNumMetaBytes / static_cast<int>(sizeof(int4)); elem += 32)
            st_na_global(dstMetaInt4 + elem, srcMetaInt4[elem]);
        memory_fence();
        __syncwarp();
    }
}

template <int kHidden>
__global__ __launch_bounds__(256, 1) void combineLogfmtSendRdma(
                                                   const int* srcInfo,
                                                   const int64_t* layoutRange,
                                                   void* sendBuf,
                                                   void* recvBuf,
                                                   int* recvFlagBuf,
                                                   size_t sendOff,
                                                   size_t recvOff,
                                                   size_t recvFlagOff,
                                                   int* atomicCleanFlag,
                                                   int* nextRecvCntBuf,
                                                   int nextRecvCntBufSize,
                                                   int maxTokensPerRank,
                                                   int numExperts,
                                                   int currRank,
                                                   int numRanks,
                                                   int numWarpGroups,
                                                   int numWarpsPerGroup,
                                                   int numComms,
                                                   mcclDevComm* devComms,
                                                   const mcclWindow_t* windows,
                                                   unsigned signalsBase) {
    const auto smId = static_cast<int>(blockIdx.x);
    const auto threadId = static_cast<int>(threadIdx.x);
    const auto warpId = threadId / 32, laneId = get_lane_id();
    const auto numLocalExperts = numExperts / numRanks;
    const auto warpGroupId = warpId / numWarpsPerGroup;
    const auto subWarpId = warpId % numWarpsPerGroup;
    const auto responsibleExpertIdx = smId * numWarpGroups + warpGroupId;
    (void)numComms;

    constexpr int kTMAAlignment = 128;
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(mt_bfloat16);
    constexpr int64_t hiddenBf16Int4 = kHidden / kNumElemsPerInt4;
    constexpr int kNumMetaBytes = (kHidden / 128) * sizeof(mt_bfloat162);
    constexpr int kAlignedNumMetaBytes = align(kNumMetaBytes, kTMAAlignment);
    constexpr size_t numBytesPerSlot = kHidden * sizeof(mt_bfloat16) + kAlignedNumMetaBytes;
    constexpr int kNumMaxWarpGroups = 16;
    EP_STATIC_ASSERT(numBytesPerSlot % sizeof(int4) == 0, "Invalid vectorization");

    const auto dstRank = responsibleExpertIdx / numLocalExperts;
    const auto localExpertIdx = responsibleExpertIdx % numLocalExperts;
    const auto globalExpertIdx = currRank * numLocalExperts + localExpertIdx;

    if (smId == 0 and warpGroupId == 0 and subWarpId == 0) {
        if (laneId == 0) {
            st_na_global(atomicCleanFlag, 0);
            st_na_global(atomicCleanFlag + 1, 0);
            st_na_global(atomicCleanFlag + 2, 0);
            memory_fence();
        }
        __syncwarp();
        cleanNextRecvCntBufAndNotify(
            nextRecvCntBuf, nextRecvCntBufSize, atomicCleanFlag, numExperts, laneId);
    }

    __shared__ int sendGroupSyncCounters[kNumMaxWarpGroups], sendGroupSyncPhases[kNumMaxWarpGroups];
    if (threadId < numWarpGroups) {
        sendGroupSyncCounters[threadId] = 0;
        sendGroupSyncPhases[threadId] = 0;
    }
    __syncthreads();

    if (responsibleExpertIdx < numExperts) {
        const auto layout = __ldg(layoutRange + localExpertIdx * numRanks + dstRank);
        const auto localSrcInfo = srcInfo + localExpertIdx * numRanks * maxTokensPerRank;
        const auto sendBufUint8 = static_cast<uint8_t*>(sendBuf) +
                localExpertIdx * numRanks * maxTokensPerRank * numBytesPerSlot;

        int offset, numTokensToSend;
        unpack2(layout, numTokensToSend, offset);

        for (int tokenIdx = offset + subWarpId; tokenIdx < offset + numTokensToSend; tokenIdx += numWarpsPerGroup) {
            const auto srcIdx = __shfl_sync(0xffffffff, __ldg(localSrcInfo + tokenIdx), 0);
            const auto sendBufData = sendBufUint8 + tokenIdx * numBytesPerSlot;
            const auto recvPtr = reinterpret_cast<uint64_t>(recvBuf) +
                (globalExpertIdx * maxTokensPerRank + srcIdx) * numBytesPerSlot;
            const auto expectedDstOffset =
                recvOff + (globalExpertIdx * maxTokensPerRank + srcIdx) * numBytesPerSlot;
            const auto dstP2pPtr =
                mcclGetP2pPtr(recvPtr, expectedDstOffset, currRank, dstRank, localExpertIdx, windows, devComms);

            if (dstP2pPtr == 0) {
                if (laneId == 0) {
                    sendTokenViaRdma(
                        globalExpertIdx, dstRank, localExpertIdx, currRank, numRanks,
                        maxTokensPerRank, tokenIdx, srcIdx, sendOff, recvOff,
                        numBytesPerSlot, numBytesPerSlot, devComms, windows);
                }
            } else {
                const auto dstInt4 = reinterpret_cast<int4*>(dstP2pPtr);
                const auto srcInt4 = reinterpret_cast<const int4*>(sendBufData);
                for (int elem = laneId; elem < static_cast<int>(numBytesPerSlot / sizeof(int4)); elem += 32)
                    st_na_global(dstInt4 + elem, ld_nc_global(srcInt4 + elem));
                memory_fence();
            }
            __syncwarp();
        }

        warpGroupSync(sendGroupSyncCounters, sendGroupSyncPhases, warpGroupId, laneId, numWarpsPerGroup);
        if (subWarpId == 1 and laneId == 0) {
            while (ld_acquire_global(atomicCleanFlag) == 0);
            auto recvFlagPtr = reinterpret_cast<uint64_t>(recvFlagBuf + globalExpertIdx);
            size_t recvFlagOffset = recvFlagOff + globalExpertIdx * sizeof(int);

            sendFinishFlag(
                globalExpertIdx, dstRank, localExpertIdx, currRank, numLocalExperts,
                recvFlagPtr, recvFlagOffset, recvFlagBuf, nullptr, signalsBase,
                windows, devComms);
            atomic_add_release_global(atomicCleanFlag, -1);
        }
        __syncwarp();
    }
}

template <bool kUseLogFMT, int kHidden, int kNumMaxTopk, int kNumMaxUnrolls,
          int kCompilePhases = LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE,
          bool kUseRankMask = false,
          bool kSkipRecvWait = false>
__global__ __launch_bounds__(1024, 1) void combine(// INPUT
                                                   const void* inData,
                                                   const int* srcInfo,
                                                   const int64_t* layoutRange,
                                                   const int64_t* inTopkIdx,
                                                   const float* topkWeights,
                                                   int* rankMask,
                                                   // OUTPUT
                                                   void* outData,
                                                   // INTERMEDIATE
                                                   void* sendBuf,
                                                   void* recvBuf,
                                                   int* recvFlagBuf,
                                                   size_t sendOff,
                                                   size_t recvOff,
                                                   size_t recvFlagOff,
                                                   int* atomicCleanFlag,
                                                   int* nextRecvCntBuf,
                                                   int nextRecvCntBufSize,
                                                   int64_t* waitStats,
                                                   // CONFIG
                                                   int numCombinedTokens,
                                                   int hidden,
                                                   int numTopk,
                                                   int maxTokensPerRank,
                                                   int numExperts,
                                                   int currRank,
                                                   int numRanks,
                                                   int numWarpGroups,
                                                   int numWarpsPerGroup,
                                                   int phases,
                                                   bool zeroCopy,
                                                   int numComms,
                                                   mcclDevComm* devComms,
                                                   const mcclWindow_t* windows,
                                                   const MUtensorDescriptor* sendBufTmeDesc,
                                                   bool cooperativeGridSync,
                                                   unsigned signalsBase) {
    const auto smId = __shfl_sync(0xffffffff, static_cast<int>(blockIdx.x), 0);
    const auto numSms = __shfl_sync(0xffffffff, static_cast<int>(gridDim.x), 0);
    const auto threadId = static_cast<int>(threadIdx.x);
    const auto numThreads = __shfl_sync(0xffffffff, static_cast<int>(blockDim.x), 0);
    const auto warpId = __shfl_sync(0xffffffff, threadId / 32, 0), laneId = get_lane_id();
    const auto numLocalExperts = numExperts / numRanks;
    const auto warpGroupId = warpId / numWarpsPerGroup;
    const auto subWarpId = warpId % numWarpsPerGroup;
    const auto responsibleExpertIdx = smId * numWarpGroups + warpGroupId;

    extern __shared__ __align__(1024) uint8_t smemBuffer[];

    // Data type staffs
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(mt_bfloat16);
    constexpr int64_t hiddenBf16Int4 = kHidden / kNumElemsPerInt4;

    // Use different unroll factors for send and recv phases
    constexpr int kNumSendUnrolls = kHidden % (32 * 4 * sizeof(int4) / sizeof(mt_bfloat16)) == 0 ? 4 : 2;
    constexpr int kNumRecvUnrolls = 2;
    constexpr int hiddenBf16Int4Pad = align(static_cast<int>(hiddenBf16Int4), 32 * kNumSendUnrolls);
    EP_STATIC_ASSERT(kHidden % (32 * 2 * sizeof(int4) / sizeof(mt_bfloat16)) == 0, "Invalid hidden");
    EP_STATIC_ASSERT(kNumSendUnrolls <= kNumMaxUnrolls and kNumRecvUnrolls <= kNumMaxUnrolls, "Invalid unrolls");
    EP_STATIC_ASSERT(hiddenBf16Int4 % kNumSendUnrolls == 0, "Invalid hidden");
    EP_STATIC_ASSERT(kNumSendUnrolls >= kNumRecvUnrolls, "Invalid unroll factors");

    // Message package
    constexpr int kTMAAlignment = 128;
    EP_STATIC_ASSERT(kHidden % 128 == 0, "Invalid hidden");
    constexpr int kNumDivisions = kHidden / 128;
    constexpr int kNumMetaBytes = kNumDivisions * sizeof(mt_bfloat162);
    constexpr int kAlignedNumMetaBytes = align(kNumMetaBytes, kTMAAlignment);
    constexpr size_t numBytesPerSlot = kHidden * sizeof(mt_bfloat16) + kAlignedNumMetaBytes;
    constexpr int kNumMaxWarpGroups = 16;
    EP_STATIC_ASSERT(numBytesPerSlot % kTMAAlignment == 0, "Invalid TME slot alignment");

    const auto dstRank = responsibleExpertIdx / numLocalExperts;
    const auto localExpertIdx = responsibleExpertIdx % numLocalExperts;
    const auto globalExpertIdx = currRank * numLocalExperts + localExpertIdx;

    // Sending phase
    if constexpr ((kCompilePhases & LOW_LATENCY_SEND_PHASE) != 0) {
        if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
            goto LOW_LATENCY_COMBINE_RECV;

        // Clean up next buffer
        if (smId == 0 and warpGroupId == 0 and subWarpId == 0) {
        if (laneId == 0) {
            st_na_global(atomicCleanFlag, 0);
            st_na_global(atomicCleanFlag + 1, 0);
            st_na_global(atomicCleanFlag + 2, 0);
            memory_fence();
        }
        __syncwarp();
        cleanNextRecvCntBufAndNotify(
            nextRecvCntBuf, nextRecvCntBufSize, atomicCleanFlag, numExperts, laneId);
    }

    // Issue IBGDA sends
    __shared__ int sendGroupSyncCounters[kNumMaxWarpGroups], sendGroupSyncPhases[kNumMaxWarpGroups];
    if (threadId < numWarpGroups) {
        sendGroupSyncCounters[threadId] = 0;
        sendGroupSyncPhases[threadId] = 0;
    }
    __syncthreads();
    if (responsibleExpertIdx < numExperts) {
        const auto layout = __ldg(layoutRange + localExpertIdx * numRanks + dstRank);
        const auto srcDataInt4 = static_cast<const int4*>(inData) +
                localExpertIdx * numRanks * maxTokensPerRank * hiddenBf16Int4;
        const auto localSrcInfo = srcInfo + localExpertIdx * numRanks * maxTokensPerRank;
        const auto sendBufUint8 = static_cast<uint8_t*>(sendBuf) +
                localExpertIdx * numRanks * maxTokensPerRank * numBytesPerSlot;

        // Unpack layout
        int offset, numTokensToSend;
        unpack2(layout, numTokensToSend, offset);

        // TMA stuffs
        constexpr int kNumTMABufferBytes = sizeof(int4) * 32 * kNumSendUnrolls;
        constexpr int kAlignedTMABufferBytes = align(kNumTMABufferBytes, kTMAAlignment);
        constexpr int kTMAStageBytes = align(kAlignedTMABufferBytes + 16, kTMAAlignment);
        constexpr int kNumStages = 3;
        constexpr int kNumPrefetch = 1;
        EP_STATIC_ASSERT(kNumStages == 3 and kNumPrefetch == 1, "Invalid stages");

        constexpr int kWarpTMABytes = align(kNumStages * kTMAStageBytes + kAlignedNumMetaBytes, kTMAAlignment);
        auto smemPtr = smemBuffer + warpId * kWarpTMABytes;
        uint32_t tmaPhase = 0;
        auto tmaBuffers   = PatternVisitor([=](const int& i) { return reinterpret_cast<int4*>(smemPtr + i * kTMAStageBytes); });
        auto fullBarriers = PatternVisitor([=](const int& i) { return reinterpret_cast<uint64_t*>(smemPtr + i * kTMAStageBytes + kAlignedTMABufferBytes); });
        auto metaBuffers  = kUseLogFMT ? reinterpret_cast<mt_bfloat162*>(smemPtr + kNumStages * kTMAStageBytes) : nullptr;
        EP_STATIC_ASSERT(kNumSendUnrolls * kNumStages <= 12, "TMA buffer size exceed limit");

        if constexpr (kUseLogFMT) {
            // Initialize m-barriers
            if (laneId < kNumStages) {
                mbarrier_init(fullBarriers[laneId], 1);
                fence_barrier_init();
            }
        }
        __syncwarp();

        auto tmaLoadAndArrive = [&](const int& stageIdx, const int4* gmemPtr, const int& numBytes) {
            tma_load_1d(tmaBuffers[stageIdx], gmemPtr, fullBarriers[stageIdx], numBytes);
            mbarrier_arrive_and_expect_tx(fullBarriers[stageIdx], numBytes);
        };
        auto getNumTmaBytes = [&](const int& offsetInt4) {
            return min(kNumTMABufferBytes, static_cast<int>((hiddenBf16Int4 - offsetInt4) * sizeof(int4)));
        };

        // Issue IBGDA sends
        bool sendToRank = true;
        if constexpr (kUseRankMask)
            sendToRank = not isRankMasked<true>(rankMask, dstRank);
        if (sendToRank) {
            for (int tokenIdx = offset + subWarpId; tokenIdx < offset + numTokensToSend; tokenIdx += numWarpsPerGroup) {
                const auto srcDataInt4Ptr = srcDataInt4 + tokenIdx * hiddenBf16Int4;
                const auto sendBufTypeRow = reinterpret_cast<int*>(sendBufUint8 + tokenIdx * numBytesPerSlot);
                const auto sendBufDataRow = reinterpret_cast<uint8_t*>(sendBufTypeRow);

                // Copy directly to local rank, or copy to buffer and issue RDMA
                const auto srcIdx = __shfl_sync(0xffffffff, __ldg(localSrcInfo + tokenIdx), 0);
                const auto sendBufPtr = reinterpret_cast<int64_t>(sendBufDataRow);
                const auto recvPtr = reinterpret_cast<uint64_t>(recvBuf) +
                    (globalExpertIdx * maxTokensPerRank + srcIdx) * numBytesPerSlot;

                const auto expectedDstOffset =
                    recvOff + (globalExpertIdx * maxTokensPerRank + srcIdx) * numBytesPerSlot;
                const auto dstP2pPtr =
                    mcclGetP2pPtr(recvPtr, expectedDstOffset, currRank, dstRank, localExpertIdx, windows, devComms);

                processAndSendToken<kUseLogFMT, kHidden, kNumSendUnrolls, kNumStages, kNumPrefetch>(
                    tokenIdx, srcIdx, srcDataInt4Ptr, sendBufPtr, recvPtr,
                    recvOff, sendOff, globalExpertIdx, dstRank, localExpertIdx,
                    sendBufTmeDesc,
                    currRank, numRanks, maxTokensPerRank, numBytesPerSlot,
                    hidden, hiddenBf16Int4, hiddenBf16Int4Pad, kNumMetaBytes,
                    kAlignedNumMetaBytes,
                    kNumTMABufferBytes, zeroCopy,
                    dstP2pPtr, tmaBuffers, fullBarriers, metaBuffers, tmaPhase,
                    tmaLoadAndArrive, getNumTmaBytes, laneId, devComms, windows);
            }
        }
        if constexpr (kUseLogFMT) {
            tma_store_fence();
            __syncwarp();
        }
        memory_fence();
        __syncwarp();
        // Put the finishing flag
        warpGroupSync(sendGroupSyncCounters, sendGroupSyncPhases, warpGroupId, laneId, numWarpsPerGroup);
        if (subWarpId == 1 and laneId == 0) {
            while (ld_acquire_global(atomicCleanFlag) == 0);
            auto recvFlagPtr = reinterpret_cast<uint64_t>(recvFlagBuf + globalExpertIdx);
            size_t recvFlagOffset = recvFlagOff + globalExpertIdx * sizeof(int);

            sendFinishFlag(
                globalExpertIdx, dstRank, localExpertIdx, currRank, numLocalExperts,
                recvFlagPtr, recvFlagOffset, recvFlagBuf,
                kUseRankMask ? rankMask : nullptr, signalsBase,
                windows, devComms);
            atomic_add_release_global(atomicCleanFlag, -1);
        }
        __syncwarp();

        __syncwarp();
        }
    }

// Receiving phase
LOW_LATENCY_COMBINE_RECV:
    if constexpr ((kCompilePhases & LOW_LATENCY_RECV_PHASE) == 0)
        return;
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        return;

    if constexpr (!kSkipRecvWait) {
        // Wait all ranks to arrive
        for (int waitExpertIdx = responsibleExpertIdx;
             waitExpertIdx < numExperts;
             waitExpertIdx += numSms * numWarpGroups) {
            if (subWarpId == 0 and laneId == 0) {
                const auto srcRank = waitExpertIdx / numLocalExperts;
                waitForRecvFlag(
                    waitExpertIdx, srcRank, currRank, numLocalExperts,
                    recvFlagOff, recvFlagBuf,
                    kUseRankMask ? rankMask : nullptr, signalsBase,
                    windows, devComms, waitStats);
            }
        }
        if (numRanks > 1) {
            if (cooperativeGridSync) {
                cooperative_groups::this_grid().sync();
            } else {
                auto gridBarrier = atomicCleanFlag + 1;
                grid_sync(gridBarrier, numSms);
            }
        }
    }
    // Reassign warp groups. If a full send+recv kernel does not have enough
    // warps for the staged TME reduction path, fall back instead of asserting.
    constexpr int kMaxNumGroups = 2;
    const int numDecodeWarps = hiddenBf16Int4Pad / (kNumRecvUnrolls * 32);
    const int numGroups = min(kMaxNumGroups, (numThreads / 32) / (numDecodeWarps + 1));

    if (MCCL_EP_LL_SCALAR_COMBINE_RECV || numGroups <= 0) {
        auto* outBf16 = static_cast<mt_bfloat16*>(outData);
        auto* recvBf16 = static_cast<mt_bfloat16*>(recvBuf);
        __shared__ int sharedTopkIdx[kNumMaxTopk];
        __shared__ float sharedTopkWeights[kNumMaxTopk];
        constexpr int kDataOffsetBf16 = kUseLogFMT ? (kAlignedNumMetaBytes / sizeof(mt_bfloat16)) : 0;
        for (int tokenIdx = smId; tokenIdx < numCombinedTokens; tokenIdx += numSms) {
#if MCCL_EP_LL_COMBINE_VECTOR_RECV
            if constexpr (!kUseLogFMT) {
                auto* outInt4 = static_cast<int4*>(outData);
                auto* recvInt4 = static_cast<int4*>(recvBuf);
                constexpr int kNumBf16PerInt4 = sizeof(int4) / sizeof(mt_bfloat16);
                constexpr size_t kNumInt4PerSlot = numBytesPerSlot / sizeof(int4);
                EP_STATIC_ASSERT(kHidden % kNumBf16PerInt4 == 0, "Invalid BF16 vectorization");

                if (threadId < numTopk) {
                    sharedTopkIdx[threadId] =
                        static_cast<int>(__ldg(inTopkIdx + tokenIdx * numTopk + threadId));
                    sharedTopkWeights[threadId] = __ldg(topkWeights + tokenIdx * numTopk + threadId);
                }
                __syncthreads();

                for (int elemInt4Idx = threadId; elemInt4Idx < hiddenBf16Int4; elemInt4Idx += numThreads) {
                    float combined[kNumBf16PerInt4] = {0.0f};
                    #pragma unroll
                    for (int i = 0; i < kNumMaxTopk; ++i) {
                        if (i >= numTopk)
                            continue;
                        const int topkIdx = sharedTopkIdx[i];
                        if (topkIdx < 0)
                            continue;
                        if constexpr (kUseRankMask) {
                            if (isRankMasked(rankMask, topkIdx / numLocalExperts))
                                continue;
                        }
                        const float weight = sharedTopkWeights[i];
                        const auto* expertData = recvInt4 +
                            (static_cast<size_t>(topkIdx) * maxTokensPerRank + tokenIdx) *
                                kNumInt4PerSlot;
                        const int4 data = ld_nc_global(expertData + elemInt4Idx);
                        const auto* dataBf16 = reinterpret_cast<const mt_bfloat16*>(&data);
                        #pragma unroll
                        for (int j = 0; j < kNumBf16PerInt4; ++j)
                            combined[j] += static_cast<float>(dataBf16[j]) * weight;
                    }

                    int4 outPack;
                    auto* outBf16Vec = reinterpret_cast<mt_bfloat16*>(&outPack);
                    #pragma unroll
                    for (int j = 0; j < kNumBf16PerInt4; ++j)
                        outBf16Vec[j] = __float2bfloat16(combined[j]);
                    st_na_global(outInt4 + static_cast<size_t>(tokenIdx) * hiddenBf16Int4 +
                                     elemInt4Idx,
                                 outPack);
                }
                if (tokenIdx + numSms < numCombinedTokens)
                    __syncthreads();
            } else
#endif
            {
            if (threadId < numTopk) {
                sharedTopkIdx[threadId] =
                    static_cast<int>(__ldg(inTopkIdx + tokenIdx * numTopk + threadId));
                sharedTopkWeights[threadId] = __ldg(topkWeights + tokenIdx * numTopk + threadId);
            }
            __syncthreads();
            for (int elemIdx = threadId; elemIdx < kHidden; elemIdx += numThreads) {
                float combined = 0.0f;
                for (int i = 0; i < numTopk; ++i) {
                    const int topkIdx = sharedTopkIdx[i];
                    if (topkIdx < 0)
                        continue;
                    if constexpr (kUseRankMask) {
                        if (isRankMasked(rankMask, topkIdx / numLocalExperts))
                            continue;
                    }
                    const float weight = sharedTopkWeights[i];
                    const auto* expertData = recvBf16 +
                        (static_cast<size_t>(topkIdx) * maxTokensPerRank + tokenIdx) *
                            (numBytesPerSlot / sizeof(mt_bfloat16)) + kDataOffsetBf16;
                    combined += static_cast<float>(ld_nc_global(expertData + elemIdx)) * weight;
                }
                outBf16[static_cast<size_t>(tokenIdx) * kHidden + elemIdx] = __float2bfloat16(combined);
            }
            if (tokenIdx + numSms < numCombinedTokens)
                __syncthreads();
            }
        }
        return;
    }

    const int decodeWarpIdx = __shfl_sync(0xffffffff, warpId % (numDecodeWarps + 1), 0);
    const int groupIdx = __shfl_sync(0xffffffff, warpId / (numDecodeWarps + 1), 0);
    EP_STATIC_ASSERT(kHidden % (32 * kNumElemsPerInt4) == 0, "Invalid vectorization");
    {
        constexpr int kNumStages = 3;
        constexpr int kTMAAlignment = 128;
        constexpr int kNumTMABufferBytes = kHidden * 2;
        constexpr int kTMAStageBytes = align(kNumTMABufferBytes + 16, kTMAAlignment);
        constexpr int kNumBF16PerWarpBytes = 32 * kNumRecvUnrolls * kNumElemsPerInt4 * 2;
        constexpr int kNumLogFMTPerWarpBytes = kNumBF16PerWarpBytes / 16 * 10;
        constexpr int kNumDivisionBytes = kNumDivisions * sizeof(uint32_t);
        constexpr int kNumBytesPerGroup = align(kNumStages * kTMAStageBytes + kHidden * 2 + kNumStages * kNumDivisionBytes * 3, kTMAAlignment);

        // Reallocate shared memory
        const auto smemGroupBuffer = smemBuffer + kNumBytesPerGroup * groupIdx;
        auto tmaLdBuffers = PatternVisitor([=](const int& i) { return reinterpret_cast<uint8_t* >(smemGroupBuffer + i * kTMAStageBytes); });
        auto fullBarriers  = PatternVisitor([=](const int& i) { return reinterpret_cast<uint64_t*>(smemGroupBuffer + i * kTMAStageBytes + kNumTMABufferBytes); });
        auto emptyBarriers = PatternVisitor([=](const int& i) { return reinterpret_cast<uint64_t*>(smemGroupBuffer + i * kTMAStageBytes + kNumTMABufferBytes + 8); });
        auto tmaStBuffers = PatternVisitor([=](const int& i) { return reinterpret_cast<uint32_t*>(smemGroupBuffer + kNumStages * kTMAStageBytes + i * kNumBF16PerWarpBytes); });

        // Redundant when logfmt is disabled
        const auto smemGroupPtr = smemGroupBuffer + kNumStages * kTMAStageBytes + kHidden * 2;
        auto logAmaxBuffers  = PatternVisitor([=](const int& i) { return reinterpret_cast<float*>(smemGroupPtr + i * kNumDivisionBytes); });
        auto logAminBuffers  = PatternVisitor([=](const int& i) { return reinterpret_cast<float*>(smemGroupPtr + kNumStages * kNumDivisionBytes + i * kNumDivisionBytes); });
        auto castInfoBuffers = PatternVisitor([=](const int& i) { return reinterpret_cast<int*>  (smemGroupPtr + kNumStages * kNumDivisionBytes * 2 + i * kNumDivisionBytes); });

        uint32_t tmaPhase = 0;
        uint32_t emptyPhase = 0;
        EP_STATIC_ASSERT(kNumStages < 32, "Too many stages");
        // Initialize m-barriers
        if (groupIdx < numGroups and decodeWarpIdx == numDecodeWarps and laneId < kNumStages) {
            mbarrier_init(fullBarriers[laneId], 1);
            mbarrier_init(emptyBarriers[laneId], numDecodeWarps);
        }
        __syncthreads();

        if (groupIdx < numGroups) {
        int stageIdx = 0, topkIdxByLane = 0;
        EP_STATIC_ASSERT(kNumMaxTopk <= 32, "Invalid number of topks");
        if (decodeWarpIdx == numDecodeWarps) {
            // TMA load warp
            int issuedTmaLoads = 0;
            for (int tokenIdx = smId + numSms * groupIdx; tokenIdx < numCombinedTokens; tokenIdx += numSms * numGroups) {
                if (laneId < numTopk)
                    topkIdxByLane = static_cast<int>(__ldg(inTopkIdx + tokenIdx * numTopk + laneId));
                for (int i = 0; i < numTopk; ++ i) {
                    int topkIdxReg = __shfl_sync(0xffffffff, topkIdxByLane, i);
                    if (topkIdxReg < 0)
                        continue;
                    if constexpr (kUseRankMask) {
                        if (isRankMasked(rankMask, topkIdxReg / numLocalExperts))
                            continue;
                    }

                    if (issuedTmaLoads >= kNumStages) {
                        if (elect_one_sync())
                            mbarrier_wait<true>(emptyBarriers[stageIdx], emptyPhase, stageIdx);
                        __syncwarp();
                    }
                    auto recvBufData = static_cast<uint8_t*>(recvBuf) + (topkIdxReg * maxTokensPerRank + tokenIdx) * numBytesPerSlot;
                    if constexpr (kUseLogFMT) {
                        logfmtCheckAmaxmin<kNumDivisions / 2, kNumSendUnrolls, kNumRecvUnrolls>(
                            recvBufData,
                            reinterpret_cast<float2*>(logAmaxBuffers[stageIdx]),
                            reinterpret_cast<float2*>(logAminBuffers[stageIdx]),
                            castInfoBuffers[stageIdx],
                            laneId);
                        __syncwarp();
                        __threadfence_block();
                    }
                    if (elect_one_sync()) {
                        int numCasted = 0;
                        if constexpr (kUseLogFMT) {
                            const auto& info = castInfoBuffers[stageIdx][numDecodeWarps - 1];
                            numCasted = (info >> 1) + (info & 1);
                        }
                        int numTmaBytes = numCasted * kNumLogFMTPerWarpBytes + (numDecodeWarps - numCasted) * kNumBF16PerWarpBytes;
                        tma_load_1d(tmaLdBuffers[stageIdx], recvBufData + (kUseLogFMT ? kAlignedNumMetaBytes : 0), fullBarriers[stageIdx], numTmaBytes);
                        mbarrier_arrive_and_expect_tx(fullBarriers[stageIdx], numTmaBytes);
                    }
                    __syncwarp();
                    stageIdx = (stageIdx + 1) % kNumStages;
                    ++issuedTmaLoads;
                }
            }
        } else {
            // Reduction warps
            float topkWeightsByLane;
            for (int tokenIdx = smId + numSms * groupIdx; tokenIdx < numCombinedTokens; tokenIdx += numSms * numGroups) {
                if (laneId < numTopk) {
                    topkIdxByLane = static_cast<int>(__ldg(inTopkIdx + tokenIdx * numTopk + laneId));
                    topkWeightsByLane = __ldg(topkWeights + tokenIdx * numTopk + laneId);
                }
                __syncwarp();

                float combinedData[kNumElemsPerInt4 * kNumRecvUnrolls] = {0.0f};
                for (int i = 0; i < numTopk; ++ i) {
                    int topkIdxReg = __shfl_sync(0xffffffff, topkIdxByLane, i);
                    if (topkIdxReg < 0)
                        continue;
                    if constexpr (kUseRankMask) {
                        if (isRankMasked(rankMask, topkIdxReg / numLocalExperts))
                            continue;
                    }
                    const auto& topkWeight = __shfl_sync(0xffffffff, topkWeightsByLane, i);

                    mbarrier_wait<true>(fullBarriers[stageIdx], tmaPhase, stageIdx);
                    __threadfence_block();
                    if constexpr (kUseLogFMT) {
                        const auto& info = castInfoBuffers[stageIdx][decodeWarpIdx];
                        bool enableCast = info & 1;
                        int numCastedPrefix = info >> 1;
                        int tmaOffset = kNumLogFMTPerWarpBytes * numCastedPrefix + kNumBF16PerWarpBytes * (decodeWarpIdx - numCastedPrefix);
                        int divisionIdx = decodeWarpIdx * (kNumRecvUnrolls * 2) + laneId * kNumRecvUnrolls / 16;
                        decodeAndAccumulate<kNumRecvUnrolls>(
                            reinterpret_cast<uint32_t*>(tmaLdBuffers[stageIdx] + tmaOffset +
                                                        (enableCast ? kNumLogFMTPerWarpBytes : kNumBF16PerWarpBytes) / 32 * laneId),
                            combinedData,
                            logAmaxBuffers[stageIdx][divisionIdx],
                            logAminBuffers[stageIdx][divisionIdx],
                            enableCast,
                            topkWeight);
                    } else {
                        int tmaOffset = kNumBF16PerWarpBytes * decodeWarpIdx;
                        decodeAndAccumulate<kNumRecvUnrolls>(
                            reinterpret_cast<uint32_t*>(tmaLdBuffers[stageIdx] + tmaOffset + kNumBF16PerWarpBytes / 32 * laneId),
                            combinedData,
                            0,
                            0,
                            false,
                            topkWeight);
                    }

                    if (elect_one_sync())
                        mbarrier_arrive(emptyBarriers[stageIdx]);
                    stageIdx = (stageIdx + 1) % kNumStages;
                }
                tma_store_wait<0>();

                #pragma unroll
                for (int k = 0; k < kNumRecvUnrolls * 4; ++ k) {
                    auto combinedPack = __mt_bfloat162(combinedData[k * 2], combinedData[k * 2 + 1]);
                    tmaStBuffers[decodeWarpIdx][kNumRecvUnrolls * 4 * laneId + k] = *reinterpret_cast<uint32_t*>(&combinedPack);
                }
                tma_store_fence();
                if (elect_one_sync()) {
                    tma_store_1d(tmaStBuffers[decodeWarpIdx],
                                 static_cast<int4*>(outData) + tokenIdx * hiddenBf16Int4 + decodeWarpIdx * kNumRecvUnrolls * 32,
                                 kNumBF16PerWarpBytes);
                }
                __syncwarp();
            }
            tma_store_wait<0>();
            __syncwarp();
        }
        }
    }
}

// Constants for combine kernel template parameters
constexpr int kCombineMaxTopk = 9;
constexpr int kCombineMaxUnrolls = 4;

template <bool kUseLogfmt>
static inline bool canLaunchCombineCooperatively(int hidden,
                                                  int numThreads,
                                                  int numSms,
                                                  int smemBytes,
                                                  int numDeviceSms) {
    bool canLaunch = false;

#define CHECK_COMBINE_COOPERATIVE_CASE(hiddenValue) { \
        int activeBlocksPerSm = 0; \
        const auto occupancyStatus = musaOccupancyMaxActiveBlocksPerMultiprocessor( \
            &activeBlocksPerSm, \
            combine<kUseLogfmt, hiddenValue, kCombineMaxTopk, kCombineMaxUnrolls>, \
            numThreads, \
            smemBytes); \
        canLaunch = occupancyStatus == musaSuccess && activeBlocksPerSm > 0 && \
            numSms <= activeBlocksPerSm * numDeviceSms; \
    } break

    SWITCH_HIDDEN(CHECK_COMBINE_COOPERATIVE_CASE);
#undef CHECK_COMBINE_COOPERATIVE_CASE
    return canLaunch;
}

void combine(const void* inData,
             const int* srcInfo,
             const int64_t* layoutRange,
             const int64_t* inTopkIdx,
             const float* topkWeights,
             void* outData,
             void* sendBuf,
             void* recvBuf,
             int* recvFlagBuf,
             size_t sendOff,
             size_t recvOff,
             size_t recvFlagOff,
             int* nextRecvCntBuf,
             int nextRecvCntBufSize,
             int64_t* waitStats,
             int numCombinedTokens,
             int hidden,
             int maxTokensPerRank,
             int numTopk,
             int numExperts,
             int currRank,
             int numRanks,
             bool useLogfmt,
             int phases,
             bool zeroCopy,
             int numComms,
             mcclDevComm* devComms,
             const mcclWindow_t* windows,
             unsigned signalsBase,
             void* workspace,
             int numDeviceSms,
             musaStream_t stream) {
    const bool hasSendPhase = (phases & LOW_LATENCY_SEND_PHASE) != 0;
    const bool hasRecvPhase = (phases & LOW_LATENCY_RECV_PHASE) != 0;
    bool fuseFullCombine =
        llCombineFusedCooperativeEnabled() and hasSendPhase and hasRecvPhase and
        not useLogfmt and MCCL_EP_LL_SCALAR_COMBINE_RECV and
        llCooperativeLaunchSupported();

    const int fusedMaxWarps = llCombineFusedMaxWarps(numCombinedTokens, numExperts);
    int fusedNumWarpGroups = 0;

    if (fuseFullCombine) {
        const int autoWarpGroups =
            calcWarpGroups(numExperts, numDeviceSms, fusedMaxWarps, 15);
        const int preferredWarpGroups =
            llCombineFusedWarpGroups(autoWarpGroups, fusedMaxWarps);

        auto tryWarpGroups = [&](int numWarpGroups) {
            if (numWarpGroups <= 0 or fusedMaxWarps / numWarpGroups < 2)
                return false;
            const int numWarpsPerGroup = fusedMaxWarps / numWarpGroups;
            const int numWarps = numWarpGroups * numWarpsPerGroup;
            const int numRecvTokensPerSm = ceil_div(numCombinedTokens, numDeviceSms);
            const int numSms = std::max(
                ceil_div(numExperts, numWarpGroups),
                numRecvTokensPerSm == 0 ? 1 :
                    ceil_div(numCombinedTokens, numRecvTokensPerSm));

            // Non-LogFMT send and scalar recv-reduce do not use the staged TME
            // dynamic shared-memory buffers.
            constexpr int smemBytes = 0;
            return canLaunchCombineCooperatively<false>(
                hidden, numWarps * 32, numSms, smemBytes, numDeviceSms);
        };

        if (tryWarpGroups(preferredWarpGroups)) {
            fusedNumWarpGroups = preferredWarpGroups;
        } else if (autoWarpGroups != preferredWarpGroups and tryWarpGroups(autoWarpGroups)) {
            fusedNumWarpGroups = autoWarpGroups;
        } else {
            fuseFullCombine = false;
        }
    }
    if (hasSendPhase and hasRecvPhase) {
        constexpr int kFullPhaseMaxNumWarps = 8;
        const int fullPhaseNumWarpGroups =
            calcWarpGroups(numExperts, numDeviceSms, kFullPhaseMaxNumWarps, 15);
        const bool splitForTmeRecv = MCCL_EP_LL_SPLIT_FOR_TME_RECV and hidden >= 4096;
        const bool splitFullPhase = useLogfmt or splitForTmeRecv or fullPhaseNumWarpGroups >= 4;
        if (splitFullPhase and not fuseFullCombine) {
            combine(inData, srcInfo, layoutRange, inTopkIdx, topkWeights,
                    outData, sendBuf, recvBuf, recvFlagBuf,
                    sendOff, recvOff, recvFlagOff,
                    nextRecvCntBuf, nextRecvCntBufSize, waitStats,
                    numCombinedTokens, hidden, maxTokensPerRank, numTopk, numExperts,
                    currRank, numRanks, useLogfmt, LOW_LATENCY_SEND_PHASE, zeroCopy,
                    numComms, devComms, windows, signalsBase, workspace, numDeviceSms, stream);
            combine(inData, srcInfo, layoutRange, inTopkIdx, topkWeights,
                    outData, sendBuf, recvBuf, recvFlagBuf,
                    sendOff, recvOff, recvFlagOff,
                    nextRecvCntBuf, nextRecvCntBufSize, waitStats,
                    numCombinedTokens, hidden, maxTokensPerRank, numTopk, numExperts,
                    currRank, numRanks, useLogfmt, LOW_LATENCY_RECV_PHASE, zeroCopy,
                    numComms, devComms, windows, signalsBase, workspace, numDeviceSms, stream);
            return;
        }
    }

    const int kMaxNumWarps =
        fuseFullCombine ? fusedMaxWarps :
        hasSendPhase ? 8 :
        (MCCL_EP_LL_SCALAR_COMBINE_RECV ? MCCL_EP_LL_COMBINE_SCALAR_RECV_MAX_WARPS : 32);
    const int autoWarpGroups = calcWarpGroups(numExperts, numDeviceSms, kMaxNumWarps, 15);
    const int numWarpGroups = fuseFullCombine ? fusedNumWarpGroups : autoWarpGroups;
    const int numWarpsPerGroup = kMaxNumWarps / numWarpGroups;
    const int numRecvPerSm = ceil_div(numCombinedTokens, numDeviceSms);
    EP_HOST_ASSERT(numWarpGroups > 0 and numWarpsPerGroup > 0 and numRecvPerSm >= 0);

    const auto numWarps = numWarpGroups * numWarpsPerGroup;
    auto numSms = max(ceil_div(numExperts, numWarpGroups),
                       numRecvPerSm == 0 ? 1 : ceil_div(numCombinedTokens, numRecvPerSm));
    if (MCCL_EP_LL_COMBINE_SCALAR_RECV_TOKEN_GRID &&
        !hasSendPhase && hasRecvPhase && MCCL_EP_LL_SCALAR_COMBINE_RECV) {
        numSms = max(1, min(numDeviceSms, numCombinedTokens));
    }

    // Check workspace
    auto atomicCleanFlag = static_cast<int*>(workspace);
    EP_HOST_ASSERT(3 * sizeof(int) <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(numTopk <= kCombineMaxTopk);

    // Online cast cannot use zero-copy
    EP_HOST_ASSERT(not (zeroCopy and useLogfmt));

    constexpr int kNumStages = 3;
    constexpr int kMaxNumGroups = 2;
    constexpr int kTMAAlignment = 128;

    MUtensorDescriptor hostSendBufTmeDesc = {};
    auto* sendBufTmeDesc = reinterpret_cast<MUtensorDescriptor*>(
        static_cast<uint8_t*>(workspace) + 128);
    if (MCCL_EP_LL_SPLIT_LOGFMT_SEND and useLogfmt and ((phases & LOW_LATENCY_SEND_PHASE) != 0)) {
        const int numScales = hidden / 128;
        const size_t numBytesPerSlot =
            align<size_t>(numScales * sizeof(mt_bfloat162), kTMAAlignment) + hidden * sizeof(mt_bfloat16);
        const uint64_t globalDim[5] = {
            static_cast<uint64_t>(numExperts) * maxTokensPerRank * numBytesPerSlot, 1, 1, 1, 1};
        const uint64_t strides[4] = {0, 0, 0, 0};
        const auto descStatus = muTensorDescriptorEncode(
            &hostSendBufTmeDesc, MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8, 1, sendBuf,
            globalDim, strides, MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE, 0);
        EP_HOST_ASSERT(descStatus == MUSA_SUCCESS);
        const auto copyStatus = musaMemcpyAsync(
            sendBufTmeDesc, &hostSendBufTmeDesc, sizeof(hostSendBufTmeDesc),
            musaMemcpyHostToDevice, stream);
        EP_HOST_ASSERT(copyStatus == musaSuccess);
    }

    // Send buffer size
    const int numMetaBytes = hidden / 128 * 4;
    const int alignedNumMetaBytes = align(numMetaBytes, kTMAAlignment);
    const int numSendTmaDataBytes = 32 * sizeof(int4) * kCombineMaxUnrolls;
    const int numSendTmaStageBytes = align(align(numSendTmaDataBytes, kTMAAlignment) + 16, kTMAAlignment);
    const int smemSendSize = ((phases & LOW_LATENCY_SEND_PHASE) != 0) ?
        (fuseFullCombine ? 0 :
         numWarps * align(kNumStages * numSendTmaStageBytes + alignedNumMetaBytes, kTMAAlignment)) : 0;

    // Receive buffer size. The BF16 scalar/vector recv-reduce path below does
    // not use the staged TME shared-memory buffer, so keep its launch smem at
    // zero instead of limiting occupancy with an unused ~100KB allocation.
    const bool scalarRecvOnly =
        !useLogfmt && !hasSendPhase && hasRecvPhase && MCCL_EP_LL_SCALAR_COMBINE_RECV;
    const bool fusedScalarRecv = fuseFullCombine && MCCL_EP_LL_SCALAR_COMBINE_RECV;
    const int numRecvTmaDataBytes = hidden * 2;
    const int numRecvTmaStageBytes = align(numRecvTmaDataBytes + 16, kTMAAlignment);
    const int smemRecvSize = ((phases & LOW_LATENCY_RECV_PHASE) != 0) ?
        ((scalarRecvOnly || fusedScalarRecv) ? 0 :
         kMaxNumGroups * align(kNumStages * numRecvTmaStageBytes + hidden * 2 + kNumStages * numMetaBytes * 3, kTMAAlignment)) : 0;

    // Total requirement
    const int smem_size = max(smemSendSize, smemRecvSize);

    if (MCCL_EP_LL_COMBINE_SPLIT_RECV_WAIT_REDUCE && scalarRecvOnly && not fuseFullCombine) {
        const int waitMaxNumWarps = MCCL_EP_LL_COMBINE_RECV_WAIT_MAX_WARPS;
        const int waitNumWarpGroups =
            calcWarpGroups(numExperts, numDeviceSms, waitMaxNumWarps, 15);
        const int waitNumWarpsPerGroup = waitMaxNumWarps / waitNumWarpGroups;
        const int waitNumWarps = waitNumWarpGroups * waitNumWarpsPerGroup;
        const int waitNumSms = max(1, min(numDeviceSms, ceil_div(numExperts, waitNumWarpGroups)));
        const int reduceMaxNumWarps = MCCL_EP_LL_COMBINE_SCALAR_RECV_REDUCE_MAX_WARPS;
        const int reduceNumWarpGroups =
            calcWarpGroups(numExperts, numDeviceSms, reduceMaxNumWarps, 15);
        const int reduceNumWarpsPerGroup = reduceMaxNumWarps / reduceNumWarpGroups;
        const int reduceNumWarps = reduceNumWarpGroups * reduceNumWarpsPerGroup;
        const int reduceNumSms = max(1, min(numDeviceSms, numCombinedTokens));

        EP_HOST_ASSERT(waitNumWarpGroups > 0 and waitNumWarpsPerGroup > 0);
        EP_HOST_ASSERT(reduceNumWarpGroups > 0 and reduceNumWarpsPerGroup > 0);

        SETUP_LAUNCH_CONFIG(waitNumSms, waitNumWarps * 32, stream);

        __dynamic_smem_bytes = 0;
        auto waitFunc = combineRecvWaitOnly<false>;
        LAUNCH_KERNEL(&cfg, waitFunc,
                      /*rankMask=*/nullptr,
                      recvFlagBuf,
                      recvFlagOff,
                      atomicCleanFlag,
                      waitStats,
                      numExperts,
                      currRank,
                      numRanks,
                      waitNumWarpGroups,
                      waitNumWarpsPerGroup,
                      devComms,
                      windows,
                      signalsBase);

#define COMBINE_SPLIT_RECV_LAUNCH_CASE(hidden) { \
        __num_sms = reduceNumSms; \
        __num_threads = reduceNumWarps * 32; \
        __dynamic_smem_bytes = 0; \
        auto combineFunc = combine<false, hidden, kCombineMaxTopk, kCombineMaxUnrolls, \
                                   LOW_LATENCY_RECV_PHASE, false, true>; \
        LAUNCH_KERNEL(&cfg, combineFunc, \
                      inData, \
                      srcInfo, \
                      layoutRange, \
                      inTopkIdx, \
                      topkWeights, \
                      /*rankMask=*/nullptr, \
                      outData, \
                      sendBuf, \
                      recvBuf, \
                      recvFlagBuf, \
                      sendOff, \
                      recvOff, \
                      recvFlagOff, \
                      atomicCleanFlag, \
                      nextRecvCntBuf, \
                      nextRecvCntBufSize, \
                      waitStats, \
                      numCombinedTokens, \
                      hidden, \
                      numTopk, \
                      maxTokensPerRank, \
                      numExperts, \
                      currRank, \
                      numRanks, \
                      reduceNumWarpGroups, \
                      reduceNumWarpsPerGroup, \
                      phases, \
                      zeroCopy, \
                      numComms, \
                      devComms, \
                      windows, \
                      sendBufTmeDesc, \
                      fuseFullCombine, \
                      signalsBase); \
    } break

        SWITCH_HIDDEN(COMBINE_SPLIT_RECV_LAUNCH_CASE);
#undef COMBINE_SPLIT_RECV_LAUNCH_CASE
        return;
    }

#define LAUNCH_FULL_COMBINE(kernel, ...) \
    do { \
        if (fuseFullCombine) { \
            MUSA_CHECK(launchCooperativeKernel( \
                (kernel), dim3(__num_sms), dim3(__num_threads), \
                __dynamic_smem_bytes, __stream, __VA_ARGS__)); \
        } else { \
            LAUNCH_KERNEL(nullptr, (kernel), __VA_ARGS__); \
        } \
    } while (0)

#define COMBINE_LAUNCH_CASE(hidden) { \
if (useLogfmt) { \
    if ((phases & LOW_LATENCY_SEND_PHASE) != 0) { \
        if constexpr (MCCL_EP_LL_SPLIT_LOGFMT_SEND) { \
            SET_SHARED_MEMORY_FOR_TMA((combineLogfmtSendTme<hidden, kCombineMaxUnrolls>)); \
            auto sendFunc = combineLogfmtSendTme<hidden, kCombineMaxUnrolls>; \
            LAUNCH_KERNEL(&cfg, sendFunc, \
                          inData, \
                          srcInfo, \
                          layoutRange, \
                          sendBuf, \
                          recvBuf, \
                          recvFlagBuf, \
                          sendOff, \
                          recvOff, \
                          recvFlagOff, \
                          atomicCleanFlag, \
                          nextRecvCntBuf, \
                          nextRecvCntBufSize, \
                          maxTokensPerRank, \
                          numExperts, \
                          currRank, \
                          numRanks, \
                          numWarpGroups, \
                          numWarpsPerGroup, \
                          numComms, \
                          devComms, \
                          windows, \
                          hostSendBufTmeDesc, \
                          signalsBase); \
            SET_SHARED_MEMORY_FOR_TMA((combineLogfmtEncodeInplace<hidden, kCombineMaxUnrolls>)); \
            auto encodeFunc = combineLogfmtEncodeInplace<hidden, kCombineMaxUnrolls>; \
            LAUNCH_KERNEL(&cfg, encodeFunc, \
                          sendBuf, \
                          layoutRange, \
                          maxTokensPerRank, \
                          numExperts, \
                          numRanks, \
                          numWarpGroups, \
                          numWarpsPerGroup); \
            __dynamic_smem_bytes = 0; \
            auto rdmaFunc = combineLogfmtSendRdma<hidden>; \
            LAUNCH_KERNEL(&cfg, rdmaFunc, \
                          srcInfo, \
                          layoutRange, \
                          sendBuf, \
                          recvBuf, \
                          recvFlagBuf, \
                          sendOff, \
                          recvOff, \
                          recvFlagOff, \
                          atomicCleanFlag, \
                          nextRecvCntBuf, \
                          nextRecvCntBufSize, \
                          maxTokensPerRank, \
                          numExperts, \
                          currRank, \
                          numRanks, \
                          numWarpGroups, \
                          numWarpsPerGroup, \
                          numComms, \
                          devComms, \
                          windows, \
                          signalsBase); \
        } else { \
            SET_SHARED_MEMORY_FOR_TMA((combine<true, hidden, kCombineMaxTopk, kCombineMaxUnrolls, LOW_LATENCY_SEND_PHASE>)); \
            auto sendFunc = combine<true, hidden, kCombineMaxTopk, kCombineMaxUnrolls, LOW_LATENCY_SEND_PHASE>; \
            LAUNCH_KERNEL(&cfg, sendFunc, \
                          inData, \
                          srcInfo, \
                          layoutRange, \
                          inTopkIdx, \
                          topkWeights, \
                          /*rankMask=*/nullptr, \
                          outData, \
                          sendBuf, \
                          recvBuf, \
                          recvFlagBuf, \
                          sendOff, \
                          recvOff, \
                          recvFlagOff, \
                          atomicCleanFlag, \
                          nextRecvCntBuf, \
                          nextRecvCntBufSize, \
                          waitStats, \
                          numCombinedTokens, \
                          hidden, \
                          numTopk, \
                          maxTokensPerRank, \
                          numExperts, \
                          currRank, \
                          numRanks, \
                          numWarpGroups, \
                          numWarpsPerGroup, \
                          phases, \
                          zeroCopy, \
                          numComms, \
                          devComms, \
                          windows, \
                          sendBufTmeDesc, \
                          fuseFullCombine, \
                          signalsBase); \
        } \
    } else { \
        SET_SHARED_MEMORY_FOR_TMA((combine<true, hidden, kCombineMaxTopk, kCombineMaxUnrolls, LOW_LATENCY_RECV_PHASE>)); \
        auto recvFunc = combine<true, hidden, kCombineMaxTopk, kCombineMaxUnrolls, LOW_LATENCY_RECV_PHASE>; \
        LAUNCH_KERNEL(&cfg, recvFunc, \
                      inData, \
                      srcInfo, \
                      layoutRange, \
                      inTopkIdx, \
                      topkWeights, \
                      /*rankMask=*/nullptr, \
                      outData, \
                      sendBuf, \
                      recvBuf, \
                      recvFlagBuf, \
                      sendOff, \
                      recvOff, \
                      recvFlagOff, \
                      atomicCleanFlag, \
                      nextRecvCntBuf, \
                      nextRecvCntBufSize, \
                      waitStats, \
                      numCombinedTokens, \
                      hidden, \
                      numTopk, \
                      maxTokensPerRank, \
                      numExperts, \
                      currRank, \
                      numRanks, \
                      numWarpGroups, \
                      numWarpsPerGroup, \
                      phases, \
                      zeroCopy, \
                      numComms, \
                      devComms, \
                      windows, \
                      sendBufTmeDesc, \
                      fuseFullCombine, \
                      signalsBase); \
} \
} else { \
    if (((phases & LOW_LATENCY_SEND_PHASE) != 0) && ((phases & LOW_LATENCY_RECV_PHASE) == 0)) { \
        SET_SHARED_MEMORY_FOR_TMA((combine<false, hidden, kCombineMaxTopk, kCombineMaxUnrolls, LOW_LATENCY_SEND_PHASE>)); \
        auto combineFunc = combine<false, hidden, kCombineMaxTopk, kCombineMaxUnrolls, LOW_LATENCY_SEND_PHASE>; \
        LAUNCH_KERNEL(&cfg, combineFunc, \
                      inData, \
                      srcInfo, \
                      layoutRange, \
                      inTopkIdx, \
                      topkWeights, \
                      /*rankMask=*/nullptr, \
                      outData, \
                      sendBuf, \
                      recvBuf, \
                      recvFlagBuf, \
                      sendOff, \
                      recvOff, \
                      recvFlagOff, \
                      atomicCleanFlag, \
                      nextRecvCntBuf, \
                      nextRecvCntBufSize, \
                      waitStats, \
                      numCombinedTokens, \
                      hidden, \
                      numTopk, \
                      maxTokensPerRank, \
                      numExperts, \
                      currRank, \
                      numRanks, \
                      numWarpGroups, \
                      numWarpsPerGroup, \
                      phases, \
                      zeroCopy, \
                      numComms, \
                      devComms, \
                      windows, \
                      sendBufTmeDesc, \
                      fuseFullCombine, \
                      signalsBase); \
    } else if (((phases & LOW_LATENCY_RECV_PHASE) != 0) && ((phases & LOW_LATENCY_SEND_PHASE) == 0)) { \
        SET_SHARED_MEMORY_FOR_TMA((combine<false, hidden, kCombineMaxTopk, kCombineMaxUnrolls, LOW_LATENCY_RECV_PHASE>)); \
        auto combineFunc = combine<false, hidden, kCombineMaxTopk, kCombineMaxUnrolls, LOW_LATENCY_RECV_PHASE>; \
        LAUNCH_KERNEL(&cfg, combineFunc, \
                      inData, \
                      srcInfo, \
                      layoutRange, \
                      inTopkIdx, \
                      topkWeights, \
                      /*rankMask=*/nullptr, \
                      outData, \
                      sendBuf, \
                      recvBuf, \
                      recvFlagBuf, \
                      sendOff, \
                      recvOff, \
                      recvFlagOff, \
                      atomicCleanFlag, \
                      nextRecvCntBuf, \
                      nextRecvCntBufSize, \
                      waitStats, \
                      numCombinedTokens, \
                      hidden, \
                      numTopk, \
                      maxTokensPerRank, \
                      numExperts, \
                      currRank, \
                      numRanks, \
                      numWarpGroups, \
                      numWarpsPerGroup, \
                      phases, \
                      zeroCopy, \
                      numComms, \
                      devComms, \
                      windows, \
                      sendBufTmeDesc, \
                      fuseFullCombine, \
                      signalsBase); \
    } else { \
        SET_SHARED_MEMORY_FOR_TMA((combine<false, hidden, kCombineMaxTopk, kCombineMaxUnrolls>)); \
        auto combineFunc = combine<false, hidden, kCombineMaxTopk, kCombineMaxUnrolls>; \
        LAUNCH_FULL_COMBINE(combineFunc, \
                      inData, \
                      srcInfo, \
                      layoutRange, \
                      inTopkIdx, \
                      topkWeights, \
                      /*rankMask=*/nullptr, \
                      outData, \
                      sendBuf, \
                      recvBuf, \
                      recvFlagBuf, \
                      sendOff, \
                      recvOff, \
                      recvFlagOff, \
                      atomicCleanFlag, \
                      nextRecvCntBuf, \
                      nextRecvCntBufSize, \
                      waitStats, \
                      numCombinedTokens, \
                      hidden, \
                      numTopk, \
                      maxTokensPerRank, \
                      numExperts, \
                      currRank, \
                      numRanks, \
                      numWarpGroups, \
                      numWarpsPerGroup, \
                      phases, \
                      zeroCopy, \
                      numComms, \
                      devComms, \
                      windows, \
                      sendBufTmeDesc, \
                      fuseFullCombine, \
                      signalsBase); \
    } \
} } break

    SETUP_LAUNCH_CONFIG(numSms, numWarps * 32, stream);
    SWITCH_HIDDEN(COMBINE_LAUNCH_CASE);
#undef COMBINE_LAUNCH_CASE
#undef LAUNCH_FULL_COMBINE
}

} // namespace internode_ll

} // namespace mccl_ep
