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

#ifndef MCCL_DEVICE_SYMMETRIC_PRIMITIVES_H_
#define MCCL_DEVICE_SYMMETRIC_PRIMITIVES_H_

#include "sym_kernels.h"
#include "bitops.h"
#include "collectives.h"
#include "../op128.h"
#include "../reduce_kernel.h"
#include "tma_ptx.cuh"

// One CTA-local staging tile used by native MTX paths. The current S5000 GIN
// kernels keep the tile optional, so unsupported toolkits pay no shared-memory
// cost and continue through the LSA fallback.
constexpr int mcclSymkTmaChunkBytes = 16 << 10;
struct alignas(16) mcclSymkTmaSmem {
  mccl_mbarrier_t barrier;
  alignas(16) unsigned char payload[mcclSymkTmaChunkBytes];
};

// MUSA MP31 supports kernel-argument address taking through __grid_constant__,
// as required by the ordinary collective entry points as well.
#define MCCL_GRID_CONSTANT __grid_constant__

// flattenIx(pos0, dim0, pos1, dim1, pos2, dim2, ...)
// Given a position vector `pos` in a rectangular index space with lengths in the `dim`
// vector, flatten that down to a linear index. The fastest moving dimension is given first.
__device__ __forceinline__ int flattenIx() { return 0; }

template<typename Int0, typename Int1, typename ...Ints>
static __device__ Int0 flattenIx(Int0 pos, Int1 size, Ints ...more) {
  return pos + size*flattenIx(more...);
}

namespace {
struct mcclSymkArgsHandler {
  mcclDevComm const& comm;
  mcclLLA2AHandle const& lsaLLA2A;
  struct mcclSymkChannelWorkRange* channelWorkRange;
  struct mcclSymkDevWork* devWork;
  uint32_t nRanks_rcp32;

  __device__ mcclSymkArgsHandler(mcclSymkDevWorkArgs const* args):
    comm(args->kcomm.devComm),
    lsaLLA2A(args->kcomm.lsaLLA2A) {
    channelWorkRange = args->getWorkRange();

    devWork = args->getWorks(args->nMaxChannels);
    nRanks_rcp32 = comm.nRanks_rcp32;
  }

  template<typename T>
    __device__ void getWorkRange(int block,
                                 uint16_t& workLo, size_t& indexLo, uint16_t& workHi, size_t& indexHi) {
    constexpr int EltPerCell = MCCL_SYM_KERNEL_CELL_SIZE / sizeof(T);
    uint32_t fracLo, fracHi;

    // Where the work begins
    workLo = (block==0) ? 0 : channelWorkRange[block-1].workHi; // start where predecessor ends
    fracLo = (block==0) ? 0 : channelWorkRange[block-1].fracHi + 1;
    // If the predecessor ended on the work boundary, then we step to the beginning of the next work.
    // This ensures we never have empty parts.
    if (fracLo == 0x10000) {
      workLo++;
      fracLo = 0;
    }
    struct mcclSymkDevWork const& dwLo = devWork[workLo];
    indexLo = ((fracLo * divUp(dwLo.nElts, EltPerCell)) >> 16) * EltPerCell;

    // Where the work ends
    workHi = channelWorkRange[block].workHi;
    fracHi = channelWorkRange[block].fracHi + 1;
    struct mcclSymkDevWork const& dwHi = devWork[workHi];
    indexHi = min(((fracHi * divUp(dwHi.nElts, EltPerCell)) >> 16) * EltPerCell, dwHi.nElts);
  }

  template<typename T>
    __device__ void getWorkRangeFused(int blockIdx, int w,
                                      int& block, int& nBlocks, size_t& indexLo, size_t& indexHi) {
    constexpr int EltPerCell = MCCL_SYM_KERNEL_CELL_SIZE / sizeof(T);
    struct mcclSymkDevWork const& dw = devWork[w];
    uint32_t fracLo, fracHi;
    int lastBlock;

    block = blockIdx - dw.sChannelId;
    nBlocks = dw.nChannels;
    lastBlock = dw.sChannelId+dw.nChannels-1;

    // Where the work begins
    fracLo = (dw.sChannelId>0 && channelWorkRange[dw.sChannelId-1].workHi == w) ? ((channelWorkRange[dw.sChannelId-1].fracHi + 1) & 0xFFFF) : 0;
    indexLo = ((fracLo * divUp(dw.nElts, EltPerCell)) >> 16) * EltPerCell;
    fracHi = (channelWorkRange[lastBlock].workHi == w) ? channelWorkRange[lastBlock].fracHi + 1 : 0x10000;
    indexHi = min(((fracHi * divUp(dw.nElts, EltPerCell)) >> 16) * EltPerCell, dw.nElts);
  }

  template<typename T, typename Fn>
    __device__ void forEachWork(Fn const& fn) {
      uint16_t workLo, workHi;
      size_t indexLo, indexHi;

      getWorkRange<T>(blockIdx.x, workLo, indexLo, workHi, indexHi);

      #pragma unroll 1
      for (int w = workLo; w <= workHi; w++) {
        struct mcclSymkDevWork const& dw = devWork[w];
        size_t const& nAllElts = dw.nElts;
        size_t currentIndexLo, currentIndexHi;
        int block, nBlocks;
        if (blockIdx.x >= dw.sChannelId && blockIdx.x < dw.sChannelId + dw.nChannels) {
          getWorkRangeFused<T>(blockIdx.x, w, block, nBlocks, currentIndexLo, currentIndexHi);
        } else {
          currentIndexLo = (w > workLo) ? 0 : indexLo;
          currentIndexHi = (w < workHi) ? nAllElts : indexHi;
          block = 0;
          nBlocks = 1;
        }

        fn(block, nBlocks, currentIndexHi - currentIndexLo, nAllElts,
           mcclSymPtr<T>(dw.inputWin, dw.inputOff) + currentIndexLo,
           mcclSymPtr<T>(dw.outputWin, dw.outputOff) + currentIndexLo);

        currentIndexLo = 0;
      }
  }

  // GIN signals and scratch are per physical CTA. Do not give each CTA a
  // fused work's entire range, as the LD/ST kernels' cooperative helper does.
  template<typename T, typename Fn>
    __device__ void forEachWorkNoFusion(Fn const& fn) {
      uint16_t lo, hi;
      size_t begin, end;
      getWorkRange<T>(blockIdx.x, lo, begin, hi, end);
      for (int w = lo; w <= hi; ++w) {
        auto const& dw = devWork[w];
        size_t first = w == lo ? begin : 0;
        size_t last = w == hi ? end : dw.nElts;
        fn(last - first, dw.nElts,
           mcclSymPtr<T>(dw.inputWin, dw.inputOff) + first,
           mcclSymPtr<T>(dw.outputWin, dw.outputOff) + first);
      }
    }

  template<typename T, typename Fn>
    __device__ void singleWork(Fn const& fn) {
      uint16_t w;
      size_t indexLo, indexHi;

      getWorkRange<T>(blockIdx.x, w, indexLo, w, indexHi);

      struct mcclSymkDevWork const& dw = devWork[w];

      fn(indexHi - indexLo, dw.nElts,
         mcclSymPtr<T>(dw.inputWin, dw.inputOff) + indexLo,
         mcclSymPtr<T>(dw.outputWin, dw.outputOff) + indexLo);
  }
};
}

template<template<typename> typename Red, typename T, bool mtls>
struct mcclSymkAccumType { using Type = T; };

// Only Red's whose opArg is invariant w.r.t. the datatype can have a different
// accumulator type. At the moment this excludes integer min/max, sumpostdiv,
// and premulsum.
template<> struct mcclSymkAccumType<FuncSum, __half, false> { using Type = float; };
#if defined(__MUSA_BF16_TYPES_EXIST__)
template<> struct mcclSymkAccumType<FuncSum, __mt_bfloat16, false> { using Type = float; };
#endif
#if defined(__mt_fp8_TYPES_EXIST__)
template<> struct mcclSymkAccumType<FuncSum, __mt_fp8_e4m3, false> { using Type = float; };
template<> struct mcclSymkAccumType<FuncSum, __mt_fp8_e5m2, false> { using Type = float; };
#endif
#endif
