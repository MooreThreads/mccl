/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "device.h"
#include "collectives.h"
#include "common.h"

__shared__ mcclShmemData mcclShmem;
#if __MUSA_ARCH__ <= 430
  __shared__ ulong2 mcclShmemPerWarp[mcclShmemScratchWarpSize()*(MCCL_MAX_NTHREADS/WARP_SIZE)/sizeof(ulong2)];
#endif

struct RunWorkNop {
  __device__ void run() {}
};

__global__ void mcclDevKernel_Generic(mcclDevKernelArgs4K MCCL_GRID_CONSTANT const args4K) {
  mcclKernelMain<-1, RunWorkNop>(args4K);
}

__device__ void mcclDevFunc_Nop() {}
