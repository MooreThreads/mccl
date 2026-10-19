/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdint.h>

#include "checks.h"
#include "mccl_device/utility.h"
#include "rma/rma_ce.h"

// This is deliberately a single CTA: the CTA barrier makes the release point
// unambiguous.  It is the RMA analogue of NCCL Simple's payload-store,
// system-fence, then connection-step publication sequence.
__global__ void mcclRmaNcclOrderedPutKernel(volatile uint8_t* peerDst,
                                             const uint8_t* src, size_t bytes,
                                             volatile uint64_t* peerSignal,
                                             uint64_t sequence) {
  for (size_t offset = threadIdx.x; offset < bytes; offset += blockDim.x) {
    peerDst[offset] = src[offset];
  }
  // Each release fence orders the stores issued by the calling thread.
  // Mirror NCCL postPeer: every producer thread fences its own peer stores
  // before the CTA leader publishes the connection step.
  mccl::utility::fenceReleaseSystemWithFlush();
  __syncthreads();
  if (threadIdx.x == 0) {
    // All producer fences completed before this release publication.
    *peerSignal = sequence;
  }
}

__global__ void mcclRmaNcclOrderedWaitKernel(const volatile uint64_t* signal,
                                              uint64_t sequence) {
  if (threadIdx.x == 0) {
    while (*signal < sequence) { }
    // Pair with the sender's system fence before downstream stream work.
    mccl::utility::fenceAcquireSystem();
  }
}

mcclResult_t mcclRmaNcclOrderedPutLaunch(void* peerDst, const void* src,
                                         size_t bytes, uint64_t* peerSignal,
                                         uint64_t sequence, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  dim3 grid(1, 1, 1);
  dim3 block(256, 1, 1);
  void* args[] = {&peerDst, &src, &bytes, &peerSignal, &sequence};
  MUSACHECKGOTO(musaLaunchKernel((const void*)&mcclRmaNcclOrderedPutKernel,
                                 grid, block, args, 0, stream), ret, fail);
exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclRmaNcclOrderedWaitLaunch(const uint64_t* signal,
                                          uint64_t sequence, musaStream_t stream) {
  mcclResult_t ret = mcclSuccess;
  dim3 grid(1, 1, 1);
  dim3 block(1, 1, 1);
  void* args[] = {&signal, &sequence};
  MUSACHECKGOTO(musaLaunchKernel((const void*)&mcclRmaNcclOrderedWaitKernel,
                                 grid, block, args, 0, stream), ret, fail);
exit:
  return ret;
fail:
  goto exit;
}
