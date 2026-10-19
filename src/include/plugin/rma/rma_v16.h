/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef RMA_V16_H_
#define RMA_V16_H_
#include "mccl_net.h"
#include "rma/rma_v15.h"

typedef mcclRmaConfig_v15_t mcclRmaConfig_v16_t;

typedef struct {
  // True when the backend flushes all previously-received puts on any received signal, from any peer.
  // Reported per collComm: the AND over all NICs the collComm uses.
  bool flushesAllPutsOnAnySignal;
} mcclRmaProperties_v16_t;

// Same as the prior version, plus a per-collComm getRmaProperties query.
typedef struct {
  const char* name;
  mcclResult_t (*init)(void** ctx, uint64_t commId, mcclDebugLogger_t logFunction);
  mcclResult_t (*devices)(int* ndev);
  // Get the RMA properties for `collComm`.
  mcclResult_t (*getRmaProperties)(void* collComm, mcclRmaProperties_v16_t* rmaProps);
  mcclResult_t (*getProperties)(int dev, mcclNetProperties_v12_t* props);
  mcclResult_t (*listen)(void* ctx, int dev, void* handle, void** listenComm);
  mcclResult_t (*connect)(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm);
  mcclResult_t (*createContext)(void* collComm, mcclRmaConfig_v16_t* config, void** rmaCtx);
  mcclResult_t (*regMrSym)(void* collComm, void* data, size_t size, int type, uint64_t mrFlags, void** mhandle);
  mcclResult_t (*regMrSymDmaBuf)(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd,
                                 uint64_t mrFlags, void** mhandle);
  mcclResult_t (*deregMrSym)(void* collComm, void* mhandle);
  mcclResult_t (*destroyContext)(void* rmaCtx);
  mcclResult_t (*closeColl)(void* collComm);
  mcclResult_t (*closeListen)(void* listenComm);

  // optFlags carries mcclRmaOptFlags.
  mcclResult_t (*iput)(void* rmaCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size, uint64_t dstOff,
                       void* dstMhandle, uint32_t rank, uint32_t optFlags, void** request);
  mcclResult_t (*iputSignal)(void* rmaCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size, uint64_t dstOff,
                             void* dstMhandle, uint32_t rank, uint64_t signalOff, void* signalMhandle,
                             uint64_t signalValue, uint32_t signalOp, bool isStrongSignal, uint32_t optFlags,
                             void** request);
  mcclResult_t (*iget)(void* rmaCtx, int context, uint64_t remoteOff, void* remoteMhandle, size_t size,
                       uint64_t localOff, void* localMhandle, uint32_t rank, uint32_t optFlags, void** request);

  mcclResult_t (*iflush)(void* rmaCtx, int context, void* mhandle, uint32_t rank, void** request);
  mcclResult_t (*test)(void* collComm, void* request, int* done);
  mcclResult_t (*rmaProgress)(void* rmaCtx);
  mcclResult_t (*queryLastError)(void* rmaCtx, bool* hasError);
  mcclResult_t (*finalize)(void* ctx);
} mcclRma_v16_t;
#endif
