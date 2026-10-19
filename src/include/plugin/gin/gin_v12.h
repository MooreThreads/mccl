/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef GIN_V12_H_
#define GIN_V12_H_

typedef struct {
  const char* name;
  mcclResult_t (*init)(void** ctx, uint64_t commId, mcclDebugLogger_t logFunction);
  mcclResult_t (*devices)(int* ndev);
  mcclResult_t (*getProperties)(int dev, mcclNetProperties_v11_t* props);
  mcclResult_t (*listen)(void* ctx, int dev, void* handle, void** listenComm);
  mcclResult_t (*connect)(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm);
  mcclResult_t (*createContext)(void* collComm, int nSignals, int nCounters, int queueDepth, int trafficClass, void** ginCtx, mcclNetDeviceHandle_v11_t** devHandle);
  mcclResult_t (*regMrSym)(void* collComm, void* data, size_t size, int type, uint64_t mrFlags, void** mhandle, void **ginHandle);
  mcclResult_t (*regMrSymDmaBuf)(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd, uint64_t mrFlags, void** mhandle, void **ginHandle);
  mcclResult_t (*deregMrSym)(void* collComm, void* mhandle);
  mcclResult_t (*destroyContext)(void* ginCtx);
  mcclResult_t (*closeColl)(void* collComm);
  mcclResult_t (*closeListen)(void* listenComm);

  mcclResult_t (*iput)(void* collComm, uint64_t srcOff, void* srcMhandle, size_t size,
      uint64_t dstOff, void* dstMhandle, uint32_t rank, void** request);
  mcclResult_t (*iputSignal)(void* collComm, uint64_t srcOff, void* srcMhandle,
      size_t size, uint64_t dstOff, void* dstMhandle,
      uint32_t rank, uint64_t signalOff, void *signalMhandle,
      uint64_t signalValue, uint32_t signalOp, void** request);

  mcclResult_t (*test)(void* collComm, void* request, int* done);
  mcclResult_t (*ginProgress)(void* collComm);
  mcclResult_t (*queryLastError)(void* ginCtx, bool *hasError);
  mcclResult_t (*finalize)(void* ctx);

  mcclResult_t (*iget)(void* collComm, uint64_t remoteOff, void* remoteMhandle, size_t size,
      uint64_t localOff, void* localMhandle, uint32_t rank, void** request);
  mcclResult_t (*iflush)(void* collComm, void* localMhandle, uint32_t rank, void** request);
} mcclGin_v12_t;

#endif // end include guard
