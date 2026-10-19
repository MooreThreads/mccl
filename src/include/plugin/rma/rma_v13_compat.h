/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef GIN_V13_H_
#define GIN_V13_H_
#include "rma/rma_net_properties.h"

typedef struct {
  int nSignals;
  int nCounters;
  int nContexts;
  int queueDepth;
  int trafficClass;
} mcclGinConfig_v13_t;

typedef struct {
  // Name of the GIN support (mainly for logs)
  const char* name;
  // Initialize the GIN support.
  mcclResult_t (*init)(void** ctx, uint64_t commId, mcclDebugLogger_t logFunction);
  // Return the number of adapters capable of doing GIN operations.
  // If ndev returns 0, all other functions might be set to NULL.
  mcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  mcclResult_t (*getProperties)(int dev, mcclNetProperties_v12_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to MCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create connections.
  mcclResult_t (*listen)(void* ctx, int dev, void* handle, void** listenComm);
  // Create a group for GIN operations. handles have been created
  // using listen() above. rank indicates caller's rank in the collective network.
  mcclResult_t (*connect)(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm);
  // Create device-side GIN context. devHandle will be passed to device code.
  mcclResult_t (*createContext)(void* collComm, mcclGinConfig_v13_t* config, void** ginCtx,
                                mcclNetDeviceHandle_v11_t** devHandle);
  // Collective memory registration
  mcclResult_t (*regMrSym)(void* collComm, void* data, size_t size, int type, uint64_t mrFlags, void** mhandle,
                           void** ginHandle);
  mcclResult_t (*regMrSymDmaBuf)(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd,
                                 uint64_t mrFlags, void** mhandle, void** ginHandle);
  mcclResult_t (*deregMrSym)(void* collComm, void* mhandle);
  // Close and free collective comm objects
  mcclResult_t (*destroyContext)(void* ginCtx);
  mcclResult_t (*closeColl)(void* collComm);
  mcclResult_t (*closeListen)(void* listenComm);

  // Put operations
  mcclResult_t (*iput)(void* ginCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size, uint64_t dstOff,
                       void* dstMhandle, uint32_t rank, void** request);
  mcclResult_t (*iputSignal)(void* ginCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size, uint64_t dstOff,
                             void* dstMhandle, uint32_t rank, uint64_t signalOff, void* signalMhandle,
                             uint64_t signalValue, uint32_t signalOp, void** request);
  mcclResult_t (*iget)(void* ginCtx, int context, uint64_t remoteOff, void* remoteMhandle, size_t size,
                       uint64_t localOff, void* localMhandle, uint32_t rank, void** request);

  mcclResult_t (*iflush)(void* ginCtx, int context, void* mhandle, uint32_t rank, void** request);

  // Test whether a request is complete.
  mcclResult_t (*test)(void* collComm, void* request, int* done);

  // Progress function. Will be called if non-NULL in GIN_PROXY mode, or if devHandle.needsProxyProgress=1.
  mcclResult_t (*ginProgress)(void* ginCtx);

  // Query the last error for the GIN support. Particularly important when ginProgress is not used, to report errors.
  mcclResult_t (*queryLastError)(void* ginCtx, bool* hasError);

  // Finalize the GIN support
  mcclResult_t (*finalize)(void* ctx);
} mcclGin_v13_t;
#endif // end include guard
