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

#ifndef NET_V11_H_
#define NET_V11_H_

typedef struct {
  int ndevs;
  int devs[MCCL_NET_MAX_DEVS_PER_NIC];
} mcclNetVDeviceProps_v11_t;

#define MCCL_NET_TRAFFIC_CLASS_UNDEF -1

typedef struct {
  // Plugin-specific TC value
  int trafficClass;
} mcclNetCommConfig_v11_t;

typedef struct {
  char* name;                      // Used mostly for logging.
  char* pciPath;                   // Path to the PCI device in /sys.
  uint64_t guid;                   // Unique identifier for the NIC chip. Important for
                                   // cards with multiple PCI functions (Physical or virtual).
  int ptrSupport;                  // [MCCL_PTR_HOST|MCCL_PTR_MUSA|MCCL_PTR_DMABUF]
  int regIsGlobal;                 // regMr is not tied to a particular comm
  int forceFlush;                  // Force a flush on receives
  int speed;                       // Port speed in Mbps.
  int port;                        // Port number.
  float latency;                   // Network latency
  int maxComms;                    // Maximum number of comms we can create
  int maxRecvs;                    // Maximum number of grouped receives.
  mcclNetDeviceType netDeviceType; // Network offload type
  int netDeviceVersion;            // Version number for network offload
  mcclNetVDeviceProps_v11_t vProps;
  size_t maxP2pBytes;              // Max transfer size for point-to-point operations
  size_t maxCollBytes;             // Max transfer size for collective operations
  int maxMultiRequestSize;         // Maximum number of requests supported in a single multi-request.
} mcclNetProperties_v11_t;

#define MCCL_NET_ATTR_UNDEF -1

#define MCCL_NET_ATTR_INIT { \
  { MCCL_NET_ATTR_UNDEF, MCCL_NET_ATTR_UNDEF, MCCL_NET_ATTR_UNDEF, MCCL_NET_ATTR_UNDEF }, /* sendCommAttr */ \
  { MCCL_NET_ATTR_UNDEF, MCCL_NET_ATTR_UNDEF, MCCL_NET_ATTR_UNDEF, MCCL_NET_ATTR_UNDEF }, /* recvCommAttr */ \
  (uint32_t)MCCL_NET_ATTR_UNDEF, /* op */ \
  (uint32_t)MCCL_NET_ATTR_UNDEF, /* algo */ \
  (uint32_t)MCCL_NET_ATTR_UNDEF, /* proto */ \
}

typedef struct {
  int32_t maxConcurrentPeers;
  int32_t minConcurrentPeers;
  int32_t maxFlowsPerPeer;
  int32_t minFlowsPerPeer;
} mcclNetCommAttr_v11_t;

typedef struct {
  mcclNetCommAttr_v11_t sendCommAttr;
  mcclNetCommAttr_v11_t recvCommAttr;
  uint32_t op;
  uint32_t algo;
  uint32_t proto;
} mcclNetAttr_v11_t;

typedef struct {
  // Name of the network (mainly for logs)
  const char* name;
  // Initialize the network.
  mcclResult_t (*init)(void** ctx, uint64_t commId, mcclNetCommConfig_v11_t* config, mcclDebugLogger_t logFunction, mcclProfilerCallback_t profFunction);
  // Return the number of adapters.
  mcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  mcclResult_t (*getProperties)(int dev, mcclNetProperties_v11_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to MCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create a connection.
  mcclResult_t (*listen)(void* ctx, int dev, void* handle, void** listenComm);
  // Connect to a handle and return a sending comm object for that peer.
  // This call must not block for the connection to be established, and instead
  // should return successfully with sendComm == NULL with the expectation that
  // it will be called again until sendComm != NULL.
  // If *sendDevComm points to a valid object, then MCCL is requesting device offload for this connection
  mcclResult_t (*connect)(void* ctx, int dev, void* handle, void** sendComm, mcclNetDeviceHandle_v11_t** sendDevComm);
  // Finalize connection establishment after remote peer has called connect.
  // This call must not block for the connection to be established, and instead
  // should return successfully with recvComm == NULL with the expectation that
  // it will be called again until recvComm != NULL.
  // If *recvDevComm points to a valid object, then MCCL is requesting device offload for this connection
  mcclResult_t (*accept)(void* listenComm, void** recvComm, mcclNetDeviceHandle_v11_t** recvDevComm);
  // Register/Deregister memory. Comm can be either a sendComm or a recvComm.
  // Type is either MCCL_PTR_HOST or MCCL_PTR_MUSA.
  mcclResult_t (*regMr)(void* comm, void* data, size_t size, int type, void** mhandle);
  /* DMA-BUF support */
  mcclResult_t (*regMrDmaBuf)(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle);
  mcclResult_t (*deregMr)(void* comm, void* mhandle);
  // Asynchronous send to a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  mcclResult_t (*isend)(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request);
  // Asynchronous recv from a peer.
  // May return request == NULL if the call cannot be performed (or would block)
  mcclResult_t (*irecv)(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** phandles, void** request);
  // Perform a flush/fence to make sure all data received with MCCL_PTR_MUSA is
  // visible to the GPU
  mcclResult_t (*iflush)(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request);
  // Test whether a request is complete. If size is not NULL, it returns the
  // number of bytes sent/received.
  mcclResult_t (*test)(void* request, int* done, int* sizes);
  // Close and free send/recv comm objects
  mcclResult_t (*closeSend)(void* sendComm);
  mcclResult_t (*closeRecv)(void* recvComm);
  mcclResult_t (*closeListen)(void* listenComm);

  // Copy the given mhandle to a dptr in a format usable by this plugin's device code
  mcclResult_t (*getDeviceMr)(void* comm, void* mhandle, void** dptr_mhandle);

  // Notify the plugin that a recv has completed by the device
  mcclResult_t (*irecvConsumed)(void* recvComm, int n, void* request);

  // Virtual NIC APIs. makeVDevice will create a virtual NIC given the specified properties, and tell the caller
  // what index this new vNIC exists at
  mcclResult_t (*makeVDevice)(int* d, mcclNetVDeviceProps_v11_t* props);
  // Finalize the network.
  mcclResult_t (*finalize)(void* ctx);

  mcclResult_t (*setNetAttr)(void* ctx, mcclNetAttr_v11_t* netAttr);
} mcclNet_v11_t;

typedef struct {
  void* mhandle;
  void* address;
  size_t size;
} mcclNetSGE_v11_t;

typedef struct {
  // Name of the collective network (mainly for logs)
  const char* name;
  // Initialize the collective network.
  mcclResult_t (*init)(void** ctx, uint64_t commId, mcclDebugLogger_t logFunction);
  // Return the number of adapters capable of doing collective operations.
  // If ndev returns 0, all other functions might be set to NULL.
  mcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  mcclResult_t (*getProperties)(int dev, mcclNetProperties_v11_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to MCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create connections.
  mcclResult_t (*listen)(void* ctx, int dev, void* handle, void** listenComm);
  // Create a group for collective operations. handles have been created
  // using listen() above. rank indicates caller's rank in the collective network.
  mcclResult_t (*connect)(void* handles[], int nranks, int rank, void* listenComm, void** collComm);
  // Returns whether a reduction operation on a data type is supported.
  // 1 for supported, 0 otherwise.
  mcclResult_t (*reduceSupport)(mcclDataType_t dataType, mcclRedOp_t redOp, int* supported);
  // Register/Deregister memory. Type is either MCCL_PTR_HOST or MCCL_PTR_MUSA.
  mcclResult_t (*regMr)(void* collComm, void* data, size_t size, int type, void** mhandle);
  /* DMA-BUF support */
  mcclResult_t (*regMrDmaBuf)(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle);
  mcclResult_t (*deregMr)(void* collComm, void* mhandle);
  // Performs an asynchronous allreduce operation on the collective group.
  // May return request == NULL if the call cannot be performed (or would block).
  mcclResult_t (*iallreduce)(void* collComm, void* sendData, void* recvData, size_t count,
      mcclDataType_t dataType, mcclRedOp_t redOp, void* sendMhandle, void* recvMhandle, void** request);
  mcclResult_t (*iallgather)(void* collComm, void* sendData, int nRecvParts, mcclNetSGE_v11_t* recvParts,
                             size_t bytesPerRank, size_t windowOffset, size_t windowBytes,
                             void* sendMhandle, void** request);
  mcclResult_t (*ireducescatter)(void* collComm, int nSendParts, mcclNetSGE_v11_t* sendParts, void* recvData,
                                 size_t bytesPerRank, size_t windowOffset, size_t windowBytes,
                                 mcclDataType_t dataType, mcclRedOp_t redOp,
                                 void* recvMhandle, void** request);
  // Perform a flush/fence to make sure all data received with MCCL_PTR_MUSA is
  // visible to the GPU
  mcclResult_t (*iflush)(void* collComm, void* data, int size, void* mhandle, void** request);
  // Test whether a request is complete. If size is not NULL, it returns the
  // number of bytes sent/received.
  mcclResult_t (*test)(void* request, int* done, int* size);
  // Close and free collective comm objects
  mcclResult_t (*closeColl)(void* collComm);
  mcclResult_t (*closeListen)(void* listenComm);

  // Create a virtual NIC given the specified properties, which can be accessed at device index d
  mcclResult_t (*makeVDevice)(int* d, mcclNetVDeviceProps_v11_t* props);
  // Finalize the collective network.
  mcclResult_t (*finalize)(void* ctx);
} mcclCollNet_v11_t;

typedef struct {
  // Name of the GIN support (mainly for logs)
  const char* name;
  // Initialize the GIN support.
  mcclResult_t (*init)(void** ctx, uint64_t commId, mcclDebugLogger_t logFunction);
  // Return the number of adapters capable of doing GIN operations.
  // If ndev returns 0, all other functions might be set to NULL.
  mcclResult_t (*devices)(int* ndev);
  // Get various device properties.
  mcclResult_t (*getProperties)(int dev, mcclNetProperties_v11_t* props);
  // Create a receiving object and provide a handle to connect to it. The
  // handle can be up to MCCL_NET_HANDLE_MAXSIZE bytes and will be exchanged
  // between ranks to create connections.
  mcclResult_t (*listen)(void* ctx, int dev, void* handle, void** listenComm);
  // Create a group for GIN operations. handles have been created
  // using listen() above. rank indicates caller's rank in the collective network.
  mcclResult_t (*connect)(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm);
  // Create device-side GIN context. devHandle will be passed to device code.
  // This function is not used in GIN_PROXY mode.
  mcclResult_t (*createContext)(void* collComm, int nSignals, int nCounters, int queueDepth, int trafficClass, void** ginCtx, mcclNetDeviceHandle_v11_t** devHandle);
  // Collective memory registration
  mcclResult_t (*regMrSym)(void* collComm, void* data, size_t size, int type, uint64_t mrFlags, void** mhandle, void **ginHandle);
  mcclResult_t (*regMrSymDmaBuf)(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd, uint64_t mrFlags, void** mhandle, void **ginHandle);
  mcclResult_t (*deregMrSym)(void* collComm, void* mhandle);
  // Close and free collective comm objects
  mcclResult_t (*destroyContext)(void* ginCtx);
  mcclResult_t (*closeColl)(void* collComm);
  mcclResult_t (*closeListen)(void* listenComm);

  // Put operations
  mcclResult_t (*iput)(void* collComm, uint64_t srcOff, void* srcMhandle, size_t size,
      uint64_t dstOff, void* dstMhandle, uint32_t rank, void** request);
  mcclResult_t (*iputSignal)(void* collComm, uint64_t srcOff, void* srcMhandle,
      size_t size, uint64_t dstOff, void* dstMhandle,
      uint32_t rank, uint64_t signalOff, void *signalMhandle,
      uint64_t signalValue, uint32_t signalOp, void** request);

  // Test whether a request is complete.
  mcclResult_t (*test)(void* collComm, void* request, int* done);

  // Progress function. Will be called if non-NULL in GIN_PROXY mode, or if devHandle.needsProxyProgress=1.
  mcclResult_t (*ginProgress)(void* collComm);

  // Query the last error for the GIN support. Particularly important when ginProgress is not used, to report errors.
  mcclResult_t (*queryLastError)(void* ginCtx, bool *hasError);

  // Finalize the GIN support
  mcclResult_t (*finalize)(void* ctx);
} mcclGin_v11_t;
#endif // end include guard
