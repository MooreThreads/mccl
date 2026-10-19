/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

// Implementation of the NVLink SHARP (NVLS) transport

#include "comm.h"
#include "graph.h"
#include "utils.h"
#include "proxy.h"
#include "enqueue.h"
#include "register.h"
#include "transport.h"
#include "register_inline.h"

#if MUSART_VERSION >= 40310

struct graphRegData {
  uintptr_t offset;
  size_t size;
};

struct localRegData {
  struct mcclReg reg;
  intptr_t offset;
  int handleTypes;
};

mcclResult_t mtlsCanConnect(int* ret, struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo* info1, struct mcclPeerInfo* info2) {
  // This transport cannot be used for p2p
  *ret = 0;
  return mcclSuccess;
}

mcclResult_t mtlsSendFree(struct mcclConnector* send) {
  return mcclSuccess;
}

mcclResult_t mtlsRecvFree(struct mcclConnector* recv) {
  return mcclSuccess;
}

struct mcclTransport mtlsTransport = {
  "MTLS",
  mtlsCanConnect,
  { NULL, NULL, mtlsSendFree, NULL, NULL, NULL, NULL, NULL },
  { NULL, NULL, mtlsRecvFree, NULL, NULL, NULL, NULL, NULL }
};

mcclResult_t mcclMtlsGroupCreate(struct mcclComm *comm, MUmulticastObjectProp *prop, int rank, unsigned int nranks, MUmemGenericAllocationHandle *mcHandle, char *shareableHandle) {
  MUmemAllocationHandleType type = mcclMuMemHandleType;
  size_t size = prop->size;

  // Create a Multicast group

  INFO(MCCL_MTLS, "MTLS Creating Multicast group nranks %d size %zu on rank %d", nranks, size, rank);
  MUCHECKNOPFN(muMulticastCreate(mcHandle, prop));

  if (type == MU_MEM_HANDLE_TYPE_FABRIC) {
    // Get a handle to pass to other ranks
    MUCHECK(muMemExportToShareableHandle(shareableHandle, *mcHandle, mcclMuMemHandleType, 0));
  }
  else {
    memcpy(shareableHandle, mcHandle, sizeof(MUmemGenericAllocationHandle));
  }

  INFO(MCCL_MTLS, "MTLS Created Multicast group %llx nranks %d size %zu on rank %d", *mcHandle, nranks, size, rank);

  return mcclSuccess;
}

mcclResult_t mcclMtlsGroupConnect(struct mcclComm *comm, char *shareableHandle, int rank, MUmemGenericAllocationHandle *mcHandle) {
  MUmemAllocationHandleType type = mcclMuMemHandleType;
  int fd = -1;
  mcclResult_t ret = mcclSuccess;
  INFO(MCCL_MTLS, "MTLS importing shareableHandle %p from rank %d", shareableHandle, rank);

  // Import and map the remote memory descriptor to the local GPU
  if (type == MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    // muMem UDS support
    TRACE(MCCL_MTLS, "MTLS rank %d Importing shareable handle %p from rank %d", comm->localRank, shareableHandle, rank);
    TRACE(MCCL_MTLS, "MTLS rank %d request conversion of handle 0x%lx from rank %d", comm->localRank, *(uint64_t*)shareableHandle, rank);
    MCCLCHECKGOTO(mcclProxyClientGetFdBlocking(comm, rank, shareableHandle, &fd), ret, fail);
    TRACE(MCCL_MTLS, "MTLS rank %d received converted fd %d from rank %d", comm->localRank, fd, rank);
    MUCHECKGOTO(muMemImportFromShareableHandle(mcHandle, (void *)(uintptr_t)fd, type), ret, fail);
    SYSCHECK(close(fd), "close");
  } else {
    if (type == MU_MEM_HANDLE_TYPE_FABRIC) {
      MUCHECKGOTO(muMemImportFromShareableHandle(mcHandle, (void *)shareableHandle, type), ret, fail);
    } else {
      memcpy(mcHandle, shareableHandle, sizeof(MUmemGenericAllocationHandle));
    }
  }
exit:
  return ret;
fail:
  if (fd != -1) close(fd);
  goto exit;
}

mcclResult_t mtlsGroupUnbind(struct mcclComm *comm, size_t size, MUmemGenericAllocationHandle* mcHandle) {
  int dev = comm->musaDev;
  INFO(MCCL_MTLS, "MTLS Unbind MC handle %llx size %zu dev %d", *mcHandle, size, dev);

  // Unbind physical memory from group for the given device
  if (size) MUCHECKNOPFN(muMulticastUnbind(*mcHandle, dev, 0/*mcOffset*/, size));

  return mcclSuccess;
}

mcclResult_t mcclMtlsDeregBuffer(struct mcclComm* comm, MUmemGenericAllocationHandle *mcHandler, MUdeviceptr ptr, int dev, size_t ucsize, size_t mcsize) {
  // unbind can trigger RM error if buffer is freed already by users
  // however, it is safe to ignore the error, and unbind will succeed anyway
  MUCALL(muMulticastUnbind(*mcHandler, dev, 0/*mcOffset*/, ucsize));
  MUCHECK(muMemUnmap(ptr, mcsize));
  MUCHECK(muMemAddressFree(ptr, mcsize));
  MUCHECK(muMemRelease(*mcHandler));
  INFO(MCCL_MTLS, "rank %d - MTLS deregistered buffer %p on device %d ucsize %ld mcsize %ld", comm->rank, (void*)ptr, dev, ucsize, mcsize);
  return mcclSuccess;
}

mcclResult_t mtlsGroupUnmapMem(struct mcclComm *comm, size_t ucsize, void* ucptr, MUmemGenericAllocationHandle* ucHandle, size_t mcsize, void* mcptr, MUmemGenericAllocationHandle* mcHandle) {
  INFO(MCCL_MTLS, "MTLS Unmap mem UC handle 0x%llx(%p) ucsize %zu MC handle 0x%llx(%p) mcsize %zd", *ucHandle, ucptr, ucsize, *mcHandle, mcptr, mcsize);

  // Release the UC memory and mapping
  if (ucptr) {
    MUCHECK(muMemUnmap((MUdeviceptr)ucptr, ucsize));
    MUCHECK(muMemAddressFree((MUdeviceptr)ucptr, ucsize));
    MUCHECK(muMemRelease(*ucHandle));
  }

  // Release the MC memory and mapping
  if (mcptr) {
    MUCHECK(muMemUnmap((MUdeviceptr)mcptr, mcsize));
    MUCHECK(muMemAddressFree((MUdeviceptr)mcptr, mcsize));
    MUCHECK(muMemRelease(*mcHandle));
  }

  return mcclSuccess;
}

#include "bootstrap.h"
#include "channel.h"

#define MTLS_MEM_ALIGN_SIZE (1 << 21)
#define MTLS_NCHANNELS_SM90 16
#define MTLS_NCHANNELS_SM100 32
#define MTLS_NCHANNELS_SM100_MTL 24

MCCL_PARAM(MtlsEnable, "MTLS_ENABLE", 2);
MCCL_PARAM(MtlsChunkSize, "MTLS_CHUNKSIZE", 128*1024);

mcclResult_t mcclMtlsInit(struct mcclComm* comm) {
  comm->mtlsSupport = 0;
  comm->mtlsChannels = 0;

  int gpuCount;
  MCCLCHECK(mcclTopoGetGpuCount(comm->topo, &gpuCount));
  if (!mcclParamMtlsEnable() || gpuCount < 2) return mcclSuccess;

  MUdevice dev;
  int driverVersion;

  if (MUPFN(muDeviceGet) == NULL) return mcclSuccess;
  MUCHECK(muCtxGetDevice(&dev));
  MUSACHECK(musaDriverGetVersion(&driverVersion));
  if (mcclParamMtlsEnable() == 2) {
    // MTLS Multicast support requires MUSA12.1 UMD + KMD
    if (MUPFN(muMulticastCreate) != NULL /*&& driverVersion >= 40310 */) {
      MUCHECK(muDeviceGetAttribute(&comm->mtlsSupport, MU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev));
    }
  } else {
    comm->mtlsSupport = 1;
  }

  if (comm->mtlsSupport) {
    int channels;
    if (comm->compCap >= 71) {
      // Use a reduced number of channels for single node/MNMTL domain on Blackwell.
      // comm->nNodes is not yet initialized at this point so we need to use other data.
      bool multiNode;
      if (comm->MNMTL) {
        multiNode = (comm->clique.size < comm->nRanks);
      } else {
        int i;
        for (i = 1; i < comm->nRanks; i++) {
          if (comm->peerInfo[i].hostHash != comm->peerInfo[0].hostHash)
            break;
        }
        multiNode = (i < comm->nRanks);
      }
      channels = (multiNode ? MTLS_NCHANNELS_SM100 : MTLS_NCHANNELS_SM100_MTL);
    } else {
      channels = MTLS_NCHANNELS_SM90;
    }
    if (comm->config.mtlsCTAs != MCCL_CONFIG_UNDEF_INT) channels = comm->config.mtlsCTAs;
    comm->mtlsChannels = std::max(comm->config.minCTAs, std::min(comm->config.maxCTAs, channels));
  }
  INFO(MCCL_INIT, "MTLS multicast support is %savailable on dev %d (MTLS_NCHANNELS %d)",
       comm->mtlsSupport ? "" : "not ", dev, comm->mtlsChannels);
  return mcclSuccess;
}

mcclResult_t mcclMtlsTreeConnect(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  if (comm && comm->mtlsSupport && comm->nNodes > 1) {
    for (int c = 0; c < comm->mtlsChannels; c++) {
      struct mcclChannel* channel = comm->channels + c;
      MCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, MCCL_MAX_MTLS_TREE_ARITY, channel->mtls.treeDown, 1, &channel->mtls.treeUp, 0), ret, fail);
      MCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, &channel->mtls.treeUp, MCCL_MAX_MTLS_TREE_ARITY, channel->mtls.treeDown, 0), ret, fail);
    }
    MCCLCHECKGOTO(mcclTransportP2pSetup(comm, &comm->graphs[MCCL_ALGO_MTLS], 0), ret, fail);
    INFO(MCCL_INIT, "Connected MTLS tree");
  }
exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mtlsAllocateMem(struct mcclComm* comm, const MUmemAccessDesc* desc, size_t size, MUmemGenericAllocationHandle* ucHandle, MUmemGenericAllocationHandle* mcHandle, void** ucptr, void** mcptr, size_t* ucsizePtr, size_t* mcsizePtr) {
  char shareableHandle[MTLS_HANDLE_SIZE];
  MUmulticastObjectProp mcprop;
  MUmemAllocationProp ucprop;
  mcclResult_t ret = mcclSuccess;
  size_t mcsize;
  size_t ucsize;
  size_t ucgran, mcgran;
  int allocMcHandle = 0;

  mcsize = ucsize = size;
  *ucptr = *mcptr = NULL;
  memset(shareableHandle, '\0', sizeof(shareableHandle));
  memset(&mcprop, 0, sizeof(MUmulticastObjectProp));
  mcprop.numDevices = comm->localRanks;
  mcprop.handleTypes = mcclMuMemHandleType;
  mcprop.flags = 0;
  mcprop.size = size;
  MUCHECKGOTONOPFN(muMulticastGetGranularity(&mcgran, &mcprop, MU_MULTICAST_GRANULARITY_RECOMMENDED), ret, fail);
  ALIGN_SIZE(mcsize, mcgran);
  mcprop.size = mcsize;

  if (comm->localRank == 0) {
    MCCLCHECKGOTO(mcclMtlsGroupCreate(comm, &mcprop, comm->localRank, comm->localRanks, mcHandle, shareableHandle), ret, fail);
    allocMcHandle = 1;
    MCCLCHECKGOTO(bootstrapIntraNodeBroadcast(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, 0, shareableHandle, MTLS_HANDLE_SIZE), ret, fail);
  } else {
    MCCLCHECKGOTO(bootstrapIntraNodeBroadcast(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, 0, shareableHandle, MTLS_HANDLE_SIZE), ret, fail);
    MCCLCHECKGOTO(mcclMtlsGroupConnect(comm, shareableHandle, comm->localRankToRank[0], mcHandle), ret, fail);
    allocMcHandle = 1;
  }

  MUCHECKGOTONOPFN(muMulticastAddDevice(*mcHandle, comm->musaDev), ret, fail);

  memset(&ucprop, 0, sizeof(MUmemAllocationProp));
  ucprop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
  ucprop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  ucprop.location.id = comm->musaDev;
  ucprop.requestedHandleTypes = mcclMuMemHandleType;
  MUCHECKGOTO(muMemGetAllocationGranularity(&ucgran, &ucprop, MU_MEM_ALLOC_GRANULARITY_RECOMMENDED), ret, fail);
  ALIGN_SIZE(ucsize, ucgran);
  // Map a VA for UC memory with MC alignment and size
  MUCHECKGOTO(muMemAddressReserve((MUdeviceptr*)ucptr, ucsize, ucgran, 0U, 0), ret, fail);

  // Alloc local physical mem for this MTLS group
  MUCHECKGOTO(muMemCreate(ucHandle, ucsize, &ucprop, 0), ret, fail1);
  MUCHECKGOTO(muMemMap((MUdeviceptr)*ucptr, ucsize, 0, *ucHandle, 0), ret, fail2);
  MUCHECKGOTO(muMemSetAccess((MUdeviceptr)*ucptr, ucsize, desc, 1), ret, fail3);
  MUSACHECKGOTO(musaMemset(*ucptr, 0, ucsize), ret, fail3);

  // intra-node barrier to mitigate the possible hang in muMulticastBindMem during abort
  MCCLCHECKGOTO(bootstrapIntraNodeBarrier(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, comm->localRankToRank[0]), ret, fail3);
  // Bind physical memory to the Multicast group
  // NB: It will block until all ranks have been added to the Group
  // This is where we normally see issues if the system MTLS/Multicast support is broken
  {
    MUresult err = MUPFN(muMulticastBindMem(*mcHandle, 0/*mcOffset*/, *ucHandle, 0/*memOffset*/, ucsize, 0/*flags*/));
    if (err != MUSA_SUCCESS) {
      const char *errStr;						\
      (void) pfn_muGetErrorString(err, &errStr);			\
      if (mcclParamMtlsEnable() == 1) {
        // Fail the job as MTLS support is not available
        WARN("Failed to bind MTLink SHARP (MTLS) Multicast memory of size %ld : MUSA error %d '%s'.\nThis is usually caused by a system or configuration error in the Fabric Manager or MTSwitches.\nDo not force-enable MTLS (MCCL_MTLS_ENABLE=1) if you wish to avoid this error in the future.", ucsize, err, errStr );
        ret = mcclUnhandledMusaError;
      } else {
        // Continue without MTLS support (returns mcclSuccess)
        INFO(MCCL_INIT|MCCL_MTLS, "Failed to bind MTLink SHARP (MTLS) Multicast memory of size %ld : MUSA error %d '%s'. Proceeding without MTLS support.", ucsize, err, errStr);
      }
      comm->mtlsSupport = comm->mtlsChannels = 0;
      goto fail3;
   }
  }

  // Map mc virtual address
  MUCHECKGOTO(muMemAddressReserve((MUdeviceptr*)mcptr, mcsize, mcgran, 0U, 0), ret, fail);
  MUCHECKGOTO(muMemMap((MUdeviceptr)*mcptr, mcsize, 0, *mcHandle, 0), ret, fail);
  MUCHECKGOTO(muMemSetAccess((MUdeviceptr)*mcptr, mcsize, desc, 1), ret, fail);
  *ucsizePtr = ucsize;
  *mcsizePtr = mcsize;
  INFO(MCCL_MTLS, "MTLS rank %d (dev %d) alloc done, ucptr %p ucgran %ld mcptr %p mcgran %ld ucsize %ld mcsize %ld (inputsize %ld)", comm->rank, comm->musaDev, *ucptr, ucgran, *mcptr, mcgran, ucsize, mcsize, size);

exit:
  return ret;
fail3:
  MUCHECK(muMemUnmap((MUdeviceptr)*ucptr, ucsize));
fail2:
  MUCHECK(muMemRelease(*ucHandle));
fail1:
  MUCHECK(muMemAddressFree((MUdeviceptr)*ucptr, ucsize));
fail:
  if (allocMcHandle && *mcptr == NULL && *ucptr == NULL) MUCHECK(muMemRelease(*mcHandle));
  goto exit;
}

mcclResult_t mcclMtlsBufferSetup(struct mcclComm* comm) {
  int nHeads = -1;
  int headRank = -1;
  mcclResult_t res = mcclSuccess;
  int mtlsStepSize = -1;
  size_t buffSize = 0;
  size_t mtlsPerRankSize = 0;
  size_t mtlsTotalSize = 0;
  struct mcclMtlsSharedRes* resources = NULL;
  int nChannels = -1;
  musaStream_t deviceStream, hostStream;

  if (comm->mtlsSupport == 0 || comm->mtlsResources->inited) return mcclSuccess;
  // initialize after checking comm->mtlsSupport
  nHeads = comm->channels[0].mtls.nHeads;
  headRank = comm->channels[0].mtls.headRank;
  resources = comm->mtlsResources;
  nChannels = comm->mtlsChannels;
  mtlsStepSize = comm->mtlsChunkSize;
  buffSize = mtlsStepSize * MCCL_STEPS;
  mtlsPerRankSize = nChannels * 2 * buffSize;
  mtlsTotalSize = mtlsPerRankSize * nHeads;

  INFO(MCCL_INIT | MCCL_MTLS, "MTLS comm %p headRank %d nHeads %d mtlsRanks %d buffSize %zu mtlsPerRankSize %zu mtlsTotalSize %zu",
       comm, headRank, nHeads, comm->localRanks, buffSize, mtlsPerRankSize, mtlsTotalSize);

  MCCLCHECKGOTO(mtlsAllocateMem(comm, &resources->accessDesc, mtlsTotalSize, &resources->ucBuffHandle, &resources->mcBuffHandle, (void**)&resources->ucBuff, (void**)&resources->mcBuff, &resources->buffUCSize, &resources->buffMCSize), res, fail);

  MCCLCHECKGOTO(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->hostStream, /*concurrent=*/false, &hostStream), res, fail);
  MCCLCHECKGOTO(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream), res, fail);
  for (int h = 0; h < nHeads; h++) {
    int mtlsPeer = comm->nRanks + 1 + h;
    for (int c = 0; c < nChannels; c++) {
      struct mcclChannel* channel = comm->channels + c;
      struct mcclChannelPeer* peer = channel->peers[mtlsPeer];

      // Reduce UC -> MC
      peer->send[1].conn.buffs[MCCL_PROTO_SIMPLE] = resources->ucBuff + (h * 2 * nChannels + c) * buffSize;
      peer->recv[0].conn.buffs[MCCL_PROTO_SIMPLE] = resources->mcBuff + (h * 2 * nChannels + c) * buffSize;

      // Broadcast MC -> UC
      peer->recv[1].conn.buffs[MCCL_PROTO_SIMPLE] = resources->ucBuff + ((h * 2 + 1) * nChannels + c) * buffSize;
      peer->send[0].conn.buffs[MCCL_PROTO_SIMPLE] = resources->mcBuff + ((h * 2 + 1) * nChannels + c) * buffSize;

      MUSACHECKGOTO(musaMemcpyAsync(&comm->channels[c].devPeersHostPtr[mtlsPeer]->send[0], &peer->send[0].conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice, hostStream), res, fail);
      MUSACHECKGOTO(musaMemcpyAsync(&comm->channels[c].devPeersHostPtr[mtlsPeer]->recv[0], &peer->recv[0].conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice, hostStream), res, fail);
      MUSACHECKGOTO(musaMemcpyAsync(&comm->channels[c].devPeersHostPtr[mtlsPeer]->send[1], &peer->send[1].conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice, hostStream), res, fail);
      MUSACHECKGOTO(musaMemcpyAsync(&comm->channels[c].devPeersHostPtr[mtlsPeer]->recv[1], &peer->recv[1].conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice, hostStream), res, fail);
    }
  }

  MCCLCHECKGOTO(mcclStreamWaitStream(deviceStream, hostStream, comm->sharedRes->scratchEvent), res, fail);
  MCCLCHECKGOTO(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false), res, fail);
  MCCLCHECKGOTO(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->hostStream, /*concurrent=*/false), res, fail);
  // For now, the barrier is a must that guarantees all buffers are mc-mapped before accessing peer's buffer
  MCCLCHECKGOTO(bootstrapIntraNodeBarrier(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, comm->localRankToRank[0]), res, fail);
  comm->mtlsResources->inited = true;

exit:
  return res;
fail:
  comm->mtlsResources->inited = false;
  goto exit;
}

mcclResult_t mcclMtlsSetup(struct mcclComm* comm, struct mcclComm* parent) {
  mcclResult_t res = mcclSuccess;
  size_t typeSize;
  char shmPath[sizeof("/dev/shm/mccl-XXXXXX")];
  uintptr_t *mtlsShmem = NULL;
  bool mtlsShare = parent && parent->mtlsSupport && parent->shareResources && parent->localRanks == comm->localRanks;

  if (comm->mtlsSupport == 0 || comm->mtlsChannels == 0) return mcclSuccess;

  comm->mtlsChunkSize = mcclParamMtlsChunkSize();
  if (mtlsShare) {
    /* reuse MTLS resources */
    comm->mtlsChannels = std::min(comm->mtlsChannels, parent->mtlsResources->nChannels);
    for (int c = 0; c < comm->mtlsChannels; c++) {
      MCCLCHECKGOTO(initMtlsChannel(comm, c, parent, true), res, fail);
    }

    comm->mtlsResources = parent->mtlsResources;
    mcclAtomicRefCountIncrement(&parent->mtlsResources->refCount);
  } else {
    struct mcclMtlsSharedRes* resources = NULL;
    int nHeads = comm->channels[0].mtls.nHeads;
    int nChannels = comm->mtlsChannels;
    size_t memSize = 64;
    size_t creditSize = nChannels * 2 * memSize * nHeads;
    int mtlsStepSize = comm->mtlsChunkSize;
    musaStream_t hostStream, deviceStream;

    MCCLCHECKGOTO(mcclCalloc(&comm->mtlsResources, 1), res, fail);
    comm->mtlsResources->inited = false;
    comm->mtlsResources->refCount = 1;
    comm->mtlsResources->nChannels = comm->mtlsChannels;
    comm->mtlsResources->nHeads = nHeads;
    resources = comm->mtlsResources;

    if (parent && parent->mtlsSupport && parent->shareResources) {
      /* ranks on other nodes might share the MTLS resources, we need to cap mtlsChannels
       * to make sure mtlsChannels match for each rank. */
      comm->mtlsChannels = std::min(comm->mtlsChannels, parent->mtlsResources->nChannels);
    }
    comm->mtlsResources->nChannels = comm->mtlsChannels;

    for (int c = 0; c < nChannels; c++) {
      MCCLCHECKGOTO(initMtlsChannel(comm, c, NULL, false), res, fail);
    }

    memset(&resources->accessDesc, 0, sizeof(resources->accessDesc));
    resources->accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    resources->accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    resources->accessDesc.location.id = comm->musaDev;
    resources->dev = comm->musaDev;

    MCCLCHECKGOTO(mtlsAllocateMem(comm, &resources->accessDesc, creditSize, &resources->ucCreditHandle, &resources->mcCreditHandle, (void**)&resources->ucCredit, (void**)&resources->mcCredit, &resources->creditUCSize, &resources->creditMCSize), res, fail);

    // Set up head and tail only for now
    MCCLCHECKGOTO(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->hostStream, /*concurrent=*/false, &hostStream), res, fail);
    MCCLCHECKGOTO(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream), res, fail);
    for (int h = 0; h < nHeads; h++) {
      int mtlsPeer = comm->nRanks + 1 + h;
      for (int c = 0; c < nChannels; c++) {
        struct mcclChannel* channel = comm->channels + c;
        char* mem = NULL;
        struct mcclChannelPeer* peer = channel->peers[mtlsPeer];

        // Reduce UC -> MC
        mem = resources->ucCredit + (h * 2 * nChannels + c) * memSize;
        peer->send[1].transportComm = &mtlsTransport.send;
        peer->send[1].conn.buffs[MCCL_PROTO_SIMPLE] = NULL;
        peer->send[1].conn.head = (uint64_t*)mem;
        peer->send[1].conn.tail = (uint64_t*)(mem + memSize / 2);
        peer->send[1].conn.stepSize = mtlsStepSize;
        mem = resources->mcCredit + (h * 2 * nChannels + c) * memSize;
        peer->recv[0].transportComm = &mtlsTransport.recv;
        peer->recv[0].conn.buffs[MCCL_PROTO_SIMPLE] = NULL;
        peer->recv[0].conn.head = (uint64_t*)mem;
        peer->recv[0].conn.tail = (uint64_t*)(mem + memSize / 2);
        peer->recv[0].conn.stepSize = mtlsStepSize;
        peer->recv[0].conn.flags |= MCCL_MTLS_MIN_POLL;

        // Broadcast MC -> UC
        mem = resources->ucCredit + ((h * 2 + 1) * nChannels + c) * memSize;
        peer->recv[1].transportComm = &mtlsTransport.recv;
        peer->recv[1].conn.buffs[MCCL_PROTO_SIMPLE] = NULL;
        peer->recv[1].conn.head = (uint64_t*)mem;
        peer->recv[1].conn.tail = (uint64_t*)(mem + memSize / 2);
        peer->recv[1].conn.stepSize = mtlsStepSize;
        mem = resources->mcCredit + ((h * 2 + 1) * nChannels + c) * memSize;
        peer->send[0].transportComm = &mtlsTransport.send;
        peer->send[0].conn.buffs[MCCL_PROTO_SIMPLE] = NULL;
        peer->send[0].conn.head = (uint64_t*)mem;
        peer->send[0].conn.tail = (uint64_t*)(mem + memSize / 2);
        peer->send[0].conn.stepSize = mtlsStepSize;
        peer->send[0].conn.flags |= MCCL_MTLS_MIN_POLL;

        MUSACHECKGOTO(musaMemcpyAsync(&comm->channels[c].devPeersHostPtr[mtlsPeer]->send[0], &peer->send[0].conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice, hostStream), res, fail);
        MUSACHECKGOTO(musaMemcpyAsync(&comm->channels[c].devPeersHostPtr[mtlsPeer]->recv[0], &peer->recv[0].conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice, hostStream), res, fail);
        MUSACHECKGOTO(musaMemcpyAsync(&comm->channels[c].devPeersHostPtr[mtlsPeer]->send[1], &peer->send[1].conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice, hostStream), res, fail);
        MUSACHECKGOTO(musaMemcpyAsync(&comm->channels[c].devPeersHostPtr[mtlsPeer]->recv[1], &peer->recv[1].conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice, hostStream), res, fail);
      }
    }
    MCCLCHECKGOTO(mcclStreamWaitStream(deviceStream, hostStream, comm->sharedRes->scratchEvent), res, fail);
    MCCLCHECKGOTO(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->hostStream, /*concurrent=*/false), res, fail);
    MCCLCHECKGOTO(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false), res, fail);
  }

  // MNMTL does not support MTLS buffer registration
  if (!comm->MNMTL && comm->mtlsResources->mtlsShmemHandle == NULL) {
    /* create shared memory for fast MTLS buffer registration */
    typeSize = DIVUP(sizeof(struct localRegData) << 1, CACHE_LINE_SIZE) * CACHE_LINE_SIZE;

    if (comm->localRank == 0) {
      shmPath[0] = '\0';
      MCCLCHECKGOTO(mcclShmOpen(shmPath, sizeof(shmPath), (CACHE_LINE_SIZE * comm->localRanks + typeSize * comm->localRanks) * 2, (void**)&mtlsShmem, NULL, comm->localRanks - 1, &comm->mtlsResources->mtlsShmemHandle), res, fail);
      MCCLCHECKGOTO(bootstrapIntraNodeBroadcast(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, 0, shmPath, sizeof(shmPath)), res, fail);
    } else {
      MCCLCHECKGOTO(bootstrapIntraNodeBroadcast(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, 0, shmPath, sizeof(shmPath)), res, fail);
      MCCLCHECKGOTO(mcclShmOpen(shmPath, sizeof(shmPath), (CACHE_LINE_SIZE * comm->localRanks + typeSize * comm->localRanks) * 2, (void**)&mtlsShmem, NULL, -1, &comm->mtlsResources->mtlsShmemHandle), res, fail);
    }
    /* need 2 pools and a shared counter for shmem-based collectives */
    comm->mtlsResources->mtlsShmem.cnt[0] = (size_t*)mtlsShmem;
    comm->mtlsResources->mtlsShmem.ptr[0] = (void*)((char*)comm->mtlsResources->mtlsShmem.cnt[0] + CACHE_LINE_SIZE * comm->localRanks);
    comm->mtlsResources->mtlsShmem.cnt[1] = (size_t*)((char*)comm->mtlsResources->mtlsShmem.ptr[0] + typeSize * comm->localRanks);
    comm->mtlsResources->mtlsShmem.ptr[1] = (void*)((char*)comm->mtlsResources->mtlsShmem.cnt[1] + CACHE_LINE_SIZE * comm->localRanks);
    comm->mtlsResources->mtlsShmem.round = 0;
    comm->mtlsResources->mtlsShmem.maxTypeSize = typeSize;
  }

exit:
  return res;
fail:
  comm->mtlsSupport = 0;
  goto exit;
}

mcclResult_t mcclMtlsFree(struct mcclComm* comm) {
  struct mcclMtlsSharedRes* resources = (struct mcclMtlsSharedRes*)comm->mtlsResources;
  if (resources == NULL) return mcclSuccess;

  if (mcclAtomicRefCountDecrement(&resources->refCount) == 0) {
    if (!comm->MNMTL && resources->mtlsShmemHandle)
      MCCLCHECK(mcclShmClose(resources->mtlsShmemHandle));

    if (resources->ucCredit || resources->mcCredit) {
      MCCLCHECK(mtlsGroupUnbind(comm, resources->creditUCSize, &resources->mcCreditHandle));
      MCCLCHECK(mtlsGroupUnmapMem(comm, resources->creditUCSize, resources->ucCredit, &resources->ucCreditHandle, resources->creditMCSize, resources->mcCredit, &resources->mcCreditHandle));
    }

    if (comm->mtlsResources->inited) {
      MCCLCHECK(mtlsGroupUnbind(comm, resources->buffUCSize, &resources->mcBuffHandle));
      MCCLCHECK(mtlsGroupUnmapMem(comm, resources->buffUCSize, resources->ucBuff, &resources->ucBuffHandle, resources->buffMCSize, resources->mcBuff, &resources->mcBuffHandle));
    }
    free(resources);
    comm->mtlsResources = NULL;
  }
  return mcclSuccess;
}

mcclResult_t tryRegisterBuffer(struct mcclComm *comm, uintptr_t userBuff, size_t buffSize, MUdeviceptr *regAddr, int *regUsed) {
  mcclResult_t ret = mcclSuccess;
  struct mcclReg *regRecord = NULL;
  MUdeviceptr regPtr = 0;
  MUmulticastObjectProp mcprop;
  MUmemAllocationProp ucprop;
  char shareableHandle[MTLS_HANDLE_SIZE];
  MUmemGenericAllocationHandle mcHandle = 0;
  size_t minSize = SIZE_MAX;
  struct localRegData* regData = NULL;
  musaPointerAttributes attr;
  size_t ucgran, mcgran, ucsize = 0, mcsize = 0;
  bool bindComplete = false, mapComplete = false;

  MCCLCHECKGOTO(mcclCalloc(&regData, comm->localRanks), ret, fail);

  if (userBuff) {
    MCCLCHECKGOTO(mcclRegFind(comm, (void*)userBuff, buffSize, &regRecord), ret, fail);
    if (regRecord) {
      MUSACHECKGOTO(musaPointerGetAttributes(&attr, (void*)regRecord->begAddr), ret, fail);
      if (attr.type == musaMemoryTypeDevice) {
        size_t regSize = regRecord->endAddr - regRecord->begAddr;
        memset(&mcprop, 0, sizeof(MUmulticastObjectProp));
        mcprop.numDevices = comm->localRanks;
        mcprop.handleTypes = mcclMuMemHandleType;
        mcprop.flags = 0;
        mcprop.size = regSize;
        MUCHECKGOTONOPFN(muMulticastGetGranularity(&mcgran, &mcprop, MU_MULTICAST_GRANULARITY_RECOMMENDED), ret, fail);

        memset(&ucprop, 0, sizeof(MUmemAllocationProp));
        ucprop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
        ucprop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
        ucprop.location.id = comm->musaDev;
        ucprop.requestedHandleTypes = mcclMuMemHandleType;
        MUCHECKGOTO(muMemGetAllocationGranularity(&ucgran, &ucprop, MU_MEM_ALLOC_GRANULARITY_RECOMMENDED), ret, fail);

        if (regRecord->begAddr % ucgran == 0) {
          if (regSize % ucgran != 0) {
            regRecord->regUCSize = ALIGN_SIZE(regSize, ucgran);
          } else {
            regRecord->regUCSize = regSize;
          }
          regRecord->state |= MTLS_REG_POSSIBLE;
          memcpy(&regData[comm->localRank].reg, regRecord, sizeof(struct mcclReg));
          regData[comm->localRank].offset = userBuff - regRecord->begAddr;
        }
      }

      if ((regRecord->state & MTLS_REG_POSSIBLE) == 0) {
        regRecord->state |= MTLS_REG_NO_SUPPORT;
      }
    }
  }

  MCCLCHECKGOTO(mcclShmemAllgather(comm, &comm->mtlsResources->mtlsShmem, regData + comm->localRank, regData, sizeof(struct localRegData)), ret, fail);

  for (int i = 0; i < comm->localRanks; ++i) {
    if ((regData[i].reg.state & MTLS_REG_POSSIBLE) == 0) {
      goto fail;
    }
    // We need to check whether the offsets are the same among ranks.
    if (i > 0 && regData[i].offset != regData[i - 1].offset) {
      goto fail;
    }
    /* get minimal reg size of mtls buffers */
    if (minSize > regData[i].reg.regUCSize)
      minSize = regData[i].reg.regUCSize;
  }

  /* start registration */
  mcsize = ucsize = minSize;
  mcprop.size = minSize;
  MUCHECKGOTONOPFN(muMulticastGetGranularity(&mcgran, &mcprop, MU_MULTICAST_GRANULARITY_RECOMMENDED), ret, fail);
  ALIGN_SIZE(mcsize, mcgran);
  mcprop.size = mcsize;

  if (comm->localRank == 0) {
    MCCLCHECKGOTO(mcclMtlsGroupCreate(comm, &mcprop, comm->localRank, comm->localRanks, &mcHandle, shareableHandle), ret, fail);
    MCCLCHECKGOTO(bootstrapIntraNodeBroadcast(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, 0, shareableHandle, MTLS_HANDLE_SIZE), ret, fail);
  } else {
    MCCLCHECKGOTO(bootstrapIntraNodeBroadcast(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, 0, shareableHandle, MTLS_HANDLE_SIZE), ret, fail);
    MCCLCHECKGOTO(mcclMtlsGroupConnect(comm, shareableHandle, comm->localRankToRank[0], &mcHandle), ret, fail);
  }

  MUCHECKGOTONOPFN(muMulticastAddDevice(mcHandle, comm->mtlsResources->dev), ret, fail);
  // intra-node barrier to mitigate the possible hang in muMulticastBindAddr during abort
  // It also ensures that if muMulticastBindAddr fails, the cleanup code won't race with the UDS proxy
  MCCLCHECKGOTO(bootstrapIntraNodeBarrier(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, comm->localRankToRank[0]), ret, fail);
  // Coverity complains that regRecord could be NULL.  That won't in practice be the case because we've already checked
  // (regData[i].reg.state & MTLS_REG_POSSIBLE) of all local ranks, which would catch it and bail out.
  // coverity[var_deref_op]
  MUresult err;
  err = MUPFN(muMulticastBindAddr(mcHandle, 0, (MUdeviceptr)regRecord->begAddr, ucsize, 0));
  if (err != MUSA_SUCCESS) {
    // Don't print an error in case of buffers that are incompatible with MC.
    if (err != MUSA_ERROR_INVALID_VALUE) {
      const char *errStr;
      MUCALL(muGetErrorString(err, &errStr));
      INFO(MCCL_REG, "Failed to multicast-bind user buffer: MUSA error %d '%s'", err, errStr);
    }
    goto fail;
  }
  bindComplete = true;

  // Create a VA for the MTLS
  MUCHECKGOTO(muMemAddressReserve(&regPtr, mcsize, mcgran, 0U, 0), ret, fail);
  // Map the VA locally
  MUCHECKGOTO(muMemMap(regPtr, mcsize, 0, mcHandle, 0), ret, fail);
  mapComplete = true;
  MUCHECKGOTO(muMemSetAccess(regPtr, mcsize, &comm->mtlsResources->accessDesc, 1), ret, fail);

  /* get all buffer addresses */
  regRecord->caddrs[comm->localRank] = regRecord->begAddr;
  MCCLCHECKGOTO(mcclShmemAllgather(comm, &comm->mtlsResources->mtlsShmem, regRecord->caddrs + comm->localRank, regRecord->caddrs, sizeof(uintptr_t)), ret, fail);

  regRecord->regAddr = regPtr;
  regRecord->regUCSize = ucsize;
  regRecord->regMCSize = mcsize;
  regRecord->dev = comm->mtlsResources->dev;
  regRecord->mcHandle = mcHandle;
  regRecord->state |= MTLS_REG_COMPLETE;

  *regAddr = (uintptr_t)regPtr + regData[comm->localRank].offset;
  *regUsed = 1;
exit:
  free(regData);
  return ret;
fail:
  if (regPtr) {
    if (mapComplete) MUCALL(muMemUnmap(regPtr, mcsize));
    MUCALL(muMemAddressFree(regPtr, mcsize));
  }
  if (mcHandle) {
    if (bindComplete) MUCALL(muMulticastUnbind(mcHandle, comm->mtlsResources->dev, 0/*mcOffset*/, ucsize));
    MUCALL(muMemRelease(mcHandle));
  }
  *regUsed = 0;
  goto exit;
}

static mcclResult_t mtlsRegisterBuffer(struct mcclComm *comm, const void *sendbuff, void *recvbuff, size_t sendbuffSize, size_t recvbuffSize, struct mcclReg *sendRegRecord, struct mcclReg *recvRegRecord, int *outRegBufUsed, void **outRegBufSend, void **outRegBufRecv) {
  mcclResult_t ret = mcclSuccess;
  int regBufUsed = 0;
  struct localRegData *regData = NULL;
  bool sendNeedReg = false, recvNeedReg = false;
  MUdeviceptr regSendPtr = 0;
  MUdeviceptr regRecvPtr = 0;

  MCCLCHECKGOTO(mcclCalloc(&regData, comm->localRanks * 2), ret, fail);

  if (sendRegRecord) {
    memcpy(&regData[comm->localRank * 2].reg, sendRegRecord, sizeof(struct mcclReg));
    regData[comm->localRank * 2].offset = (uintptr_t)sendbuff - sendRegRecord->begAddr;
  }
  if (sendbuff) {
    MUCHECKGOTO(muPointerGetAttribute((void*)&regData[comm->localRank * 2].handleTypes,
                                      MU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES, (MUdeviceptr)sendbuff), ret, fail);
  }

  if (recvRegRecord) {
    memcpy(&regData[comm->localRank * 2 + 1].reg, recvRegRecord, sizeof(struct mcclReg));
    regData[comm->localRank * 2 + 1].offset = (uintptr_t)recvbuff - recvRegRecord->begAddr;
  }
  if (recvbuff) {
    MUCHECKGOTO(muPointerGetAttribute((void*)&regData[comm->localRank * 2 + 1].handleTypes,
                                      MU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES, (MUdeviceptr)recvbuff), ret, fail);
  }

  MCCLCHECKGOTO(mcclShmemAllgather(comm, &comm->mtlsResources->mtlsShmem, regData + comm->localRank * 2, regData, sizeof(struct localRegData) * 2), ret, fail);

  /* first check whether all local ranks find their registered buffer */
  for (int i = 0; i < comm->localRanks; ++i) {
    if ((regData[i * 2].reg.state & MTLS_REG_COMPLETE) == 0 || regData[comm->localRank * 2].reg.caddrs[i] != regData[i * 2].reg.begAddr) {
      sendNeedReg = true;
    }

    if ((regData[i * 2 + 1].reg.state & MTLS_REG_COMPLETE) == 0 || regData[comm->localRank * 2 + 1].reg.caddrs[i] != regData[i * 2 + 1].reg.begAddr) {
      recvNeedReg = true;
    }

    if ((regData[i * 2].reg.state & MTLS_REG_NO_SUPPORT) || (regData[i * 2 + 1].reg.state & MTLS_REG_NO_SUPPORT)) {
      goto fail;
    }

    if ((sendbuff && (regData[i * 2].handleTypes & mcclMuMemHandleType) == 0) ||
        (recvbuff && (regData[i * 2 + 1].handleTypes & mcclMuMemHandleType) == 0)) {
      goto fail;
    }
  }

  if (sendNeedReg == false) {
    for (int i = 0; i < comm->localRanks - 1; ++i) {
      if (regData[i * 2].offset != regData[(i + 1) * 2].offset) {
        /* offset are different, we cannot apply user buffer registration */
        goto fail;
      }
    }

    /* reuse previous registered buffer if possible */
    if (!sendNeedReg)
      regSendPtr = (MUdeviceptr)((uintptr_t)sendRegRecord->regAddr + regData[comm->localRank * 2].offset);
  }

  if (recvNeedReg == false) {
    for (int i = 0; i < comm->localRanks - 1; ++i) {
      if (regData[i * 2 + 1].offset != regData[(i + 1) * 2 + 1].offset) {
        goto fail;
      }
    }

    if (!recvNeedReg)
      regRecvPtr = (MUdeviceptr)((uintptr_t)recvRegRecord->regAddr + regData[comm->localRank * 2 + 1].offset);
  }

  if ((!sendNeedReg || sendbuff == NULL) && (!recvNeedReg || recvbuff == NULL)) {
    regBufUsed = 1;
    INFO(MCCL_REG, "rank %d reuse registered MTLS sendbuff %p, recvbuff %p, sendbuff size %ld, recvbuff size %ld, reg sendbuff %p, reg recvbuff %p", comm->rank, sendbuff, recvbuff, sendbuffSize, recvbuffSize, (void*)regSendPtr, (void*)regRecvPtr);
    goto exit;
  }

  /* Start Registration. Not found registered buffers, then check whether both send and recv buffer locate
   * in register request cache. */
  if (sendNeedReg && sendbuff && sendbuffSize > 0) {
    tryRegisterBuffer(comm, (uintptr_t)sendbuff, sendbuffSize, &regSendPtr, &regBufUsed);
    if (regBufUsed == 0) goto fail;
  }

  if (recvNeedReg && recvbuff && recvbuffSize > 0) {
    tryRegisterBuffer(comm, (uintptr_t)recvbuff, recvbuffSize, &regRecvPtr, &regBufUsed);
    if (regBufUsed == 0) goto fail;
  }

  INFO(MCCL_REG, "rank %d successfully registered MTLS sendbuff %p, recvbuff %p, sendbuff size %ld, recvbuff size %ld, reg sendbuff %p, reg recvbuff %p", comm->rank, sendbuff, recvbuff, sendbuffSize, recvbuffSize, (void*)regSendPtr, (void*)regRecvPtr);

exit:
  *outRegBufSend = (void*)regSendPtr;
  *outRegBufRecv = (void*)regRecvPtr;
  *outRegBufUsed = regBufUsed;
  free(regData);
  return mcclSuccess;
fail:
  regBufUsed = 0;
  INFO(MCCL_REG, "rank %d failed to MTLS register sendbuff %p sendbuffSize %ld recvbuff %p recvbuffSize %ld", comm->rank, sendbuff, sendbuffSize, recvbuff, recvbuffSize);
  goto exit;
}

mcclResult_t mcclMtlsLocalRegisterBuffer(struct mcclComm *comm, const void *sendbuff, void *recvbuff, size_t sendbuffSize, size_t recvbuffSize, int *outRegBufUsed, void **outRegBufSend, void **outRegBufRecv) {
  struct mcclReg *sendRegRecord = NULL;
  struct mcclReg *recvRegRecord = NULL;
  bool sendIsValid = false;
  bool recvIsValid = false;
  void *baseSend = NULL;
  void *baseRecv = NULL;
  size_t baseSendSize = 0;
  size_t baseRecvSize = 0;

  *outRegBufUsed = 0;
  if (sendbuff) {
    MCCLCHECK(mcclRegFind(comm, sendbuff, sendbuffSize, &sendRegRecord));
    MCCLCHECK(mcclRegLocalIsValid(sendRegRecord, &sendIsValid));
    if (sendIsValid) {
      MUCHECK(muMemGetAddressRange((MUdeviceptr *)&baseSend, &baseSendSize, (MUdeviceptr)sendbuff));
      if ((uint64_t)baseSend + baseSendSize < (uint64_t)sendbuff + sendbuffSize) {
        // the virtual address is backed by multiple physical memory regions, just fall back to non-UB path
        goto exit;
      }
    }
  } else {
    sendIsValid = true;
  }

  if (recvbuff) {
    MCCLCHECK(mcclRegFind(comm, recvbuff, recvbuffSize, &recvRegRecord));
    MCCLCHECK(mcclRegLocalIsValid(recvRegRecord, &recvIsValid));
    if (recvIsValid) {
      MUCHECK(muMemGetAddressRange((MUdeviceptr *)&baseRecv, &baseRecvSize, (MUdeviceptr)recvbuff));
      if ((uint64_t)baseRecv + baseRecvSize < (uint64_t)recvbuff + recvbuffSize) {
        // the virtual address is backed by multiple physical memory regions, just fall back to non-UB path
        goto exit;
      }
    }
  } else {
    recvIsValid = true;
  }

  if (sendIsValid && recvIsValid)
    MCCLCHECK(mtlsRegisterBuffer(comm, sendbuff, recvbuff, sendbuffSize, recvbuffSize, sendRegRecord, recvRegRecord, outRegBufUsed, outRegBufSend, outRegBufRecv));

exit:
  return mcclSuccess;
}

struct mcclMtlsCleanupCallback {
  struct mcclCommCallback base;
  struct mcclReg *reg;
  struct mcclComm *comm;
};

static mcclResult_t cleanupMtls(struct mcclComm* comm, struct mcclCommCallback* cb) {
  struct mcclMtlsCleanupCallback* obj = (struct mcclMtlsCleanupCallback*)cb;
  MCCLCHECK(mcclCommGraphDeregister(obj->comm, obj->reg));
  free(obj);
  return mcclSuccess;
}

mcclResult_t mcclMtlsGraphRegisterBuffer(
    struct mcclComm *comm, const void *sendbuff, void *recvbuff, size_t sendbuffSize, size_t recvbuffSize,
    int *outRegBufUsed, void **outRegBufSend, void **outRegBufRecv,
    struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue, int* nCleanupQueueEltsAdded
  ) {
  struct mcclMtlsCleanupCallback* sendRecord = NULL;
  struct mcclMtlsCleanupCallback* recvRecord = NULL;
  void *baseSend = NULL;
  void *baseRecv = NULL;
  size_t baseSendSize = 0;
  size_t baseRecvSize = 0;
  struct mcclReg *sendRegRecord = NULL;
  struct mcclReg *recvRegRecord = NULL;

  *outRegBufUsed = 0;
  if (sendbuff) {
    MUCHECK(muMemGetAddressRange((MUdeviceptr *)&baseSend, &baseSendSize, (MUdeviceptr)sendbuff));
    if ((uint64_t)baseSend + baseSendSize < (uint64_t)sendbuff + sendbuffSize) {
      // the virtual address is backed by multiple physical memory regions, just fall back to non-UB path
      goto exit;
    }
    MCCLCHECK(mcclCommGraphRegister(comm, baseSend, baseSendSize, (void**)&sendRegRecord));
  }

  if (recvbuff) {
    MUCHECK(muMemGetAddressRange((MUdeviceptr *)&baseRecv, &baseRecvSize, (MUdeviceptr)recvbuff));
    if ((uint64_t)baseRecv + baseRecvSize < (uint64_t)recvbuff + recvbuffSize) {
      // the virtual address is backed by multiple physical memory regions, just fall back to non-UB path
      goto exit;
    }
    MCCLCHECK(mcclCommGraphRegister(comm, baseRecv, baseRecvSize, (void**)&recvRegRecord));
  }

  MCCLCHECK(mtlsRegisterBuffer(comm, sendbuff, recvbuff, sendbuffSize, recvbuffSize, sendRegRecord, recvRegRecord, outRegBufUsed, outRegBufSend, outRegBufRecv));

  if (*outRegBufUsed) {
    if (sendRegRecord) {
      sendRecord = (struct mcclMtlsCleanupCallback*)malloc(sizeof(struct mcclMtlsCleanupCallback));
      sendRecord->base.fn = cleanupMtls;
      sendRecord->reg = sendRegRecord;
      sendRecord->comm = comm;
      mcclIntruQueueEnqueue(cleanupQueue, (struct mcclCommCallback*)sendRecord);
      *nCleanupQueueEltsAdded += 1;
    }

    if (recvRegRecord) {
      recvRecord = (struct mcclMtlsCleanupCallback*)malloc(sizeof(struct mcclMtlsCleanupCallback));
      recvRecord->base.fn = cleanupMtls;
      recvRecord->reg = recvRegRecord;
      recvRecord->comm = comm;
      mcclIntruQueueEnqueue(cleanupQueue, (struct mcclCommCallback*)recvRecord);
      *nCleanupQueueEltsAdded += 1;
    }
  } else {
    if (sendbuff) MCCLCHECK(mcclCommGraphDeregister(comm, sendRegRecord));
    if (recvbuff) MCCLCHECK(mcclCommGraphDeregister(comm, recvRegRecord));
  }

exit:
  return mcclSuccess;
}

mcclResult_t mcclMtlsRegResourcesQuery(struct mcclComm* comm, struct mcclTaskColl* info, int* recChannels) {
  int factor;
  mcclResult_t ret = mcclSuccess;
  if (comm->nNodes == 1) {
    if (info->func == mcclFuncReduceScatter) {
      factor = (comm->compCap >= 71 ? 6 : 5) * 8;
      *recChannels = std::max(comm->config.minCTAs, std::min(comm->config.maxCTAs, DIVUP(factor, comm->mtlsResources->nHeads)));
    } else if (info->func == mcclFuncAllGather) {
      factor = 4 * 8;
      *recChannels = std::max(comm->config.minCTAs, std::min(comm->config.maxCTAs, DIVUP(factor, comm->mtlsResources->nHeads)));
    } else if (info->func == mcclFuncAllReduce) {
      if (comm->compCap >= 71) {
        factor = 8 * 8;
      } else {
        factor = 4 * 8;
      }
      *recChannels = std::max(comm->config.minCTAs, std::min(comm->config.maxCTAs, DIVUP(factor, comm->mtlsResources->nHeads)));
    } else {
      goto fail;
    }
  } else {
    // Further tweaks for Blackwell with MTLS registered buffers
    if (info->func == mcclFuncReduceScatter) {
      factor = (comm->bandwidths[mcclFuncReduceScatter][MCCL_ALGO_MTLS][MCCL_PROTO_SIMPLE] > 400 ? 7 : 6) * 8;
      *recChannels = std::max(comm->config.minCTAs, std::min(comm->config.maxCTAs, DIVUP(factor, comm->mtlsResources->nHeads)));
    } else if (info->func == mcclFuncAllGather) {
      factor = 6 * 8;
      *recChannels = std::max(comm->config.minCTAs, std::min(comm->config.maxCTAs, DIVUP(factor, comm->mtlsResources->nHeads)));
    } else if (info->func == mcclFuncAllReduce) {
      factor = (comm->compCap >= 71 ? 7 : 6) * 8;
      *recChannels = std::max(comm->config.minCTAs, std::min(comm->config.maxCTAs, DIVUP(factor, comm->mtlsResources->nHeads)));
    } else {
      goto fail;
    }
  }

exit:
  return ret;
fail:
  ret = mcclInvalidArgument;
  goto exit;
}

#else

/*
 * Pre MUSA 12.1 stubs
 */

mcclResult_t mcclMtlsInit(struct mcclComm* comm) {
  comm->mtlsChannels = 0;
  return mcclSuccess;
}

mcclResult_t mcclMtlsBufferSetup(struct mcclComm* comm) {
  return mcclSuccess;
}

mcclResult_t mcclMtlsSetup(struct mcclComm* comm, struct mcclComm* parent) {
  return mcclSuccess;
}

mcclResult_t mcclMtlsFree(struct mcclComm* comm) {
  return mcclSuccess;
}

mcclResult_t mcclMtlsTreeConnect(struct mcclComm* comm) {
  return mcclSuccess;
}

mcclResult_t mcclMtlsGraphRegisterBuffer(
    struct mcclComm *comm, const void *sendbuff, void *recvbuff, size_t sendbuffSize, size_t recvbuffSize,
    int *outRegBufUsed, void **outRegBufSend, void **outRegBufRecv,
    struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue, int* nCleanupQueueEltsAdded
  ) {
  *outRegBufUsed = false;
  return mcclSuccess;
}

mcclResult_t mcclMtlsLocalRegisterBuffer(struct mcclComm *comm, const void *sendbuff, void *recvbuff, size_t sendbuffSize, size_t recvbuffSize, int *outRegBufUsed, void **outRegBufSend, void **outRegBufRecv) {
  *outRegBufUsed = false;
  return mcclSuccess;
}

mcclResult_t mcclMtlsDeregBuffer(struct mcclComm* comm, MUmemGenericAllocationHandle *mcHandler, MUdeviceptr ptr, int dev, size_t ucsize, size_t mcsize) {
  return mcclSuccess;
}

mcclResult_t mcclMtlsSymmetricInit(struct mcclComm* comm) {
  return mcclSuccess;
}

mcclResult_t mcclMtlsSymmetricMap(struct mcclComm* comm, size_t offset, size_t ucsize, void* ucaddr) {
  return mcclSuccess;
}

mcclResult_t mcclMtlsSymmetricFree(struct mcclComm* comm, size_t ucsize, void* ucaddr) {
  return mcclSuccess;
}

mcclResult_t mcclMtlsSymmetricFinalize(struct mcclComm* comm) {
  return mcclSuccess;
}

mcclResult_t mcclMtlsRegResourcesQuery(struct mcclComm* comm, struct mcclTaskColl* info, int* recChannels) {
  *recChannels = 0;
  return mcclSuccess;
}

#endif /* MUSA_VERSION >= 40310 */
