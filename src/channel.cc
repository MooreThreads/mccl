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

#include "channel.h"
#include "param.h"
#include "gdrwrap.h"
#include "transport.h"

mcclResult_t initChannel(struct mcclComm* comm, int channelId) {
  struct mcclChannel* channel = &comm->channels[channelId];
  if (channel->id != -1) return mcclSuccess;

  int nRanks = comm->nRanks;
  int mtlsRanks = comm->localRanks;
  int nPeers = nRanks + 1 /* Collnet */ + mtlsRanks /* MTLS */;
  channel->id = channelId;
  channel->workFifoProduced = 0;

  struct mcclSharedResources* sharedRes = comm->sharedRes;
  musaStream_t deviceStream;
  MCCLCHECK(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &sharedRes->deviceStream, /*concurrent=*/false, &deviceStream));

  if (channel->peers == NULL) {
    // The extra on nRanks+1 is for collnet root (i.e. network)
    // Allocate everything related to sharedRes with mcclCalloc as this can be
    // shared between communicators hence should not be tied to comm.
    if (sharedRes->peers[channelId] == NULL) {
      MCCLCHECK(mcclCalloc(sharedRes->peers + channelId, sharedRes->tpNRanks));
    }
    channel->peers = mcclMemoryStackAlloc<struct mcclChannelPeer*>(&comm->memPermanent, nPeers);
    for (int r = 0; r < nRanks; r++) {
      channel->peers[r] = comm->sharedRes->peers[channelId] + comm->topParentRanks[r];
      mcclAtomicRefCountIncrement(&channel->peers[r]->refCount);
    }
  }

  if (channel->devPeers == NULL) {
    if (sharedRes->devPeers[channelId] == NULL) {
      MCCLCHECK(mcclMusaCallocAsync(sharedRes->devPeers + channelId, sharedRes->tpNRanks, deviceStream));
    }
    /* channel->devPeers is not shared, so just free it when calling commFree() */
    MCCLCHECK(mcclMusaCallocAsync(&channel->devPeers, nPeers, deviceStream));
    mcclCommPushMusaFree(comm, channel->devPeers);
    MCCLCHECK(mcclCalloc(&channel->devPeersHostPtr, nPeers));
    for (int r = 0; r < nRanks; r++) {
      uintptr_t addr = (uintptr_t)(comm->sharedRes->devPeers[channelId] + comm->topParentRanks[r]);
      MCCLCHECK(mcclMusaMemcpyAsync((uintptr_t*)(channel->devPeers + r), (uintptr_t*)&addr, 1, deviceStream));
      channel->devPeersHostPtr[r] = (struct mcclDevChannelPeer*)addr;
    }
  }

  channel->ring.userRanks = mcclMemoryStackAlloc<int>(&comm->memPermanent, nRanks);
  MCCLCHECK(mcclMusaCallocAsync(&channel->devRingUserRanks, nRanks, deviceStream));
  mcclCommPushMusaFree(comm, channel->devRingUserRanks);

  /* guarantee addr has been copied into channel->devPeers */
  MCCLCHECK(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &sharedRes->deviceStream, /*concurrent=*/false));
  MCCLCHECK(mcclStrongStreamSynchronize(&sharedRes->deviceStream));
  return mcclSuccess;
}

mcclResult_t initMtlsChannel(struct mcclComm* comm, int channelId, struct mcclComm* parent, bool share) {
  struct mcclChannel* channel = &comm->channels[channelId];
  struct mcclSharedResources* sharedRes = comm->sharedRes;
  musaStream_t deviceStream;

  if (channel->mtlsPeers != NULL)
    return mcclSuccess;

  if (channel->id == -1)
    MCCLCHECK(initChannel(comm, channelId));

  MCCLCHECK(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &sharedRes->deviceStream, /*concurrent=*/false, &deviceStream));

  int mtlsRanks = comm->localRanks;

  if (share) {
    channel->mtlsPeers = parent->channels[channelId].mtlsPeers;
    channel->mtlsDevPeers = parent->channels[channelId].mtlsDevPeers;
    for (int r = 0; r < mtlsRanks; ++r) {
      int tr = comm->topParentLocalRanks[r];
      uintptr_t addr = (uintptr_t)(parent->channels[channelId].mtlsDevPeers + tr);
      channel->peers[comm->nRanks + 1 + r] = parent->channels[channelId].mtlsPeers + tr;
      MCCLCHECK(mcclMusaMemcpyAsync((uintptr_t*)(channel->devPeers + comm->nRanks + 1 + r), (uintptr_t*)&addr, 1, deviceStream));
      channel->devPeersHostPtr[comm->nRanks + 1 + r] = (struct mcclDevChannelPeer*)addr;
      mcclAtomicRefCountIncrement(&parent->channels[channelId].mtlsPeers[tr].refCount);
    }
  } else {
    MCCLCHECK(mcclCalloc(&channel->mtlsPeers, mtlsRanks));
    MCCLCHECK(mcclMusaCallocAsync(&channel->mtlsDevPeers, mtlsRanks, deviceStream));
    for (int r = 0; r < mtlsRanks; ++r) {
      uintptr_t addr = (uintptr_t)(channel->mtlsDevPeers + r);
      channel->peers[comm->nRanks + 1 + r] = channel->mtlsPeers + r;
      MCCLCHECK(mcclMusaMemcpyAsync((uintptr_t*)(channel->devPeers + comm->nRanks + 1 + r), (uintptr_t*)&addr, 1, deviceStream));
      channel->devPeersHostPtr[comm->nRanks + 1 + r] = (struct mcclDevChannelPeer*)addr;
      mcclAtomicRefCountIncrement(&channel->mtlsPeers[r].refCount);
    }
  }

  MCCLCHECK(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &sharedRes->deviceStream, /*concurrent=*/false));
  MCCLCHECK(mcclStrongStreamSynchronize(&sharedRes->deviceStream));

  return mcclSuccess;
}

mcclResult_t initCollnetChannel(struct mcclComm* comm, int channelId, struct mcclComm* parent, bool share) {
  struct mcclChannel* channel = &comm->channels[channelId];
  struct mcclSharedResources* sharedRes = comm->sharedRes;
  uintptr_t addr;
  musaStream_t deviceStream;

  if (channel->collnetPeers != NULL)
    return mcclSuccess;

  if (channel->id == -1)
    MCCLCHECK(initChannel(comm, channelId));

  MCCLCHECK(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &sharedRes->deviceStream, /*concurrent=*/false, &deviceStream));

  if (share) {
    channel->collnetPeers = parent->channels[channelId].collnetPeers;
    channel->collnetDevPeers = parent->channels[channelId].collnetDevPeers;
    addr = (uintptr_t)parent->channels[channelId].collnetDevPeers;
    channel->peers[comm->nRanks] = parent->channels[channelId].collnetPeers;
    MCCLCHECK(mcclMusaMemcpyAsync((uintptr_t*)(channel->devPeers + comm->nRanks), (uintptr_t*)&addr, 1, deviceStream));
    channel->devPeersHostPtr[comm->nRanks] = (struct mcclDevChannelPeer*)addr;
    mcclAtomicRefCountIncrement(&parent->channels[channelId].collnetPeers->refCount);
  } else {
    MCCLCHECK(mcclCalloc(&channel->collnetPeers, 1));
    MCCLCHECK(mcclMusaCallocAsync(&channel->collnetDevPeers, 1, deviceStream));
    addr = (uintptr_t)channel->collnetDevPeers;
    channel->peers[comm->nRanks] = channel->collnetPeers;
    MCCLCHECK(mcclMusaMemcpyAsync((uintptr_t*)(channel->devPeers + comm->nRanks), (uintptr_t*)&addr, 1, deviceStream));
    channel->devPeersHostPtr[comm->nRanks] = (struct mcclDevChannelPeer*)addr;
    mcclAtomicRefCountIncrement(&channel->collnetPeers->refCount);
  }

  MCCLCHECK(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &sharedRes->deviceStream, /*concurrent=*/false));
  MCCLCHECK(mcclStrongStreamSynchronize(&sharedRes->deviceStream));

  return mcclSuccess;
}

mcclResult_t freeChannel(struct mcclChannel* channel, int nRanks, int collnetNRanks, int mtlsNRanks) {
  int nPeers = nRanks + collnetNRanks + mtlsNRanks;
  /* channel peers are only valid when async init thread completes commAlloc() and
   * the channel is initialized with initChannel(); if either is not done, this channel
   * should never be free. */
  if (channel->id == -1 || channel->peers == NULL) return mcclSuccess;

  // Free transport proxy resources
  // Note: free all send resources first due to CollNet arrangement
  for (int r = 0; r < nPeers; r++) {
    struct mcclChannelPeer* peer = channel->peers[r];
    if (peer) {
      if (mcclAtomicRefCountDecrement(&peer->refCount) == 0) {
        for (int b=0; b<MCCL_MAX_CONNS; b++) {
          if (peer->send[b].transportComm) MCCLCHECK(peer->send[b].transportComm->free(peer->send+b));
          if (peer->recv[b].transportComm) MCCLCHECK(peer->recv[b].transportComm->free(peer->recv+b));
        }
        if (r == nRanks) {
          free(channel->collnetPeers);
          mcclMusaFree(channel->collnetDevPeers);
        } else if (r == nPeers - 1) {
          free(channel->mtlsPeers);
          mcclMusaFree(channel->mtlsDevPeers);
        }
      }
    }
  }

  free(channel->devPeersHostPtr);
  return mcclSuccess;
}
