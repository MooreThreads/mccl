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

#ifndef MCCL_CHANNEL_H_
#define MCCL_CHANNEL_H_
#include "comm.h"
#include "utils.h"

#include <algorithm>

mcclResult_t initChannel(struct mcclComm* comm, int channelid);
mcclResult_t initMtlsChannel(struct mcclComm* comm, int channelId, struct mcclComm* parent, bool share);
mcclResult_t initCollnetChannel(struct mcclComm* comm, int channelId, struct mcclComm* parent, bool share);
mcclResult_t freeChannel(struct mcclChannel* channel, int nRanks, int collnetNRanks, int mtlsNRanks);

inline uint8_t mcclP2pChannelBaseForRound(struct mcclComm* comm, int p2pRound) {
  int base;
  if (comm->nNodes > 1) {
    int localSize = comm->p2pSchedGroupSize;
    int groupDelta = p2pRound / localSize;
    int localDelta = p2pRound % localSize;
    base = groupDelta*divUp(localSize, MCCL_MAX_DEV_WORK_P2P_PER_BATCH);
    base += localDelta/MCCL_MAX_DEV_WORK_P2P_PER_BATCH;
  } else {
    base = p2pRound;
  }
  return reverseBits(base, log2Up(comm->p2pnChannels));
}

// Dense AllToAll uses four parts per peer on the validated 8-rank mp32 local
// MTLink shape. Other P2P APIs retain the communicator's full connector width.
static constexpr int kMcclP2pAlltoallChannelsPerPeer = 4;

inline bool mcclP2pAlltoallShape(struct mcclComm* comm) {
  return comm->nNodes == 1 && comm->nRanks == 8 && comm->isAllMtlink &&
      comm->musaArch == 320 && comm->minCompCap == 32 && comm->maxCompCap == 32;
}

inline int mcclP2pPreconnectChannelsForApi(struct mcclComm* comm, mcclFunc_t api) {
  int channels = comm->p2pnChannelsPerPeer;
  if (api == mcclFuncAlltoAll && mcclP2pAlltoallShape(comm)) {
    channels = std::min(channels, kMcclP2pAlltoallChannelsPerPeer);
  }
  return channels;
}

#endif
