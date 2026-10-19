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

#include "comm.h"
#include "transport.h"
#include "bootstrap.h"

mcclResult_t mcclTransportRingConnect(struct mcclComm* comm) {
  struct ringConnInfo {
    bool useNetPXN;
    bool useGdr;
  };
  struct ringConnInfo* ringInfo = NULL;
  mcclResult_t ret = mcclSuccess;
  if (comm && comm->nRanks > 1) {
    comm->useGdr = true;
    comm->useNetPXN = false;
    for (int c = 0; c < comm->nChannels; c++) {
      struct mcclChannel* channel = comm->channels + c;
      MCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, &channel->ring.prev, 1, &channel->ring.next, 0), ret, fail);
    }
    MCCLCHECKGOTO(mcclTransportP2pSetup(comm, &comm->graphs[MCCL_ALGO_RING], 0), ret, fail);
    if (mcclParamLocalRegister() || mcclParamGraphRegister()) {
      MCCLCHECK(mcclCalloc(&ringInfo, comm->nRanks));
      ringInfo[comm->rank].useGdr = comm->useGdr;
      ringInfo[comm->rank].useNetPXN = comm->useNetPXN;
      MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, ringInfo, sizeof(struct ringConnInfo)), ret, fail);
      for (int i = 0; i < comm->nRanks; ++i) {
        if (!ringInfo[i].useGdr) comm->useGdr = false;
        if (ringInfo[i].useNetPXN) comm->useNetPXN = true;
        if (comm->useGdr == false && comm->useNetPXN == true) break;
      }
    }
    INFO(MCCL_INIT, "Connected all rings, use ring PXN %d GDR %d", comm->useNetPXN, comm->useGdr);
  }
exit:
  free(ringInfo);
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclTransportTreeConnect(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  if (comm && comm->nRanks > 1) {
    // Connect Trees
    for (int c = 0; c < comm->nChannels; c++) {
      struct mcclChannel* channel = comm->channels + c;
      MCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, MCCL_MAX_TREE_ARITY, channel->tree.down, 1, &channel->tree.up, 0), ret, fail);
      MCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, &channel->tree.up, MCCL_MAX_TREE_ARITY, channel->tree.down, 0), ret, fail);
    }
    MCCLCHECKGOTO(mcclTransportP2pSetup(comm, &comm->graphs[MCCL_ALGO_TREE], 0), ret, fail);
    INFO(MCCL_INIT, "Connected all trees");
  }
exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclTransportPatConnect(struct mcclComm* comm) {
  mcclResult_t ret = mcclSuccess;
  if (comm && comm->nRanks > 1) {
    for (int mask=1; mask<comm->nRanks; mask<<=1) {
      int prevPeer = (comm->rank + mask) % comm->nRanks;
      int nextPeer = (comm->rank + comm->nRanks - mask) % comm->nRanks;
      for (int c = 0; c < comm->nChannels; c++) {
        MCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, &prevPeer, 1, &nextPeer, 0), ret, fail); // ReduceScatter
      }
      MCCLCHECKGOTO(mcclTransportP2pSetup(comm, &comm->graphs[MCCL_ALGO_TREE], 0), ret, fail);
      for (int c = 0; c < comm->nChannels; c++) {
        MCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, &nextPeer, 1, &prevPeer, 0), ret, fail); // AllGather
      }
      MCCLCHECKGOTO(mcclTransportP2pSetup(comm, &comm->graphs[MCCL_ALGO_TREE], 0), ret, fail);
    }
    INFO(MCCL_INIT, "Connected binomial trees");
  }
exit:
  return ret;
fail:
  goto exit;
}
