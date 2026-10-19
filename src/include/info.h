/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_INFO_H_
#define MCCL_INFO_H_

#include "mccl.h"
#include "collectives.h"
#include "core.h"
#include "utils.h"

// Used to pass MCCL call information between functions
struct mcclInfo {
  mcclFunc_t coll;
  const char* opName;
  // MCCL Coll Args
  const void* sendbuff;
  void* recvbuff;
  size_t count;
  mcclDataType_t datatype;
  mcclRedOp_t op;
  int root; // peer for p2p operations
  mcclComm_t comm;
  musaStream_t stream;
  // Algorithm details
  int chunkSteps;
  int sliceSteps;
  // AllToAllv-specific (nullptr for other collectives)
  const size_t* sendcounts;
  const size_t* recvcounts;
  const size_t* global_sdispls;
  const size_t* rdispls;
  // RMA-specific fields.
  size_t peerWinOffset;
  mcclWindow_t peerWin;
  int sigIdx;
  int ctx;
  unsigned int flags;
  int nDesc;
  mcclWaitSignalDesc_t* signalDescs;
  mcclCollConfig_t collConfig;
};

#endif
