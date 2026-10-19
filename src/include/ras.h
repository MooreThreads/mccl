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

#ifndef MCCL_RAS_H_
#define MCCL_RAS_H_

#include "socket.h"

// Structure used to communicate data about MCCL ranks from MCCL threads to RAS.
struct rasRankInit {
  union mcclSocketAddress addr;
  pid_t pid;
  int musaDev;
  int mtmlDev;
  uint64_t hostHash;
  uint64_t pidHash;
};

mcclResult_t mcclRasCommInit(struct mcclComm* comm, struct rasRankInit* myRank);
mcclResult_t mcclRasCommFini(const struct mcclComm* comm);
mcclResult_t mcclRasAddRanks(struct rasRankInit* ranks, int nranks);

#endif // !MCCL_RAS_H_
