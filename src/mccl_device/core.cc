/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "core.h"
#include "comm.h"
#include "mccl_device/impl/core__funcs.h"

MCCL_API(mcclTeam_t, mcclTeamWorld, mcclComm_t comm);
mcclTeam_t mcclTeamWorld(mcclComm_t comm) {
  mcclTeam_t ans;
  ans.nRanks = comm->nRanks;
  ans.rank = comm->rank;
  ans.stride = 1;
  return ans;
}

MCCL_API(mcclTeam_t, mcclTeamLsa, mcclComm_t comm);
mcclTeam_t mcclTeamLsa(mcclComm_t comm) {
  // Ignoring errors since if it fails mcclDevrInitOnce will try again.
  // The returned team will be junk and the next "interesting" API call that
  // needs mcclDevrInitOnce will report the error.
  if (mcclSuccess != mcclDevrInitOnce(comm)) return mcclTeam_t{};

  mcclTeam_t ans;
  ans.nRanks = comm->devrState.lsaSize;
  ans.rank = comm->devrState.lsaSelf;
  ans.stride = 1;
  return ans;
}

MCCL_API(mcclTeam_t, mcclTeamRail, mcclComm_t comm);
mcclTeam_t mcclTeamRail(mcclComm_t comm) {
  // Ignoring errors as above.
  if (mcclSuccess != mcclDevrInitOnce(comm)) return mcclTeam_t{};

  mcclTeam_t ans;
  ans.nRanks = comm->nRanks/comm->devrState.lsaSize;
  ans.rank = comm->rank/comm->devrState.lsaSize;
  ans.stride = comm->devrState.lsaSize;
  return ans;
}

MCCL_API(int, mcclTeamRankToWorld, mcclComm_t comm, mcclTeam_t team, int rank);
int mcclTeamRankToWorld(mcclComm_t comm, mcclTeam_t team, int rank) {
  return comm->rank + (rank - team.rank)*team.stride;
}

MCCL_API(int, mcclTeamRankToLsa, mcclComm_t comm, mcclTeam_t team, int rank);
int mcclTeamRankToLsa(mcclComm_t comm, mcclTeam_t team, int rank) {
  // Ignoring errors as above.
  if (mcclSuccess != mcclDevrInitOnce(comm)) return -1;

  return comm->devrState.lsaSelf + (rank - team.rank)*team.stride;
}
