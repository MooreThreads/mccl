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

#include "mnmtl.h"
#include "transport.h"
#include <musa.h>
#include "musawrap.h"

// Determine if MNMTL support is available
mcclResult_t mcclMnmtlCheck(struct mcclComm* comm) {
  // MNMTL requires muMem to be enabled
  if (!mcclMuMemEnable()) return mcclSuccess;

  // MNMTL also requires FABRIC handle support
  int musaDev;
  int flag = 0;
  MUdevice currentDev;
  MUSACHECK(musaGetDevice(&musaDev));
  MUCHECK(muDeviceGet(&currentDev, musaDev));
  // Ignore error if MU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED is not supported
  (void) MUPFN(muDeviceGetAttribute(&flag, MU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, currentDev));
  if (!flag) return mcclSuccess;
  // Check that all ranks have initialized the fabric fully
  for (int i = 0; i < comm->nRanks; i++) {
    if (comm->peerInfo[i].fabricInfo.state != MTML_GPU_FABRIC_STATE_COMPLETED) return mcclSuccess;
  }

  // Determine our MNMTL domain/clique
  MCCLCHECK(mcclCalloc(&comm->clique.ranks, comm->nRanks));
  comm->clique.id = comm->peerInfo[comm->rank].fabricInfo.cliqueId;
  for (int i = 0; i < comm->nRanks; i++) {
    mtmlGpuFabricInfoV_t *fabricInfo1 = &comm->peerInfo[comm->rank].fabricInfo;
    mtmlGpuFabricInfoV_t *fabricInfo2 = &comm->peerInfo[i].fabricInfo;
    // Check if the cluster UUID and cliqueId match
    // A zero UUID means we don't have MNMTL fabric info - disable MNMTL
    unsigned long uuid0 = 0;
    unsigned long uuid1 = 0;
    memcpy(&uuid0, fabricInfo2->clusterUuid, sizeof(uuid0));
    memcpy(&uuid1, fabricInfo2->clusterUuid + sizeof(uuid0), sizeof(uuid1));
    if ((uuid0 | uuid1) == 0) return mcclSuccess;
    if ((memcmp(fabricInfo1->clusterUuid, fabricInfo2->clusterUuid, MTML_GPU_FABRIC_UUID_LEN) == 0) &&
        (fabricInfo1->cliqueId == fabricInfo2->cliqueId)) {
      if (i == comm->rank) {
        comm->cliqueRank = comm->clique.size;
      }
      comm->clique.ranks[comm->clique.size++] = i;
    }
  }

  // No MNMTL clique found
  if (comm->clique.size <= 1) return mcclSuccess;

  // Check that FABRIC handles can be exported & imported by IMEX
  {
    void *ptr = NULL;
    MUmemGenericAllocationHandle handle;
    mcclMuDesc muDesc;
    MUresult err;

    // Allocate FABRIC handle compatible memory
    mcclResult_t ret = mcclMuMemAlloc(&ptr, &handle, MU_MEM_HANDLE_TYPE_FABRIC, MUSA_IPC_MIN);
    if (ret != mcclSuccess) {
      // Return an error if this is a MNMTL capable system but FABRIC handles are not supported
      MCCL_ERROR_EVENT(MCCL_DOMAIN_MUSA_RUNTIME,
                       "MNMTL FABRIC allocation failed clique_size=%d clique_id=%x rank=%d size=%zu result=%d",
                       comm->clique.size, comm->clique.id, comm->rank, (size_t)MUSA_IPC_MIN, ret);
      return mcclSystemError;
    }
    err = MUPFN(muMemExportToShareableHandle(&muDesc, handle, MU_MEM_HANDLE_TYPE_FABRIC, 0));
    if (err != MUSA_SUCCESS ||
        (err = MUPFN(muMemImportFromShareableHandle(&handle, &muDesc, MU_MEM_HANDLE_TYPE_FABRIC))) != MUSA_SUCCESS) {
      const char *errStr;
      (void) pfn_muGetErrorString(err, &errStr);
      MCCLCHECK(mcclMuMemFree(ptr));
      // Return an error if this is a MNMTL capable system but it's not working
      MCCL_ERROR_EVENT(MCCL_DOMAIN_MUSA_RUNTIME,
                       "MNMTL FABRIC handle exchange failed clique_size=%d clique_id=%x rank=%d result=%d error=%s",
                       comm->clique.size, comm->clique.id, comm->rank, err, errStr);
      return mcclSystemError;
    }
    MCCLCHECK(mcclMuMemFree(ptr));

    // Force the MUMEM handle type to be FABRIC for MNMTL
    mcclMuMemHandleType = MU_MEM_HANDLE_TYPE_FABRIC;
    comm->MNMTL = 1;
    INFO(MCCL_INIT, "MNMTL %d cliqueId %x cliqueSize %d cliqueRank %d",
        comm->MNMTL, comm->clique.id, comm->clique.size, comm->cliqueRank);
  }
  return mcclSuccess;
}
