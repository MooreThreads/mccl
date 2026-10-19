/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common.h"
#include "../net_ib_gin.h"

static void ibGdrSupportInitOnce() {
  // Check for the nv_peer_mem module being loaded
  mcclIbGdrModuleLoaded = KNL_MODULE_LOADED("/sys/kernel/mm/memory_peers/nv_mem/version") ||
                           KNL_MODULE_LOADED("/sys/kernel/mm/memory_peers/nv_mem_nc/version") ||
                           KNL_MODULE_LOADED("/sys/module/mt_peermem/version");
}

mcclResult_t mcclIbGdrSupport() {
  static std::once_flag once;
  std::call_once(once, ibGdrSupportInitOnce);
  if (!mcclIbGdrModuleLoaded)
    return mcclSystemError;
  return mcclSuccess;
}

static void ibDmaBufSupportInitOnce(){
  mcclResult_t res;
  int dev_fail = 0;

  // This is a physical device, not a virtual one, so select from ibDevs
  mcclIbMergedDev* mergedDev = mcclIbMergedDevs + ibDmaSupportInitDev;
  mcclIbDev* ibDev = mcclIbDevs + mergedDev->vProps.devs[0];
  struct ibv_pd* pd;
  struct ibv_context* ctx = ibDev->context;
  MCCLCHECKGOTO(wrap_ibv_alloc_pd(&pd, ctx), res, failure);
  // Test kernel DMA-BUF support with a dummy call (fd=-1)
  (void)wrap_direct_ibv_reg_dmabuf_mr(pd, 0ULL /*offset*/, 0ULL /*len*/, 0ULL /*iova*/, -1 /*fd*/, 0 /*flags*/);
  // ibv_reg_dmabuf_mr() will fail with EOPNOTSUPP/EPROTONOSUPPORT if not supported (EBADF otherwise)
  dev_fail |= (errno == EOPNOTSUPP) || (errno == EPROTONOSUPPORT);
  MCCLCHECKGOTO(wrap_ibv_dealloc_pd(pd), res, failure);
  // stop the search and goto failure
  if (dev_fail) goto failure;
  ibDev->dmaBufSupported = 1;
  return;
failure:
  ibDev->dmaBufSupported = -1;
  return;
}

mcclResult_t mcclIbDmaBufSupport(int dev) {
  static std::once_flag onces[MAX_IB_DEVS];
  // init the device only once
  ibDmaSupportInitDev = dev;
  std::call_once(onces[dev], ibDmaBufSupportInitOnce);
  mcclIbMergedDev* mergedDev = mcclIbMergedDevs + ibDmaSupportInitDev;
  mcclIbDev* ibDev = mcclIbDevs + mergedDev->vProps.devs[0];
  int dmaBufSupported = ibDev->dmaBufSupported;
  if (dmaBufSupported == 1) return mcclSuccess;
  return mcclSystemError;
}
