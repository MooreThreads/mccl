/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common.h"
#include "../net_ib_gin.h"

mcclResult_t mcclIbRegMrDmaBufInternal2(mcclIbNetCommDevBase* base, void* data, size_t size, int type, uint64_t offset, int fd, uint64_t mrFlags, ibv_mr** mhandle) {
  static __thread uintptr_t pageSize = 0;
  if (pageSize == 0) pageSize = sysconf(_SC_PAGESIZE);
  struct mcclIbMrCache* cache = &mcclIbDevs[base->ibDevN].mrCache;
  uintptr_t addr = (uintptr_t)data & -pageSize;
  size_t pages = ((uintptr_t)data + size - addr + pageSize-1)/pageSize;
  std::lock_guard<std::mutex> lock(mcclIbDevs[base->ibDevN].mutex);
  for (int slot=0; /*true*/; slot++) {
    if (slot == cache->population || addr < cache->slots[slot].addr) { // didn't find in cache
      if (cache->population == cache->capacity) { // must grow cache
        cache->capacity = cache->capacity < 32 ? 32 : 2*cache->capacity;
        MCCLCHECK(mcclRealloc(&cache->slots, cache->population, cache->capacity));
      }
      // Deregister / register
      struct ibv_mr* mr;
      unsigned int flags = IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE|IBV_ACCESS_REMOTE_READ|IBV_ACCESS_REMOTE_ATOMIC;
      bool relaxedOrdering = mcclIbRelaxedOrderingEnabled && (mrFlags & MCCL_NET_MR_FLAG_FORCE_SO) == 0;
      if (relaxedOrdering) flags |= IBV_ACCESS_RELAXED_ORDERING;
      if (fd != -1) {
        /* DMA-BUF support */
        if (!mcclIbDevs[base->ibDevN].capsProvider.mlx5.dataDirect) {
          MCCLCHECK(wrap_ibv_reg_dmabuf_mr(&mr, base->pd, offset, pages*pageSize, addr, fd, flags));
        } else {
          MCCLCHECK(wrap_mlx5dv_reg_dmabuf_mr(&mr, base->pd, offset, pages*pageSize, addr, fd, flags, MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT));
        }
      } else {
        if (relaxedOrdering) {
          // Use IBVERBS_1.8 API - needed for IBV_ACCESS_RELAXED_ORDERING support
          MCCLCHECK(wrap_ibv_reg_mr_iova2(&mr, base->pd, (void*)addr, pages*pageSize, addr, flags));
        }
        else {
          MCCLCHECK(wrap_ibv_reg_mr(&mr, base->pd, (void*)addr, pages*pageSize, flags));
        }
      }
      TRACE(MCCL_INIT|MCCL_NET,"regAddr=0x%lx size=%lld rkey=0x%x lkey=0x%x fd=%d", (unsigned long)addr, (long long)pages*pageSize, mr->rkey, mr->lkey, fd);
      if (slot != cache->population) memmove(cache->slots+slot+1, cache->slots+slot, (cache->population-slot)*sizeof(struct mcclIbMr));
      cache->slots[slot].addr = addr;
      cache->slots[slot].pages = pages;
      cache->slots[slot].refs = 1;
      cache->slots[slot].mr = mr;
      cache->population += 1;
      *mhandle = mr;
      return mcclSuccess;
    } else if ((addr >= cache->slots[slot].addr) &&
        ((addr-cache->slots[slot].addr)/pageSize+pages) <= cache->slots[slot].pages) {
      cache->slots[slot].refs += 1;
      *mhandle = cache->slots[slot].mr;
      return mcclSuccess;
    }
  }
  return mcclSuccess;
}

struct mcclIbNetCommDevBase* mcclIbGetNetCommDevBase(mcclIbNetCommBase* base, int devIndex) {
  if (base->isSend) {
    struct mcclIbSendComm* sComm = (struct mcclIbSendComm*) base;
    return &sComm->devs[devIndex].base;
  } else {
    struct mcclIbRecvComm* rComm = (struct mcclIbRecvComm*) base;
    return &rComm->devs[devIndex].base;
  }
}

mcclResult_t mcclIbRegMrDmaBufInternal(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, uint64_t mrFlags, void** mhandle) {
  mcclResult_t ret = mcclSuccess;
  if (size == 0) {
    *mhandle = NULL;
    return mcclSuccess;
  }
  struct mcclIbNetCommBase* base = (struct mcclIbNetCommBase*) comm;
  struct mcclIbMrHandle* mhandleWrapper = (struct mcclIbMrHandle*) malloc(sizeof(struct mcclIbMrHandle));
  for (int i = 0; i < base->vProps.ndevs; i++) {
    // Each mcclIbNetCommDevBase is at different offset in send and recv netComms
    struct mcclIbNetCommDevBase* devComm = mcclIbGetNetCommDevBase(base, i);
    MCCLCHECKGOTO(mcclIbRegMrDmaBufInternal2(devComm, data, size, type, offset, fd, mrFlags, mhandleWrapper->mrs + i), ret, fail);
  }
  *mhandle = (void*) mhandleWrapper;
exit:
  return ret;
fail:
  free(mhandleWrapper);
  goto exit;
}

mcclResult_t mcclIbRegMrDmaBuf(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle) {
  return mcclIbRegMrDmaBufInternal(comm, data, size, type, offset, fd, 0ULL, mhandle);
}

mcclResult_t mcclIbRegMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  return mcclIbRegMrDmaBufInternal(comm, data, size, type, 0ULL, -1, 0, mhandle);
}

mcclResult_t mcclIbDeregMrInternal(mcclIbNetCommDevBase* base, ibv_mr* mhandle) {
  struct mcclIbMrCache* cache = &mcclIbDevs[base->ibDevN].mrCache;
  std::lock_guard<std::mutex> lock(mcclIbDevs[base->ibDevN].mutex);
  for (int i=0; i < cache->population; i++) {
    if (mhandle == cache->slots[i].mr) {
      INFO(MCCL_NET,
           "NET/IB LIFECYCLE: dereg MR dev=%d mr=%p addr=%p refsBefore=%d cachePopulation=%d",
           base->ibDevN, mhandle, (void*)cache->slots[i].addr,
           cache->slots[i].refs, cache->population);
      if (0 == --cache->slots[i].refs) {
        memmove(&cache->slots[i], &cache->slots[--cache->population], sizeof(struct mcclIbMr));
        if (cache->population == 0) {
          free(cache->slots);
          cache->slots = NULL;
          cache->capacity = 0;
        }
        MCCLCHECK(wrap_ibv_dereg_mr(mhandle));
        INFO(MCCL_NET, "NET/IB LIFECYCLE: dereg MR done dev=%d mr=%p cachePopulation=%d",
             base->ibDevN, mhandle, cache->population);
      }
      return mcclSuccess;
    }
  }
  WARN("NET/IB: could not find mr %p inside cache of %d entries", mhandle, cache->population);
  return mcclInternalError;
}

mcclResult_t mcclIbDeregMr(void* comm, void* mhandle) {
  if (mhandle == NULL) return mcclSuccess;

  struct mcclIbMrHandle* mhandleWrapper = (struct mcclIbMrHandle*) mhandle;
  struct mcclIbNetCommBase* base = (struct mcclIbNetCommBase*) comm;
  for (int i = 0; i < base->vProps.ndevs; i++) {
    // Each mcclIbNetCommDevBase is at different offset in send and recv netComms
    struct mcclIbNetCommDevBase* devComm = mcclIbGetNetCommDevBase(base, i);
    MCCLCHECK(mcclIbDeregMrInternal(devComm, mhandleWrapper->mrs[i]));
  }
  free(mhandleWrapper);
  return mcclSuccess;
}
