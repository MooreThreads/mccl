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

#ifndef _MCCL_DEVICE_CORE__FUNCS_H_
#define _MCCL_DEVICE_CORE__FUNCS_H_
#include "core__types.h"
#include "comm__types.h"
#include "ptr__types.h"

#if __cplusplus
MCCL_HOST_DEVICE_INLINE mcclTeam mcclTeamWorld(mcclDevComm const &comm) {
  mcclTeam ans;
  ans.nRanks = comm.nRanks;
  ans.rank = comm.rank;
  ans.stride = 1;
  return ans;
}
#endif

#if __cplusplus
MCCL_HOST_DEVICE_INLINE mcclTeam mcclTeamLsa(mcclDevComm const &comm) {
  mcclTeam ans;
  ans.nRanks = comm.lsaSize;
  ans.rank = comm.lsaRank;
  ans.stride = 1;
  return ans;
}
#endif

#if __cplusplus
MCCL_HOST_DEVICE_INLINE mcclTeam mcclTeamRail(mcclDevComm const& comm) {
  mcclTeam ans;
  ans.nRanks = mccl::utility::idivFast32(comm.nRanks, comm.lsaSize, comm.lsaSize_rcp32);
  ans.rank = mccl::utility::idivFast32(comm.rank, comm.lsaSize, comm.lsaSize_rcp32);
  ans.stride = comm.lsaSize;
  return ans;
}
#endif

#if __cplusplus
// The physical GIN group is explicit in DevComm. It currently matches the
// topology rail team for RAIL connections and the world team for FULL
// connections. Keeping it separate allows a later custom logical-context
// stride without changing physical connectivity.
MCCL_HOST_DEVICE_INLINE mcclTeam mcclTeamGinConnection(mcclDevComm const& comm) {
  mcclTeam ans;
  // Zero is retained as the ABI-compatible value for older host-created
  // fixtures. Runtime-created DevComm always publishes the explicit fields.
  if (comm.ginConnectionSize <= 0 || comm.ginConnectionStride <= 0) {
    ans.nRanks = comm.ginIsRailed ? mccl::utility::idivFast32(
        comm.nRanks, comm.lsaSize, comm.lsaSize_rcp32) : comm.nRanks;
    ans.rank = comm.ginIsRailed ? mccl::utility::idivFast32(
        comm.rank, comm.lsaSize, comm.lsaSize_rcp32) : comm.rank;
    ans.stride = comm.ginIsRailed ? comm.lsaSize : 1;
  } else {
    ans.nRanks = comm.ginConnectionSize;
    ans.rank = comm.ginConnectionRank;
    ans.stride = comm.ginConnectionStride;
  }
  return ans;
}

// Logical team selected for a custom-stride GIN context.  For FULL/RAIL this
// is identical to the physical connection team; for custom stride it is a
// dense subset of world ranks while handles remain on the physical team.
MCCL_HOST_DEVICE_INLINE mcclTeam mcclTeamGinContext(mcclDevComm const& comm) {
  mcclTeam physical = mcclTeamGinConnection(comm);
  mcclTeam ans = physical;
  int logicalStride = comm.ginContextStride > 0 ? comm.ginContextStride : physical.stride;
  if (logicalStride >= physical.stride && logicalStride % physical.stride == 0) {
    ans.nRanks = comm.nRanks / logicalStride;
    ans.rank = comm.rank / logicalStride;
    ans.stride = logicalStride;
  }
  return ans;
}
#endif

MCCL_HOST_DEVICE_INLINE bool mcclTeamRankIsMember(mcclTeam_t a, mcclTeam_t b, int brank) {
  int wrank = (brank - b.rank)*b.stride;
  uint32_t adelta = wrank/a.stride;
  uint32_t amod = wrank%a.stride;
  int arank = a.rank + adelta;
  return 0 <= arank && arank < a.nRanks && amod == 0;
}

MCCL_HOST_DEVICE_INLINE int mcclTeamRankToTeam(mcclTeam_t a, mcclTeam_t b, int brank) {
  int wrank = (brank - b.rank)*b.stride;
  uint32_t adelta = wrank/a.stride;
  //uint32_t amod = wrank%a.stride;
  int arank = a.rank + adelta;
  return arank;
}

#if __cplusplus
MCCL_HOST_DEVICE_INLINE int mcclTeamRankToWorld(mcclDevComm const& comm, mcclTeam tm, int rank) {
  return comm.rank + (rank - tm.rank)*tm.stride;
}
#endif

#if __cplusplus
MCCL_HOST_DEVICE_INLINE int mcclTeamRankToLsa(mcclDevComm const& comm, mcclTeam tm, int rank) {
  return comm.lsaRank + (rank - tm.rank)*tm.stride;
}
#endif

MCCL_HOST_DEVICE_INLINE mcclTeam_t mcclTeamInnerFactor(mcclTeam_t parent, int innerSize) {
  mcclTeam_t ans;
  ans.nRanks = innerSize;
  ans.rank = parent.rank%innerSize;
  ans.stride = parent.stride;
  return ans;
}

MCCL_HOST_DEVICE_INLINE mcclTeam_t mcclTeamOuterFactor(mcclTeam_t parent, int innerSize) {
  mcclTeam_t ans;
  ans.nRanks = parent.nRanks/innerSize;
  ans.rank = parent.rank/innerSize;
  ans.stride = parent.stride*innerSize;
  return ans;
}

MCCL_HOST_DEVICE_INLINE int mcclTeamRankInDifference(mcclTeam_t parent, mcclTeam_t subset, int index) {
  int stride = subset.stride/parent.stride;
  int below = parent.rank - subset.rank*stride;
  if (stride < 0) {
    stride = -stride;
    below -= (subset.nRanks-1)*stride;
  }
  if (index < below) {
    return index;
  } else if (index-below < (subset.nRanks-1)*(stride-1)) {
    return below + 1 + ((index-below)/(stride-1))*stride + (index-below)%(stride-1);
  } else {
    return below + 1 + (subset.nRanks-1)*stride + (index - below - (subset.nRanks-1)*(stride-1));
  }
}

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetLocalPointer(mcclWindow_t w, size_t offset) {
  if (mccl::utility::loadConst(&w->winFlags) & MCCL_WIN_GIN_ONLY) return nullptr;
  char* base = mccl::utility::loadConst(&w->lsaFlatBase);
  uint32_t stride4G = mccl::utility::loadConst(&w->stride4G);
  int i = mccl::utility::loadConst(&w->lsaRank);
  return (void*)(mccl::utility::add4G(base, i*stride4G) + offset);
}
#endif

#ifdef __MUSACC__
// Local VA signal access is independent of LSA. Fake-UVA host overlays are
// RDMA-only: they are deliberately not GPU-dereferenceable.
MCCL_DEVICE_INLINE uint64_t* mcclGinLocalSignalPointer(mcclWindow_t w, size_t offset) {
  size_t relative = offset + 4096*size_t(w->ginOffset4K);
  if (w->ginMultiSegmentWins != nullptr) {
    int i = 0;
    for (; i < w->numSegments; ++i) {
      const auto& segment = w->ginMultiSegmentWins[i];
      if (relative < segment.segmentSize) {
        if (segment.memType != MU_MEM_LOCATION_TYPE_DEVICE ||
            sizeof(uint64_t) > segment.segmentSize - relative) return nullptr;
        break;
      }
      relative -= segment.segmentSize;
    }
    if (i == w->numSegments) return nullptr;
  }
  if (offset % alignof(uint64_t)) return nullptr;
  if (w->winFlags & MCCL_WIN_GIN_ONLY) {
    if (w->localBase == nullptr) return nullptr;
    return (uint64_t*)(w->localBase + offset);
  }
  return (uint64_t*)mcclGetLocalPointer(w, offset);
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetLsaPointer(mcclWindow_t w, size_t offset, int peer) {
  if (mccl::utility::loadConst(&w->winFlags) & MCCL_WIN_GIN_ONLY) return nullptr;
  char* base = mccl::utility::loadConst(&w->lsaFlatBase);
  uint32_t stride4G = mccl::utility::loadConst(&w->stride4G);
  int i = peer;
  return (void*)(mccl::utility::add4G(base, i*stride4G) + offset);
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetPeerPointer(mcclWindow_t w, size_t offset, int peer) {
  if (mccl::utility::loadConst(&w->winFlags) & MCCL_WIN_GIN_ONLY) return nullptr;
  char* base = mccl::utility::loadConst(&w->lsaFlatBase);
  uint32_t stride4G = mccl::utility::loadConst(&w->stride4G);
  int worldRank = mccl::utility::loadConst(&w->worldRank);
  int lsaRank = mccl::utility::loadConst(&w->lsaRank);
  int i = lsaRank + (peer - worldRank);
  return (void*)(mccl::utility::add4G(base, i*stride4G) + offset);
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetPeerPointer(mcclWindow_t w, size_t offset, mcclTeam tm, int peer) {
  if (mccl::utility::loadConst(&w->winFlags) & MCCL_WIN_GIN_ONLY) return nullptr;
  char* base = mccl::utility::loadConst(&w->lsaFlatBase);
  uint32_t stride4G = mccl::utility::loadConst(&w->stride4G);
  int lsaRank = mccl::utility::loadConst(&w->lsaRank);
  int i = lsaRank + (peer - tm.rank)*tm.stride;
  return (void*)(mccl::utility::add4G(base, i*stride4G) + offset);
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetMultimemPointer(mcclWindow_t w, size_t offset, mcclMultimemHandle mm) {
  if (mccl::utility::loadConst(&w->winFlags) & MCCL_WIN_GIN_ONLY) return nullptr;
  void* ptr = mm.mcBasePtr;
  ptr = reinterpret_cast<char(*)[4096]>(ptr) + mccl::utility::loadConst(&w->mcOffset4K);
  return (void*)((char*)ptr + offset);
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetLsaMultimemPointer(mcclWindow_t w, size_t offset, mcclDevComm const& comm) {
  return mcclGetMultimemPointer(w, offset, comm.lsaMultimem);
}
#endif

#ifdef __MUSACC__
template<typename Coop>
MCCL_DEVICE_INLINE mcclWindow_t mcclFindWindow(Coop coop, mcclDevComm const& comm, void const *ptr) {
  using mccl::utility::loadConst;
  auto coalesced = mcclCoopCoalesced(coop);
  mcclDevCommWindowTable* t = comm.windowTable;
  while (true) {
    bool found = false;
    int index = coalesced.thread_rank();
    #pragma unroll 1
    while (index < 32) {
      uintptr_t uptr = reinterpret_cast<uintptr_t>(ptr);
      mcclDevCommWindowTable::Entry e = loadConst(&t->entries[index]);
      if ((e.base != 0) && (e.size != 0) && (e.window != 0)) {
        if (uptr - uintptr_t(e.base) < uintptr_t(e.size)) {
          found = true;
          break;
        }
      }
      index += coalesced.size();
    }
    uint32_t mask = __ballot_sync(mcclCoopGetLaneMask(coalesced), found);
    if (mask != 0) {
      int source = __popc(mask-1);
      index = __shfl_sync(mcclCoopGetLaneMask(coalesced), index, source);
      return loadConst(&t->entries[index].window);
    }
    t = loadConst(&t->next);
  }
}
#endif

MCCL_HOST_DEVICE_INLINE size_t mcclGetResourceBufferOffset(mcclDevResourceHandle_t h) {
  return ((size_t)h)*128;
}

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetResourceBufferLocalPointer(mcclDevComm const& comm, mcclDevResourceHandle h) {
  void* lsaFlatBase = comm.resourceWindow_inlined.lsaFlatBase;
  uint32_t stride4G = comm.resourceWindow_inlined.stride4G;
  void* local = mccl::utility::add4G(lsaFlatBase, comm.lsaRank*stride4G);
  return (void*)(reinterpret_cast<char(*)[128]>(local) + h);
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetResourceBufferLsaPointer(mcclDevComm const& comm, mcclDevResourceHandle h, int peer) {
  int r = peer;
  void* lsaFlatBase = comm.resourceWindow_inlined.lsaFlatBase;
  uint32_t stride4G = comm.resourceWindow_inlined.stride4G;
  void* local = mccl::utility::add4G(lsaFlatBase, r*stride4G);
  return (void*)(reinterpret_cast<char(*)[128]>(local) + h);
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetResourceBufferPeerPointer(mcclDevComm const& comm, mcclDevResourceHandle h, mcclTeam team, int peer) {
  int r = comm.lsaRank + (peer - team.rank)*team.stride;
  void* lsaFlatBase = comm.resourceWindow_inlined.lsaFlatBase;
  uint32_t stride4G = comm.resourceWindow_inlined.stride4G;
  void* local = mccl::utility::add4G(lsaFlatBase, r*stride4G);
  return (void*)(reinterpret_cast<char(*)[128]>(local) + h);
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetResourceBufferMultimemPointer(mcclDevComm const& comm, mcclDevResourceHandle h, mcclMultimemHandle mm) {
  void* ptr = mm.mcBasePtr;
  ptr = reinterpret_cast<char(*)[4096]>(ptr) + comm.resourceWindow_inlined.mcOffset4K;
  ptr = reinterpret_cast<char(*)[128]>(ptr) + h;
  return ptr;
}
#endif

#ifdef __MUSACC__
MCCL_DEVICE_INLINE void* mcclGetResourceBufferLsaMultimemPointer(mcclDevComm const& comm, mcclDevResourceHandle h) {
  return mcclGetResourceBufferMultimemPointer(comm, h, comm.lsaMultimem);
}
#endif

#ifdef __MUSACC__
template<>
MCCL_HOST_DEVICE_INLINE constexpr mcclSymPtr<char>::mcclSymPtr(mcclWindow_t window, size_t offset):
  window(window), offset(offset) {
}
MCCL_DEVICE_INLINE mcclSymPtr<char> mcclGetResourceBuffer(mcclDevComm const& comm, mcclDevResourceHandle h) {
  return mcclSymPtr<char>(comm.resourceWindow, size_t(h)*128);
}
#endif

#endif
