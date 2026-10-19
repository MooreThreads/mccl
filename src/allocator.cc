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
#include "group.h"
#include "mttx.h"

MCCL_API(mcclResult_t, mcclMemAlloc, void **ptr, size_t size);
mcclResult_t  mcclMemAlloc(void **ptr, size_t size) {
  MCCL_MTTX3_FUNC_RANGE;
  mcclResult_t ret = mcclSuccess;

#if MUSART_VERSION >= 40310
  size_t memGran = 0;
  MUdevice currentDev;
  MUmemAllocationProp memprop = {};
  MUmemAccessDesc accessDesc = {};
  MUmemGenericAllocationHandle handle = (MUmemGenericAllocationHandle)-1;
  int musaDev;
  int flag;
  int dcnt;

  if (ptr == NULL || size == 0) goto fallback;

  if (mcclMusaLibraryInit() != mcclSuccess) goto fallback;

  MUSACHECK(musaGetDevice(&musaDev));
  MUCHECK(muDeviceGet(&currentDev, musaDev));

  if (mcclMuMemEnable() || mcclMuMemSupported) {
    size_t handleSize = size;
    int requestedHandleTypes = MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    // Query device to see if FABRIC handle support is available
    flag = 0;
    (void) MUPFN(muDeviceGetAttribute(&flag, MU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, currentDev));
    if (flag) requestedHandleTypes |= MU_MEM_HANDLE_TYPE_FABRIC;
    memprop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
    memprop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    memprop.requestedHandleTypes = (MUmemAllocationHandleType) requestedHandleTypes;
    memprop.location.id = currentDev;
    // Query device to see if RDMA support is available
    flag = 0;
    MUCHECK(muDeviceGetAttribute(&flag, MU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_MUSA_VMM_SUPPORTED, currentDev));
    if (flag) memprop.allocFlags.gpuDirectRDMACapable = 1;
    MUCHECK(muMemGetAllocationGranularity(&memGran, &memprop, MU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    MUSACHECK(musaGetDeviceCount(&dcnt));
    ALIGN_SIZE(handleSize, memGran);

    if (requestedHandleTypes & MU_MEM_HANDLE_TYPE_FABRIC) {
      /* First try muMemCreate() with FABRIC handle support and then remove if it fails */
      MUresult err = MUPFN(muMemCreate(&handle, handleSize, &memprop, 0));
      if (err == MUSA_ERROR_NOT_PERMITTED || err == MUSA_ERROR_NOT_SUPPORTED) {
        requestedHandleTypes &= ~MU_MEM_HANDLE_TYPE_FABRIC;
        memprop.requestedHandleTypes = (MUmemAllocationHandleType) requestedHandleTypes;
        /* Allocate the physical memory on the device */
        MUCHECK(muMemCreate(&handle, handleSize, &memprop, 0));
      } else if (err != MUSA_SUCCESS) {
        // Catch and report any error from above
        MUCHECK(muMemCreate(&handle, handleSize, &memprop, 0));
      }
    } else {
      /* Allocate the physical memory on the device */
      MUCHECK(muMemCreate(&handle, handleSize, &memprop, 0));
    }
    /* Reserve a virtual address range */
    {
      MUresult err = MUPFN(muMemAddressReserve((MUdeviceptr*)ptr, handleSize, memGran, 0, 0));
      if (err != MUSA_SUCCESS) {
        INFO(MCCL_ALLOC,
             "mcclMemAlloc: muMemAddressReserve failed; devmem VMM unusable for this request "
             "(size=%zu handleSize=%zu gran=%zu handleTypes=0x%x err=%d), falling back to musaMalloc",
             size, handleSize, memGran, (unsigned)requestedHandleTypes, (int)err);
        MUPFN(muMemRelease(handle));
        goto fallback;
      }
    }
    /* Map the virtual address range to the physical allocation */
    {
      MUresult err = MUPFN(muMemMap((MUdeviceptr)*ptr, handleSize, 0, handle, 0));
      if (err != MUSA_SUCCESS) {
        INFO(MCCL_ALLOC,
             "mcclMemAlloc: muMemMap failed; devmem VMM unusable for this request "
             "(size=%zu handleSize=%zu gran=%zu handleTypes=0x%x err=%d), falling back to musaMalloc",
             size, handleSize, memGran, (unsigned)requestedHandleTypes, (int)err);
        MUPFN(muMemAddressFree((MUdeviceptr)*ptr, handleSize));
        MUPFN(muMemRelease(handle));
        *ptr = nullptr;
        goto fallback;
      }
    }
    /* Now allow RW access to the newly mapped memory */
    {
      bool currentDevAccess = false;
      for (int i = 0; i < dcnt; ++i) {
        int p2p = 0;
        if (i == musaDev || ((musaDeviceCanAccessPeer(&p2p, i, musaDev) == musaSuccess) && p2p)) {
          accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
          accessDesc.location.id = i;
          accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
          MUresult err = MUPFN(muMemSetAccess((MUdeviceptr)*ptr, handleSize, &accessDesc, 1));
          if (err != MUSA_SUCCESS) {
            const char *errStr = "unknown";
            (void)MUPFN(muGetErrorString(err, &errStr));
            INFO(MCCL_ALLOC, "muMemSetAccess failed for device %d: %s (%s), skipping",
                 i, errStr, (i == musaDev) ? "current device - falling back" : "peer device");
            if (i == musaDev) {
              // Cannot set access for current device: fall back to musaMalloc
              MUPFN(muMemUnmap((MUdeviceptr)*ptr, handleSize));
              MUPFN(muMemAddressFree((MUdeviceptr)*ptr, handleSize));
              MUPFN(muMemRelease(handle));
              *ptr = nullptr;
              goto fallback;
            }
            // For peer devices, non-fatal: they just won't have direct access
          } else if (i == musaDev) {
            currentDevAccess = true;
          }
        }
        if (0 == p2p && i != musaDev) INFO(MCCL_ALLOC, "P2P not supported between GPU%d and GPU%d", musaDev, i);
      }
      if (!currentDevAccess) {
        // Current device access was never set: fall back
        MUPFN(muMemUnmap((MUdeviceptr)*ptr, handleSize));
        MUPFN(muMemAddressFree((MUdeviceptr)*ptr, handleSize));
        MUPFN(muMemRelease(handle));
        *ptr = nullptr;
        goto fallback;
      }
    }
    goto exit;
  }

fallback:
#endif
  // Coverity is right to complain that we may pass a NULL ptr to musaMalloc.  That's deliberate though:
  // we want MUSA to return an error to the caller.
  // coverity[var_deref_model]
  MUSACHECKGOTO(musaMalloc(ptr, size), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

MCCL_API(mcclResult_t, mcclMemFree, void *ptr);
mcclResult_t  mcclMemFree(void *ptr) {
  MCCL_MTTX3_FUNC_RANGE;
  mcclResult_t ret = mcclSuccess;
  int saveDevice;

  if (musaGetDevice(&saveDevice) != musaSuccess) return mcclSuccess; // context destroyed
#if MUSART_VERSION >= 40310
  MUdevice ptrDev = 0;

  if (ptr == NULL) goto fallback;
  if (mcclMusaLibraryInit() != mcclSuccess) goto fallback;

  if (pfn_muPointerGetAttribute((void*)&ptrDev, MU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, (MUdeviceptr)ptr) != MUSA_SUCCESS) goto fallback;
  if (musaSetDevice((int)ptrDev) != musaSuccess) goto fallback;
  if (mcclMuMemEnable() || mcclMuMemSupported) {
    if (mcclMuMemFree(ptr) != mcclSuccess) {
      INFO(MCCL_ALLOC, "mcclMemFree: mcclMuMemFree failed (context may be destroyed), ignoring");
    }
    goto exit;
  }

fallback:
#endif
  if (musaFree(ptr) != musaSuccess) { INFO(MCCL_ALLOC, "mcclMemFree: musaFree failed (context may be destroyed), ignoring"); }

exit:
  musaSetDevice(saveDevice); // ignore error, context may be destroyed
  return ret;
}

////////////////////////////////////////////////////////////////////////////////
// mcclSpace:
//
// This datastructure "cuts" the line of non-negative integers into segments
// which alternate between "full" (allocated) and "empty" (not allocated). The
// cuts are sorted ascending. The segment after the last cut must be empty
// (the unallocated frontier). Knwoing this we can deduce whether the segment
// ending at cut[i] is full or empty with this formula:
//   isFull(i) = (i%2 != ncuts%2)

void mcclSpaceConstruct(struct mcclSpace* a) {
  memset(a, 0, sizeof(*a));
}

void mcclSpaceDestruct(struct mcclSpace* a) {
  free(a->cuts);
}

static void insertSegment(struct mcclSpace* a, int index, int64_t lo, int64_t hi) {
  // Insert space for two cuts in `a->cuts[]` before `index`.
  if (a->count + 2 > a->capacity) {
    a->capacity *= 2;
    if (a->capacity == 0) a->capacity = 16;
    int64_t* cuts1 = (int64_t*)malloc(a->capacity*sizeof(int64_t));
    for (int i=0; i < index; i++) cuts1[i] = a->cuts[i];
    for (int i=index; i < a->count; i++) cuts1[i+2] = a->cuts[i];
    free(a->cuts);
    a->cuts = cuts1;
  } else {
    for (int i=a->count-1; index <= i; i--) a->cuts[i+2] = a->cuts[i];
  }
  a->cuts[index+0] = lo;
  a->cuts[index+1] = hi;
  a->count += 2;

  // Filter pairs of adjacent repeated values from cuts[]. Since these mark
  // boundaries where segments transition between full<->empty, dropping such a
  // pair fuses two adjacent segments together. Examples:
  //   [1,2,3,3,4] -> [1,2,4]
  //   [1,2,3,3,3,4] -> [1,2,3,4] // have to leave one 3 because its a full<->empty transition
  //   [1,2,3,3,3,3,4] -> [1,2,4]
  // Leading zeros don't have to be in pairs, they are always dropped:
  //   [0,1,2] -> [1,2]
  //   [0,0,1,2] -> [1,2]
  int r = index, w = index; // Read and write cursors.
  int64_t prev = r==0 ? 0 : a->cuts[r-1];
  while (r < a->count) {
    int64_t cur = a->cuts[r++];
    a->cuts[w++] = cur;
    if (prev == cur) { // Repeated value is an empty segment which can be deleted.
      // Erase last two cuts or just one if we're at the start.
      w -= w==1 ? 1 : 2;
      // Zeros can only occur at the beginning (due to being sorted). We want to
      // drop any number of zeros, but only even numbers of other repeated values.
      // So set to zero here, which will make prev=0, thus if next value is zero
      // it will be dropped but if its not zero then it will need to begin a new
      // pair to be dropped.
      cur = 0;
    }
    prev = cur;
  }
  a->count = w;
}

mcclResult_t mcclSpaceAlloc(
    struct mcclSpace* a, int64_t limit, int64_t size, int align,
    int64_t* outOffset
  ) {
  // When allocating we try to locate the first empty segment which can hold
  // the allocation and move its lower cut upward.
  int i = a->count%2; // First empty segment ends at cuts[i]
  size_t off;
  while (i <= a->count) {
    size_t lo = i == 0 ? 0 : a->cuts[i-1];
    size_t hi = i == a->count ? limit : a->cuts[i];
    off = alignUp(lo, align);
    if (off + size <= hi) {
      *outOffset = off;
      if (i == 0 || off + size == hi) { // Slow path required.
        insertSegment(a, i, off, off+size);
      } else { // We can just append to the end of a full segment.
        a->cuts[i-1] = off + size;
      }
      return mcclSuccess;
    }
    i += 2; // Next empty segment
  }
  WARN("Allocation failed. No suitable space found to accommodate size=0x%lx within limit=0x%lx", (long)size, (long)limit);
  return mcclInternalError;
}

mcclResult_t mcclSpaceFree(struct mcclSpace* a, int64_t offset, int64_t size) {
  if (a->count == 0 || a->cuts[a->count-1] <= offset) {
    WARN("No allocation found at offset=0x%lx", (long)offset);
    return mcclInternalError;
  }

  // This could be binary search, but since allocate is linear there's no point.
  int i = 1 - a->count%2; // First full segment ends at cuts[i]
  while (a->cuts[i] <= offset) i += 2;

  int64_t lo = i==0 ? 0 : a->cuts[i-1];
  int64_t hi = a->cuts[i];

  if (offset < lo || hi < offset + size) {
    WARN("Given size=0x%lx extends beyond allocation.", (long)size);
    return mcclInternalError;
  }

  // First try the two fast cases which just shrink a segment from one side.
  if (i != 0 && lo == offset && offset + size != hi) {
    a->cuts[i-1] = offset + size; // Bring bottom up.
  } else if (lo != offset && offset + size == hi) {
    a->cuts[i] = offset; // Bring top down.
  } else { // Slow path.
    insertSegment(a, i, offset, offset+size);
  }
  return mcclSuccess;
}

////////////////////////////////////////////////////////////////////////////////
// mcclShadowPool:

struct mcclShadowPage { // A contiguous block of (at most) 64 objects
  struct mcclShadowPage* next;
  int objSize;
  uint64_t freeMask;
  void* devObjs;
};
struct mcclShadowObject {
  struct mcclShadowObject* next;
  void* devObj;
  void* hostObj;
  struct mcclShadowPage* page; // null if not allocated in page but directly in MUSA mempool.
};

void mcclShadowPoolConstruct(struct mcclShadowPool* pool) {
  pool->hbits = 0;
  pool->count = 0;
  pool->table = nullptr;
  pool->pages = nullptr;
}

mcclResult_t mcclShadowPoolDestruct(struct mcclShadowPool* pool) {
  if (pool->hbits != 0) {
    musaStream_t stream;
    MUSACHECK(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking));

    if (pool->count != 0) {
      for (int i=0; i < 1<<pool->hbits; i++) {
        struct mcclShadowObject* obj = pool->table[i];
        while (obj != nullptr) {
          struct mcclShadowPage* page = obj->page;
          if (page != nullptr) {
            if (page->freeMask == 0) { // Put full pages back into page list.
              page->freeMask = 1;
              page->next = pool->pages;
              pool->pages = page;
            }
          } else {
            musaFree(obj->devObj);
          }
          struct mcclShadowObject* next = obj->next;
          free(obj);
          obj = next;
        }
      }
    }
    free(pool->table);

    while (pool->pages != nullptr) {
      musaFree(pool->pages->devObjs);
      struct mcclShadowPage* next = pool->pages->next;
      free(pool->pages);
      pool->pages = next;
    }

    musaStreamSynchronize(stream);
    musaStreamDestroy(stream);
    musaMemPoolDestroy(pool->memPool);
  }
  return mcclSuccess;
}

static int hashBucket(int hbits, void* devObj) {
  uintptr_t h = reinterpret_cast<uintptr_t>(devObj);
  h ^= h>>32;
  h *= 0x9e3779b97f4a7c13;
  return (uint64_t)h >> (64-hbits);
}

static void hashInsert(struct mcclShadowPool* pool, struct mcclShadowObject* obj) {
  int b = hashBucket(pool->hbits, obj->devObj);
  obj->next = pool->table[b];
  pool->table[b] = obj;
}

mcclResult_t mcclShadowPoolAlloc(
    struct mcclShadowPool* pool, size_t size, void** outDevObj, void** outHostObj,
    musaStream_t stream
  ) {
  if (size == 0) {
    if (outDevObj) *outDevObj = nullptr;
    if (outHostObj) *outHostObj = nullptr;
    return mcclSuccess;
  }

  int hbits = pool->hbits;
  if (hbits == 0) {
    musaMemPoolProps props = {};
    props.allocType = musaMemAllocationTypePinned;
    props.handleTypes = musaMemHandleTypeNone;
    props.location.type = musaMemLocationTypeDevice;
    musaGetDevice(&props.location.id);
    MUSACHECK(musaMemPoolCreate(&pool->memPool, &props));

    pool->hbits = hbits = 4;
    pool->table = (struct mcclShadowObject**)malloc(sizeof(struct mcclShadowObject*)<<hbits);
    for (int i=0; i < 1<<hbits; i++) pool->table[i] = nullptr;
  }

  // Check for hash table size increase before inserting. Maintain 2:1 object:bucket ratio.
  if (pool->count+1 > 2<<hbits) {
    struct mcclShadowObject** table0 = pool->table;
    struct mcclShadowObject** table1 = (struct mcclShadowObject**)malloc(sizeof(struct mcclShadowObject*)<<(hbits+1));
    pool->table = table1;
    pool->hbits = hbits+1;
    for (int i1=0; i1 < 2<<hbits; i1++) table1[i1] = nullptr;
    for (int i0=0; i0 < 1<<hbits; i0++) {
      struct mcclShadowObject* obj = table0[i0];
      while (obj) {
        struct mcclShadowObject* next = obj->next;
        hashInsert(pool, obj);
        obj = next;
      }
    }
    hbits += 1; // match pool->hbits
    free(table0);
  }

  struct mcclShadowPage* page;
  void *devObj;
  if ((64<<10)/size >= 3) {
    int shift = std::max<int>(0, (int)log2Down(size) + 1 - 4);
    int pageObjSize = ((size + (1<<shift)-1)>>shift)<<shift;
    struct mcclShadowPage** pagePtr = &pool->pages;
    while (true) {
      page = *pagePtr;
      if (page == nullptr) {
        size_t pageSize = std::min<size_t>(64<<10, 64*pageObjSize);
        page = (struct mcclShadowPage*)malloc(sizeof(struct mcclShadowPage));
        page->objSize = pageObjSize;
        page->freeMask = uint64_t(-1)>>(64 - pageSize/pageObjSize);
        page->next = pool->pages;
        pool->pages = page;
        MUSACHECK(musaMallocFromPoolAsync(&page->devObjs, pageSize, pool->memPool, stream));
        MUSACHECK(musaMemsetAsync(page->devObjs, 0, pageSize, stream));
        // fall through...
      }
      if (page->objSize == pageObjSize) {
        int slot = popFirstOneBit(&page->freeMask);
        devObj = (char*)page->devObjs + slot*pageObjSize;
        if (page->freeMask == 0) *pagePtr = page->next; // Remove full page from list.
        break;
      }
      pagePtr = &page->next;
    }
  } else {
    page = nullptr;
    MUSACHECK(musaMallocFromPoolAsync(&devObj, size, pool->memPool, stream));
    MUSACHECK(musaMemsetAsync(devObj, 0, size, stream));
  }

  struct mcclShadowObject* obj = (struct mcclShadowObject*)malloc(
    sizeof(struct mcclShadowObject) + /*padding=*/alignof(max_align_t)-1 + size
  );
  obj->page = page;
  obj->devObj = devObj;
  obj->hostObj = alignUp((char*)(obj+1), alignof(max_align_t));
  memset(obj->hostObj, 0, size);
  hashInsert(pool, obj);
  pool->count += 1;
  if (outDevObj) *outDevObj = devObj;
  if (outHostObj) *outHostObj = obj->hostObj;
  return mcclSuccess;
}

mcclResult_t mcclShadowPoolFree(struct mcclShadowPool* pool, void* devObj, musaStream_t stream) {
  if (devObj == nullptr) return mcclSuccess;

  int b = hashBucket(pool->hbits, devObj);
  struct mcclShadowObject** pobj = &pool->table[b];
  while (true) {
    if (*pobj == nullptr) {
      WARN("Device object does not exist in shadow pool.");
      return mcclInternalError;
    }
    if ((*pobj)->devObj == devObj) break;
    pobj = &(*pobj)->next;
  }
  struct mcclShadowObject* obj = *pobj;
  *pobj = obj->next;
  if (obj->page != nullptr) {
    if (obj->page->freeMask == 0) {
      obj->page->next = pool->pages;
      pool->pages = obj->page;
    }
    int slot = ((char*)obj->devObj - (char*)obj->page->devObjs)/obj->page->objSize;
    obj->page->freeMask |= uint64_t(1)<<slot;
  } else {
    musaFree(devObj);
  }
  free(obj);
  pool->count -= 1;
  return mcclSuccess;
}

mcclResult_t mcclShadowPoolToHost(struct mcclShadowPool* pool, void* devObj, void** hostObj) {
  if (devObj == nullptr) {
    *hostObj = nullptr;
    return mcclSuccess;
  }

  int b = hashBucket(pool->hbits, devObj);
  struct mcclShadowObject* obj = pool->table[b];
  while (true) {
    if (obj == nullptr) {
      WARN("Device object does not exist in shadow pool.");
      return mcclInternalError;
    }
    if (obj->devObj == devObj) break;
    obj = obj->next;
  }
  *hostObj = obj->hostObj;
  return mcclSuccess;
}
