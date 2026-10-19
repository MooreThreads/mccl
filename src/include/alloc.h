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

#ifndef MCCL_ALLOC_H_
#define MCCL_ALLOC_H_

#include "mccl.h"
#include "checks.h"
#include "bitops.h"
#include "utils.h"
#include "p2p.h"
#include "fake_wa.h"
#include <sys/mman.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

#if MUSART_VERSION >= 39330
#include <musa.h>
#include "musawrap.h"
#endif

uint64_t clockNano(); // from utils.h with which we have a circular dependency

template<typename T>
constexpr size_t mcclSizeOfT() { return sizeof(T); }
template<>
constexpr size_t mcclSizeOfT<void>() { return 1; }

#if MUSART_VERSION >= 50200

static inline mcclResult_t mcclMuMemHostAlloc(void** ptr, MUmemGenericAllocationHandle *handlep, size_t size) {
  mcclResult_t result = mcclSuccess;
  size_t granularity = 0;
  MUdevice currentDev;
  MUmemAllocationProp prop = {};
  MUmemAccessDesc accessDesc = {};
  MUmemGenericAllocationHandle handle;
  int musaDev;
  int cpuNumaNodeId = -1;
  MUmemAllocationHandleType type = mcclMuMemHandleType;

  MUSACHECK(musaGetDevice(&musaDev));
  MUCHECK(muDeviceGet(&currentDev, musaDev));
  MUCHECK(muDeviceGetAttribute(&cpuNumaNodeId, MU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, currentDev));
  if (cpuNumaNodeId < 0) cpuNumaNodeId = 0;
  prop.location.type = MU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = type; // So it can be exported
  prop.location.id = cpuNumaNodeId;
  MUCHECK(muMemGetAllocationGranularity(&granularity, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE(size, granularity);
  /* Allocate the physical memory on the device */
  MUCHECK(muMemCreate(&handle, size, &prop, 0));
  /* Reserve a virtual address range */
  MUCHECK(muMemAddressReserve((MUdeviceptr*)ptr, size, granularity, 0, 0));
  /* Map the virtual address range to the physical allocation */
  MUCHECK(muMemMap((MUdeviceptr)*ptr, size, 0, handle, 0));
  /* Now allow RW access to the newly mapped memory for local GPU */
  accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = musaDev;
  accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  MUCHECK(muMemSetAccess((MUdeviceptr)*ptr, size, &accessDesc, 1));

  /* Now allow RW access to the newly mapped memory from the CPU */
  accessDesc.location.type = MU_MEM_LOCATION_TYPE_HOST_NUMA;
  accessDesc.location.id = cpuNumaNodeId;
  accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  MUCHECK(muMemSetAccess((MUdeviceptr)*ptr, size, &accessDesc, 1));

  if (handlep) *handlep = handle;
  INFO(MCCL_ALLOC, "MUMEM Host Alloc Size %zi pointer %p handle %llx numa %d dev %d granularity %ld", size, *ptr, handle, cpuNumaNodeId, musaDev, granularity);
  return result;
}

static inline mcclResult_t mcclMuMemHostFree(void* ptr) {
  if (ptr == NULL) return mcclSuccess;
  mcclResult_t result = mcclSuccess;
  MUmemGenericAllocationHandle handle;
  size_t size = 0;
  MUCHECK(muMemRetainAllocationHandle(&handle, ptr));
  MUCHECK(muMemRelease(handle));
  MUCHECK(muMemGetAddressRange(NULL, &size, (MUdeviceptr)ptr));
  TRACE(MCCL_ALLOC, "MUMEM Host Free Size %zi pointer %p handle 0x%llx", size, ptr, handle);
  MUCHECK(muMemUnmap((MUdeviceptr)ptr, size));
  MUCHECK(muMemRelease(handle));
  MUCHECK(muMemAddressFree((MUdeviceptr)ptr, size));
  return result;
}

#else /* MUSART_VERSION >= 50200 */

static inline mcclResult_t mcclMuMemHostAlloc(void** ptr, void* handlep, size_t size) {
  WARN("MUMEM Host is not supported prior to MUSA 5.2");
  return mcclInternalError;
}

static inline mcclResult_t mcclMuMemHostFree(void* ptr) {
  WARN("MUMEM Host is not supported prior to MUSA 5.2");
  return mcclInternalError;
}

#endif  /* MUSART_VERSION >= 40320 */

template <typename T>
mcclResult_t mcclMusaHostCallocDebug(T** ptr, size_t nelem, const char *filefunc, int line) {
  mcclResult_t result = mcclSuccess;
  musaStreamCaptureMode mode = musaStreamCaptureModeRelaxed;
  *ptr = nullptr;
  MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
  if (nelem > 0) {
    MUSACHECKGOTO(musaHostAlloc(ptr, nelem*mcclSizeOfT<T>(), musaHostAllocMapped), result, finish);
    memset(*ptr, 0, nelem*mcclSizeOfT<T>());
  }
finish:
  MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr && nelem > 0) WARN("Failed to MUSA host alloc %ld bytes", nelem*mcclSizeOfT<T>());
  INFO(MCCL_ALLOC, "%s:%d Musa Host Alloc Size %ld pointer %p", filefunc, line, nelem*mcclSizeOfT<T>(), *ptr);
  return result;
}

static inline mcclResult_t mcclMusaHostFree(void* ptr) {
  MUSACHECK(musaFreeHost(ptr));
  return mcclSuccess;
}

#define mcclMusaHostCalloc(...) mcclMusaHostCallocDebug(__VA_ARGS__, __FILE__, __LINE__)

template <typename T>
static inline mcclResult_t mcclCpuAccessibleHostCallocDebug(T** ptr, T** devPtr, size_t nelem,
                                                            const char *filefunc, int line) {
  if (mcclMuMemHostEnable()) {
    MCCLCHECK(mcclMuMemHostAlloc((void**)ptr, NULL, nelem * mcclSizeOfT<T>()));
    memset((void*)*ptr, 0, nelem * mcclSizeOfT<T>());
    *devPtr = *ptr;
  } else {
    MCCLCHECK(mcclMusaHostCallocDebug(ptr, nelem, filefunc, line));
    MUSACHECK(musaHostGetDevicePointer((void**)devPtr, *ptr, 0));
  }
  return mcclSuccess;
}

static inline mcclResult_t mcclCpuAccessibleHostFree(void* ptr) {
  if (ptr == nullptr) return mcclSuccess;
  if (mcclMuMemHostEnable()) {
    MCCLCHECK(mcclMuMemHostFree(ptr));
  } else {
    MCCLCHECK(mcclMusaHostFree(ptr));
  }
  return mcclSuccess;
}

#define mcclCpuAccessibleHostCalloc(...) mcclCpuAccessibleHostCallocDebug(__VA_ARGS__, __FILE__, __LINE__)

template <typename T>
mcclResult_t mcclCallocDebug(T** ptr, size_t nelem, const char *filefunc, int line) {
  if (nelem > 0) {
    T* p = (T*)malloc(nelem*mcclSizeOfT<T>());
    if (p == NULL) {
      MCCL_ERROR_EVENT(MCCL_DOMAIN_MEMORY,
                       "host allocation failed bytes=%zu elements=%zu element_size=%zu caller=%s:%d",
                       nelem*mcclSizeOfT<T>(), nelem, mcclSizeOfT<T>(), filefunc, line);
      return mcclSystemError;
    }
    //INFO(MCCL_ALLOC, "%s:%d malloc Size %ld pointer %p", filefunc, line, nelem*mcclSizeOfT<T>(), p);
    memset(p, 0, nelem*mcclSizeOfT<T>());
    *ptr = p;
  } else {
    *ptr = NULL;
  }
  return mcclSuccess;
}
#define mcclCalloc(...) mcclCallocDebug(__VA_ARGS__, __FILE__, __LINE__)

template <typename T>
mcclResult_t mcclRealloc(T** ptr, size_t oldNelem, size_t nelem) {
  T* oldp = *ptr;
  if (nelem < oldNelem || (oldp == NULL && oldNelem > 0)) return mcclInternalError;
  if (nelem == oldNelem) return mcclSuccess;

  T* p = (T*)malloc(nelem*mcclSizeOfT<T>());
  if (p == NULL) {
    MCCL_ERROR_EVENT(MCCL_DOMAIN_MEMORY,
                     "host reallocation failed old_elements=%zu new_elements=%zu old_bytes=%zu new_bytes=%zu",
                     oldNelem, nelem, oldNelem*mcclSizeOfT<T>(), nelem*mcclSizeOfT<T>());
    return mcclSystemError;
  }
  if (oldp && oldNelem) memcpy(p, oldp, oldNelem * mcclSizeOfT<T>());
  if (oldp) free(oldp);
  memset(p+oldNelem, 0, (nelem-oldNelem)*mcclSizeOfT<T>());
  *ptr = (T*)p;
  INFO(MCCL_ALLOC, "Mem Realloc old size %ld, new size %ld pointer %p", oldNelem*mcclSizeOfT<T>(), nelem*mcclSizeOfT<T>(), *ptr);
  return mcclSuccess;
}

#if MUSART_VERSION >= 39330

#include <musa.h>
#include "musawrap.h"

// mcclMuMemAllocAddr takes memory handle and size and returns the mapped address pointer
static inline mcclResult_t mcclMuMemAllocAddr(void **ptr, MUmemGenericAllocationHandle *handleIn, size_t size) {
  mcclResult_t result = mcclSuccess;
  size_t granularity = 0;
  MUmemAllocationProp prop = {};
  MUmemAccessDesc accessDesc = {};
  int musaDev;
  MUSACHECK(musaGetDevice(&musaDev));
  MUCHECK(muMemGetAllocationPropertiesFromHandle(&prop, *handleIn));
  MUCHECK(muMemGetAllocationGranularity(&granularity, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE(size, granularity);
  /* Reserve a virtual address range */
  MUCHECK(muMemAddressReserve((MUdeviceptr *)ptr, size, granularity, 0, 0));
  /* Map the virtual address range to the physical allocation */
  MUCHECK(muMemMap((MUdeviceptr)*ptr, size, 0, *handleIn, 0));
  /* Now allow RW access to the newly mapped memory */
  accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = musaDev;
  accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  MUCHECK(muMemSetAccess((MUdeviceptr)*ptr, size, &accessDesc, 1));
  TRACE(MCCL_ALLOC, "MuMem Map Size %zu pointer %p handle %llx", size, *ptr, *handleIn);
  return result;
}

static inline mcclResult_t mcclMuMemFreeAddr(void *ptr) {
  if (ptr == NULL) return mcclSuccess;
  mcclResult_t result = mcclSuccess;
  size_t size = 0;
  MUCHECK(muMemGetAddressRange(NULL, &size, (MUdeviceptr)ptr));
  MUCHECK(muMemUnmap((MUdeviceptr)ptr, size));
  MUCHECK(muMemAddressFree((MUdeviceptr)ptr, size));
  return result;
}

static inline mcclResult_t mcclMuMemAlloc(void **ptr, MUmemGenericAllocationHandle *handlep, MUmemAllocationHandleType type, size_t size) {
  mcclResult_t result = mcclSuccess;
  size_t granularity = 0;
  MUdevice currentDev;
  MUmemAllocationProp prop = {};
  MUmemAccessDesc accessDesc = {};
  MUmemGenericAllocationHandle handle;
  int musaDev;
  int flag = 0;
  MUSACHECK(musaGetDevice(&musaDev));
  MUCHECK(muDeviceGet(&currentDev, musaDev));
  prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  prop.requestedHandleTypes = type;
  prop.location.id = currentDev;
  // Query device to see if RDMA support is available
  MUCHECK(muDeviceGetAttribute(&flag, MU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_MUSA_VMM_SUPPORTED, currentDev));
  if (flag) prop.allocFlags.gpuDirectRDMACapable = 1;
  MUCHECK(muMemGetAllocationGranularity(&granularity, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE(size, granularity);
  /* Allocate the physical memory on the device */
  MUCHECK(muMemCreate(&handle, size, &prop, 0));
  /* Reserve a virtual address range */
  MUCHECK(muMemAddressReserve((MUdeviceptr *)ptr, size, granularity, 0, 0));
  /* Map the virtual address range to the physical allocation */
  MUCHECK(muMemMap((MUdeviceptr)*ptr, size, 0, handle, 0));
  /* Now allow RW access to the newly mapped memory */
  accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = currentDev;
  accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  MUCHECK(muMemSetAccess((MUdeviceptr)*ptr, size, &accessDesc, 1));
  if (handlep) *handlep = handle;
  TRACE(MCCL_ALLOC, "MuMem Alloc Size %zu pointer %p handle %llx", size, *ptr, handle);
  return result;
}

static inline mcclResult_t mcclMuMemFree(void *ptr) {
  if (ptr == NULL) return mcclSuccess;
  mcclResult_t result = mcclSuccess;
  MUmemGenericAllocationHandle handle;
  size_t size = 0;
  MUCHECK(muMemRetainAllocationHandle(&handle, ptr));
  MUCHECK(muMemRelease(handle));
  MUCHECK(muMemGetAddressRange(NULL, &size, (MUdeviceptr)ptr));
  TRACE(MCCL_ALLOC, "MuMem Free Size %zu pointer %p handle 0x%llx", size, ptr, handle);
  MUCHECK(muMemUnmap((MUdeviceptr)ptr, size));
  MUCHECK(muMemRelease(handle));
  MUCHECK(muMemAddressFree((MUdeviceptr)ptr, size));
  return result;
}

#else

extern int mcclMuMemEnable();

static inline mcclResult_t mcclMuMemAlloc(void **ptr, void *handlep, int type, size_t size) {
  WARN("MUMEM not supported prior to MUSA 11.3");
  return mcclInternalError;
}
static inline mcclResult_t mcclMuMemFree(void *ptr) {
  WARN("MUMEM not supported prior to MUSA 11.3");
  return mcclInternalError;
}

static inline mcclResult_t mcclMuMemAllocAddr(void **ptr, MUmemGenericAllocationHandle *handleIn, size_t size) {
  WARN("MUMEM not supported prior to MUSA 11.3");
  return mcclInternalError;
}

static inline mcclResult_t mcclMuMemFreeAddr(void *ptr) {
  WARN("MUMEM not supported prior to MUSA 11.3");
  return mcclInternalError;
}
#endif

template <typename T>
mcclResult_t mcclMusaMallocDebug(T** ptr, size_t nelem, const char *filefunc, int line) {
  mcclResult_t result = mcclSuccess;
  *ptr = nullptr;
  if (nelem > 0) {
    // mcclMusaMalloc always uses musaMalloc (not muMem VMM), regardless of
    // mcclMuMemEnable(). Use mcclMemAlloc() for peer-accessible VMM memory.
      // if (mcclMuMemEnable()) {
      // MCCLCHECKGOTO(mcclMuMemAlloc((void **)ptr, NULL, mcclMuMemHandleType, nelem*mcclSizeOfT<T>()), result, finish);
      // } else {
      //   MUSACHECKGOTO(musaMalloc(ptr, nelem*mcclSizeOfT<T>()), result, finish);
      // }

    MUSACHECKGOTO(musaMalloc(ptr, nelem*mcclSizeOfT<T>()), result, finish);
  }
finish:
  if (*ptr == nullptr && nelem > 0) WARN("Failed to MUSA malloc %ld bytes", nelem*mcclSizeOfT<T>());
  INFO(MCCL_ALLOC, "%s:%d Musa Alloc Size %ld pointer %p", filefunc, line, nelem*mcclSizeOfT<T>(), *ptr);
  return result;
}
#define mcclMusaMalloc(...) mcclMusaMallocDebug(__VA_ARGS__, __FILE__, __LINE__)

template <typename T>
mcclResult_t mcclMusaCallocDebug(T** ptr, size_t nelem, const char *filefunc, int line) {
  mcclResult_t result = mcclSuccess;
   musaStreamCaptureMode mode = musaStreamCaptureModeRelaxed;
  *ptr = nullptr;
    MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
  if (nelem > 0) {
    // Need a side stream so as not to interfere with graph capture.
    musaStream_t stream;
    MUSACHECK(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking));
    // mcclMusaCalloc always uses musaMalloc (not muMem VMM).
    // if (mcclMuMemEnable()) {
    //   MCCLCHECKGOTO(mcclMuMemAlloc((void **)ptr, NULL, mcclMuMemHandleType, nelem*mcclSizeOfT<T>()), result, finish);
    // } else {
    //   MUSACHECKGOTO(musaMalloc(ptr, nelem*mcclSizeOfT<T>()), result, finish);
    // }

    MUSACHECKGOTO(musaMalloc(ptr, nelem*mcclSizeOfT<T>()), result, finish);
    MUSACHECKGOTO(musaMemsetAsync(*ptr, 0, nelem*mcclSizeOfT<T>(), stream), result, finish);
    MUSACHECKGOTO(musaStreamSynchronize(stream), result, finish);
    MUSACHECKGOTO(musaStreamDestroy(stream), result, finish);
  }
finish:
  MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr && nelem > 0) WARN("Failed to MUSA calloc %ld bytes", nelem*mcclSizeOfT<T>());
  INFO(MCCL_ALLOC, "%s:%d Musa Alloc Size %ld pointer %p", filefunc, line, nelem*mcclSizeOfT<T>(), *ptr);
  return result;
}
#define mcclMusaCalloc(...) mcclMusaCallocDebug(__VA_ARGS__, __FILE__, __LINE__)

template <typename T>
mcclResult_t mcclMusaCallocAsyncDebug(T** ptr, size_t nelem, musaStream_t stream, const char *filefunc, int line) {
  mcclResult_t result = mcclSuccess;
  *ptr = nullptr;
  if (nelem > 0) {
    // mcclMusaCallocAsync always uses musaMalloc (not muMem VMM).
    //     if (mcclMuMemEnable()) {
    //   MCCLCHECKGOTO(mcclMuMemAlloc((void **)ptr, NULL, mcclMuMemHandleType, nelem*mcclSizeOfT<T>()), result, finish);
    // } else {
    //   MUSACHECKGOTO(musaMalloc(ptr, nelem*mcclSizeOfT<T>()), result, finish);
    // }

    MUSACHECKGOTO(musaMalloc(ptr, nelem*mcclSizeOfT<T>()), result, finish);
    MUSACHECKGOTO(musaMemsetAsync(*ptr, 0, nelem*mcclSizeOfT<T>(), stream), result, finish);
  }
finish:
  if (*ptr == nullptr && nelem > 0) WARN("Failed to MUSA calloc async %ld bytes", nelem*mcclSizeOfT<T>());
  INFO(MCCL_ALLOC, "%s:%d Musa Alloc Size %ld pointer %p", filefunc, line, nelem*mcclSizeOfT<T>(), *ptr);
  return result;
}
#define mcclMusaCallocAsync(...) mcclMusaCallocAsyncDebug(__VA_ARGS__, __FILE__, __LINE__)

template <typename T>
mcclResult_t mcclMusaMemcpy(T* dst, T* src, size_t nelem) {
  mcclResult_t result = mcclSuccess;
  musaStreamCaptureMode mode = musaStreamCaptureModeRelaxed;
  MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
  // Need a side stream so as not to interfere with graph capture.
  musaStream_t stream;
  MUSACHECKGOTO(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking), result, finish);
  MCCLCHECKGOTO(mcclMusaMemcpyAsync(dst, src, nelem, stream), result, finish);
  MUSACHECKGOTO(musaStreamSynchronize(stream), result, finish);
  MUSACHECKGOTO(musaStreamDestroy(stream), result, finish);
finish:
  MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T>
mcclResult_t mcclMusaMemcpyAsync(T* dst, T* src, size_t nelem, musaStream_t stream) {
  mcclResult_t result = mcclSuccess;
  musaStreamCaptureMode mode = musaStreamCaptureModeRelaxed;
  MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
  MUSACHECKGOTO(musaMemcpyAsync(dst, src, nelem*mcclSizeOfT<T>(), musaMemcpyDefault, stream), result, finish);
finish:
  MUSACHECK(musaThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T>
mcclResult_t mcclMusaFree(T* ptr) {
  mcclResult_t result = mcclSuccess;
  TRACE(MCCL_ALLOC, "Musa Free pointer %p", ptr);
  // mcclMusaFree always corresponds to mcclMusaMalloc (musaMalloc path).
  // Must NOT use mcclMuMemFree here regardless of mcclMuMemEnable() state.
  //   if (mcclMuMemEnable()) {
  //   MCCLCHECKGOTO(mcclMuMemFree((void *)ptr), result, finish);
  // } else {
  //   MUSACHECKGOTO(musaFree(ptr), result, finish);
  // }
  MUSACHECKGOTO(musaFree(ptr), result, finish);
finish:
  return result;
}

// Allocate memory to be potentially ibv_reg_mr'd. This needs to be
// allocated on separate pages as those pages will be marked DONTFORK
// and if they are shared, that could cause a crash in a child process
inline mcclResult_t mcclIbMallocDebug(void** ptr, size_t size, const char *filefunc, int line) {
  if (size > 0) {
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size < 0) return mcclSystemError;
    void* p;
    int size_aligned = ROUNDUP(size, page_size);
    int ret = posix_memalign(&p, page_size, size_aligned);
    if (ret != 0) return mcclSystemError;
    memset(p, 0, size);
    *ptr = p;
  } else {
    *ptr = NULL;
  }
  INFO(MCCL_ALLOC, "%s:%d Ib Alloc Size %ld pointer %p", filefunc, line, size, *ptr);
  return mcclSuccess;
}
#define mcclIbMalloc(...) mcclIbMallocDebug(__VA_ARGS__, __FILE__, __LINE__)

#endif
