/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "alloc.h"
#include "mccl.h"
#include "debug.h"
#include "param.h"
#include "musawrap.h"
#include "musa_graph_compat.h"
#include <mutex>
#include <dlfcn.h>

// This env var (MCCL_MUMEM_ENABLE) toggles muMem API usage
// -1 = unset/auto (default), 0 = disabled, 1 = forced on, -2 = auto-detect
MCCL_PARAM(MuMemEnable, "MUMEM_ENABLE", -2);
MCCL_PARAM(MuMemHostEnable, "MUMEM_HOST_ENABLE", -1);
// Handle type used for muMemCreate()
MUmemAllocationHandleType mcclMuMemHandleType = MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

int mcclMuMemSupported = 0;
// Set to 1 when a CE communicator (CTAPolicy=ZERO) is initialized and
// hardware supports muMem.  Enables muMem for this process without requiring
// MCCL_MUMEM_ENABLE=1 from the user.
static int mcclMuMemCeForced = 0;

// Determine whether MUMEM & VMM RDMA is supported on this platform
int mcclIsMuMemSupported() {
#if MUSART_VERSION < 39330
  return 0;
#else
  MUdevice currentDev;
  int musaDev = -1;
  int musaDriverVersion = -1;
  int flag = 0;
  int hostNumaId = -1;
  bool hasCreatePfn = false;
  bool supported = false;
  mcclResult_t ret = mcclSuccess;
  MUSACHECKGOTO(musaDriverGetVersion(&musaDriverVersion), ret, error);
  if (musaDriverVersion < 12000) goto error;  // Need MUSA_VISIBLE_DEVICES support
  MUSACHECKGOTO(musaGetDevice(&musaDev), ret, error);
  hasCreatePfn = MUPFN(muMemCreate) != NULL;
  if (!hasCreatePfn) goto error;
  MUCHECKGOTO(muDeviceGet(&currentDev, musaDev), ret, error);
  // Query device to see if MUMEM VMM support is available.
  // Even if muMemCreate function pointer exists, the full VMM path
  // (muMemAddressReserve/muMemMap/muMemSetAccess/muMemRelease) must be
  // working. If the attribute reports 0, fall back to legacy IPC.
  MUCHECKGOTO(muDeviceGetAttribute(&flag, MU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, currentDev), ret, error);
  supported = flag != 0;
  // Host-side NUMA VMM is a separate capability: drivers in the field accept
  // HOST_NUMA muMemCreate but reject muMemMap, so it must never gate the
  // device-memory VMM decision.
  if (muDeviceGetAttribute(&hostNumaId, MU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, currentDev) != MUSA_SUCCESS) {
    hostNumaId = -1;
  }
  ret = supported ? mcclSuccess : mcclSystemError;
error:
  INFO(MCCL_ALLOC,
       "muMem devmem VMM probe: driverVersion=%d dev=%d createPfn=%d vmmAttr=%d hostNumaId=%d "
       "supported=%d ret=%d",
       musaDriverVersion, musaDev, (int)hasCreatePfn, flag, hostNumaId, (int)supported, (int)ret);
  return supported;
#endif
}

int mcclMuMemEnable() {
  // MCCL_MUMEM_ENABLE=-2 means auto-detect MUMEM support
  int param = mcclParamMuMemEnable();
  if (param > 0)  return 1;                              // explicit enable
  if (param == -2) return mcclMuMemSupported;           // full auto-detect
  if (param == 0)  return 0;                             // explicit disable
  // param == -1 (default, env var not set): enable only when CE collective
  // mode was requested via CTAPolicy=ZERO and hardware supports muMem.
  return __atomic_load_n(&mcclMuMemCeForced, __ATOMIC_RELAXED);
}

// Called at comm init time when CTAPolicy=ZERO.  If the hardware supports
// muMem (VMM), forces muMem on for this process so that mcclMemAlloc()
// creates peer-accessible VMM memory and symmetricSupport is enabled,
// without requiring the user to set MCCL_MUMEM_ENABLE=1.
void mcclMuMemForceForCe() {
  if (mcclMuMemSupported)
    __atomic_store_n(&mcclMuMemCeForced, 1, __ATOMIC_RELAXED);
}

int mcclMuMemExplicitEnable() {
  return mcclParamMuMemEnable() >= 1;
}

static int mcclMuMemHostEnabled = -1;

#if MUSART_VERSION >= 50200
static void mcclMuMemHostProbeFailed(const char* step, MUresult err) {
  const char* errStr = "unknown";
  if (MUPFN(muGetErrorString) != NULL) (void)MUPFN(muGetErrorString)(err, &errStr);
  INFO(MCCL_INIT, "muMem host allocations do not appear to be working at %s: %d '%s'; "
       "falling back to a /dev/shm/ based implementation. This could be due to the "
       "container runtime disabling NUMA support. To disable this warning, set "
       "MCCL_MUMEM_HOST_ENABLE=0", step, err, errStr);
}

static void mcclMuMemHostProbeCleanup(MUdeviceptr ptr, size_t size,
                                      MUmemGenericAllocationHandle handle,
                                      int addressMapped, int addressReserved,
                                      int handleCreated) {
  if (addressMapped) (void)MUPFN(muMemUnmap)(ptr, size);
  if (addressReserved) (void)MUPFN(muMemAddressFree)(ptr, size);
  if (handleCreated) (void)MUPFN(muMemRelease)(handle);
}

static int mcclMuMemHostAllocWorks(int musaDev, int cpuNumaNodeId) {
  if (MUPFN(muMemCreate) == NULL || MUPFN(muMemAddressReserve) == NULL ||
      MUPFN(muMemMap) == NULL || MUPFN(muMemSetAccess) == NULL ||
      MUPFN(muMemUnmap) == NULL || MUPFN(muMemAddressFree) == NULL ||
      MUPFN(muMemRelease) == NULL || MUPFN(muMemGetAllocationGranularity) == NULL) {
    INFO(MCCL_INIT, "muMem host allocations do not appear to be working: required "
         "driver entry point is unavailable; falling back to a /dev/shm/ based "
         "implementation. To disable this warning, set MCCL_MUMEM_HOST_ENABLE=0");
    return 0;
  }

  MUmemAllocationProp prop = {};
  MUmemAccessDesc accessDesc = {};
  MUmemGenericAllocationHandle handle;
  MUdeviceptr ptr = 0;
  size_t granularity = 0;
  size_t size = 1;
  int handleCreated = 0;
  int addressReserved = 0;
  int addressMapped = 0;
  MUresult err;

  prop.location.type = MU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = mcclMuMemHandleType;
  prop.location.id = cpuNumaNodeId;

  err = MUPFN(muMemGetAllocationGranularity)(&granularity, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM);
  if (err != MUSA_SUCCESS) {
    mcclMuMemHostProbeFailed("muMemGetAllocationGranularity", err);
    return 0;
  }
  if (granularity == 0) {
    mcclMuMemHostProbeFailed("muMemGetAllocationGranularity", MUSA_ERROR_INVALID_VALUE);
    return 0;
  }

  ALIGN_SIZE(size, granularity);

  err = MUPFN(muMemCreate)(&handle, size, &prop, 0);
  if (err != MUSA_SUCCESS) {
    mcclMuMemHostProbeFailed("muMemCreate", err);
    return 0;
  }
  handleCreated = 1;

  err = MUPFN(muMemAddressReserve)(&ptr, size, granularity, 0, 0);
  if (err != MUSA_SUCCESS) {
    mcclMuMemHostProbeFailed("muMemAddressReserve", err);
    goto fail;
  }
  addressReserved = 1;

  err = MUPFN(muMemMap)(ptr, size, 0, handle, 0);
  if (err != MUSA_SUCCESS) {
    mcclMuMemHostProbeFailed("muMemMap", err);
    goto fail;
  }
  addressMapped = 1;

  accessDesc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = musaDev;
  accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  err = MUPFN(muMemSetAccess)(ptr, size, &accessDesc, 1);
  if (err != MUSA_SUCCESS) {
    mcclMuMemHostProbeFailed("muMemSetAccess(device)", err);
    goto fail;
  }

  accessDesc.location.type = MU_MEM_LOCATION_TYPE_HOST_NUMA;
  accessDesc.location.id = cpuNumaNodeId;
  accessDesc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  err = MUPFN(muMemSetAccess)(ptr, size, &accessDesc, 1);
  if (err != MUSA_SUCCESS) {
    mcclMuMemHostProbeFailed("muMemSetAccess(host)", err);
    goto fail;
  }

  mcclMuMemHostProbeCleanup(ptr, size, handle, addressMapped, addressReserved, handleCreated);
  return 1;

fail:
  mcclMuMemHostProbeCleanup(ptr, size, handle, addressMapped, addressReserved, handleCreated);
  return 0;
}
#endif

int mcclMuMemHostEnable() {
  if (mcclMuMemHostEnabled != -1)
    return mcclMuMemHostEnabled;
#if MUSART_VERSION < 50200
  mcclMuMemHostEnabled = 0;
  return mcclMuMemHostEnabled;
#else
  mcclResult_t ret = mcclSuccess;
  int musaDriverVersion;
  int paramValue = -1;
  MUSACHECKGOTO(musaDriverGetVersion(&musaDriverVersion), ret, error);
  if (musaDriverVersion < 50200) {
    mcclMuMemHostEnabled = 0;
  }
  else {
    paramValue = mcclParamMuMemHostEnable();
    if (paramValue != -1)
      mcclMuMemHostEnabled = paramValue;
    else
      mcclMuMemHostEnabled = 1;
    if (mcclMuMemHostEnabled) {
      int musaDev;
      MUdevice currentDev;
      int cpuNumaNodeId = -1;
      MUSACHECK(musaGetDevice(&musaDev));
      MUCHECK(muDeviceGet(&currentDev, musaDev));
      MUCHECK(muDeviceGetAttribute(&cpuNumaNodeId, MU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, currentDev));
      if (cpuNumaNodeId < 0) cpuNumaNodeId = 0;
      // Verify the complete host VMM allocation path used by mcclMuMemHostAlloc().
      // Some runtimes can create the host allocation handle but fail later at map
      // or access setup, so probing only muMemCreate is not sufficient.
      if (!mcclMuMemHostAllocWorks(musaDev, cpuNumaNodeId)) mcclMuMemHostEnabled = 0;
    }
  }
  return mcclMuMemHostEnabled;
error:
  return (ret == mcclSuccess);
#endif
}

#define DECLARE_MUSA_PFN(symbol,version) PFN_##symbol##_v##version pfn_##symbol = nullptr

#if MUSART_VERSION >= 39330
/* MUSA Driver functions loaded with muGetProcAddress for versioning */
DECLARE_MUSA_PFN(muDeviceGet, 2000);
DECLARE_MUSA_PFN(muDeviceGetAttribute, 2000);
DECLARE_MUSA_PFN(muGetErrorString, 6000);
DECLARE_MUSA_PFN(muGetErrorName, 6000);
/* enqueue.cc */
DECLARE_MUSA_PFN(muMemGetAddressRange, 3020);
DECLARE_MUSA_PFN(muLaunchKernel, 4000);
#if MUSA_VERSION >= 39380
DECLARE_MUSA_PFN(muLaunchKernelEx, 11060);
#endif
/* proxy.cc */
// Keep the three-argument context-creation ABI for legacy lookups.
DECLARE_MUSA_PFN(muCtxCreate, 3020);
DECLARE_MUSA_PFN(muCtxDestroy, 4000);
DECLARE_MUSA_PFN(muCtxGetCurrent, 4000);
DECLARE_MUSA_PFN(muCtxSetCurrent, 4000);
DECLARE_MUSA_PFN(muCtxGetDevice, 2000);
/* muMem API support */
DECLARE_MUSA_PFN(muMemAlloc, 3020);
DECLARE_MUSA_PFN(muMemFree, 3020);
DECLARE_MUSA_PFN(muMemAddressReserve, 10020);
DECLARE_MUSA_PFN(muMemAddressFree, 10020);
DECLARE_MUSA_PFN(muMemCreate, 10020);
DECLARE_MUSA_PFN(muMemGetAllocationGranularity, 10020);
DECLARE_MUSA_PFN(muMemExportToShareableHandle, 10020);
DECLARE_MUSA_PFN(muMemImportFromShareableHandle, 10020);
DECLARE_MUSA_PFN(muMemMap, 10020);
DECLARE_MUSA_PFN(muMemRelease, 10020);
DECLARE_MUSA_PFN(muMemRetainAllocationHandle, 11000);
DECLARE_MUSA_PFN(muMemSetAccess, 10020);
DECLARE_MUSA_PFN(muMemUnmap, 10020);
DECLARE_MUSA_PFN(muMemGetAllocationPropertiesFromHandle, 10020);
/* mcclMemAlloc/Free */
DECLARE_MUSA_PFN(muPointerGetAttribute, 4000);
#if MUSA_VERSION >= 39370
/* transport/collNet.cc/net.cc*/
DECLARE_MUSA_PFN(muMemGetHandleForAddressRange, 11070); // DMA-BUF support
#endif
#if MUSA_VERSION >= 40310
/* MTSwitch Multicast support */
/*DECLARE_MUSA_PFN(muMulticastAddDevice, 12010);*/
/*DECLARE_MUSA_PFN(muMulticastBindMem, 12010);*/
/*DECLARE_MUSA_PFN(muMulticastBindAddr, 12010);*/
/*DECLARE_MUSA_PFN(muMulticastCreate, 12010);*/
/*DECLARE_MUSA_PFN(muMulticastGetGranularity, 12010);*/
/*DECLARE_MUSA_PFN(muMulticastUnbind, 12010);*/
#endif
/* Stream MemOp support */
DECLARE_MUSA_PFN(muStreamBatchMemOp, 8000);
DECLARE_MUSA_PFN(muStreamWaitValue32, 8000);
DECLARE_MUSA_PFN(muStreamWaitValue64, 9000);
DECLARE_MUSA_PFN(muStreamWriteValue32, 8000);
DECLARE_MUSA_PFN(muStreamWriteValue64, 9000);
/* MUSA Graph API support */
DECLARE_MUSA_PFN(muGraphCreate, 10000);
DECLARE_MUSA_PFN(muGraphDestroy, 10000);
DECLARE_MUSA_PFN(muGraphInstantiate, 11000);
DECLARE_MUSA_PFN(muGraphExecDestroy, 10000);
DECLARE_MUSA_PFN(muGraphNodeSetEnabled, 11060);
DECLARE_MUSA_PFN(muGraphAddMemAtomicNode, 12000);
DECLARE_MUSA_PFN(muGraphAddMemAtomicValueNode, 12000);
DECLARE_MUSA_PFN(muGraphAddMemWaitWriteNode, 12000);
DECLARE_MUSA_PFN(muGraphAddMemTransferNode, 12000);
DECLARE_MUSA_PFN(muGraphExecMemAtomicNodeSetParams, 12000);
DECLARE_MUSA_PFN(muGraphExecMemWaitWriteNodeSetParams, 12000);
DECLARE_MUSA_PFN(muGraphExecMemTransferNodeSetParams, 12000);
DECLARE_MUSA_PFN(muMemoryTransferBatchAsync, 12000);
#endif

#define MUSA_DRIVER_MIN_VERSION 11030

int mcclMusaDriverVersionCache = -1;
bool mcclMusaLaunchBlocking = false;

#if MUSART_VERSION >= 39330

#if MUSART_VERSION >= 41300
#define LOAD_SYM(symbol, version, ignore) do {                           \
    musaDriverEntryPointQueryResult driverStatus = musaDriverEntryPointSymbolNotFound; \
    res = musaGetDriverEntryPointByVersion(#symbol, (void **) (&pfn_##symbol), version, musaEnableDefault, &driverStatus); \
    if (res != musaSuccess || driverStatus != musaDriverEntryPointSuccess) { \
      if (!ignore) {                                                    \
        WARN("Retrieve %s version %d failed with %d status %d", #symbol, version, res, driverStatus); \
        return mcclSystemError; }                                       \
    } } while(0)
#elif MUSART_VERSION >= 40300
#define LOAD_SYM(symbol, version, ignore) do {                           \
    musaDriverEntryPointQueryResult driverStatus = musaDriverEntryPointSymbolNotFound; \
    res = musaGetDriverEntryPoint(#symbol, (void **) (&pfn_##symbol), musaEnableDefault, &driverStatus); \
    if (res != musaSuccess || driverStatus != musaDriverEntryPointSuccess) { \
      if (!ignore) {                                                    \
        WARN("Retrieve %s failed with %d status %d", #symbol, res, driverStatus); \
        return mcclSystemError; }                                       \
    } } while(0)
#else
#define LOAD_SYM(symbol, version, ignore) do {                           \
    res = musaGetDriverEntryPoint(#symbol, (void **) (&pfn_##symbol), musaEnableDefault); \
    if (res != musaSuccess) { \
      if (!ignore) {                                                    \
        WARN("Retrieve %s failed with %d", #symbol, res);               \
        return mcclSystemError; }                                       \
    } } while(0)
#endif

// Helper: open libmusa.so via dlopen (RTLD_NOLOAD first, then explicit load).
// Returns a handle suitable for dlsym; the caller must NOT dlclose it since
// the library is already loaded by the MUSA runtime.
static void* dlopen_libmusa() {
  void* h = dlopen("libmusa.so", RTLD_NOW | RTLD_NOLOAD);
  if (!h) h = dlopen("libmusa.so.5", RTLD_NOW | RTLD_NOLOAD);
  if (!h) h = dlopen("libmusa.so", RTLD_NOW | RTLD_GLOBAL);
  if (!h) h = dlopen("/usr/local/musa/lib/libmusa.so", RTLD_NOW | RTLD_GLOBAL);
  return h;
}

/*
  Load the MUSA symbols
 */
static mcclResult_t musaPfnFuncLoader(void) {

  musaError_t res;

#if MUSART_VERSION >= 50100
  // MUSART 5.1.0: All driver API versions updated to 50100
  LOAD_SYM(muGetErrorString, 50100, 0);
  LOAD_SYM(muGetErrorName, 50100, 0);
  LOAD_SYM(muDeviceGet, 50100, 0);
  LOAD_SYM(muDeviceGetAttribute, 50100, 0);
  LOAD_SYM(muMemGetAddressRange, 50100, 1);
  LOAD_SYM(muCtxCreate, 50100, 1);
  LOAD_SYM(muCtxDestroy, 50100, 1);
  LOAD_SYM(muCtxGetCurrent, 50100, 1);
  LOAD_SYM(muCtxSetCurrent, 50100, 1);
  LOAD_SYM(muCtxGetDevice, 50100, 1);
  LOAD_SYM(muLaunchKernel, 50100, 1);
#if MUSA_VERSION >= 39380
  LOAD_SYM(muLaunchKernelEx, 50100, 1);
#endif
/* muMem API support */
  LOAD_SYM(muMemAlloc, 50100, 0);
  LOAD_SYM(muMemFree, 50100, 0);
  LOAD_SYM(muMemAddressReserve, 50100, 1);
  LOAD_SYM(muMemAddressFree, 50100, 1);
  LOAD_SYM(muMemCreate, 50100, 1);
  LOAD_SYM(muMemGetAllocationGranularity, 50100, 1);
  LOAD_SYM(muMemExportToShareableHandle, 50100, 1);
  LOAD_SYM(muMemImportFromShareableHandle, 50100, 1);
  LOAD_SYM(muMemMap, 50100, 1);
  LOAD_SYM(muMemRelease, 50100, 1);
  LOAD_SYM(muMemRetainAllocationHandle, 50100, 1);
  LOAD_SYM(muMemSetAccess, 50100, 1);
  LOAD_SYM(muMemUnmap, 50100, 1);
  LOAD_SYM(muMemGetAllocationPropertiesFromHandle, 50100, 1);
/* mcclMemAlloc/Free */
  LOAD_SYM(muPointerGetAttribute, 50100, 1);
#if MUSA_VERSION >= 39370
  LOAD_SYM(muMemGetHandleForAddressRange, 50100, 1); // DMA-BUF support
#endif
#if MUSA_VERSION >= 40310
/* MTSwitch Multicast support */
/*  LOAD_SYM(muMulticastAddDevice, 50100, 1);*/
/*  LOAD_SYM(muMulticastBindMem, 50100, 1);*/
/*  LOAD_SYM(muMulticastBindAddr, 50100, 1);*/
/*  LOAD_SYM(muMulticastCreate, 50100, 1);*/
/*  LOAD_SYM(muMulticastGetGranularity, 50100, 1);*/
/*  LOAD_SYM(muMulticastUnbind, 50100, 1);*/
#endif
/* Stream MemOp support */
  // muStreamBatchMemOp was renamed to muStreamBatchMemOp_v2 in MUSA 5.1.0.
  // Try the original name first, then fall back to the _v2 name.
  LOAD_SYM(muStreamBatchMemOp, 50100, 1);
  if (pfn_muStreamBatchMemOp == nullptr) {
    // musaGetDriverEntryPointByVersion does not expose _v2 symbol names in MUSA 5.1.0.
    // Fall back to dlsym to load muStreamBatchMemOp_v2 directly.
    void* libmusa = dlopen_libmusa();
    if (libmusa != nullptr) {
      pfn_muStreamBatchMemOp = (PFN_muStreamBatchMemOp_v8000)dlsym(libmusa, "muStreamBatchMemOp_v2");
      if (pfn_muStreamBatchMemOp != nullptr)
        INFO(MCCL_INIT, "Loaded muStreamBatchMemOp via muStreamBatchMemOp_v2 fallback");
    }
  }
  LOAD_SYM(muStreamWaitValue32, 50100, 1);
  LOAD_SYM(muStreamWaitValue64, 50100, 1);
  LOAD_SYM(muStreamWriteValue32, 50100, 1);
  LOAD_SYM(muStreamWriteValue64, 50100, 1);
/* MUSA Graph API support */
  LOAD_SYM(muGraphCreate, 50100, 1);
  LOAD_SYM(muGraphDestroy, 50100, 1);
  LOAD_SYM(muGraphInstantiate, 50100, 1);
  LOAD_SYM(muGraphExecDestroy, 50100, 1);
  LOAD_SYM(muGraphNodeSetEnabled, 50100, 1);
  LOAD_SYM(muGraphAddMemAtomicNode, 50100, 1);
  LOAD_SYM(muGraphAddMemAtomicValueNode, 50100, 1);
  LOAD_SYM(muGraphAddMemWaitWriteNode, 50100, 1);
  LOAD_SYM(muGraphAddMemTransferNode, 50100, 1);
  LOAD_SYM(muGraphExecMemAtomicNodeSetParams, 50100, 1);
  LOAD_SYM(muGraphExecMemWaitWriteNodeSetParams, 50100, 1);
  LOAD_SYM(muGraphExecMemTransferNodeSetParams, 50100, 1);
  LOAD_SYM(muMemoryTransferBatchAsync, 50100, 1);
  if (pfn_muMemoryTransferBatchAsync == nullptr) {
    // musaGetDriverEntryPointByVersion cannot resolve muMemoryTransferBatchAsync in MUSA 5.1.0.
    // Fall back to dlsym.
    void* libmusa = dlopen_libmusa();
    if (libmusa != nullptr) {
      pfn_muMemoryTransferBatchAsync = (PFN_muMemoryTransferBatchAsync_v12000)dlsym(libmusa, "muMemoryTransferBatchAsync");
      if (pfn_muMemoryTransferBatchAsync != nullptr)
        INFO(MCCL_INIT, "Loaded muMemoryTransferBatchAsync via dlsym fallback");
    }
  }
#else
  // MUSART < 5.1.0: Use original version numbers
  LOAD_SYM(muGetErrorString, 6000, 0);
  LOAD_SYM(muGetErrorName, 6000, 0);
  LOAD_SYM(muDeviceGet, 2000, 0);
  LOAD_SYM(muDeviceGetAttribute, 2000, 0);
  LOAD_SYM(muMemGetAddressRange, 3020, 1);
  LOAD_SYM(muCtxCreate, 3020, 1);
  LOAD_SYM(muCtxDestroy, 4000, 1);
  LOAD_SYM(muCtxGetCurrent, 4000, 1);
  LOAD_SYM(muCtxSetCurrent, 4000, 1);
  LOAD_SYM(muCtxGetDevice, 2000, 1);
  LOAD_SYM(muLaunchKernel, 4000, 1);
#if MUSA_VERSION >= 39380
  LOAD_SYM(muLaunchKernelEx, 11060, 1);
#endif
/* muMem API support */
  LOAD_SYM(muMemAlloc, 3020, 0);
  LOAD_SYM(muMemFree, 3020, 0);
  LOAD_SYM(muMemAddressReserve, 10020, 1);
  LOAD_SYM(muMemAddressFree, 10020, 1);
  LOAD_SYM(muMemCreate, 10020, 1);
  LOAD_SYM(muMemGetAllocationGranularity, 10020, 1);
  LOAD_SYM(muMemExportToShareableHandle, 10020, 1);
  LOAD_SYM(muMemImportFromShareableHandle, 10020, 1);
  LOAD_SYM(muMemMap, 10020, 1);
  LOAD_SYM(muMemRelease, 10020, 1);
  LOAD_SYM(muMemRetainAllocationHandle, 11000, 1);
  LOAD_SYM(muMemSetAccess, 10020, 1);
  LOAD_SYM(muMemUnmap, 10020, 1);
  LOAD_SYM(muMemGetAllocationPropertiesFromHandle, 10020, 1);
/* mcclMemAlloc/Free */
  LOAD_SYM(muPointerGetAttribute, 4000, 1);
#if MUSA_VERSION >= 39370
  LOAD_SYM(muMemGetHandleForAddressRange, 11070, 1); // DMA-BUF support
#endif
#if MUSA_VERSION >= 40310
/* MTSwitch Multicast support */
/*  LOAD_SYM(muMulticastAddDevice, 12010, 1);*/
/*  LOAD_SYM(muMulticastBindMem, 12010, 1);*/
/*  LOAD_SYM(muMulticastBindAddr, 12010, 1);*/
/*  LOAD_SYM(muMulticastCreate, 12010, 1);*/
/*  LOAD_SYM(muMulticastGetGranularity, 12010, 1);*/
/*  LOAD_SYM(muMulticastUnbind, 12010, 1);*/
#endif
/* Stream MemOp support */
  LOAD_SYM(muStreamBatchMemOp, 8000, 1);
  LOAD_SYM(muStreamWaitValue32, 8000, 1);
  LOAD_SYM(muStreamWaitValue64, 9000, 1);
  LOAD_SYM(muStreamWriteValue32, 8000, 1);
  LOAD_SYM(muStreamWriteValue64, 9000, 1);
/* MUSA Graph API support */
  LOAD_SYM(muGraphCreate, 10000, 1);
  LOAD_SYM(muGraphDestroy, 10000, 1);
  LOAD_SYM(muGraphInstantiate, 11000, 1);
  LOAD_SYM(muGraphExecDestroy, 10000, 1);
  LOAD_SYM(muGraphNodeSetEnabled, 11060, 1);
  LOAD_SYM(muGraphAddMemAtomicNode, 12000, 1);
  LOAD_SYM(muGraphAddMemAtomicValueNode, 12000, 1);
  LOAD_SYM(muGraphAddMemWaitWriteNode, 12000, 1);
  LOAD_SYM(muGraphAddMemTransferNode, 12000, 1);
  LOAD_SYM(muGraphExecMemAtomicNodeSetParams, 12000, 1);
  LOAD_SYM(muGraphExecMemWaitWriteNodeSetParams, 12000, 1);
  LOAD_SYM(muGraphExecMemTransferNodeSetParams, 12000, 1);
  LOAD_SYM(muMemoryTransferBatchAsync, 12000, 1);
#endif
  return mcclSuccess;
}
#endif

static std::once_flag initOnceFlag;
static mcclResult_t initResult;

static void initOnceFunc() {
  do {
    const char* val = mcclGetEnv("MUSA_LAUNCH_BLOCKING");
    mcclMusaLaunchBlocking = val!=nullptr && val[0]!=0 && !(val[0]=='0' && val[1]==0);
  } while (0);

  mcclResult_t ret = mcclSuccess;
  int musaDev;
  int driverVersion;
  MUSACHECKGOTO(musaGetDevice(&musaDev), ret, error); // Initialize the driver

  MUSACHECKGOTO(musaDriverGetVersion(&driverVersion), ret, error);
  INFO(MCCL_INIT, "musaDriverVersion %d", driverVersion);

  if (driverVersion < MUSA_DRIVER_MIN_VERSION) {
    // WARN("MUSA Driver version found is %d. Minimum requirement is %d", driverVersion, MUSA_DRIVER_MIN_VERSION);
    // Silently ignore version check mismatch for backwards compatibility
    goto error;
  }

  #if MUSART_VERSION >= 39330
  if (musaPfnFuncLoader()) {
    WARN("MUSA some PFN functions not found in the library");
    goto error;
  }
  #endif

  // Determine whether we support the muMem APIs or not
  mcclMuMemSupported = mcclIsMuMemSupported();

  /* To use muMem* for host memory allocation, we need to create context on each visible device.
   * This is a workaround needed in MUSA 12.2 and MUSA 12.3 which is fixed in 12.4. */
  if (mcclMuMemSupported && mcclMuMemHostEnable() && 12020 <= driverVersion && driverVersion <= 40330) {
    int deviceCnt, saveDevice;
    musaGetDevice(&saveDevice);
    musaGetDeviceCount(&deviceCnt);
    for (int i = 0; i < deviceCnt; ++i) {
      musaSetDevice(i);
      musaFree(NULL);
    }
    musaSetDevice(saveDevice);
  }
  initResult = ret;
  return;
error:
  initResult = mcclSystemError;
  return;
}

mcclResult_t mcclMusaLibraryInit() {
  std::call_once(initOnceFlag, initOnceFunc);
  return initResult;
}

mcclResult_t mcclMusaStreamBatchMemOp(musaStream_t stream, unsigned int count,
                                    MUstreamBatchMemOpParams* params) {
  musaStreamCaptureStatus status;
  MUSACHECK(musaStreamIsCapturing(stream, &status));
  if (status == musaStreamCaptureStatusInvalidated) return mcclInvalidUsage;
  // The driver API accepts at most 255 operations per batch.
  for (unsigned int offset = 0; offset < count; offset += 255) {
    unsigned int batch = count - offset < 255 ? count - offset : 255;
    if (status == musaStreamCaptureStatusNone) {
      MUCHECK(muStreamBatchMemOp(stream, batch, params + offset, 0));
    } else {
#if MUSART_VERSION >= 50100
      // MUSA 5.3 executes muStreamBatchMemOp immediately even during capture.
      // Explicit graph nodes preserve the stream dependencies and replay semantics.
      static auto addBatchNode = []() {
        void* lib = dlopen_libmusa();
        return lib ? reinterpret_cast<decltype(&muGraphAddBatchMemOpNode)>(
            dlsym(lib, "muGraphAddBatchMemOpNode")) : nullptr;
      }();
      if (!addBatchNode) {
        WARN("RMA graph capture requires muGraphAddBatchMemOpNode");
        return mcclInvalidUsage;
      }
      musaGraph_t graph;
      const musaGraphNode_t* deps;
      size_t nDeps;
      MUSACHECK(mcclStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, &nDeps));
      MUcontext context;
      MUCHECK(muCtxGetCurrent(&context));
      MUSA_BATCH_MEM_OP_NODE_PARAMS nodeParams = {context, batch, params + offset, 0};
      MUgraphNode node;
      MUCHECKNOPFN(addBatchNode(&node, (MUgraph)graph, (const MUgraphNode*)deps, nDeps, &nodeParams));
      musaGraphNode_t runtimeNode = (musaGraphNode_t)node;
      MUSACHECK(mcclStreamUpdateCaptureDependencies(stream, &runtimeNode, 1, musaStreamSetCaptureDependencies));
#else
      WARN("RMA graph capture requires MUSA batch memory graph nodes");
      return mcclInvalidUsage;
#endif
    }
  }
  return mcclSuccess;
}
