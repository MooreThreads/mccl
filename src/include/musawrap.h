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

#ifndef MCCL_MUSAWRAP_H_
#define MCCL_MUSAWRAP_H_

#include <musa.h>
#include <musa_runtime.h>
#include "checks.h"
typedef MUresult(MUSAAPI* PFN_muMemGetHandleForAddressRange_v11070)(void* handle, MUdeviceptr dptr, size_t size, MUmemRangeHandleType handleType, unsigned long long flags);

// Is muMem API usage enabled
extern int mcclMuMemEnable();
extern int mcclMuMemHostEnable();
// Returns non-zero only when MCCL_MUMEM_ENABLE is explicitly set >= 1.
// Unlike mcclMuMemEnable(), auto-detect (-2) returns 0 here.
// Used to gate P2P transport muMem paths independently of CE support.
extern int mcclMuMemExplicitEnable();
extern int mcclMuMemSupported;
// Called when a CE communicator (CTAPolicy=ZERO) is initialized.
// Auto-enables muMem for this process if hardware supports it, so the CE
// path works without requiring MCCL_MUMEM_ENABLE=1.
extern void mcclMuMemForceForCe();

#if MUSART_VERSION >= 39330
#include <musaTypedefs.h>

// Handle type used for muMemCreate()
extern MUmemAllocationHandleType mcclMuMemHandleType;

#endif

#define MUPFN(symbol) pfn_##symbol

// Check MUSA PFN driver calls
#define MUCHECKNOPFN(cmd) do {				      \
    MUresult err = cmd;				      \
    if( err != MUSA_SUCCESS ) {				      \
      const char *errStr;				      \
      (void) pfn_muGetErrorString(err, &errStr);	      \
      WARN("Musa failure %d '%s'", err, errStr);	      \
      return mcclUnhandledMusaError;			      \
    }							      \
} while(false)
#define MUCHECK(cmd) do {				      \
    MUresult err = pfn_##cmd;				      \
    if( err != MUSA_SUCCESS ) {				      \
      const char *errStr;				      \
      (void) pfn_muGetErrorString(err, &errStr);	      \
      WARN("Musa failure %d '%s'", err, errStr);	      \
      return mcclUnhandledMusaError;			      \
    }							      \
} while(false)

#define MUCALL(cmd) do {				      \
    pfn_##cmd;				                \
} while(false)

#define MUCHECKGOTONOPFN(cmd, res, label) do {		      \
    MUresult err = cmd;				      \
    if( err != MUSA_SUCCESS ) {				      \
      const char *errStr;				      \
      (void) pfn_muGetErrorString(err, &errStr);	      \
      WARN("Musa failure %d '%s'", err, errStr);	      \
      res = mcclUnhandledMusaError;			      \
      goto label;					      \
    }							      \
} while(false)
#define MUCHECKGOTO(cmd, res, label) do {		      \
    MUresult err = pfn_##cmd;				      \
    if( err != MUSA_SUCCESS ) {				      \
      const char *errStr;				      \
      (void) pfn_muGetErrorString(err, &errStr);	      \
      WARN("Musa failure %d '%s'", err, errStr);	      \
      res = mcclUnhandledMusaError;			      \
      goto label;					      \
    }							      \
} while(false)

// Report failure but clear error and continue
#define MUCHECKIGNORE(cmd) do {						\
    MUresult err = pfn_##cmd;						\
    if( err != MUSA_SUCCESS ) {						\
      const char *errStr;						\
      (void) pfn_muGetErrorString(err, &errStr);			\
      INFO(MCCL_ALL,"%s:%d Musa failure %d '%s'", __FILE__, __LINE__, err, errStr); \
    }									\
} while(false)

#define MUCHECKTHREAD(cmd, args) do {					\
    MUresult err = pfn_##cmd;						\
    if (err != MUSA_SUCCESS) {						\
      INFO(MCCL_INIT,"%s:%d -> %d [Async thread]", __FILE__, __LINE__, err); \
      args->ret = mcclUnhandledMusaError;				\
      return args;							\
    }									\
} while(0)

#define DECLARE_MUSA_PFN_EXTERN(symbol,version) extern PFN_##symbol##_v##version pfn_##symbol

#if MUSART_VERSION >= 39330
/* MUSA Driver functions loaded with muGetProcAddress for versioning */
DECLARE_MUSA_PFN_EXTERN(muDeviceGet, 2000);
DECLARE_MUSA_PFN_EXTERN(muDeviceGetAttribute, 2000);
DECLARE_MUSA_PFN_EXTERN(muGetErrorString, 6000);
DECLARE_MUSA_PFN_EXTERN(muGetErrorName, 6000);
DECLARE_MUSA_PFN_EXTERN(muMemGetAddressRange, 3020);
DECLARE_MUSA_PFN_EXTERN(muMemAlloc, 3020);
DECLARE_MUSA_PFN_EXTERN(muMemFree, 3020);
DECLARE_MUSA_PFN_EXTERN(muCtxCreate, 3020);
DECLARE_MUSA_PFN_EXTERN(muCtxDestroy, 4000);
DECLARE_MUSA_PFN_EXTERN(muCtxGetCurrent, 4000);
DECLARE_MUSA_PFN_EXTERN(muCtxSetCurrent, 4000);
DECLARE_MUSA_PFN_EXTERN(muCtxGetDevice, 2000);
DECLARE_MUSA_PFN_EXTERN(muPointerGetAttribute, 4000);
DECLARE_MUSA_PFN_EXTERN(muLaunchKernel, 4000);
#if MUSART_VERSION >= 39380
DECLARE_MUSA_PFN_EXTERN(muLaunchKernelEx, 11060);
#endif
// muMem API support
DECLARE_MUSA_PFN_EXTERN(muMemAddressReserve, 10020);
DECLARE_MUSA_PFN_EXTERN(muMemAddressFree, 10020);
DECLARE_MUSA_PFN_EXTERN(muMemCreate, 10020);
DECLARE_MUSA_PFN_EXTERN(muMemGetAllocationGranularity, 10020);
DECLARE_MUSA_PFN_EXTERN(muMemExportToShareableHandle, 10020);
DECLARE_MUSA_PFN_EXTERN(muMemImportFromShareableHandle, 10020);
DECLARE_MUSA_PFN_EXTERN(muMemMap, 10020);
DECLARE_MUSA_PFN_EXTERN(muMemRelease, 10020);
DECLARE_MUSA_PFN_EXTERN(muMemRetainAllocationHandle, 11000);
DECLARE_MUSA_PFN_EXTERN(muMemSetAccess, 10020);
DECLARE_MUSA_PFN_EXTERN(muMemUnmap, 10020);
DECLARE_MUSA_PFN_EXTERN(muMemGetAllocationPropertiesFromHandle, 10020);
#if MUSA_VERSION >= 39370
DECLARE_MUSA_PFN_EXTERN(muMemGetHandleForAddressRange, 11070); // DMA-BUF support
#endif
#if MUSA_VERSION >= 40310
/* MTSwitch Multicast support */
/*DECLARE_MUSA_PFN_EXTERN(muMulticastAddDevice, 12010);*/
/*DECLARE_MUSA_PFN_EXTERN(muMulticastBindMem, 12010);*/
/*DECLARE_MUSA_PFN_EXTERN(muMulticastBindAddr, 12010);*/
/*DECLARE_MUSA_PFN_EXTERN(muMulticastCreate, 12010);*/
/*DECLARE_MUSA_PFN_EXTERN(muMulticastGetGranularity, 12010);*/
/*DECLARE_MUSA_PFN_EXTERN(muMulticastUnbind, 12010);*/
#endif
/* Stream-MemOp support */
DECLARE_MUSA_PFN_EXTERN(muStreamBatchMemOp, 8000);
DECLARE_MUSA_PFN_EXTERN(muStreamWaitValue32, 8000);
DECLARE_MUSA_PFN_EXTERN(muStreamWaitValue64, 9000);
DECLARE_MUSA_PFN_EXTERN(muStreamWriteValue32, 8000);
DECLARE_MUSA_PFN_EXTERN(muStreamWriteValue64, 9000);
/* MUSA Graph API support */
DECLARE_MUSA_PFN_EXTERN(muGraphCreate, 10000);
DECLARE_MUSA_PFN_EXTERN(muGraphDestroy, 10000);
DECLARE_MUSA_PFN_EXTERN(muGraphInstantiate, 11000);
DECLARE_MUSA_PFN_EXTERN(muGraphExecDestroy, 10000);
DECLARE_MUSA_PFN_EXTERN(muGraphNodeSetEnabled, 11060);
DECLARE_MUSA_PFN_EXTERN(muGraphAddMemAtomicNode, 12000);
DECLARE_MUSA_PFN_EXTERN(muGraphAddMemAtomicValueNode, 12000);
DECLARE_MUSA_PFN_EXTERN(muGraphAddMemWaitWriteNode, 12000);
DECLARE_MUSA_PFN_EXTERN(muGraphAddMemTransferNode, 12000);
DECLARE_MUSA_PFN_EXTERN(muGraphExecMemAtomicNodeSetParams, 12000);
DECLARE_MUSA_PFN_EXTERN(muGraphExecMemWaitWriteNodeSetParams, 12000);
DECLARE_MUSA_PFN_EXTERN(muGraphExecMemTransferNodeSetParams, 12000);
/* muMemoryTransferBatchAsync: driver-level batch DMA for VMM peer addresses */
typedef MUresult(MUSAAPI* PFN_muMemoryTransferBatchAsync_v12000)(
    MUdeviceptr* dsts, MUdeviceptr* srcs, size_t* sizes, size_t count,
    MUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
    size_t* failIdx, MUstream hStream);
DECLARE_MUSA_PFN_EXTERN(muMemoryTransferBatchAsync, 12000);
#endif

mcclResult_t mcclMusaLibraryInit(void);
// Submit stream memory operations, adding explicit nodes during graph capture.
mcclResult_t mcclMusaStreamBatchMemOp(musaStream_t stream, unsigned int count,
                                    MUstreamBatchMemOpParams* params);

extern int mcclMusaDriverVersionCache;
extern bool mcclMusaLaunchBlocking; // initialized by mcclMusaLibraryInit()

inline mcclResult_t mcclMusaDriverVersion(int* driver) {
  int version = __atomic_load_n(&mcclMusaDriverVersionCache, __ATOMIC_RELAXED);
  if (version == -1) {
    MUSACHECK(musaDriverGetVersion(&version));
    __atomic_store_n(&mcclMusaDriverVersionCache, version, __ATOMIC_RELAXED);
  }
  *driver = version;
  return mcclSuccess;
}
#endif
