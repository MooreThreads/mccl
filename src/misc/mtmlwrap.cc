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

#include "mtmlwrap.h"
#include "checks.h"
#include "debug.h"

#include <initializer_list>
#include <memory>
#include <mutex>

int mcclMtmlDeviceCount = 0;
mcclMtmlDeviceInfo mcclMtmlDevices[mcclMtmlMaxDevices];
mcclMtmlDevicePairInfo mcclMtmlDevicePairs[mcclMtmlMaxDevices][mcclMtmlMaxDevices];

#if MCCL_MTML_DIRECT
  #define MCCL_MTML_FN(name, rettype, arglist) constexpr rettype(*pfn_##name)arglist = name;
#else
  #include <dlfcn.h>
  #define MCCL_MTML_FN(name, rettype, arglist) rettype(*pfn_##name)arglist = nullptr;
#endif

namespace {
  MCCL_MTML_FN(mtmlInit, mtmlReturn_t, (MtmlLibrary**))
  MCCL_MTML_FN(mtmlInit_v2, mtmlReturn_t, (MtmlLibrary**))
  MCCL_MTML_FN(mtmlShutdown, mtmlReturn_t, ())
  // MCCL_MTML_FN(mtmlDeviceGetCount, mtmlReturn_t, (unsigned int*))
  // MCCL_MTML_FN(mtmlDeviceGetCount_v2, mtmlReturn_t, (unsigned int*))
  MCCL_MTML_FN(mtmlDeviceGetHandleByPciBusId, mtmlReturn_t, (const MtmlLibrary*, const char* pciBusId, mtmlDevice_t* device))
  // MCCL_MTML_FN(mtmlDeviceGetHandleByIndex, mtmlReturn_t, (unsigned int index, mtmlDevice_t *device))
  MCCL_MTML_FN(mtmlDeviceGetIndex, mtmlReturn_t, (const mtmlDevice_t device, unsigned int* index))
  MCCL_MTML_FN(mtmlErrorString, char const*, (mtmlReturn_t r))
  MCCL_MTML_FN(mtmlDeviceGetMtLinkState, mtmlReturn_t, (mtmlDevice_t device, unsigned int link, mtmlEnableState_t *isActive))
  // MCCL_MTML_FN(mtmlDeviceGetMtLinkRemotePciInfo, mtmlReturn_t, (mtmlDevice_t device, unsigned int link, mtmlPciInfo_t *pci))
  MCCL_MTML_FN(mtmlDeviceGetMtLinkRemoteDevice, mtmlReturn_t, (const mtmlDevice_t device, unsigned int link, mtmlDevice_t* dev))
  MCCL_MTML_FN(mtmlDeviceGetPciInfo, mtmlReturn_t, (const mtmlDevice_t device, mtmlPciInfo_t* pci))
  MCCL_MTML_FN(mtmlDeviceGetMtLinkCapability, mtmlReturn_t, (mtmlDevice_t device, unsigned int link, mtmlMtLinkCapability_t capability, unsigned int *capResult))
  MCCL_MTML_FN(mtmlDeviceGetMusaComputeCapability, mtmlReturn_t, (mtmlDevice_t device, int* major, int* minor))
  MCCL_MTML_FN(mtmlDeviceGetP2PStatus, mtmlReturn_t, (mtmlDevice_t device1, mtmlDevice_t device2, mtmlGpuP2PCapsIndex_t p2pIndex, mtmlGpuP2PStatus_t* p2pStatus))
  MCCL_MTML_FN(mtmlDeviceGetFieldValues, mtmlReturn_t, (mtmlDevice_t device, int valuesCount, mtmlFieldValue_t *values))
  // MNMTL support
  MCCL_MTML_FN(mtmlDeviceGetGpuFabricInfoV, mtmlReturn_t, (mtmlDevice_t device, mtmlGpuFabricInfoV_t *gpuFabricInfo))
  MCCL_MTML_FN(mtmlDeviceGetPlatformInfo, mtmlReturn_t, (mtmlDevice_t device, mtmlPlatformInfo_t *platfromInfo))
  // CC support
  MCCL_MTML_FN(mtmlSystemGetConfComputeState, mtmlReturn_t, (mtmlConfComputeSystemState_t *state));
  MCCL_MTML_FN(mtmlSystemGetConfComputeSettings, mtmlReturn_t, (mtmlSystemConfComputeSettings_t *setting));

#if !MCCL_MTML_DIRECT
  void* mtmlLibHandle = nullptr;

  // MTML Next reserves the version field and has its own return-code enum.
  struct MtmlxGpuFabricInfo {
    unsigned int version;
    unsigned char clusterUuid[MTML_GPU_FABRIC_UUID_LEN];
    int status;
    unsigned int cliqueId;
    unsigned char state;
    unsigned int healthMask;
  };
  static_assert(sizeof(MtmlxGpuFabricInfo) == 36, "Unexpected MTML Next FabricInfo ABI");

  // Called with the MTML lock held. Keep the Next API reference for process
  // lifetime, like the legacy MTML reference.
  mcclResult_t getMtmlxFabricInfo(const char* pciBusId, mtmlGpuFabricInfoV_t* info) {
    using Init = int (*)();
    using GetHandle = int (*)(const char*, MtmlDevice**);
    using GetFabricInfo = int (*)(MtmlDevice*, MtmlxGpuFabricInfo*);
    if (mtmlLibHandle == nullptr || pciBusId == nullptr) return mcclInternalError;
    static const auto init = reinterpret_cast<Init>(dlsym(mtmlLibHandle, "mtmlxInit_v2"));
    static const auto getHandle = reinterpret_cast<GetHandle>(dlsym(mtmlLibHandle, "mtmlxDeviceGetHandleByPciBusId_v2"));
    static const auto getFabricInfo = reinterpret_cast<GetFabricInfo>(dlsym(mtmlLibHandle, "mtmlxDeviceGetGpuFabricInfoV"));
    if (init == nullptr || getHandle == nullptr || getFabricInfo == nullptr) return mcclInternalError;

    static bool nextInitialized = false;
    if (!nextInitialized) {
      if (init() != 0) return mcclSystemError;
      nextInitialized = true;
    }
    MtmlDevice* nextDevice = nullptr;
    if (getHandle(pciBusId, &nextDevice) != 0) return mcclSystemError;
    MtmlxGpuFabricInfo fabric = {};
    if (getFabricInfo(nextDevice, &fabric) != 0) return mcclSystemError;
    if (fabric.state == MTML_GPU_FABRIC_STATE_COMPLETED && fabric.status != 0) return mcclSystemError;

    *info = {};
    info->version = mtmlGpuFabricInfo_v2;
    info->state = fabric.state;
    if (fabric.state == MTML_GPU_FABRIC_STATE_COMPLETED) {
      memcpy(info->clusterUuid, fabric.clusterUuid, sizeof(info->clusterUuid));
      info->cliqueId = fabric.cliqueId;
      info->healthMask = fabric.healthMask;
    }
    return mcclSuccess;
  }
#endif

  std::mutex lock; // MTML has had some thread safety bugs
  bool initialized = false;
  thread_local bool threadInitialized = false;
  mcclResult_t initResult;

  union mtmlCCInfoInternal {
    mtmlConfComputeSystemState_t settingV12020;
    mtmlSystemConfComputeSettings_t settingV12040;
  };
}

mcclResult_t mcclMtmlEnsureInitialized(MtmlLibrary** mtmlLib) {
  // Optimization to avoid repeatedly grabbing the lock when we only want to
  // read from the global tables.
  if (threadInitialized) return initResult;
  threadInitialized = true;

  std::lock_guard<std::mutex> locked(lock);

  if (initialized) return initResult;
  initialized = true;

  #if !MCCL_MTML_DIRECT
  if (pfn_mtmlInit == nullptr) {
    void *libhandle = dlopen("libmtml.so", RTLD_NOW);
    if (libhandle == nullptr) {
      MCCL_ERROR_EVENT(MCCL_DOMAIN_FILESYSTEM,
                       "MTML library load failed domain=filesystem library=%s",
                       "libmtml.so");
      initResult = mcclSystemError;
      return initResult;
    }

    mtmlLibHandle = libhandle;

    struct Symbol { void **ppfn; char const *name; };
    std::initializer_list<Symbol> symbols = {
      {(void**)&pfn_mtmlInit, "mtmlLibraryInit"},
      // {(void**)&pfn_mtmlInit_v2, "mtmlLibraryInit"},
      {(void**)&pfn_mtmlShutdown, "mtmlLibraryShutDown"},
      // {(void**)&pfn_mtmlDeviceGetCount, "mtmlDeviceGetCount"},
      // {(void**)&pfn_mtmlDeviceGetCount_v2, "mtmlDeviceGetCount_v2"},
      {(void**)&pfn_mtmlDeviceGetHandleByPciBusId, "mtmlLibraryInitDeviceByPciSbdf"},
      // {(void**)&pfn_mtmlDeviceGetHandleByIndex, "mtmlDeviceGetHandleByIndex"},
      {(void**)&pfn_mtmlDeviceGetIndex, "mtmlDeviceGetIndex"},
      {(void**)&pfn_mtmlErrorString, "mtmlErrorString"},
      {(void**)&pfn_mtmlDeviceGetMtLinkState, "mtmlDeviceGetMtLinkState"},
      {(void**)&pfn_mtmlDeviceGetMtLinkRemoteDevice, "mtmlDeviceGetMtLinkRemoteDevice"},
      {(void**)&pfn_mtmlDeviceGetPciInfo, "mtmlDeviceGetPciInfo"},
      {(void**)&pfn_mtmlDeviceGetMtLinkCapability, "mtmlDeviceGetMtLinkCapStatus"},
      {(void**)&pfn_mtmlDeviceGetMusaComputeCapability, "mtmlDeviceGetMusaComputeCapability"},
      {(void**)&pfn_mtmlDeviceGetP2PStatus, "mtmlDeviceGetP2PStatus"},
      // {(void**)&pfn_mtmlDeviceGetFieldValues, "mtmlDeviceGetFieldValues"},
      // MNMTL support
      // {(void**)&pfn_mtmlDeviceGetGpuFabricInfoV, "mtmlDeviceGetGpuFabricInfoV"},
      // {(void**)&pfn_mtmlDeviceGetPlatformInfo, "mtmlDeviceGetPlatformInfo"},
      // CC support
      // {(void**)&pfn_mtmlSystemGetConfComputeState, "mtmlSystemGetConfComputeState"},
      // {(void**)&pfn_mtmlSystemGetConfComputeSettings, "mtmlSystemGetConfComputeSettings"}
    };
    for(Symbol sym: symbols) {
      *sym.ppfn = dlsym(libhandle, sym.name);
    }
    // Coverity complains that we never dlclose this object, but that's
    // deliberate, since we want the loaded object to remain in memory until
    // the process terminates, so that we can use its code.
    // coverity[leaked_storage]
  }
  #endif

  #if MCCL_MTML_DIRECT
    bool have_v2 = true;
  #else
    bool have_v2 = pfn_mtmlInit_v2 != nullptr; // if this compare is done in the MCCL_MTML_DIRECT=1 case then GCC warns about it never being null
  #endif
  mtmlReturn_t res1 = pfn_mtmlInit(mtmlLib);
  if (res1 != MTML_SUCCESS) {
    MCCL_ERROR_EVENT(MCCL_DOMAIN_MTML,
                     "MTML init failed domain=mtml variant=%s result=%d error=%s",
                     have_v2 ? "_v2" : "", res1, pfn_mtmlErrorString(res1));
    initResult = mcclSystemError;
    return initResult;
  }

  // unsigned int ndev;
  // res1 = (have_v2 ? pfn_mtmlDeviceGetCount_v2 : pfn_mtmlDeviceGetCount)(&ndev);
  // if (res1 != MTML_SUCCESS) {
  //   WARN("mtmlDeviceGetCount%s() failed: %s", have_v2 ? "_v2" :"", pfn_mtmlErrorString(res1));
  //   initResult = mcclSystemError;
  //   return initResult;
  // }

  // mcclMtmlDeviceCount = int(ndev);
  // if (mcclMtmlMaxDevices < mcclMtmlDeviceCount) {
  //   WARN("mtmlDeviceGetCount() reported more devices (%d) than the internal maximum (mcclMtmlMaxDevices=%d)", mcclMtmlDeviceCount, mcclMtmlMaxDevices);
  //   initResult = mcclInternalError;
  //   return initResult;
  // }

  // for(int a=0; a < mcclMtmlDeviceCount; a++) {
  //   res1 = pfn_mtmlDeviceGetHandleByIndex(a, &mcclMtmlDevices[a].handle);
  //   if (res1 != MTML_SUCCESS) {
  //     WARN("mtmlDeviceGetHandleByIndex(%d) failed: %s", int(a), pfn_mtmlErrorString(res1));
  //     initResult = mcclSystemError;
  //     return initResult;
  //   }

  //   res1 = pfn_mtmlDeviceGetMusaComputeCapability(mcclMtmlDevices[a].handle, &mcclMtmlDevices[a].computeCapabilityMajor, &mcclMtmlDevices[a].computeCapabilityMinor);
  //   if (res1 != MTML_SUCCESS) {
  //     WARN("mtmlDeviceGetMusaComputeCapability(%d) failed: %s", int(a), pfn_mtmlErrorString(res1));
  //     initResult = mcclSystemError;
  //     return initResult;
  //   }
  // }

  // for(int a=0; a < mcclMtmlDeviceCount; a++) {
  //   for(int b=0; b < mcclMtmlDeviceCount; b++) {
  //     mtmlDevice_t da = mcclMtmlDevices[a].handle;
  //     mtmlDevice_t db = mcclMtmlDevices[b].handle;

  //     res1 = pfn_mtmlDeviceGetP2PStatus(da, db, MTML_P2P_CAPS_INDEX_READ, &mcclMtmlDevicePairs[a][b].p2pStatusRead);
  //     if (res1 != MTML_SUCCESS) {
  //       WARN("mtmlDeviceGetP2PStatus(%d,%d,MTML_P2P_CAPS_INDEX_READ) failed: %s", a, b, pfn_mtmlErrorString(res1));
  //       initResult = mcclSystemError;
  //       return initResult;
  //     }

  //     res1 = pfn_mtmlDeviceGetP2PStatus(da, db, MTML_P2P_CAPS_INDEX_WRITE, &mcclMtmlDevicePairs[a][b].p2pStatusWrite);
  //     if (res1 != MTML_SUCCESS) {
  //       WARN("mtmlDeviceGetP2PStatus(%d,%d,MTML_P2P_CAPS_INDEX_READ) failed: %s", a, b, pfn_mtmlErrorString(res1));
  //       initResult = mcclSystemError;
  //       return initResult;
  //     }
  //   }
  // }

  initResult = mcclSuccess;
  return initResult;
}

#define MTMLCHECK(name, ...) do { \
  mtmlReturn_t e44241808 = pfn_##name(__VA_ARGS__); \
  if (e44241808 != MTML_SUCCESS) { \
    WARN(#name "() failed: %s", pfn_mtmlErrorString(e44241808)); \
    return mcclSystemError; \
  } \
} while(0)

#define MTMLTRY(name, ...) do { \
  if (!MCCL_MTML_DIRECT && pfn_##name == nullptr) \
    return mcclInternalError; /* missing symbol is not a warned error */ \
  mtmlReturn_t e44241808 = pfn_##name(__VA_ARGS__); \
  if (e44241808 != MTML_SUCCESS) { \
    if (e44241808 != MTML_ERROR_NOT_SUPPORTED) \
      INFO(MCCL_INIT, #name "() failed: %s", pfn_mtmlErrorString(e44241808)); \
    return mcclSystemError; \
  } \
} while(0)

MtmlLibrary* mtmlLib;

mcclResult_t mcclMtmlDeviceGetHandleByPciBusId(const char* pciBusId, mtmlDevice_t* device) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));
  std::lock_guard<std::mutex> locked(lock);
  MTMLCHECK(mtmlDeviceGetHandleByPciBusId, mtmlLib, pciBusId, device);
  return mcclSuccess;
}

mcclResult_t mcclMtmlDeviceGetHandleByIndex(unsigned int index, mtmlDevice_t *device) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));
  *device = mcclMtmlDevices[index].handle;
  return mcclSuccess;
}

mcclResult_t mcclMtmlDeviceGetIndex(mtmlDevice_t device, unsigned int* index) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));
  // for (int d=0; d < mcclMtmlDeviceCount; d++) {
  //   if (mcclMtmlDevices[d].handle == device) {
  //     *index = d;
  //     return mcclSuccess;
  //   }
  // }
  MTMLTRY(mtmlDeviceGetIndex, device, index);
  return mcclSuccess;
}

mcclResult_t mcclMtmlDeviceGetMtLinkState(mtmlDevice_t device, unsigned int link, mtmlEnableState_t *isActive) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));
  std::lock_guard<std::mutex> locked(lock);
  MTMLTRY(mtmlDeviceGetMtLinkState, device, link, isActive);
  return mcclSuccess;
}

mcclResult_t mcclMtmlDeviceGetMtLinkRemotePciInfo(mtmlDevice_t device, unsigned int link, mtmlPciInfo_t *pci) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));
  std::lock_guard<std::mutex> locked(lock);
  // MTMLTRY(mtmlDeviceGetMtLinkRemotePciInfo, device, link, pci);
  mtmlDevice_t  dev;
  MTMLTRY(mtmlDeviceGetMtLinkRemoteDevice, device, link, &dev);
  MTMLTRY(mtmlDeviceGetPciInfo, dev, pci);
  return mcclSuccess;
}

mcclResult_t mcclMtmlDeviceGetMtLinkCapability(
    mtmlDevice_t device, unsigned int link, mtmlMtLinkCapability_t capability,
    unsigned int *capResult
  ) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));
  std::lock_guard<std::mutex> locked(lock);
  MTMLTRY(mtmlDeviceGetMtLinkCapability, device, link, capability, capResult);
  return mcclSuccess;
}

mcclResult_t mcclMtmlDeviceGetMusaComputeCapability(mtmlDevice_t device, int* major, int* minor) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));

  // for(int d=0; d < mcclMtmlDeviceCount; d++) {
  //   if(device == mcclMtmlDevices[d].handle) {
  //     *major = mcclMtmlDevices[d].computeCapabilityMajor;
  //     *minor = mcclMtmlDevices[d].computeCapabilityMinor;
  //     return mcclSuccess;
  //   }
  // }
  // return mcclInvalidArgument;
  MTMLTRY(mtmlDeviceGetMusaComputeCapability, device, major, minor);
  return mcclSuccess;
}

mcclResult_t mcclMtmlDeviceGetP2PStatus(
    mtmlDevice_t device1, mtmlDevice_t device2, mtmlGpuP2PCapsIndex_t p2pIndex,
    mtmlGpuP2PStatus_t* p2pStatus
  ) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));

  if (p2pIndex == MTML_P2P_CAPS_INDEX_READ || p2pIndex == MTML_P2P_CAPS_INDEX_WRITE) {
    int a = -1, b = -1;
    for(int d=0; d < mcclMtmlDeviceCount; d++) {
      if(device1 == mcclMtmlDevices[d].handle) a = d;
      if(device2 == mcclMtmlDevices[d].handle) b = d;
    }
    if (a == -1 || b == -1) return mcclInvalidArgument;
    if (p2pIndex == MTML_P2P_CAPS_INDEX_READ)
      *p2pStatus = mcclMtmlDevicePairs[a][b].p2pStatusRead;
    else
      *p2pStatus = mcclMtmlDevicePairs[a][b].p2pStatusWrite;
  }
  else {
    std::lock_guard<std::mutex> locked(lock);
    MTMLCHECK(mtmlDeviceGetP2PStatus, device1, device2, p2pIndex, p2pStatus);
  }
  return mcclSuccess;
}

mcclResult_t mcclMtmlDeviceGetFieldValues(mtmlDevice_t device, int valuesCount, mtmlFieldValue_t *values) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));
  std::lock_guard<std::mutex> locked(lock);
  MTMLTRY(mtmlDeviceGetFieldValues, device, valuesCount, values);
  return mcclSuccess;
}

// MNMTL support
mcclResult_t mcclMtmlDeviceGetGpuFabricInfoV(mtmlDevice_t device, mtmlGpuFabricInfoV_t* gpuFabricInfo, const char* pciBusId) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));
  std::lock_guard<std::mutex> locked(lock);
#if !MCCL_MTML_DIRECT
  if (pfn_mtmlDeviceGetGpuFabricInfoV == nullptr) return getMtmlxFabricInfo(pciBusId, gpuFabricInfo);
#endif
  gpuFabricInfo->version = mtmlGpuFabricInfo_v2;
  MTMLTRY(mtmlDeviceGetGpuFabricInfoV, device, gpuFabricInfo);
  return mcclSuccess;
}

mcclResult_t mcclMtmlDeviceGetPlatformInfo(mtmlDevice_t device, mtmlPlatformInfo_t *platformInfo) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));
  std::lock_guard<std::mutex> locked(lock);
  platformInfo->version = mtmlPlatformInfo_v2;
  MTMLTRY(mtmlDeviceGetPlatformInfo, device, platformInfo);
  return mcclSuccess;
}


mcclResult_t mcclMtmlGetCCStatus(struct mcclMtmlCCStatus *status) {
  MCCLCHECK(mcclMtmlEnsureInitialized(&mtmlLib));
  std::lock_guard<std::mutex> locked(lock);
  mtmlCCInfoInternal ccInfo;
  if (pfn_mtmlSystemGetConfComputeSettings != NULL) {
    ccInfo.settingV12040.version = mtmlSystemConfComputeSettings_v1;
    MTMLTRY(mtmlSystemGetConfComputeSettings, &ccInfo.settingV12040);
    if (ccInfo.settingV12040.ccFeature == MTML_CC_SYSTEM_FEATURE_ENABLED)
      status->CCEnabled = true;
    else
      status->CCEnabled = false;

    if (ccInfo.settingV12040.multiGpuMode == MTML_CC_SYSTEM_MULTIGPU_PROTECTED_PCIE)
      status->multiGpuProtectedPCIE = true;
    else
      status->multiGpuProtectedPCIE = false;
    if (ccInfo.settingV12040.multiGpuMode == MTML_CC_SYSTEM_MULTIGPU_MTLE)
      status->multiGpuMTLE = true;
    else
      status->multiGpuMTLE = false;
  } else if (pfn_mtmlSystemGetConfComputeState != NULL) {
    MTMLTRY(mtmlSystemGetConfComputeState, &ccInfo.settingV12020);
    if (ccInfo.settingV12020.ccFeature == MTML_CC_SYSTEM_FEATURE_ENABLED)
      status->CCEnabled = true;
    else
      status->CCEnabled = false;
    status->multiGpuProtectedPCIE = false;
    status->multiGpuMTLE = false;
  } else {
    status->CCEnabled = false;
    status->multiGpuProtectedPCIE = false;
    status->multiGpuMTLE = false;
  }
  return mcclSuccess;
}
