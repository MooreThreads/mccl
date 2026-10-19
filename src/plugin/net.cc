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

#include "net.h"
#include "bootstrap.h"
#include "checks.h"
#include "plugin.h"
#include "mccl_net.h"
#include "gin/gin_host.h"

#include <string.h>
#include <errno.h>
#include <mutex>
//#include <sys/types.h>
//#include <sys/stat.h>
//#include <unistd.h>

typedef mcclNet_t* getMcclNet_t(void* netPluginLib);
typedef mcclCollNet_t* getMcclCollNet_t(void* netPluginLib);
typedef mcclGin_t* getMcclGin_t(void* netPluginLib);

extern getMcclNet_t getMcclNet_v6;
extern getMcclNet_t getMcclNet_v7;
extern getMcclNet_t getMcclNet_v8;
extern getMcclNet_t getMcclNet_v9;
extern getMcclNet_t getMcclNet_v10;
extern getMcclNet_t getMcclNet_v11;
extern getMcclCollNet_t getMcclCollNet_v6;
extern getMcclCollNet_t getMcclCollNet_v7;
extern getMcclCollNet_t getMcclCollNet_v8;
extern getMcclCollNet_t getMcclCollNet_v9;
extern getMcclCollNet_t getMcclCollNet_v10;
extern getMcclCollNet_t getMcclCollNet_v11;
extern getMcclGin_t getMcclGin_v12;
extern getMcclGin_t getMcclGin_v11;
MCCL_PARAM(NetPluginRefCount, "NET_PLUGIN_REF_COUNT", 0);
#define MCCL_NET_VERSION_COUNT 6
int mcclNetVersion[MCCL_NET_VERSION_COUNT] = {11, 10, 9, 8, 7, 6};
getMcclNet_t* getMcclNet[MCCL_NET_VERSION_COUNT] = {getMcclNet_v11, getMcclNet_v10, getMcclNet_v9, getMcclNet_v8, getMcclNet_v7, getMcclNet_v6};
getMcclCollNet_t* getMcclCollNet[MCCL_NET_VERSION_COUNT] = {getMcclCollNet_v11, getMcclCollNet_v10, getMcclCollNet_v9, getMcclCollNet_v8, getMcclCollNet_v7, getMcclCollNet_v6};
#define MCCL_GIN_VERSION_COUNT 2
getMcclGin_t* getMcclGin[MCCL_GIN_VERSION_COUNT] = {getMcclGin_v12, getMcclGin_v11};

#define MCCL_NET_NUM_INTERNAL_PLUGINS 2

typedef enum mcclNetPluginState {
  mcclNetPluginStateDisabled        = -2,       // Plugin library failed to initialize
  mcclNetPluginStateLoadFailed      = -1,       // Plugin library failed to load
  mcclNetPluginStateLoadReady       = 0,        // Plugin library is ready to be loaded
  mcclNetPluginStateInitReady       = 1,        // Plugin library is loaded and ready to be initialized
  mcclNetPluginStateEnabled         = 2,        // Plugin library is loaded and initialized
} mcclNetPluginState_t;

#define MAX_STR_LEN 255
typedef struct netPluginLib {
  char name[MAX_STR_LEN];                       // Name of the plugin library
  void* dlHandle;                               // Handle to the plugin library
  mcclNet_t* mcclNet;                           // Pointer to the mcclNet_t structure
  int mcclNetVer;                               // Version of the mccl net plugin
  mcclCollNet_t* mcclCollNet;                   // Pointer to the mcclCollNet_t structure
  mcclNetPluginState_t mcclNetPluginState;      // State of the mccl net plugin
  mcclNetPluginState_t mcclCollNetPluginState;  // State of the mccl coll net plugin
  mcclGin_t* mcclGin;                           // Pointer to the mcclGin_t structure
  mcclNetPluginState_t mcclGinPluginState;      // State of the mccl gin plugin
  int mcclNetPluginRefCount;                    // Reference count for the mccl net plugin
  int netPhysDevs;                              // mcclNet - number of physical devices
  int netVirtDevs;                              // mcclNet - number of virtual devices
  int collNetPhysDevs;                          // mcclCollNet -  number of physical devices
  int collNetVirtDevs;                          // mcclCollNet -  number of virtual devices
} netPluginLib_t;

int pluginCount = 0;
bool netPluginLibsInitialized = false;
netPluginLib_t netPluginLibs[MCCL_NET_MAX_PLUGINS] = { };
static std::mutex netPluginMutex;
static std::once_flag initPluginLibsOnceFlag;

static mcclResult_t mcclNetPluginUnload(netPluginLib_t* pluginLib) {
  if ((pluginLib->dlHandle) && ((pluginLib->mcclNetPluginRefCount) == 0)) {
    INFO(MCCL_INIT|MCCL_NET, "Unloading plugin %s", pluginLib->name);
    MCCLCHECK(mcclClosePluginLib(pluginLib->dlHandle, mcclPluginTypeNet));
    // memset will reset the status to ncllNetPluginStateLoadReady
    memset(pluginLib, 0, sizeof(netPluginLib_t));
    // reset the count of devices to UNDEF_DEV_COUNT
    pluginLib->netPhysDevs = pluginLib->netVirtDevs = MCCL_UNDEF_DEV_COUNT;
    pluginLib->collNetPhysDevs = pluginLib->collNetVirtDevs = MCCL_UNDEF_DEV_COUNT;
  }
  return mcclSuccess;
}

static mcclResult_t mcclNetPluginLoad(netPluginLib_t* pluginLib) {
  pluginLib->dlHandle = mcclOpenNetPluginLib(pluginLib->name);

  if (pluginLib->dlHandle == nullptr) goto fail;
  // load mcclNet
  for (int i = 0; i < MCCL_NET_VERSION_COUNT; i++) {
    pluginLib->mcclNetVer = mcclNetVersion[i];
    pluginLib->mcclNet = getMcclNet[i](pluginLib->dlHandle);
    if (pluginLib->mcclNet) break;
  }

  // if we fail to find a net, exit
  if (pluginLib->mcclNet == nullptr) {
    INFO(MCCL_INIT|MCCL_NET, "External network plugin %s is unsupported",
         (mcclPluginLibPaths[mcclPluginTypeNet] ? mcclPluginLibPaths[mcclPluginTypeNet] : pluginLib->name));
    goto fail;
  }

  pluginLib->mcclNetPluginState = mcclNetPluginStateInitReady;

  // load mcclCollNet
  for (int i = 0; i < MCCL_NET_VERSION_COUNT; i++) {
    pluginLib->mcclCollNet = getMcclCollNet[i](pluginLib->dlHandle);
    if (pluginLib->mcclCollNet) break;
  }

  if (pluginLib->mcclCollNet == nullptr)
    pluginLib->mcclCollNetPluginState = mcclNetPluginStateLoadFailed;
  else
    pluginLib->mcclCollNetPluginState = mcclNetPluginStateInitReady;

  // load gin
  for (int i = 0; i < MCCL_GIN_VERSION_COUNT; i++) {
    pluginLib->mcclGin = getMcclGin[i](pluginLib->dlHandle);
    if (pluginLib->mcclGin) break;
  }

  if (pluginLib->mcclGin == nullptr)
    pluginLib->mcclGinPluginState = mcclNetPluginStateLoadFailed;
  else
    pluginLib->mcclGinPluginState = mcclNetPluginStateInitReady;

  INFO(MCCL_INIT|MCCL_NET, "Successfully loaded external network plugin %s",
       (mcclPluginLibPaths[mcclPluginTypeNet] ? mcclPluginLibPaths[mcclPluginTypeNet] : pluginLib->name));
exit:
  return mcclSuccess;
fail:
  if (pluginLib->dlHandle) {
    MCCLCHECK(mcclClosePluginLib(pluginLib->dlHandle, mcclPluginTypeNet));
  }
  pluginLib->dlHandle = nullptr;
  pluginLib->mcclNetPluginState = mcclNetPluginStateLoadFailed;
  pluginLib->mcclCollNetPluginState = mcclNetPluginStateLoadFailed;
  goto exit;
}

mcclResult_t mcclNetCheckDeviceVersion(struct mcclComm* comm, mcclNet_t* net, int dev) {
  mcclNetProperties_t props;

  MCCLCHECK(net->getProperties(dev, &props));
  mcclNetDeviceType type = props.netDeviceType;
  if (type) switch (type) {
    case MCCL_NET_DEVICE_UNPACK:
      if (props.netDeviceVersion == MCCL_NET_DEVICE_UNPACK_VERSION) {
        INFO(MCCL_INIT, "Using MCCL_NET_DEVICE_UNPACK net plugin version %d",
          props.netDeviceVersion);
        return mcclSuccess;
      } else {
        WARN("MCCL_DEVICE_UNPACK plugin has incompatible version %d, this MCCL build is compatible with %d, not using it",
          props.netDeviceVersion, MCCL_NET_DEVICE_UNPACK_VERSION);
        return mcclInternalError;
      }
    default:
      WARN("Unknown device code index %d \n", type);
      return mcclInternalError;
  }

  return mcclSuccess;
}

static mcclResult_t mcclNetPluginInit(struct mcclComm* comm, netPluginLib_t* pluginLib) {
  int ndev;
  // Init must be called for each new comm to set the right context
  if (pluginLib->mcclNetPluginState >= mcclNetPluginStateInitReady && pluginLib->mcclNet) {
    mcclNetCommConfig_t commConfig = {};
    commConfig.trafficClass = comm->config.trafficClass == MCCL_CONFIG_UNDEF_INT ? MCCL_NET_TRAFFIC_CLASS_UNDEF : comm->config.trafficClass;
    if (pluginLib->mcclNet->init(&comm->netContext, comm->commHash, &commConfig, mcclDebugLog, mcclProfilerCallback) != mcclSuccess) goto fail;
  }
  // Detection of the devices is only done when the plugin is being initialized the first time
  if (pluginLib->mcclNetPluginState == mcclNetPluginStateInitReady && pluginLib->mcclNet) {
    if (pluginLib->mcclNet->devices(&ndev) != mcclSuccess || ndev <= 0) goto fail;
    pluginLib->netPhysDevs = ndev;
    pluginLib->netVirtDevs = MCCL_UNDEF_DEV_COUNT;
  }
  pluginLib->mcclNetPluginState = mcclNetPluginStateEnabled;
  INFO(MCCL_INIT|MCCL_NET, "Initialized NET plugin %s", pluginLib->mcclNet->name);

  // Init must be called for each new comm to set the right context
  if (pluginLib->mcclCollNetPluginState >= mcclNetPluginStateInitReady && pluginLib->mcclCollNet) {
    if (pluginLib->mcclCollNet->init(&comm->collNetContext, comm->commHash, mcclDebugLog) != mcclSuccess) pluginLib->mcclCollNetPluginState = mcclNetPluginStateDisabled;
  }
  // Detection of the devices is only done when the plugin is being initialized the first time
  if (pluginLib->mcclCollNetPluginState == mcclNetPluginStateInitReady && pluginLib->mcclCollNet) {
    if (pluginLib->mcclCollNet->devices(&ndev) != mcclSuccess || ndev <= 0) pluginLib->mcclCollNetPluginState = mcclNetPluginStateDisabled;
    else {
      pluginLib->collNetPhysDevs = ndev;
      pluginLib->collNetVirtDevs = MCCL_UNDEF_DEV_COUNT;
      pluginLib->mcclCollNetPluginState = mcclNetPluginStateEnabled;
    }
  }

  if (pluginLib->mcclGinPluginState == mcclNetPluginStateInitReady && pluginLib->mcclGin) {
    if ((mcclParamGinType() == -1) && (pluginLib->mcclGin == (mcclGin_t *)-1)) {
      void* throwAwayContext = nullptr;
      if (mcclGinIbGdaki.init(&throwAwayContext, comm->commHash, mcclDebugLog) == mcclSuccess) {
        if (mcclGinIbGdaki.devices(&ndev) == mcclSuccess && ndev > 0) {
          pluginLib->mcclGin = &mcclGinIbGdaki;
        }
        mcclGinIbGdaki.finalize(throwAwayContext);
      }
      else {
        pluginLib->mcclGin = &mcclGinIbProxy;
      }
    }
    if (pluginLib->mcclGin->init(&comm->ginContext, comm->commHash, mcclDebugLog) != mcclSuccess) pluginLib->mcclGinPluginState = mcclNetPluginStateDisabled;
    else if (pluginLib->mcclGin->devices(&ndev) != mcclSuccess || ndev <= 0) pluginLib->mcclGinPluginState = mcclNetPluginStateDisabled;
    else {
      pluginLib->mcclGinPluginState = mcclNetPluginStateEnabled;
    }
  }
exit:
  return mcclSuccess;
fail:
  INFO(MCCL_INIT|MCCL_NET, "Failed to initialize NET plugin %s", pluginLib->mcclNet->name);
  pluginLib->mcclNet->finalize(comm->netContext);
  pluginLib->netPhysDevs = pluginLib->netVirtDevs = MCCL_UNDEF_DEV_COUNT;
  pluginLib->collNetPhysDevs = pluginLib->collNetVirtDevs = MCCL_UNDEF_DEV_COUNT;
  pluginLib->mcclNetPluginState = mcclNetPluginStateDisabled;
  pluginLib->mcclCollNetPluginState = mcclNetPluginStateDisabled;
  pluginLib->mcclGinPluginState = mcclNetPluginStateDisabled;
  goto exit;
}

static mcclResult_t mcclNetPluginAssignToComm(struct mcclComm* comm, int pluginIndex, bool* isAssigned) {
  if (mcclSuccess != mcclNetCheckDeviceVersion(comm, netPluginLibs[pluginIndex].mcclNet, 0)) goto fail;

  if (netPluginLibs[pluginIndex].mcclNetPluginState >= mcclNetPluginStateEnabled) {
    comm->mcclNet = netPluginLibs[pluginIndex].mcclNet;
    comm->mcclNetVer = netPluginLibs[pluginIndex].mcclNetVer;
    comm->netPluginIndex = pluginIndex;
    netPluginLibs[pluginIndex].mcclNetPluginRefCount++;
    *isAssigned = true;
    INFO(MCCL_INIT|MCCL_NET, "Assigned NET plugin %s to comm", netPluginLibs[pluginIndex].mcclNet->name);
    if (netPluginLibs[pluginIndex].mcclCollNetPluginState >= mcclNetPluginStateEnabled) {
      comm->mcclCollNet = netPluginLibs[pluginIndex].mcclCollNet;
    }
    if (netPluginLibs[pluginIndex].mcclGinPluginState >= mcclNetPluginStateEnabled) {
      INFO(MCCL_INIT|MCCL_NET, "Assigned GIN plugin %s to comm", netPluginLibs[pluginIndex].mcclGin->name);
      comm->sharedRes->ginState.mcclGin = netPluginLibs[pluginIndex].mcclGin;
      MCCLCHECK(setLocalGinType(comm));
    }
  }
exit:
  return mcclSuccess;
fail:
  *isAssigned = false;
  netPluginLibs[pluginIndex].mcclNetPluginState = mcclNetPluginStateEnabled;
  netPluginLibs[pluginIndex].mcclCollNetPluginState = mcclNetPluginStateEnabled;
  netPluginLibs[pluginIndex].mcclGinPluginState = mcclNetPluginStateEnabled;
  goto exit;
}

static mcclResult_t mcclNetPluginDisableOtherExternal(int pluginIndex) {
  // Only if an external plugin is enabled, disable other external plugins
  if (pluginIndex >= (pluginCount - MCCL_NET_NUM_INTERNAL_PLUGINS)) return mcclSuccess;
  char names[MAX_STR_LEN*(MCCL_NET_MAX_PLUGINS - MCCL_NET_NUM_INTERNAL_PLUGINS)] = { 0 };
  for (int i = 0; i < (pluginCount - MCCL_NET_NUM_INTERNAL_PLUGINS); i++) {
    if (i != pluginIndex) {
      // Append all disabled plugin names to a string
      snprintf(names+strlen(names), sizeof(names)-strlen(names), (strlen(names) == 0) ? "%s" : ", %s", netPluginLibs[i].name);
      netPluginLibs[i].mcclNetPluginState = mcclNetPluginStateDisabled;
    }
  }
  if(strlen(names) > 0) {
    INFO(MCCL_INIT|MCCL_NET, "Disabling external plugins: %s", names);
  }
  return mcclSuccess;
}

static void initPluginLibsOnceFunc() {
  char* netPluginName = nullptr;
  const char* defaultNetPlugin = "libmccl-net.so";
  const char* envNetPlugin = nullptr;
  char* envNetPluginList = nullptr;
  char* savePtr = nullptr;
  int pluginCounter = 0;

  memset(netPluginLibs, 0, MCCL_NET_MAX_PLUGINS * sizeof(netPluginLib_t));
  envNetPlugin = mcclGetEnv("MCCL_NET_PLUGIN");
  if (envNetPlugin) {
    INFO(MCCL_ENV|MCCL_NET, "MCCL_NET_PLUGIN set by environment to %s", envNetPlugin);
    if (strcasecmp(envNetPlugin, "none") == 0)
      envNetPlugin = "";
    envNetPluginList = strdup(envNetPlugin);
    // Iterate over list until the list is empty
    netPluginName = strtok_r(envNetPluginList, ",", &savePtr);
    while(netPluginName) {
      // We have 2 internal plugins (ib and socket)
      // So, we can have at most( MCCL_NET_MAX_PLUGINS - (MCCL_NET_NUM_INTERNAL_PLUGINS)) in the MCCL_NET_PLUGIN list
      if (pluginCounter >= (MCCL_NET_MAX_PLUGINS - (MCCL_NET_NUM_INTERNAL_PLUGINS))) {
        INFO(MCCL_NET|MCCL_ENV,"MCCL_NET_PLUGIN list contains more than %d plugins, ignoring the rest", (MCCL_NET_MAX_PLUGINS - (MCCL_NET_NUM_INTERNAL_PLUGINS + 1)));
        break;
      }
      // need to leave space for the name + "\n"
      if((strlen(netPluginName)+1) <= MAX_STR_LEN) {
        netPluginLibs[pluginCounter].mcclNetPluginState = mcclNetPluginStateLoadReady;
        netPluginLibs[pluginCounter].mcclNetPluginRefCount = mcclParamNetPluginRefCount();
        strcpy(netPluginLibs[pluginCounter].name, netPluginName);
        pluginCounter++;
      } else {
        INFO(MCCL_NET|MCCL_ENV,"MCCL_NET_PLUGIN list contains a plugin name %s longer than %d characters, ignoring it.", netPluginName, MAX_STR_LEN);
      }
      netPluginName = strtok_r(nullptr, ",", &savePtr);
    }
    if (envNetPluginList) free(envNetPluginList);
  } else {
    // Add default net plugin
    netPluginLibs[pluginCounter].mcclNetPluginState = mcclNetPluginStateLoadReady;
    netPluginLibs[pluginCounter].mcclNetPluginRefCount = mcclParamNetPluginRefCount();
    strcpy(netPluginLibs[pluginCounter++].name, defaultNetPlugin);
  }

  // Add 2 internal ib and socket plugins
  netPluginLibs[pluginCounter].mcclNet = &mcclNetIb;
  netPluginLibs[pluginCounter].mcclGin = NULL;
  if (mcclParamGinType() == -1)
    netPluginLibs[pluginCounter].mcclGin = (mcclGin_t *)-1;
  else if (mcclParamGinType() == MCCL_NET_DEVICE_GIN_PROXY)
    netPluginLibs[pluginCounter].mcclGin = &mcclGinIbProxy;
  else if (mcclParamGinType() == MCCL_NET_DEVICE_GIN_GDAKI)
    netPluginLibs[pluginCounter].mcclGin = &mcclGinIbGdaki;
  netPluginLibs[pluginCounter].mcclNetPluginState = mcclNetPluginStateInitReady;
  netPluginLibs[pluginCounter].mcclGinPluginState = netPluginLibs[pluginCounter].mcclGin ? mcclNetPluginStateInitReady : mcclNetPluginStateLoadFailed;
  ++pluginCounter;
  netPluginLibs[pluginCounter].mcclNet = &mcclNetSocket;
  netPluginLibs[pluginCounter++].mcclNetPluginState = mcclNetPluginStateInitReady;
  pluginCount = pluginCounter;
}

static mcclResult_t mcclNetPluginFinalize(struct mcclComm* comm, int pluginIndex) {
  MCCLCHECK(netPluginLibs[pluginIndex].mcclNet->finalize(comm->netContext));
  if (netPluginLibs[pluginIndex].mcclCollNet && netPluginLibs[pluginIndex].mcclCollNetPluginState == mcclNetPluginStateEnabled) MCCLCHECK(netPluginLibs[pluginIndex].mcclCollNet->finalize(comm->collNetContext));
  if (netPluginLibs[pluginIndex].mcclGin && netPluginLibs[pluginIndex].mcclGinPluginState == mcclNetPluginStateEnabled) MCCLCHECK(netPluginLibs[pluginIndex].mcclGin->finalize(comm->ginContext));
  netPluginLibs[pluginIndex].mcclNetPluginRefCount--;
  if (pluginIndex < (pluginCount - MCCL_NET_NUM_INTERNAL_PLUGINS)) {
    MCCLCHECK(mcclNetPluginUnload(&netPluginLibs[pluginIndex]));
  }
  return mcclSuccess;
}

mcclResult_t mcclNetInit(struct mcclComm* comm) {
  bool mcclNetPluginInitialized = false;
  std::call_once(initPluginLibsOnceFlag, initPluginLibsOnceFunc);
  std::lock_guard<std::mutex> lock(netPluginMutex);
  for (int pluginIndex = 0; pluginIndex < pluginCount; pluginIndex++) {
    if ((pluginIndex < (pluginCount - MCCL_NET_NUM_INTERNAL_PLUGINS)) && (netPluginLibs[pluginIndex].mcclNetPluginState == mcclNetPluginStateLoadReady)) {
      MCCLCHECK(mcclNetPluginLoad(&netPluginLibs[pluginIndex]));
    }
    if ((netPluginLibs[pluginIndex].mcclNetPluginState >= mcclNetPluginStateInitReady)
        && (!comm->config.netName || (strcasecmp(comm->config.netName, netPluginLibs[pluginIndex].mcclNet->name) == 0))) {
      // plugin init must be done by all comms to setup the context, therefore we use ">="
      MCCLCHECK(mcclNetPluginInit(comm, &netPluginLibs[pluginIndex]));
      if (netPluginLibs[pluginIndex].mcclNetPluginState == mcclNetPluginStateEnabled) {
        bool isAssigned = false;
        MCCLCHECK(mcclNetPluginAssignToComm(comm, pluginIndex, &isAssigned));
        if (isAssigned) {
          // If one external plugin is assigned to a comm, then disable all other external plugins
          mcclNetPluginDisableOtherExternal(pluginIndex);
          mcclNetPluginInitialized = true;
          break;
        }
        else {
          mcclNetPluginFinalize(comm, pluginIndex);
        }
      }
    }
  }
  if (mcclNetPluginInitialized) return mcclSuccess;
  WARN("Failed to initialize any NET plugin");
  return mcclInvalidUsage;
}

mcclResult_t mcclNetInitFromParent(struct mcclComm* comm, struct mcclComm* parent) {
  mcclResult_t ret = mcclSuccess;
  comm->netContext = parent->netContext;
  comm->collNetContext = parent->collNetContext;
  comm->ginContext = parent->ginContext;
  comm->mcclNet = parent->mcclNet;
  comm->mcclCollNet = parent->mcclCollNet;
  comm->netPluginIndex = parent->netPluginIndex;
  if (comm->config.netName != MCCL_CONFIG_UNDEF_PTR && strcasecmp(comm->config.netName, parent->config.netName)) {
    WARN("Comm config netName (%s) does not match the parent (%s)", comm->config.netName, parent->config.netName);
    ret = mcclInvalidUsage;
  }
  if (comm->config.trafficClass != MCCL_CONFIG_UNDEF_INT && comm->config.trafficClass != parent->config.trafficClass) {
    INFO(MCCL_INIT, "Comm config trafficClass (%d) does not match the parent (%d)", comm->config.trafficClass, parent->config.trafficClass);
  }
  return ret;
}

mcclResult_t mcclNetFinalize(struct mcclComm* comm) {
  int pluginIndex = comm->netPluginIndex;
  std::lock_guard<std::mutex> lock(netPluginMutex);
  MCCLCHECK(mcclNetPluginFinalize(comm, pluginIndex));
  return mcclSuccess;
}

mcclResult_t mcclNetGetDevCount(int netPluginIndex, int* nPhysDevs, int* nVirtDevs) {
  if (netPluginLibs[netPluginIndex].mcclNetPluginState != mcclNetPluginStateEnabled ||
     netPluginLibs[netPluginIndex].netPhysDevs == MCCL_UNDEF_DEV_COUNT) goto fail;
  // lock not needed as it's called within a lock already in mcclTopoGetSystem
  *nPhysDevs = netPluginLibs[netPluginIndex].netPhysDevs;
  *nVirtDevs = netPluginLibs[netPluginIndex].netVirtDevs;
  return mcclSuccess;
fail:
  WARN("%s: trying to access the number of devices of an uninitialized netPlugin[%d]", __func__, netPluginIndex);
  return mcclInternalError;
}

mcclResult_t mcclCollNetGetDevCount(int netPluginIndex, int* nPhysDevs, int* nVirtDevs) {
  if (netPluginLibs[netPluginIndex].mcclCollNetPluginState != mcclNetPluginStateEnabled ||
     netPluginLibs[netPluginIndex].collNetPhysDevs == MCCL_UNDEF_DEV_COUNT) goto fail;
  // lock not needed as it's called within a lock already in mcclTopoGetSystem
  *nPhysDevs = netPluginLibs[netPluginIndex].collNetPhysDevs;
  *nVirtDevs = netPluginLibs[netPluginIndex].collNetVirtDevs;
  return mcclSuccess;
fail:
  WARN("%s: trying to access the number of devices of an uninitialized netPlugin[%d]", __func__, netPluginIndex);
  return mcclInternalError;
}

mcclResult_t mcclNetSetVirtDevCount(int netPluginIndex, int nVirtDevs) {
  if (netPluginLibs[netPluginIndex].mcclNetPluginState != mcclNetPluginStateEnabled || nVirtDevs < 0) goto fail;
  // lock not needed as it's called within a lock already in mcclTopoGetSystem
  netPluginLibs[netPluginIndex].netVirtDevs = nVirtDevs;
  return mcclSuccess;
fail:
  WARN("%s: failed to set the number of devices for netPlugin[%d] to %d", __func__, netPluginIndex,nVirtDevs);
  return mcclInternalError;
}

mcclResult_t mcclCollNetSetVirtDevCount(int netPluginIndex, int nVirtDevs) {
  if (netPluginLibs[netPluginIndex].mcclCollNetPluginState != mcclNetPluginStateEnabled || nVirtDevs < 0) goto fail;
  // lock not needed as it's called within a lock already in mcclTopoGetSystem
  netPluginLibs[netPluginIndex].collNetVirtDevs = nVirtDevs;
  return mcclSuccess;
fail:
  WARN("%s: failed to set the number of devices for netPlugin[%d] to %d", __func__, netPluginIndex,nVirtDevs);
  return mcclInternalError;
}

mcclResult_t mcclGpuGdrSupport(struct mcclComm* comm, int* gdrSupport) {
  constexpr int GPU_BUF_SIZE = 2*1024*1024;
#if MUSART_VERSION >= 39330
  // In MUSA 11.3 and later we can now query the musaDevAttrGPUDirectRDMASupported attribute
  int driverVersion;
  MUSACHECK(musaDriverGetVersion(&driverVersion));
  if (driverVersion >= 39330) {
    int musaDev, attr = 0;
    MUSACHECK(musaGetDevice(&musaDev));
    MUSACHECK(musaDeviceGetAttribute(&attr, musaDevAttrGPUDirectRDMASupported, musaDev));
    *gdrSupport = attr;
    return mcclSuccess;
  }
#endif
  static int gdrSupportMatrix[32] = {
	  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
	  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
  if (gdrSupportMatrix[comm->musaDev] == -1) {
    int netDevs;
    MCCLCHECK(comm->mcclNet->devices(&netDevs));
    gdrSupportMatrix[comm->musaDev] = 0;
    for (int dev=0; dev<netDevs; dev++) {
      // Find a net device which is GDR-capable
      mcclNetProperties_t props;
      MCCLCHECK(comm->mcclNet->getProperties(dev, &props));
      if ((props.ptrSupport & MCCL_PTR_MUSA) == 0) continue;

    // Allocate memory on the GPU and try to register it on the NIC.
    void *lComm = NULL, *sComm = NULL, *rComm = NULL;
    mcclNetHandle_t handle;
    char* gpuPtr = NULL;
    void* mHandle = NULL;
    mcclResult_t ret;
    MCCLCHECKGOTONOWARN(comm->mcclNet->listen(comm->netContext, dev, &handle, &lComm), ret, cleanup1, MCCL_NET);

    bool connected;
    connected = false;
    while (!connected) {

      // If we're aborting now, skip to cleanup
      if (__atomic_load_n(comm->abortFlag, __ATOMIC_ACQUIRE)) {
        goto cleanup2;
      }

      if (sComm == NULL)
        MCCLCHECKGOTONOWARN(comm->mcclNet->connect(comm->netContext, dev, &handle, &sComm, NULL), ret, cleanup2, MCCL_NET);

      if (rComm == NULL)
        MCCLCHECKGOTONOWARN(comm->mcclNet->accept(lComm, &rComm, NULL), ret, cleanup2, MCCL_NET);

      connected = (rComm != NULL) && (sComm != NULL);
    }

    MCCLCHECKGOTONOWARN(mcclMusaMalloc(&gpuPtr, GPU_BUF_SIZE), ret, cleanup2, MCCL_NET);
    NOWARN(ret = comm->mcclNet->regMr(sComm, gpuPtr, GPU_BUF_SIZE, MCCL_PTR_MUSA, &mHandle), MCCL_NET);
    if (ret == mcclSuccess) {
      MCCLCHECKNOWARN(comm->mcclNet->deregMr(sComm, mHandle), MCCL_NET);
      MCCLCHECKNOWARN(comm->mcclNet->regMr(rComm, gpuPtr, GPU_BUF_SIZE, MCCL_PTR_MUSA, &mHandle), MCCL_NET);
      MCCLCHECKNOWARN(comm->mcclNet->deregMr(rComm, mHandle), MCCL_NET);
      gdrSupportMatrix[comm->musaDev] = 1;
    }
    MCCLCHECK(mcclMusaFree(gpuPtr));
cleanup2:
    if (rComm != NULL)
      MCCLCHECK(comm->mcclNet->closeRecv(rComm));
    if (sComm != NULL)
      MCCLCHECK(comm->mcclNet->closeSend(sComm));
    MCCLCHECK(comm->mcclNet->closeListen(lComm));
cleanup1:
      break;
    }
  }
  *gdrSupport = gdrSupportMatrix[comm->musaDev];
  return mcclSuccess;
}
