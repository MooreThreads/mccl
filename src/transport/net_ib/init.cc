/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common.h"
#include "../net_ib_gin.h"

static int mcclIbMatchVfPath(char* path1, char* path2) {
  // Merge multi-port NICs into the same PCI device
  if (mcclParamIbMergeVfs()) {
    return strncmp(path1, path2, strlen(path1)-4) == 0;
  } else {
    return strncmp(path1, path2, strlen(path1)-1) == 0;
  }
}

static mcclResult_t mcclIbGetPciPath(char* devName, char** path, int* realPort) {
  char devicePath[PATH_MAX];
  snprintf(devicePath, PATH_MAX, "/sys/class/infiniband/%s/device", devName);
  char* p = realpath(devicePath, NULL);
  if (p == NULL) {
    WARN("Could not find real path of %s (%s)", devName, devicePath);
  } else {
    // Merge multi-port NICs into the same PCI device
    p[strlen(p)-1] = '0';
    // Also merge virtual functions (VF) into the same device
    if (mcclParamIbMergeVfs()) p[strlen(p)-3] = p[strlen(p)-4] = '0';
    // Keep the real port aside (the ibv port is always 1 on recent cards)
    *realPort = 0;
    for (int d=0; d<mcclNIbDevs; d++) {
      if (mcclIbMatchVfPath(p, mcclIbDevs[d].pciPath)) (*realPort)++;
    }
  }
  *path = p;
  return mcclSuccess;
}

static int firstBitSet(int val, int max) {
  int i = 0;
  while (i<max && ((val & (1<<i)) == 0)) i++;
  return i;
}

static int mcclIbWidth(int width) {
  return ibvWidths[firstBitSet(width, sizeof(ibvWidths)/sizeof(int)-1)];
}

static int mcclIbSpeed(int speed) {
  return ibvSpeeds[firstBitSet(speed, sizeof(ibvSpeeds)/sizeof(int)-1)];
}

static int mcclIbRelaxedOrderingCapable(void) {
  int roMode = mcclParamIbPciRelaxedOrdering();
  mcclResult_t r = mcclInternalError;
  if (roMode == 1 || roMode == 2) {
    // Query IBVERBS_1.8 API - needed for IBV_ACCESS_RELAXED_ORDERING support
    r = wrap_ibv_reg_mr_iova2(NULL, NULL, NULL, 0, 0, 0);
  }
  return r == mcclInternalError ? 0 : 1;
}

static bool mcclMlx5dvDmaBufCapable(ibv_context *context){
  mcclResult_t res;
  int dev_fail = 0;

  struct ibv_pd* pd;
  MCCLCHECKGOTO(wrap_ibv_alloc_pd(&pd, context), res, failure);
  // Test kernel DMA-BUF support with a dummy call (fd=-1)
  (void)wrap_direct_ibv_reg_dmabuf_mr(pd, 0ULL /*offset*/, 0ULL /*len*/, 0ULL /*iova*/, -1 /*fd*/, 0 /*flags*/);
  // ibv_reg_dmabuf_mr() will fail with EOPNOTSUPP/EPROTONOSUPPORT if not supported (EBADF otherwise)
  (void)wrap_direct_mlx5dv_reg_dmabuf_mr(pd, 0ULL /*offset*/, 0ULL /*len*/, 0ULL /*iova*/, -1 /*fd*/, 0 /*flags*/, 0 /* mlx5 flags*/);
  // mlx5dv_reg_dmabuf_mr() will fail with EOPNOTSUPP/EPROTONOSUPPORT if not supported (EBADF otherwise)
  dev_fail |= (errno == EOPNOTSUPP) || (errno == EPROTONOSUPPORT);
  MCCLCHECKGOTO(wrap_ibv_dealloc_pd(pd), res, failure);
  // stop the search and goto failure
  if (dev_fail) goto failure;
  return true;
failure:
  return false;
}

mcclResult_t mcclIbMakeVDeviceInternal(int* d, mcclNetVDeviceProps_t* props) {
  if (mcclParamIbMergeNics() == 0 && props->ndevs > 1) {
    INFO(MCCL_NET, "NET/IB : Skipping makeVDevice, MCCL_IB_MERGE_NICS=0");
    return mcclInvalidUsage;
  }

  if (props->ndevs == 0) {
      WARN("NET/IB : Can't make virtual NIC with 0 devices");
      return mcclInvalidUsage;
  }

  if (mcclNMergedIbDevs == MAX_IB_VDEVS) {
    WARN("NET/IB : Cannot allocate any more virtual devices (%d)", MAX_IB_VDEVS);
    return mcclInvalidUsage;
  }

  // Always count up number of merged devices
  mcclIbMergedDev* mDev = mcclIbMergedDevs + mcclNMergedIbDevs;
  mDev->vProps.ndevs = 0;
  mDev->speed = 0;

  for (int i = 0; i < props->ndevs; i++) {
    mcclIbDev* dev = mcclIbDevs + props->devs[i];
    if (mDev->vProps.ndevs == MCCL_IB_MAX_DEVS_PER_NIC) return mcclInvalidUsage;
    mDev->vProps.devs[mDev->vProps.ndevs++] = props->devs[i];
    mDev->speed += dev->speed;
    // Each successive time, copy the name '+' new name
    if (mDev->vProps.ndevs > 1) {
      snprintf(mDev->devName + strlen(mDev->devName), sizeof(mDev->devName) - strlen(mDev->devName), "+%s", dev->devName);
    // First time, copy the plain name
    } else {
      strncpy(mDev->devName, dev->devName, MAXNAMESIZE);
    }
  }

  // Check link layers
  mcclIbDev* dev0 = mcclIbDevs + props->devs[0];
  for (int i = 1; i < props->ndevs; i++) {
    if (props->devs[i] >= mcclNIbDevs) {
      WARN("NET/IB : Cannot use physical device %d, max %d", props->devs[i], mcclNIbDevs);
      return mcclInvalidUsage;
    }
    mcclIbDev* dev = mcclIbDevs + props->devs[i];
    if (dev->link != dev0->link) {
      WARN("NET/IB : Attempted to merge incompatible devices: [%d]%s:%d/%s and [%d]%s:%d/%s. Try selecting NICs of only one link type using MCCL_IB_HCA",
        props->devs[0], dev0->devName, dev0->portNum, MCCL_IB_LLSTR(dev0->link), props->devs[i], dev->devName, dev->portNum, MCCL_IB_LLSTR(dev->link));
      return mcclInvalidUsage;
    }
  }

  *d = mcclNMergedIbDevs++;
  INFO(MCCL_NET, "NET/IB : Made virtual device [%d] name=%s speed=%d ndevs=%d", *d, mDev->devName, mDev->speed, mDev->vProps.ndevs);
  return mcclSuccess;
}

mcclResult_t mcclIbMakeVDevice(int* d, mcclNetVDeviceProps_t* props) {
  std::lock_guard<std::mutex> lock(mcclIbMutex);
  mcclResult_t res = mcclIbMakeVDeviceInternal(d, props);
  return res;

}

mcclResult_t mcclIbSetNetAttr(void *ctx, mcclNetAttr_t *netAttr) {
  (void)ctx;
  (void)netAttr;
  return mcclSuccess;
}

mcclResult_t mcclIbFinalizeDevices(void) {
  netRefCount--;
  return mcclSuccess;
}

mcclResult_t mcclIbInitDevices(mcclDebugLogger_t logFunction, mcclProfilerCallback_t profFunction) {
  mcclResult_t ret = mcclSuccess;
  if (netRefCount++) return ret;
  mcclProfilerFunction = profFunction;
  if (mcclParamIbDisable()) return mcclInternalError;
  ret = mcclIbEnlbSetup();
  if (ret != mcclSuccess) {
    netRefCount--;
    return ret;
  }
  static int shownIbHcaEnv = 0;
  if(wrap_ibv_symbols() != mcclSuccess) { return mcclInternalError; }
  if(wrap_mlx5dv_symbols() != mcclSuccess) { INFO(MCCL_NET, "NET/IB : Failed to open mlx5dv symbols. Advance features like CX-8 Direct-NIC will be disabled."); }

  if (mcclNIbDevs == -1) {
    std::lock_guard<std::mutex> lock(mcclIbMutex);
    wrap_ibv_fork_init();
    if (mcclNIbDevs == -1) {
      int nIpIfs = 0;
      mcclNIbDevs = 0;
      mcclNMergedIbDevs = 0;
      MCCLCHECK(mcclFindInterfaces(mcclIbIfName, &mcclIbIfAddr, MAX_IF_NAME_SIZE, 1, &nIpIfs));
      if (nIpIfs != 1) {
        WARN("NET/IB : No IP interface found.");
        ret = mcclInternalError;
        goto fail;
      }

      // Detect IB cards
      int nIbDevs;
      struct ibv_device** devices;

      // Check if user defined which IB device:port to use
      const char* userIbEnv = mcclGetEnv("MCCL_IB_HCA");
      if (userIbEnv != NULL && shownIbHcaEnv++ == 0) INFO(MCCL_NET|MCCL_ENV, "MCCL_IB_HCA set to %s", userIbEnv);
      struct netIf userIfs[MAX_IB_DEVS];
      bool searchNot = userIbEnv && userIbEnv[0] == '^';
      if (searchNot) userIbEnv++;
      bool searchExact = userIbEnv && userIbEnv[0] == '=';
      if (searchExact) userIbEnv++;
      int nUserIfs = parseStringList(userIbEnv, userIfs, MAX_IB_DEVS);

      if (mcclSuccess != wrap_ibv_get_device_list(&devices, &nIbDevs)) { ret = mcclInternalError; goto fail; }

      for (int d=0; d<nIbDevs && mcclNIbDevs<MAX_IB_DEVS; d++) {
        struct ibv_context * context = NULL;
        if (mcclSuccess != wrap_ibv_open_device(&context, devices[d]) || context == NULL) {
          WARN("NET/IB : Unable to open device %s", devices[d]->name);
          continue;
        }
        char dataDirectDevicePath[PATH_MAX] = "/sys";
        int devCount = /*undefined*/-1, devOffset = 0;
        enum mcclIbProvider ibProvider = wrap_mlx5dv_is_supported(devices[d]) ? IB_PROVIDER_MLX5 : IB_PROVIDER_NONE;

        int nPorts = 0;
        struct ibv_device_attr devAttr;
        memset(&devAttr, 0, sizeof(devAttr));
        if (mcclSuccess != wrap_ibv_query_device(context, &devAttr)) {
          WARN("NET/IB : Unable to query device %s", devices[d]->name);
          if (mcclSuccess != wrap_ibv_close_device(context)) { ret = mcclInternalError; goto fail; }
          continue;
        }
        for (int port_num = 1; port_num <= devAttr.phys_port_cnt; port_num++) {
            struct ibv_port_attr portAttr;
            if (mcclSuccess != wrap_ibv_query_port(context, port_num, &portAttr)) {
              WARN("NET/IB : Unable to query port_num %d", port_num);
              continue;
            }
            if (portAttr.state != IBV_PORT_ACTIVE) continue;
            if (portAttr.link_layer != IBV_LINK_LAYER_INFINIBAND && portAttr.link_layer != IBV_LINK_LAYER_ETHERNET) continue;

            // check against user specified HCAs/ports
            if (! (matchIfList(devices[d]->name, port_num, userIfs, nUserIfs, searchExact) ^ searchNot)) {
              continue;
            }

            // check for mlx5 data direct support only once for a each device
            if (devCount == -1) {
              devCount = 1;
              devOffset = 0;
              if (mcclParamIbDataDirect() > 0 && ibProvider == IB_PROVIDER_MLX5 && mcclMlx5dvDmaBufCapable(context)) {
                int pathLen = strlen(dataDirectDevicePath);
                mcclResult_t res = wrap_mlx5dv_get_data_direct_sysfs_path(context, dataDirectDevicePath + pathLen, sizeof(dataDirectDevicePath) - pathLen);
                if (res == mcclSuccess) {
                  // data direct devices are exposed twice: with the C2C + PCIe link and with the data direct link
                  devCount = 2;
                  // by default only expose the data direct NIC (devOffset = 1), unless set to 2 by the user
                  devOffset = (mcclParamIbDataDirect() == 2) ? 0 : 1;
                  INFO(MCCL_INIT | MCCL_NET, "NET/IB: Data Direct DMA Interface is detected for device %s", devices[d]->name);
                } else if (res == mcclInvalidArgument) {
                  TRACE(MCCL_NET, "NET/IB: Device %s does not support Data Direct DMA.", devices[d]->name);
                } else {
                  WARN("NET/IB: Error in mlx5dv_get_data_direct_sysfs_path with device %s", devices[d]->name);
                  return res;
                }
              }
            }
            for (int dev = devOffset; dev < devCount; ++dev) {
              mcclIbDevs[mcclNIbDevs].device = d;
              mcclIbDevs[mcclNIbDevs].ibProvider = ibProvider;
              mcclIbDevs[mcclNIbDevs].guid = devAttr.sys_image_guid;
              mcclIbDevs[mcclNIbDevs].portAttr = portAttr;
              mcclIbDevs[mcclNIbDevs].portNum = port_num;
              mcclIbDevs[mcclNIbDevs].link = portAttr.link_layer;
              if (portAttr.active_speed_ex) {
                // A non-zero active_speed_ex indicates XDR rate (0x100) or higher
                mcclIbDevs[mcclNIbDevs].speed = mcclIbSpeed(portAttr.active_speed_ex) * mcclIbWidth(portAttr.active_width);
              } else {
                mcclIbDevs[mcclNIbDevs].speed = mcclIbSpeed(portAttr.active_speed) * mcclIbWidth(portAttr.active_width);
              }
              if (strstr(devices[d]->name, "mlx5_bond") != NULL)
              {
                mcclIbDevs[mcclNIbDevs].speed *= 2;
              }
              mcclIbDevs[mcclNIbDevs].context = context;
              mcclIbDevs[mcclNIbDevs].pdRefs = 0;
              mcclIbDevs[mcclNIbDevs].pd = NULL;
              if (dev == 0) {
                strncpy(mcclIbDevs[mcclNIbDevs].devName, devices[d]->name, MAXNAMESIZE);
                MCCLCHECKGOTO(mcclIbGetPciPath(mcclIbDevs[mcclNIbDevs].devName, &mcclIbDevs[mcclNIbDevs].pciPath, &mcclIbDevs[mcclNIbDevs].realPort), ret, fail);
              } else {
                snprintf(mcclIbDevs[mcclNIbDevs].devName, MAXNAMESIZE, "%s_dma", devices[d]->name);
                MCCLCHECK(mcclCalloc(&mcclIbDevs[mcclNIbDevs].pciPath, PATH_MAX));
                strncpy(mcclIbDevs[mcclNIbDevs].pciPath, dataDirectDevicePath, PATH_MAX);
                mcclIbDevs[mcclNIbDevs].capsProvider.mlx5.dataDirect = 1;
              }
              mcclIbDevs[mcclNIbDevs].maxQp = devAttr.max_qp;
              mcclIbDevs[mcclNIbDevs].mrCache.capacity = 0;
              mcclIbDevs[mcclNIbDevs].mrCache.population = 0;
              mcclIbDevs[mcclNIbDevs].mrCache.slots = NULL;
              MCCLCHECK(mcclIbStatsInit(&mcclIbDevs[mcclNIbDevs].stats));

              // Enable ADAPTIVE_ROUTING by default on IB networks
              // But allow it to be overloaded by an env parameter
              mcclIbDevs[mcclNIbDevs].ar = (portAttr.link_layer == IBV_LINK_LAYER_INFINIBAND) ? 1 : 0;
              if (mcclParamIbAdaptiveRouting() != -2) mcclIbDevs[mcclNIbDevs].ar = mcclParamIbAdaptiveRouting();

              INFO(MCCL_NET, "NET/IB: [%d] %s:%s:%d/%s provider=%s speed=%d context=%p pciPath=%s ar=%d", d, devices[d]->name, devices[d]->dev_name,
                   mcclIbDevs[mcclNIbDevs].portNum, MCCL_IB_LLSTR(portAttr.link_layer), ibProviderName[mcclIbDevs[mcclNIbDevs].ibProvider], mcclIbDevs[mcclNIbDevs].speed, context,
                   mcclIbDevs[mcclNIbDevs].pciPath, mcclIbDevs[mcclNIbDevs].ar);

              PTHREADCHECKGOTO(pthread_create(&mcclIbAsyncThread, NULL, mcclIbAsyncThreadMain, mcclIbDevs + mcclNIbDevs), "pthread_create", ret, fail);
              mcclSetThreadName(mcclIbAsyncThread, "MCCL IbAsync %2d", mcclNIbDevs);
              PTHREADCHECKGOTO(pthread_detach(mcclIbAsyncThread), "pthread_detach", ret, fail); // will not be pthread_join()'d

              // Add this plain physical device to the list of virtual devices
              int vDev;
              mcclNetVDeviceProps_t vProps = {0};
              vProps.ndevs = 1;
              vProps.devs[0] = mcclNIbDevs;
              MCCLCHECK(mcclIbMakeVDeviceInternal(&vDev, &vProps));

              mcclNIbDevs++;
              nPorts++;
            }
        }
        if (nPorts == 0 && mcclSuccess != wrap_ibv_close_device(context)) { ret = mcclInternalError; goto fail; }
      }

      if (nIbDevs && (mcclSuccess != wrap_ibv_free_device_list(devices))) { ret = mcclInternalError; goto fail; }
    }
    if (mcclNIbDevs == 0) {
      INFO(MCCL_INIT|MCCL_NET, "NET/IB : No device found.");
    }

    // Print out all net devices to the user (in the same format as before)
    char line[2048];
    line[0] = '\0';
    // Determine whether RELAXED_ORDERING is enabled and possible
    mcclIbRelaxedOrderingEnabled = mcclIbRelaxedOrderingCapable();
    for (int d = 0; d < mcclNIbDevs; d++) {
        snprintf(line+strlen(line), sizeof(line)-strlen(line), " [%d]%s:%d/%s", d, mcclIbDevs[d].devName,
          mcclIbDevs[d].portNum, MCCL_IB_LLSTR(mcclIbDevs[d].link));
    }
    char addrline[SOCKET_NAME_MAXLEN+1];
    INFO(MCCL_INIT|MCCL_NET, "NET/IB : Using%s %s; OOB %s:%s", line, mcclIbRelaxedOrderingEnabled ? "[RO]" : "",
          mcclIbIfName, mcclSocketToString(&mcclIbIfAddr, addrline));

  }
exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclIbInit(void** ctx, uint64_t commId, mcclNetCommConfig_t* config, mcclDebugLogger_t logFunction, mcclProfilerCallback_t profFunction) {
  mcclResult_t ret = mcclSuccess;
  mcclNetCommConfig_t* netCommConfig = nullptr;
  MCCLCHECK(mcclIbInitDevices(logFunction, profFunction));
  MCCLCHECK(mcclCalloc(&netCommConfig, 1));
  netCommConfig->trafficClass = config->trafficClass;
  *ctx = (void *)netCommConfig;
  return ret;
}

mcclResult_t mcclIbDevices(int* ndev) {
  *ndev = mcclNMergedIbDevs;
  return mcclSuccess;
}

mcclResult_t mcclIbLogPhysicalDevice(int logicalDev, int physicalDev, const char* role) {
  if (physicalDev < 0 || physicalDev >= mcclNIbDevs) {
    WARN("NET/IB PHYSICAL_DEVICE role=%s logicalDev=%d invalid physicalDev=%d available=%d",
         role ? role : "unknown", logicalDev, physicalDev, mcclNIbDevs);
    return mcclInvalidUsage;
  }
  struct mcclIbDev* ibDev = mcclIbDevs + physicalDev;
  const char* pciPath = ibDev->pciPath ? ibDev->pciPath : "none";
  const char* bdf = strrchr(pciPath, '/');
  bdf = bdf ? bdf + 1 : pciPath;
  INFO(MCCL_NET,
       "NET/IB DEVICE role=%s virtualDev=%d name=%s physicalMembers=1 speed=%d",
       role ? role : "unknown", logicalDev, ibDev->devName, ibDev->speed);
  INFO(MCCL_NET,
       "NET/IB DEVICE_MEMBER role=%s virtualDev=%d member=0 physicalDev=%d name=%s port=%d bdf=%s pciPath=%s guid=%llx",
       role ? role : "unknown", logicalDev, physicalDev, ibDev->devName,
       ibDev->portNum + ibDev->realPort, bdf, pciPath,
       (unsigned long long)ibDev->guid);
  return mcclSuccess;
}

mcclResult_t mcclIbLogDevice(int dev, const char* role) {
  if (dev < 0 || dev >= mcclNMergedIbDevs) {
    WARN("NET/IB DEVICE role=%s invalid virtualDev=%d available=%d",
         role ? role : "unknown", dev, mcclNMergedIbDevs);
    return mcclInvalidUsage;
  }

  struct mcclIbMergedDev* mergedDev = mcclIbMergedDevs + dev;
  INFO(MCCL_NET,
       "NET/IB DEVICE role=%s virtualDev=%d name=%s physicalMembers=%d speed=%d",
       role ? role : "unknown", dev, mergedDev->devName,
       mergedDev->vProps.ndevs, mergedDev->speed);
  for (int m=0; m<mergedDev->vProps.ndevs; m++) {
    int physicalDev = mergedDev->vProps.devs[m];
    if (physicalDev < 0 || physicalDev >= mcclNIbDevs) {
      WARN("NET/IB DEVICE_MEMBER role=%s virtualDev=%d member=%d invalid physicalDev=%d available=%d",
           role ? role : "unknown", dev, m, physicalDev, mcclNIbDevs);
      return mcclInvalidUsage;
    }
    struct mcclIbDev* ibDev = mcclIbDevs + physicalDev;
    const char* pciPath = ibDev->pciPath ? ibDev->pciPath : "none";
    const char* bdf = strrchr(pciPath, '/');
    bdf = bdf ? bdf + 1 : pciPath;
    INFO(MCCL_NET,
         "NET/IB DEVICE_MEMBER role=%s virtualDev=%d member=%d physicalDev=%d name=%s port=%d bdf=%s pciPath=%s guid=%llx",
         role ? role : "unknown", dev, m, physicalDev, ibDev->devName,
         ibDev->portNum + ibDev->realPort, bdf, pciPath,
         (unsigned long long)ibDev->guid);
  }
  return mcclSuccess;
}

mcclResult_t mcclIbGetPhysProperties(int dev, mcclNetProperties_t* props) {
  struct mcclIbDev* ibDev = mcclIbDevs + dev;
  std::lock_guard<std::mutex> lock(ibDev->mutex);
  props->name = ibDev->devName;
  props->speed = ibDev->speed;
  props->pciPath = ibDev->pciPath;
  props->guid = ibDev->guid;
  props->ptrSupport = MCCL_PTR_HOST;
  if (mcclIbGdrSupport() == mcclSuccess) {
    props->ptrSupport |= MCCL_PTR_MUSA; // GDR support via nv_peermem
  }
  props->regIsGlobal = 1;
  if (mcclIbDmaBufSupport(dev) == mcclSuccess) {
    props->ptrSupport |= MCCL_PTR_DMABUF; // GDR support via DMA-BUF
  }
  props->forceFlush = 0;
  if (ibDev->capsProvider.mlx5.dataDirect) {
    props->forceFlush = 1;
  }
  props->latency = 0; // Not set
  props->port = ibDev->portNum + ibDev->realPort;
  props->maxComms = ibDev->maxQp;
  props->maxRecvs = MCCL_NET_IB_MAX_RECVS;
  props->netDeviceType    = MCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = MCCL_NET_DEVICE_INVALID_VERSION;
  props->maxP2pBytes = MCCL_MAX_NET_SIZE_BYTES;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  return mcclSuccess;
}

mcclResult_t mcclIbGetProperties(int dev, mcclNetProperties_t* props) {
  if (dev >= mcclNMergedIbDevs) {
    WARN("NET/IB : Requested properties for vNic %d, only %d vNics have been created", dev, mcclNMergedIbDevs);
    return mcclInvalidUsage;
  }
  struct mcclIbMergedDev* mergedDev = mcclIbMergedDevs + dev;
  // Take the rest of the properties from an arbitrary sub-device (should be the same)
  MCCLCHECK(mcclIbGetPhysProperties(mergedDev->vProps.devs[0], props));
  props->name = mergedDev->devName;
  props->speed = mergedDev->speed;
  memcpy(&props->vProps, &mergedDev->vProps, sizeof(mcclNetVDeviceProps_t));
  return mcclSuccess;
}

mcclResult_t mcclIbFinalize(void* ctx) {
  free(ctx);
  return mcclIbFinalizeDevices();
}
