/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "mccl.h"
#include "core.h"
#include "socket.h"
#include "net.h"
#include "graph.h"
#include "utils.h"
#include "param.h"
#include "profiler/net_ib.h"

#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <poll.h>
#include <sys/types.h>
#include <unistd.h>
#include <mutex>
#define ENABLE_TIMER 0
#include "timer.h"

#include "ibvwrap.h"
#include "mlx5/mlx5dvwrap.h"

#define MAXSUFFIXSIZE 16
#define MAXNAMESIZE (64 + MAXSUFFIXSIZE)
static char mcclIbIfName[MAX_IF_NAME_SIZE+1];
static union mcclSocketAddress mcclIbIfAddr;

struct mcclIbMr {
  uintptr_t addr;
  size_t pages;
  int refs;
  ibv_mr *mr;
};

struct mcclIbMrCache {
  struct mcclIbMr *slots;
  int capacity, population;
};

static int mcclNMergedIbDevs = -1;
#define MCCL_IB_MAX_DEVS_PER_NIC 4
#define MAX_MERGED_DEV_NAME (MAXNAMESIZE*MCCL_IB_MAX_DEVS_PER_NIC)+MCCL_IB_MAX_DEVS_PER_NIC
struct alignas(64) mcclIbMergedDev {
  mcclNetVDeviceProps_t vProps;
  int speed;
  char devName[MAX_MERGED_DEV_NAME]; // Up to MCCL_IB_MAX_DEVS_PER_NIC * name size, and a character for each '+'
};

struct mcclIbStats {
  int fatalErrorCount;
};

enum mcclIbProvider {
  IB_PROVIDER_NONE = 0,
  IB_PROVIDER_MLX5 = 1,
  IB_PROVIDER_MAX = 2,
};

const char* ibProviderName[] = {
  "None",
  "Mlx5",
};

static int mcclNIbDevs = -1;
struct alignas(64) mcclIbDev {
  std::mutex mutex;
  int device;
  uint64_t guid;
  uint8_t portNum;
  uint8_t link;
  int speed;
  ibv_context* context;
  int pdRefs;
  ibv_pd* pd;
  char devName[MAXNAMESIZE];
  char* pciPath;
  char* virtualPciPath;
  int realPort;
  int maxQp;
  float latency;
  struct mcclIbMrCache mrCache;
  int ar; // ADAPTIVE_ROUTING
  struct ibv_port_attr portAttr;
  struct mcclIbStats stats;
  int dmaBufSupported;
  enum mcclIbProvider ibProvider;
  union {
    struct {
      int dataDirect;
    } mlx5;
  } capsProvider;
};

#define MAX_IB_DEVS  32
#define MAX_IB_VDEVS MAX_IB_DEVS*8
struct mcclIbMergedDev mcclIbMergedDevs[MAX_IB_VDEVS];
struct mcclIbDev mcclIbDevs[MAX_IB_DEVS];
static std::mutex mcclIbMutex;
static int mcclIbRelaxedOrderingEnabled = 0;

// With mcclNet_v11_t the MCCL core initializes the network plugin per-communicator
// rather than once for all communicators. However, the internal plugin implementation
// still assumes the plugin is initialized only once across all communicators. The ref
// counter makes sure the plugin internally initializes only once. When per communicator
// context support is added to the plugin the ref counter can be removed.
static int netRefCount;

#define MCCL_IB_LLSTR(ll) (((ll) == IBV_LINK_LAYER_INFINIBAND) ? "IB" : (((ll) == IBV_LINK_LAYER_ETHERNET) ? "RoCE" : "UNSPECIFIED"))

#define MCCL_IB_SL_DEFAULT 0
#define MCCL_IB_TC_DEFAULT 0

MCCL_PARAM(IbGidIndex, "IB_GID_INDEX", -1);
MCCL_PARAM(IbRoutableFlidIbGidIndex, "IB_ROUTABLE_FLID_GID_INDEX", 1);
MCCL_PARAM(IbRoceVersionNum, "IB_ROCE_VERSION_NUM", 2);
MCCL_PARAM(IbTimeout, "IB_TIMEOUT", 20);
MCCL_PARAM(IbRetryCnt, "IB_RETRY_CNT", 7);
MCCL_PARAM(IbPkey, "IB_PKEY", 0);
MCCL_PARAM(IbUseInline, "IB_USE_INLINE", 0);
MCCL_PARAM(IbSl, "IB_SL", -1);
MCCL_PARAM(IbTc, "IB_TC", -1);
MCCL_PARAM(IbArThreshold, "IB_AR_THRESHOLD", 8192);
MCCL_PARAM(IbPciRelaxedOrdering, "IB_PCI_RELAXED_ORDERING", 2);
MCCL_PARAM(IbAdaptiveRouting, "IB_ADAPTIVE_ROUTING", -2);
MCCL_PARAM(IbFifoTc, "IB_FIFO_TC", -1);
MCCL_PARAM(IbAsyncEvents,"IB_RETURN_ASYNC_EVENTS",1);
// Dense alltoall traffic can trigger aggressive RoCE ECE congestion control on
// this fabric and reduce large-message bandwidth. Keep ECE opt-in by default.
MCCL_PARAM(IbEceEnable,"IB_ECE_ENABLE",0);
MCCL_PARAM(IbDataDirect,"IB_DATA_DIRECT",1);

static mcclResult_t mcclIbStatsInit(struct mcclIbStats* stat) {
  __atomic_store_n(&stat->fatalErrorCount, 0, __ATOMIC_RELAXED);
  return mcclSuccess;
}
static void mcclIbStatsFatalError(struct mcclIbStats* stat){
  __atomic_fetch_add(&stat->fatalErrorCount, 1, __ATOMIC_RELAXED);
}
static mcclResult_t mcclIbStatsCheckFatalCount(struct mcclIbStats* stat, const char* funcName) {
  if (mcclParamIbAsyncEvents() && __atomic_load_n(&stat->fatalErrorCount, __ATOMIC_RELAXED)) {
    WARN("communicator encountered a fatal error (detected in %s)\n", funcName);
    return mcclSystemError;
  }
  return mcclSuccess;
}
static void mcclIbQpFatalError(struct ibv_qp* qp) {
  mcclIbStatsFatalError((struct mcclIbStats*)qp->qp_context);
}
static void mcclIbCqFatalError(struct ibv_cq* cq) {
  mcclIbStatsFatalError((struct mcclIbStats*)cq->cq_context);
}
static void mcclIbDevFatalError(struct mcclIbDev* dev) {
  mcclIbStatsFatalError(&dev->stats);
}

// Helper function to convert IB work completion status to string
static const char* ibvWcStatusStr(enum ibv_wc_status status) {
  switch (status) {
    case IBV_WC_SUCCESS:            return "IBV_WC_SUCCESS";
    case IBV_WC_LOC_LEN_ERR:        return "IBV_WC_LOC_LEN_ERR";
    case IBV_WC_LOC_QP_OP_ERR:      return "IBV_WC_LOC_QP_OP_ERR";
    case IBV_WC_LOC_EEC_OP_ERR:     return "IBV_WC_LOC_EEC_OP_ERR";
    case IBV_WC_LOC_PROT_ERR:       return "IBV_WC_LOC_PROT_ERR";
    case IBV_WC_WR_FLUSH_ERR:       return "IBV_WC_WR_FLUSH_ERR";
    case IBV_WC_MW_BIND_ERR:        return "IBV_WC_MW_BIND_ERR";
    case IBV_WC_BAD_RESP_ERR:       return "IBV_WC_BAD_RESP_ERR";
    case IBV_WC_LOC_ACCESS_ERR:     return "IBV_WC_LOC_ACCESS_ERR";
    case IBV_WC_REM_INV_REQ_ERR:    return "IBV_WC_REM_INV_REQ_ERR";
    case IBV_WC_REM_ACCESS_ERR:     return "IBV_WC_REM_ACCESS_ERR";
    case IBV_WC_REM_OP_ERR:         return "IBV_WC_REM_OP_ERR";
    case IBV_WC_RETRY_EXC_ERR:      return "IBV_WC_RETRY_EXC_ERR";
    case IBV_WC_RNR_RETRY_EXC_ERR:  return "IBV_WC_RNR_RETRY_EXC_ERR";
    case IBV_WC_LOC_RDD_VIOL_ERR:   return "IBV_WC_LOC_RDD_VIOL_ERR";
    case IBV_WC_REM_INV_RD_REQ_ERR: return "IBV_WC_REM_INV_RD_REQ_ERR";
    case IBV_WC_REM_ABORT_ERR:      return "IBV_WC_REM_ABORT_ERR";
    case IBV_WC_INV_EECN_ERR:       return "IBV_WC_INV_EECN_ERR";
    case IBV_WC_INV_EEC_STATE_ERR:  return "IBV_WC_INV_EEC_STATE_ERR";
    case IBV_WC_FATAL_ERR:          return "IBV_WC_FATAL_ERR";
    case IBV_WC_RESP_TIMEOUT_ERR:   return "IBV_WC_RESP_TIMEOUT_ERR";
    case IBV_WC_GENERAL_ERR:        return "IBV_WC_GENERAL_ERR";
    default:                        return "UNKNOWN_STATUS";
  }
}

// Helper function to convert IB work completion opcode to string
static const char* ibvWcOpcodeStr(enum ibv_wc_opcode opcode) {
  switch (opcode) {
    case IBV_WC_SEND:               return "IBV_WC_SEND";
    case IBV_WC_RDMA_WRITE:         return "IBV_WC_RDMA_WRITE";
    case IBV_WC_RDMA_READ:          return "IBV_WC_RDMA_READ";
    case IBV_WC_COMP_SWAP:          return "IBV_WC_COMP_SWAP";
    case IBV_WC_FETCH_ADD:          return "IBV_WC_FETCH_ADD";
    case IBV_WC_BIND_MW:            return "IBV_WC_BIND_MW";
    case IBV_WC_RECV:               return "IBV_WC_RECV";
    case IBV_WC_RECV_RDMA_WITH_IMM: return "IBV_WC_RECV_RDMA_WITH_IMM";
    default:                        return "UNKNOWN_OPCODE";
  }
}
pthread_t mcclIbAsyncThread;
static void* mcclIbAsyncThreadMain(void* args) {
  struct mcclIbDev* dev = (struct mcclIbDev*)args;
  while (1) {
    struct ibv_async_event event;
    if (mcclSuccess != wrap_ibv_get_async_event(dev->context, &event)) { break; }
    char *str;
    struct ibv_cq* cq = event.element.cq;    // only valid if CQ error
    struct ibv_qp* qp = event.element.qp;    // only valid if QP error
    struct ibv_srq* srq = event.element.srq; // only valid if SRQ error
    if (mcclSuccess != wrap_ibv_event_type_str(&str, event.event_type)) { break; }
    switch (event.event_type) {
    case IBV_EVENT_DEVICE_FATAL:
      // the above is device fatal error
      WARN("NET/IB : %s:%d async fatal event: %s", dev->devName, dev->portNum, str);
      mcclIbDevFatalError(dev);
      break;
    case IBV_EVENT_CQ_ERR:
      // the above is a CQ fatal error
      WARN("NET/IB : %s:%d async fatal event on CQ (%p): %s", dev->devName, dev->portNum, cq, str);
      mcclIbCqFatalError(cq);
      break;
    case IBV_EVENT_QP_FATAL:
    case IBV_EVENT_QP_REQ_ERR:
    case IBV_EVENT_QP_ACCESS_ERR:
      // the above are QP fatal errors
      WARN("NET/IB : %s:%d async fatal event on QP (%p): %s", dev->devName, dev->portNum, qp, str);
      mcclIbQpFatalError(qp);
      break;
    case IBV_EVENT_SRQ_ERR:
      // SRQ are not used in MCCL
      WARN("NET/IB : %s:%d async fatal event on SRQ, unused for now (%p): %s", dev->devName, dev->portNum, srq, str);
      break;
    case IBV_EVENT_GID_CHANGE:
      WARN("NET/IB : %s:%d GID table changed", dev->devName, dev->portNum);
      break;
    case IBV_EVENT_PATH_MIG_ERR:
    case IBV_EVENT_PORT_ERR:
    case IBV_EVENT_PATH_MIG:
    case IBV_EVENT_PORT_ACTIVE:
    case IBV_EVENT_SQ_DRAINED:
    case IBV_EVENT_LID_CHANGE:
    case IBV_EVENT_PKEY_CHANGE:
    case IBV_EVENT_SM_CHANGE:
    case IBV_EVENT_QP_LAST_WQE_REACHED:
    case IBV_EVENT_CLIENT_REREGISTER:
    case IBV_EVENT_SRQ_LIMIT_REACHED:
      // the above are non-fatal
      WARN("NET/IB : %s:%d Got non-fatal async event: %s(%d)", dev->devName, dev->portNum, str, event.event_type);
      break;
    case IBV_EVENT_COMM_EST:
      break;
    default:
      WARN("NET/IB : %s:%d unknown event type (%d)", dev->devName, dev->portNum, event.event_type);
      break;
    }
    // acknowledgment needs to happen last to avoid user-after-free
    if (mcclSuccess != wrap_ibv_ack_async_event(&event)) { break; }
  }
  return NULL;
}

static sa_family_t envIbAddrFamily(void) {
  sa_family_t family = AF_INET;
  const char* env = mcclGetEnv("MCCL_IB_ADDR_FAMILY");
  if (env == NULL || strlen(env) == 0) {
    return family;
  }

  INFO(MCCL_ENV, "MCCL_IB_ADDR_FAMILY set by environment to %s", env);

  if (strcmp(env, "AF_INET") == 0) {
    family = AF_INET;
  } else if (strcmp(env, "AF_INET6") == 0) {
    family = AF_INET6;
  }

  return family;
}

static void* envIbAddrRange(sa_family_t af, int* mask) {
  *mask = 0;
  static struct in_addr addr;
  static struct in6_addr addr6;
  void *ret = (af == AF_INET) ? (void *)&addr : (void *)&addr6;

  const char* env = mcclGetEnv("MCCL_IB_ADDR_RANGE");
  if (NULL == env || strlen(env) == 0) {
    return NULL;
  }

  INFO(MCCL_ENV, "MCCL_IB_ADDR_RANGE set by environment to %s", env);

  char addrString[128] = { 0 };
  snprintf(addrString, 128, "%s", env);
  char *addrStrPtr = addrString;
  char *maskStrPtr = strstr(addrString, "/");
  if (NULL == maskStrPtr) {
    return NULL;
  }
  *(maskStrPtr++) = '\0';

  if (inet_pton(af, addrStrPtr, ret) == 0) {
    INFO(MCCL_INIT|MCCL_NET, "NET/IB: Ip address '%s' is invalid for family %s, ignoring address", addrStrPtr, (af == AF_INET) ? "AF_INET" : "AF_INET6");
    return NULL;
  }

  *mask = (int)strtol(maskStrPtr, NULL, 10);
  if (af == AF_INET && *mask > 32) {
    INFO(MCCL_INIT|MCCL_NET, "NET/IB: Ip address mask '%d' is invalid for family %s, ignoring mask", *mask, (af == AF_INET) ? "AF_INET" : "AF_INET6");
    *mask = 0;
    ret = NULL;
  } else if (af == AF_INET6 && *mask > 128) {
    INFO(MCCL_INIT|MCCL_NET, "NET/IB: Ip address mask '%d' is invalid for family %s, ignoring mask", *mask, (af == AF_INET) ? "AF_INET" : "AF_INET6");
    *mask = 0;
    ret = NULL;
  }

  return ret;
}

static sa_family_t getGidAddrFamily(union ibv_gid* gid) {
  const struct in6_addr *a = (struct in6_addr *)gid->raw;
  bool isIpV4Mapped = ((a->s6_addr32[0] | a->s6_addr32[1]) | (a->s6_addr32[2] ^ htonl(0x0000ffff))) == 0UL;
  bool isIpV4MappedMulticast = (a->s6_addr32[0] == htonl(0xff0e0000) && ((a->s6_addr32[1] | (a->s6_addr32[2] ^ htonl(0x0000ffff))) == 0UL));
  return (isIpV4Mapped || isIpV4MappedMulticast) ? AF_INET : AF_INET6;
}

static bool matchGidAddrPrefix(sa_family_t af, void* prefix, int prefixlen, union ibv_gid* gid) {
  struct in_addr *base = NULL;
  struct in6_addr *base6 = NULL;
  struct in6_addr *addr6 = NULL;;
  if (af == AF_INET) {
    base = (struct in_addr *)prefix;
  } else {
    base6 = (struct in6_addr *)prefix;
  }
  addr6 = (struct in6_addr *)gid->raw;

#define NETMASK(bits) (htonl(0xffffffff ^ ((1 << (32 - bits)) - 1)))

  int i = 0;
  while (prefixlen > 0 && i < 4) {
    if (af == AF_INET) {
      int mask = NETMASK(prefixlen);
      if ((base->s_addr & mask) ^ (addr6->s6_addr32[3] & mask)) {
        break;
      }
      prefixlen = 0;
      break;
    } else {
      if (prefixlen >= 32) {
        if (base6->s6_addr32[i] ^ addr6->s6_addr32[i]) {
          break;
        }
        prefixlen -= 32;
        ++i;
      } else {
        int mask = NETMASK(prefixlen);
        if ((base6->s6_addr32[i] & mask) ^ (addr6->s6_addr32[i] & mask)) {
          break;
        }
        prefixlen = 0;
      }
    }
  }

  return (prefixlen == 0) ? true : false;
}

static bool configuredGid(union ibv_gid* gid) {
  const struct in6_addr *a = (struct in6_addr *)gid->raw;
  int trailer = (a->s6_addr32[1] | a->s6_addr32[2] | a->s6_addr32[3]);
  if (((a->s6_addr32[0] | trailer) == 0UL) || ((a->s6_addr32[0] == htonl(0xfe800000)) && (trailer == 0UL))) {
    return false;
  }
  return true;
}

static bool linkLocalGid(union ibv_gid* gid) {
  const struct in6_addr *a = (struct in6_addr *)gid->raw;
  if (a->s6_addr32[0] == htonl(0xfe800000) && a->s6_addr32[1] == 0UL) {
    return true;
  }
  return false;
}

static bool validGid(union ibv_gid* gid) {
  return (configuredGid(gid) && !linkLocalGid(gid));
}

static mcclResult_t mcclIbRoceGetVersionNum(const char* deviceName, int portNum, int gidIndex, int* version) {
  char gidRoceVerStr[16] = { 0 };
  char roceTypePath[PATH_MAX] = { 0 };
  snprintf(roceTypePath, sizeof(roceTypePath), "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d", deviceName, portNum, gidIndex);

  int fd = open(roceTypePath, O_RDONLY);
  if (fd == -1) {
    WARN("NET/IB: open failed in mcclIbRoceGetVersionNum: %s", strerror(errno));
    return mcclSystemError;
  }
  int ret = read(fd, gidRoceVerStr, 15);
  close(fd);

  if (ret == -1) {
    // In containerized environments, read could return EINVAL if the GID index is not mapped to the
    // container sysfs. In this case return mcclSuccess and let the caller move to next GID index.
    if (errno == EINVAL) return mcclSuccess;
    WARN("NET/IB: read failed in mcclIbRoceGetVersionNum: %s", strerror(errno));
    return mcclSystemError;
  }

  if (strlen(gidRoceVerStr)) {
    if (strncmp(gidRoceVerStr, "IB/RoCE v1", strlen("IB/RoCE v1")) == 0 || strncmp(gidRoceVerStr, "RoCE v1", strlen("RoCE v1")) == 0) {
      *version = 1;
    } else if (strncmp(gidRoceVerStr, "RoCE v2", strlen("RoCE v2")) == 0) {
      *version = 2;
    }
  }

  return mcclSuccess;
}

static mcclResult_t mcclUpdateGidIndex(struct ibv_context* context, uint8_t portNum, sa_family_t af, void* prefix, int prefixlen, int roceVer, int gidIndexCandidate, int* gidIndex) {
  union ibv_gid gid, gidCandidate;
  MCCLCHECK(wrap_ibv_query_gid(context, portNum, *gidIndex, &gid));
  MCCLCHECK(wrap_ibv_query_gid(context, portNum, gidIndexCandidate, &gidCandidate));

  sa_family_t usrFam = af;
  sa_family_t gidFam = getGidAddrFamily(&gid);
  sa_family_t gidCandidateFam = getGidAddrFamily(&gidCandidate);
  bool gidCandidateMatchSubnet = matchGidAddrPrefix(usrFam, prefix, prefixlen, &gidCandidate);

  if (gidCandidateFam != gidFam && gidCandidateFam == usrFam && gidCandidateMatchSubnet) {
    *gidIndex = gidIndexCandidate;
  } else {
    if (gidCandidateFam != usrFam || !validGid(&gidCandidate) || !gidCandidateMatchSubnet) {
      return mcclSuccess;
    }
    int usrRoceVer = roceVer;
    int gidRoceVerNum, gidRoceVerNumCandidate = -1;
    const char* deviceName = wrap_ibv_get_device_name(context->device);
    MCCLCHECK(mcclIbRoceGetVersionNum(deviceName, portNum, *gidIndex, &gidRoceVerNum));
    MCCLCHECK(mcclIbRoceGetVersionNum(deviceName, portNum, gidIndexCandidate, &gidRoceVerNumCandidate));
    if ((gidRoceVerNum != gidRoceVerNumCandidate || !validGid(&gid)) && gidRoceVerNumCandidate == usrRoceVer) {
      *gidIndex = gidIndexCandidate;
    }
  }

  return mcclSuccess;
}

// GID Format
// global:  |              64b  - subnet-prefix                |                 64b - EUI                          |
// raw   :  | 10b fixed | 22b 0 | 16b FLID | 16b subnet-prefix |                 64b - EUI                          |
static uint16_t mcclIbExtractLocalSubnetPrefix(uint64_t subnet_prefix)
{
  return (be64toh(subnet_prefix) & 0xffff);
}

static int mcclIbExtractFlid (union ibv_gid *gid)
{
  return ntohs(*((uint16_t*)((uintptr_t)(gid->raw) + 4)));
}

static mcclResult_t mcclIbGetGidIndex(struct ibv_context *context, uint8_t portNum, struct ibv_port_attr* portAttr, int *gidIndex) {
  int gidTblLen = portAttr->gid_tbl_len;

  //for IB, choose GID Index that will have routable FLID if present
  if (portAttr->link_layer == IBV_LINK_LAYER_INFINIBAND) {
    union ibv_gid gid;
    int routableGidIndex = mcclParamIbRoutableFlidIbGidIndex();
    if (routableGidIndex < gidTblLen) {
      MCCLCHECK(wrap_ibv_query_gid(context, portNum, routableGidIndex, &gid));
      if (mcclIbExtractFlid(&gid) != 0) {
        *gidIndex = routableGidIndex;
        return mcclSuccess;
      }
    }
    *gidIndex = 0;
    return mcclSuccess;
  }

  //for ROCE
  *gidIndex = mcclParamIbGidIndex();
  if (*gidIndex >= 0) {
    return mcclSuccess;
  }

  sa_family_t userAddrFamily = envIbAddrFamily();
  int userRoceVersion = mcclParamIbRoceVersionNum();
  int prefixlen;
  void *prefix = envIbAddrRange(userAddrFamily, &prefixlen);

  *gidIndex = 0;
  for (int gidIndexNext = 1; gidIndexNext < gidTblLen; ++gidIndexNext) {
    MCCLCHECK(mcclUpdateGidIndex(context, portNum, userAddrFamily, prefix, prefixlen, userRoceVersion, gidIndexNext, gidIndex));
  }

  return mcclSuccess;
}

MCCL_PARAM(IbDisable, "IB_DISABLE", 0);
MCCL_PARAM(IbMergeVfs, "IB_MERGE_VFS", 1);
MCCL_PARAM(IbMergeNics, "IB_MERGE_NICS", 1);

// Returns 0 if this is the path of two VFs of the same physical device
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

static int ibvWidths[] = { 1, 4, 8, 12, 2 };
static int ibvSpeeds[] = {
  2500,  /* SDR */
  5000,  /* DDR */
  10000, /* QDR */
  10000, /* QDR */
  14000, /* FDR */
  25000, /* EDR */
  50000, /* HDR */
  100000, /* NDR */
  200000  /* XDR */
};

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

// Determine whether RELAXED_ORDERING is enabled and possible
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

static mcclProfilerCallback_t mcclProfilerFunction;

static mcclResult_t mcclIbFinalizeDevices(void) {
  netRefCount--;
  return mcclSuccess;
}

static mcclResult_t mcclIbInitDevices(mcclDebugLogger_t logFunction, mcclProfilerCallback_t profFunction) {
  mcclResult_t ret = mcclSuccess;
  if (netRefCount++) return ret;
  mcclProfilerFunction = profFunction;
  if (mcclParamIbDisable()) return mcclInternalError;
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

// Detect whether GDR can work on a given NIC with the current MUSA device
// Returns :
// mcclSuccess : GDR works
// mcclSystemError : no module or module loaded but not supported by GPU
#define KNL_MODULE_LOADED(a) ((access(a, F_OK) == -1) ? 0 : 1)
static int mcclIbGdrModuleLoaded = 0; // 1 = true, 0 = false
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

static __thread int ibDmaSupportInitDev; // which device to init, must be thread local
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
// Detect whether DMA-BUF support is present in the kernel
// Returns :
// mcclSuccess : DMA-BUF support is available
// mcclSystemError : DMA-BUF is not supported by the kernel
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

#define MCCL_NET_IB_MAX_RECVS 8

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

// We need to support MCCL_NET_MAX_REQUESTS for each concurrent receive
#define MAX_REQUESTS (MCCL_NET_MAX_REQUESTS*MCCL_NET_IB_MAX_RECVS)
static_assert(MAX_REQUESTS <= 256, "request id are encoded in wr_id and we need up to 8 requests ids per completion");

#define MCCL_IB_MAX_QPS 128

// Per-QP connection metatdata
struct mcclIbQpInfo {
  uint32_t qpn;

  // Fields needed for ece (enhanced connection establishment)
  struct ibv_ece ece;
  int ece_supported;
  int devIndex;
};

// Per-Dev connection metadata
struct mcclIbDevInfo {
  uint32_t lid;
  uint8_t ib_port;
  enum ibv_mtu mtu;
  uint8_t link_layer;

  // For RoCE and IB Rounter
  union ibv_gid gid;

  // FIFO RDMA info
  uint32_t fifoRkey;

  //remote dev info
  union ibv_gid remoteGid;
};

// Struct containing everything needed to establish connections
struct mcclIbConnectionMetadata {
  struct mcclIbQpInfo qpInfo[MCCL_IB_MAX_QPS];
  struct mcclIbDevInfo devs[MCCL_IB_MAX_DEVS_PER_NIC];
  char devName[MAX_MERGED_DEV_NAME];
  uint64_t fifoAddr;
  int ndevs;
  int tc;
  int sl;
};

enum mcclIbCommState {
  mcclIbCommStateStart = 0,
  mcclIbCommStateConnect = 1,
  mcclIbCommStateAccept = 3,
  mcclIbCommStateSend = 4,
  mcclIbCommStateRecv = 5,
  mcclIbCommStateConnecting = 6,
  mcclIbCommStateConnected = 7,
  mcclIbCommStatePendingReady = 8,
  mcclIbCommStateSendDevList = 9,
  mcclIbCommStateRecvDevList = 10,
};

struct mcclIbCommStage {
  enum mcclIbCommState state;
  int offset;
  void* buffer;
  void* comm;
};

struct mcclIbHandle {
  union mcclSocketAddress connectAddr; // Filled by the target
  uint64_t magic; // random number to help debugging
  struct mcclIbCommStage stage; // Used by the other side when connecting
};

// Retain local RoCE address for error logging
struct mcclIbGidInfo {
  uint8_t link_layer;
  union ibv_gid localGid;
  int32_t localGidIndex;
};

#define MCCL_NET_IB_REQ_UNUSED 0
#define MCCL_NET_IB_REQ_SEND 1
#define MCCL_NET_IB_REQ_RECV 2
#define MCCL_NET_IB_REQ_FLUSH 3
#define MCCL_NET_IB_REQ_GIN_IPUT 4
const char* reqTypeStr[] = { "Unused", "Send", "Recv", "Flush", "IPut" };

#define MAX_QPS_PER_REQ 8
struct mcclProfilerInfo {
  void* qpEventHandles[MAX_QPS_PER_REQ];
  int qpIndex[MAX_QPS_PER_REQ];
  int nEventHandles;
  mcclProfilerNetIbDescr_v1_t data;
  void* pHandle;
};

struct mcclIbRequest {
  struct mcclIbNetCommBase* base;
  int type;
  struct mcclSocket* sock;
  int events[MCCL_IB_MAX_DEVS_PER_NIC];
  struct mcclIbNetCommDevBase* devBases[MCCL_IB_MAX_DEVS_PER_NIC];
#ifdef MCCL_ENABLE_NET_PROFILING
  struct mcclProfilerInfo pInfo[MCCL_NET_IB_MAX_RECVS];
#endif
  int nreqs;
  union {
    struct {
      int size;
      void* data;
      uint32_t lkeys[MCCL_IB_MAX_DEVS_PER_NIC];
      int offset;
    } send;
    struct {
      int* sizes;
    } recv;
    struct {
      int rank;
    } iput;
  };
};

struct mcclIbNetCommDevBase {
  int ibDevN;
  struct ibv_pd* pd;
  struct ibv_cq* cq;
  uint64_t pad[2];
  struct mcclIbGidInfo gidInfo;
};

struct mcclIbListenComm {
  int dev;
  struct mcclSocket sock;
  struct mcclIbCommStage stage;
};

struct mcclIbSendFifo {
  uint64_t addr;
  uint64_t size;
  uint32_t rkeys[MCCL_IB_MAX_DEVS_PER_NIC];
  uint32_t nreqs;
  uint32_t tag;
  uint64_t idx;
  char padding[16];
};

struct mcclIbQp {
  struct ibv_qp* qp;
  int devIndex;
  int remDevIdx;
};

struct mcclIbRemSizesFifo {
  int elems[MAX_REQUESTS][MCCL_NET_IB_MAX_RECVS];
  uint64_t fifoTail;
  uint64_t addr;
  uint32_t rkeys[MCCL_IB_MAX_DEVS_PER_NIC];
  uint32_t flags;
  struct ibv_mr* mrs[MCCL_IB_MAX_DEVS_PER_NIC];
  struct ibv_sge sge;
};

// A per-dev struct for netIbSendComm
struct alignas(8) mcclIbSendCommDev {
  struct mcclIbNetCommDevBase base;
  struct ibv_mr* fifoMr;
  struct ibv_mr* putSignalScratchpadMr;
};


// Wrapper to track an MR per-device, if needed
struct mcclIbMrHandle {
  ibv_mr* mrs[MCCL_IB_MAX_DEVS_PER_NIC];
};

struct alignas(32) mcclIbNetCommBase {
  mcclNetVDeviceProps_t vProps;
  bool isSend;
  struct mcclIbRequest reqs[MAX_REQUESTS];
  struct mcclIbQp qps[MCCL_IB_MAX_QPS];
  int nqps;
  int qpIndex;
  int devIndex;
  struct mcclSocket sock;
  int ready;
  // Track necessary remDevInfo here
  int nRemDevs;
  int nDataQps;
  struct mcclIbDevInfo remDevs[MCCL_IB_MAX_DEVS_PER_NIC];
  // statistics about the comm
  struct mcclIbStats stats;
};

struct mcclIbSendComm {
  struct mcclIbNetCommBase base;
  // Start with fifo and ibv structs as they have alignment restrictions
  struct mcclIbSendFifo fifo[MAX_REQUESTS][MCCL_NET_IB_MAX_RECVS];
  struct ibv_sge sges[MCCL_NET_IB_MAX_RECVS];
  struct ibv_send_wr wrs[MCCL_NET_IB_MAX_RECVS + 1];
  // Each dev correlates to a mergedIbDev
  struct mcclIbSendCommDev devs[MCCL_IB_MAX_DEVS_PER_NIC];
  struct mcclIbRequest* fifoReqs[MAX_REQUESTS][MCCL_NET_IB_MAX_RECVS];
  struct mcclIbRemSizesFifo remSizesFifo;
  uint64_t fifoHead;
  int ar; // Use adaptive routing when all merged devices have it enabled
  uint64_t putSignalScratchpad;
};
// The SendFifo needs to be 32-byte aligned and each element needs
// to be a 32-byte multiple, so that an entry does not get split and
// written out of order when IB Relaxed Ordering is enabled
static_assert((sizeof(struct mcclIbNetCommBase) % 32) == 0, "mcclIbNetCommBase size must be 32-byte multiple to ensure fifo is at proper offset");
static_assert((offsetof(struct mcclIbSendComm, fifo) % 32) == 0, "mcclIbSendComm fifo must be 32-byte aligned");
static_assert((sizeof(struct mcclIbSendFifo) % 32) == 0, "mcclIbSendFifo element size must be 32-byte multiples");
static_assert((offsetof(struct mcclIbSendComm, sges) % 32) == 0, "sges must be 32-byte aligned");
static_assert((offsetof(struct mcclIbSendComm, wrs) % 32) == 0, "wrs must be 32-byte aligned");

struct mcclIbGpuFlush {
  struct ibv_mr* hostMr;
  struct ibv_sge sge;
  struct mcclIbQp qp;
};

struct mcclIbRemFifo {
  struct mcclIbSendFifo elems[MAX_REQUESTS][MCCL_NET_IB_MAX_RECVS];
  uint64_t fifoTail;
  uint64_t addr;
  uint32_t flags;
};

struct alignas(16) mcclIbRecvCommDev {
  struct mcclIbNetCommDevBase base;
  struct mcclIbGpuFlush gpuFlush;
  struct ibv_mr* fifoMr;
  struct ibv_sge fifoSge;
  struct ibv_mr* sizesFifoMr;
};

struct mcclIbRecvComm {
  struct mcclIbNetCommBase base;
  struct mcclIbRecvCommDev devs[MCCL_IB_MAX_DEVS_PER_NIC];
  struct mcclIbRemFifo remFifo;
  int sizesFifo[MAX_REQUESTS][MCCL_NET_IB_MAX_RECVS];
  int gpuFlushHostMem;
  int flushEnabled;
};
static_assert((offsetof(struct mcclIbRecvComm, remFifo) % 32) == 0, "mcclIbRecvComm fifo must be 32-byte aligned");

MCCL_PARAM(IbQpsPerConn, "IB_QPS_PER_CONNECTION", 1);

static void mcclIbAddEvent(struct mcclIbRequest* req, int devIndex, struct mcclIbNetCommDevBase* base) {
  req->events[devIndex]++;
  req->devBases[devIndex] = base;
}
mcclResult_t mcclIbInitCommDevBase(int ibDevN, struct mcclIbNetCommDevBase* base, void* cq_context) {
  base->ibDevN = ibDevN;
  mcclIbDev* ibDev = mcclIbDevs + ibDevN;
  {
    std::lock_guard<std::mutex> lock(ibDev->mutex);
    if (0 == ibDev->pdRefs++) {
      MCCLCHECK(wrap_ibv_alloc_pd(&ibDev->pd, ibDev->context));
    }
    base->pd = ibDev->pd;
  }

  // Recv requests can generate 2 completions (one for the post FIFO, one for the Recv).
  MCCLCHECK(wrap_ibv_create_cq(&base->cq, ibDev->context, 2*MAX_REQUESTS*mcclParamIbQpsPerConn(), cq_context, NULL, 0));

  return mcclSuccess;
}

mcclResult_t mcclIbDestroyBase(struct mcclIbNetCommDevBase* base) {
  MCCLCHECK(wrap_ibv_destroy_cq(base->cq));

  std::lock_guard<std::mutex> lock(mcclIbDevs[base->ibDevN].mutex);
  if (0 == --mcclIbDevs[base->ibDevN].pdRefs) {
    MCCLCHECK(wrap_ibv_dealloc_pd(mcclIbDevs[base->ibDevN].pd));
  }
  return mcclSuccess;
}

mcclResult_t mcclIbCreateQp(uint8_t ib_port, struct mcclIbNetCommDevBase* base, int access_flags, void* qp_context, struct mcclIbQp* qp) {
  struct ibv_qp_init_attr qpInitAttr;
  memset(&qpInitAttr, 0, sizeof(struct ibv_qp_init_attr));
  qpInitAttr.qp_context = qp_context;
  qpInitAttr.send_cq = base->cq;
  qpInitAttr.recv_cq = base->cq;
  qpInitAttr.qp_type = IBV_QPT_RC;
  // We might send 2 messages per send (RDMA and RDMA_WITH_IMM)
  qpInitAttr.cap.max_send_wr = 2*MAX_REQUESTS;
  qpInitAttr.cap.max_recv_wr = MAX_REQUESTS;
  qpInitAttr.cap.max_send_sge = 1;
  qpInitAttr.cap.max_recv_sge = 1;
  qpInitAttr.cap.max_inline_data = mcclParamIbUseInline() ? sizeof(struct mcclIbSendFifo) : 0;
  MCCLCHECK(wrap_ibv_create_qp(&qp->qp, base->pd, &qpInitAttr));
  struct ibv_qp_attr qpAttr;
  memset(&qpAttr, 0, sizeof(struct ibv_qp_attr));
  qpAttr.qp_state = IBV_QPS_INIT;
  qpAttr.pkey_index = mcclParamIbPkey();
  qpAttr.port_num = ib_port;
  qpAttr.qp_access_flags = access_flags;
  MCCLCHECK(wrap_ibv_modify_qp(qp->qp, &qpAttr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS));
  TRACE(MCCL_NET, "NET/IB : mcclIbCreateQp port=%d dev=%d devName=%s ndevs=%d nmdevs=%d qpn=%u pkey=%u pd=%p",
    ib_port, base->ibDevN, mcclIbDevs[base->ibDevN].devName, mcclNIbDevs, mcclNMergedIbDevs, qp->qp->qp_num, qpAttr.pkey_index, base->pd);
  return mcclSuccess;
}

mcclResult_t mcclIbRtrQp(struct ibv_qp* qp, struct mcclIbGidInfo* sGidInfo, uint32_t dest_qp_num, struct mcclIbDevInfo* info, bool fifoTc, int tc, int sl) {
  struct ibv_qp_attr qpAttr;
  memset(&qpAttr, 0, sizeof(struct ibv_qp_attr));
  qpAttr.qp_state = IBV_QPS_RTR;
  qpAttr.path_mtu = info->mtu;
  qpAttr.dest_qp_num = dest_qp_num;
  qpAttr.rq_psn = 0;
  qpAttr.max_dest_rd_atomic = 1;
  qpAttr.min_rnr_timer = 12;
  if (info->link_layer == IBV_LINK_LAYER_ETHERNET) {
    qpAttr.ah_attr.is_global = 1;
    qpAttr.ah_attr.grh.dgid.global.subnet_prefix = info->gid.global.subnet_prefix;
    qpAttr.ah_attr.grh.dgid.global.interface_id = info->gid.global.interface_id;
    qpAttr.ah_attr.grh.flow_label = 0;
    qpAttr.ah_attr.grh.sgid_index = sGidInfo->localGidIndex;
    qpAttr.ah_attr.grh.hop_limit = 255;
    qpAttr.ah_attr.grh.traffic_class = fifoTc && mcclParamIbFifoTc() != -1 ? mcclParamIbFifoTc() : tc;
  } else {
    //pick lid if subnet prefixs are same, FLID if they are not
    if (mcclIbExtractLocalSubnetPrefix(sGidInfo->localGid.global.subnet_prefix) ==
		    mcclIbExtractLocalSubnetPrefix(info->gid.global.subnet_prefix)) {
        qpAttr.ah_attr.is_global = 0;
        qpAttr.ah_attr.dlid = info->lid;
    } else {
	uint16_t flid = mcclIbExtractFlid(&info->gid);
        if (flid == 0) {
          WARN("Warning: remote FLID configured as zero even when endpoints are on different subnets, using dlid as fallback");
          qpAttr.ah_attr.dlid = info->lid;
	} else {
          qpAttr.ah_attr.dlid = mcclIbExtractFlid(&info->gid);
	}
        qpAttr.ah_attr.is_global = 1;
        qpAttr.ah_attr.grh.dgid.global.subnet_prefix = info->gid.global.subnet_prefix;
        qpAttr.ah_attr.grh.dgid.global.interface_id = info->gid.global.interface_id;
        qpAttr.ah_attr.grh.sgid_index = sGidInfo->localGidIndex;
	qpAttr.ah_attr.grh.hop_limit = 255;
    }
  }
  qpAttr.ah_attr.sl = sl;
  qpAttr.ah_attr.src_path_bits = 0;
  qpAttr.ah_attr.port_num = info->ib_port;
  TRACE(MCCL_NET, "NET/IB : mcclIbRtrQp qpn=%u mtu=%d dst=%u ll=%u port=%u sl: %d tc: %d", qp->qp_num, info->mtu, dest_qp_num, info->link_layer, info->ib_port, qpAttr.ah_attr.sl, qpAttr.ah_attr.grh.traffic_class);
  MCCLCHECK(wrap_ibv_modify_qp(qp, &qpAttr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER));
  return mcclSuccess;
}

mcclResult_t mcclIbRtsQp(struct ibv_qp* qp) {
  struct ibv_qp_attr qpAttr;
  memset(&qpAttr, 0, sizeof(struct ibv_qp_attr));
  qpAttr.qp_state = IBV_QPS_RTS;
  qpAttr.timeout = mcclParamIbTimeout();
  qpAttr.retry_cnt = mcclParamIbRetryCnt();
  qpAttr.rnr_retry = 7;
  qpAttr.sq_psn = 0;
  qpAttr.max_rd_atomic = 1;
  MCCLCHECK(wrap_ibv_modify_qp(qp, &qpAttr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC));
  return mcclSuccess;
}

mcclResult_t mcclIbListen(void* ctx, int dev, void* opaqueHandle, void** listenComm) {
  mcclResult_t ret = mcclSuccess;
  struct mcclIbListenComm* comm;
  MCCLCHECK(mcclCalloc(&comm, 1));
  struct mcclIbHandle* handle = (struct mcclIbHandle*) opaqueHandle;
  static_assert(sizeof(struct mcclIbHandle) < MCCL_NET_HANDLE_MAXSIZE, "mcclIbHandle size too large");
  memset(handle, 0, sizeof(struct mcclIbHandle));
  comm->dev = dev;
  handle->magic = MCCL_SOCKET_MAGIC;
  MCCLCHECKGOTO(mcclSocketInit(&comm->sock, &mcclIbIfAddr, handle->magic, mcclSocketTypeNetIb, NULL, 1), ret, fail);
  MCCLCHECKGOTO(mcclSocketListen(&comm->sock), ret, fail);
  MCCLCHECKGOTO(mcclSocketGetAddr(&comm->sock, &handle->connectAddr), ret, fail);
  *listenComm = comm;
exit:
  return ret;
fail:
  (void)mcclSocketClose(&comm->sock);
  free(comm);
  goto exit;
}

mcclResult_t mcclIbConnect(void* ctx, int dev, void* opaqueHandle, void** sendComm, mcclNetDeviceHandle_t** /*sendDevComm*/) {
  mcclResult_t ret = mcclSuccess;
  struct mcclIbHandle* handle = (struct mcclIbHandle*) opaqueHandle;
  struct mcclIbCommStage* stage = &handle->stage;
  struct mcclIbSendComm* comm = (struct mcclIbSendComm*)stage->comm;
  int ready;
  uint8_t link_layer = IBV_LINK_LAYER_UNSPECIFIED;
  *sendComm = NULL;

  if (stage->state == mcclIbCommStateConnect)      goto ib_connect_check;
  if (stage->state == mcclIbCommStateSendDevList)  goto ib_send_dev_list;
  if (stage->state == mcclIbCommStateRecvDevList)  goto ib_recv_dev_list;
  if (stage->state == mcclIbCommStateSend)         goto ib_send;
  if (stage->state == mcclIbCommStateConnecting)   goto ib_connect;
  if (stage->state == mcclIbCommStateConnected)    goto ib_send_ready;
  if (stage->state != mcclIbCommStateStart) {
    WARN("Error: trying to connect already connected sendComm");
    return mcclInternalError;
  }
  stage->buffer = NULL;

  MCCLCHECK(mcclIbMalloc((void**)&comm, sizeof(struct mcclIbSendComm)));
  MCCLCHECKGOTO(mcclIbStatsInit(&comm->base.stats), ret, fail);
  MCCLCHECKGOTO(mcclSocketInit(&comm->base.sock, &handle->connectAddr, handle->magic, mcclSocketTypeNetIb, NULL, 1), ret, fail);
  stage->comm = comm;
  stage->state = mcclIbCommStateConnect;
  MCCLCHECKGOTO(mcclSocketConnect(&comm->base.sock), ret, fail);

ib_connect_check:
  /* since mcclSocketConnect is async, we must check if connection is complete */
  MCCLCHECKGOTO(mcclSocketReady(&comm->base.sock, &ready), ret, fail);
  if (!ready) return mcclSuccess;

  // IB Setup
  struct mcclIbMergedDev* mergedDev;
  if (dev >= mcclNMergedIbDevs) {
    WARN("NET/IB : Trying to use non-existent virtual device %d", dev);
    return mcclInternalError;
  }

  mergedDev = mcclIbMergedDevs + dev;
  comm->base.vProps = mergedDev->vProps;
  comm->base.isSend = true;
  stage->state = mcclIbCommStateSendDevList;
  stage->offset = 0;
  struct mcclIbConnectionMetadata meta;
  MCCLCHECKGOTO(mcclIbMalloc((void**)&stage->buffer, sizeof(meta)), ret, fail);
  memcpy(stage->buffer, &mergedDev->vProps, sizeof(mcclNetVDeviceProps_t));

// In the case of mismatched nDevs, we will make sure that both sides of a logical connection have the same number of RC qps
ib_send_dev_list:
  MCCLCHECK(mcclSocketProgress(MCCL_SOCKET_SEND, &comm->base.sock, stage->buffer, sizeof(mcclNetVDeviceProps_t), &stage->offset));
  if (stage->offset != sizeof(mcclNetVDeviceProps_t)) return mcclSuccess;

  stage->state = mcclIbCommStateRecvDevList;
  stage->offset = 0;

ib_recv_dev_list:
  MCCLCHECK(mcclSocketProgress(MCCL_SOCKET_RECV, &comm->base.sock, stage->buffer, sizeof(mcclNetVDeviceProps_t), &stage->offset));
  if (stage->offset != sizeof(mcclNetVDeviceProps_t)) return mcclSuccess;
  stage->offset = 0;
  mcclNetVDeviceProps_t remoteVProps;
  mcclNetCommConfig_t* config;
  memcpy(&remoteVProps, stage->buffer, sizeof(mcclNetVDeviceProps_t));
  mergedDev = mcclIbMergedDevs + dev;
  comm->base.vProps = mergedDev->vProps;
  int localNqps, remoteNqps;
  localNqps  = mcclParamIbQpsPerConn() * comm->base.vProps.ndevs; // We must have at least 1 qp per-device
  remoteNqps = mcclParamIbQpsPerConn() * remoteVProps.ndevs;
  comm->base.nqps = remoteNqps > localNqps ? remoteNqps : localNqps; // Select max nqps (local or remote)

  // Init PD, Ctx for each IB device
  comm->ar = 1; // Set to 1 for logic
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    int ibDevN = comm->base.vProps.devs[i];
    MCCLCHECKGOTO(mcclIbInitCommDevBase(ibDevN, &comm->devs[i].base, &comm->base.stats), ret, fail);
    comm->ar = comm->ar && mcclIbDevs[ibDevN].ar; // ADAPTIVE_ROUTING - if all merged devs have it enabled
  }

  memset(&meta, 0, sizeof(meta));
  meta.ndevs = comm->base.vProps.ndevs;

  // Alternate QPs between devices
  int devIndex;
  devIndex = 0;
  for (int q = 0; q < comm->base.nqps; q++) {
    mcclIbSendCommDev* commDev = comm->devs + devIndex;
    mcclIbDev* ibDev = mcclIbDevs + commDev->base.ibDevN;
    MCCLCHECKGOTO(mcclIbCreateQp(ibDev->portNum, &commDev->base, IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ, &comm->base.stats, comm->base.qps + q), ret, fail);
    comm->base.qps[q].devIndex = devIndex;
    meta.qpInfo[q].qpn      = comm->base.qps[q].qp->qp_num;
    meta.qpInfo[q].devIndex = comm->base.qps[q].devIndex;

    if (mcclParamIbEceEnable()) {
      // Query ece capabilities (enhanced connection establishment)
      MCCLCHECKGOTO(wrap_ibv_query_ece(comm->base.qps[q].qp, &meta.qpInfo[q].ece, &meta.qpInfo[q].ece_supported), ret, fail);
    } else {
      meta.qpInfo[q].ece_supported = 0;
    }
    devIndex = (devIndex + 1) % comm->base.vProps.ndevs;
  }

  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    mcclIbSendCommDev* commDev = comm->devs + i;
    mcclIbDev* ibDev = mcclIbDevs + commDev->base.ibDevN;

    // Write to the metadata struct via this pointer
    mcclIbDevInfo* devInfo = meta.devs + i;
    devInfo->ib_port       = ibDev->portNum;
    devInfo->mtu           = ibDev->portAttr.active_mtu;
    devInfo->lid           = ibDev->portAttr.lid;

    // Prepare GIN Put Signal scratchpad (for RDMA Atomic result)
    MCCLCHECKGOTO(wrap_ibv_reg_mr(&commDev->putSignalScratchpadMr, commDev->base.pd, &comm->putSignalScratchpad, sizeof(comm->putSignalScratchpad), IBV_ACCESS_LOCAL_WRITE), ret, fail);

    // Prepare my fifo
    MCCLCHECKGOTO(wrap_ibv_reg_mr(&commDev->fifoMr, commDev->base.pd, comm->fifo, sizeof(struct mcclIbSendFifo)*MAX_REQUESTS*MCCL_NET_IB_MAX_RECVS, IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE|IBV_ACCESS_REMOTE_READ), ret, fail);
    devInfo->fifoRkey = commDev->fifoMr->rkey;

    // Pack local GID info
    devInfo->link_layer = commDev->base.gidInfo.link_layer = ibDev->portAttr.link_layer;
    MCCLCHECKGOTO(mcclIbGetGidIndex(ibDev->context, ibDev->portNum, &ibDev->portAttr, &commDev->base.gidInfo.localGidIndex), ret, fail);
    MCCLCHECKGOTO(wrap_ibv_query_gid(ibDev->context, ibDev->portNum, commDev->base.gidInfo.localGidIndex, &commDev->base.gidInfo.localGid), ret, fail);
    devInfo->gid.global.subnet_prefix = commDev->base.gidInfo.localGid.global.subnet_prefix;
    devInfo->gid.global.interface_id = commDev->base.gidInfo.localGid.global.interface_id;

    // info logging
    for (int q = 0; q < comm->base.nqps; q++) {
      // Print just the QPs for this dev
      if (comm->base.qps[q].devIndex == i) {
        if (devInfo->link_layer == IBV_LINK_LAYER_INFINIBAND) { // IB
          INFO(MCCL_NET,"NET/IB: %s %d IbDev %d Port %d qpn %d mtu %d LID %d subnet-prefix %lu  FLID %d fifoRkey=0x%x fifoLkey=0x%x",
               comm->base.vProps.ndevs > 2 ? "MCCL MergedDev" : "MCCL Dev",
               dev, commDev->base.ibDevN, ibDev->portNum, meta.qpInfo[q].qpn, devInfo->mtu, devInfo->lid,
               (uint64_t)devInfo->gid.global.subnet_prefix, mcclIbExtractFlid(&devInfo->gid), devInfo->fifoRkey, commDev->fifoMr->lkey);
        } else { // RoCE
          INFO(MCCL_NET,"NET/IB: %s %d IbDev %d Port %d qpn %d mtu %d GID %ld (%lX/%lX) fifoRkey=0x%x fifoLkey=0x%x",
               comm->base.vProps.ndevs > 2 ? "MCCL MergedDev" : "MCCL Dev", dev,
               commDev->base.ibDevN, ibDev->portNum, meta.qpInfo[q].qpn, devInfo->mtu,
               (int64_t)commDev->base.gidInfo.localGidIndex,
               (uint64_t)devInfo->gid.global.subnet_prefix, devInfo->gid.global.interface_id, devInfo->fifoRkey, commDev->fifoMr->lkey);
        }
        // Log ECE info
        if (meta.qpInfo[q].ece_supported) {
          INFO(MCCL_NET,"NET/IB: IbDev %d Port %d qpn %d query_ece={supported=%d, vendor_id=0x%x, options=0x%x, comp_mask=0x%x}",
               commDev->base.ibDevN, ibDev->portNum, meta.qpInfo[q].qpn,
               meta.qpInfo[q].ece_supported, meta.qpInfo[q].ece.vendor_id, meta.qpInfo[q].ece.options, meta.qpInfo[q].ece.comp_mask);
        }
      }
    }
    if (link_layer == IBV_LINK_LAYER_UNSPECIFIED) link_layer = devInfo->link_layer;
    if (link_layer != devInfo->link_layer) {
      int ibDev0 = comm->devs[0].base.ibDevN;
      WARN("NET/IB : Attempted to connect incompatible devices: [%d]%s:%d/%s and [%d]%s:%d/%s. Try selecting NICs of only one link type using MCCL_IB_HCA",
           commDev->base.ibDevN, ibDev->devName, ibDev->portNum, MCCL_IB_LLSTR(ibDev->portAttr.link_layer), ibDev0, mcclIbDevs[ibDev0].devName, mcclIbDevs[ibDev0].portNum, MCCL_IB_LLSTR(link_layer));
      return mcclInternalError;
    }
  }
  config = (mcclNetCommConfig_t*)ctx;
  meta.fifoAddr = (uint64_t)comm->fifo;
  meta.sl = (mcclParamIbSl() != -1) ? mcclParamIbSl() : (config && config->trafficClass != MCCL_NET_TRAFFIC_CLASS_UNDEF) ? config->trafficClass : MCCL_IB_SL_DEFAULT;
  meta.tc = (mcclParamIbTc() != -1) ? mcclParamIbTc() : (config && config->trafficClass != MCCL_NET_TRAFFIC_CLASS_UNDEF) ? config->trafficClass : MCCL_IB_TC_DEFAULT;
  strncpy(meta.devName, mergedDev->devName, MAX_MERGED_DEV_NAME);

  stage->state = mcclIbCommStateSend;
  stage->offset = 0;

  memcpy(stage->buffer, &meta, sizeof(meta));

ib_send:
  MCCLCHECKGOTO(mcclSocketProgress(MCCL_SOCKET_SEND, &comm->base.sock, stage->buffer, sizeof(meta), &stage->offset), ret, fail);
  if (stage->offset != sizeof(meta)) return mcclSuccess;

  stage->state = mcclIbCommStateConnecting;
  stage->offset = 0;
  // Clear the staging buffer for re-use
  memset(stage->buffer, 0, sizeof(meta));

ib_connect:
  struct mcclIbConnectionMetadata remMeta;
  MCCLCHECKGOTO(mcclSocketProgress(MCCL_SOCKET_RECV, &comm->base.sock, stage->buffer, sizeof(mcclIbConnectionMetadata), &stage->offset), ret, fail);
  if (stage->offset != sizeof(remMeta)) return mcclSuccess;

  memcpy(&remMeta, stage->buffer, sizeof(mcclIbConnectionMetadata));

  comm->base.nRemDevs = remMeta.ndevs;

  // ensure that the remote devices have the same link layer than the local devices used in the connection.
  if (comm->base.vProps.ndevs > 0) {
    int ibDev0 = comm->devs[0].base.ibDevN;
    link_layer = mcclIbDevs[ibDev0].portAttr.link_layer;
    for (int i = 0; i < remMeta.ndevs; i++) {
      if (remMeta.devs[i].link_layer != link_layer) {
        WARN("NET/IB : Remote %s device is incompatible with the local [%d]%s:%d/%s. Try selecting NICs of only one link type using MCCL_IB_HCA",
             MCCL_IB_LLSTR(remMeta.devs[i].link_layer), ibDev0, mcclIbDevs[ibDev0].devName, mcclIbDevs[ibDev0].portNum, MCCL_IB_LLSTR(link_layer));
        return mcclInternalError;
      }
    }
  }

  // Copy remDevInfo for things like remGidInfo, remFifoAddr, etc.
  for (int i = 0; i < remMeta.ndevs; i++) {
    comm->base.remDevs[i] = remMeta.devs[i];
    comm->base.remDevs[i].remoteGid.global.interface_id = comm->base.remDevs[i].gid.global.interface_id;
    comm->base.remDevs[i].remoteGid.global.subnet_prefix = comm->base.remDevs[i].gid.global.subnet_prefix;

    // Retain remote sizes fifo info and prepare RDMA ops
    comm->remSizesFifo.rkeys[i] = remMeta.devs[i].fifoRkey;
    comm->remSizesFifo.addr = remMeta.fifoAddr;
  }

  for (int i=0; i < comm->base.vProps.ndevs; i++) {
    MCCLCHECKGOTO(wrap_ibv_reg_mr(comm->remSizesFifo.mrs+i, comm->devs[i].base.pd, &comm->remSizesFifo.elems, sizeof(int)*MAX_REQUESTS*MCCL_NET_IB_MAX_RECVS, IBV_ACCESS_REMOTE_WRITE|IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_READ), ret, fail);
  }
  comm->base.nRemDevs = remMeta.ndevs;

  for (int q = 0; q < comm->base.nqps; q++) {
    struct mcclIbQpInfo* remQpInfo   = remMeta.qpInfo + q;
    struct mcclIbDevInfo* remDevInfo = remMeta.devs + remQpInfo->devIndex;

    // Assign per-QP remDev
    comm->base.qps[q].remDevIdx = remQpInfo->devIndex;
    int devIndex = comm->base.qps[q].devIndex;
    mcclIbSendCommDev* commDev = comm->devs + devIndex;

    struct ibv_qp* qp = comm->base.qps[q].qp;
    if (remQpInfo->ece_supported) {
      struct mcclIbQp* nqp = comm->base.qps + q;
      int ibDevN = comm->devs[nqp->devIndex].base.ibDevN;
      struct mcclIbDev* ibDev = mcclIbDevs + ibDevN;
      INFO(MCCL_NET,"NET/IB: IbDev %d Port %d qpn %d set_ece={supported=%d, vendor_id=0x%x, options=0x%x, comp_mask=0x%x}",
        ibDevN, ibDev->portNum, qp->qp_num, remMeta.qpInfo[q].ece_supported, remMeta.qpInfo[q].ece.vendor_id, remMeta.qpInfo[q].ece.options, remMeta.qpInfo[q].ece.comp_mask);
      MCCLCHECKGOTO(wrap_ibv_set_ece(qp, &remQpInfo->ece, &remQpInfo->ece_supported), ret, fail);
    }

    mcclIbDev* ibDev = mcclIbDevs + commDev->base.ibDevN;
    remDevInfo->mtu = std::min(remDevInfo->mtu, ibDev->portAttr.active_mtu);
    MCCLCHECKGOTO(mcclIbRtrQp(qp, &commDev->base.gidInfo, remQpInfo->qpn, remDevInfo, false, remMeta.tc, remMeta.sl), ret, fail);
    MCCLCHECKGOTO(mcclIbRtsQp(qp), ret, fail);
  }

  comm->base.nDataQps = std::max(comm->base.vProps.ndevs, comm->base.nRemDevs);

  comm->base.ready = 1;
  stage->state = mcclIbCommStateConnected;
  stage->offset = 0;

ib_send_ready:
  MCCLCHECKGOTO(mcclSocketProgress(MCCL_SOCKET_SEND, &comm->base.sock, &comm->base.ready, sizeof(int), &stage->offset), ret, fail);
  if (stage->offset != sizeof(int)) return mcclSuccess;

  *sendComm = comm;
exit:
  if (stage->buffer) free(stage->buffer);
  stage->state = mcclIbCommStateStart;
  return ret;
fail:
  free(comm);
  goto exit;
}

MCCL_PARAM(IbWarnRailLocal, "IB_WARN_RAIL_LOCAL", 0);

mcclResult_t mcclIbCheckVProps(mcclNetVDeviceProps_t* vProps1, mcclNetVDeviceProps_t* vProps2) {
  mcclNetVDeviceProps_t  outVProps = {0};
  mcclNetVDeviceProps_t* minVProps = vProps2;
  mcclNetVDeviceProps_t* maxVProps = vProps1;
  if (vProps2->ndevs > vProps1->ndevs) {
    minVProps = vProps1;
    maxVProps = vProps2;
  }

  // Find the intersection of devices
  for (int i = 0; i < minVProps->ndevs; i++) {
    int dev = minVProps->devs[i];
    for (int j = 0; j < maxVProps->ndevs; j++) {
      // Found
      if (maxVProps->devs[j] == dev) {
        outVProps.devs[outVProps.ndevs++] = dev;
      }
    }
  }

  // In the case that at least one side has a fused NIC but there are no matching physical NICs, we should check if the user wants this
  if (mcclParamIbWarnRailLocal() && outVProps.ndevs < maxVProps->ndevs) {
    char local[128];
    int cursor = 1;
    snprintf(local, sizeof(local), "%d", vProps1->devs[0]);
    for (int i = 1; i < vProps1->ndevs; i++) {
      snprintf(local+cursor, sizeof(local)-cursor, ",%d", vProps1->devs[i]);
      cursor += 2;
    }
    char remote[128];
    snprintf(remote, sizeof(remote), "%d", vProps2->devs[0]);
    cursor = 1;
    for (int i = 1; i < vProps2->ndevs; i++) {
      snprintf(remote+cursor, sizeof(remote)-cursor, ",%d", vProps2->devs[i]);
      cursor += 2;
    }
    INFO(MCCL_NET, "NET/IB : There are mismatched physical devices between local (%s) and remote (%s). To disable this warning, set MCCL_IB_WARN_RAIL_LOCAL=0", local, remote);
  }

  return mcclSuccess;
}

MCCL_PARAM(IbGdrFlushDisable, "GDR_FLUSH_DISABLE", 0);

mcclResult_t mcclIbAccept(void* listenComm, void** recvComm, mcclNetDeviceHandle_t** /*recvDevComm*/) {
  mcclResult_t ret = mcclSuccess;
  struct mcclIbListenComm* lComm = (struct mcclIbListenComm*)listenComm;
  struct mcclIbCommStage* stage = &lComm->stage;
  struct mcclIbRecvComm* rComm = (struct mcclIbRecvComm*)stage->comm;
  int ready;
  int link_layer = IBV_LINK_LAYER_UNSPECIFIED;
  *recvComm = NULL;

  if (stage->state == mcclIbCommStateAccept)   goto ib_accept_check;
  if (stage->state == mcclIbCommStateRecvDevList) goto ib_recv_dev_list;
  if (stage->state == mcclIbCommStateSendDevList) goto ib_send_dev_list;
  if (stage->state == mcclIbCommStateRecv) goto ib_recv;
  if (stage->state == mcclIbCommStateSend) goto ib_send;
  if (stage->state == mcclIbCommStatePendingReady) goto ib_recv_ready;
  if (stage->state != mcclIbCommStateStart) {
    WARN("Listencomm in unknown state %d", stage->state);
    return mcclInternalError;
  }

  MCCLCHECK(mcclIbMalloc((void**)&rComm, sizeof(struct mcclIbRecvComm)));
  MCCLCHECKGOTO(mcclIbStatsInit(&rComm->base.stats), ret, fail);
  stage->comm = rComm;
  stage->state = mcclIbCommStateAccept;
  MCCLCHECKGOTO(mcclSocketInit(&rComm->base.sock), ret, fail);
  MCCLCHECKGOTO(mcclSocketAccept(&rComm->base.sock, &lComm->sock), ret, fail);

  // Alloc stage->buffer here to be used for all following steps
  struct mcclIbConnectionMetadata remMeta;
  stage->offset = 0;
  MCCLCHECK(mcclIbMalloc((void**)&stage->buffer, sizeof(remMeta)));

ib_accept_check:
  MCCLCHECKGOTO(mcclSocketReady(&rComm->base.sock, &ready), ret, fail);
  if (!ready) return mcclSuccess;
  stage->state = mcclIbCommStateRecvDevList;
  stage->offset = 0;

// In the case of mismatched nDevs, we will make sure that both sides of a logical connection have the same number of RC qps
ib_recv_dev_list:
  MCCLCHECK(mcclSocketProgress(MCCL_SOCKET_RECV, &rComm->base.sock, stage->buffer, sizeof(mcclNetVDeviceProps_t), &stage->offset));
  if (stage->offset != sizeof(mcclNetVDeviceProps_t)) return mcclSuccess;
  mcclNetVDeviceProps_t remoteVProps;
  memcpy(&remoteVProps, stage->buffer, sizeof(mcclNetVDeviceProps_t));
  if (lComm->dev >= mcclNMergedIbDevs) {
    WARN("NET/IB : Trying to use non-existent virtual device %d", lComm->dev);
    return mcclInternalError;
  }

  // Reduce the physical device list and store in the connection base
  struct mcclIbMergedDev* mergedDev;
  mergedDev = mcclIbMergedDevs + lComm->dev;
  MCCLCHECK(mcclIbCheckVProps(&mergedDev->vProps, &remoteVProps));
  rComm->base.vProps = mergedDev->vProps;
  memcpy(stage->buffer, &rComm->base.vProps, sizeof(mcclNetVDeviceProps_t));
  rComm->base.isSend = false;
  int localNqps, remoteNqps;
  localNqps  = mcclParamIbQpsPerConn() * rComm->base.vProps.ndevs; // We must have at least 1 qp per-device
  remoteNqps = mcclParamIbQpsPerConn() * remoteVProps.ndevs;
  rComm->base.nqps = remoteNqps > localNqps ? remoteNqps : localNqps; // Select max nqps (local or remote)

  stage->offset = 0;
  stage->state = mcclIbCommStateSendDevList;

ib_send_dev_list:
  MCCLCHECKGOTO(mcclSocketProgress(MCCL_SOCKET_SEND, &rComm->base.sock, stage->buffer, sizeof(mcclNetVDeviceProps_t), &stage->offset), ret, fail);
  if (stage->offset != sizeof(mcclNetVDeviceProps_t)) return mcclSuccess;

  stage->offset = 0;
  stage->state = mcclIbCommStateRecv;

ib_recv:
  MCCLCHECKGOTO(mcclSocketProgress(MCCL_SOCKET_RECV, &rComm->base.sock, stage->buffer, sizeof(remMeta), &stage->offset), ret, fail);
  if (stage->offset != sizeof(remMeta)) return mcclSuccess;

  /* copy back the received info */
  memcpy(&remMeta, stage->buffer, sizeof(struct mcclIbConnectionMetadata));

  // IB setup
  // Pre-declare variables because of goto
  struct mcclIbDev* ibDev;
  int ibDevN;
  struct mcclIbRecvCommDev* rCommDev;
  struct mcclIbDevInfo* remDevInfo;
  struct mcclIbQp* qp;

  mergedDev = mcclIbMergedDevs + lComm->dev;
  rComm->base.nRemDevs = remMeta.ndevs;
  if (rComm->base.nRemDevs != rComm->base.vProps.ndevs) {
    INFO(MCCL_NET, "NET/IB : Local mergedDev %s has a different number of devices=%d as remote %s %d",
      mergedDev->devName, rComm->base.vProps.ndevs, remMeta.devName, rComm->base.nRemDevs);
  }

  // Metadata to send back to requestor (sender)
  struct mcclIbConnectionMetadata meta;
  memset(&meta, 0, sizeof(meta));
  for (int i = 0; i < rComm->base.vProps.ndevs; i++) {
    rCommDev = rComm->devs + i;
    ibDevN = rComm->base.vProps.devs[i];
    MCCLCHECKGOTO(mcclIbInitCommDevBase(ibDevN, &rCommDev->base, &rComm->base.stats), ret, fail);
    ibDev = mcclIbDevs + ibDevN;
    MCCLCHECKGOTO(mcclIbGetGidIndex(ibDev->context, ibDev->portNum, &ibDev->portAttr, &rCommDev->base.gidInfo.localGidIndex), ret, fail);
    MCCLCHECKGOTO(wrap_ibv_query_gid(ibDev->context, ibDev->portNum, rCommDev->base.gidInfo.localGidIndex, &rCommDev->base.gidInfo.localGid), ret, fail);
    if (link_layer == IBV_LINK_LAYER_UNSPECIFIED) link_layer = ibDev->portAttr.link_layer;
    if (link_layer != ibDev->portAttr.link_layer) {
      int ibDev0 = rComm->devs[0].base.ibDevN;
      WARN("NET/IB : Attempted to connect incompatible devices: [%d]%s:%d/%s and [%d]%s:%d/%s. Try selecting NICs of only one link type using MCCL_IB_HCA",
           ibDevN, ibDev->devName, ibDev->portNum, MCCL_IB_LLSTR(ibDev->portAttr.link_layer), ibDev0, mcclIbDevs[ibDev0].devName, mcclIbDevs[ibDev0].portNum, MCCL_IB_LLSTR(link_layer));
      return mcclInternalError;
    }
  }

  // Copy remDevInfo for things like remGidInfo, remFifoAddr, etc.
  for (int i = 0; i < remMeta.ndevs; i++) {
    rComm->base.remDevs[i] = remMeta.devs[i];
    rComm->base.remDevs[i].remoteGid.global.interface_id  = rComm->base.remDevs[i].gid.global.interface_id;
    rComm->base.remDevs[i].remoteGid.global.subnet_prefix = rComm->base.remDevs[i].gid.global.subnet_prefix;
    if (remMeta.devs[i].link_layer != link_layer) {
      int ibDev0 = rComm->devs[0].base.ibDevN;
      WARN("NET/IB : Remote %s device is incompatible with the local [%d]%s:%d/%s. Try selecting NICs of only one link type using MCCL_IB_HCA",
           MCCL_IB_LLSTR(remMeta.devs[i].link_layer), ibDev0, mcclIbDevs[ibDev0].devName, mcclIbDevs[ibDev0].portNum, MCCL_IB_LLSTR(link_layer));
      return mcclInternalError;
    }
  }

  // Stripe QP creation across merged devs
  // Make sure to get correct remote peer dev and QP info
  int remDevIndex;
  int devIndex;
  devIndex = 0;
  for (int q = 0; q < rComm->base.nqps; q++) {
    remDevIndex = remMeta.qpInfo[q].devIndex;
    remDevInfo = remMeta.devs + remDevIndex;
    qp = rComm->base.qps+q;
    rCommDev = rComm->devs + devIndex;
    qp->remDevIdx = remDevIndex;

    // Local ibDevN
    ibDevN = rComm->devs[devIndex].base.ibDevN;
    ibDev = mcclIbDevs + ibDevN;
    MCCLCHECKGOTO(mcclIbCreateQp(ibDev->portNum, &rCommDev->base, IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC, &rComm->base.stats, qp), ret, fail);
    qp->devIndex = devIndex;
    devIndex = (devIndex + 1) % rComm->base.vProps.ndevs;

    // Set the ece (enhanced connection establishment) on this QP before RTR
    if (remMeta.qpInfo[q].ece_supported) {
      // Coverity suspects a copy-paste error below due to the use of remMeta in one argument and meta in another.
      // However, this has been confirmed to be intentional.
      // coverity[copy_paste_error]
      MCCLCHECKGOTO(wrap_ibv_set_ece(qp->qp, &remMeta.qpInfo[q].ece, &meta.qpInfo[q].ece_supported), ret, fail);
    } else {
      meta.qpInfo[q].ece_supported = 0;
    }

    MCCLCHECKGOTO(mcclIbRtrQp(qp->qp, &rCommDev->base.gidInfo, remMeta.qpInfo[q].qpn, remDevInfo, true, remMeta.tc, remMeta.sl), ret, fail);
    MCCLCHECKGOTO(mcclIbRtsQp(qp->qp), ret, fail);

    // Query the reduced ece for this QP (matching enhancements between the requestor and the responder)
    // Store this in our own qpInfo for returning to the requestor
    if (remMeta.qpInfo[q].ece_supported && meta.qpInfo[q].ece_supported) {
      MCCLCHECKGOTO(wrap_ibv_query_ece(qp->qp, &meta.qpInfo[q].ece, &meta.qpInfo[q].ece_supported), ret, fail);
    }
  }

  rComm->flushEnabled = ((mcclIbGdrSupport() == mcclSuccess || mcclIbDmaBufSupport(lComm->dev) == mcclSuccess)
                            && (mcclParamIbGdrFlushDisable() == 0)) ? 1 : 0;

  for (int i = 0; i < rComm->base.vProps.ndevs; i++) {
    rCommDev = rComm->devs + i;
    ibDev = mcclIbDevs + rCommDev->base.ibDevN;

    // Retain remote fifo info and prepare my RDMA ops
    rComm->remFifo.addr = remMeta.fifoAddr;
    MCCLCHECKGOTO(wrap_ibv_reg_mr(&rCommDev->fifoMr, rCommDev->base.pd, &rComm->remFifo.elems, sizeof(struct mcclIbSendFifo)*MAX_REQUESTS*MCCL_NET_IB_MAX_RECVS, IBV_ACCESS_REMOTE_WRITE|IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_READ), ret, fail);
    rCommDev->fifoSge.lkey = rCommDev->fifoMr->lkey;
    if (mcclParamIbUseInline()) rComm->remFifo.flags = IBV_SEND_INLINE;

    // Allocate Flush dummy buffer for GPU Direct RDMA
    if (rComm->flushEnabled) {
      MCCLCHECKGOTO(wrap_ibv_reg_mr(&rCommDev->gpuFlush.hostMr, rCommDev->base.pd, &rComm->gpuFlushHostMem, sizeof(int), IBV_ACCESS_LOCAL_WRITE), ret, fail);
      rCommDev->gpuFlush.sge.addr = (uint64_t)&rComm->gpuFlushHostMem;
      rCommDev->gpuFlush.sge.length = 1;
      rCommDev->gpuFlush.sge.lkey = rCommDev->gpuFlush.hostMr->lkey;
      MCCLCHECKGOTO(mcclIbCreateQp(ibDev->portNum, &rCommDev->base, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ, &rComm->base.stats, &rCommDev->gpuFlush.qp), ret, fail);
      struct mcclIbDevInfo devInfo;
      devInfo.lid         = ibDev->portAttr.lid;
      devInfo.link_layer  = ibDev->portAttr.link_layer;
      devInfo.ib_port     = ibDev->portNum;
      devInfo.gid.global.subnet_prefix        = rCommDev->base.gidInfo.localGid.global.subnet_prefix;
      devInfo.gid.global.interface_id         = rCommDev->base.gidInfo.localGid.global.interface_id;
      devInfo.mtu         = ibDev->portAttr.active_mtu;
      MCCLCHECKGOTO(mcclIbRtrQp(rCommDev->gpuFlush.qp.qp, &rCommDev->base.gidInfo, rCommDev->gpuFlush.qp.qp->qp_num, &devInfo, false, remMeta.tc, remMeta.sl), ret, fail);
      MCCLCHECKGOTO(mcclIbRtsQp(rCommDev->gpuFlush.qp.qp), ret, fail);
    }

    // Fill Handle
    meta.devs[i].lid                            = ibDev->portAttr.lid;
    meta.devs[i].link_layer                     = rCommDev->base.gidInfo.link_layer = ibDev->portAttr.link_layer;
    meta.devs[i].ib_port                        = ibDev->portNum;
    meta.devs[i].gid.global.subnet_prefix       = rCommDev->base.gidInfo.localGid.global.subnet_prefix;
    meta.devs[i].gid.global.interface_id        = rCommDev->base.gidInfo.localGid.global.interface_id;
    meta.devs[i].mtu                            = ibDev->portAttr.active_mtu;

    // Prepare sizes fifo
    MCCLCHECKGOTO(wrap_ibv_reg_mr(&rComm->devs[i].sizesFifoMr, rComm->devs[i].base.pd, rComm->sizesFifo, sizeof(int)*MAX_REQUESTS*MCCL_NET_IB_MAX_RECVS, IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE|IBV_ACCESS_REMOTE_READ), ret, fail);
    meta.devs[i].fifoRkey = rComm->devs[i].sizesFifoMr->rkey;
  }
  meta.fifoAddr = (uint64_t)rComm->sizesFifo;
  meta.sl = remMeta.sl;
  meta.tc = remMeta.tc;

  for (int q = 0; q < rComm->base.nqps; q++) {
    meta.qpInfo[q].qpn      = rComm->base.qps[q].qp->qp_num;
    meta.qpInfo[q].devIndex = rComm->base.qps[q].devIndex;
  }
  meta.ndevs = rComm->base.vProps.ndevs;
  strncpy(meta.devName, mergedDev->devName, MAX_MERGED_DEV_NAME);
  rComm->base.nDataQps = std::max(rComm->base.vProps.ndevs, rComm->base.nRemDevs);

  stage->state = mcclIbCommStateSend;
  stage->offset = 0;
  if (stage->buffer) {
    free(stage->buffer);
    stage->buffer = NULL;
  }
  MCCLCHECKGOTO(mcclIbMalloc((void**)&stage->buffer, sizeof(struct mcclIbConnectionMetadata)), ret, fail);
  memcpy(stage->buffer, &meta, sizeof(struct mcclIbConnectionMetadata));

ib_send:
  MCCLCHECKGOTO(mcclSocketProgress(MCCL_SOCKET_SEND, &rComm->base.sock, stage->buffer, sizeof(struct mcclIbConnectionMetadata), &stage->offset), ret, fail);
  if (stage->offset < sizeof(struct mcclIbConnectionMetadata)) return mcclSuccess;

  stage->offset = 0;
  stage->state = mcclIbCommStatePendingReady;

ib_recv_ready:
  MCCLCHECKGOTO(mcclSocketProgress(MCCL_SOCKET_RECV,  &rComm->base.sock, &rComm->base.ready, sizeof(int), &stage->offset), ret, fail);
  if (stage->offset != sizeof(int)) return mcclSuccess;

  *recvComm = rComm;
exit:
  /* reset lComm stage */
  if (stage->buffer) free(stage->buffer);
  stage->state = mcclIbCommStateStart;
  stage->offset = 0;
  stage->comm = NULL;
  stage->buffer = NULL;
  return ret;
fail:
  free(rComm);
  goto exit;
}

mcclResult_t mcclIbGetRequest(struct mcclIbNetCommBase* base, struct mcclIbRequest** req) {
  for (int i=0; i<MAX_REQUESTS; i++) {
    struct mcclIbRequest* r = base->reqs+i;
    if (r->type == MCCL_NET_IB_REQ_UNUSED) {
      r->base = base;
      r->sock = NULL;
      memset(r->devBases, 0, sizeof(r->devBases));
      memset(r->events, 0, sizeof(r->events));
      *req = r;
      return mcclSuccess;
    }
  }
  WARN("NET/IB : unable to allocate requests");
  *req = NULL;
  return mcclInternalError;
}

mcclResult_t mcclIbFreeRequest(struct mcclIbRequest* r) {
  r->type = MCCL_NET_IB_REQ_UNUSED;
  return mcclSuccess;
}

mcclResult_t mcclIbTest(void* request, int* done, int* size);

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

/* DMA-BUF support */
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
      if (0 == --cache->slots[i].refs) {
        memmove(&cache->slots[i], &cache->slots[--cache->population], sizeof(struct mcclIbMr));
        if (cache->population == 0) {
          free(cache->slots);
          cache->slots = NULL;
          cache->capacity = 0;
        }
        MCCLCHECK(wrap_ibv_dereg_mr(mhandle));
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

MCCL_PARAM(IbSplitDataOnQps, "IB_SPLIT_DATA_ON_QPS", 0);

mcclResult_t mcclIbMultiSend(struct mcclIbSendComm* comm, int slot) {
  struct mcclIbRequest** reqs = comm->fifoReqs[slot];
  volatile struct mcclIbSendFifo* slots = comm->fifo[slot];
  int nreqs = slots[0].nreqs;
  if (nreqs > MCCL_NET_IB_MAX_RECVS) return mcclInternalError;

  uint64_t wr_id = 0ULL;
  for (int r=0; r<nreqs; r++) {
    struct ibv_send_wr* wr = comm->wrs+r;
    memset(wr, 0, sizeof(struct ibv_send_wr));

    struct ibv_sge* sge = comm->sges+r;
    sge->addr=(uintptr_t)reqs[r]->send.data;
    wr->opcode = IBV_WR_RDMA_WRITE;
    wr->send_flags = 0;
    wr->wr.rdma.remote_addr = slots[r].addr;
    wr->next = wr + 1;
    wr_id += (reqs[r] - comm->base.reqs) << (r*8);
#ifdef MCCL_ENABLE_NET_PROFILING
    reqs[r]->pInfo[0].nEventHandles = 0;
#endif
  }

  // Write size as immediate data. In the case of multi-send, only write
  // 0 or 1 as size to indicate whether there was data sent or received.
  uint32_t immData = 0;
  if (nreqs == 1) {
    immData = reqs[0]->send.size;
  } else {
    int* sizes = comm->remSizesFifo.elems[slot];
    for (int r=0; r<nreqs; r++) sizes[r] = reqs[r]->send.size;
    comm->remSizesFifo.sge.addr = (uint64_t)sizes;
    comm->remSizesFifo.sge.length = nreqs*sizeof(int);
  }

  struct ibv_send_wr* lastWr = comm->wrs+nreqs-1;
  if (nreqs > 1 || (comm->ar && reqs[0]->send.size > mcclParamIbArThreshold())) {
    // When using ADAPTIVE_ROUTING, send the bulk of the data first as an
    // RDMA_WRITE, then a 0-byte RDMA_WRITE_WITH_IMM to trigger a remote
    // completion.
    lastWr++;
    memset(lastWr, 0, sizeof(struct ibv_send_wr));
    if (nreqs > 1) {
      // Write remote sizes Fifo
      lastWr->wr.rdma.remote_addr = comm->remSizesFifo.addr + slot*MCCL_NET_IB_MAX_RECVS*sizeof(int);
      lastWr->num_sge = 1;
      lastWr->sg_list = &comm->remSizesFifo.sge;
    }
  }
  lastWr->wr_id = wr_id;
  lastWr->opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  lastWr->imm_data = immData;
  lastWr->next = NULL;
  lastWr->send_flags = IBV_SEND_SIGNALED;

  // Multi-QP: make sure IB writes are multiples of 128B so that LL and LL128 protocols still work
  const int align = 128;
  int nqps = mcclParamIbSplitDataOnQps() ? comm->base.nqps : comm->base.nDataQps;
  for (int i = 0; i < nqps; i++) {
    int qpIndex = comm->base.qpIndex;
    mcclIbQp* qp = comm->base.qps + qpIndex;
    int devIndex = qp->devIndex;
    for (int r=0; r<nreqs; r++) {
      // Track this event for completion
      //mcclIbAddEvent(reqs[r], devIndex, &comm->devs[devIndex].base);

      // Select proper rkey (needed even for 0-size send)
      comm->wrs[r].wr.rdma.rkey = slots[r].rkeys[qp->remDevIdx];

      int chunkSize = DIVUP(DIVUP(reqs[r]->send.size, nqps), align) * align;
      int length = std::min(reqs[r]->send.size-reqs[r]->send.offset, chunkSize);
      if (length <= 0) {
        comm->wrs[r].sg_list = NULL;
        comm->wrs[r].num_sge = 0;
      } else {
        // Select proper lkey
        comm->sges[r].lkey = reqs[r]->send.lkeys[devIndex];
        comm->sges[r].length = length;
        comm->wrs[r].sg_list = comm->sges+r;
        comm->wrs[r].num_sge = 1;
      }
    }

    if (nreqs > 1) {
      // Also make sure lastWr writes remote sizes using the right lkey
      comm->remSizesFifo.sge.lkey = comm->remSizesFifo.mrs[devIndex]->lkey;
      lastWr->wr.rdma.rkey = comm->remSizesFifo.rkeys[devIndex];
    }

    struct ibv_send_wr* bad_wr;
#ifdef MCCL_ENABLE_NET_PROFILING
    // QP profiling loop
    for (int r=0; r<nreqs; r++) {
      // Store comm qpIndex for this request
      int nEventHandles = reqs[r]->pInfo[0].nEventHandles;
      assert(nEventHandles < MAX_QPS_PER_REQ);
      reqs[r]->pInfo[0].qpIndex[nEventHandles] = qpIndex;
      // Store info for profiler
      int64_t pluginId = MCCL_PROFILER_NET_TYPE_IB | MCCL_PROFILER_NET_IB_VER;
      reqs[r]->pInfo[0].data.type = mcclProfileQp;
      reqs[r]->pInfo[0].data.qp.device = devIndex;
      reqs[r]->pInfo[0].data.qp.wr_id = comm->wrs[r].wr_id;
      reqs[r]->pInfo[0].data.qp.opcode = comm->wrs[r].opcode;
      reqs[r]->pInfo[0].data.qp.qpNum = qp->qp->qp_num;
      reqs[r]->pInfo[0].data.qp.length = comm->sges[r].length;
      void* pHandle = reqs[r]->pInfo[0].pHandle;
      MCCLCHECK(mcclProfilerFunction(&reqs[r]->pInfo[0].qpEventHandles[nEventHandles], mcclProfilerNetEventStart, pHandle, pluginId, &reqs[r]->pInfo[0].data));
      reqs[r]->pInfo[0].nEventHandles++;
    }
#endif
    MCCLCHECK(wrap_ibv_post_send(qp->qp, comm->wrs, &bad_wr));

    for (int r=0; r<nreqs; r++) {
      int chunkSize = DIVUP(DIVUP(reqs[r]->send.size, nqps), align) * align;
      reqs[r]->send.offset += chunkSize;
      comm->sges[r].addr += chunkSize;
      comm->wrs[r].wr.rdma.remote_addr += chunkSize;
    }

    // Select the next qpIndex
    comm->base.qpIndex = (comm->base.qpIndex+1) % comm->base.nqps;
  }

  return mcclSuccess;
}

mcclResult_t mcclIbIsend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request) {
  struct mcclIbSendComm* comm = (struct mcclIbSendComm*)sendComm;
  if (comm->base.ready == 0) {
    WARN("NET/IB: mcclIbIsend() called when comm->base.ready == 0");
    *request = NULL;
    return mcclInternalError;
  }
  MCCLCHECK(mcclIbStatsCheckFatalCount(&comm->base.stats,__func__));

  struct mcclIbMrHandle* mhandleWrapper = (struct mcclIbMrHandle*) mhandle;

  // Wait for the receiver to have posted the corresponding receive
  int nreqs = 0;
  volatile struct mcclIbSendFifo* slots;

  int slot = (comm->fifoHead) % MAX_REQUESTS;
  struct mcclIbRequest** reqs = comm->fifoReqs[slot];
  slots = comm->fifo[slot];
  uint64_t idx = comm->fifoHead+1;
  if (slots[0].idx != idx) { *request = NULL; return mcclSuccess; }
  nreqs = slots[0].nreqs;
  // Wait until all data has arrived
  for (int r=1; r<nreqs; r++) while(slots[r].idx != idx);
  __sync_synchronize(); // order the nreqsPtr load against tag/rkey/addr loads below
  for (int r=0; r<nreqs; r++) {
    if (reqs[r] != NULL || slots[r].tag != tag) continue;

    if (size > slots[r].size) size = slots[r].size;
    // Sanity checks
    if (slots[r].size < 0 || slots[r].addr == 0 || slots[r].rkeys[0] == 0) {
      char line[SOCKET_NAME_MAXLEN + 1];
      union mcclSocketAddress addr;
      mcclSocketGetAddr(&comm->base.sock, &addr);
      WARN("NET/IB : req %d/%d tag %x peer %s posted incorrect receive info: size %ld addr %lx rkeys[0]=%x",
        r, nreqs, tag, mcclSocketToString(&addr, line), slots[r].size, slots[r].addr, slots[r].rkeys[0]);
      return mcclInternalError;
    }

    struct mcclIbRequest* req;
    MCCLCHECK(mcclIbGetRequest(&comm->base, &req));
    req->type = MCCL_NET_IB_REQ_SEND;
    req->sock = &comm->base.sock;
    req->base = &comm->base;
    req->nreqs = nreqs;
    req->send.size = size;
    req->send.data = data;
    req->send.offset = 0;
#ifdef MCCL_ENABLE_NET_PROFILING
    req->pInfo[0].pHandle = phandle;
#endif

    // Populate events
    int nEvents = mcclParamIbSplitDataOnQps() ? comm->base.nqps : comm->base.nDataQps;
    int qpIndex = comm->base.qpIndex;
    // Count down
    while (nEvents > 0) {
      mcclIbQp* qp = comm->base.qps + qpIndex;
      int devIndex = qp->devIndex;
      mcclIbAddEvent(req, devIndex, &comm->devs[devIndex].base);
      // Track the valid lkey for this RDMA_Write
      req->send.lkeys[devIndex] = mhandleWrapper->mrs[devIndex]->lkey;
      nEvents--;
      // Don't update comm->base.qpIndex yet, we need to run through this same set of QPs inside mcclIbMultiSend()
      qpIndex = (qpIndex+1)%comm->base.nqps;
    }

    // Store all lkeys
    for (int i = 0; i < comm->base.vProps.ndevs; i++) {
      req->send.lkeys[i] = mhandleWrapper->mrs[i]->lkey;
    }

    *request = reqs[r] = req;

    // If this is a multi-recv, send only when all requests have matched.
    for (int r=0; r<nreqs; r++) {
      if (reqs[r] == NULL) return mcclSuccess;
    }

    TIME_START(0);
    MCCLCHECK(mcclIbMultiSend(comm, slot));

    // Clear slots[0]->nreqs, as well as other fields to help debugging and sanity checks
    memset((void*)slots, 0, sizeof(struct mcclIbSendFifo));
    memset(reqs, 0, MCCL_NET_IB_MAX_RECVS*sizeof(struct mcclIbRequest*));
    comm->fifoHead++;
    TIME_STOP(0);
    return mcclSuccess;
  }

  *request = NULL;
  return mcclSuccess;
}

mcclResult_t mcclIbPostFifo(struct mcclIbRecvComm* comm, int n, void** data, size_t* sizes, int* tags, void** mhandles, struct mcclIbRequest* req) {
  struct ibv_send_wr wr;
  memset(&wr, 0, sizeof(wr));

  int slot = comm->remFifo.fifoTail%MAX_REQUESTS;
  req->recv.sizes = comm->sizesFifo[slot];
  for (int i=0; i<n; i++) req->recv.sizes[i] = 0;
  struct mcclIbSendFifo* localElem = comm->remFifo.elems[slot];

  // Select the next devIndex (local) and QP to use for posting this CTS message
  // Since QPs are initialized by striping across devIndex, we can simply assign this to the same value
  mcclIbQp* ctsQp = comm->base.qps + comm->base.devIndex;
  comm->base.devIndex = (comm->base.devIndex + 1) % comm->base.vProps.ndevs;

  for (int i=0; i<n; i++) {
    localElem[i].addr = (uint64_t)data[i];
    struct mcclIbMrHandle* mhandleWrapper = (struct mcclIbMrHandle*) mhandles[i];

    // Send all applicable rkeys
    for (int j = 0; j < comm->base.vProps.ndevs; j++)
      localElem[i].rkeys[j] = mhandleWrapper->mrs[j]->rkey;

    localElem[i].nreqs = n;
    localElem[i].size = sizes[i]; // Sanity/Debugging
    localElem[i].tag = tags[i];
    localElem[i].idx = comm->remFifo.fifoTail+1;
  }
  wr.wr.rdma.remote_addr = comm->remFifo.addr + slot*MCCL_NET_IB_MAX_RECVS*sizeof(struct mcclIbSendFifo);

  // Lookup the correct fifoRkey
  wr.wr.rdma.rkey = comm->base.remDevs[ctsQp->remDevIdx].fifoRkey;

  // Set the correct sge properties
  comm->devs[ctsQp->devIndex].fifoSge.addr   = (uint64_t)localElem;
  comm->devs[ctsQp->devIndex].fifoSge.length = n*sizeof(struct mcclIbSendFifo);
  wr.sg_list = &comm->devs[ctsQp->devIndex].fifoSge;
  wr.num_sge = 1;

  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.send_flags = comm->remFifo.flags; // IBV_SEND_INLINE

  // We need to occasionally post a request with the IBV_SEND_SIGNALED flag, otherwise
  // the send queue will never empty.
  //
  // From https://www.rdmamojo.com/2014/06/30/working-unsignaled-completions/
  // "How to use Unsignaled Completion?" / "Gotchas and Pitfalls"
  // All posted Send Requested, Signaled and Unsignaled, are considered outstanding until
  // a Work Completion that they, or Send Requests that were posted after them, was polled
  // from the Completion Queue associated with the Send Queue. This means if one works with
  // a Queue Pair that was configured to work with Unsignaled Completions, he must make
  // sure that occasionally (before the Send Queue is full with outstanding Send Requests)
  // a Send Request that generate Work Completion will be posted.
  //
  // Not following this rule may lead to a case that the Send Queue is full with Send
  // Requests that won't generate Work Completion:
  //
  //  - The Send Queue is full, so no new Send Requests can be posted to it
  //  - The Send Queue can't be emptied, since no Work Completion can be generated anymore
  //    (the reason is that no Work Completion, that can generate Work Completion that
  //    polling it will empty the Send Queue, can be posted)
  //  - The status of all posted Send Request is considered unknown
  //
  // slot == devIndex - When writing to fifo slot N, and this QP lives on device index N, it should send signalled.
  // This works out that each fifo posting QP gets drained
  if (slot == ctsQp->devIndex) {
    wr.send_flags |= IBV_SEND_SIGNALED;
    wr.wr_id = req - comm->base.reqs;
    mcclIbAddEvent(req, ctsQp->devIndex, &comm->devs[ctsQp->devIndex].base);
  }

  struct ibv_send_wr* bad_wr;
  MCCLCHECK(wrap_ibv_post_send(ctsQp->qp, &wr, &bad_wr));
  comm->remFifo.fifoTail++;

  return mcclSuccess;
}

mcclResult_t mcclIbIrecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** phandles, void** request) {
  struct mcclIbRecvComm* comm = (struct mcclIbRecvComm*)recvComm;
  if (comm->base.ready == 0) {
    WARN("NET/IB: mcclIbIrecv() called when comm->base.ready == 0");
    *request = NULL;
    return mcclInternalError;
  }
  if (n > MCCL_NET_IB_MAX_RECVS) return mcclInternalError;
  MCCLCHECK(mcclIbStatsCheckFatalCount(&comm->base.stats,__func__));

  struct mcclIbRequest* req;
  MCCLCHECK(mcclIbGetRequest(&comm->base, &req));
  req->type = MCCL_NET_IB_REQ_RECV;
  req->sock = &comm->base.sock;
  req->nreqs = n;
#ifdef MCCL_ENABLE_NET_PROFILING
  for (int r = 0; r < n && phandles; r++) req->pInfo[r].nEventHandles = 0;
#endif

  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  struct ibv_recv_wr wr;
  memset(&wr, 0, sizeof(wr));
  wr.wr_id = req - comm->base.reqs;
  wr.sg_list = NULL;
  wr.num_sge = 0;

  TIME_START(1);
  // Select either all QPs, or one qp per-device
  const int nqps = mcclParamIbSplitDataOnQps() ? comm->base.nqps : comm->base.nDataQps;

  // Post recvs
  struct ibv_recv_wr* bad_wr;
  for (int i = 0; i < nqps; i++) {
    struct mcclIbQp* qp = comm->base.qps + comm->base.qpIndex;
    mcclIbAddEvent(req, qp->devIndex, &comm->devs[qp->devIndex].base);
#ifdef MCCL_ENABLE_NET_PROFILING
    // Start a QP event for every request in the multirecv and every qp
    for (int r = 0; r < n; r++) {
      int nEventHandles = req->pInfo[r].nEventHandles;
      assert(nEventHandles < MAX_QPS_PER_REQ);
      req->pInfo[r].qpIndex[nEventHandles] = comm->base.qpIndex;
      // Store info for profiler
      int64_t pluginId = MCCL_PROFILER_NET_TYPE_IB | MCCL_PROFILER_NET_IB_VER;
      req->pInfo[r].data.type = mcclProfileQp;
      req->pInfo[r].data.qp.device = qp->devIndex;
      req->pInfo[r].data.qp.wr_id = wr.wr_id;
      req->pInfo[r].data.qp.qpNum = qp->qp->qp_num;
      MCCLCHECK(mcclProfilerFunction(&req->pInfo[r].qpEventHandles[nEventHandles], mcclProfilerNetEventStart, phandles[r], pluginId, &req->pInfo[r].data));
      req->pInfo[r].nEventHandles++;
    }
#endif
    MCCLCHECK(wrap_ibv_post_recv(qp->qp, &wr, &bad_wr));
    comm->base.qpIndex = (comm->base.qpIndex+1)%comm->base.nqps;
  }

  TIME_STOP(1);

  // Post to FIFO to notify sender
  TIME_START(2);
  MCCLCHECK(mcclIbPostFifo(comm, n, data, sizes, tags, mhandles, req));
  TIME_STOP(2);

  *request = req;
  return mcclSuccess;
}

mcclResult_t mcclIbIflush(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request) {
  struct mcclIbRecvComm* comm = (struct mcclIbRecvComm*)recvComm;
  int last = -1;
  for (int i=0; i<n; i++) if (sizes[i]) last = i;
  if (comm->flushEnabled == 0 || last == -1) return mcclSuccess;

  // Only flush once using the last non-zero receive
  struct mcclIbRequest* req;
  MCCLCHECK(mcclIbGetRequest(&comm->base, &req));
  req->type = MCCL_NET_IB_REQ_FLUSH;
  req->sock = &comm->base.sock;
  struct mcclIbMrHandle* mhandle = (struct mcclIbMrHandle*) mhandles[last];

  // We don't know which devIndex the recv was on, so we flush on all devices
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = req - comm->base.reqs;

    wr.wr.rdma.remote_addr = (uint64_t)data[last];
    wr.wr.rdma.rkey = mhandle->mrs[i]->rkey;
    wr.sg_list = &comm->devs[i].gpuFlush.sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_READ;
    wr.send_flags = IBV_SEND_SIGNALED;

    TIME_START(4);
    struct ibv_send_wr* bad_wr;
    MCCLCHECK(wrap_ibv_post_send(comm->devs[i].gpuFlush.qp.qp, &wr, &bad_wr));
    TIME_STOP(4);

    mcclIbAddEvent(req, i, &comm->devs[i].base);
  }

  *request = req;
  return mcclSuccess;
}

#define HCA_NAME(req, index) ((req)->devBases[(index)]->pd->context->device->name)

#ifdef MCCL_ENABLE_NET_PROFILING
static int getReqQpIndex(struct mcclIbRequest* req, int request, int qpNumber) {
  for (int i = 0; i < MAX_QPS_PER_REQ; i++) {
    int qpIndex = req->pInfo[request].qpIndex[i];
    if (req->base->qps[qpIndex].qp->qp_num == qpNumber) return i;
  }
  return 0;
}
#endif

mcclResult_t mcclIbTest(void* request, int* done, int* sizes) {
  struct mcclIbRequest *r = (struct mcclIbRequest*)request;
  *done = 0;
  while (1) {
    MCCLCHECK(mcclIbStatsCheckFatalCount(&r->base->stats,__func__));
    if (r->events[0] == 0 && r->events[1] == 0 && r->events[2] == 0 && r->events[3] == 0) {
      TRACE(MCCL_NET, "r=%p done", r);
      *done = 1;
      if (sizes && r->type == MCCL_NET_IB_REQ_RECV) {
        for (int i=0; i<r->nreqs; i++) {
          sizes[i] = r->recv.sizes[i];
#ifdef MCCL_ENABLE_NET_PROFILING
          for (int j = 0; j < r->pInfo[i].nEventHandles; j++) {
            MCCLCHECK(mcclProfilerFunction(&r->pInfo[i].qpEventHandles[j], mcclProfilerNetEventStop, NULL, 0, NULL));
          }
#endif
        }
      }
      if (sizes && r->type == MCCL_NET_IB_REQ_SEND) {
        sizes[0] = r->send.size;
#ifdef MCCL_ENABLE_NET_PROFILING
        for (int j = 0; j < r->pInfo[0].nEventHandles; j++) {
          MCCLCHECK(mcclProfilerFunction(&r->pInfo[0].qpEventHandles[j], mcclProfilerNetEventStop, NULL, 0, NULL));
        }
#endif
      }
      // Stop all remaining Qp events for this event
      MCCLCHECK(mcclIbFreeRequest(r));
      return mcclSuccess;
    }

    int totalWrDone = 0;
    int wrDone = 0;
    struct ibv_wc wcs[4];

    for (int i = 0; i < MCCL_IB_MAX_DEVS_PER_NIC; i++) {
      TIME_START(3);
      // If we expect any completions from this device's CQ
      if (r->events[i]) {
        MCCLCHECK(wrap_ibv_poll_cq(r->devBases[i]->cq, 4, wcs, &wrDone));
        totalWrDone += wrDone;
        if (wrDone == 0) { TIME_CANCEL(3); } else { TIME_STOP(3); }
        if (wrDone == 0) continue;
        for (int w=0; w<wrDone; w++) {
          struct ibv_wc *wc = wcs+w;
          if (wc->status != IBV_WC_SUCCESS) {
            union mcclSocketAddress addr;
            mcclSocketGetAddr(r->sock, &addr);
            char localGidString[INET6_ADDRSTRLEN] = "";
            char remoteGidString[INET6_ADDRSTRLEN] = "";
            const char* localGidStr = NULL, *remoteGidStr = NULL;
            if (r->devBases[i]->gidInfo.link_layer == IBV_LINK_LAYER_ETHERNET) {
              localGidStr = ibvGetGidStr(&r->devBases[i]->gidInfo.localGid, localGidString, sizeof(localGidString));
              remoteGidStr = ibvGetGidStr(&r->base->remDevs[i].remoteGid, remoteGidString, sizeof(remoteGidString));
            }

            char line[SOCKET_NAME_MAXLEN+1];
            char *hcaName = r->devBases[i]->pd->context->device->name;
            int reqSize = wc->byte_len;
            struct mcclIbRequest* req = r->base->reqs+(wc->wr_id & 0xff);
            if (req && req->type == MCCL_NET_IB_REQ_SEND) {
              // For Send use the request size as WC byte_len is not reliable
              reqSize = req->send.size;
            }
            WARN("NET/IB: Got completion from peer %s with status=%s(%d) opcode=%s(%d) reqSize=%d vendor_err=%u req_type=%s%s%s%s%s hca %s",
                mcclSocketToString(&addr, line), ibvWcStatusStr(wc->status), wc->status,
                ibvWcOpcodeStr(wc->opcode), wc->opcode, reqSize, wc->vendor_err, reqTypeStr[r->type],
                localGidStr ?  " localGid ":"", localGidString, remoteGidStr ? " remoteGids":"", remoteGidString, hcaName);
            return mcclRemoteError;
          }

          union mcclSocketAddress addr;
          mcclSocketGetAddr(r->sock, &addr);
          struct mcclIbRequest* req = r->base->reqs+(wc->wr_id & 0xff);

          #ifdef ENABLE_TRACE
          char line[SOCKET_NAME_MAXLEN+1];
          TRACE(MCCL_NET, "Got completion from peer %s with status=%d opcode=%d len=%u wr_id=%lu r=%p type=%d events={%d,%d,%d,%d}, i=%d",
            mcclSocketToString(&addr, line), wc->status, wc->opcode,wc->byte_len, wc->wr_id, req, req->type, req->events[0], req->events[1], req->events[2], req->events[3], i);
          #endif
          if (req && req->type == MCCL_NET_IB_REQ_SEND) {
            for (int j = 0; j < req->nreqs; j++) {
              struct mcclIbRequest* sendReq = r->base->reqs+((wc->wr_id >> (j*8)) & 0xff);
              if ((sendReq->events[i] <= 0)) {
                WARN("NET/IB: sendReq(%p)->events={%d,%d,%d,%d}, i=%d, j=%d <= 0", sendReq, sendReq->events[0], sendReq->events[1], sendReq->events[2], sendReq->events[3], i, j);
                return mcclInternalError;
              }
              sendReq->events[i]--;
#ifdef MCCL_ENABLE_NET_PROFILING
              // Stop Qp event for sendReq
              int qpIndex = getReqQpIndex(sendReq, j, wc->qp_num);
              MCCLCHECK(mcclProfilerFunction(&sendReq->pInfo[j].qpEventHandles[qpIndex], mcclProfilerNetEventStop, NULL, 0, NULL));
#endif
            }
          } else {
            if (req && wc->opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
              if (req->type != MCCL_NET_IB_REQ_RECV) {
                WARN("NET/IB: wc->opcode == IBV_WC_RECV_RDMA_WITH_IMM and req->type=%d", req->type);
                return mcclInternalError;
              }
              if (req->nreqs == 1) {
                req->recv.sizes[0] = wc->imm_data;
              }
            }
            req->events[i]--;
#ifdef MCCL_ENABLE_NET_PROFILING
            // Stop Qp event for workFifo
            for (int j = 0; j < req->nreqs; j++) {
              int qpIndex = getReqQpIndex(req, j, wc->qp_num);
              MCCLCHECK(mcclProfilerFunction(&req->pInfo[j].qpEventHandles[qpIndex], mcclProfilerNetEventStop, NULL, 0, NULL));
            }
#endif
          }
        }
        // Once the IB fatal event is reported in the async thread, we want to propagate this error
        // to communicator and prevent further polling to reduce error pollution.
        MCCLCHECK(mcclIbStatsCheckFatalCount(&mcclIbDevs[r->devBases[i]->ibDevN].stats,__func__));
      }
    }

    // If no CQEs found on any device, return and come back later
    if (totalWrDone == 0) return mcclSuccess;
  }
}

mcclResult_t mcclIbCloseSend(void* sendComm) {
  struct mcclIbSendComm* comm = (struct mcclIbSendComm*)sendComm;
  if (comm) {
    MCCLCHECK(mcclSocketClose(&comm->base.sock));

    for (int q = 0; q < comm->base.nqps; q++)
      if (comm->base.qps[q].qp != NULL) MCCLCHECK(wrap_ibv_destroy_qp(comm->base.qps[q].qp));

    for (int i = 0; i < comm->base.vProps.ndevs; i++) {
      struct mcclIbSendCommDev* commDev = comm->devs + i;
      if (commDev->fifoMr != NULL) MCCLCHECK(wrap_ibv_dereg_mr(commDev->fifoMr));
      if (comm->remSizesFifo.mrs[i] != NULL) MCCLCHECK(wrap_ibv_dereg_mr(comm->remSizesFifo.mrs[i]));
      if (commDev->putSignalScratchpadMr != NULL)
        MCCLCHECK(wrap_ibv_dereg_mr(commDev->putSignalScratchpadMr));
      MCCLCHECK(mcclIbDestroyBase(&commDev->base));
    }

    free(comm);
  }
  TIME_PRINT("IB");
  return mcclSuccess;
}

mcclResult_t mcclIbCloseRecv(void* recvComm) {
  struct mcclIbRecvComm* comm = (struct mcclIbRecvComm*)recvComm;
  if (comm) {
    MCCLCHECK(mcclSocketClose(&comm->base.sock));

    for (int q = 0; q < comm->base.nqps; q++)
      if (comm->base.qps[q].qp != NULL) MCCLCHECK(wrap_ibv_destroy_qp(comm->base.qps[q].qp));

    for (int i = 0; i < comm->base.vProps.ndevs; i++) {
      struct mcclIbRecvCommDev* commDev = comm->devs + i;
      if (comm->flushEnabled) {
        if (commDev->gpuFlush.qp.qp != NULL) MCCLCHECK(wrap_ibv_destroy_qp(commDev->gpuFlush.qp.qp));
        if (commDev->gpuFlush.hostMr != NULL) MCCLCHECK(wrap_ibv_dereg_mr(commDev->gpuFlush.hostMr));
      }
      if (commDev->fifoMr != NULL) MCCLCHECK(wrap_ibv_dereg_mr(commDev->fifoMr));
      if (commDev->sizesFifoMr != NULL) MCCLCHECK(wrap_ibv_dereg_mr(commDev->sizesFifoMr));
      MCCLCHECK(mcclIbDestroyBase(&commDev->base));
    }
    free(comm);
  }
  return mcclSuccess;
}

mcclResult_t mcclIbCloseListen(void* listenComm) {
  struct mcclIbListenComm* comm = (struct mcclIbListenComm*)listenComm;
  if (comm) {
    MCCLCHECK(mcclSocketClose(&comm->sock));
    free(comm);
  }
  return mcclSuccess;
}

mcclResult_t mcclIbFinalize(void* ctx) {
  free(ctx);
  return mcclIbFinalizeDevices();
}

mcclNet_t mcclNetIb = {
  "IB",
  mcclIbInit,
  mcclIbDevices,
  mcclIbGetProperties,
  mcclIbListen,
  mcclIbConnect,
  mcclIbAccept,
  mcclIbRegMr,
  mcclIbRegMrDmaBuf,
  mcclIbDeregMr,
  mcclIbIsend,
  mcclIbIrecv,
  mcclIbIflush,
  mcclIbTest,
  mcclIbCloseSend,
  mcclIbCloseRecv,
  mcclIbCloseListen,
  NULL /* getDeviceMr */,
  NULL /* irecvConsumed */,
  mcclIbMakeVDevice,
  mcclIbFinalize,
  mcclIbSetNetAttr,
};



/// GIN IB Plugin

#include "gin/gin_host.h"
#include "net_ib_gin.h"

const int MCCL_GIN_IB_ALLGATHER_TAG = 0xa0;
// const int MCCL_GIN_IB_ALLTOALL_TAG = 0xa1;

mcclResult_t mcclGinIbInit(void** ctx, uint64_t commId, mcclDebugLogger_t logFunction) {
  mcclNetCommConfig_t* netCommConfig = nullptr;
  MCCLCHECK(mcclIbInitDevices(logFunction, nullptr));
  MCCLCHECK(mcclCalloc(&netCommConfig, 1));
  *ctx = netCommConfig;
  return mcclSuccess;
}

mcclResult_t mcclGinIbFinalize(void *ctx) {
  if (ctx) free(ctx);
  return mcclIbFinalizeDevices();
}

static mcclResult_t mcclGinIbAllGather(struct mcclGinIbCollComm *cComm, void *srcBuf, void *recvBuf, size_t len) {
  mcclResult_t status = mcclSuccess;
  void *rMhandle = NULL, *sMhandle = NULL;
  void *srequest = NULL, *rrequest = NULL;
  int speer;
  int rpeer;
  void *rbuf;
  int tag;
  int done;

  MCCLCHECKGOTO(mcclNetIb.regMr(cComm->recvComm, recvBuf,
                                cComm->nranks * len, MCCL_PTR_HOST,
                                &rMhandle),
                status, out);
  MCCLCHECKGOTO(mcclNetIb.regMr(cComm->sendComm, recvBuf,
                                cComm->nranks * len, MCCL_PTR_HOST,
                                &sMhandle),
                status, out);

  speer = cComm->rank;
  memcpy((void *)((uintptr_t)recvBuf + speer * len), srcBuf, len);
  for (int i = 0; i < cComm->nranks - 1; i++) {
    rpeer = (speer - 1 + cComm->nranks) % cComm->nranks;
    while (srequest == NULL || rrequest == NULL) {
      rbuf = (void *)((uintptr_t)recvBuf + rpeer * len);
      tag = MCCL_GIN_IB_ALLGATHER_TAG;
      if (srequest == NULL)
        MCCLCHECKGOTO(mcclNetIb.isend(cComm->sendComm,
                                      (void *)((uintptr_t)recvBuf + speer * len),
                                      len, tag, sMhandle, NULL, &srequest),
                      status, out);
      if (rrequest == NULL)
        MCCLCHECKGOTO(mcclNetIb.irecv(cComm->recvComm, 1, &rbuf, &len,
                                      &tag, &rMhandle, NULL, &rrequest),
                      status, out);
    }
    while (srequest || rrequest) {
      if (rrequest)
        MCCLCHECKGOTO(mcclNetIb.test(rrequest, &done, NULL),
                      status, out);
      if (done)
        rrequest = NULL;
      if (srequest)
        MCCLCHECKGOTO(mcclNetIb.test(srequest, &done, NULL),
                      status, out);
      if (done)
        srequest = NULL;
    }
    speer = rpeer;
  }

out:
  if (rMhandle)
    mcclNetIb.deregMr(cComm->recvComm, rMhandle);

  if (sMhandle)
    mcclNetIb.deregMr(cComm->sendComm, sMhandle);

  return status;
}

static mcclResult_t mcclGinIbAllToAll(struct mcclGinIbCollComm *cComm, void *src_buf, void *recv_buf, size_t len) {
  mcclResult_t status = mcclSuccess;

  void *tmp_buf = nullptr;
  MCCLCHECK(mcclIbMalloc((void **)&tmp_buf, cComm->nranks * cComm->nranks * len));
  MCCLCHECKGOTO(cComm->allGather(cComm, src_buf, tmp_buf, cComm->nranks * len), status, out);

  for (int i = 0; i < cComm->nranks; i++) {
    memcpy((void *)((uintptr_t)recv_buf + i * len), (void *)((uintptr_t)tmp_buf + i * cComm->nranks * len + cComm->rank * len), len);
  }

out:
  if (tmp_buf)
    free(tmp_buf);

  return status;
}

mcclResult_t mcclGinIbP2PBarrier(struct mcclGinIbCollComm *cComm) {
  // TODO: move allocation to init or use zero-byte allgather
  int *dummy;
  MCCLCHECK(mcclIbMalloc((void **)&dummy, cComm->nranks * sizeof(int)));
  MCCLCHECK(mcclGinIbAllGather(cComm, dummy + cComm->rank,
                               dummy, sizeof(int)));
  free(dummy);
  return mcclSuccess;
}

mcclResult_t mcclGinIbConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm) {
  struct mcclIbListenComm *lComm = (struct mcclIbListenComm *)listenComm;
  struct mcclGinIbCollComm *cComm = nullptr;
  int next;

  MCCLCHECK(mcclIbMalloc((void **)&cComm, sizeof(*cComm)));
  MCCLCHECK(mcclIbMalloc((void**)&cComm->fullSendComm, sizeof(void *) * nranks));
  MCCLCHECK(mcclIbMalloc((void**)&cComm->fullRecvComm, sizeof(void *) * nranks));

  cComm->nranks = nranks;
  cComm->rank = rank;

  next = (cComm->rank + 1) % nranks;
  do
  {
    if (cComm->sendComm == NULL) {
      MCCLCHECK(mcclNetIb.connect(ctx, lComm->dev, handles[next], &cComm->sendComm, NULL));
    }
    if (cComm->recvComm == NULL)
      MCCLCHECK(mcclNetIb.accept(lComm, &cComm->recvComm, NULL));
  } while (cComm->sendComm == NULL || cComm->recvComm == NULL);

  cComm->getProperties = (mcclResult_t(*)(int dev, void *props))mcclIbGetProperties;
  cComm->allGather = mcclGinIbAllGather;
  cComm->allToAll = mcclGinIbAllToAll;
  cComm->getGidIndex = mcclIbGetGidIndex;
  cComm->dev = lComm->dev;

  for (int i = 0; i < nranks; i++)
  {
    int connectPeer = (cComm->rank + i) % nranks;
    int acceptPeer = (cComm->rank - i + nranks) % nranks;
    do
    {
      if (cComm->fullSendComm[connectPeer] == NULL)
        MCCLCHECK(mcclNetIb.connect(ctx, lComm->dev, handles[connectPeer], &cComm->fullSendComm[connectPeer], NULL));
      if (cComm->fullRecvComm[acceptPeer] == NULL)
        MCCLCHECK(mcclNetIb.accept(lComm, &cComm->fullRecvComm[acceptPeer], NULL));
    } while ((cComm->fullSendComm[connectPeer] == NULL) || (cComm->fullRecvComm[acceptPeer] == NULL));
    MCCLCHECK(mcclGinIbP2PBarrier(cComm));
  }

  *collComm = cComm;
  return mcclSuccess;
}

mcclResult_t mcclGinIbCloseColl(void* collComm) {
  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;
  if (!cComm) return mcclSuccess;

  if (cComm->fullRecvComm) {
    for (int i=0; i<cComm->nranks; i++) {
      MCCLCHECK(mcclNetIb.closeRecv(cComm->fullRecvComm[i]));
    }
    free(cComm->fullRecvComm);
    cComm->fullRecvComm = NULL;
  }

  if (cComm->fullSendComm) {
    for (int i=0; i<cComm->nranks; i++) {
      MCCLCHECK(mcclNetIb.closeSend(cComm->fullSendComm[i]));
    }
    free(cComm->fullSendComm);
    cComm->fullSendComm = NULL;
  }

  if (cComm->recvComm) {
    MCCLCHECK(mcclNetIb.closeRecv(cComm->recvComm));
    cComm->recvComm = NULL;
  }

  if (cComm->sendComm) {
    MCCLCHECK(mcclNetIb.closeSend(cComm->sendComm));
    cComm->sendComm = NULL;
  }

  memset(cComm, 0, sizeof(*cComm));

  free(cComm);
  return mcclSuccess;
}

#include "gdaki/gin_host_gdaki.h"

static std::mutex mcclGinIbGdakiLockMutex;
static int mcclGinIbGdakiNDevs = -1;
int mcclGinIbGdakiDevIndexes[MAX_IB_DEVS];

mcclResult_t mcclGinIbGdakiInit(void** ctx, uint64_t commId, mcclDebugLogger_t logFunction) {
  MCCLCHECK(mcclGinIbInit(ctx, commId, logFunction));
  std::lock_guard<std::mutex> lock(mcclGinIbGdakiLockMutex);
  if (mcclGinIbGdakiNDevs == -1) {
    int ndevs = 0;
    for (int i = 0; i < mcclNIbDevs; i++) {
      if (mcclIbDevs[i].ibProvider == IB_PROVIDER_MLX5) {
        mcclGinIbGdakiDevIndexes[ndevs] = i;
        ++ndevs;
      }
    }
    mcclGinIbGdakiNDevs = ndevs;
  }
  return mcclSuccess;
}

mcclResult_t mcclGinIbGdakiDevices(int* ndev) {
  std::lock_guard<std::mutex> lock(mcclGinIbGdakiLockMutex);
  *ndev = mcclGinIbGdakiNDevs;
  return mcclSuccess;
}

mcclResult_t mcclGinIbGdakiGetProperties(int dev, mcclNetProperties_t* props) {
  std::lock_guard<std::mutex> lock(mcclGinIbGdakiLockMutex);
  MCCLCHECK(mcclNetIb.getProperties(mcclGinIbGdakiDevIndexes[dev], props));
  props->netDeviceType = MCCL_NET_DEVICE_GIN_GDAKI;
  return mcclSuccess;
}

mcclResult_t mcclGinIbGdakiListen(void* ctx, int dev, void* opaqueHandle, void** listenComm) {
  std::lock_guard<std::mutex> lock(mcclGinIbGdakiLockMutex);
  return mcclNetIb.listen(ctx, mcclGinIbGdakiDevIndexes[dev], opaqueHandle, listenComm);
}

mcclResult_t mcclGinIbGdakiCreateContext(void* collComm, int nSignals, int nCounters,
                                         int queueDepth, int trafficClass,
                                         void **ginCtx, mcclNetDeviceHandle_v11_t** devHandle) {
  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;
  MCCLCHECK(mcclGinGdakiCreateContext(cComm, nSignals, nCounters, queueDepth, trafficClass, ginCtx, devHandle));
  return mcclSuccess;
}

mcclResult_t mcclGinIbGdakiRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mr_flags, void** mhandle, void **ginHandle) {
  return mcclGinGdakiRegMrSym((struct mcclGinIbCollComm *)collComm, data, size, type, mhandle, ginHandle);
}

mcclResult_t mcclGinIbGdakiDeregMrSym(void* collComm, void* mhandle) {
  return mcclGinGdakiDeregMrSym((struct mcclGinIbCollComm *)collComm, mhandle);
}

mcclResult_t mcclGinIbGdakiDestroyContext(void* ginCtx) {
  return mcclGinGdakiDestroyContext(ginCtx);
}

mcclResult_t mcclGinIbGdakiProgress(void *collComm)
{
  return mcclGinGdakiProgress(collComm);
}

mcclResult_t mcclGinIbGdakiQueryLastError(void *ginCtx, bool *hasError) {
  return mcclGinGdakiQueryLastError(ginCtx, hasError);
}

mcclResult_t mcclGinIbGdakiIGet(void*, uint64_t, void*, size_t, uint64_t, void*, uint32_t, void** request) {
  if (request) *request = NULL;
  WARN("GIN GDAKI iget is unsupported");
  return mcclInternalError;
}

mcclResult_t mcclGinIbGdakiIFlush(void*, void*, uint32_t, void** request) {
  if (request) *request = NULL;
  WARN("GIN GDAKI iflush is unsupported");
  return mcclInternalError;
}

mcclGin_t mcclGinIbGdaki = {
  "GIN_IB_GDAKI",
  mcclGinIbGdakiInit,
  mcclGinIbGdakiDevices,
  mcclGinIbGdakiGetProperties,
  mcclGinIbGdakiListen,
  mcclGinIbConnect,
  mcclGinIbGdakiCreateContext,
  mcclGinIbGdakiRegMrSym,
  NULL, // regMrSymDmaBuf
  mcclGinIbGdakiDeregMrSym,
  mcclGinIbGdakiDestroyContext,
  mcclGinIbCloseColl,
  mcclIbCloseListen,
  NULL,
  NULL,
  NULL,
  mcclGinIbGdakiProgress,
  mcclGinIbGdakiQueryLastError,
  mcclGinIbFinalize,
  mcclGinIbGdakiIGet,
  mcclGinIbGdakiIFlush
};


struct mcclIbGinProxyMrHandle {
  struct mcclIbMrHandle *mrHandle;
  uintptr_t *base_vas;
  uint32_t *rkeys;
};

mcclResult_t mcclGinIbProxyGetProperties(int dev, mcclNetProperties_t* props) {
  MCCLCHECK(mcclNetIb.getProperties(dev, props));
  props->netDeviceType = MCCL_NET_DEVICE_GIN_PROXY;
  return mcclSuccess;
}

mcclResult_t mcclGinIbProxyRegMrSymDmaBuf(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd, uint64_t mr_flags, void** mhandle, void **ginHandle) {
  struct mcclGinIbCollComm *cComm = (struct mcclGinIbCollComm *)collComm;
  struct mcclIbGinProxyMrHandle *ginMrHandle;
  MCCLCHECK(mcclCalloc(&ginMrHandle, 1));

  MCCLCHECKNOWARN(mcclIbRegMrDmaBufInternal(cComm->recvComm, data, size, type, offset, fd, mr_flags, (void **)&ginMrHandle->mrHandle), MCCL_NET);

  MCCLCHECK(mcclCalloc(&ginMrHandle->base_vas, cComm->nranks));
  MCCLCHECK(mcclCalloc(&ginMrHandle->rkeys, cComm->nranks));

  MCCLCHECK(cComm->allGather(cComm, &data, ginMrHandle->base_vas, sizeof(uintptr_t)));
  MCCLCHECK(cComm->allGather(cComm, &ginMrHandle->mrHandle->mrs[0]->rkey, ginMrHandle->rkeys, sizeof(uint32_t)));

  *mhandle = ginMrHandle;
  *ginHandle = ginMrHandle;

  return mcclSuccess;
}

mcclResult_t mcclGinIbProxyRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mr_flags, void** mhandle, void **ginHandle) {
  return mcclGinIbProxyRegMrSymDmaBuf(collComm, data, size, type, 0, -1, mr_flags, mhandle, ginHandle);
}

mcclResult_t mcclGinIbProxyDeregMrSym(void* collComm, void* mhandle) {
  struct mcclGinIbCollComm *cComm = (struct mcclGinIbCollComm *)collComm;
  struct mcclIbGinProxyMrHandle *ginMrHandle = (struct mcclIbGinProxyMrHandle *)mhandle;

  MCCLCHECK(mcclNetIb.deregMr(cComm->recvComm, ginMrHandle->mrHandle));
  free(ginMrHandle->base_vas);
  free(ginMrHandle->rkeys);
  free(ginMrHandle);
  return mcclSuccess;
}

mcclResult_t mcclGinIbProxyCloseColl(void* collComm) {
  free(collComm);
  return mcclSuccess;
}

mcclResult_t mcclGinIbProxyIPut(void *collComm, uint64_t srcOff, void *srcMhandle, size_t size,
                                uint64_t dstOff, void *dstMhandle, uint32_t rank, void **request)
{
  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;

  struct mcclIbGinProxyMrHandle *srcMrHandle = (struct mcclIbGinProxyMrHandle *)srcMhandle;
  struct mcclIbGinProxyMrHandle *dstMrHandle = (struct mcclIbGinProxyMrHandle *)dstMhandle;

  void *srcPtr = (void *)(srcMrHandle->base_vas[cComm->rank] + srcOff);
  void *dstPtr = (void *)(dstMrHandle->base_vas[rank] + dstOff);
  uint32_t lkey = srcMrHandle->mrHandle->mrs[0]->lkey;
  uint32_t rkey = dstMrHandle->rkeys[rank];

  struct mcclIbSendComm* comm = (struct mcclIbSendComm*)cComm->fullSendComm[rank];
  struct mcclIbQp *qp = &comm->base.qps[0];

  struct mcclIbRequest* req;
  MCCLCHECK(mcclIbGetRequest(&comm->base, &req));
  req->type = MCCL_NET_IB_REQ_GIN_IPUT;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  struct ibv_send_wr wr;
  memset(&wr, 0, sizeof(wr));
  struct ibv_sge sge;
  memset(&sge, 0, sizeof(sge));

  wr.opcode                  = IBV_WR_RDMA_WRITE;
  wr.send_flags              = IBV_SEND_SIGNALED;
  wr.wr_id                   = req - comm->base.reqs;
  wr.next                    = NULL;
  wr.wr.rdma.remote_addr     = (uint64_t)dstPtr;
  wr.wr.rdma.rkey            = rkey;
  wr.sg_list = &sge;
  wr.num_sge = 1;

  sge.addr = (uintptr_t)srcPtr;  // Local buffer address
  sge.length = size;  // Size of the transfer
  sge.lkey = lkey;  // Local key

  struct ibv_send_wr* bad_wr;
  MCCLCHECK(wrap_ibv_post_send(qp->qp, &wr, &bad_wr));
  mcclIbAddEvent(req, qp->devIndex, &comm->devs[qp->devIndex].base);

  *request = req;
  return mcclSuccess;
}

mcclResult_t mcclGinIbProxyIPutSignal(void *collComm, uint64_t srcOff, void *srcMhandle,
                                      size_t size, uint64_t dstOff, void *dstMhandle,
                                      uint32_t rank, uint64_t signalOff, void *signalMhandle,
                                      uint64_t signalValue, uint32_t signalOp, void **request)
{
  if (signalOp != MCCL_NET_SIGNAL_OP_INC && signalOp != MCCL_NET_SIGNAL_OP_ADD) {
    WARN("mcclGinIbProxyIPutSignal: Unsupported signalOp %u", signalOp);
    return mcclInvalidArgument;
  }

  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;

  struct mcclIbGinProxyMrHandle *srcMrHandle = (struct mcclIbGinProxyMrHandle *)srcMhandle;
  struct mcclIbGinProxyMrHandle *dstMrHandle = (struct mcclIbGinProxyMrHandle *)dstMhandle;
  struct mcclIbGinProxyMrHandle *signalMrHandle = (struct mcclIbGinProxyMrHandle *)signalMhandle;

  struct mcclIbSendComm* comm = (struct mcclIbSendComm*)cComm->fullSendComm[rank];
  struct mcclIbQp *qp = &comm->base.qps[0];
  int devIndex = qp->devIndex;

  struct mcclIbRequest* req;
  MCCLCHECK(mcclIbGetRequest(&comm->base, &req));
  req->type = MCCL_NET_IB_REQ_GIN_IPUT;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  struct ibv_send_wr wr[2];
  memset(&wr, 0, sizeof(wr));
  struct ibv_sge sge[2];
  memset(&sge, 0, sizeof(sge));

  // If size is 0, we only need to send the signal. srcMrHandle must be non-NULL
  if (size > 0 && dstMrHandle) {
    void *srcPtr = (void *)(srcMrHandle->base_vas[cComm->rank] + srcOff);
    void *dstPtr = (void *)(dstMrHandle->base_vas[rank] + dstOff);
    uint32_t lkey = srcMrHandle->mrHandle->mrs[0]->lkey;
    uint32_t rkey = dstMrHandle->rkeys[rank];

    // PUT
    wr[0].opcode                  = IBV_WR_RDMA_WRITE;
    wr[0].send_flags              = 0; // We only need the CQE from the signal
    wr[0].wr_id                   = req - comm->base.reqs;
    wr[0].next                    = &wr[1];
    wr[0].wr.rdma.remote_addr     = (uint64_t)dstPtr;
    wr[0].wr.rdma.rkey            = rkey;
    wr[0].sg_list = &sge[0];
    wr[0].num_sge = 1;

    sge[0].addr = (uintptr_t)srcPtr;  // Local buffer address
    sge[0].length = size;  // Size of the transfer
    sge[0].lkey = lkey;  // Local key
  }

  void *signalPtr = (void *)(signalMrHandle->base_vas[rank] + signalOff);
  uint32_t signalRkey = signalMrHandle->rkeys[rank];

  // SIGNAL
  wr[1].opcode                  = IBV_WR_ATOMIC_FETCH_AND_ADD;
  wr[1].send_flags              = IBV_SEND_SIGNALED;
  wr[1].wr_id                   = req - comm->base.reqs;  // used for matching completions with request
  wr[1].next                    = NULL;
  wr[1].wr.atomic.remote_addr   = (uint64_t)signalPtr;
  wr[1].wr.atomic.compare_add   = signalOp == MCCL_NET_SIGNAL_OP_INC ? 1 : signalValue;
  wr[1].wr.atomic.rkey          = signalRkey;
  wr[1].sg_list = &sge[1];
  wr[1].num_sge = 1;

  sge[1].addr = (uintptr_t)&comm->putSignalScratchpad;
  sge[1].length = sizeof(comm->putSignalScratchpad);
  sge[1].lkey = comm->devs[devIndex].putSignalScratchpadMr->lkey;

  // Send the put and the signal in one go
  struct ibv_send_wr* bad_wr;
  MCCLCHECK(wrap_ibv_post_send(qp->qp, size > 0 ? &wr[0] : &wr[1], &bad_wr));
  mcclIbAddEvent(req, qp->devIndex, &comm->devs[qp->devIndex].base);
  *request = req;
  return mcclSuccess;
}

mcclResult_t mcclGinIbProxyTest(void *collComm, void *request, int *done) {
  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;
  struct mcclIbRequest* req = (struct mcclIbRequest*)request;
  int rank = req->iput.rank;
  *done = 0;

  if (req->events[0] == 0) {
    *done = 1;
    MCCLCHECK(mcclIbFreeRequest(req));
    return mcclSuccess;
  }
  int wrDone = 0;
  struct ibv_wc wc[4];

  struct mcclIbSendComm* comm = (struct mcclIbSendComm*)cComm->fullSendComm[rank];
  MCCLCHECK(wrap_ibv_poll_cq(comm->devs[0].base.cq, 4, wc, &wrDone));
  for (int i = 0; i < wrDone; i++) {
    if (wc[i].status != IBV_WC_SUCCESS) {
      union mcclSocketAddress addr;
      mcclSocketGetAddr(req->sock, &addr);
      char localGidString[INET6_ADDRSTRLEN] = "";
      char remoteGidString[INET6_ADDRSTRLEN] = "";
      const char* localGidStr = NULL, *remoteGidStr = NULL;
      if (req->devBases[i]->gidInfo.link_layer == IBV_LINK_LAYER_ETHERNET) {
        localGidStr = ibvGetGidStr(&req->devBases[i]->gidInfo.localGid, localGidString, sizeof(localGidString));
        remoteGidStr = ibvGetGidStr(&req->base->remDevs[i].remoteGid, remoteGidString, sizeof(remoteGidString));
      }

      char line[SOCKET_NAME_MAXLEN+1];
      char *hcaName = req->devBases[i]->pd->context->device->name;
      WARN("NET/IB/GIN: Got completion from peer %s with status=%d opcode=%d len=%u vendor err %u (%s)%s%s%s%s hca %s",
          mcclSocketToString(&addr, line), wc[i].status, wc[i].opcode, wc[i].byte_len, wc[i].vendor_err, reqTypeStr[req->type],
          localGidStr ?  " localGid ":"", localGidString, remoteGidStr ? " remoteGids":"", remoteGidString, hcaName);
      return mcclRemoteError;
    }

    struct mcclIbRequest* wcReq = comm->base.reqs + wc[i].wr_id;

    wcReq->events[0]--;
    if (wcReq == req && wcReq->events[0] == 0) {
      *done = 1;
      MCCLCHECK(mcclIbFreeRequest(wcReq));
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclGinIbProxyIGet(void *collComm, uint64_t srcOff, void *srcMhandle, size_t size,
                                uint64_t dstOff, void *dstMhandle, uint32_t rank, void **request) {
  struct mcclGinIbCollComm* cComm = (struct mcclGinIbCollComm*)collComm;

  struct mcclIbGinProxyMrHandle *srcMrHandle = (struct mcclIbGinProxyMrHandle *)srcMhandle;
  struct mcclIbGinProxyMrHandle *dstMrHandle = (struct mcclIbGinProxyMrHandle *)dstMhandle;

  void *srcPtr = (void *)(srcMrHandle->base_vas[rank] + srcOff);
  void *dstPtr = (void *)(dstMrHandle->base_vas[cComm->rank] + dstOff);
  uint32_t lkey = dstMrHandle->mrHandle->mrs[0]->lkey;
  uint32_t rkey = srcMrHandle->rkeys[rank];

  struct mcclIbSendComm* comm = (struct mcclIbSendComm*)cComm->fullSendComm[rank];
  struct mcclIbQp *qp = &comm->base.qps[0];

  struct mcclIbRequest* req;
  MCCLCHECK(mcclIbGetRequest(&comm->base, &req));
  req->type = MCCL_NET_IB_REQ_GIN_IPUT;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  struct ibv_send_wr wr;
  memset(&wr, 0, sizeof(wr));
  struct ibv_sge sge;
  memset(&sge, 0, sizeof(sge));

  wr.opcode                  = IBV_WR_RDMA_READ;
  wr.send_flags              = IBV_SEND_SIGNALED;
  wr.wr_id                   = req - comm->base.reqs;
  wr.next                    = NULL;
  wr.wr.rdma.remote_addr     = (uint64_t)srcPtr;
  wr.wr.rdma.rkey            = rkey;
  wr.sg_list = &sge;
  wr.num_sge = 1;

  sge.addr = (uintptr_t)dstPtr;
  sge.length = size;
  sge.lkey = lkey;

  struct ibv_send_wr* bad_wr;
  MCCLCHECK(wrap_ibv_post_send(qp->qp, &wr, &bad_wr));
  mcclIbAddEvent(req, qp->devIndex, &comm->devs[qp->devIndex].base);

  *request = req;
  return mcclSuccess;
}

mcclResult_t mcclGinIbProxyIFlush(void*, void*, uint32_t, void** request) {
  if (request) *request = NULL;
  WARN("GIN proxy iflush is unsupported");
  return mcclInternalError;
}

// No support for MCCL_IB_SPLIT_DATA_ON_QPS or MCCL_IB_MERGE_NICS
mcclGin_t mcclGinIbProxy = {
  "GIN_IB_PROXY",
  mcclGinIbInit,
  mcclIbDevices,
  mcclGinIbProxyGetProperties,
  mcclIbListen,
  mcclGinIbConnect,
  NULL,
  mcclGinIbProxyRegMrSym,
  mcclGinIbProxyRegMrSymDmaBuf,
  mcclGinIbProxyDeregMrSym,
  NULL,
  mcclGinIbCloseColl,
  mcclIbCloseListen,
  mcclGinIbProxyIPut,
  mcclGinIbProxyIPutSignal,
  mcclGinIbProxyTest,
  NULL,
  NULL,
  mcclGinIbFinalize,
  mcclGinIbProxyIGet,
  mcclGinIbProxyIFlush
};
