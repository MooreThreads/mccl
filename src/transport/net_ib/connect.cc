/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common.h"
#include "../net_ib_gin.h"

#include <algorithm>
#include <random>

static int mcclIbEnlbVersion = 0;
static int mcclIbEnlbGroupSplitNum = 1;
static int mcclIbEnlbRandomBias = 1;

mcclResult_t mcclIbEnlbSetup() {
  if (mcclParamIbENLBMode() != 2) {
    __atomic_store_n(&mcclIbEnlbVersion, 0, __ATOMIC_RELEASE);
    INFO(MCCL_INIT | MCCL_NET, "NET/IB : Disabled ENLB");
    return mcclSuccess;
  }
  int64_t qpsPerConn = mcclParamIbQpsPerConn();
  if (qpsPerConn <= 0 || qpsPerConn > MCCL_IB_MAX_QPS) {
    __atomic_store_n(&mcclIbEnlbVersion, 0, __ATOMIC_RELEASE);
    WARN("NET/IB : Invalid IB_QPS_PER_CONNECTION=%lld, expected 1..%d",
         (long long)qpsPerConn, MCCL_IB_MAX_QPS);
    return mcclInvalidArgument;
  }
  int64_t rawGroupSplitNum = mcclParamIbGroupSplitNum();
  int groupSplitNum = 1;
  if (rawGroupSplitNum <= 0 || rawGroupSplitNum > INT_MAX) {
    WARN("NET/IB : Unexpected ENLB groupSplitNum(%lld), reset to 1",
         (long long)rawGroupSplitNum);
  } else {
    groupSplitNum = (int)rawGroupSplitNum;
  }
  int randomBias = 1;
  if (mcclParamIbEnlb2RandomBias()) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(1, 1024);
    randomBias = dis(gen);
  }
  __atomic_store_n(&mcclIbEnlbGroupSplitNum, groupSplitNum, __ATOMIC_RELAXED);
  __atomic_store_n(&mcclIbEnlbRandomBias, randomBias, __ATOMIC_RELAXED);
  __atomic_store_n(&mcclIbEnlbVersion, 2, __ATOMIC_RELEASE);
  INFO(MCCL_INIT | MCCL_NET,
       "NET/IB : Enable ENLB 2.0 qpsPerConn=%d groupSplitNum=%d bondMode=%lld randomBias=%d",
       (int)qpsPerConn, groupSplitNum,
       (long long)mcclParamIbBondMode(), randomBias);
  INFO(MCCL_INIT | MCCL_NET, "NET/IB : ENLB 2.0 flow label bias=%d",
       randomBias);
  return mcclSuccess;
}

static mcclResult_t mcclIbEnlbValidateNqps(int64_t qpsPerConn, int localNdevs,
                                           int remoteNdevs, int* nqps) {
  if (qpsPerConn <= 0 || qpsPerConn > MCCL_IB_MAX_QPS) {
    WARN("NET/IB : Invalid IB_QPS_PER_CONNECTION=%lld, expected 1..%d",
         (long long)qpsPerConn, MCCL_IB_MAX_QPS);
    return mcclInvalidArgument;
  }
  int64_t maxNdevs = std::max(localNdevs, remoteNdevs);
  int64_t totalNqps = qpsPerConn * maxNdevs;
  if (totalNqps <= 0 || totalNqps > MCCL_IB_MAX_QPS) {
    WARN("NET/IB : Invalid total QPs per connection (%lld = %lld * %lld), expected 1..%d",
         (long long)totalNqps, (long long)qpsPerConn, (long long)maxNdevs,
         MCCL_IB_MAX_QPS);
    return mcclInvalidArgument;
  }
  *nqps = (int)totalNqps;
  return mcclSuccess;
}

static mcclResult_t mcclIbEnlbGetFlowLabel(int qpIndex, int* flowLabel) {
  *flowLabel = 0;
  if (__atomic_load_n(&mcclIbEnlbVersion, __ATOMIC_ACQUIRE) != 2) return mcclSuccess;
  int randomBias = __atomic_load_n(&mcclIbEnlbRandomBias, __ATOMIC_RELAXED);
  *flowLabel = randomBias +
      (mcclParamIbBondMode() != 0 ? qpIndex / 2 : qpIndex);
  if (*flowLabel < 0 || *flowLabel > 0x3fff) {
    WARN("NET/IB : Unexpected ENLB flow label %d, reset to zero", *flowLabel);
    *flowLabel = 0;
  }
  return mcclSuccess;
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
    MCCL_ERROR_EVENT(MCCL_DOMAIN_IB_VERBS,
                     "RoCE GID type open failed device=%s port=%d gid_index=%d path=%s errno=%d error=%s",
                     deviceName, portNum, gidIndex, roceTypePath, errno, strerror(errno));
    return mcclSystemError;
  }
  int ret = read(fd, gidRoceVerStr, 15);
  close(fd);

  if (ret == -1) {
    // In containerized environments, read could return EINVAL if the GID index is not mapped to the
    // container sysfs. In this case return mcclSuccess and let the caller move to next GID index.
    if (errno == EINVAL) return mcclSuccess;
    MCCL_ERROR_EVENT(MCCL_DOMAIN_IB_VERBS,
                     "RoCE GID type read failed device=%s port=%d gid_index=%d path=%s errno=%d error=%s",
                     deviceName, portNum, gidIndex, roceTypePath, errno, strerror(errno));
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

static uint16_t mcclIbExtractLocalSubnetPrefix(uint64_t subnet_prefix)
{
  return (be64toh(subnet_prefix) & 0xffff);
}

static int mcclIbExtractFlid (union ibv_gid *gid)
{
  return ntohs(*((uint16_t*)((uintptr_t)(gid->raw) + 4)));
}

mcclResult_t mcclIbGetGidIndex(struct ibv_context *context, uint8_t portNum, struct ibv_port_attr* portAttr, int *gidIndex) {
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
  INFO(MCCL_NET, "NET/IB LIFECYCLE: destroy base=%p dev=%d cq=%p pd=%p pdRefs=%d mrCache=%d",
       base, base->ibDevN, base->cq, base->pd, mcclIbDevs[base->ibDevN].pdRefs,
       mcclIbDevs[base->ibDevN].mrCache.population);
  MCCLCHECK(wrap_ibv_destroy_cq(base->cq));
  base->cq = nullptr;

  std::lock_guard<std::mutex> lock(mcclIbDevs[base->ibDevN].mutex);
  struct mcclIbDev* ibDev = &mcclIbDevs[base->ibDevN];
  const int refsAfter = --ibDev->pdRefs;
  INFO(MCCL_NET, "NET/IB LIFECYCLE: base=%p dev=%d pd=%p pdRefsAfter=%d mrCache=%d",
       base, base->ibDevN, ibDev->pd, refsAfter, ibDev->mrCache.population);
  if (refsAfter == 0) {
    for (int i = 0; i < ibDev->mrCache.population; i++) {
      struct mcclIbMr* slot = &ibDev->mrCache.slots[i];
      INFO(MCCL_NET,
           "NET/IB LIFECYCLE: live MR before PD dealloc dev=%d slot=%d mr=%p addr=%p pages=%zu refs=%d",
           base->ibDevN, i, slot->mr, (void*)slot->addr, slot->pages, slot->refs);
    }
    INFO(MCCL_NET, "NET/IB LIFECYCLE: dealloc PD begin dev=%d pd=%p mrCache=%d",
         base->ibDevN, ibDev->pd, ibDev->mrCache.population);
    MCCLCHECK(wrap_ibv_dealloc_pd(ibDev->pd));
    INFO(MCCL_NET, "NET/IB LIFECYCLE: dealloc PD done dev=%d pd=%p", base->ibDevN,
         ibDev->pd);
    ibDev->pd = nullptr;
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

mcclResult_t mcclIbRtrQp(struct ibv_qp* qp, struct mcclIbGidInfo* sGidInfo,
                         uint32_t dest_qp_num, struct mcclIbDevInfo* info,
                         bool fifoTc, int tc, int sl, int flowLabel = 0) {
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
    qpAttr.ah_attr.grh.flow_label = flowLabel;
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
  TRACE(MCCL_NET, "NET/IB : mcclIbRtrQp qpn=%u mtu=%d dst=%u ll=%u port=%u sl: %d tc: %d flowLabel: %d", qp->qp_num, info->mtu, dest_qp_num, info->link_layer, info->ib_port, qpAttr.ah_attr.sl, qpAttr.ah_attr.grh.traffic_class, flowLabel);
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
  MCCLCHECKGOTO(mcclIbEnlbValidateNqps(mcclParamIbQpsPerConn(), comm->base.vProps.ndevs,
                                       remoteVProps.ndevs, &comm->base.nqps), ret, fail);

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
    int flowLabel = 0;
    MCCLCHECKGOTO(mcclIbEnlbGetFlowLabel(q, &flowLabel), ret, fail);
    MCCLCHECKGOTO(mcclIbRtrQp(qp, &commDev->base.gidInfo, remQpInfo->qpn, remDevInfo, false, remMeta.tc, remMeta.sl, flowLabel), ret, fail);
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
  MCCLCHECKGOTO(mcclIbEnlbValidateNqps(mcclParamIbQpsPerConn(), rComm->base.vProps.ndevs,
                                       remoteVProps.ndevs, &rComm->base.nqps), ret, fail);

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

    int flowLabel = 0;
    MCCLCHECKGOTO(mcclIbEnlbGetFlowLabel(q, &flowLabel), ret, fail);
    MCCLCHECKGOTO(mcclIbRtrQp(qp->qp, &rCommDev->base.gidInfo, remMeta.qpInfo[q].qpn, remDevInfo, true, remMeta.tc, remMeta.sl, flowLabel), ret, fail);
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

mcclResult_t mcclIbCloseSend(void* sendComm) {
  struct mcclIbSendComm* comm = (struct mcclIbSendComm*)sendComm;
  if (comm) {
    INFO(MCCL_NET, "NET/IB LIFECYCLE: closeSend begin comm=%p nqps=%d ndevs=%d",
         comm, comm->base.nqps, comm->base.vProps.ndevs);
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

    INFO(MCCL_NET, "NET/IB LIFECYCLE: closeSend resources released comm=%p", comm);
    free(comm);
  }
  TIME_PRINT("IB");
  return mcclSuccess;
}

mcclResult_t mcclIbCloseRecv(void* recvComm) {
  struct mcclIbRecvComm* comm = (struct mcclIbRecvComm*)recvComm;
  if (comm) {
    INFO(MCCL_NET, "NET/IB LIFECYCLE: closeRecv begin comm=%p nqps=%d ndevs=%d flush=%d",
         comm, comm->base.nqps, comm->base.vProps.ndevs, comm->flushEnabled);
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
    INFO(MCCL_NET, "NET/IB LIFECYCLE: closeRecv resources released comm=%p", comm);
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
