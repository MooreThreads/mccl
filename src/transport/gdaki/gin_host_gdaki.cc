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

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <alloc.h>
#include <musa.h>
#include <musa_runtime_api.h>

#include <mutex>

#include "ibvwrap.h"
#include "mlx5/mlx5dvwrap.h"
#include "gin/gin_host.h"
#include "gin_host_gdaki.h"
#include "plugin/mccl_net.h"
#include "param.h"

#include "doca_gpunetio_host.h"
#include "mccl_device/gin/gdaki/gin_gdaki_device_host_common.h"
#include "../net_ib_gin.h"

#define DOCACHECK(call)                                       \
  do {                                                        \
    doca_error_t RES = call;                                  \
    if (RES != DOCA_SUCCESS) {                           \
      /* Print the back trace*/                               \
      INFO(MCCL_NET, "%s:%d -> %d", __FILE__, __LINE__, RES); \
      return mcclSystemError;                                 \
    }                                                         \
  } while (0)

#define DOCACHECKGOTO(call, DOCA_RES, MCCL_RES, label)             \
  do {                                                             \
    DOCA_RES = call;                                               \
    if (DOCA_RES != DOCA_SUCCESS) {                           \
      /* Print the back trace*/                                    \
      INFO(MCCL_NET, "%s:%d -> %d", __FILE__, __LINE__, DOCA_RES); \
      MCCL_RES = mcclSystemError;                                  \
      goto label;                                                  \
    }                                                              \
  } while (0)

#define VERBS_TEST_DBR_SIZE (8)
#define MAX_PCI_ADDRESS_LEN 32U

MCCL_PARAM(GinGdakiNicHandler, "GIN_GDAKI_NIC_HANDLER", 0);
MCCL_PARAM(GinGdakiQpDepth, "GIN_GDAKI_QP_DEPTH", 128);
MCCL_PARAM(GinGdakiUseReliableDB, "GDAKI_USE_RELIABLE_DB", 1);
MCCL_PARAM(GinErrorQuerySec, "GIN_ERROR_QUERY_SEC", 10);
extern int64_t mcclParamIbTimeout();
extern int64_t mcclParamIbRetryCnt();
extern int64_t mcclParamIbPkey();
extern int64_t mcclParamIbSl();
extern int64_t mcclParamIbTc();
extern int64_t mcclParamIbPciRelaxedOrdering();
extern int64_t mcclParamIbDataDirect();

enum gdaki_reliable_db_candidate {
  GDAKI_RELIABLE_DB_CANDIDATE_HW_NO_DBR,
  GDAKI_RELIABLE_DB_CANDIDATE_CX7_RING_ONLY,
  GDAKI_RELIABLE_DB_CANDIDATE_SW_NO_DBR,
  GDAKI_RELIABLE_DB_CANDIDATE_DBR,
};

static const char *gdakiReliableDbCandidateName(enum gdaki_reliable_db_candidate candidate) {
  switch (candidate) {
    case GDAKI_RELIABLE_DB_CANDIDATE_HW_NO_DBR:
      return "gdaki_no_dbr_hw";
    case GDAKI_RELIABLE_DB_CANDIDATE_CX7_RING_ONLY:
      return "gdaki_ring_only_cx7";
    case GDAKI_RELIABLE_DB_CANDIDATE_SW_NO_DBR:
      return "gdaki_no_dbr_sw";
    default:
      return "gdaki_dbr";
  }
}

static void gdakiConfigureReliableDbCandidate(
    enum gdaki_reliable_db_candidate candidate,
    struct doca_gpu_verbs_qp_init_attr_hl *qp_init_attr) {
  qp_init_attr->send_dbr_mode_ext =
    candidate == GDAKI_RELIABLE_DB_CANDIDATE_HW_NO_DBR
      ? DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_NO_DBR_HW
    : candidate == GDAKI_RELIABLE_DB_CANDIDATE_SW_NO_DBR
      ? DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_NO_DBR_SW_EMULATED
      : DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_VALID_DBR;
  qp_init_attr->ring_only_submission =
    candidate == GDAKI_RELIABLE_DB_CANDIDATE_CX7_RING_ONLY;
  qp_init_attr->force_no_dbr_ext = false;
}
extern int64_t mcclParamDmaBufEnable();

static const int MCCL_IB_SL_DEFAULT = 0;
static const int MCCL_IB_TC_DEFAULT = 0;

static inline bool gdakiRelaxedOrderingEnabled() {
  static bool hasCheckedRelaxedOrdering = false;
  static bool relaxedOrderingEnabled = false;

  static std::mutex lockMutex;
  std::lock_guard<std::mutex> lock(lockMutex);

  if (!hasCheckedRelaxedOrdering) {
    int roMode = mcclParamIbPciRelaxedOrdering();
    mcclResult_t r = mcclInternalError;
    if (roMode == 1 || roMode == 2) {
      // Query IBVERBS_1.8 API - needed for IBV_ACCESS_RELAXED_ORDERING support
      r = wrap_ibv_reg_mr_iova2(NULL, NULL, NULL, 0, 0, 0);
    }

    relaxedOrderingEnabled = (r != mcclInternalError);
    hasCheckedRelaxedOrdering = true;
  }
  return relaxedOrderingEnabled;
}

static mcclResult_t gdakiRegMrDmaBuf(struct ibv_mr **mr, struct ibv_pd *pd, void *addr,
                                     size_t length, int access) {
  int status = 0;
  int dmabuf_fd = -1;

  if (mcclParamDmaBufEnable() == 0) return mcclInvalidUsage;

#if MUSA_VERSION >= 39370
  static size_t host_page_size = sysconf(_SC_PAGESIZE);
  size_t aligned_size = length;
  ALIGN_SIZE(aligned_size, host_page_size);

#if MUSA_VERSION >= 40380
  if (mcclParamIbDataDirect()) {
    status = pfn_muMemGetHandleForAddressRange((void *)&dmabuf_fd, (MUdeviceptr)addr, aligned_size,
                                               MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                               MU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE);
    if (status) {
      INFO(MCCL_NET,
           "Failed to get DMA-BUF handle for address range with type PCIE, error=%d. Trying a "
           "different method.",
           status);
      goto try_legacy;
    }
    status = wrap_mlx5dv_reg_dmabuf_mr(mr, pd, 0, aligned_size, 0, dmabuf_fd, access,
                                       MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT);
    if (status) {
      INFO(MCCL_NET,
           "Failed to register memory with DMA-BUF and data direct, error=%d. Trying a different "
           "method.",
           status);
      close(dmabuf_fd);
      dmabuf_fd = -1;
    } else
      goto out;
  }
try_legacy:

#endif

  MUCHECK(muMemGetHandleForAddressRange((void *)&dmabuf_fd, (MUdeviceptr)addr, aligned_size,
                                        MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
  status = wrap_ibv_reg_dmabuf_mr(mr, pd, 0, aligned_size, 0, dmabuf_fd, access);
  if (status)
    INFO(MCCL_NET, "Failed to register memory with DMA-BUF, error=%d. Trying a different method.",
         status);
#else
  status = mcclInvalidUsage;
#endif

#if MUSA_VERSION >= 40380
out:
#endif
  if (dmabuf_fd >= 0) {
    close(dmabuf_fd);
  }
  return (mcclResult_t)status;
}

static mcclResult_t gdakiRegMr(struct ibv_mr **mr, struct ibv_pd *pd, void *addr, size_t length,
                               int access, bool force_strict_ordering = false) {
  int status = 0;

  if (!force_strict_ordering && gdakiRelaxedOrderingEnabled())
    access |= IBV_ACCESS_RELAXED_ORDERING;

  NOWARN(status = gdakiRegMrDmaBuf(mr, pd, addr, length, access), MCCL_NET);
  if (status == mcclSuccess) return mcclSuccess;

  MCCLCHECK(wrap_ibv_reg_mr_iova2(mr, pd, addr, length, 0, access));
  return mcclSuccess;
}

template <typename T>
class GdakiHostGPUMemHandle {
 private:
  MUmemGenericAllocationHandle cumemhandle;
  unsigned int num_elements;

 public:
  T *host_buf;
  T *gpu_buf;

  mcclResult_t allocate(unsigned int num_elements) {
    this->host_buf = (T *)calloc(num_elements, sizeof(T));
    EQCHECK(this->host_buf, nullptr);

    MCCLCHECK(mcclMuMemAlloc((void **)&this->gpu_buf, &this->cumemhandle, MU_MEM_HANDLE_TYPE_NONE,
                             num_elements * sizeof(T)));

    this->num_elements = num_elements;

    return mcclSuccess;
  }

  void deallocate() {
    if (this->host_buf != nullptr) {
      free(this->host_buf);
    }
    if (this->gpu_buf != nullptr) {
      mcclMuMemFree(this->gpu_buf);
    }
  }

  mcclResult_t copy_h_to_d() {
    MCCLCHECK(mcclMusaMemcpy<T>(this->gpu_buf, this->host_buf, this->num_elements));
    return mcclSuccess;
  }

  mcclResult_t copy_d_to_h() {
    MCCLCHECK(mcclMusaMemcpy<T>(this->host_buf, this->gpu_buf, this->num_elements));
    return mcclSuccess;
  }

  GdakiHostGPUMemHandle() : cumemhandle(0), num_elements(0), host_buf(nullptr), gpu_buf(nullptr){};
  GdakiHostGPUMemHandle(unsigned int num_elements) {
    mcclResult_t status = this->allocate(num_elements);
    if (status != mcclSuccess) {
      throw status;
    }
  };

  ~GdakiHostGPUMemHandle() { this->deallocate(); }
};

template <typename T>
class GdakiGlobalGPUBufferTable {
 private:
  MUmemGenericAllocationHandle cumemhandle;
  unsigned int num_elements;
  unsigned int next_unused_idx;
  unsigned int num_ranks;
  GdakiHostGPUMemHandle<__be32> rkeys_hd_mhandle;

 public:
  T *gpu_ptr;
  struct ibv_mr *mr;

  mcclResult_t allocate(unsigned int num_elements, unsigned int num_ranks) {
    MCCLCHECK(mcclMuMemAlloc((void **)&this->gpu_ptr, &this->cumemhandle, MU_MEM_HANDLE_TYPE_NONE,
                             num_elements * sizeof(T)));
    MUSACHECK(musaMemset(this->gpu_ptr, 0, num_elements * sizeof(T)));
    MCCLCHECK(this->rkeys_hd_mhandle.allocate(num_ranks));

    this->num_elements = num_elements;
    this->num_ranks = num_ranks;
    this->next_unused_idx = 0;

    return mcclSuccess;
  }

  void deallocate() {
    if (this->gpu_ptr != nullptr) {
      mcclMuMemFree(this->gpu_ptr);
    }
  }

  mcclResult_t register_mr(struct ibv_pd *ib_pd, bool force_strict_ordering = false) {
    MCCLCHECK(gdakiRegMr(&this->mr, ib_pd, this->gpu_ptr, this->num_elements * sizeof(T),
                         IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                           IBV_ACCESS_REMOTE_ATOMIC,
                         force_strict_ordering));
    return mcclSuccess;
  }

  void deregister_mr() {
    if (this->mr != nullptr) {
      wrap_ibv_dereg_mr(this->mr);
      this->mr = nullptr;
    }
  }

  mcclResult_t exchange_info(struct mcclGinIbCollComm *cComm) {
    __be32 rkey = htobe32(this->mr->rkey);
    MCCLCHECK(cComm->allGather(cComm, &rkey, this->rkeys_hd_mhandle.host_buf, sizeof(__be32)));
    MCCLCHECK(this->rkeys_hd_mhandle.copy_h_to_d());
    return mcclSuccess;
  }

  mcclResult_t allocate_elements(unsigned int num_elements, unsigned int *out_start_idx) {
    if (this->next_unused_idx + num_elements > this->num_elements) {
      WARN("Not enough space to get elements");
      return mcclInvalidUsage;
    }

    *out_start_idx = this->next_unused_idx;
    this->next_unused_idx += num_elements;

    return mcclSuccess;
  }

  mcclResult_t reset_elements(unsigned int start_idx, unsigned int num_elements) {
    if (start_idx > this->num_elements || num_elements > this->num_elements - start_idx)
      return mcclInvalidArgument;
    if (num_elements != 0) {
      MUSACHECK(musaMemset(this->gpu_ptr + start_idx, 0,
                           (size_t)num_elements * sizeof(T)));
    }
    return mcclSuccess;
  }

  void free_elements(unsigned int start_idx, unsigned int num_elements) {
    // No op for now as we don't allow reusing elements.
  }

  uint32_t *get_rkeys_d() { return this->rkeys_hd_mhandle.gpu_buf; }

  GdakiGlobalGPUBufferTable()
    : gpu_ptr(nullptr), mr(nullptr), cumemhandle(0), num_elements(0), next_unused_idx(0){};
  GdakiGlobalGPUBufferTable(unsigned int num_elements, unsigned int num_ranks) {
    this->allocate(num_elements, num_ranks);
  };
  ~GdakiGlobalGPUBufferTable() { this->deallocate(); }
};

struct gdaki_mem_handle {
  int type;
  struct ibv_mr *mr;
  GdakiHostGPUMemHandle<struct mcclGinGdakiMemHandle> *gdaki_mhandle_hd_mhandle;
  GdakiHostGPUMemHandle<uint32_t> *rkeys_hd_mhandle;
};

struct gdaki_exch_info {
  int lid;
  int qpn;
  union ibv_gid gid;
  struct doca_verbs_gid vgid;
  int gid_index;
};

struct gdaki_context {
  int nContexts;
  int nSignalsPerContext;
  int nCountersPerContext;
  int musa_id;
  struct doca_gpu *gdev;
  struct ibv_device *ib_dev;
  struct ibv_context *ib_ctx;    /* DOCA Verbs Context */
  struct ibv_pd *ib_pd;          /* local protection domain */
  struct doca_verbs_ah_attr *ah; /* DOCA Verbs address handle */
  struct doca_verbs_gid gid;

  union ibv_gid rgid;
  struct ibv_port_attr port_attr;
  uint8_t port_num;
  int gid_index;

  uint32_t qp_rq_size;
  uint32_t qp_sq_size;
  struct doca_gpu_verbs_qp_group_hl **gqp_groups;
  struct doca_gpu_verbs_qp_hl **gqps;
  struct doca_gpu_verbs_qp_hl **companion_gqps;

  GdakiGlobalGPUBufferTable<uint64_t> *counters_table;
  GdakiGlobalGPUBufferTable<uint64_t> *signals_table;
  GdakiHostGPUMemHandle<struct mcclGinGdakiGPUContext> *gin_gdaki_gpu_ctx_hd_mhandle;
  struct {
    void *addr;
    struct ibv_mr *mr;
    MUmemGenericAllocationHandle mhandle;
  } sink_buffer;
  struct timespec last_error_query_time;
  bool ring_only_submission;

  struct mcclGinIbCollComm *collComm;
  mcclNetDeviceHandle_v11_t *devHandle;
};

mcclResult_t mcclGinGdakiResetSignalsCounters(void *ginCtx, uint32_t signal0, int nSignals,
                                              uint32_t counter0, int nCounters) {
  if (ginCtx == nullptr || nSignals < 0 || nCounters < 0)
    return mcclInvalidArgument;

  struct gdaki_context *ctx = (struct gdaki_context *)ginCtx;
  for (int contextId = 0; contextId < ctx->nContexts; contextId++) {
    MCCLCHECK(ctx->signals_table->reset_elements(
        (size_t)contextId * ctx->nSignalsPerContext + signal0,
        nSignals));
    MCCLCHECK(ctx->counters_table->reset_elements(
        (size_t)contextId * ctx->nCountersPerContext + counter0,
        nCounters));
  }
  return mcclSuccess;
}

template <typename T>
static inline T gdaki_round_up(T x, T y) {
  return ((x + y - 1) / y) * y;
}

static mcclResult_t gdakiFindDevice(char *ibDevName, struct ibv_device **outIbDev) {
  mcclResult_t status = mcclSuccess;
  int numOfDevice;
  struct ibv_device **devList = nullptr;
  struct ibv_device *ibDev = nullptr;

  assert(ibDevName != nullptr);

  MCCLCHECK(wrap_ibv_get_device_list(&devList, &numOfDevice));

  if (numOfDevice <= 0) {
    MCCL_ERROR_EVENT(MCCL_DOMAIN_IB_VERBS,
                     "IB device discovery found no devices for GDAKI requested_device=%s count=%d",
                     ibDevName, numOfDevice);
    status = mcclSystemError;
    goto fail;
  }

  for (int i = 0; i < numOfDevice; ++i) {
    struct ibv_device *ibDev_ = devList[i];
    if (!strcmp(wrap_ibv_get_device_name(ibDev_), ibDevName)) {
      ibDev = ibDev_;
      break;
    }
  }
  if (!ibDev) {
    WARN("IB device %s not found", ibDevName);
    status = mcclInvalidArgument;
    goto fail;
  }

  *outIbDev = ibDev;

exit:
  return status;
fail:
  MCCLCHECK(wrap_ibv_free_device_list(devList));
  goto exit;
}

static void gdakiFillExchInfo(struct gdaki_exch_info *exch_info, struct gdaki_context *gdaki_ctx,
                              struct doca_gpu_verbs_qp_hl *gqp) {
  exch_info->lid = gdaki_ctx->port_attr.lid;
  exch_info->qpn = doca_verbs_qp_get_qpn(gqp->qp);
  memcpy(exch_info->gid.raw, gdaki_ctx->rgid.raw, sizeof(union ibv_gid));
  memcpy(exch_info->vgid.raw, gdaki_ctx->rgid.raw, sizeof(union ibv_gid));
  exch_info->gid_index = gdaki_ctx->gid_index;
}

static mcclResult_t gdakiCreateVerbsAh(struct gdaki_context *ctx, int ib_sl, int ib_tc,
                                       int ib_gid_index) {
  mcclResult_t status = mcclSuccess;
  doca_error_t docaStatus = DOCA_SUCCESS;

  DOCACHECK(doca_verbs_ah_attr_create(ctx->ib_ctx, &ctx->ah));

  if (ctx->port_attr.link_layer == IBV_LINK_LAYER_INFINIBAND) {
    DOCACHECKGOTO(doca_verbs_ah_attr_set_sl(ctx->ah, ib_sl), docaStatus, status, destroy_verbs_ah);
    DOCACHECKGOTO(doca_verbs_ah_attr_set_addr_type(ctx->ah, DOCA_VERBS_ADDR_TYPE_IB_NO_GRH),
                  docaStatus, status, destroy_verbs_ah);
  } else {
    DOCACHECKGOTO(doca_verbs_ah_attr_set_traffic_class(ctx->ah, ib_tc), docaStatus, status,
                  destroy_verbs_ah);
    DOCACHECKGOTO(doca_verbs_ah_attr_set_addr_type(ctx->ah, DOCA_VERBS_ADDR_TYPE_IPv4),
                  docaStatus, status, destroy_verbs_ah);
  }

  // set_port_num?
  DOCACHECKGOTO(doca_verbs_ah_attr_set_sgid_index(ctx->ah, ib_gid_index), docaStatus, status,
                destroy_verbs_ah);
  DOCACHECKGOTO(doca_verbs_ah_attr_set_hop_limit(ctx->ah, 255), docaStatus, status, destroy_verbs_ah);

  return mcclSuccess;

destroy_verbs_ah:
  DOCACHECK(doca_verbs_ah_attr_destroy(ctx->ah));
  return status;
}

static mcclResult_t gdakiConnectQp(struct gdaki_context *ctx, struct doca_gpu_verbs_qp_hl *gqp,
                                   struct gdaki_exch_info *exch_info) {
  mcclResult_t status = mcclSuccess;
  doca_error_t docaStatus = DOCA_SUCCESS;
  struct doca_verbs_qp_attr *verbs_qp_attr = nullptr;

  DOCACHECK(doca_verbs_ah_attr_set_gid(ctx->ah, exch_info->vgid));
  DOCACHECK(doca_verbs_ah_attr_set_dlid(ctx->ah, exch_info->lid));
  DOCACHECK(doca_verbs_qp_attr_create(&verbs_qp_attr));
  DOCACHECKGOTO(
    doca_verbs_qp_attr_set_path_mtu(verbs_qp_attr, DOCA_VERBS_MTU_SIZE_4K_BYTES),
    docaStatus, status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_rq_psn(verbs_qp_attr, 0), docaStatus, status,
                destroy_verbs_qp_attr);

  DOCACHECKGOTO(doca_verbs_qp_attr_set_sq_psn(verbs_qp_attr, 0), docaStatus, status,
                destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_port_num(verbs_qp_attr, ctx->port_num), docaStatus,
                status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_ack_timeout(verbs_qp_attr, mcclParamIbTimeout()), docaStatus,
                status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_retry_cnt(verbs_qp_attr, mcclParamIbRetryCnt()), docaStatus,
                status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_rnr_retry(verbs_qp_attr, 7), docaStatus, status,
                destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_min_rnr_timer(verbs_qp_attr, 12), docaStatus,
                status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(
    doca_verbs_qp_attr_set_next_state(verbs_qp_attr, DOCA_VERBS_QP_STATE_INIT),
    docaStatus, status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_allow_remote_write(verbs_qp_attr, 1), docaStatus,
                status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_allow_remote_read(verbs_qp_attr, 1), docaStatus,
                status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_allow_remote_atomic(
                  verbs_qp_attr, DOCA_VERBS_QP_ATOMIC_MODE_IB_SPEC),
                docaStatus, status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_ah_attr(verbs_qp_attr, ctx->ah), docaStatus,
                status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_dest_qp_num(verbs_qp_attr, exch_info->qpn),
                docaStatus, status, destroy_verbs_qp_attr);
  DOCACHECKGOTO(doca_verbs_qp_attr_set_pkey_index(verbs_qp_attr, mcclParamIbPkey()), docaStatus,
                status, destroy_verbs_qp_attr);

  DOCACHECKGOTO(doca_verbs_qp_modify(
                  gqp->qp, verbs_qp_attr,
                  DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE |
                    DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ | DOCA_VERBS_QP_ATTR_PKEY_INDEX |
                    DOCA_VERBS_QP_ATTR_PORT_NUM),
                docaStatus, status, destroy_verbs_qp_attr);

  DOCACHECKGOTO(
    doca_verbs_qp_attr_set_next_state(verbs_qp_attr, DOCA_VERBS_QP_STATE_RTR),
    docaStatus, status, destroy_verbs_qp_attr);

  DOCACHECKGOTO(doca_verbs_qp_modify(
                  gqp->qp, verbs_qp_attr,
                  DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_RQ_PSN |
                    DOCA_VERBS_QP_ATTR_DEST_QP_NUM | DOCA_VERBS_QP_ATTR_PATH_MTU |
                    DOCA_VERBS_QP_ATTR_AH_ATTR | DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER),
                docaStatus, status, destroy_verbs_qp_attr);

  DOCACHECKGOTO(
    doca_verbs_qp_attr_set_next_state(verbs_qp_attr, DOCA_VERBS_QP_STATE_RTS),
    docaStatus, status, destroy_verbs_qp_attr);

  DOCACHECKGOTO(doca_verbs_qp_modify(
                  gqp->qp, verbs_qp_attr,
                  DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_SQ_PSN |
                    DOCA_VERBS_QP_ATTR_ACK_TIMEOUT | DOCA_VERBS_QP_ATTR_RETRY_CNT |
                    DOCA_VERBS_QP_ATTR_RNR_RETRY),
                docaStatus, status, destroy_verbs_qp_attr);

  DOCACHECK(doca_verbs_qp_attr_destroy(verbs_qp_attr));

  return mcclSuccess;

destroy_verbs_qp_attr:
  DOCACHECK(doca_verbs_qp_attr_destroy(verbs_qp_attr));
  return status;
}

mcclResult_t mcclGinGdakiCreateContext(void *collComm, int nSignals, int nCounters,
                                       int nContexts, int queueDepth, int trafficClass,
                                       void **outGinCtx, mcclNetDeviceHandle_v11_t **outDevHandle) {
  int status = mcclSuccess;
  doca_error_t docaStatus;

  struct mcclGinIbCollComm *cComm = (struct mcclGinIbCollComm *)collComm;

  char pciBusId[MAX_PCI_ADDRESS_LEN];

  const int rank = cComm->rank;
  const int nranks = cComm->nranks;
  if (nContexts <= 0) return mcclInvalidArgument;
  const int ncontexts = nContexts;
  const int nqps_per_rank = ncontexts;
  const int nqps_for_comm = nqps_per_rank * nranks;  // Number of QPs for communication
  const int ncompanion_qps = nqps_for_comm * 2;      // Number of companion QPs for communication
                                                     // Double because we connect to self.
  const int nqps =
    nqps_per_rank * (nranks + 1);  // +1 for the local rank.
                                   // The last group is the responder of the local rank.

  // TODO: Take these config parameters from the environment variables or users.
  const int num_counters = nCounters;
  const int num_signals = nSignals;
  mcclNetProperties_t props;
  mcclNetDeviceHandle_v11_t *devHandle = nullptr;
  struct gdaki_context *gdaki_ctx = nullptr;
  struct gdaki_exch_info *local_exch_info = nullptr;
  struct gdaki_exch_info *remote_exch_info = nullptr;

  struct doca_gpu_verbs_qp_init_attr_hl qp_init_attr;
  enum doca_gpu_verbs_send_dbr_mode_ext active_send_dbr_mode =
    DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_VALID_DBR;
  bool active_ring_only_submission = false;
  const char *gdaki_path = "gdaki_dbr";
  constexpr uint32_t kTestedCx7VendorPartId = 0x1021;
  uint32_t hca_vendor_part_id = 0;
  uint8_t hca_no_dbr_capability = 0;
  int reliable_db_mode = 1;
  enum gdaki_reliable_db_candidate reliable_db_candidates[4];
  int reliable_db_candidate_count = 0;
  int selected_reliable_db_candidate = -1;

  uint64_t *sink_buffer = nullptr;
  struct ibv_mr *sink_buffer_mr = nullptr;
  MUmemGenericAllocationHandle sink_buffer_mhandle;

  bool need_cpu_proxy = false;

  GdakiHostGPUMemHandle<struct mcclGinGdakiGPUContext> *gin_gdaki_gpu_ctx_hd_mhandle =
    new GdakiHostGPUMemHandle<struct mcclGinGdakiGPUContext>(ncontexts);

  GdakiGlobalGPUBufferTable<uint64_t> *counters_table =
    new GdakiGlobalGPUBufferTable<uint64_t>(num_counters * ncontexts, nranks);
  GdakiGlobalGPUBufferTable<uint64_t> *signals_table =
    new GdakiGlobalGPUBufferTable<uint64_t>(num_signals * ncontexts, nranks);

  int ib_sl = MCCL_IB_SL_DEFAULT;
  const int ib_tc = (mcclParamIbTc() != -1) ? mcclParamIbTc() :
                    (trafficClass != MCCL_NET_TRAFFIC_CLASS_UNDEF) ? trafficClass : MCCL_IB_TC_DEFAULT;
  int ib_gid_index = 0;

  MCCLCHECK(cComm->getProperties(cComm->dev, &props));

  const size_t host_page_size = sysconf(_SC_PAGESIZE);
  gdaki_ctx = (struct gdaki_context *)calloc(1, sizeof(*gdaki_ctx));
  EQCHECKGOTO(gdaki_ctx, nullptr, status, out);
  gdaki_ctx->nContexts = ncontexts;
  gdaki_ctx->nSignalsPerContext = num_signals;
  gdaki_ctx->nCountersPerContext = num_counters;

  devHandle = (mcclNetDeviceHandle_v11_t *)calloc(1, sizeof(*devHandle));
  EQCHECKGOTO(devHandle, nullptr, status, out);

  gdaki_ctx->gqp_groups = (struct doca_gpu_verbs_qp_group_hl **)calloc(
    nqps_for_comm, sizeof(*gdaki_ctx->gqp_groups));
  EQCHECKGOTO(gdaki_ctx->gqp_groups, nullptr, status, out);

  // Main QP
  gdaki_ctx->gqps = (struct doca_gpu_verbs_qp_hl **)calloc(nqps, sizeof(*gdaki_ctx->gqps));
  EQCHECKGOTO(gdaki_ctx->gqps, nullptr, status, out);

  // Companion QP
  gdaki_ctx->companion_gqps =
    (struct doca_gpu_verbs_qp_hl **)calloc(ncompanion_qps, sizeof(*gdaki_ctx->companion_gqps));
  EQCHECKGOTO(gdaki_ctx->companion_gqps, nullptr, status, out);

  local_exch_info = (struct gdaki_exch_info *)calloc(nranks, sizeof(*local_exch_info));
  EQCHECKGOTO(local_exch_info, nullptr, status, out);

  remote_exch_info = (struct gdaki_exch_info *)calloc(nranks, sizeof(*remote_exch_info));
  EQCHECKGOTO(remote_exch_info, nullptr, status, out);

  MUSACHECK(musaGetDevice(&gdaki_ctx->musa_id));
  MUSACHECK(musaDeviceGetPCIBusId(pciBusId, MAX_PCI_ADDRESS_LEN, gdaki_ctx->musa_id));

  DOCACHECKGOTO(doca_gpu_create(pciBusId, &gdaki_ctx->gdev), docaStatus, status, out);

  // Find the IB/RoCE device by name
  MCCLCHECKGOTO(gdakiFindDevice(props.name, &gdaki_ctx->ib_dev), status, out);

  // Open the IB context
  MCCLCHECKGOTO(wrap_ibv_open_device(&gdaki_ctx->ib_ctx, gdaki_ctx->ib_dev), status, out);

  // Allocate the protection domain
  MCCLCHECKGOTO(wrap_ibv_alloc_pd(&gdaki_ctx->ib_pd, gdaki_ctx->ib_ctx), status, out);

  // Exchange counters and signals with peers
  MCCLCHECKGOTO(counters_table->register_mr(gdaki_ctx->ib_pd, true), status, out);
  MCCLCHECKGOTO(signals_table->register_mr(gdaki_ctx->ib_pd, true), status, out);

  MCCLCHECKGOTO(counters_table->exchange_info(cComm), status, out);
  MCCLCHECKGOTO(signals_table->exchange_info(cComm), status, out);

  gdaki_ctx->port_num = props.port;
  MCCLCHECKGOTO(wrap_ibv_query_port(gdaki_ctx->ib_ctx, gdaki_ctx->port_num, &gdaki_ctx->port_attr),
                status, out);

  ib_sl = (mcclParamIbSl() != -1) ? mcclParamIbSl() :
          (gdaki_ctx->port_attr.link_layer == IBV_LINK_LAYER_INFINIBAND &&
           trafficClass != MCCL_NET_TRAFFIC_CLASS_UNDEF) ? trafficClass : MCCL_IB_SL_DEFAULT;

  // Get the GID index
  MCCLCHECKGOTO(cComm->getGidIndex(gdaki_ctx->ib_ctx, gdaki_ctx->port_num, &gdaki_ctx->port_attr, &ib_gid_index), status, out);
  gdaki_ctx->gid_index = ib_gid_index;

  MCCLCHECKGOTO(wrap_ibv_query_gid(gdaki_ctx->ib_ctx, gdaki_ctx->port_num, ib_gid_index, &gdaki_ctx->rgid), status,
                out);

  MCCLCHECKGOTO(gdakiCreateVerbsAh(gdaki_ctx, ib_sl, ib_tc, ib_gid_index), status, out);

  gdaki_ctx->qp_rq_size = 0;
  gdaki_ctx->qp_sq_size = queueDepth > 0 ? queueDepth : mcclParamGinGdakiQpDepth();

  memset(&qp_init_attr, 0, sizeof(qp_init_attr));
  qp_init_attr.gpu_dev = gdaki_ctx->gdev;
  qp_init_attr.ibpd = gdaki_ctx->ib_pd;
  qp_init_attr.sq_nwqe = gdaki_ctx->qp_sq_size;
  qp_init_attr.nic_handler =
    (enum doca_gpu_dev_verbs_nic_handler)mcclParamGinGdakiNicHandler();
  qp_init_attr.mreg_type = DOCA_GPUNETIO_VERBS_MEM_REG_TYPE_DEFAULT;
  if (mcclParamGinGdakiUseReliableDB() < 0 || mcclParamGinGdakiUseReliableDB() > 2) {
    WARN("MCCL_GDAKI_USE_RELIABLE_DB must be 0, 1, or 2");
    status = mcclInvalidArgument;
    goto out;
  }

  {
    struct doca_verbs_device_attr *verbs_device_attr = nullptr;
    docaStatus = doca_verbs_query_device(gdaki_ctx->ib_ctx, &verbs_device_attr);
    if (docaStatus != DOCA_SUCCESS) {
      WARN("Failed to query GDAKI HCA capabilities: %d", docaStatus);
      status = mcclSystemError;
      goto out;
    }
    hca_vendor_part_id = doca_verbs_device_attr_get_vendor_part_id(verbs_device_attr);
    hca_no_dbr_capability =
      doca_verbs_device_attr_get_send_dbr_mode_no_dbr_ext(verbs_device_attr);
    doca_verbs_device_attr_free(verbs_device_attr);
  }

  reliable_db_mode = mcclParamGinGdakiUseReliableDB();
  if (reliable_db_mode == 2 && hca_vendor_part_id != kTestedCx7VendorPartId) {
    WARN("MCCL_GDAKI_USE_RELIABLE_DB=2 requires tested CX-7 vendor_part_id=0x%x; got 0x%x",
         kTestedCx7VendorPartId, hca_vendor_part_id);
    status = mcclInvalidUsage;
    goto out;
  }

  if (reliable_db_mode == 0) {
    reliable_db_candidates[reliable_db_candidate_count++] = GDAKI_RELIABLE_DB_CANDIDATE_DBR;
  } else if (reliable_db_mode == 2) {
    reliable_db_candidates[reliable_db_candidate_count++] =
      GDAKI_RELIABLE_DB_CANDIDATE_CX7_RING_ONLY;
  } else {
    if (hca_no_dbr_capability) {
      reliable_db_candidates[reliable_db_candidate_count++] =
        GDAKI_RELIABLE_DB_CANDIDATE_HW_NO_DBR;
    }
    if (hca_vendor_part_id == kTestedCx7VendorPartId) {
      reliable_db_candidates[reliable_db_candidate_count++] =
        GDAKI_RELIABLE_DB_CANDIDATE_CX7_RING_ONLY;
    }
    reliable_db_candidates[reliable_db_candidate_count++] =
      GDAKI_RELIABLE_DB_CANDIDATE_SW_NO_DBR;
    reliable_db_candidates[reliable_db_candidate_count++] = GDAKI_RELIABLE_DB_CANDIDATE_DBR;
  }

  for (int candidate_idx = 0; candidate_idx < reliable_db_candidate_count; candidate_idx++) {
    const enum gdaki_reliable_db_candidate candidate = reliable_db_candidates[candidate_idx];
    bool candidate_ok = true;
    gdakiConfigureReliableDbCandidate(candidate, &qp_init_attr);
    INFO(MCCL_NET,
         "[%d] GIN GDAKI: trying path=%s mode=%d hca.vendor_part_id=0x%x "
         "capability.send_dbr_mode_no_dbr_ext=%u",
         rank, gdakiReliableDbCandidateName(candidate), reliable_db_mode, hca_vendor_part_id,
         hca_no_dbr_capability);

    for (int qp_idx = 0; qp_idx < nqps_for_comm; qp_idx++) {
      docaStatus =
        doca_gpu_verbs_create_qp_group_hl(&qp_init_attr, &gdaki_ctx->gqp_groups[qp_idx]);
      if (docaStatus == DOCA_SUCCESS) {
        gdaki_ctx->gqps[qp_idx] = &gdaki_ctx->gqp_groups[qp_idx]->qp_main;
        gdaki_ctx->companion_gqps[qp_idx] = &gdaki_ctx->gqp_groups[qp_idx]->qp_companion;

        const enum doca_verbs_qp_send_dbr_mode main_qpc_dbr_mode =
          doca_verbs_qp_get_send_dbr_mode(gdaki_ctx->gqps[qp_idx]->qp);
        const enum doca_verbs_qp_send_dbr_mode companion_qpc_dbr_mode =
          doca_verbs_qp_get_send_dbr_mode(gdaki_ctx->companion_gqps[qp_idx]->qp);
        const bool qpc_mode_matches =
          candidate == GDAKI_RELIABLE_DB_CANDIDATE_HW_NO_DBR
            ? main_qpc_dbr_mode == DOCA_VERBS_QP_SEND_DBR_MODE_NO_DBR_EXT &&
                companion_qpc_dbr_mode == DOCA_VERBS_QP_SEND_DBR_MODE_NO_DBR_EXT
            : main_qpc_dbr_mode == DOCA_VERBS_QP_SEND_DBR_MODE_DBR_VALID &&
                companion_qpc_dbr_mode == DOCA_VERBS_QP_SEND_DBR_MODE_DBR_VALID;
        if (!qpc_mode_matches) {
          WARN("[%d] GIN GDAKI: path=%s query-back mismatch at qp_idx=%d "
               "main.send_dbr_mode=%u companion.send_dbr_mode=%u",
               rank, gdakiReliableDbCandidateName(candidate), qp_idx,
               static_cast<unsigned int>(main_qpc_dbr_mode),
               static_cast<unsigned int>(companion_qpc_dbr_mode));
          candidate_ok = false;
        }
      } else {
        WARN("[%d] GIN GDAKI: path=%s QP group creation failed at qp_idx=%d: %d",
             rank, gdakiReliableDbCandidateName(candidate), qp_idx, docaStatus);
        candidate_ok = false;
      }

      if (!candidate_ok) {
        for (int created_idx = 0; created_idx <= qp_idx; created_idx++) {
          if (gdaki_ctx->gqp_groups[created_idx]) {
            doca_gpu_verbs_destroy_qp_group_hl(gdaki_ctx->gqp_groups[created_idx]);
            gdaki_ctx->gqp_groups[created_idx] = nullptr;
          }
          gdaki_ctx->gqps[created_idx] = nullptr;
          gdaki_ctx->companion_gqps[created_idx] = nullptr;
        }
        break;
      }
    }

    if (candidate_ok) {
      selected_reliable_db_candidate = candidate_idx;
      active_send_dbr_mode = qp_init_attr.send_dbr_mode_ext;
      active_ring_only_submission = qp_init_attr.ring_only_submission;
      gdaki_ctx->ring_only_submission = active_ring_only_submission;
      gdaki_path = gdakiReliableDbCandidateName(candidate);
      break;
    }

    if (candidate_idx + 1 < reliable_db_candidate_count) {
      INFO(MCCL_NET, "[%d] GIN GDAKI: falling back from path=%s to path=%s", rank,
           gdakiReliableDbCandidateName(candidate),
           gdakiReliableDbCandidateName(reliable_db_candidates[candidate_idx + 1]));
    }
  }

  if (selected_reliable_db_candidate < 0) {
    WARN("[%d] GIN GDAKI: no reliable-doorbell candidate could create all QP groups", rank);
    status = mcclSystemError;
    goto out;
  }

  for (int qp_idx = 0; qp_idx < nqps_for_comm; qp_idx++) {
    const unsigned int main_qpc_dbr_mode = static_cast<unsigned int>(
      doca_verbs_qp_get_send_dbr_mode(gdaki_ctx->gqps[qp_idx]->qp));
    const unsigned int companion_qpc_dbr_mode = static_cast<unsigned int>(
      doca_verbs_qp_get_send_dbr_mode(gdaki_ctx->companion_gqps[qp_idx]->qp));
    INFO(MCCL_NET, "[%d] Created a QP group: qp_idx=%d, main_qpn=%#x, companion_qpn=%#x ib_sl=%d, ib_tc=%d qp_sq_size=%d path=%s qpc.main.send_dbr_mode=%u qpc.companion.send_dbr_mode=%u submission_policy=%s",
         rank, qp_idx, doca_verbs_qp_get_qpn(gdaki_ctx->gqps[qp_idx]->qp),
         doca_verbs_qp_get_qpn(gdaki_ctx->companion_gqps[qp_idx]->qp), ib_sl, ib_tc,
         gdaki_ctx->qp_sq_size, gdaki_path, main_qpc_dbr_mode, companion_qpc_dbr_mode,
         active_ring_only_submission ? "ring_only" : "dbr_mode");
  }

  qp_init_attr.send_dbr_mode_ext = DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_VALID_DBR;
  qp_init_attr.ring_only_submission = false;
  qp_init_attr.force_no_dbr_ext = false;
  for (int qp_idx = nqps_for_comm; qp_idx < nqps; qp_idx++) {
    DOCACHECKGOTO(doca_gpu_verbs_create_qp_hl(&qp_init_attr, &gdaki_ctx->gqps[qp_idx]),
                  docaStatus, status, out);
    INFO(MCCL_NET, "[%d] Created a self-loop peer QP: qp_idx=%d, qpn=%#x", rank, qp_idx,
         doca_verbs_qp_get_qpn(gdaki_ctx->gqps[qp_idx]->qp));
  }

  for (int qp_idx = nqps_for_comm; qp_idx < ncompanion_qps; qp_idx++) {
    DOCACHECKGOTO(
      doca_gpu_verbs_create_qp_hl(&qp_init_attr, &gdaki_ctx->companion_gqps[qp_idx]),
      docaStatus, status, out);
    INFO(MCCL_NET, "[%d] Created a self-loop peer companion QP: qp_idx=%d, qpn=%#x", rank, qp_idx,
         doca_verbs_qp_get_qpn(gdaki_ctx->companion_gqps[qp_idx]->qp));
  }

  for (int ctx_idx = 0; ctx_idx < ncontexts; ctx_idx++) {
    // Prepare information for exchange with peers
    for (int rank_idx = 0; rank_idx < nranks; rank_idx++) {
      int qp_idx = rank_idx + ctx_idx * nranks;
      gdakiFillExchInfo(&local_exch_info[rank_idx], gdaki_ctx, gdaki_ctx->gqps[qp_idx]);
    }

    // Exchange information with peers
    MCCLCHECKGOTO(
      cComm->allToAll(cComm, local_exch_info, remote_exch_info, sizeof(struct gdaki_exch_info)),
      status, out);

    for (int rank_idx = 0; rank_idx < nranks; rank_idx++) {
      int qp_idx = rank_idx + ctx_idx * nranks;
      if (rank_idx == rank)
        gdakiFillExchInfo(&remote_exch_info[rank_idx], gdaki_ctx,
                          gdaki_ctx->gqps[nqps_for_comm + ctx_idx]);

      MCCLCHECKGOTO(gdakiConnectQp(gdaki_ctx, gdaki_ctx->gqps[qp_idx], &remote_exch_info[rank_idx]),
                    status, out);

      INFO(MCCL_NET,
           "[%d] Connected main QP: qp_idx=%d, main_qpn=%#x, remote_rank=%d, remote_qpn=%#x", rank,
           qp_idx, doca_verbs_qp_get_qpn(gdaki_ctx->gqps[qp_idx]->qp), rank_idx,
           remote_exch_info[rank_idx].qpn);
    }
  }

  for (int qp_idx = 0; qp_idx < nqps_per_rank; qp_idx++) {
    int peer_qp_idx = nqps_for_comm + qp_idx;
    struct gdaki_exch_info exch_info;
    gdakiFillExchInfo(&exch_info, gdaki_ctx, gdaki_ctx->gqps[qp_idx * nranks + rank]);
    MCCLCHECKGOTO(gdakiConnectQp(gdaki_ctx, gdaki_ctx->gqps[peer_qp_idx], &exch_info), status, out);
    INFO(MCCL_NET, "[%d] Connected self-loop peer QP: qp_idx=%d, qpn=%#x, main_qpn=%#x", rank,
         peer_qp_idx, doca_verbs_qp_get_qpn(gdaki_ctx->gqps[peer_qp_idx]->qp), exch_info.qpn);
  }

  for (int qp_idx = 0; qp_idx < nqps_for_comm; qp_idx++) {
    int peer_qp_idx = nqps_for_comm + qp_idx;
    struct gdaki_exch_info exch_info;
    gdakiFillExchInfo(&exch_info, gdaki_ctx, gdaki_ctx->companion_gqps[peer_qp_idx]);
    MCCLCHECKGOTO(gdakiConnectQp(gdaki_ctx, gdaki_ctx->companion_gqps[qp_idx], &exch_info), status,
                  out);
    INFO(MCCL_NET,
         "[%d] Connected companion QP: qp_idx=%d, companion_qpn=%#x, peer_companion_qpn=%#x", rank,
         qp_idx, doca_verbs_qp_get_qpn(gdaki_ctx->companion_gqps[qp_idx]->qp), exch_info.qpn);

    gdakiFillExchInfo(&exch_info, gdaki_ctx, gdaki_ctx->companion_gqps[qp_idx]);
    MCCLCHECKGOTO(gdakiConnectQp(gdaki_ctx, gdaki_ctx->companion_gqps[peer_qp_idx], &exch_info),
                  status, out);
    INFO(MCCL_NET,
         "[%d] Connected self-loop peer companion QP: qp_idx=%d, peer_companion_qpn=%#x, "
         "companion_qpn=%#x",
         rank, peer_qp_idx, doca_verbs_qp_get_qpn(gdaki_ctx->companion_gqps[peer_qp_idx]->qp),
         exch_info.qpn);
  }

  MCCLCHECKGOTO(mcclMuMemAlloc((void **)&sink_buffer, &sink_buffer_mhandle, MU_MEM_HANDLE_TYPE_NONE,
                               sizeof(uint64_t)),
                status, out);

  MCCLCHECKGOTO(gdakiRegMr(&sink_buffer_mr, gdaki_ctx->ib_pd, sink_buffer, sizeof(uint64_t),
                           IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                             IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC),
                status, out);

  for (int ctx_idx = 0; ctx_idx < ncontexts; ctx_idx++) {
    struct mcclGinGdakiGPUContext *gin_gdaki_gpu_ctx =
      &gin_gdaki_gpu_ctx_hd_mhandle->host_buf[ctx_idx];

    unsigned int buffer_start;
    struct doca_gpu_dev_verbs_qp *tmp_qp;
    struct doca_gpu_dev_verbs_qp *tmp_qp_companion;
    struct doca_gpu_dev_verbs_qp *gdqp_host = nullptr;
    struct doca_gpu_dev_verbs_qp *companion_gdqp_host = nullptr;
    const bool emulate_no_dbr =
      active_send_dbr_mode == DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_NO_DBR_SW_EMULATED;
    const enum doca_gpu_mem_type qp_mem_type =
      emulate_no_dbr ? DOCA_GPU_MEM_TYPE_GPU_CPU : DOCA_GPU_MEM_TYPE_GPU;

    tmp_qp = (struct doca_gpu_dev_verbs_qp *)calloc(nranks,
                                                         sizeof(struct doca_gpu_dev_verbs_qp));
    tmp_qp_companion = (struct doca_gpu_dev_verbs_qp *)calloc(
      nranks, sizeof(struct doca_gpu_dev_verbs_qp));
    for (int qp_idx = 0; qp_idx < nranks; qp_idx++) {
      struct doca_gpu_dev_verbs_qp *qp_cpu =
        gdaki_ctx->gqps[(ctx_idx * nranks) + qp_idx]->qp_gverbs->qp_cpu;
      memcpy(&tmp_qp[qp_idx], qp_cpu, sizeof(struct doca_gpu_dev_verbs_qp));
      need_cpu_proxy |= gdaki_ctx->gqps[(ctx_idx * nranks) + qp_idx]->qp_gverbs->cpu_proxy;

      qp_cpu = gdaki_ctx->companion_gqps[(ctx_idx * nranks) + qp_idx]->qp_gverbs->qp_cpu;
      memcpy(&tmp_qp_companion[qp_idx], qp_cpu, sizeof(struct doca_gpu_dev_verbs_qp));
      need_cpu_proxy |=
        gdaki_ctx->companion_gqps[(ctx_idx * nranks) + qp_idx]->qp_gverbs->cpu_proxy;
    }

    DOCACHECKGOTO(
      doca_gpu_mem_alloc(gdaki_ctx->gdev, sizeof(struct doca_gpu_dev_verbs_qp) * nranks,
                              host_page_size, qp_mem_type,
                              (void **)&gin_gdaki_gpu_ctx->gdqp, (void **)&gdqp_host);
      , docaStatus, status, out);

    MCCLCHECKGOTO(
      mcclMusaMemcpy<struct doca_gpu_dev_verbs_qp>(gin_gdaki_gpu_ctx->gdqp, tmp_qp, nranks),
      status, out);

    DOCACHECKGOTO(
      doca_gpu_mem_alloc(gdaki_ctx->gdev, sizeof(struct doca_gpu_dev_verbs_qp) * nranks,
                              host_page_size, qp_mem_type,
                              (void **)&gin_gdaki_gpu_ctx->companion_gdqp,
                              (void **)&companion_gdqp_host);
      , docaStatus, status, out);

    MCCLCHECKGOTO(mcclMusaMemcpy<struct doca_gpu_dev_verbs_qp>(
                    gin_gdaki_gpu_ctx->companion_gdqp, tmp_qp_companion, nranks),
                  status, out);

    if (emulate_no_dbr) {
      for (int qp_idx = 0; qp_idx < nranks; qp_idx++) {
        struct doca_gpu_verbs_qp* qp_gverbs =
          gdaki_ctx->gqps[(ctx_idx * nranks) + qp_idx]->qp_gverbs;
        if (qp_gverbs->qp_cpu->nic_handler != DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY) {
          qp_gverbs->cpu_db = &gdqp_host[qp_idx].sq_wqe_pi;
        }

        qp_gverbs = gdaki_ctx->companion_gqps[(ctx_idx * nranks) + qp_idx]->qp_gverbs;
        if (qp_gverbs->qp_cpu->nic_handler != DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY) {
          qp_gverbs->cpu_db = &companion_gdqp_host[qp_idx].sq_wqe_pi;
        }
      }
    }

    if (num_counters > 0) {
      MCCLCHECKGOTO(counters_table->allocate_elements(num_counters, &buffer_start), status, out);
      gin_gdaki_gpu_ctx->counters_table.buffer = counters_table->gpu_ptr + buffer_start;
      gin_gdaki_gpu_ctx->counters_table.rkeys = counters_table->get_rkeys_d();
      gin_gdaki_gpu_ctx->counters_table.lkey = htobe32(counters_table->mr->lkey);
      gin_gdaki_gpu_ctx->counters_table.offset = buffer_start;
    }
    if (num_signals > 0) {
      MCCLCHECKGOTO(signals_table->allocate_elements(num_signals, &buffer_start), status, out);
      gin_gdaki_gpu_ctx->signals_table.buffer = signals_table->gpu_ptr + buffer_start;
      gin_gdaki_gpu_ctx->signals_table.rkeys = signals_table->get_rkeys_d();
      gin_gdaki_gpu_ctx->signals_table.lkey = htobe32(signals_table->mr->lkey);
      gin_gdaki_gpu_ctx->signals_table.offset = buffer_start;
    }
    gin_gdaki_gpu_ctx->sink_buffer_lkey = htobe32(sink_buffer_mr->lkey);

    free(tmp_qp);
    free(tmp_qp_companion);
  }

  gdaki_path = active_ring_only_submission
                 ? "gdaki_ring_only_cx7"
               : active_send_dbr_mode == DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_NO_DBR_HW
                 ? "gdaki_no_dbr_hw"
               : active_send_dbr_mode ==
                   DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_NO_DBR_SW_EMULATED
                 ? "gdaki_no_dbr_sw"
                 : "gdaki_dbr";
  INFO(MCCL_NET,
       "[%d] GIN GDAKI: path=%s need_cpu_proxy=%d MCCL_GIN_GDAKI_NIC_HANDLER=%lld "
       "MCCL_GDAKI_USE_RELIABLE_DB=%lld hca.vendor_part_id=0x%x "
       "capability.send_dbr_mode_no_dbr_ext=%u submission_policy=%s",
       rank, gdaki_path, need_cpu_proxy ? 1 : 0, (long long)mcclParamGinGdakiNicHandler(),
       (long long)mcclParamGinGdakiUseReliableDB(),
       hca_vendor_part_id, hca_no_dbr_capability,
       active_ring_only_submission ? "ring_only" : "dbr_mode");

  MCCLCHECKGOTO(gin_gdaki_gpu_ctx_hd_mhandle->copy_h_to_d(), status, out);

  devHandle->netDeviceType = MCCL_NET_DEVICE_GIN_GDAKI;
  devHandle->netDeviceVersion = MCCL_GIN_GDAKI_VERSION;
  devHandle->handle = (void *)gin_gdaki_gpu_ctx_hd_mhandle->gpu_buf;
  devHandle->size = 0;
  devHandle->needsProxyProgress = need_cpu_proxy;

  gdaki_ctx->ib_pd = gdaki_ctx->ib_pd;
  gdaki_ctx->counters_table = counters_table;
  gdaki_ctx->signals_table = signals_table;
  gdaki_ctx->gin_gdaki_gpu_ctx_hd_mhandle = gin_gdaki_gpu_ctx_hd_mhandle;
  gdaki_ctx->sink_buffer.addr = sink_buffer;
  gdaki_ctx->sink_buffer.mr = sink_buffer_mr;
  gdaki_ctx->sink_buffer.mhandle = sink_buffer_mhandle;
  gdaki_ctx->ring_only_submission = active_ring_only_submission;
  gdaki_ctx->collComm = cComm;
  gdaki_ctx->devHandle = devHandle;

  cComm->ginCtx = gdaki_ctx;

  *outDevHandle = devHandle;
  *outGinCtx = gdaki_ctx;

out:
  if (status != mcclSuccess) {
    if (gdaki_ctx) {
      // Clean up any allocated GPU memory
      if (gdaki_ctx->gin_gdaki_gpu_ctx_hd_mhandle) {
        for (int ctx_idx = 0; ctx_idx < ncontexts; ctx_idx++) {
          struct mcclGinGdakiGPUContext *gin_gdaki_gpu_ctx =
            &gdaki_ctx->gin_gdaki_gpu_ctx_hd_mhandle->host_buf[ctx_idx];
          if (gin_gdaki_gpu_ctx->gdqp) {
            doca_gpu_mem_free(gdaki_ctx->gdev, gin_gdaki_gpu_ctx->gdqp);
            gin_gdaki_gpu_ctx->gdqp = nullptr;
          }
          if (gin_gdaki_gpu_ctx->companion_gdqp) {
            doca_gpu_mem_free(gdaki_ctx->gdev, gin_gdaki_gpu_ctx->companion_gdqp);
            gin_gdaki_gpu_ctx->companion_gdqp = nullptr;
          }
        }
      }

      for (int qp_idx = 0; qp_idx < nqps_for_comm; qp_idx++) {
        doca_gpu_verbs_destroy_qp_group_hl(gdaki_ctx->gqp_groups[qp_idx]);
        gdaki_ctx->gqp_groups[qp_idx] = nullptr;
      }
      for (int qp_idx = nqps_for_comm; qp_idx < nqps; qp_idx++) {
        doca_gpu_verbs_destroy_qp_hl(gdaki_ctx->gqps[qp_idx]);
        gdaki_ctx->gqps[qp_idx] = nullptr;
      }
      for (int qp_idx = nqps_for_comm; qp_idx < ncompanion_qps; qp_idx++) {
        doca_gpu_verbs_destroy_qp_hl(gdaki_ctx->companion_gqps[qp_idx]);
        gdaki_ctx->companion_gqps[qp_idx] = nullptr;
      }

      if (gdaki_ctx->gqp_groups) free(gdaki_ctx->gqp_groups);
      if (gdaki_ctx->gqps) free(gdaki_ctx->gqps);
      if (gdaki_ctx->companion_gqps) free(gdaki_ctx->companion_gqps);

      if (gdaki_ctx->gdev) doca_gpu_destroy(gdaki_ctx->gdev);
    }

    if (devHandle) free(devHandle);

    if (sink_buffer_mr) MCCLCHECK(wrap_ibv_dereg_mr(sink_buffer_mr));
    if (sink_buffer) mcclMuMemFree(sink_buffer);

    delete gin_gdaki_gpu_ctx_hd_mhandle;

    if (counters_table) {
      counters_table->deregister_mr();
      delete counters_table;
    }

    if (signals_table) {
      signals_table->deregister_mr();
      delete signals_table;
    }

    if (gdaki_ctx) {
      if (gdaki_ctx->ib_pd) MCCLCHECK(wrap_ibv_dealloc_pd(gdaki_ctx->ib_pd));
      if (gdaki_ctx->ib_ctx) MCCLCHECK(wrap_ibv_close_device(gdaki_ctx->ib_ctx));

      memset(gdaki_ctx, 0, sizeof(*gdaki_ctx));
      free(gdaki_ctx);
    }
  }

  if (local_exch_info) free(local_exch_info);

  if (remote_exch_info) free(remote_exch_info);

  return (mcclResult_t)status;
}

mcclResult_t mcclGinGdakiDestroyContext(void *ginCtx) {
  if (!ginCtx) return mcclInvalidArgument;

  struct gdaki_context *gdaki_ctx = (struct gdaki_context *)ginCtx;
  struct mcclGinIbCollComm *cComm = gdaki_ctx->collComm;
  const int nranks = cComm->nranks;
  const int ncontexts = gdaki_ctx->nContexts;
  const int nqps_per_rank = ncontexts;
  const int nqps_for_comm = nqps_per_rank * nranks;  // Number of QPs for communication
  const int ncompanion_qps = nqps_for_comm * 2;      // Number of companion QPs for communication
                                                     // Double because we connect to self.
  const int nqps =
    nqps_per_rank * (nranks + 1);  // +1 for the local rank.
                                   // The last group is the responder of the local rank.

  for (int qp_idx = 0; qp_idx < nqps_for_comm; qp_idx++) {
    doca_gpu_verbs_destroy_qp_group_hl(gdaki_ctx->gqp_groups[qp_idx]);
    gdaki_ctx->gqp_groups[qp_idx] = nullptr;
  }
  for (int qp_idx = nqps_for_comm; qp_idx < nqps; qp_idx++) {
    doca_gpu_verbs_destroy_qp_hl(gdaki_ctx->gqps[qp_idx]);
    gdaki_ctx->gqps[qp_idx] = nullptr;
  }
  for (int qp_idx = nqps_for_comm; qp_idx < ncompanion_qps; qp_idx++) {
    doca_gpu_verbs_destroy_qp_hl(gdaki_ctx->companion_gqps[qp_idx]);
    gdaki_ctx->companion_gqps[qp_idx] = nullptr;
  }

  if (gdaki_ctx->gqp_groups) free(gdaki_ctx->gqp_groups);
  if (gdaki_ctx->gqps) free(gdaki_ctx->gqps);
  if (gdaki_ctx->companion_gqps) free(gdaki_ctx->companion_gqps);

  if (gdaki_ctx->counters_table) {
    gdaki_ctx->counters_table->deregister_mr();
    delete gdaki_ctx->counters_table;
  }
  if (gdaki_ctx->signals_table) {
    gdaki_ctx->signals_table->deregister_mr();
    delete gdaki_ctx->signals_table;
  }

  if (gdaki_ctx->sink_buffer.mr) MCCLCHECK(wrap_ibv_dereg_mr(gdaki_ctx->sink_buffer.mr));
  if (gdaki_ctx->sink_buffer.addr) MCCLCHECK(mcclMuMemFree(gdaki_ctx->sink_buffer.addr));

  if (gdaki_ctx->gin_gdaki_gpu_ctx_hd_mhandle) {
    for (int ctx_idx = 0; ctx_idx < ncontexts; ctx_idx++) {
      struct mcclGinGdakiGPUContext *gin_gdaki_gpu_ctx =
        &gdaki_ctx->gin_gdaki_gpu_ctx_hd_mhandle->host_buf[ctx_idx];
      if (gin_gdaki_gpu_ctx->gdqp) {
        DOCACHECK(doca_gpu_mem_free(gdaki_ctx->gdev, gin_gdaki_gpu_ctx->gdqp));
      }
      if (gin_gdaki_gpu_ctx->companion_gdqp) {
        DOCACHECK(doca_gpu_mem_free(gdaki_ctx->gdev, gin_gdaki_gpu_ctx->companion_gdqp));
      }
    }
    delete gdaki_ctx->gin_gdaki_gpu_ctx_hd_mhandle;
  }

  if (gdaki_ctx->ah) {
    DOCACHECK(doca_verbs_ah_attr_destroy(gdaki_ctx->ah));
  }

  if (gdaki_ctx->gdev) {
    DOCACHECK(doca_gpu_destroy(gdaki_ctx->gdev));
  }
  if (gdaki_ctx->ib_pd) MCCLCHECK(wrap_ibv_dealloc_pd(gdaki_ctx->ib_pd));
  if (gdaki_ctx->ib_ctx) MCCLCHECK(wrap_ibv_close_device(gdaki_ctx->ib_ctx));

  if (gdaki_ctx->devHandle) free(gdaki_ctx->devHandle);

  memset(gdaki_ctx, 0, sizeof(*gdaki_ctx));
  free(gdaki_ctx);

  return mcclSuccess;
}

mcclResult_t mcclGinGdakiRegMrSym(void *collComm, void *data, size_t size, int type, void **mhandle,
                                  void **ginHandle) {
  struct mcclGinIbCollComm *cComm = (struct mcclGinIbCollComm *)collComm;

  struct gdaki_context *gdaki_ctx = (struct gdaki_context *)cComm->ginCtx;
  struct ibv_mr *mr = nullptr;
  GdakiHostGPUMemHandle<struct mcclGinGdakiMemHandle> *gdaki_mhandle_hd_mhandle =
    new GdakiHostGPUMemHandle<struct mcclGinGdakiMemHandle>(1);
  GdakiHostGPUMemHandle<__be32> *rkeys_hd_mhandle =
    new GdakiHostGPUMemHandle<__be32>(cComm->nranks);
  __be32 rkey;

  struct gdaki_mem_handle *gdaki_mhandle = nullptr;
  gdaki_mhandle = (struct gdaki_mem_handle *)calloc(1, sizeof(*gdaki_mhandle));
  EQCHECK(gdaki_mhandle, nullptr);

  MCCLCHECK(gdakiRegMr(&mr, gdaki_ctx->ib_pd, data, size,
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                         IBV_ACCESS_REMOTE_ATOMIC));

  rkey = htobe32(mr->rkey);
  MCCLCHECK(cComm->allGather(cComm, &rkey, rkeys_hd_mhandle->host_buf, sizeof(__be32)));
  MCCLCHECK(rkeys_hd_mhandle->copy_h_to_d());

  gdaki_mhandle_hd_mhandle->host_buf->rkeys = rkeys_hd_mhandle->gpu_buf;
  gdaki_mhandle_hd_mhandle->host_buf->lkey = htobe32(mr->lkey);
  MCCLCHECK(gdaki_mhandle_hd_mhandle->copy_h_to_d());

  gdaki_mhandle->type = type;
  gdaki_mhandle->mr = mr;
  gdaki_mhandle->gdaki_mhandle_hd_mhandle = gdaki_mhandle_hd_mhandle;
  gdaki_mhandle->rkeys_hd_mhandle = rkeys_hd_mhandle;

  INFO(MCCL_NET, "[%d] Registered MR: data=%p, size=%zu, lkey(be32)=%#x, rkey(be32)=%#x",
       cComm->rank, data, size, htobe32(mr->lkey), htobe32(mr->rkey));

  *mhandle = (void *)gdaki_mhandle;
  *ginHandle = (void *)gdaki_mhandle_hd_mhandle->gpu_buf;

  return mcclSuccess;
}

mcclResult_t mcclGinGdakiDeregMrSym(void *collComm, void *mhandle) {
  struct mcclGinIbCollComm *cComm = (struct mcclGinIbCollComm *)collComm;
  struct gdaki_mem_handle *gdaki_mhandle = (struct gdaki_mem_handle *)mhandle;
  struct ibv_mr *mr = gdaki_mhandle->mr;

  INFO(MCCL_NET, "[%d] Unregistering MR: lkey(be32)=%#x, rkey(be32)=%#x", cComm->rank,
       htobe32(mr->lkey), htobe32(mr->rkey));

  MCCLCHECK(wrap_ibv_dereg_mr(mr));

  delete gdaki_mhandle->gdaki_mhandle_hd_mhandle;
  delete gdaki_mhandle->rkeys_hd_mhandle;

  memset(gdaki_mhandle, 0, sizeof(*gdaki_mhandle));

  free(gdaki_mhandle);

  return mcclSuccess;
}

mcclResult_t mcclGinGdakiProgress(void *collComm) {
  struct mcclGinIbCollComm *cComm = (struct mcclGinIbCollComm *)collComm;
  struct gdaki_context *gdakiCtx = (struct gdaki_context *)cComm->ginCtx;
  const int ncontexts = gdakiCtx->nContexts;
  const int nranks = gdakiCtx->collComm->nranks;
  const int nqpsPerRank = ncontexts;
  const int nqpsForComm = nqpsPerRank * nranks;  // Number of QPs for communication

  for (int qpIdx = 0; qpIdx < nqpsForComm; qpIdx++) {
    struct doca_gpu_verbs_qp *qp = gdakiCtx->gqps[qpIdx]->qp_gverbs;
    if (qp->cpu_proxy) {
      DOCACHECK(doca_gpu_verbs_cpu_proxy_progress(qp));
    }

    qp = gdakiCtx->companion_gqps[qpIdx]->qp_gverbs;
    if (qp->cpu_proxy) {
      DOCACHECK(doca_gpu_verbs_cpu_proxy_progress(qp));
    }
  }

  return mcclSuccess;
}

mcclResult_t mcclGinGdakiGetSubmissionMode(void *ginCtx, bool *ringOnlySubmission) {
  if (ginCtx == nullptr || ringOnlySubmission == nullptr) return mcclInvalidArgument;
  *ringOnlySubmission = ((struct gdaki_context *)ginCtx)->ring_only_submission;
  return mcclSuccess;
}

mcclResult_t mcclGinGdakiQueryLastError(void *ginCtx, bool *hasError) {
  struct gdaki_context *gdakiCtx = (struct gdaki_context *)ginCtx;
  bool hasError_ = false;
  const int ncontexts = gdakiCtx->nContexts;
  const int nranks = gdakiCtx->collComm->nranks;
  const int nqpsPerRank = ncontexts;
  const int nqpsForComm = nqpsPerRank * nranks;  // Number of QPs for communication

  // We throttle the frequency of these queries since they can easily take 250us.
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
    if (ts.tv_sec - gdakiCtx->last_error_query_time.tv_sec +
          (ts.tv_nsec - gdakiCtx->last_error_query_time.tv_nsec) / 1e9 <
        mcclParamGinErrorQuerySec()) {
      goto exit;
    }
    gdakiCtx->last_error_query_time = ts;
  }

  for (int qpIdx = 0; qpIdx < nqpsForComm; qpIdx++) {
    struct doca_gpu_verbs_qp *qp = gdakiCtx->gqps[qpIdx]->qp_gverbs;
    struct doca_gpu_verbs_qp_error_info errorInfo;
    DOCACHECK(doca_gpu_verbs_query_last_error(qp, &errorInfo));
    hasError_ |= errorInfo.has_error;
    if (hasError_) break;

    qp = gdakiCtx->companion_gqps[qpIdx]->qp_gverbs;
    DOCACHECK(doca_gpu_verbs_query_last_error(qp, &errorInfo));
    hasError_ |= errorInfo.has_error;
    if (hasError_) break;
  }
exit:
  *hasError = hasError_;
  return mcclSuccess;
}
