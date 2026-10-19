/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 ************************************************************************/

#include "common.h"

mcclResult_t mcclIbStatsInit(struct mcclIbStats* stat) {
  __atomic_store_n(&stat->fatalErrorCount, 0, __ATOMIC_RELAXED);
  return mcclSuccess;
}

void mcclIbStatsFatalError(struct mcclIbStats* stat) {
  __atomic_fetch_add(&stat->fatalErrorCount, 1, __ATOMIC_RELAXED);
}

mcclResult_t mcclIbStatsCheckFatalCount(struct mcclIbStats* stat, const char* funcName) {
  if (mcclParamIbAsyncEvents() && __atomic_load_n(&stat->fatalErrorCount, __ATOMIC_RELAXED)) {
    MCCL_ERROR_EVENT(MCCL_DOMAIN_IB_VERBS,
                     "IB asynchronous fatal error detected operation=%s fatal_count=%d",
                     funcName, __atomic_load_n(&stat->fatalErrorCount, __ATOMIC_RELAXED));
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

const char* ibvWcStatusStr(enum ibv_wc_status status) {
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

const char* ibvWcOpcodeStr(enum ibv_wc_opcode opcode) {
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

void* mcclIbAsyncThreadMain(void* args) {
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
      MCCL_WARN_EVENT(MCCL_DOMAIN_IB_VERBS, MCCL_NET,
                      "IB GID table changed device=%s port=%d hint=existing QPs may become unreachable",
                      dev->devName, dev->portNum);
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

void mcclIbAddEvent(struct mcclIbRequest* req, int devIndex, struct mcclIbNetCommDevBase* base) {
  req->events[devIndex]++;
  req->devBases[devIndex] = base;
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
