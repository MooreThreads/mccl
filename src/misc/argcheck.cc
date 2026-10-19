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

#include "argcheck.h"
#include "comm.h"

mcclResult_t MusaPtrCheck(const void* pointer, struct mcclComm* comm, const char* ptrname, const char* opname) {
  musaPointerAttributes attr;
  memset(&attr, 0, sizeof(attr));
  musaError_t err = musaPointerGetAttributes(&attr, pointer);
  if (err != musaSuccess || attr.devicePointer == NULL) {
    WARN("%s : %s %p is not a valid pointer", opname, ptrname, pointer);
    return mcclInvalidArgument;
  }
#if MUSART_VERSION >= 38300
  if (attr.type == musaMemoryTypeDevice && attr.device != comm->musaDev) {
#else
  if (attr.memoryType == musaMemoryTypeDevice && attr.device != comm->musaDev) {
#endif
    WARN("%s : %s allocated on device %d mismatchs with MCCL device %d", opname, ptrname, attr.device, comm->musaDev);
    return mcclInvalidArgument;
  }
  return mcclSuccess;
}

mcclResult_t PtrCheck(void* ptr, const char* opname, const char* ptrname) {
  if (ptr == NULL) {
    WARN("%s : %s argument is NULL", opname, ptrname);
    return mcclInvalidArgument;
  }
  return mcclSuccess;
}

mcclResult_t CommCheck(struct mcclComm* comm, const char* opname, const char* ptrname) {
  MCCLCHECK(PtrCheck(comm, opname, ptrname));
  if (comm->startMagic != MCCL_MAGIC || comm->endMagic != MCCL_MAGIC) {
    WARN("Error: corrupted comm object detected");
    return mcclInvalidArgument;
  }
  return mcclSuccess;
}

mcclResult_t ArgsCheck(struct mcclInfo* info) {
  // First, the easy ones
  if (info->root < 0 || info->root >= info->comm->nRanks) {
    WARN("%s : invalid root %d (root should be in the 0..%d range)", info->opName, info->root, info->comm->nRanks);
    return mcclInvalidArgument;
  }
  if (info->datatype < 0 || info->datatype >= mcclNumTypes) {
    WARN("%s : invalid type %d", info->opName, info->datatype);
    return mcclInvalidArgument;
  }

  // mcclMaxRedOp < info->op will always be false due to the sizes of
  // the datatypes involved, and that's by design.  We keep the check though
  // just as a reminder.
  // coverity[result_independent_of_operands]
  if (info->op < 0 || mcclMaxRedOp < info->op) {
    WARN("%s : invalid reduction operation %d", info->opName, info->op);
    return mcclInvalidArgument;
  }
  int opIx = int(mcclUserRedOpMangle(info->comm, info->op)) - int(mcclNumOps);
  if (mcclNumOps <= info->op &&
      (info->comm->userRedOpCapacity <= opIx || info->comm->userRedOps[opIx].freeNext != -1)) {
    WARN("%s : reduction operation %d unknown to this communicator", info->opName, info->op);
    return mcclInvalidArgument;
  }

  if (info->comm->checkPointers) {
    if (info->coll == mcclFuncPutSignal) {
      if (info->count > 0) {
        MCCLCHECK(MusaPtrCheck(info->sendbuff, info->comm, "localbuff", info->opName));
      }
    } else if (info->coll == mcclFuncSignal || info->coll == mcclFuncWaitSignal) {
      // No user data pointer is accessed by the host-side argument checker.
    } else if ((info->coll == mcclFuncSend || info->coll == mcclFuncRecv)) {
      if (info->count >0)
        MCCLCHECK(MusaPtrCheck(info->recvbuff, info->comm, "buff", info->opName));
    } else {
      // Check MUSA device pointers
      if (info->coll != mcclFuncBroadcast || info->comm->rank == info->root) {
        MCCLCHECK(MusaPtrCheck(info->sendbuff, info->comm, "sendbuff", info->opName));
      }
      if (info->coll != mcclFuncReduce || info->comm->rank == info->root) {
        MCCLCHECK(MusaPtrCheck(info->recvbuff, info->comm, "recvbuff", info->opName));
      }
    }
  }
  return mcclSuccess;
}

MCCL_PARAM(AlignmentCheck, "ALIGNMENT_CHECK", 0);
MCCL_PARAM(CacheAlignment, "CACHE_ALIGNMENT", CACHE_LINE_SIZE);

mcclResult_t AlignmentCheck(struct mcclInfo* info) {
  if(mcclParamAlignmentCheck() == 1) {
    uint64_t align = mcclParamCacheAlignment();
    if(align < 1 || align > MEM_ALIGN || !isPow2(align)) {
      WARN("Invalid CACHE_ALIGNMENT value=%ld should be power of 2 and value > 0 and value <= %d", align, MEM_ALIGN);
      return mcclInvalidUsage;
    }
    switch (info->coll)
    {
    case mcclFunc_t::mcclFuncAllGather:
    case mcclFunc_t::mcclFuncGather:
    // For alltoall which uses "mcclGroupStart", "mcclGroupEnd", "mcclSend", "mcclRecv", 
    // we do not know the detailed implementation. So we need WA all send/recv.
    case mcclFunc_t::mcclFuncSend:
    case mcclFunc_t::mcclFuncRecv:
      if ((((uint64_t)info->recvbuff & (align - 1)) ||
          ((info->count * mcclTypeSize(info->datatype)) & (align - 1)))) {
        WARN("%s : %s %p is not aligned to %ld", info->opName, "recvbuff", info->recvbuff, align);
        return mcclInvalidArgument;
      }
      break;
    case mcclFunc_t::mcclFuncAlltoAll:
      if (((info->count * mcclTypeSize(info->datatype)) & (align - 1)) ||
          ((uint64_t)info->recvbuff & (align - 1))) {
        WARN("%s : %s %p is not aligned to %ld", info->opName, "recvbuff", info->recvbuff, align);
        return mcclInvalidArgument;
      }
      break;
    default:
      break;
    }
  }
  return mcclSuccess;
}
