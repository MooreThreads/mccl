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

#ifndef MCCL_ALLOCATOR_H_
#define MCCL_ALLOCATOR_H_

#include "mccl.h"
#include <stdint.h>
#include <musa_runtime.h>

////////////////////////////////////////////////////////////////////////////////
// mcclSpace: Allocates contiguous segments of non-negative integers. Useful
// as a memory allocator when we can't put allocator state within the memory
// being allocated.

struct mcclSpace {
  int count;
  int capacity;
  int64_t* cuts;
};

void mcclSpaceConstruct(struct mcclSpace* a);
void mcclSpaceDestruct(struct mcclSpace* a);
mcclResult_t mcclSpaceAlloc(struct mcclSpace* a, int64_t spaceLimit, int64_t objSize, int objAlign, int64_t* outObjOffset);
mcclResult_t mcclSpaceFree(struct mcclSpace* a, int64_t objOffset, int64_t objSize);


////////////////////////////////////////////////////////////////////////////////
// mcclShadowPool: Allocates device-side objects, their host-side shadows, and
// maintains the device->host object address mapping.

struct mcclShadowObject;
struct mcclShadowPage;
struct mcclShadowPool {
  int count, hbits;
  struct mcclShadowObject** table;
  musaMemPool_t memPool;
  struct mcclShadowPage* pages;
};

void mcclShadowPoolConstruct(struct mcclShadowPool*);
mcclResult_t mcclShadowPoolDestruct(struct mcclShadowPool*);
mcclResult_t mcclShadowPoolAlloc(struct mcclShadowPool*, size_t size, void** outDevObj, void** outHostObj, musaStream_t stream);
mcclResult_t mcclShadowPoolFree(struct mcclShadowPool*, void* devObj, musaStream_t stream);
mcclResult_t mcclShadowPoolToHost(struct mcclShadowPool*, void* devObj, void** outHostObj);

template<typename T>
static inline mcclResult_t mcclShadowPoolAlloc(struct mcclShadowPool* pool, T** outDevObj, T** outHostObj, musaStream_t stream) {
  void* devObj;
  void* hostObj;
  mcclResult_t got = mcclShadowPoolAlloc(pool, sizeof(T), &devObj, &hostObj, stream);
  if (outDevObj) *outDevObj = (T*)devObj;
  if (outHostObj) *outHostObj = (T*)hostObj;
  return got;
}

template<typename T>
static inline mcclResult_t mcclShadowPoolToHost(struct mcclShadowPool* pool, T* devObj, T** hostObj) {
  return mcclShadowPoolToHost(pool, (void*)devObj, (void**)hostObj);
}

#endif
