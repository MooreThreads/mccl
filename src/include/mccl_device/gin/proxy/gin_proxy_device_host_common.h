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

#ifndef GIN_PROXY_DEFS_H
#define GIN_PROXY_DEFS_H

#include <stdint.h>
#include <stddef.h>

#define MCCL_GIN_PROXY_VERSION 101

// GFD completion IDs are 16 bits wide. A capacity of 1 << 16 provides the
// complete uint16_t index range, 0..UINT16_MAX, without truncation.
#define MCCL_GIN_PROXY_MAX_COMPLETION_INDICES (1 << 16)

typedef enum {
  mcclGinProxyOpPut = 1 << 0,
  mcclGinProxyOpWithInline = 1 << 1,
  mcclGinProxyOpWithCounter = 1 << 2,
  mcclGinProxyOpWithSignalInc = 1 << 3,
  mcclGinProxyOpWithSignalAdd = 1 << 4,
  mcclGinProxyOpGet = 1 << 5,
  mcclGinProxyOpFlush = 1 << 6,
  // A VA signal is delivered by its own signal-only GFD: it carries a window
  // handle/offset instead of a put, so it never sets the Put bit.
  mcclGinProxyOpVASignal = 1 << 7,
  // Records the caller's requested semantics. Absence means strong so every
  // legacy GFD remains strong. Current MCCL backends execute both forms as
  // strong, but retaining this bit avoids a future device/host ABI change.
  mcclGinProxyOpWeakSignal = 1 << 8,
  mcclGinProxyOpBaseMask = mcclGinProxyOpPut | mcclGinProxyOpGet | mcclGinProxyOpFlush,
  mcclGinProxyOpSignalMask = mcclGinProxyOpWithSignalInc | mcclGinProxyOpWithSignalAdd,
} mcclGinProxyOp_t;

static_assert((mcclGinProxyOpWeakSignal & mcclGinProxyOpBaseMask) == 0,
              "weak-signal bit must not overlap the proxy base operation mask");
static_assert((mcclGinProxyOpWeakSignal & mcclGinProxyOpSignalMask) == 0,
              "weak-signal bit must not overlap the proxy signal operation mask");

static_assert(sizeof(void *) == sizeof(uint64_t) && sizeof(size_t) == sizeof(uint64_t),
              "The proxy code is built on the assumption that the pointer size is 64 bits and at "
              "most 57 bits are used for the actual pointer.");

typedef union {
  uint64_t raw;
  struct {
    uint64_t v : 1;
    uint64_t resv : 63;
  } __attribute__((packed)) flag;
  struct {
    uint64_t flag : 1;
    // was `op`: kept zero so a stale peer still reading op from here sees 0 and fails loudly
    uint64_t resv : 6;
    uint64_t size : 57;
  } __attribute__((packed)) header;
  struct {
    // the last bit is the flag, so we support 63 bit VAs
    uint64_t flag : 1;
    uint64_t srcOff : 63;
  } __attribute__((packed)) srcOff;
  struct {
    // the last bit is the flag, so we support 63 bit VAs
    uint64_t flag : 1;
    uint64_t srcHandle : 63;
  } __attribute__((packed)) srcHandle;
  // A VA-signal-only GFD re-uses the src words to carry the signal's window
  // handle and GIN-relative offset. A PUT targeting a VA signal is split into a
  // data GFD (src words) plus a separate VA-signal GFD, so the two never clash.
  struct {
    // the last bit is the flag, so we support 63 bit VAs
    uint64_t flag : 1;
    uint64_t vaSignalOff : 63;
  } __attribute__((packed)) vaSignalOff;
  struct {
    // the last bit is the flag, so we support 63 bit VAs
    uint64_t flag : 1;
    uint64_t vaSignalHandle : 63;
  } __attribute__((packed)) vaSignalHandle;
  struct {
    uint8_t flag : 1;
    uint8_t resv : 7;
    uint32_t inlineValLow;
    uint16_t inlineValLow2;
  } __attribute__((packed)) inlineLow;
  // inline supports a max of 96 bit / 12 byte values
  struct {
    uint8_t flag : 1;
    uint8_t resv : 7;
    uint16_t inlineValHigh;
    uint8_t resv1;
    uint32_t resv2;
  } __attribute__((packed)) inlineHigh;
  struct {
    // the last bit is the flag, so we support 63 bit VAs
    uint64_t flag : 1;
    uint64_t dstOff : 63;
  } __attribute__((packed)) dstOff;
  struct {
    // the last bit is the flag, so we support 63 bit VAs
    uint64_t flag : 1;
    uint64_t dstHandle : 63;
  } __attribute__((packed)) dstHandle;
  struct {
    uint8_t flag : 1;
    uint8_t resv1 : 7;
    // must be non-zero if WITH_COUNTER is set
    uint16_t counterId;
    // must be non-zero if WITH_SIGNAL_INC, WITH_SIGNAL_ADD, or WITH_SIGNAL_SET is set
    uint16_t signalId;
    uint16_t signalValLow;
    uint8_t resv2;
  } __attribute__((packed)) completion;
  struct {
    uint8_t flag : 1;
    uint8_t resv : 7;
    uint16_t signalValLow2;
    uint32_t signalValHigh;
  } __attribute__((packed)) signalVal;
  // op lives here rather than in the header so it can be wider than 6 bits
  struct {
    uint8_t flag : 1;
    uint8_t resv : 7;
    uint16_t op;
    uint8_t resv2;
    uint32_t resv3;
  } __attribute__((packed)) headerExt;
} mcclGinProxyQword_t;
static_assert(sizeof(mcclGinProxyQword_t) == sizeof(uint64_t),
              "sizeof(mcclGinProxyQword_t) != sizeof(uint64_t)");

typedef enum {
  mcclGinProxyGfdHeader = 0,
  mcclGinProxyGfdInlineLow = 1,
  mcclGinProxyGfdInlineHigh = 2,
  mcclGinProxyGfdSrcOff = 1,
  mcclGinProxyGfdSrcHandle = 2,
  mcclGinProxyGfdVASignalOff = 1,    // re-uses the src word
  mcclGinProxyGfdVASignalHandle = 2, // re-uses the src word
  mcclGinProxyGfdDstOff = 3,
  mcclGinProxyGfdDstHandle = 4,
  mcclGinProxyGfdCompletion = 5,
  mcclGinProxyGfdSignalVal = 6,
  mcclGinProxyGfdHeaderExt = 7,
  mcclGinProxyGfdQwords = 8,
} mcclGinProxyGfdQwordIdx_t;

typedef struct __attribute__((packed)) {
  mcclGinProxyQword_t qword[mcclGinProxyGfdQwords];
} mcclGinProxyGfd_t;
static_assert(sizeof(mcclGinProxyGfd_t) == 64,
              "sizeof(mcclGinProxyGfd_t) != 64 - it is crucial the GFD is 64 bytes!");

typedef struct {
  int nranks;
  uint32_t queueSize;
  mcclGinProxyGfd_t *queues;
  uint32_t *pis;
  // The consumer indices will reside in CPU or GPU memory depending on the availability of GDR
  uint32_t *cis;

  uint64_t *counters;
  uint64_t *signals;
  // Optimized policy bit copied from the per-collComm runtime capability.
  // When set, any received signal implies all preceding puts are flushed.
  uint8_t flushesAllPutsOnAnySignal;
} mcclGinProxyGpuCtx_t;

#endif
