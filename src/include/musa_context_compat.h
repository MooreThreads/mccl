/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef MCCL_MUSA_CONTEXT_COMPAT_H_
#define MCCL_MUSA_CONTEXT_COMPAT_H_

#include <musa.h>

// Shared helper for direct context creation callers. Library callers keep
// using the existing dynamically loaded entry.
static inline MUresult mcclCtxCreate(
    MUcontext* context, unsigned int flags, MUdevice device) {
#if (MUSA_VERSION / 10000) <= 5
  return muCtxCreate(context, flags, device);
#else
  int driverVersion = 0;
  MUresult result = muDriverGetVersion(&driverVersion);
  if (result != MUSA_SUCCESS) return result;
  const bool hasCreateParams = (driverVersion / 10000) > 5;

  // Query the logical entry point with a version the actual driver supports.
  void* entry = nullptr;
  MUdriverProcAddressQueryResult status = MU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  result = muGetProcAddress("muCtxCreate", &entry,
                            hasCreateParams ? (MUSA_VERSION / 10000) * 10000 : 40300,
                            MU_GET_PROC_ADDRESS_DEFAULT, &status);
  if (result != MUSA_SUCCESS) return result;
  if (status != MU_GET_PROC_ADDRESS_SUCCESS || entry == nullptr)
    return MUSA_ERROR_NOT_SUPPORTED;
  if (hasCreateParams)
    return reinterpret_cast<decltype(&muCtxCreate)>(entry)(context, nullptr, flags, device);
  using LegacyCreate = MUresult (MUSAAPI *)(MUcontext*, unsigned int, MUdevice);
  return reinterpret_cast<LegacyCreate>(entry)(context, flags, device);
#endif
}

#endif
