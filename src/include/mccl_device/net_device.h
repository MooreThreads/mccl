/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_NET_DEVICE_H_
#define MCCL_NET_DEVICE_H_

#define MCCL_NET_DEVICE_INVALID_VERSION      0x0
#define MCCL_NET_MTU_SIZE                    4096

// Arbitrary version number - A given MCCL build will only be compatible with a single device networking plugin
// version. MCCL will check the supplied version number from net->getProperties() and compare to its internal version.
#define MCCL_NET_DEVICE_UNPACK_VERSION 0x7

typedef enum {
  MCCL_NET_DEVICE_HOST=0,
  MCCL_NET_DEVICE_UNPACK=1,
  MCCL_NET_DEVICE_GIN_PROXY=2,
  MCCL_NET_DEVICE_GIN_GDAKI=3,
} mcclNetDeviceType;

typedef struct {
  mcclNetDeviceType netDeviceType; // Network offload type
  int netDeviceVersion;            // Version number for network offload
  void* handle;
  size_t size;
  int needsProxyProgress;
} mcclNetDeviceHandle_v7_t;

typedef mcclNetDeviceHandle_v7_t mcclNetDeviceHandle_v8_t;
typedef mcclNetDeviceHandle_v8_t mcclNetDeviceHandle_v9_t;
typedef mcclNetDeviceHandle_v9_t mcclNetDeviceHandle_v10_t;
typedef mcclNetDeviceHandle_v10_t mcclNetDeviceHandle_v11_t;
typedef mcclNetDeviceHandle_v11_t mcclNetDeviceHandle_t;

#endif
