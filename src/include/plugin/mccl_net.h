/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_NET_H_
#define MCCL_NET_H_

#include "mccl.h"
#include "mccl_common.h"
#include "mccl_device/net_device.h"
#include <stdint.h>

#define MCCL_NET_HANDLE_MAXSIZE 128
//Maximum value MCCL can accept for maxP2pBytes and maxCollBytes net properties
#define MCCL_MAX_NET_SIZE_BYTES (1*1024*1024*1024*1024L)
#define MCCL_NET_OPTIONAL_RECV_COMPLETION 0x1
#define MCCL_NET_MULTI_REQUEST 0x2

#define MAX_NET_SIZE (1024*1024*1024L) // Rather than send INT_MAX which is 2G-1, send a power of two.
#define MAX_COLLNET_SIZE (512*1024*1024L) //Set for initial collent plugins when size was not dynamically queried

#define MCCL_PTR_HOST 0x1
#define MCCL_PTR_MUSA 0x2
#define MCCL_PTR_DMABUF 0x4

#define MCCL_NET_MR_FLAG_FORCE_SO (1 << 0)
#define MCCL_NET_SIGNAL_OP_INC 0x1
#define MCCL_NET_SIGNAL_OP_ADD 0x2

// Maximum number of requests per comm object
#define MCCL_NET_MAX_REQUESTS 32

// Max number of mcclNet objects which can live in the same process
#ifndef MCCL_NET_MAX_PLUGINS
#define MCCL_NET_MAX_PLUGINS 16
#endif

#define MCCL_NET_MAX_DEVS_PER_NIC 4

#include "net/net_v11.h"
#include "gin/gin_v12.h"
#include "net/net_v10.h"
#include "net/net_v9.h"
#include "net/net_v8.h"
#include "net/net_v7.h"
#include "net/net_v6.h"

typedef mcclNet_v11_t mcclNet_t;
typedef mcclCollNet_v11_t mcclCollNet_t;
typedef mcclGin_v12_t mcclGin_t;
typedef mcclNetSGE_v11_t mcclNetSGE_t;
typedef mcclNetProperties_v11_t mcclNetProperties_t;
typedef mcclNetAttr_v11_t mcclNetAttr_t;
typedef mcclNetVDeviceProps_v11_t mcclNetVDeviceProps_t;
typedef mcclNetCommConfig_v11_t mcclNetCommConfig_t;

#define MCCL_NET_PLUGIN_SYMBOL mcclNetPlugin_v11
#define MCCL_COLLNET_PLUGIN_SYMBOL mcclCollNetPlugin_v11

#endif // end include guard
