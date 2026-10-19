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

#ifndef NET_H_
#define NET_H_

#include <stdint.h>
#include <stdlib.h>

#include "err.h"
#include "net_device.h"
#include "common.h"

#define MCCL_NET_HANDLE_MAXSIZE 128
#define MCCL_MAX_NET_SIZE_BYTES (1*1024*1024*1024*1024L) //1TB
#define MCCL_NET_OPTIONAL_RECV_COMPLETION 0x1

#define MCCL_PTR_HOST 0x1
#define MCCL_PTR_MUSA 0x2
#define MCCL_PTR_DMABUF 0x4

// Maximum number of requests per comm object
#define MCCL_NET_MAX_REQUESTS 32
#define MCCL_NET_MAX_DEVS_PER_NIC 4

#include "net_v11.h"
#include "net_v10.h"
#include "net_v9.h"
#include "net_v8.h"
#include "net_v7.h"
#include "net_v6.h"
#include "net_v5.h"
#include "net_v4.h"
#include "net_v3.h"
#include "net_v2.h"

typedef mcclNet_v11_t mcclNet_t;
typedef mcclNetProperties_v11_t mcclNetProperties_t;
typedef mcclNetVDeviceProps_v11_t mcclNetVDeviceProps_t;
typedef mcclNetCommConfig_v11_t mcclNetCommConfig_t;

#endif // end include guard
