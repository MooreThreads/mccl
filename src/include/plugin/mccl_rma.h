/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_PLUGIN_RMA_H_
#define MCCL_PLUGIN_RMA_H_

#include "mccl.h"
#include "mccl_common.h"
#include "mccl_device/net_device.h"
#include <stdint.h>
#include "mccl_net.h"

// Max number of mcclNet objects which can live in the same process
#ifndef MCCL_RMA_MAX_PLUGINS
#define MCCL_RMA_MAX_PLUGINS 16
#endif

#include "rma/rma_v16.h"
#include "rma/rma_v15.h"
#include "rma/rma_v14.h"
#include "rma/rma_v13.h"

typedef mcclRma_v16_t mcclRma_t;
typedef mcclRmaConfig_v16_t mcclRmaConfig_t;
typedef mcclRmaProperties_v16_t mcclRmaProperties_t;

#endif // end include guard
