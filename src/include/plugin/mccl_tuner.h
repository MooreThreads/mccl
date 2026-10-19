/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_TUNER_H_
#define MCCL_TUNER_H_

#include "mccl.h"
#include "mccl_common.h"

#include "tuner/tuner_v5.h"
#include "tuner/tuner_v4.h"
#include "tuner/tuner_v3.h"
#include "tuner/tuner_v2.h"

typedef mcclTuner_v5_t mcclTuner_t;
typedef mcclTunerConstants_v5_t mcclTunerConstants_t;
typedef mcclMtlDomainInfo_v5_t mcclMtlDomainInfo_t;

#define MCCL_TUNER_PLUGIN_SYMBOL "mcclTunerPlugin_v5"

#define MCCL_ALGO_UNDEF -1
#define MCCL_ALGO_TREE 0
#define MCCL_ALGO_RING 1
#define MCCL_ALGO_COLLNET_DIRECT 2
#define MCCL_ALGO_COLLNET_CHAIN 3
#define MCCL_ALGO_MTLS 4
#define MCCL_ALGO_MTLS_TREE 5
#define MCCL_ALGO_PAT 6
#define MCCL_NUM_ALGORITHMS MCCL_NUM_ALGORITHMS_V5 // Tree/Ring/CollNet*/PAT

#define MCCL_PROTO_UNDEF -1
#define MCCL_PROTO_LL 0
#define MCCL_PROTO_LL128 1
#define MCCL_PROTO_SIMPLE 2
#define MCCL_NUM_PROTOCOLS MCCL_NUM_PROTOCOLS_V5 // Simple/LL/LL128

#define MCCL_ALGO_PROTO_IGNORE -1.0

#define MCCL_HW_MTLINK 0
#define MCCL_HW_PCI 1
#define MCCL_HW_NET 2
#define MCCL_NUM_HW_LINKS MCCL_NUM_HW_LINKS_V5

#define MCCL_VOLTA_COMPCAP_IDX 0
#define MCCL_AMPERE_COMPCAP_IDX 1
#define MCCL_HOPPER_COMPCAP_IDX 2
#define MCCL_BLACKWELL_COMPCAP_IDX 3
#define MCCL_NUM_COMPCAPS MCCL_NUM_COMPCAPS_V5

#define MCCL_TUNING_SCALE_1NODE 0
#define MCCL_TUNING_SCALE_2NODES 1
#define MCCL_TUNING_SCALE_4NODES 2
#define MCCL_NUM_TUNING_SCALES MCCL_NUM_TUNING_SCALES_V5

#endif
