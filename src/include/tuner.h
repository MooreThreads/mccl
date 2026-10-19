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

#ifndef MCCL_INT_TUNER_H_
#define MCCL_INT_TUNER_H_

#include "mccl_tuner.h"
#include "comm.h"

// Tuning plugin to override MCCL's default algorithm/protocol tuning.

// Attempts to load MCCL tuner from environmental variable.
// Returns mcclSuccess if the correct tuner symbol has been found and
// successully loaded.  Otherwise returns an error and also logs the error.
mcclResult_t mcclTunerPluginLoad(struct mcclComm* comm);

// Cleans up MCCL tuner plugin.
mcclResult_t mcclTunerPluginUnload(struct mcclComm* comm);
#endif
