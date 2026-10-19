/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_PLUGIN_H_
#define MCCL_PLUGIN_H_

#include "mccl.h"

enum mcclPluginType {
  mcclPluginTypeNet,
  mcclPluginTypeTuner,
  mcclPluginTypeProfiler,
  mcclPluginTypeEnv,
  mcclPluginTypeRma,
};

void* mcclOpenNetPluginLib(const char* name);
void* mcclOpenTunerPluginLib(const char* name);
void* mcclOpenProfilerPluginLib(const char* name);
void* mcclOpenEnvPluginLib(const char* name);
void* mcclOpenRmaPluginLib(const char* name);
void* mcclGetNetPluginLib(enum mcclPluginType type);
mcclResult_t mcclClosePluginLib(void* handle, enum mcclPluginType type);

extern char* mcclPluginLibPaths[];

#endif
