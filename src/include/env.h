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

#ifndef MCCL_INT_ENV_H_
#define MCCL_INT_ENV_H_

#include "mccl_env.h"

// Initialize Env Plugin
mcclResult_t mcclEnvPluginInit(void);
// Finalize Env Plugin
void mcclEnvPluginFinalize(void);
// Env plugin get function for MCCL params, called in mcclGetEnv()
const char* mcclEnvPluginGetEnv(const char* name);

bool mcclEnvPluginInitialized(void);

mcclResult_t mcclInitEnv(void);

#endif
