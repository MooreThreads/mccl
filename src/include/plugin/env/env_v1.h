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

#ifndef ENV_V1_H_
#define ENV_V1_H_

#include "mccl.h"

typedef struct {
  const char* name;
  // Initialize the environment plugin
  // Input
  //  - mcclMajor: MCCL major version number
  //  - mcclMinor: MCCL minor version number
  //  - mcclPatch: MCCL patch version number
  //  - suffix: MCCL version suffix string
  mcclResult_t (*init)(uint8_t mcclMajor, uint8_t mcclMinor, uint8_t mcclPatch, const char* suffix);
  // Finalize the environment plugin
  mcclResult_t (*finalize)(void);
  // Get environment variable value
  // Input
  //  - name: environment variable name
  // Output
  //  - returns: pointer to environment variable value string, or NULL if not found. The plugin is responsible for keeping the
  //             returned value (address) valid until it is no longer needed by MCCL. This happens when MCCL calls ``finalize``
  //             or ``getEnv`` again on the same variable name. In any other case, modifying the variable (e.g., through
  //             ``setenv``) is considered undefined behavior since MCCL might access the returned address after the plugin has
  //             reset the variable.
  const char* (*getEnv)(const char* name);
} mcclEnv_v1_t;

#endif
