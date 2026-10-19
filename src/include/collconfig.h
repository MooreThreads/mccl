/*************************************************************************
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 ************************************************************************/
#ifndef MCCL_COLLCONFIG_H_
#define MCCL_COLLCONFIG_H_
#include "mccl.h"
#include "mccl_common.h"

mcclResult_t mcclParseCollConfig(const mcclCollConfig_t* config, mcclCollConfig_t* out);
mcclResult_t mcclCollConfigAlgMask(const mcclCollConfig_t* config, mcclFunc_t func, uint64_t* mask);
bool mcclCollConfigIsolate(const mcclCollConfig_t* config);
int mcclCollConfigResolve(int64_t env, int perCall, int comm, int lo, int hi);
int mcclCollConfigCTAPolicy(int perCall, int comm, bool envOverride);
#endif
