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

#ifndef _MCCL_DEVICE_GIN_GDAKI_DEVICE_HOST_COMMON_H_
#define _MCCL_DEVICE_GIN_GDAKI_DEVICE_HOST_COMMON_H_

#include <linux/types.h>

#define MCCL_GIN_GDAKI_VERSION 200

template <typename T>
struct mcclGinGdakiGlobalGPUBufferTable {
  T *buffer;
  __be32 *rkeys;
  __be32 lkey;
  unsigned int offset;
};

struct mcclGinGdakiGPUContext {
  struct doca_gpu_dev_verbs_qp *gdqp;
  struct doca_gpu_dev_verbs_qp *companion_gdqp;
  struct mcclGinGdakiGlobalGPUBufferTable<uint64_t> counters_table;
  struct mcclGinGdakiGlobalGPUBufferTable<uint64_t> signals_table;

  // Local buffer we don't consume but is required for some operations.
  __be32 sink_buffer_lkey;
};

struct mcclGinGdakiMemHandle {
  __be32 *rkeys;
  __be32 lkey;
};

#endif /* _MCCL_DEVICE_GIN_GDAKI_DEVICE_HOST_COMMON_H_ */
