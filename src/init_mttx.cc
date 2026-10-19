/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "mccl.h"
#include "mttx.h"
#include "param.h"

static constexpr const mttxPayloadEnum_t NvtxEnumRedSchema[] = {
  {"Sum", mcclSum, 0},
  {"Product", mcclProd, 0},
  {"Max", mcclMax, 0},
  {"Min", mcclMin, 0},
  {"Avg", mcclAvg, 0}
};

MCCL_PARAM(NvtxDisable, "MTTX_DISABLE", 0);

// Must be called before the first call to any reduction operation.
void initNvtxRegisteredEnums() {
  // Register schemas and strings
  if (mcclParamNvtxDisable()) {
    return;
  }

  constexpr const mttxPayloadEnumAttr_t eAttr {
    .fieldMask = MTTX_PAYLOAD_ENUM_ATTR_ENTRIES | MTTX_PAYLOAD_ENUM_ATTR_NUM_ENTRIES |
      MTTX_PAYLOAD_ENUM_ATTR_SIZE | MTTX_PAYLOAD_ENUM_ATTR_SCHEMA_ID,
    .name = NULL,
    .entries = NvtxEnumRedSchema,
    .numEntries = std::extent<decltype(NvtxEnumRedSchema)>::value,
    .sizeOfEnum = sizeof(mcclRedOp_t),
    .schemaId = MTTX_PAYLOAD_ENTRY_MCCL_REDOP,
    .extension = nullptr
  };

  mttxPayloadEnumRegister(mttx3::domain::get<mccl_domain>(), &eAttr);
}
