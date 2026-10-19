/*************************************************************************
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 ************************************************************************/

#include "core.h"
#include "config_compat.h"

MCCL_API(mcclResult_t, mcclSetEncryption, const mcclEncryptionConfig_t* config);
mcclResult_t mcclSetEncryption(const mcclEncryptionConfig_t* config) {
  mcclEncryptionConfig_t internal = MCCL_ENCRYPTION_CONFIG_INITIALIZER;
  if (config != nullptr) {
    size_t size;
    memcpy(&size, config, sizeof(size));
    if (size < offsetof(mcclEncryptionConfig_t, mode)) return mcclInvalidArgument;
    mcclConfigReadField(config, size, offsetof(mcclEncryptionConfig_t, magic), &internal.magic);
    mcclConfigReadField(config, size, offsetof(mcclEncryptionConfig_t, version), &internal.version);
    if (internal.magic != MCCL_API_MAGIC || internal.version < MCCL_VERSION(2, 32, 0))
      return mcclInvalidArgument;
    mcclConfigReadField(config, size, offsetof(mcclEncryptionConfig_t, mode), &internal.mode);
    mcclConfigReadField(config, size, offsetof(mcclEncryptionConfig_t, psk), &internal.psk);
  }
  switch (internal.mode) {
  case MCCL_ENCRYPTION_MODE_NONE:
    return mcclSuccess;
  case MCCL_ENCRYPTION_MODE_PSK:
    if (internal.psk == nullptr || strlen(internal.psk) < 32) return mcclInvalidArgument;
    WARN("mcclSetEncryption: PSK socket encryption is not yet supported");
    return mcclInvalidUsage;
  default:
    return mcclInvalidArgument;
  }
}
