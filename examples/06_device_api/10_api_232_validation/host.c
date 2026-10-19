/* Public host header must be usable by C callers.
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0 */
#include <mccl_device/host.h>
#include <stddef.h>
_Static_assert(sizeof(mcclGinRequest_t) == 16, "request ABI");
_Static_assert(sizeof(mcclResourceWindow_vidmem_t) == 16, "resource window ABI");
_Static_assert(offsetof(mcclDevComm_t, magic) == 0, "version header ABI");
int main(void) {
  mcclDevCommRequirements_t req = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  mcclCommProperties_t props = MCCL_COMM_PROPERTIES_INITIALIZER;
  return req.size != sizeof(req) || props.size != sizeof(props) ||
         !req.ginStrongSignalsRequired || !req.ginVaSignalsRequired || req.useRuntimeVersion;
}
