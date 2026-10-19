/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "musa.h"
#include "musa_context_compat.h"
#include <cstdio>
#include <cstdlib>

static void check(MUresult r, const char* what) {
  if (r != MUSA_SUCCESS) {
    std::fprintf(stderr, "%s failed: %d\n", what, (int)r);
    std::exit(1);
  }
}

int main() {
  check(muInit(0), "muInit");
  MUdevice dev = 0;
  check(muDeviceGet(&dev, 0), "muDeviceGet");
  MUcontext ctx = nullptr;
  check(mcclCtxCreate(&ctx, 0, dev), "mcclCtxCreate");
  check(muCtxSetCurrent(ctx), "muCtxSetCurrent");
  MUmemAllocationProp prop = {};
  prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  size_t segment = 0;
  check(muMemGetAllocationGranularity(&segment, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "muMemGetAllocationGranularity");
  MUmemGenericAllocationHandle leftHandle = 0, rightHandle = 0;
  check(muMemCreate(&leftHandle, segment, &prop, 0), "muMemCreate(left)");
  check(muMemCreate(&rightHandle, segment, &prop, 0), "muMemCreate(right)");
  MUdeviceptr base = 0;
  const size_t reserve = 3 * segment;
  check(muMemAddressReserve(&base, reserve, 0, 0, 0), "muMemAddressReserve");
  check(muMemMap(base, segment, 0, leftHandle, 0), "muMemMap(left)");
  check(muMemMap(base + 2 * segment, segment, 0, rightHandle, 0), "muMemMap(right)");
  MUmemAccessDesc access = {};
  access.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = dev;
  access.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  check(muMemSetAccess(base, segment, &access, 1), "muMemSetAccess(left)");
  check(muMemSetAccess(base + 2 * segment, segment, &access, 1), "muMemSetAccess(right)");

  MUdeviceptr leftBase = 0, rightBase = 0;
  size_t leftSize = 0, rightSize = 0;
  MUresult left = muMemGetAddressRange(&leftBase, &leftSize, base);
  MUresult right = muMemGetAddressRange(&rightBase, &rightSize, base + reserve - 1);
  std::printf("reserve=[%p,%p) segment=%zu hole=[%p,%p)\n",
              (void*)base, (void*)(base + reserve), segment,
              (void*)(base + segment), (void*)(base + 2 * segment));
  std::printf("left result=%d range=[%p,%p); right result=%d range=[%p,%p)\n",
              (int)left, (void*)leftBase, (void*)(leftBase + leftSize),
              (int)right, (void*)rightBase, (void*)(rightBase + rightSize));
  bool ok = true;
  for (int i = 0; i < 3; i++) {
    MUdeviceptr probe = base + (size_t)i * segment;
    MUmemGenericAllocationHandle probeHandle = 0;
    MUresult probeResult = muMemRetainAllocationHandle(&probeHandle, (void*)probe);
    if (probeResult == MUSA_SUCCESS) {
      MUmemAllocationProp probeProp = {};
      MUresult propResult = muMemGetAllocationPropertiesFromHandle(&probeProp, probeHandle);
      std::printf("granule %d [%p,%p): retain=%d properties=%d type=%d location=%d\n",
                  i, (void*)probe, (void*)(probe + segment), (int)probeResult,
                  (int)propResult, (int)probeProp.type, (int)probeProp.location.type);
      if (propResult != MUSA_SUCCESS || probeProp.location.type != MU_MEM_LOCATION_TYPE_DEVICE)
        ok = false;
      muMemRelease(probeHandle);
    } else {
      std::printf("granule %d [%p,%p): retain=%d (not a MUSA allocation)\n",
                  i, (void*)probe, (void*)(probe + segment), (int)probeResult);
      if (i != 1) ok = false;
    }
  }
  check(muMemUnmap(base, segment), "muMemUnmap(left)");
  check(muMemUnmap(base + 2 * segment, segment), "muMemUnmap(right)");
  check(muMemAddressFree(base, reserve), "muMemAddressFree");
  check(muMemRelease(leftHandle), "muMemRelease(left)");
  check(muMemRelease(rightHandle), "muMemRelease(right)");
  check(muCtxDestroy(ctx), "muCtxDestroy");
  return ok ? 0 : 2;
}
