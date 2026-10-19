/* Declaration-only consumer: all GIN and barrier implementations come from bitcode.
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0 */
#include <mccl_device_wrapper.h>
#include <cstdio>
extern "C" __global__ void irGin(mcclDevComm const* dc, mcclWindow_t win, int* result) {
  alignas(mcclCoopAny) unsigned char coopSpace[sizeof(mcclCoopAny)];
  auto& coop = *reinterpret_cast<mcclCoopAny*>(coopSpace);
  mcclCoopAnyInitCta(&coop);
  alignas(mcclGin_C) unsigned char netSpace[sizeof(mcclGin_C)];
  auto* net = reinterpret_cast<mcclGin_C*>(netSpace);
  mcclGin_C_init(net, MCCL_GIN_BACKEND_MASK_ALL, *dc, 0);
  auto world = mcclTeamWorld(*dc);
  int next = (world.rank + 1) % world.nRanks;
  mcclGinPutValue_v2(net, world, next, win, 0, 100 + world.rank, 8, true, 0,
    mcclGinSignalInc, 1, coop, false, nullptr, musa::thread_scope_thread,
    musa::thread_scope_device, mcclGinOptFlagsDefault);
  mcclGinWaitSignal(net, coop, 0, 1, 64, musa::memory_order_acquire);
  alignas(mcclGinBarrierSession_C) unsigned char barSpace[sizeof(mcclGinBarrierSession_C)];
  auto* bar = reinterpret_cast<mcclGinBarrierSession_C*>(barSpace);
  mcclGinBarrierSessionInitAllContexts(bar, coop, *dc, world, dc->worldGinBarrier, 0);
  mcclGinBarrierSessionSync(bar, coop, musa::memory_order_acq_rel);
  mcclGinBarrierSessionDestroy(bar);
  if (mcclCoopThreadRank(&coop) == 0) {
    uint64_t value = *static_cast<uint64_t*>(mcclGetLocalPointer(win, 0));
    *result = value != 100 + (world.rank + world.nRanks - 1) % world.nRanks
      || mcclCoopSize(&coop) != 64 || mcclGinBarrierSession_C_size() != sizeof(mcclGinBarrierSession_C);
  }
  auto lsa = mcclTeamLsa(*dc);
  alignas(mcclLsaBarrierSession_C) unsigned char lsaSpace[sizeof(mcclLsaBarrierSession_C)];
  auto* lsaBar = reinterpret_cast<mcclLsaBarrierSession_C*>(lsaSpace);
  mcclLsaBarrierSessionInit(lsaBar, coop, *dc, lsa, dc->lsaBarrier, 0);
  const int count = 32;
#define CHECK_VALUE(Suffix, Family, Value, Expected) do { \
    float actual = float(Value), expected = float(Expected); \
    if (actual != expected) { \
      atomicAdd(result, 1); \
      if (i == 0) printf("IR rank %d %s/%s: got %f expected %f\n", \
        world.rank, #Suffix, #Family, actual, expected); \
    } \
  } while (0)
  // Every dtype exercises all four non-multimem ReduceCopy wrapper families.
#define CHECK_REDUCE_COPY(Suffix, Type, Index) do { \
    const size_t offset = 4096 + 2048 * (Index); \
    auto* src = static_cast<Type*>(mcclGetLocalPointer(win, offset)); \
    auto* out = static_cast<Type*>(mcclGetLocalPointer(win, offset + 512)); \
    for (int i = threadIdx.x; i < 2 * count; i += blockDim.x) src[i] = Type(lsa.rank + 1); \
    mcclLsaBarrierSessionSync(lsaBar, coop, musa::memory_order_acq_rel); \
    mcclLsaReduceSum_##Suffix(coop, win, offset, out, size_t(count), lsa); \
    for (int i = threadIdx.x; i < count; i += blockDim.x) \
      CHECK_VALUE(Suffix, LsaReduceSum, out[i], lsa.nRanks * (lsa.nRanks + 1) / 2); \
    mcclCoopSync(&coop); \
    mcclLocalReduceSumCopy_##Suffix(coop, 2, src, count, 1, out, count, count); \
    for (int i = threadIdx.x; i < count; i += blockDim.x) \
      CHECK_VALUE(Suffix, LocalReduceSumCopy, out[i], 2 * (lsa.rank + 1)); \
    mcclLsaBarrierSessionSync(lsaBar, coop, musa::memory_order_acq_rel); \
    if (lsa.rank == 0) mcclLsaCopy_##Suffix(coop, src, win, offset + 512, count, lsa); \
    mcclLsaBarrierSessionSync(lsaBar, coop, musa::memory_order_acq_rel); \
    for (int i = threadIdx.x; i < count; i += blockDim.x) \
      CHECK_VALUE(Suffix, LsaCopy, out[i], 1); \
    mcclLsaBarrierSessionSync(lsaBar, coop, musa::memory_order_acq_rel); \
    if (lsa.rank == 0) mcclLsaReduceSumCopy_##Suffix(coop, win, offset, win, offset + 512, count, lsa); \
    mcclLsaBarrierSessionSync(lsaBar, coop, musa::memory_order_acq_rel); \
    for (int i = threadIdx.x; i < count; i += blockDim.x) \
      CHECK_VALUE(Suffix, LsaReduceSumCopy, out[i], lsa.nRanks * (lsa.nRanks + 1) / 2); \
  } while (0)
  CHECK_REDUCE_COPY(I8, int8_t, 0);
  CHECK_REDUCE_COPY(U8, uint8_t, 1);
  CHECK_REDUCE_COPY(I32, int32_t, 2);
  CHECK_REDUCE_COPY(U32, uint32_t, 3);
  CHECK_REDUCE_COPY(I64, int64_t, 4);
  CHECK_REDUCE_COPY(U64, uint64_t, 5);
  CHECK_REDUCE_COPY(F16, half, 6);
  CHECK_REDUCE_COPY(F32, float, 7);
  CHECK_REDUCE_COPY(F64, double, 8);
  CHECK_REDUCE_COPY(BF16, __mt_bfloat16, 9);
  CHECK_REDUCE_COPY(F8E4M3, __mt_fp8_e4m3, 10);
  CHECK_REDUCE_COPY(F8E5M2, __mt_fp8_e5m2, 11);
#undef CHECK_REDUCE_COPY
#undef CHECK_VALUE
  mcclLsaBarrierSessionDestroy(lsaBar);
}
