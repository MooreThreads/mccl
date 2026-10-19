/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0 */
#include <mpi.h>
#include <mccl_device.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int rank, nranks;
#define CHECK(x) do { auto r_ = (x); if (int(r_) != 0) { \
  fprintf(stderr, "rank %d line %d: %s returned %d\n", rank, __LINE__, #x, int(r_)); \
  MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "rank %d line %d: %s\n", rank, __LINE__, #x); \
  MPI_Abort(MPI_COMM_WORLD, 2); } } while (0)

constexpr size_t Bytes = 65536;
constexpr size_t VAOffset = 61440;
constexpr uint64_t Timeout = 10000000;

struct CustomCoop {
  int width;
  __device__ int thread_rank() const { return threadIdx.x % width; }
  __device__ int size() const { return width; }
  __device__ void sync() { __syncwarp(0xffu << ((threadIdx.x % 32) & ~7)); }
};
__device__ void checkCoop(mcclCoopAny any, int expectedRank, int expectedSize, int* result) {
  if (any.thread_rank() != expectedRank || any.size() != expectedSize || any.num_threads() != expectedSize)
    atomicAdd(result, 1);
  any.sync();
}
__global__ void coopKernel(int* result) {
  checkCoop(mcclCoopThread{}, 0, 1, result);
  checkCoop(mcclCoopWarp{}, threadIdx.x % 32, 32, result);
  uint32_t mask = 0xffffu << ((threadIdx.x % 32) & ~15);
  checkCoop(mcclCoopLanes{mask}, threadIdx.x % 16, 16, result);
  checkCoop(mcclCoopWarpSpan{0, 2, 1}, threadIdx.x, 64, result);
  checkCoop(mcclCoopCta{}, threadIdx.x, 64, result);
  checkCoop(CustomCoop{8}, threadIdx.x % 8, 8, result);
}

__global__ void lsaKernel(mcclDevComm dc, mcclWindow_t win, mcclLLA2AHandle ll, int* result) {
  mcclCoopCta coop;
  auto team = mcclTeamLsa(dc);
  auto* local = static_cast<int*>(mcclGetLocalPointer(win, 0));
  if (threadIdx.x == 0) local[0] = 100 + dc.rank;
  mcclLsaBarrierSession<mcclCoopCta> bar(coop, dc, mcclTeamTagLsa{}, 0);
  for (int iteration = 0; iteration < 32; ++iteration) {
    auto r = bar.sync(coop, musa::memory_order_acq_rel, Timeout);
    if (r != mcclSuccess) { atomicAdd(result, 1); printf("LSA rank=%d thread=%d iteration=%d result=%d\n",dc.rank,int(threadIdx.x),iteration,int(r)); }
    for (int p = threadIdx.x; p < team.nRanks; p += blockDim.x) {
      auto* remote = static_cast<int*>(mcclGetLsaPointer(win, 0, p));
      if (remote[0] != 100 + dc.rank - team.rank + p) { atomicAdd(result, 1); printf("LSA data rank=%d peer=%d got=%d\n",dc.rank,p,remote[0]); }
    }
  }
  mcclLLA2ASession<mcclCoopCta> a2a(coop, dc, team, ll, 0, team.nRanks);
  for (int iteration = 0; iteration < 8; ++iteration) {
    for (int p = threadIdx.x; p < team.nRanks; p += blockDim.x)
      a2a.send(p, team.rank, uint64_t(1000 * iteration + team.rank));
    for (int p = threadIdx.x; p < team.nRanks; p += blockDim.x) {
      uint64_t got = a2a.recv<uint64_t>(p);
      if (got != uint64_t(1000 * iteration + p)) { atomicAdd(result, 1); printf("LLA2A rank=%d peer=%d iter=%d got=%llu\n",dc.rank,p,iteration,(unsigned long long)got); }
    }
    a2a.endEpoch(coop);
  }
}

__global__ void lsaTimeoutKernel(mcclDevComm dc, int* result) {
  mcclCoopThread coop;
  mcclLsaBarrierSession<mcclCoopThread> bar(coop, dc, mcclTeamTagLsa{}, 1);
  *result = bar.sync(coop, musa::memory_order_acq_rel, Timeout);
}

__global__ void abortKernel(mcclDevComm dc, mcclLLA2AHandle ll, int kind, int* result) {
  mcclCoopThread coop;
  if (kind == 0) {
    mcclLsaBarrierSession<mcclCoopThread> bar(coop, dc, mcclTeamTagLsa{}, 2);
    bar.sync(coop, musa::memory_order_acq_rel);
  } else if (kind == 1) {
    mcclLLA2ASession<mcclCoopThread> a2a(coop, dc, mcclTeamLsa(dc), ll, 0, dc.lsaSize);
    (void)a2a.recv<uint64_t>(0);
  } else {
    mcclGin gin(dc, 0);
    gin.waitSignal(coop, 7, 999);
  }
  *result = 12345;
}

__global__ void ginKernel(mcclDevComm dc, mcclWindow_t src, mcclWindow_t dst, int* result) {
  mcclCoopCta coop;
  mcclGin gin(dc, 0);
  mcclTeam world = dc.ginConnectionStride > 1 ? mcclTeamRail(dc) : mcclTeamWorld(dc);
  int next = (world.rank + 1) % world.nRanks;
  mcclGin_C cgin(dc, MCCL_GIN_BACKEND_MASK_ALL, 0, MCCL_GIN_RESOURCE_SHARING_GPU);
  mcclCoopAny any(coop);
  mcclGinBarrier(coop, gin, world, dc.worldGinBarrier, 0, musa::memory_order_acq_rel, mcclGinFenceLevel::None);

  gin.put(world, next, dst, 0, src, 0, 4096, mcclGin_SignalInc{0}, mcclGin_CounterInc{0}, coop);
  gin.waitCounter(coop, 0, 1);
  gin.waitSignal(coop, 0, 1);
  mcclGinPut_v3(&cgin, world, next, dst, 4096, src, 0, 4096,
    MCCL_GIN_SIGNAL_TYPE_INDEXED, nullptr, 0, 1, true, mcclGinSignalInc, 1,
    true, 1, any, false, nullptr, musa::thread_scope_thread, musa::thread_scope_device,
    mcclGinOptFlagsMaySkipCreditCheck, mcclGinSegmentTypeDevice);
  mcclGinWaitCounter(&cgin, any, 1, 1, 56, musa::memory_order_acquire);
  mcclGinWaitSignal(&cgin, any, 1, 1, 64, musa::memory_order_acquire);

  // Different source/destination windows make reversed get semantics observable.
  gin.get(world, next, src, 0, dst, 8192, 4096, coop);
  mcclGinGet_v2(&cgin, world, next, src, 0, dst, 12288, 4096, any, false, nullptr,
    mcclGinOptFlagsDefault, mcclGinSegmentTypeDevice);
  mcclGinRequest_t request;
  gin.flushAsync(world, next, &request, coop);
  auto status = gin.wait(request, coop, mcclGin_None{}, musa::memory_order_acquire, Timeout);
  if (threadIdx.x == 0 && status != mcclSuccess) atomicAdd(result, 1);

  mcclGinPutValue_v3(&cgin, world, next, dst, 16384, uint64_t(300 + dc.rank), 8,
    MCCL_GIN_SIGNAL_TYPE_VA, dst, VAOffset, 0, true, mcclGinSignalInc, 1,
    any, false, nullptr, musa::thread_scope_thread, musa::thread_scope_device, 0);
  mcclGinWaitSignalVA(&cgin, any, dst, VAOffset, 1, 64, musa::memory_order_acquire);
  mcclGinSignal_v2(&cgin, world, next, true, 2, mcclGinSignalInc, 1, any, false, nullptr,
    musa::thread_scope_thread, musa::thread_scope_device, mcclGinOptFlagsAggregateRequests);
  mcclGinWaitSignal(&cgin, any, 2, 1, 64, musa::memory_order_acquire);

  for (int context = 0; context < dc.ginContextCount; ++context) {
    mcclGin other(dc, context, MCCL_GIN_RESOURCE_SHARING_CTA);
    other.put(world, next, dst, 20480 + 1024 * context, src, 0, 1024,
      mcclGin_None{}, mcclGin_None{}, coop);
  }
  mcclGinBarrier(coop, mcclGinAllContexts(dc), world, dc.worldGinBarrier, 1);
  mcclBarrier(coop, mcclTeamTagWorld{}, gin, 2);
  mcclBarrier(coop, mcclTeamTagRail{}, gin, 3);

  if (threadIdx.x == 0) {
    int prev = mcclTeamRankToWorld(dc, world, (world.rank + world.nRanks - 1) % world.nRanks);
    int nextWorld = mcclTeamRankToWorld(dc, world, next);
    auto* data = static_cast<unsigned char*>(mcclGetLocalPointer(dst, 0));
    for (int i = 0; i < 8192; ++i) if (data[i] != 10 + prev) atomicAdd(result, 1);
    for (int i = 8192; i < 16384; ++i) if (data[i] != 10 + nextWorld) atomicAdd(result, 1);
    if (*reinterpret_cast<uint64_t*>(data + 16384) != uint64_t(300 + prev)) atomicAdd(result, 1);
    for (int i = 20480; i < 20480 + 1024 * dc.ginContextCount; ++i)
      if (data[i] != 10 + prev) atomicAdd(result, 1);
    mcclCoopThread one;
    if (gin.waitCounter(one, 0, 999, 56, musa::memory_order_acquire, Timeout) != mcclTimeout) atomicAdd(result, 1);
    if (mcclGinWaitSignalTimeout(&cgin, mcclCoopAny(one), 0, 999, 64, musa::memory_order_acquire, Timeout) != mcclTimeout) atomicAdd(result, 1);
    if (mcclGinWaitSignalTimeoutVA(&cgin, mcclCoopAny(one), dst, VAOffset, 999, 64, musa::memory_order_acquire, Timeout) != mcclTimeout) atomicAdd(result, 1);
    mcclGinIncreaseSignalShadow(&cgin, 0, 1);
    if (*mcclGinGetSignalShadowPtr(&cgin, 0) != 1) atomicAdd(result, 1);
    mcclGinWaitSignalMeetShadow(&cgin, mcclCoopAny(one), 0, 64, musa::memory_order_acquire);
    mcclGinResetSignal(&cgin, 0);
    mcclGinResetCounter(&cgin, 0);
    mcclGinResetSignalVA(&cgin, dst, VAOffset);
    if (gin.readSignal(0) || gin.readCounter(0) || gin.readSignal(dst, VAOffset)) atomicAdd(result, 1);
  }
}

__global__ void ginTimeoutKernel(mcclDevComm dc, int* result) {
  mcclGin gin(dc, 0);
  mcclCoopCta coop;
  auto team = dc.ginConnectionStride > 1 ? mcclTeamRail(dc) : mcclTeamWorld(dc);
  mcclGinBarrierSession<mcclCoopCta> bar(coop, gin, team, dc.worldGinBarrier, 4);
  auto r = bar.sync(coop, musa::memory_order_acq_rel,
                   mcclGinFenceLevel::Put | mcclGinFenceLevel::Get, Timeout);
  if (threadIdx.x == 0) *result = r;
}

static void pass(const char* name) { MPI_Barrier(MPI_COMM_WORLD); if (!rank) printf("PASS %s\n", name); }
static int resultValue(int* p) { int result; CHECK(musaMemcpy(&result,p,sizeof(result),musaMemcpyDeviceToHost)); return result; }

int main(int argc, char** argv) {
  MPI_Init(&argc,&argv);
  MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&nranks);
  const bool ginTest = argc > 1 && strncmp(argv[1],"gin",3) == 0;
  const bool railTest = argc > 1 && strcmp(argv[1],"gin-rail") == 0;
  MPI_Comm local; MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local);
  int localRank; MPI_Comm_rank(local,&localRank);
  CHECK(musaSetDevice(localRank));
  mcclUniqueId id; if (!rank) CHECK(mcclGetUniqueId(&id));
  MPI_Bcast(&id,sizeof(id),MPI_BYTE,0,MPI_COMM_WORLD);
  mcclComm_t comm; CHECK(mcclCommInitRank(&comm,nranks,id,rank));
  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  CHECK(mcclCommQueryProperties(comm,&props));
  REQUIRE(props.deviceApiSupport && props.rank == rank && props.nRanks == nranks);
  REQUIRE(props.devCommRuntimeVersionSize == sizeof(mcclDevComm));
  REQUIRE(!props.cftSupport && !props.cftMulticastSupport && !props.cftCountedSupport);
  printf("rank=%d device=%d lsaTeams=%d ginType=%d stride=%d runtimeSize=%zu\n",rank,localRank,props.nLsaTeams,int(props.ginType),props.ginMinStride,props.devCommRuntimeVersionSize);
  if (ginTest) REQUIRE(props.ginType != MCCL_GIN_TYPE_NONE && props.ginSupport[props.ginType]);
  pass("capability query / runtime allocation size");

  mcclDevCommRequirements req = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  mcclDevComm reject{};
  auto invalid = req; invalid.version = MCCL_VERSION_CODE + 100;
  REQUIRE(mcclDevCommCreate(comm,&invalid,&reject) == mcclInvalidUsage);
  invalid = req; invalid.cftCaps = MCCL_CFT;
  REQUIRE(mcclDevCommCreate(comm,&invalid,&reject) == mcclInvalidUsage);
  pass("future header / unavailable CFT rejected");

  void *src, *dst; mcclWindow_t srcWin, dstWin;
  CHECK(mcclMemAlloc(&src,Bytes)); CHECK(mcclMemAlloc(&dst,Bytes));
  CHECK(musaMemset(src,10 + rank,Bytes)); CHECK(musaMemset(dst,0,Bytes));
  CHECK(mcclCommWindowRegister(comm,src,Bytes,&srcWin,0));
  CHECK(mcclCommWindowRegister(comm,dst,Bytes,&dstWin,0));
  mcclLLA2AHandle ll; mcclDevResourceRequirements llReq;
  CHECK(mcclLLA2ACreateRequirement(1,mcclLLA2ACalcSlots(nranks,sizeof(uint64_t)),&ll,&llReq));
  req.resourceRequirementsList = &llReq;
  req.lsaBarrierCount = 4;
  if (ginTest) {
    req.ginConnectionType = railTest ? MCCL_GIN_CONNECTION_RAIL : MCCL_GIN_CONNECTION_FULL;
    req.ginContextCount = 4; req.ginSignalCount = 8; req.ginCounterCount = 2;
    req.barrierCount = req.worldGinBarrierCount = 5;
  }
  // The same runtime layout is used for AOT and for code compiled after this query.
  req.useRuntimeVersion = true;
  std::vector<unsigned char> storage(props.devCommRuntimeVersionSize + 64,0xA5);
  auto* dc = reinterpret_cast<mcclDevComm*>(storage.data());
  CHECK(mcclDevCommCreate(comm,&req,dc));
  for (size_t i=props.devCommRuntimeVersionSize;i<storage.size();++i) REQUIRE(storage[i]==0xA5);
  REQUIRE(dc->version == MCCL_VERSION_CODE && dc->rank == rank);
  int* result; CHECK(musaMalloc(&result,sizeof(int))); CHECK(musaMemset(result,0,sizeof(int)));
  coopKernel<<<8,64>>>(result);
  CHECK(musaGetLastError()); CHECK(musaDeviceSynchronize()); REQUIRE(resultValue(result)==0);
  pass("CoopAny Thread/Warp/Lanes/WarpSpan/CTA/custom across 8 CTAs");
  if (ginTest) ginKernel<<<1,64>>>(*dc,srcWin,dstWin,result);
  else lsaKernel<<<1,64>>>(*dc,dstWin,ll,result);
  CHECK(musaGetLastError()); CHECK(musaDeviceSynchronize());
  printf("rank=%d validation errors=%d\n",rank,resultValue(result)); REQUIRE(resultValue(result)==0);
  pass(ginTest ? "C++/C v2/v3 put/get/value/signal/counter, all-context and hybrid fences" : "LSA visibility (32 epochs) / LLA2A (8 epochs)");
  pass("runtime-version create / output canary");

  if (ginTest) {
    // Both DevComms stay live: the second allocation must apply nonzero pool
    // offsets exactly once without sharing the first object's signal shadows.
    auto secondReq = req;
    secondReq.resourceRequirementsList = nullptr;
    mcclDevComm second{};
    CHECK(mcclDevCommCreate(comm,&secondReq,&second));
    REQUIRE(second.ginSignalBase > dc->ginSignalBase);
    REQUIRE(second.ginCounterBase > dc->ginCounterBase);
    CHECK(musaMemset(dst,0,Bytes)); CHECK(musaMemset(result,0,sizeof(int)));
    ginKernel<<<1,64>>>(second,srcWin,dstWin,result);
    CHECK(musaGetLastError()); CHECK(musaDeviceSynchronize()); REQUIRE(resultValue(result)==0);
    auto secondCopy = second;
    CHECK(mcclDevCommDestroy(comm,&secondCopy));
    pass("concurrent DevComms / nonzero signal+counter offsets / copied-object destroy");
  }

  if (rank == 0) {
    CHECK(musaMemset(result,0,sizeof(int)));
    if (ginTest) ginTimeoutKernel<<<1,64>>>(*dc,result);
    else if (dc->lsaSize > 1) lsaTimeoutKernel<<<1,1>>>(*dc,result);
    else REQUIRE(false);
    CHECK(musaGetLastError()); CHECK(musaDeviceSynchronize()); REQUIRE(resultValue(result)==mcclTimeout);
  }
  pass(ginTest ? "GIN missing-peer timeout" : "LSA missing-peer timeout");

  uint32_t* abortFlag; CHECK(musaMalloc(&abortFlag,sizeof(uint32_t)));
  CHECK(musaMemset(abortFlag,1,sizeof(uint32_t)));
  auto aborted = *dc; aborted.abortFlag = abortFlag;
  if (rank == 0) {
    for (int kind=0;kind<(ginTest?3:2);++kind) {
      CHECK(musaMemset(result,0,sizeof(int)));
      abortKernel<<<1,1>>>(aborted,ll,kind,result);
      CHECK(musaGetLastError()); CHECK(musaDeviceSynchronize()); REQUIRE(resultValue(result)==12345);
    }
  }
  pass("abort releases missing-peer waits");
  CHECK(musaFree(abortFlag)); CHECK(musaFree(result));
  CHECK(mcclDevCommDestroy(comm,dc));

  // A separate AOT object exercises the default create path and lifecycle reuse.
  mcclDevCommRequirements aotReq = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  struct { mcclDevComm dc; uint64_t canary; } aot{};
  aot.canary = 0x123456789abcdef0ULL;
  CHECK(mcclDevCommCreate(comm,&aotReq,&aot.dc));
  REQUIRE(aot.canary == 0x123456789abcdef0ULL);
  CHECK(mcclDevCommDestroy(comm,&aot.dc));
  pass("AOT create/destroy after runtime-version communicator");
  if (ginTest) {
    auto counters = aotReq;
    counters.ginConnectionType = req.ginConnectionType;
    counters.ginCounterCount = 1;
    uint32_t firstBase = 0;
    for (int iteration = 0; iteration < 4; ++iteration) {
      mcclDevComm counterComm{};
      CHECK(mcclDevCommCreate(comm,&counters,&counterComm));
      REQUIRE(counterComm.resourceWindow != nullptr);
      if (!iteration) firstBase = counterComm.ginCounterBase;
      REQUIRE(counterComm.ginCounterBase == firstBase);
      auto copy = counterComm;
      CHECK(mcclDevCommDestroy(comm,&copy));
    }
    pass("counter-only copied-object destruction / pool reuse");
  }
  CHECK(mcclCommWindowDeregister(comm,srcWin)); CHECK(mcclCommWindowDeregister(comm,dstWin));
  CHECK(mcclMemFree(src)); CHECK(mcclMemFree(dst));
  CHECK(mcclCommDestroy(comm)); MPI_Comm_free(&local); MPI_Finalize();
  return 0;
}
