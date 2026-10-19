/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * Real proxy/GDAKI GIN RDMA; no network mocks and no LSA payload accesses.
 */
#include "mccl_device.h"
#include "musa.h"
#include "musa_runtime.h"
#include "utils.h"
#include <linux/memfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define DRIVER(call) do { MUresult e = (call); if (e != MUSA_SUCCESS) { \
  fprintf(stderr, "%s failed: %d\n", #call, (int)e); exit(1); } } while (0)
#define REQUIRE(cond) do { if (!(cond)) { \
  fprintf(stderr, "FAILED: %s at line %d\n", #cond, __LINE__); exit(1); } } while (0)

static mcclComm_t failureComm = nullptr;

static void checkMusaOrAbort(musaError_t err, const char* call, const char* file, int line) {
  if (err == musaSuccess) return;
  fprintf(stderr, "Failed: Musa error %s:%d '%s'\n", file, line,
          musaGetErrorString(err));
  fprintf(stderr, "Failed MUSA operation: %s\n", call);
  if (failureComm != nullptr) {
    mcclComm_t comm = failureComm;
    failureComm = nullptr;
    mcclResult_t result = mcclCommAbort(comm);
    fprintf(stderr, "MUSA failure cleanup: mcclCommAbort=%s\n",
            mcclGetErrorString(result));
  }
  exit(EXIT_FAILURE);
}

#define MUSA_CHECK_OR_ABORT(call) \
  checkMusaOrAbort((call), #call, __FILE__, __LINE__)

struct MixedBuffer {
  MUdeviceptr base;
  size_t granule;
  MUmemGenericAllocationHandle handles[2];
  int fd;
  mcclWindow_t window;
};

static MixedBuffer allocateMixed(int device, bool deviceOnly = false) {
  MixedBuffer b = {};
  MUmemAllocationProp prop = {};
  prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  DRIVER(muMemGetAllocationGranularity(&b.granule, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM));
  DRIVER(muMemAddressReserve(&b.base, 3 * b.granule, 0, 0, 0));
  MUmemAccessDesc access = {};
  access.location = prop.location;
  access.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (deviceOnly) {
    DRIVER(muMemCreate(&b.handles[0], 3 * b.granule, &prop, 0));
    DRIVER(muMemMap(b.base, 3 * b.granule, 0, b.handles[0], 0));
    DRIVER(muMemSetAccess(b.base, 3 * b.granule, &access, 1));
    b.fd = -1;
    return b;
  }
  for (int i = 0; i < 2; ++i) {
    DRIVER(muMemCreate(&b.handles[i], b.granule, &prop, 0));
    DRIVER(muMemMap(b.base + 2 * i * b.granule, b.granule, 0, b.handles[i], 0));
    DRIVER(muMemSetAccess(b.base + 2 * i * b.granule, b.granule, &access, 1));
  }
  b.fd = (int)syscall(SYS_memfd_create, "mccl-rdma-host", MFD_CLOEXEC);
  REQUIRE(b.fd >= 0 && ftruncate(b.fd, b.granule) == 0);
  void* host = mmap((void*)(b.base + b.granule), b.granule,
                    PROT_READ | PROT_WRITE, MAP_FIXED | MAP_SHARED, b.fd, 0);
  REQUIRE(host == (void*)(b.base + b.granule));
  REQUIRE(mlock(host, b.granule) == 0);
  return b;
}

// Host overlay must never be passed to musaMemcpy or dereferenced on GPU.
static void transfer(MixedBuffer& b, unsigned char* bytes, bool upload) {
  for (int i = 0; i < 3; ++i) {
    void* ptr = (void*)(b.base + i * b.granule);
    if (i == 1 && b.fd >= 0) {
      if (upload) memcpy(ptr, bytes + i * b.granule, b.granule);
      else memcpy(bytes + i * b.granule, ptr, b.granule);
    } else if (upload) {
      MUSACHECK(musaMemcpy(ptr, bytes + i * b.granule, b.granule, musaMemcpyHostToDevice));
    } else {
      MUSACHECK(musaMemcpy(bytes + i * b.granule, ptr, b.granule, musaMemcpyDeviceToHost));
    }
  }
}

static void releaseMixed(MixedBuffer& b) {
  if (b.fd < 0) {
    DRIVER(muMemUnmap(b.base, 3 * b.granule));
    DRIVER(muMemRelease(b.handles[0]));
    DRIVER(muMemAddressFree(b.base, 3 * b.granule));
    return;
  }
  REQUIRE(munlock((void*)(b.base + b.granule), b.granule) == 0);
  REQUIRE(munmap((void*)(b.base + b.granule), b.granule) == 0);
  REQUIRE(close(b.fd) == 0);
  for (int i = 0; i < 2; ++i) {
    DRIVER(muMemUnmap(b.base + 2 * i * b.granule, b.granule));
    DRIVER(muMemRelease(b.handles[i]));
  }
  DRIVER(muMemAddressFree(b.base, 3 * b.granule));
}

__global__ void mixedRdma(mcclDevComm comm, int peer, int put,
                          mcclWindow_t dst, size_t dstOffset,
                          mcclWindow_t src, size_t srcOffset, size_t bytes,
                          int contextIndex) {
  mcclGin gin{comm, contextIndex};
  if (put)
    gin.put(mcclTeamWorld(comm), peer, dst, dstOffset, src, srcOffset, bytes, mcclGin_None{}, mcclGin_None{}, mcclCoopThread{}, mcclGin_None{}, musa::thread_scope_thread, musa::thread_scope_device, mcclGinOptFlagsDefault, mcclGin_SegmentMixed{});
  else
    gin.get(mcclTeamWorld(comm), peer, src, srcOffset, dst, dstOffset, bytes, mcclCoopThread{}, mcclGin_None{}, mcclGinOptFlagsDefault, mcclGin_SegmentMixed{});
  gin.flush(mcclCoopThread{});
}

template<typename Coop>
__global__ void contextCoopRdma(mcclDevComm comm, int peer, int contextIndex,
                                int operation, mcclWindow_t dst,
                                mcclWindow_t src, size_t bytes,
                                uint64_t* status) {
  Coop coop{};
  mcclGin gin{comm, contextIndex};
  if (operation == 0) {
    gin.get(mcclTeamWorld(comm), peer, src, 0, dst, 0, bytes, coop,
            mcclGin_None{}, mcclGinOptFlagsDefault, mcclGin_SegmentMixed{});
  } else if (operation == 1) {
    gin.put(mcclTeamWorld(comm), peer, dst, 0, src, 0, bytes,
            mcclGin_None{}, mcclGin_None{}, coop, mcclGin_None{},
            musa::thread_scope_thread, musa::thread_scope_device,
            mcclGinOptFlagsDefault, mcclGin_SegmentMixed{});
  } else {
    gin.put(mcclTeamWorld(comm), peer, dst, 0, src, 0, bytes,
            mcclGin_SignalInc{0}, mcclGin_CounterInc{0}, coop, mcclGin_None{},
            musa::thread_scope_thread,
            musa::thread_scope_device, mcclGinOptFlagsDefault,
            mcclGin_SegmentMixed{});
  }
  gin.flush(coop);
  if (operation == 2) {
    gin.waitSignal(coop, 0, 1);
    gin.waitCounter(coop, 0, 1);
    if (coop.thread_rank() == 0) {
      if (gin.readSignal(0) != 1) status[0] = 1;
      if (gin.readCounter(0) != 1) status[0] = 2;
      gin.resetSignal(0);
      gin.resetCounter(0);
      if (gin.readSignal(0) != 0) status[0] = 3;
      if (gin.readCounter(0) != 0) status[0] = 4;
    }
    coop.sync();
  }
}

static const char* contextCoopName(int coop) {
  return coop == 0 ? "thread" : coop == 1 ? "warp" : "cta";
}

static const char* contextOperationName(int operation) {
  return operation == 0 ? "get" : operation == 1 ? "put" : "put-signal-counter";
}

static void launchContextCoopRdma(int coop, mcclDevComm devComm, int peer,
                                  int contextIndex, int operation,
                                  mcclWindow_t dst, mcclWindow_t src,
                                  size_t bytes, uint64_t* status) {
  if (coop == 0)
    contextCoopRdma<mcclCoopThread><<<1, 1>>>(
        devComm, peer, contextIndex, operation, dst, src, bytes, status);
  else if (coop == 1)
    contextCoopRdma<mcclCoopWarp><<<1, 32>>>(
        devComm, peer, contextIndex, operation, dst, src, bytes, status);
  else
    contextCoopRdma<mcclCoopCta><<<1, 128>>>(
        devComm, peer, contextIndex, operation, dst, src, bytes, status);
}

__host__ __device__ static unsigned char pattern(int rank, size_t offset) {
  return (unsigned char)(1 + (rank * 71 + offset * 13 + offset / 251) % 253);
}

template<typename Action>
__device__ void sendAction(mcclGin& gin, mcclDevComm comm, int peer, int op,
                           mcclWindow_t dst, mcclWindow_t src, size_t bytes,
                           size_t valueOffset, Action action, uint64_t value) {
  auto team = mcclTeamWorld(comm);
  if (op == 0 || op == 3)
    gin.put(team, peer, dst, 0, src, 0, op == 3 ? 0 : bytes, action, mcclGin_CounterInc{0}, mcclCoopThread{}, mcclGin_None{}, musa::thread_scope_thread, musa::thread_scope_device, mcclGinOptFlagsDefault, mcclGin_SegmentMixed{});
  else if (op == 1)
    gin.putValue(team, peer, dst, valueOffset, value, action, mcclCoopThread{}, mcclGin_None{}, musa::thread_scope_thread, musa::thread_scope_device, mcclGinOptFlagsDefault);
  else {
    if (op == 4) {
      gin.get(team, peer, src, 0, dst, 0, bytes, mcclCoopThread{}, mcclGin_None{}, mcclGinOptFlagsDefault, mcclGin_SegmentMixed{});
      gin.flush(mcclCoopThread{});
    }
    gin.signal(team, peer, action);
  }
}

__global__ void signalSend(mcclDevComm comm, int peer, int op, int action,
                            mcclWindow_t dst, mcclWindow_t src, size_t bytes,
                            mcclWindow_t signals, size_t offset, uint64_t value, uint64_t* status) {
  mcclGin gin{comm, 0};
  if (action == 0) sendAction(gin, comm, peer, op, dst, src, bytes, offset, mcclGin_SignalInc{0}, value);
  if (action == 1) sendAction(gin, comm, peer, op, dst, src, bytes, offset, mcclGin_SignalAdd{0, 7}, value);
  if (action == 2) sendAction(gin, comm, peer, op, dst, src, bytes, offset, mcclGin_VASignalInc{signals, offset}, value);
  if (action == 3) sendAction(gin, comm, peer, op, dst, src, bytes, offset, mcclGin_VASignalAdd{signals, offset, 7}, value);
  // Observe the peer's signal BEFORE flushing our own transfer. This catches
  // early completion publication on device payload segments, not just eventual
  // correctness after a host barrier. Host overlay is never GPU-dereferenced.
  size_t g = bytes / 3;
  if (op == 0 && (action < 2 || offset < g || offset >= 2 * g)) {
    uint64_t expected = action % 2 ? 7 : 1;
    if (action < 2) gin.waitSignal(mcclCoopThread{}, 0, expected);
    else gin.waitSignal(mcclCoopThread{}, signals, offset, expected);
    for (size_t i = 0; i < bytes; ++i) {
      if (i >= g && i < 2 * g) continue;
      if ((unsigned char)dst->localBase[i] != pattern(peer, i)) *status = 3;
    }
  }
  gin.flush(mcclCoopThread{});
  if (op == 0 || op == 3) {
    gin.waitCounter(mcclCoopThread{}, 0, 1);
    if (gin.readCounter(0) != 1) *status = 1;
    gin.resetCounter(0);
    if (gin.readCounter(0) != 0) *status = 2;
  }
}

// Only device segments are GPU-dereferenced. Host VA signals are read/reset on CPU.
__global__ void signalReceive(mcclDevComm comm, int action, mcclWindow_t signals,
                               size_t offset, uint64_t* observed) {
  mcclGin gin{comm, 0};
  uint64_t expected = action % 2 ? 7 : 1;
  if (action < 2) {
    gin.waitSignal(mcclCoopThread{}, 0, expected);
    observed[0] = gin.readSignal(0);
    gin.resetSignal(0);
    observed[1] = gin.readSignal(0);
  } else {
    gin.waitSignal(mcclCoopThread{}, signals, offset, expected);
    observed[0] = gin.readSignal(signals, offset);
    gin.resetSignal(signals, offset);
    observed[1] = gin.readSignal(signals, offset);
  }
}

// Keep PUT + indexed signal + counter and the original pre-flush wait order.
// The template isolates the old device fast path from mixed dispatch.
template<typename SegmentType>
__global__ void signalControl(mcclDevComm comm, int peer, mcclWindow_t dst,
                               mcclWindow_t src, size_t bytes, bool hostMiddle,
                               size_t verifyStride, bool verifyOnly, uint64_t* status) {
  mcclGin gin{comm, 0};
  if (threadIdx.x == 0 && !verifyOnly) {
    gin.put(mcclTeamWorld(comm), peer, dst, 0, src, 0, bytes, mcclGin_SignalInc{0}, mcclGin_CounterInc{0}, mcclCoopThread{}, mcclGin_None{}, musa::thread_scope_thread, musa::thread_scope_device, mcclGinOptFlagsDefault, SegmentType{});
  gin.waitSignal(mcclCoopThread{}, 0, 1);
  }
  // A block-wide barrier publishes completion of thread 0's signal wait to
  // the parallel checker. Host overlay is never GPU-dereferenced.
  __syncthreads();
  unsigned long long checked = 0;
  for (size_t i = threadIdx.x * verifyStride; verifyStride && i < bytes;
       i += blockDim.x * verifyStride) {
    if (hostMiddle && i >= bytes / 3 && i < 2 * (bytes / 3)) continue;
    if ((unsigned char)dst->localBase[i] != pattern(peer, i))
      atomicExch((unsigned long long*)status, 3ULL);
    ++checked;
  }
  atomicAdd((unsigned long long*)(status + 1), checked);
  __syncthreads();
  if (threadIdx.x != 0) return;
  if (verifyOnly) return;
  gin.flush(mcclCoopThread{});
  gin.waitCounter(mcclCoopThread{}, 0, 1);
  if (gin.readCounter(0) != 1) *status = 1;
  gin.resetCounter(0);
  if (gin.readCounter(0) != 0) *status = 2;
}

template<typename T>
__global__ void scalarWrite(mcclDevComm comm, int peer, mcclWindow_t dst,
                             size_t offset, uint64_t value, bool typed) {
  mcclGin gin{comm, 0};
  if (typed)
    gin.putValue(mcclTeamWorld(comm), peer, mcclSymPtr<T>{dst, offset}, T(value), mcclGin_None{}, mcclCoopThread{}, mcclGin_None{}, musa::thread_scope_thread, musa::thread_scope_device, mcclGinOptFlagsDefault);
  else
    gin.putValue(mcclTeamWorld(comm), peer, dst, offset, T(value), mcclGin_None{}, mcclCoopThread{}, mcclGin_None{}, musa::thread_scope_thread, musa::thread_scope_device, mcclGinOptFlagsDefault);
  gin.flush(mcclCoopThread{});
}

static void* runMixed(int rank, int nranks, int device, int) {
  const char* railEnv = getenv("MCCL_GIN_RAIL_TEST");
  const char* customEnv = getenv("MCCL_GIN_CUSTOM_STRIDE");
  REQUIRE(railEnv == nullptr || strcmp(railEnv, "1") == 0);
  const bool rail = railEnv != nullptr;
  const int customStride = customEnv ? atoi(customEnv) : 0;
  const bool custom = customStride > 0;
  REQUIRE(!(rail && custom));
  const int nodes = util_num_nodes();
  REQUIRE((!rail && !custom && nranks == 2 && nodes == 1) ||
          (custom && nodes == 2 && nranks % nodes == 0 && customStride > 1 &&
           customStride <= nranks / nodes && nranks % customStride == 0 &&
           (nranks / customStride) % 2 == 0) ||
          (rail && nodes == 2 && nranks % nodes == 0 && nranks / nodes >= 2));
  const int ranksPerHost = nranks / nodes;
  const int customPeer = custom
      ? (rank % customStride) + ((rank / customStride) ^ 1) * customStride : -1;
  const int peer = rail ? (rank + ranksPerHost) % nranks
                        : (custom ? customPeer : 1 - rank);
  MUSACHECK(musaSetDevice(device));
  mcclUniqueId id;
  if (rank == 0) MCCLCHECK(mcclGetUniqueId(&id));
  util_broadcast(0, rank, &id);
  mcclComm_t comm;
  MCCLCHECK(mcclCommInitRank(&comm, nranks, id, rank));
  failureComm = comm;
  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  MCCLCHECK(mcclCommQueryProperties(comm, &props));
  const bool gdaki = strcmp(getenv("MCCL_GIN_TYPE"), "3") == 0;
  const auto expectedBackend = gdaki ? MCCL_GIN_TYPE_GDAKI : MCCL_GIN_TYPE_PROXY;
  printf("rank=%d requested=%s deviceApiSupport=%d actualGinType=%d "
         "railedGinType=%d nodes=%d ranksPerHost=%d peer=%d\n",
         rank, gdaki ? "GDAKI" : "PROXY", props.deviceApiSupport,
         (int)props.ginType, (int)props.railedGinType, nodes, ranksPerHost, peer);
  REQUIRE(props.deviceApiSupport);
  REQUIRE(rail ? props.railedGinType == expectedBackend : props.ginType == expectedBackend);
  mcclDevCommRequirements reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.ginForceEnable = !rail && !custom;
  reqs.ginConnectionType = rail ? MCCL_GIN_CONNECTION_RAIL :
      (custom ? MCCL_GIN_CONNECTION_CUSTOM_STRIDE : MCCL_GIN_CONNECTION_FULL);
  reqs.ginCustomStride = custom ? customStride : 0;
  reqs.ginSignalCount = reqs.ginCounterCount = 1;
  const char* contextsEnv = getenv("MCCL_GIN_CONTEXTS");
  REQUIRE(contextsEnv == nullptr || strcmp(contextsEnv, "7") == 0 ||
          strcmp(contextsEnv, "8") == 0);
  const int requestedContexts = contextsEnv ? atoi(contextsEnv) : reqs.ginContextCount;
  reqs.ginContextCount = requestedContexts;
  mcclDevComm devComm;
  MCCLCHECK(mcclDevCommCreate(comm, &reqs, &devComm));
  REQUIRE(devComm.ginConnectionCount > 0);
  REQUIRE(devComm.ginIsRailed == rail);
  if (custom) REQUIRE(devComm.ginContextStride == customStride && !devComm.ginIsRailed);
  if (rail) REQUIRE(devComm.lsaSize == ranksPerHost);
  REQUIRE(devComm.ginContextCount >= requestedContexts);
  REQUIRE(devComm.ginContextCount % devComm.ginConnectionCount == 0);
  printf("rank=%d ginContexts requested=%d actual=%u connections=%u "
         "perConnection=%u ginIsRailed=%d lsaSize=%d\n",
         rank, requestedContexts, devComm.ginContextCount, devComm.ginConnectionCount,
         devComm.ginContextCount / devComm.ginConnectionCount,
         (int)devComm.ginIsRailed, devComm.lsaSize);
  for (uint32_t contextIndex = 0; contextIndex < devComm.ginContextCount; ++contextIndex) {
    printf("rank=%d ginContext=%u connectionId=%u contextId=%u\n", rank, contextIndex,
           contextIndex % devComm.ginConnectionCount,
           contextIndex / devComm.ginConnectionCount);
  }
  const int expectedDeviceBackend = gdaki ? MCCL_NET_DEVICE_GIN_GDAKI : MCCL_NET_DEVICE_GIN_PROXY;
  for (int i = 0; i < devComm.ginConnectionCount; ++i) {
    printf("rank=%d deviceGinConnection=%d backend=%d\n",
           rank, i, (int)devComm.ginNetDeviceTypes[i]);
    REQUIRE(devComm.ginNetDeviceTypes[i] == expectedDeviceBackend);
  }
  const char* control = getenv("MCCL_SIGNAL_CONTROL");
  REQUIRE(control == nullptr || strcmp(control, "device") == 0 ||
          strcmp(control, "mixed-device") == 0 || strcmp(control, "mixed") == 0);
  const bool deviceOnly = control && strcmp(control, "mixed") != 0;
  MixedBuffer src = allocateMixed(device, deviceOnly), dst = allocateMixed(device, deviceOnly),
              signals = allocateMixed(device, deviceOnly);
  REQUIRE(src.granule == dst.granule);
  const size_t g = src.granule, total = 3 * g;
  MCCLCHECK(mcclCommWindowRegister(comm, (void*)src.base, total, &src.window, MCCL_WIN_GIN_ONLY));
  MCCLCHECK(mcclCommWindowRegister(comm, (void*)dst.base, total, &dst.window, MCCL_WIN_GIN_ONLY));
  MCCLCHECK(mcclCommWindowRegister(comm, (void*)signals.base, total, &signals.window, MCCL_WIN_GIN_ONLY));
  // Verify actual published device tables, not just the API return code.
  for (mcclWindow_t window : {src.window, dst.window}) {
    mcclWindow_vidmem meta;
    MUSACHECK(musaMemcpy(&meta, window, sizeof(meta), musaMemcpyDeviceToHost));
    REQUIRE(meta.numSegments == (deviceOnly ? 1 : 3) && (meta.winFlags & MCCL_WIN_GIN_ONLY));
    mcclSegmentWindow segments[3];
    MUSACHECK(musaMemcpy(segments, meta.ginMultiSegmentWins,
                        meta.numSegments * sizeof(segments[0]), musaMemcpyDeviceToHost));
    for (int i = 0; i < meta.numSegments; ++i) {
      REQUIRE(segments[i].segmentSize == (deviceOnly ? total : g));
      REQUIRE(segments[i].memType == (!deviceOnly && i == 1 ? MU_MEM_LOCATION_TYPE_HOST_NUMA : MU_MEM_LOCATION_TYPE_DEVICE));
    }
  }
  printf("rank=%d registered layout=%s granule=%zu\n",
         rank, deviceOnly ? "D" : "D/H/D", g);
  auto input = (unsigned char*)malloc(total);
  auto output = (unsigned char*)malloc(total);
  REQUIRE(input && output);
  for (size_t i = 0; i < total; ++i) input[i] = pattern(rank, i);
  transfer(src, input, true);
  if (control) {
    // Diagnostic control only: retain full host readback verification below.
    // Default 1 preserves the original single-thread byte scan reproducer.
    const char* strideEnv = getenv("MCCL_SIGNAL_VERIFY_STRIDE");
    REQUIRE(strideEnv == nullptr || strcmp(strideEnv, "1") == 0 || strcmp(strideEnv, "4096") == 0);
    const size_t verifyStride = strideEnv ? strtoull(strideEnv, nullptr, 10) : 1;
    const char* checkEnv = getenv("MCCL_SIGNAL_CHECK");
    REQUIRE(checkEnv == nullptr || strcmp(checkEnv, "none") == 0 ||
            strcmp(checkEnv, "serial") == 0 || strcmp(checkEnv, "parallel") == 0);
    const bool noCheck = checkEnv && strcmp(checkEnv, "none") == 0;
    const unsigned checkThreads = checkEnv && strcmp(checkEnv, "parallel") == 0 ? 256 : 1;
    const bool verifyOnly = getenv("MCCL_SIGNAL_VERIFY_ONLY") &&
                            strcmp(getenv("MCCL_SIGNAL_VERIFY_ONLY"), "1") == 0;
    const char* iterationsEnv = getenv("MCCL_SIGNAL_ITERATIONS");
    REQUIRE(iterationsEnv == nullptr || strcmp(iterationsEnv, "1") == 0 || strcmp(iterationsEnv, "6") == 0);
    const int iterations = iterationsEnv ? atoi(iterationsEnv) : 6;
    uint64_t* observed;
    MUSACHECK(musaMalloc(&observed, 2 * sizeof(uint64_t)));
    for (int iteration = 0; iteration < iterations; ++iteration) {
      memset(output, 0xa5, total);
      if (verifyOnly)
        for (size_t i = 0; i < total; ++i) output[i] = pattern(peer, i);
      transfer(dst, output, true);
      MUSACHECK(musaMemset(observed, 0, 2 * sizeof(uint64_t)));
      REQUIRE(util_barrier_all() == 0);
      if (strcmp(control, "device") == 0)
        signalControl<mcclGin_SegmentDevice><<<1,checkThreads>>>(devComm, peer, dst.window, src.window, total, false, noCheck ? 0 : verifyStride, verifyOnly, observed);
      else
        signalControl<mcclGin_SegmentMixed><<<1,checkThreads>>>(devComm, peer, dst.window, src.window, total, !deviceOnly, noCheck ? 0 : verifyStride, verifyOnly, observed);
      MUSA_CHECK_OR_ABORT(musaGetLastError());
      MUSA_CHECK_OR_ABORT(musaDeviceSynchronize());
      uint64_t status;
      MUSACHECK(musaMemcpy(&status, observed, sizeof(status), musaMemcpyDeviceToHost));
      REQUIRE(status == 0);
      REQUIRE(util_barrier_all() == 0);
      if (!verifyOnly) {
      signalReceive<<<1,1>>>(devComm, 0, signals.window, 0, observed);
      MUSA_CHECK_OR_ABORT(musaGetLastError());
      MUSA_CHECK_OR_ABORT(musaDeviceSynchronize());
      uint64_t got[2];
      MUSACHECK(musaMemcpy(got, observed, sizeof(got), musaMemcpyDeviceToHost));
      REQUIRE(got[0] == 1 && got[1] == 0);
      }
      transfer(dst, output, false);
      for (size_t i = 0; i < total; ++i) REQUIRE(output[i] == pattern(peer, i));
      REQUIRE(util_barrier_all() == 0);
    }
    MUSACHECK(musaFree(observed));
    MCCLCHECK(mcclCommWindowDeregister(comm, signals.window));
    MCCLCHECK(mcclCommWindowDeregister(comm, dst.window));
    MCCLCHECK(mcclCommWindowDeregister(comm, src.window));
    MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
    releaseMixed(dst); releaseMixed(src); releaseMixed(signals);
    free(output); free(input);
    MCCLCHECK(mcclCommFinalize(comm));
    MCCLCHECK(mcclCommDestroy(comm));
    printf("PASS rank=%d signal lifecycle complete\n", rank);
    return nullptr;
  }
  // source offset, destination offset, bytes; include mismatched boundaries.
  const size_t cases[][3] = {
    {0, 0, total}, {g - 64, g - 32, 128},
    {2 * g - 32, 2 * g - 64, 128}, {g, g, g}, {0, 0, 64},
    {2 * g, 2 * g, 64}, {g - 32, g - 64, g + 128}, {0, 0, 0}
  };
  if (contextsEnv && devComm.ginContextCount > 1) {
    // Exercise a nonzero context before context 0 can advance its CI. The
    // mismatched D/H/D boundaries generate five GFDs, so a wait that still
    // reads context 0 cannot be masked by a coincidentally large CI value.
    constexpr size_t isolationCase = 6;
    const int contextIndex = devComm.ginContextCount - 1;
    memset(output, 0xa5, total);
    transfer(dst, output, true);
    REQUIRE(util_barrier_all() == 0);
    mixedRdma<<<1, 1>>>(devComm, peer, 0, dst.window, cases[isolationCase][1],
                        src.window, cases[isolationCase][0],
                        cases[isolationCase][2], contextIndex);
    MUSA_CHECK_OR_ABORT(musaGetLastError());
    MUSA_CHECK_OR_ABORT(musaDeviceSynchronize());
    REQUIRE(util_barrier_all() == 0);
    transfer(dst, output, false);
    for (size_t i = 0; i < total; ++i) {
      unsigned char expected =
          i >= cases[isolationCase][1] &&
                  i - cases[isolationCase][1] < cases[isolationCase][2]
              ? pattern(peer, cases[isolationCase][0] + i - cases[isolationCase][1])
              : 0xa5;
      REQUIRE(output[i] == expected);
    }
    printf("PASS rank=%d GET context-isolation context=%d src=%zu dst=%zu bytes=%zu\n",
           rank, contextIndex, cases[isolationCase][0], cases[isolationCase][1],
           cases[isolationCase][2]);
    REQUIRE(util_barrier_all() == 0);
  }
  for (int put = 0; put < 2; ++put) {
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
      memset(output, 0xa5, total);
      transfer(dst, output, true);
      REQUIRE(util_barrier_all() == 0);
      const int contextIndex = contextsEnv
          ? (put * (sizeof(cases) / sizeof(cases[0])) + c) % devComm.ginContextCount
          : 0;
      mixedRdma<<<1, 1>>>(devComm, peer, put, dst.window, cases[c][1],
                          src.window, cases[c][0], cases[c][2], contextIndex);
      MUSA_CHECK_OR_ABORT(musaGetLastError());
      MUSA_CHECK_OR_ABORT(musaDeviceSynchronize());
      REQUIRE(util_barrier_all() == 0); // peer PUT must complete before readback
      transfer(dst, output, false);
      for (size_t i = 0; i < total; ++i) {
        unsigned char expected = i >= cases[c][1] && i - cases[c][1] < cases[c][2]
            ? pattern(peer, cases[c][0] + i - cases[c][1]) : 0xa5;
        if (output[i] != expected) {
          fprintf(stderr, "rank=%d %s case=%zu offset=%zu got=%u expected=%u\n",
                  rank, put ? "PUT" : "GET", c, i, output[i], expected);
          exit(1);
        }
      }
      printf("PASS rank=%d %s case=%zu context=%d src=%zu dst=%zu bytes=%zu\n",
             rank, put ? "PUT" : "GET", c, contextIndex,
             cases[c][0], cases[c][1], cases[c][2]);
      REQUIRE(util_barrier_all() == 0);
    }
  }
  if (contextsEnv) {
    uint64_t* contextStatus;
    MUSACHECK(musaMalloc(&contextStatus, sizeof(uint64_t)));
    // The mixed GET/PUT cases above traverse every materialized context. Run
    // the full cooperative-group and completion matrix on both ends of the
    // context range without repeating that Cartesian product for every queue.
    const uint32_t matrixContexts[] = {0, devComm.ginContextCount - 1};
    const int matrixContextCount = devComm.ginContextCount > 1 ? 2 : 1;
    for (int coop = 0; coop < 3; ++coop) {
      for (int operation = 0; operation < 3; ++operation) {
        for (int matrixIndex = 0; matrixIndex < matrixContextCount; ++matrixIndex) {
          const uint32_t contextIndex = matrixContexts[matrixIndex];
          memset(output, 0xa5, total);
          transfer(dst, output, true);
          MUSACHECK(musaMemset(contextStatus, 0, sizeof(uint64_t)));
          REQUIRE(util_barrier_all() == 0);
          launchContextCoopRdma(coop, devComm, peer, contextIndex,
                                operation, dst.window, src.window, 64,
                                contextStatus);
          MUSA_CHECK_OR_ABORT(musaGetLastError());
          MUSA_CHECK_OR_ABORT(musaDeviceSynchronize());
          uint64_t status;
          MUSACHECK(musaMemcpy(&status, contextStatus, sizeof(status),
                               musaMemcpyDeviceToHost));
          REQUIRE(status == 0);
          REQUIRE(util_barrier_all() == 0);
          transfer(dst, output, false);
          for (size_t i = 0; i < total; ++i) {
            const unsigned char expected = i < 64 ? pattern(peer, i) : 0xa5;
            REQUIRE(output[i] == expected);
          }
          printf("PASS rank=%d context=%u connectionId=%u contextId=%u "
                 "coop=%s operation=%s\n",
                 rank, contextIndex,
                 contextIndex % devComm.ginConnectionCount,
                 contextIndex / devComm.ginConnectionCount,
                 contextCoopName(coop), contextOperationName(operation));
          REQUIRE(util_barrier_all() == 0);
        }
      }
    }
    MUSACHECK(musaFree(contextStatus));
  }
  // Keep payload/completion regressions independent of the separately
  // diagnosed pre-flush serial signal verifier.
  const bool payloadOnly = contextsEnv || (getenv("MCCL_RDMA_PAYLOAD_ONLY") &&
                           strcmp(getenv("MCCL_RDMA_PAYLOAD_ONLY"), "1") == 0);
  if (!payloadOnly) {
  uint64_t* observed;
  MUSACHECK(musaMalloc(&observed, 2 * sizeof(uint64_t)));
  // First/last aligned scalar in every segment, including the host middle.
  const size_t offsets[] = {0, g - 8, g, 2 * g - 8, 2 * g, total - 8};
  int signalCases = 0;
  for (int op = 0; op < 5; ++op) for (int action = 0; action < 4; ++action)
    for (size_t offset : offsets) {
      memset(output, 0, total);
      transfer(signals, output, true);
      memset(output, 0xa5, total);
      transfer(dst, output, true);
      REQUIRE(util_barrier_all() == 0);
      const uint64_t value = 0x1234567800000000ull + rank;
      MUSACHECK(musaMemset(observed, 0, 2 * sizeof(uint64_t)));
      signalSend<<<1, 1>>>(devComm, peer, op, action, dst.window, src.window,
                           total, signals.window, offset, value, observed);
      MUSA_CHECK_OR_ABORT(musaGetLastError());
      MUSA_CHECK_OR_ABORT(musaDeviceSynchronize());
      uint64_t counterStatus;
      MUSACHECK(musaMemcpy(&counterStatus, observed, sizeof(counterStatus), musaMemcpyDeviceToHost));
      REQUIRE(counterStatus == 0);
      REQUIRE(util_barrier_all() == 0);
      uint64_t expectedSignal = action % 2 ? 7 : 1;
      if (action >= 2 && offset >= g && offset < 2 * g) {
        uint64_t got;
        memcpy(&got, (void*)(signals.base + offset), sizeof(got));
        REQUIRE(got == expectedSignal);
        memset((void*)(signals.base + offset), 0, sizeof(got));
      } else {
        signalReceive<<<1, 1>>>(devComm, action, signals.window, offset, observed);
        MUSA_CHECK_OR_ABORT(musaGetLastError());
        MUSA_CHECK_OR_ABORT(musaDeviceSynchronize());
        uint64_t got[2];
        MUSACHECK(musaMemcpy(got, observed, sizeof(got), musaMemcpyDeviceToHost));
        REQUIRE(got[0] == expectedSignal && got[1] == 0);
      }
      // Check the entire signal window: no stray write to another segment.
      transfer(signals, output, false);
      for (size_t i = 0; i < total; ++i) REQUIRE(output[i] == 0);
      transfer(dst, output, false);
      uint64_t remoteValue = 0x1234567800000000ull + peer;
      for (size_t i = 0; i < total; ++i) {
        unsigned char expected = op == 0 || op == 4 ? pattern(peer, i) : 0xa5;
        if (op == 1 && i >= offset && i - offset < 8)
          expected = ((unsigned char*)&remoteValue)[i - offset];
        REQUIRE(output[i] == expected);
      }
      printf("PASS rank=%d signal op=%d action=%d offset=%zu\n", rank, op, action, offset);
      signalCases++;
      REQUIRE(util_barrier_all() == 0);
    }
  printf("PASS rank=%d signal matrix %d cases\n", rank, signalCases);
  int scalarCases = 0;
  for (int width : {1, 2, 4, 8}) for (int typed = 0; typed < 2; ++typed)
    for (size_t offset : offsets) {
      memset(output, 0xa5, total);
      transfer(dst, output, true);
      REQUIRE(util_barrier_all() == 0);
      uint64_t value = 0x123456789abcde00ull + rank;
      if (width == 1) scalarWrite<uint8_t><<<1,1>>>(devComm, peer, dst.window, offset, value, typed);
      if (width == 2) scalarWrite<uint16_t><<<1,1>>>(devComm, peer, dst.window, offset, value, typed);
      if (width == 4) scalarWrite<uint32_t><<<1,1>>>(devComm, peer, dst.window, offset, value, typed);
      if (width == 8) scalarWrite<uint64_t><<<1,1>>>(devComm, peer, dst.window, offset, value, typed);
      MUSA_CHECK_OR_ABORT(musaGetLastError());
      MUSA_CHECK_OR_ABORT(musaDeviceSynchronize());
      REQUIRE(util_barrier_all() == 0);
      transfer(dst, output, false);
      uint64_t remote = 0x123456789abcde00ull + peer;
      for (size_t i = 0; i < total; ++i) {
        unsigned char expected = i >= offset && i - offset < size_t(width)
            ? ((unsigned char*)&remote)[i-offset] : 0xa5;
        REQUIRE(output[i] == expected);
      }
      ++scalarCases;
      REQUIRE(util_barrier_all() == 0);
    }
  printf("PASS rank=%d scalar widths/overloads %d cases\n", rank, scalarCases);
  MUSACHECK(musaFree(observed));
  }
  MCCLCHECK(mcclCommWindowDeregister(comm, signals.window));
  MCCLCHECK(mcclCommWindowDeregister(comm, dst.window));
  MCCLCHECK(mcclCommWindowDeregister(comm, src.window));
  MCCLCHECK(mcclDevCommDestroy(comm, &devComm));
  releaseMixed(dst);
  releaseMixed(src);
  releaseMixed(signals);
  free(output);
  free(input);
  failureComm = nullptr;
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));
  printf("PASS rank=%d mixed RDMA lifecycle complete\n", rank);
  return nullptr;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const char* backend = getenv("MCCL_GIN_TYPE");
  REQUIRE(backend == nullptr || strcmp(backend, "2") == 0 || strcmp(backend, "3") == 0);
  setenv("MCCL_FORCE_VMM_GRANULE_SCAN", "1", 1);
  setenv("MCCL_GIN_TYPE", "2", 0); // explicit 3 must remain GDAKI, never proxy fallback
  setenv("MCCL_MUMEM_ENABLE", "1", 1);
  return run_example(argc, argv, runMixed);
}
