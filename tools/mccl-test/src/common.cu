/*************************************************************************
 * Copyright (c) 2016-2022, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "common.h"
#include "json_output.h"
#include <pthread.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <getopt.h>
#include <libgen.h>
#include "musa.h"

#include "verifiable.h"

extern char** environ;

int test_mcclVersion = 0;  // init'd with mcclGetVersion()

#if MCCL_MAJOR >= 2
mcclDataType_t test_types[mcclNumTypes] = {
    mcclInt8,   mcclUint8, mcclInt32, mcclUint32, mcclInt64,
    mcclUint64, mcclHalf,  mcclFloat, mcclDouble
    #if MARCH_TYPE >= 310
      , mcclBfloat16, mcclFloat8e4m3, mcclFloat8e5m2
    #else
      , mcclBfloat16
    #endif
};
const char* test_typenames[mcclNumTypes] = {
    "int8",   "uint8", "int32", "uint32", "int64",
    "uint64", "half",  "float", "double"
    #if MARCH_TYPE >= 310
      , "bfloat16", "mcclFloat8e4m3", "mcclFloat8e5m2"
    #else
      , "bfloat16"
    #endif
};
int test_typenum = -1;

const char* test_opnames[] = {"sum", "prod", "max", "min", "avg", "mulsum"};
mcclRedOp_t test_ops[] = {
    mcclSum,
    mcclProd,
    mcclMax,
    mcclMin
#if MCCL_VERSION_CODE >= MCCL_VERSION(2, 10, 0)
    ,
    mcclAvg
#endif
#if MCCL_VERSION_CODE >= MCCL_VERSION(2, 11, 0)
    ,
    mcclNumOps  // stand in for mcclRedOpCreatePreMulSum() created on-demand
#endif
};
int test_opnum = -1;
#else
mcclDataType_t test_types[mcclNumTypes] = {
    mcclChar, mcclInt, mcclHalf, mcclFloat, mcclDouble, mcclInt64, mcclUint64};
const char* test_typenames[mcclNumTypes] = {"char",   "int",   "half",  "float",
                                            "double", "int64", "uint64"};
int test_typenum = 7;
const char* test_opnames[] = {"sum", "prod", "max", "min"};
mcclRedOp_t test_ops[] = {mcclSum, mcclProd, mcclMax, mcclMin};
int test_opnum = 4;
#endif

// For libmccl's < 2.13
extern "C" __attribute__((weak)) char const* mcclGetLastError(mcclComm_t comm) {
  return "";
}

int is_main_proc = 0;
thread_local int is_main_thread = 0;

// Command line parameter defaults
static int nThreads = 1;
static int nGpus = 1;
static size_t minBytes = 32 * 1024 * 1024;
static size_t maxBytes = 32 * 1024 * 1024;
static size_t stepBytes = 1 * 1024 * 1024;
static size_t stepFactor = 1;
static int datacheck = 1;
static int warmup_iters = 5;
static int iters = 20;
static int agg_iters = 1;
static int mcclop = mcclSum;
static int mccltype = mcclFloat;
static int mcclroot = 0;
static int parallel_init = 0;
static int blocking_coll = 0;
static int per_iter_timing = 0;
static int per_iter_skip = 0;
static int streamnull = 0;
static int timeout = 0;
static int musaGraphLaunches = 0;
static int report_cputime = 0;
static int report_timestamps = 0;
static int run_cycles = 1;
static int unalign = 0;
static int memory_report = 0;
static int deviceImpl = 0;
int deviceCtaCount = 16;
#define LOCAL_REGISTER 1
#define SYMMETRIC_REGISTER 2
static int local_register = 0;
static int ctaPolicy = -1;
// Report average iteration time: (0=RANK0,1=AVG,2=MIN,3=MAX)
static int average = 1;
static int use_ace = 0;

#define NUM_BLOCKS 32

static double parsesize(const char* value) {
  long long int units;
  double size;
  char size_lit;

  int count = sscanf(value, "%lf %1c", &size, &size_lit);

  switch (count) {
    case 2:
      switch (size_lit) {
        case 'G':
        case 'g':
          units = 1024 * 1024 * 1024;
          break;
        case 'M':
        case 'm':
          units = 1024 * 1024;
          break;
        case 'K':
        case 'k':
          units = 1024;
          break;
        default:
          return -1.0;
      };
      break;
    case 1:
      units = 1;
      break;
    default:
      return -1.0;
  }

  return size * units;
}

testResult_t CheckDelta(void* results, void* expected, size_t count,
                        size_t offset, mcclDataType_t type, mcclRedOp_t op,
                        uint64_t seed, int nranks, int64_t* wrongEltN) {
  mcclVerifiableVerify(results, expected, count, (int)type, (int)op, nranks,
                       seed, offset, wrongEltN, musaStreamDefault);
  // MUSACHECK(musaGetLastError());
  MUSACHECK(musaDeviceSynchronize());
  return testSuccess;
}

testResult_t InitDataReduce(void* data, const size_t count, const size_t offset,
                            mcclDataType_t type, mcclRedOp_t op, uint64_t seed,
                            int nranks) {
  mcclVerifiablePrepareExpected(data, count, (int)type, (int)op, nranks, seed,
                                offset, musaStreamDefault);
  return testSuccess;
}

testResult_t InitData(void* data, const size_t count, size_t offset,
                      mcclDataType_t type, mcclRedOp_t op, uint64_t seed,
                      int nranks, int rank) {
  mcclVerifiablePrepareInput(data, count, (int)type, (int)op, nranks, rank,
                             seed, offset, musaStreamDefault);
  return testSuccess;
}

void Barrier(struct threadArgs* args) {
  thread_local int epoch = 0;
  static pthread_mutex_t lock[2] = {PTHREAD_MUTEX_INITIALIZER,
                                    PTHREAD_MUTEX_INITIALIZER};
  static pthread_cond_t cond[2] = {PTHREAD_COND_INITIALIZER,
                                   PTHREAD_COND_INITIALIZER};
  static int counter[2] = {0, 0};

  pthread_mutex_lock(&lock[epoch]);
  if (++counter[epoch] == args->nThreads)
    pthread_cond_broadcast(&cond[epoch]);

  if (args->thread + 1 == args->nThreads) {
    while (counter[epoch] != args->nThreads)
      pthread_cond_wait(&cond[epoch], &lock[epoch]);
#ifdef MPI_SUPPORT
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    counter[epoch] = 0;
    pthread_cond_broadcast(&cond[epoch]);
  } else {
    while (counter[epoch] != 0)
      pthread_cond_wait(&cond[epoch], &lock[epoch]);
  }
  pthread_mutex_unlock(&lock[epoch]);
  epoch ^= 1;
}

// Inter-thread/process barrier+allreduce. The quality of the return value
// for average=0 (which means broadcast from rank=0) is dubious. The returned
// value will actually be the result of process-local broadcast from the local
// thread=0.
template <typename T>
void Allreduce(struct threadArgs* args, T* value, int average) {
  thread_local int epoch = 0;
  static pthread_mutex_t lock[2] = {PTHREAD_MUTEX_INITIALIZER,
                                    PTHREAD_MUTEX_INITIALIZER};
  static pthread_cond_t cond[2] = {PTHREAD_COND_INITIALIZER,
                                   PTHREAD_COND_INITIALIZER};
  static T accumulator[2];
  static int counter[2] = {0, 0};

  pthread_mutex_lock(&lock[epoch]);
  if (counter[epoch] == 0) {
    if (average != 0 || args->thread == 0)
      accumulator[epoch] = *value;
  } else {
    switch (average) {
      case /*r0*/ 0:
        if (args->thread == 0)
          accumulator[epoch] = *value;
        break;
      case /*avg*/ 1:
        accumulator[epoch] += *value;
        break;
      case /*min*/ 2:
        accumulator[epoch] = std::min<T>(accumulator[epoch], *value);
        break;
      case /*max*/ 3:
        accumulator[epoch] = std::max<T>(accumulator[epoch], *value);
        break;
      case /*sum*/ 4:
        accumulator[epoch] += *value;
        break;
    }
  }

  if (++counter[epoch] == args->nThreads)
    pthread_cond_broadcast(&cond[epoch]);

  if (args->thread + 1 == args->nThreads) {
    while (counter[epoch] != args->nThreads)
      pthread_cond_wait(&cond[epoch], &lock[epoch]);

#ifdef MPI_SUPPORT
    if (average != 0) {
      static_assert(
          std::is_same<T, long long>::value || std::is_same<T, double>::value,
          "Allreduce<T> only for T in {long long, double}");
      MPI_Datatype ty = std::is_same<T, long long>::value ? MPI_LONG_LONG
          : std::is_same<T, double>::value                ? MPI_DOUBLE
                                                          : MPI_Datatype();
      MPI_Op op = average == 1 ? MPI_SUM
          : average == 2       ? MPI_MIN
          : average == 3       ? MPI_MAX
          : average == 4       ? MPI_SUM
                               : MPI_Op();
      MPI_Allreduce(MPI_IN_PLACE, (void*)&accumulator[epoch], 1, ty, op,
                    MPI_COMM_WORLD);
    }
#endif

    if (average == 1)
      accumulator[epoch] /= args->totalProcs * args->nThreads;
    counter[epoch] = 0;
    pthread_cond_broadcast(&cond[epoch]);
  } else {
    while (counter[epoch] != 0)
      pthread_cond_wait(&cond[epoch], &lock[epoch]);
  }
  pthread_mutex_unlock(&lock[epoch]);

  *value = accumulator[epoch];
  epoch ^= 1;
}

// Reduce each thread's max-across-local-GPUs iteration row to one process row,
// then gather those rows on process 0. This mirrors NCCL Tests 0fdb00a while
// preserving equivalent behavior for MPI builds launched with one process.
void GatherProcessMaxIterTimes(struct threadArgs* args, double* localTimes,
                               int nIters, double* recvBuf) {
  thread_local int epoch = 0;
  static pthread_mutex_t lock[2] = {PTHREAD_MUTEX_INITIALIZER,
                                    PTHREAD_MUTEX_INITIALIZER};
  static pthread_cond_t cond[2] = {PTHREAD_COND_INITIALIZER,
                                   PTHREAD_COND_INITIALIZER};
  static double* sendBuf[2] = {NULL, NULL};
  static int sendBufIters[2] = {0, 0};
  static double* recvPtr[2] = {NULL, NULL};
  static int counter[2] = {0, 0};

  pthread_mutex_lock(&lock[epoch]);
  if (sendBufIters[epoch] < nIters) {
    double* resized = static_cast<double*>(
        realloc(sendBuf[epoch], static_cast<size_t>(nIters) * sizeof(double)));
    if (resized == NULL) {
      fprintf(stderr, "Unable to allocate per-iteration process row\n");
      abort();
    }
    sendBuf[epoch] = resized;
    sendBufIters[epoch] = nIters;
  }
  if (counter[epoch] == 0) {
    memcpy(sendBuf[epoch], localTimes,
           static_cast<size_t>(nIters) * sizeof(double));
  } else {
    for (int i = 0; i < nIters; ++i)
      sendBuf[epoch][i] = std::max(sendBuf[epoch][i], localTimes[i]);
  }
  if (args->thread == 0) recvPtr[epoch] = recvBuf;
  if (++counter[epoch] == args->nThreads) pthread_cond_broadcast(&cond[epoch]);

  if (args->thread + 1 == args->nThreads) {
    while (counter[epoch] != args->nThreads)
      pthread_cond_wait(&cond[epoch], &lock[epoch]);
#ifdef MPI_SUPPORT
    if (args->totalProcs > 1) {
      MPI_Gather(sendBuf[epoch], nIters, MPI_DOUBLE, recvPtr[epoch], nIters,
                 MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else if (recvPtr[epoch]) {
      memcpy(recvPtr[epoch], sendBuf[epoch],
             static_cast<size_t>(nIters) * sizeof(double));
    }
#else
    if (recvPtr[epoch])
      memcpy(recvPtr[epoch], sendBuf[epoch],
             static_cast<size_t>(nIters) * sizeof(double));
#endif
    memcpy(localTimes, sendBuf[epoch],
           static_cast<size_t>(nIters) * sizeof(double));
    counter[epoch] = 0;
    pthread_cond_broadcast(&cond[epoch]);
  } else {
    while (counter[epoch] != 0)
      pthread_cond_wait(&cond[epoch], &lock[epoch]);
    memcpy(localTimes, sendBuf[epoch],
           static_cast<size_t>(nIters) * sizeof(double));
  }
  pthread_mutex_unlock(&lock[epoch]);
  epoch ^= 1;
}

static void ReduceProcessMaxIterTimes(double* iterTimes,
                                      const double* allProcessTimes,
                                      int nProcs, int nIters) {
  for (int i = 0; i < nIters; ++i) {
    double maxSec = allProcessTimes[i];
    for (int p = 1; p < nProcs; ++p)
      maxSec = std::max(maxSec, allProcessTimes[p * nIters + i]);
    iterTimes[i] = maxSec;
  }
}

static int percentileIndex(int n, int percentile) {
  return std::min(n - 1, (n * percentile + 99) / 100 - 1);
}

void computeIterStats(const double* times, int n, struct IterStats* stats) {
  if (times == NULL || stats == NULL || n <= 0) return;
  double* sorted = static_cast<double*>(
      malloc(static_cast<size_t>(n) * sizeof(double)));
  if (sorted == NULL) {
    fprintf(stderr, "Unable to allocate per-iteration statistics buffer\n");
    abort();
  }
  memcpy(sorted, times, static_cast<size_t>(n) * sizeof(double));
  std::sort(sorted, sorted + n);
  stats->min = sorted[0];
  stats->max = sorted[n - 1];
  stats->p50 = sorted[n / 2];
  stats->p95 = sorted[percentileIndex(n, 95)];
  stats->p99 = sorted[percentileIndex(n, 99)];
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += sorted[i];
  stats->avg = sum / n;
  double variance = 0.0;
  for (int i = 0; i < n; ++i) {
    double delta = sorted[i] - stats->avg;
    variance += delta * delta;
  }
  stats->stdev = std::sqrt(variance / n);
  free(sorted);
}

// 379ca38: select formatting from snprintf's actual output length so fixed
// width columns remain aligned at decimal and scientific-notation boundaries.
void getFloatStr(double value, int width, char* str) {
  if (snprintf(str, width + 1, "%*.2f", width, value) <= width) return;
  if (snprintf(str, width + 1, "%*.1f", width, value) <= width) return;
  if (snprintf(str, width + 1, "%*.0f", width, value) <= width) return;
  snprintf(str, width + 1, width >= 7 ? "%*.1e" : "%*.0e", width, value);
}

testResult_t CheckData(struct threadArgs* args, mcclDataType_t type,
                       mcclRedOp_t op, int root, int in_place,
                       int64_t* wrongElts) {
  int nranks = args->nProcs * args->nGpus * args->nThreads;
  size_t count = args->expectedBytes / wordSize(type);

  int64_t* wrongPerGpu = nullptr;
  MUSACHECK(musaHostAlloc((void**)&wrongPerGpu, args->nGpus * sizeof(int64_t),
                          musaHostAllocMapped));

  for (int i = 0; i < args->nGpus; i++) {
    int rank = ((args->proc * args->nThreads + args->thread) * args->nGpus + i);
    MUSACHECK(musaSetDevice(args->gpus[i]));
    void* data = nullptr;
    if (use_ace) {
      data = in_place ? ((void*)((uintptr_t)args->sendbuffs[i]))
                          : args->recvbuffs[i];
    } else {
      data = in_place ? ((void*)((uintptr_t)args->recvbuffs[i] + args->recvInplaceOffset * rank))
                          : args->recvbuffs[i];
    }
    TESTCHECK(CheckDelta(data, args->expected[i], count, 0, type, op, 0, nranks,
                         wrongPerGpu + i));

#if 1 && DEBUG_PRINT
    if (args->reportErrors && wrongPerGpu[i] != 0) {
      printf("rank=%d #wrong=%d\n", rank, (int)wrongPerGpu[i]);
      char* expectedHost = (char*)malloc(args->expectedBytes);
      char* dataHost = (char*)malloc(args->expectedBytes);
      int eltsz = wordSize(type);
      musaMemcpy(expectedHost, args->expected[i], args->expectedBytes,
                 musaMemcpyDeviceToHost);
      musaMemcpy(dataHost, data, args->expectedBytes, musaMemcpyDeviceToHost);

      for (int j = 0; j < args->expectedBytes / eltsz; j++) {
        unsigned long long want, got;
        want = 0;
        memcpy(&want, expectedHost + j * eltsz, eltsz);
        got = 0;
        memcpy(&got, dataHost + j * eltsz, eltsz);
        if (want != got) {
          printf(" rank=%d elt[%d]: want=0x%llx got=0x%llx\n", rank, j, want,
                 got);
        }
      }
      free(expectedHost);
      free(dataHost);
    }
#endif
  }

  *wrongElts = 0;
  for (int i = 0; i < args->nGpus; i++)
    *wrongElts += wrongPerGpu[i];
  musaFreeHost(wrongPerGpu);

  if (args->reportErrors && *wrongElts)
    args->errors[0]++;
  return testSuccess;
}

testResult_t testStreamSynchronize(int ngpus, musaStream_t* streams,
                                   mcclComm_t* comms) {
  musaError_t musaErr;
  int remaining = ngpus;
  int* done = (int*)malloc(sizeof(int) * ngpus);
  memset(done, 0, sizeof(int) * ngpus);
  timer tim;

  while (remaining) {
    int idle = 1;
    for (int i = 0; i < ngpus; i++) {
      if (done[i])
        continue;

      musaErr = musaStreamQuery(streams[i]);
      if (musaErr == musaSuccess) {
        done[i] = 1;
        remaining--;
        idle = 0;
        continue;
      }

      if (musaErr != musaErrorNotReady)
        MUSACHECK(musaErr);

#if MCCL_VERSION_CODE >= MCCL_VERSION(2, 4, 0)
      if (test_mcclVersion >= MCCL_VERSION(2, 4, 0) && comms) {
        mcclResult_t mcclAsyncErr;
        MCCLCHECK(mcclCommGetAsyncError(comms[i], &mcclAsyncErr));
        if (mcclAsyncErr != mcclSuccess) {
          // An asynchronous error happened. Stop the operation and destroy
          // the communicator
          for (int i = 0; i < ngpus; i++)
            MCCLCHECK(mcclCommAbort(comms[i]));
          // Abort the perf test
          MCCLCHECK(mcclAsyncErr);
        }
      }
      double delta = tim.elapsed();
      if (delta > timeout && timeout > 0) {
        for (int i = 0; i < ngpus; i++)
          MCCLCHECK(mcclCommAbort(comms[i]));
        char hostname[1024];
        getHostName(hostname, 1024);
        printf("%s: Test timeout (%ds) %s:%d\n", hostname, timeout, __FILE__,
               __LINE__);
        free(done);
        return testTimeout;
      }
#endif
    }

    // We might want to let other threads (including MCCL threads) use the CPU.
    if (idle)
      sched_yield();
  }
  free(done);
  return testSuccess;
}

testResult_t startColl(struct threadArgs* args, mcclDataType_t type,
                       mcclRedOp_t opIndex, int root, int in_place, int iter) {
  size_t count = args->nbytes / wordSize(type);

  // Try to change offset for each iteration so that we avoid cache effects and
  // catch race conditions in ptrExchange
  size_t totalnbytes = std::max(args->sendBytes, args->expectedBytes);
  size_t steps = totalnbytes ? args->maxbytes / totalnbytes : 1;
  size_t shift = totalnbytes * (iter % steps);

  if (args->nGpus > 1)
    MCCLCHECK(mcclGroupStart());
  for (int i = 0; i < args->nGpus; i++) {
#ifndef MCCL_MAJOR
    MUSACHECK(musaSetDevice(args->gpus[i]));
#endif
    int rank = ((args->proc * args->nThreads + args->thread) * args->nGpus + i);
    char* recvBuff = ((char*)args->recvbuffs[i]) + shift;
    char* sendBuff = ((char*)args->sendbuffs[i]) + shift;
    mcclRedOp_t op;

    if (opIndex < mcclNumOps) {
      op = opIndex;
    }
#if MCCL_VERSION_CODE >= MCCL_VERSION(2, 11, 0)
    else {
      union {
        int8_t i8;
        uint8_t u8;
        int32_t i32;
        uint32_t u32;
        int64_t i64;
        uint64_t u64;
        half f16;
        float f32;
        double f64;
        #if MARCH_TYPE >= 220
        __mt_bfloat16 bf16;
        #endif
      };
      switch (type) {
        case mcclInt8:
          i8 = mcclVerifiablePremulScalar<int8_t>(rank);
          break;
        case mcclUint8:
          u8 = mcclVerifiablePremulScalar<uint8_t>(rank);
          break;
        case mcclInt32:
          i32 = mcclVerifiablePremulScalar<int32_t>(rank);
          break;
        case mcclUint32:
          u32 = mcclVerifiablePremulScalar<uint32_t>(rank);
          break;
        case mcclInt64:
          i64 = mcclVerifiablePremulScalar<int64_t>(rank);
          break;
        case mcclUint64:
          u64 = mcclVerifiablePremulScalar<uint64_t>(rank);
          break;
        case mcclFloat16:
          f16 = mcclVerifiablePremulScalar<half>(rank);
          break;
        case mcclFloat32:
          f32 = mcclVerifiablePremulScalar<float>(rank);
          break;
        case mcclFloat64:
          f64 = mcclVerifiablePremulScalar<double>(rank);
          break;
        #if MARCH_TYPE >= 220
        case mcclBfloat16:
          bf16 = mcclVerifiablePremulScalar<__mt_bfloat16>(rank);
          break;
        case mcclFloat8e4m3:
        case mcclFloat8e5m2:
          // FP8 types not supported for premul scalar
          break;
        #endif
        case mcclNumTypes:
          break;
      }
      MCCLCHECK(mcclRedOpCreatePreMulSum(
          &op, &u64, type, mcclScalarHostImmediate, args->comms[i]));
    }
#endif
    if (use_ace) {
      TESTCHECK(args->collTest->runColl(
        (void*)(sendBuff),
        (void*)(in_place ? sendBuff : recvBuff),
        count, type, op, root, args->comms[i], args->streams[i]));
    } else {
      TESTCHECK(args->collTest->runColl(
        (void*)(in_place ? recvBuff + args->sendInplaceOffset * rank
                         : sendBuff),
        (void*)(in_place ? recvBuff + args->recvInplaceOffset * rank
                         : recvBuff),
        count, type, op, root, args->comms[i], args->streams[i]));
    }

#if MCCL_VERSION_CODE >= MCCL_VERSION(2, 11, 0)
    if (opIndex >= mcclNumOps) {
      MCCLCHECK(mcclRedOpDestroy(op, args->comms[i]));
    }
#endif
  }
  if (args->nGpus > 1)
    MCCLCHECK(mcclGroupEnd());

  // Modes 1 and 2 synchronize every inner collective. Mode 3 is handled at
  // the outer-iteration boundary in BenchTime after grouped work commits.
  if (blocking_coll == 1 || blocking_coll == 2) {
    TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
    if (blocking_coll == 1) Barrier(args);
  }
  return testSuccess;
}

testResult_t completeColl(struct threadArgs* args) {
  // Modes 1/2 synchronize inside startColl when there is no outer MCCL group,
  // and mode 3 synchronizes at each outer-iteration boundary. With aggregated
  // iterations, however, queued work is not committed until the outer
  // mcclGroupEnd(), so a final synchronization is still required.
  if (blocking_coll && agg_iters <= 1) return testSuccess;

  TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
  return testSuccess;
}

static int eventCountForIterations(int eventIters) {
  return blocking_coll == 3 ? eventIters * 2 : eventIters + 1;
}

testResult_t initEvents(struct threadArgs* args, int eventIters) {
  int eventCount = eventCountForIterations(eventIters);
  size_t totalEvents = static_cast<size_t>(args->nGpus) * eventCount;
  args->events = static_cast<musaEvent_t*>(calloc(totalEvents, sizeof(musaEvent_t)));
  if (args->events == NULL) return testInternalError;
  for (int i = 0; i < args->nGpus; ++i) {
    musaError_t error = musaSetDevice(args->gpus[i]);
    if (error != musaSuccess) goto fail;
    for (int j = 0; j < eventCount; ++j) {
      error = musaEventCreate(&args->events[i * eventCount + j]);
      if (error != musaSuccess) goto fail;
    }
  }
  return testSuccess;

fail:
  for (int i = 0; i < args->nGpus; ++i) {
    (void)musaSetDevice(args->gpus[i]);
    for (int j = 0; j < eventCount; ++j)
      if (args->events[i * eventCount + j])
        (void)musaEventDestroy(args->events[i * eventCount + j]);
  }
  free(args->events);
  args->events = NULL;
  return testMusaError;
}

static void destroyEventsNoFail(struct threadArgs* args, int eventIters) {
  if (!args->events) return;
  int eventCount = eventCountForIterations(eventIters);
  for (int i = 0; i < args->nGpus; ++i) {
    (void)musaSetDevice(args->gpus[i]);
    for (int j = 0; j < eventCount; ++j)
      if (args->events[i * eventCount + j])
        (void)musaEventDestroy(args->events[i * eventCount + j]);
  }
  free(args->events);
  args->events = NULL;
}

testResult_t recordEvents(struct threadArgs* args, int iterations, int iteration,
                          int stopEvent = 0) {
  int eventCount = eventCountForIterations(iterations);
  int eventIndex = blocking_coll == 3 ? 2 * iteration + stopEvent : iteration;
  for (int i = 0; i < args->nGpus; ++i) {
    musaError_t error = musaSetDevice(args->gpus[i]);
    if (error == musaSuccess)
      error = musaEventRecord(args->events[i * eventCount + eventIndex],
                              args->streams[i]);
    if (error != musaSuccess) {
      destroyEventsNoFail(args, iterations);
      return testMusaError;
    }
  }
  return testSuccess;
}

testResult_t getElapsedTimes(struct threadArgs* args, int eventIters,
                             int aggIters) {
  int eventCount = eventCountForIterations(eventIters);
  args->ms = static_cast<float*>(malloc(
      static_cast<size_t>(args->nGpus) * eventIters * sizeof(float)));
  if (args->ms == NULL) {
    destroyEventsNoFail(args, eventIters);
    return testInternalError;
  }
  for (int i = 0; i < args->nGpus; ++i) {
    musaError_t error = musaSetDevice(args->gpus[i]);
    if (error != musaSuccess) {
      free(args->ms);
      args->ms = NULL;
      destroyEventsNoFail(args, eventIters);
      return testMusaError;
    }
    for (int j = 0; j < eventIters; ++j) {
      int start = blocking_coll == 3 ? 2 * j : j;
      int stop = blocking_coll == 3 ? 2 * j + 1 : j + 1;
      error = musaEventElapsedTime(
          &args->ms[i * eventIters + j],
          args->events[i * eventCount + start],
          args->events[i * eventCount + stop]);
      if (error != musaSuccess) {
        free(args->ms);
        args->ms = NULL;
        destroyEventsNoFail(args, eventIters);
        return testMusaError;
      }
      args->ms[i * eventIters + j] /= aggIters;
    }
  }
  return testSuccess;
}

testResult_t destroyEvents(struct threadArgs* args, int eventIters) {
  destroyEventsNoFail(args, eventIters);
  return testSuccess;
}

testResult_t BenchTime(struct threadArgs* args, mcclDataType_t type,
                       mcclRedOp_t op, int root, int in_place, bool report = true) {
  size_t count = args->nbytes / wordSize(type);
  if (datacheck) {
    // Initialize sendbuffs, recvbuffs and expected
    TESTCHECK(args->collTest->initData(args, type, op, root, 99, in_place));
  }

  // Sync
  TESTCHECK(startColl(args, type, op, root, in_place, 0));
  TESTCHECK(completeColl(args));

  Barrier(args);

#if defined(ENABLE_MUSA_GRAPH) && (MUSART_VERSION >= 40000) // release_musa_4.0.0
#if DEBUG_PRINT
  printf(
      "GraphCapture launches%d nGpus%d root%d in_place%d\n",
      musaGraphLaunches, args->nGpus, root, in_place);
#endif  // DEBUG_PRINT
  musaGraph_t graphs[args->nGpus];
  musaGraphExec_t graphExec[args->nGpus];

  if (musaGraphLaunches >= 1) {
    // Begin musa graph capture
    for (int i = 0; i < args->nGpus; i++) {
      // Thread local mdoe is needed for:
      // - Multi-thread mode: where graph capture and instantiation can happen
      // concurrently across threads
      // - P2P pre-connect: when there is no warm-up, P2P pre-connect is done
      // during graph capture.
      //   Since pre-connect calls musaMalloc, we cannot use global capture mode
      MUSACHECK(musaStreamBeginCapture(args->streams[i],
                                       musaStreamCaptureModeThreadLocal));
    }
  }
#endif  // ENABLE_MUSA_GRAPH

  // Performance Benchmark. For -z 3, synchronize at the outer iteration
  // boundary and stop timing before the inter-process barrier.
  int record = per_iter_timing;
  if (record) TESTCHECK(initEvents(args, iters));
  // Ensure events are released by every return path in the measured region.
  struct EventCleanup {
    struct threadArgs* args;
    int eventIters;
    ~EventCleanup() { destroyEventsNoFail(args, eventIters); }
  } eventCleanup = {args, iters};
  double barrierExcludedSec = 0.0;
  timer tim;
  for (int iter = 0; iter < iters; iter++) {
    double outerStart = blocking_coll == 3 ? tim.elapsed() : 0.0;
    if (record) TESTCHECK(recordEvents(args, iters, iter));
    if (agg_iters > 1) MCCLCHECK(mcclGroupStart());
    for (int aiter = 0; aiter < agg_iters; aiter++) {
      TESTCHECK(startColl(args, type, op, root, in_place,
                          iter * agg_iters + aiter));
    }
    if (agg_iters > 1) MCCLCHECK(mcclGroupEnd());
    if (blocking_coll == 3) {
      TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
      if (record) TESTCHECK(recordEvents(args, iters, iter, 1));
      barrierExcludedSec += tim.elapsed() - outerStart;
      Barrier(args);
    }
  }
  if (record && blocking_coll != 3)
    TESTCHECK(recordEvents(args, iters, iters));

#if defined(ENABLE_MUSA_GRAPH) && (MUSART_VERSION >= 40000) // release_musa_4.0.0
  if (musaGraphLaunches >= 1) {
    // End musa graph capture
    for (int i = 0; i < args->nGpus; i++) {
      MUSACHECK(musaStreamEndCapture(args->streams[i], graphs + i));
    }
    // Instantiate musa graph
    for (int i = 0; i < args->nGpus; i++) {
      MUSACHECK(musaGraphInstantiate(graphExec + i, graphs[i], NULL, NULL, 0));
    }
    // Resync CPU, restart timing, launch musa graph
    Barrier(args);
    tim.reset();
    for (int l = 0; l < musaGraphLaunches; l++) {
      for (int i = 0; i < args->nGpus; i++) {
        MUSACHECK(musaGraphLaunch(graphExec[i], args->streams[i]));
      }
    }
  }
#endif // ENABLE_MUSA_GRAPH
  double cputimeSec = (blocking_coll == 3 ? barrierExcludedSec : tim.elapsed()) /
                      (iters * agg_iters);
  TESTCHECK(completeColl(args));
  if (record) {
    // 45a0534: completeColl skips the stream synchronization in blocking
    // mode with a single aggregated iteration, so explicitly complete the
    // stop event before reading elapsed time. Non-blocking completeColl and
    // the other blocking aggregation paths already synchronize as required.
    if (blocking_coll && agg_iters <= 1)
      TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
    TESTCHECK(getElapsedTimes(args, iters, agg_iters));
    TESTCHECK(destroyEvents(args, iters));
  }
  // For ACE (CE graph) mode, musaStreamQuery returns immediately after graph
  // launch; force a real sync so the CPU timer captures actual CE completion.
  if (use_ace) {
    for (int i = 0; i < args->nGpus; i++)
      MUSACHECK(musaStreamSynchronize(args->streams[i]));
  }

  double deltaSec = (blocking_coll == 3 ? barrierExcludedSec : tim.elapsed()) /
                    (iters * agg_iters);
  if (musaGraphLaunches >= 1)
    deltaSec = deltaSec / musaGraphLaunches;
  Allreduce(args, &deltaSec, average);

#if defined(ENABLE_MUSA_GRAPH) && (MUSART_VERSION >= 40000) // release_musa_4.0.0
  if (musaGraphLaunches >= 1) {
    // destroy musa graph
    for (int i = 0; i < args->nGpus; i++) {
      MUSACHECK(musaGraphExecDestroy(graphExec[i]));
      MUSACHECK(musaGraphDestroy(graphs[i]));
    }
  }
#endif // ENABLE_MUSA_GRAPH

  double algBw, busBw;
  args->collTest->getBw(count, wordSize(type), deltaSec, &algBw, &busBw,
                        args->nProcs * args->nThreads * args->nGpus);

  Barrier(args);

  int64_t wrongElts = 0;
  static __thread int rep = 0;
  rep++;
  if (datacheck) {
    // Initialize sendbuffs, recvbuffs and expected
    TESTCHECK(args->collTest->initData(args, type, op, root, rep, in_place));

#if defined(ENABLE_MUSA_GRAPH) && (MUSART_VERSION >= 40000) // release_musa_4.0.0
    if (musaGraphLaunches >= 1) {
      // Begin musa graph capture for data check
      for (int i = 0; i < args->nGpus; i++) {
        MUSACHECK(musaStreamBeginCapture(args->streams[i],
                                         args->nThreads > 1
                                             ? musaStreamCaptureModeThreadLocal
                                             : musaStreamCaptureModeGlobal));
      }
    }
#endif // ENABLE_MUSA_GRAPH

    // test validation in single itertion, should ideally be included into the
    // multi-iteration run
    TESTCHECK(startColl(args, type, op, root, in_place, 0));

#if defined(ENABLE_MUSA_GRAPH) && (MUSART_VERSION >= 40000) // release_musa_4.0.0
    if (musaGraphLaunches >= 1) {
      // End musa graph capture
      for (int i = 0; i < args->nGpus; i++) {
        MUSACHECK(musaStreamEndCapture(args->streams[i], graphs + i));
      }
      // Instantiate musa graph
      for (int i = 0; i < args->nGpus; i++) {
        MUSACHECK(
            musaGraphInstantiate(graphExec + i, graphs[i], NULL, NULL, 0));
      }
      // Launch musa graph
      for (int i = 0; i < args->nGpus; i++) {
        MUSACHECK(musaGraphLaunch(graphExec[i], args->streams[i]));
      }
    }
#endif // ENABLE_MUSA_GRAPH

    TESTCHECK(completeColl(args));

#if defined(ENABLE_MUSA_GRAPH) && (MUSART_VERSION >= 40000) // release_musa_4.0.0
    if (musaGraphLaunches >= 1) {
      // destroy musa graph
      for (int i = 0; i < args->nGpus; i++) {
        MUSACHECK(musaGraphExecDestroy(graphExec[i]));
        MUSACHECK(musaGraphDestroy(graphs[i]));
      }
    }
#endif // ENABLE_MUSA_GRAPH

    TESTCHECK(CheckData(args, type, op, root, in_place, &wrongElts));

    // aggregate delta from all threads and procs
    long long wrongElts1 = wrongElts;
    Allreduce(args, &wrongElts1, /*sum*/ 4);
    wrongElts = wrongElts1;
  }

  double timeUsec = (report_cputime ? cputimeSec : deltaSec) * 1.0E6;
  IterStats iterStats;
  bool haveIterStats = false;
  char timeStr[8];
  getFloatStr(timeUsec, 7, timeStr);
  if (is_main_thread)
    jsonResultBody(timeUsec, algBw, busBw, args->reportErrors, wrongElts,
                   in_place == 0);
  if (record && args->ms) {
    double* iterTimes = static_cast<double*>(calloc(iters, sizeof(double)));
    for (int iter = 0; iter < iters; ++iter) {
      for (int gpu = 0; gpu < args->nGpus; ++gpu) {
        iterTimes[iter] = std::max(
            iterTimes[iter], static_cast<double>(args->ms[gpu * iters + iter]) * 1e-3);
      }
    }
    double* allProcessTimes = NULL;
    if (args->totalProcs > 1 && is_main_thread) {
      allProcessTimes = static_cast<double*>(calloc(
          static_cast<size_t>(args->totalProcs) * iters, sizeof(double)));
    }
    GatherProcessMaxIterTimes(args, iterTimes, iters, allProcessTimes);
    if (allProcessTimes && args->totalProcs > 1)
      ReduceProcessMaxIterTimes(iterTimes, allProcessTimes, args->totalProcs, iters);
    const int summaryIters = iters - per_iter_skip;
    computeIterStats(iterTimes + per_iter_skip, summaryIters, &iterStats);
    haveIterStats = true;
    if (is_main_thread) {
      jsonWritePerIter(in_place ? "in_place_per_iter" : "out_of_place_per_iter",
                       &iterStats, iterTimes, iters, per_iter_skip,
                       allProcessTimes, args->totalProcs);
    }
    free(allProcessTimes);
    free(iterTimes);
    free(args->ms);
    args->ms = NULL;
  }
  if (use_ace && !report) {
    PRINT("    N/A      N/A      N/A    N/A");
  } else {
    char algBwStr[7], busBwStr[7];
    getFloatStr(algBw, 6, algBwStr);
    getFloatStr(busBw, 6, busBwStr);
    if (args->reportErrors) {
      PRINT("  %7s  %6s  %6s  %5g", timeStr, algBwStr, busBwStr,
            (double)wrongElts);
    } else {
      PRINT("  %7s  %6s  %6s  %5s", timeStr, algBwStr, busBwStr, "N/A");
    }
  }
  if (is_main_thread && per_iter_timing && haveIterStats) {
    double cv = iterStats.avg > 0 ? iterStats.stdev / iterStats.avg * 100.0 : 0.0;
    char minStr[8], maxStr[8], p99Str[8], cvStr[8];
    getFloatStr(iterStats.min * 1e6, 7, minStr);
    getFloatStr(iterStats.max * 1e6, 7, maxStr);
    getFloatStr(iterStats.p99 * 1e6, 7, p99Str);
    getFloatStr(cv, 7, cvStr);
    PRINT("  %7s  %7s  %7s  %7s", minStr, maxStr, p99Str, cvStr);
  }

  args->bw[0] += busBw;
  args->bw_count[0]++;
  return testSuccess;
}

void setupArgs(size_t size, mcclDataType_t type, struct threadArgs* args) {
  int nranks = args->nProcs * args->nGpus * args->nThreads;
  size_t count, sendCount, recvCount, paramCount, sendInplaceOffset,
      recvInplaceOffset;

  count = size / wordSize(type);
  args->collTest->getCollByteCount(&sendCount, &recvCount, &paramCount,
                                   &sendInplaceOffset, &recvInplaceOffset,
                                   (size_t)count, (size_t)nranks);

  args->nbytes = paramCount * wordSize(type);
  args->sendBytes = sendCount * wordSize(type);
  args->expectedBytes = recvCount * wordSize(type);
  args->sendInplaceOffset = sendInplaceOffset * wordSize(type);
  args->recvInplaceOffset = recvInplaceOffset * wordSize(type);
}

testResult_t TimeTest(struct threadArgs* args, mcclDataType_t type,
                      const char* typeName, mcclRedOp_t op, const char* opName,
                      int root, int inplace) {
  // Sync to avoid first-call timeout
  Barrier(args);

  // Add forced misalignment
  for (int i = 0; i < args->nGpus; i++) {
    args->sendbuffs[i] = (char*)args->sendbuffs[i] + unalign * wordSize(type);
    args->recvbuffs[i] = (char*)args->recvbuffs[i] + unalign * wordSize(type);
  }

  // Warm-up for large size
  setupArgs(args->maxbytes, type, args);
  for (int iter = 0; iter < warmup_iters; iter++) {
    TESTCHECK(startColl(args, type, op, root, inplace, iter));
  }
  TESTCHECK(completeColl(args));

  // Warm-up for small size
  setupArgs(args->minbytes, type, args);
  for (int iter = 0; iter < warmup_iters; iter++) {
    TESTCHECK(startColl(args, type, op, root, inplace, iter));
  }
  TESTCHECK(completeColl(args));

  // Benchmark
  long repeat = run_cycles;
  do {
    for (size_t size = args->minbytes; size <= args->maxbytes;
         size = ((args->stepfactor > 1) ? size * args->stepfactor
                                        : size + args->stepbytes)) {
      setupArgs(size, type, args);
      char rootName[100];
      sprintf(rootName, "%6i", root);
      PRINT("%12li  %12li  %8s  %6s  %6s",
            std::max(args->sendBytes, args->expectedBytes),
            args->nbytes / wordSize(type), typeName, opName, rootName);
      if (is_main_thread)
        jsonResultStart(std::max(args->sendBytes, args->expectedBytes),
                        args->nbytes / wordSize(type), typeName, opName, root);
      if (use_ace) {
        TESTCHECK(BenchTime(args, type, op, root, inplace, inplace == 0));
        TESTCHECK(BenchTime(args, type, op, root, inplace, inplace == 1));
      } else {
        TESTCHECK(BenchTime(args, type, op, root, 0));
        TESTCHECK(BenchTime(args, type, op, root, 1));
      }
      if (is_main_thread) jsonResultFinish();
      PRINT("\n");
    }
  } while (--repeat);

  // Revert forced misalignment
  for (int i = 0; i < args->nGpus; i++) {
    args->sendbuffs[i] = (char*)args->sendbuffs[i] - unalign * wordSize(type);
    args->recvbuffs[i] = (char*)args->recvbuffs[i] - unalign * wordSize(type);
  }
  return testSuccess;
}

testResult_t threadRunTests(struct threadArgs* args) {
  // Set device to the first of our GPUs. If we don't do that, some operations
  // will be done on the current GPU (by default : 0) and if the GPUs are in
  // exclusive mode those operations will fail.
  MUSACHECK(musaSetDevice(args->gpus[0]));
  TESTCHECK(mcclTestEngine.runTest(args, mcclroot, (mcclDataType_t)mccltype,
                                   test_typenames[mccltype],
                                   (mcclRedOp_t)mcclop, test_opnames[mcclop]));
  return testSuccess;
}

testResult_t threadInit(struct threadArgs* args) {
  char hostname[1024];
  getHostName(hostname, 1024);
  int nranks = args->nProcs * args->nThreads * args->nGpus;

  // set main thread again
  is_main_thread = (is_main_proc && args->thread == 0) ? 1 : 0;

  MCCLCHECK(mcclGroupStart());
  for (int i = 0; i < args->nGpus; i++) {
    int rank = args->proc * args->nThreads * args->nGpus +
        args->thread * args->nGpus + i;
    MUSACHECK(musaSetDevice(args->gpus[i]));
    if (ctaPolicy >= 0) {
      mcclConfig_t config = MCCL_CONFIG_INITIALIZER;
      config.CTAPolicy = ctaPolicy;
      MCCLCHECK(mcclCommInitRankConfig(args->comms + i, nranks, args->mcclId, rank, &config));
    } else {
      MCCLCHECK(mcclCommInitRank(args->comms + i, nranks, args->mcclId, rank));
    }
  }
  MCCLCHECK(mcclGroupEnd());

  if (local_register) MCCLCHECK(mcclGroupStart());
  for (int i = 0; i < args->nGpus; i++) {
    if (local_register == SYMMETRIC_REGISTER) {
      MCCLCHECK(mcclCommWindowRegister(args->comms[i], args->sendbuffs[i], args->maxbytes, (mcclWindow_t*)&args->sendRegHandles[i], MCCL_WIN_COLL_SYMMETRIC));
      MCCLCHECK(mcclCommWindowRegister(args->comms[i], args->recvbuffs[i], args->maxbytes, (mcclWindow_t*)&args->recvRegHandles[i], MCCL_WIN_COLL_SYMMETRIC));
    } else if (local_register == LOCAL_REGISTER) {
      MCCLCHECK(mcclCommRegister(args->comms[i], args->sendbuffs[i], args->maxbytes, &args->sendRegHandles[i]));
      MCCLCHECK(mcclCommRegister(args->comms[i], args->recvbuffs[i], args->maxbytes, &args->recvRegHandles[i]));
    }
  }
  if (local_register) MCCLCHECK(mcclGroupEnd());

  TESTCHECK(threadRunTests(args));

  if (local_register) MCCLCHECK(mcclGroupStart());
  for (int i = 0; i < args->nGpus; i++) {
    if (local_register == SYMMETRIC_REGISTER) {
      MCCLCHECK(mcclCommWindowDeregister(args->comms[i], (mcclWindow_t)args->sendRegHandles[i]));
      MCCLCHECK(mcclCommWindowDeregister(args->comms[i], (mcclWindow_t)args->recvRegHandles[i]));
    } else if (local_register == LOCAL_REGISTER) {
      MCCLCHECK(mcclCommDeregister(args->comms[i], args->sendRegHandles[i]));
      MCCLCHECK(mcclCommDeregister(args->comms[i], args->recvRegHandles[i]));
    }
  }
  if (local_register) MCCLCHECK(mcclGroupEnd());
  for (int i = 0; i < args->nGpus; i++) {
    MCCLCHECK(mcclCommDestroy(args->comms[i]));
  }
  return testSuccess;
}

void* threadLauncher(void* thread_) {
  struct testThread* thread = (struct testThread*)thread_;
  thread->ret = thread->func(&thread->args);
  return NULL;
}
testResult_t threadLaunch(struct testThread* thread) {
  pthread_create(&thread->thread, NULL, threadLauncher, thread);
  return testSuccess;
}

testResult_t AllocateBuffs(void** sendbuff, size_t sendBytes, void** recvbuff,
                           size_t recvBytes, void** expected, size_t nbytes, int use_ace) {
  nbytes += 8 * unalign;
  if (use_ace || local_register == SYMMETRIC_REGISTER) {
    /* Symmetric window registration requires MCCL-managed allocations. */
    MCCLCHECK(mcclMemAlloc(sendbuff, nbytes));
    MCCLCHECK(mcclMemAlloc(recvbuff, nbytes));
  } else {
    MUSACHECK(musaMalloc(sendbuff, nbytes));
    MUSACHECK(musaMalloc(recvbuff, nbytes));
  }
  if (datacheck)
    MUSACHECK(musaMalloc(expected, recvBytes));
  return testSuccess;
}

testResult_t run();  // Main function

int main(int argc, char* argv[]) {
  // Make sure everyline is flushed so that we see the progress of the test
  setlinebuf(stdout);

#if MCCL_VERSION_CODE >= MCCL_VERSION(2, 4, 0)
  mcclGetVersion(&test_mcclVersion);
#else
  test_mcclVersion = MCCL_VERSION_CODE;
#endif
// printf("# MCCL_VERSION_CODE=%d mcclGetVersion=%d\n", MCCL_VERSION_CODE,
// test_mcclVersion);
#if MCCL_VERSION_CODE >= MCCL_VERSION(2, 0, 0)
  test_opnum = 4;
  test_typenum = 10;
  if (MCCL_VERSION_CODE >= MCCL_VERSION(2, 10, 0) &&
      test_mcclVersion >= MCCL_VERSION(2, 10, 0)) {
    test_opnum++;  // mcclAvg
  }
  if (MCCL_VERSION_CODE >= MCCL_VERSION(2, 11, 0) &&
      test_mcclVersion >= MCCL_VERSION(2, 11, 0)) {
    test_opnum++;  // PreMulSum
  }
#endif

  // Parse args
  double parsed;
  int longindex;
  char* output_file = NULL;
  static struct option longopts[] = {
      {"nthreads", required_argument, 0, 't'},
      {"ngpus", required_argument, 0, 'g'},
      {"minbytes", required_argument, 0, 'b'},
      {"maxbytes", required_argument, 0, 'e'},
      {"stepbytes", required_argument, 0, 'i'},
      {"stepfactor", required_argument, 0, 'f'},
      {"iters", required_argument, 0, 'n'},
      {"agg_iters", required_argument, 0, 'm'},
      {"warmup_iters", required_argument, 0, 'w'},
      {"run_cycles", required_argument, 0, 'N'},
      {"parallel_init", required_argument, 0, 'p'},
      {"check", required_argument, 0, 'c'},
      {"op", required_argument, 0, 'o'},
      {"datatype", required_argument, 0, 'd'},
      {"root", required_argument, 0, 'r'},
      {"blocking", required_argument, 0, 'z'},
      {"stream_null", required_argument, 0, 'y'},
      {"timeout", required_argument, 0, 'T'},
      {"musagraph", required_argument, 0, 'G'},
      {"report_cputime", required_argument, 0, 'C'},
      {"report_timestamps", required_argument, 0, 'S'},
      {"output_file", required_argument, 0, 'J'},
      {"average", required_argument, 0, 'a'},
      {"local_register", required_argument, 0, 'R'},
      {"cta_policy", required_argument, 0, 'x'},
      {"device_implementation", required_argument, 0, 'D'},
      {"device_cta_count", required_argument, 0, 'V'},
      {"memory", required_argument, 0, 'M'},
      {"use_ace", required_argument, 0, 'A'},
      {"unalign", required_argument, 0, 'u'},
      {"per_iter_timing", required_argument, 0, 'I'},
      {"per_iter_skip", required_argument, 0, 'K'},
      {"help", no_argument, 0, 'h'},
      {}};

  while (1) {
    int c;
    c = getopt_long(argc, argv,
                    "t:g:b:e:i:f:n:m:w:N:p:I:K:c:o:d:r:z:y:T:hG:C:S:J:a:R:x:D:V:M:A:u:", longopts,
                    &longindex);

    if (c == -1)
      break;

    switch (c) {
      case 't':
        nThreads = strtol(optarg, NULL, 0);
        break;
      case 'g':
        nGpus = strtol(optarg, NULL, 0);
        break;
      case 'b':
        parsed = parsesize(optarg);
        if (parsed < 0) {
          fprintf(stderr, "invalid size specified for 'minbytes'\n");
          return -1;
        }
        minBytes = (size_t)parsed;
        break;
      case 'e':
        parsed = parsesize(optarg);
        if (parsed < 0) {
          fprintf(stderr, "invalid size specified for 'maxbytes'\n");
          return -1;
        }
        maxBytes = (size_t)parsed;
        break;
      case 'i':
        parsed = parsesize(optarg);
        if (parsed < 0) {
          fprintf(stderr, "invalid size specified for 'stepbytes'\n");
          return -1;
        }
        stepBytes = (size_t)parsed;
        break;
      case 'f':
        stepFactor = strtol(optarg, NULL, 0);
        break;
      case 'n':
        iters = (int)strtol(optarg, NULL, 0);
        break;
      case 'm':
#if MCCL_MAJOR > 2 || (MCCL_MAJOR >= 2 && MCCL_MINOR >= 2)
        agg_iters = (int)strtol(optarg, NULL, 0);
#else
        fprintf(stderr, "Option -m not supported before MCCL 2.2. Ignoring\n");
#endif
        break;
      case 'w':
        warmup_iters = (int)strtol(optarg, NULL, 0);
        break;
      case 'N':
        run_cycles = (int)strtol(optarg, NULL, 0);
        break;
      case 'c':
        datacheck = (int)strtol(optarg, NULL, 0);
        break;
      case 'p':
        parallel_init = (int)strtol(optarg, NULL, 0);
        break;
      case 'o':
        mcclop = mcclstringtoop(optarg);
        break;
      case 'd':
        mccltype = mcclstringtotype(optarg);
        break;
      case 'r':
        mcclroot = strtol(optarg, NULL, 0);
        break;
      case 'z':
        blocking_coll = strtol(optarg, NULL, 0);
        break;
      case 'y':
        streamnull = strtol(optarg, NULL, 0);
        break;
      case 'T':
        timeout = strtol(optarg, NULL, 0);
        break;
      case 'G':
#if (MCCL_MAJOR > 2 || (MCCL_MAJOR >= 2 && MCCL_MINOR >= 9)) && \
    defined(ENABLE_MUSA_GRAPH)  && MUSART_VERSION >= 40000
        musaGraphLaunches = strtol(optarg, NULL, 0);
#else
        printf(
            "Option -G (MUSA graph) not supported before MCCL 2.9 + MUSA 4.0.0. "
            "Ignoring\n");
#endif
        break;
      case 'C':
        report_cputime = strtol(optarg, NULL, 0);
        break;
      case 'S':
        report_timestamps = strtol(optarg, NULL, 0);
        break;
      case 'J':
        output_file = strdup(optarg);
        break;
      case 'a':
        average = (int)strtol(optarg, NULL, 0);
        break;
      case 'R':
        local_register = (int)strtol(optarg, NULL, 0);
        break;
      case 'x':
        ctaPolicy = (int)strtol(optarg, NULL, 0);
        break;
      case 'D':
        deviceImpl = (int)strtol(optarg, NULL, 0);
        break;
      case 'V':
        deviceCtaCount = (int)strtol(optarg, NULL, 0);
        if (deviceCtaCount <= 0 || deviceCtaCount > 128) {
          fprintf(stderr, "device_cta_count (-V) must be positive and less than 128, got %d. Using default value 16.\n", deviceCtaCount);
          deviceCtaCount = 16;
        }
        break;
      case 'M':
        memory_report = (int)strtol(optarg, NULL, 0);
        break;
      case 'A':
        use_ace = (int)strtol(optarg, NULL, 0);
        break;
      case 'u':
        unalign = (int)strtol(optarg, NULL, 0);
        break;
      case 'I':
        per_iter_timing = (int)strtol(optarg, NULL, 0);
        break;
      case 'K':
        per_iter_skip = (int)strtol(optarg, NULL, 0);
        break;
      case 'h':
      default:
        if (c != 'h')
          printf("invalid option '%c'\n", c);
        printf(
            "USAGE: %s \n\t"
            "[-t,--nthreads <num threads>] \n\t"
            "[-g,--ngpus <gpus per thread>] \n\t"
            "[-b,--minbytes <min size in bytes>] \n\t"
            "[-e,--maxbytes <max size in bytes>] \n\t"
            "[-i,--stepbytes <increment size>] \n\t"
            "[-f,--stepfactor <increment factor>] \n\t"
            "[-n,--iters <iteration count>] \n\t"
            "[-m,--agg_iters <aggregated iteration count>] \n\t"
            "[-w,--warmup_iters <warmup iteration count>] \n\t"
            "[-N,--run_cycles <cycle count>] \n\t"
            "[-p,--parallel_init <0/1>] \n\t"
            "[-c,--check <0/1>] \n\t"
#if MCCL_VERSION_CODE >= MCCL_VERSION(2, 11, 0)
            "[-o,--op <sum/prod/min/max/avg/mulsum/all>] \n\t"
#elif MCCL_VERSION_CODE >= MCCL_VERSION(2, 10, 0)
            "[-o,--op <sum/prod/min/max/avg/all>] \n\t"
#else
            "[-o,--op <sum/prod/min/max/all>] \n\t"
#endif
            "[-d,--datatype <mccltype/all>] \n\t"
            "[-r,--root <root>] \n\t"
            "[-z,--blocking <0/1/2/3>] 1=wait+barrier inner, 2=wait inner, 3=wait+barrier outer (barrier excluded from time) \n\t"
            "[-y,--stream_null <0/1>] \n\t"
            "[-T,--timeout <time in seconds>] \n\t"
            "[-G,--musagraph <num graph launches>] \n\t"
            "[-C,--report_cputime <0/1>] \n\t"
            "[-S,--report_timestamps <0/1> report timestamps] \n\t"
            "[-J,--output_file <file> write stdout to filepath] \n\t"
            "[-a,--average <0/1/2/3> report average iteration time "
            "<0=RANK0/1=AVG/2=MIN/3=MAX>] \n\t"
            "[-R,--local_register <0/1/2> enable local registration] \n\t"
            "[-x,--cta_policy <0/1/2> set communicator CTA policy] \n\t"
            "[-D,--device_implementation <implementation number>] \n\t"
            "[-V,--device_cta_count <number>] \n\t"
            "[-M,--memory <0/1> enable memory usage report] \n\t"
            "[-u,--unalign <index of first element> Misalign source and destination buffers] \n\t"
            "[-I,--per_iter_timing <0/1> per-iteration MUSA event timing (default: 0)] \n\t"
            "[-K,--per_iter_skip <count> exclude leading samples from -I summary stats; raw JSON remains complete (default: 0)] \n\t"
            "[-h,--help]\n",
            basename(argv[0]));
        return 0;
    }
  }
  if (per_iter_timing != 0 && per_iter_timing != 1) {
    fprintf(stderr, "per-iteration timing (-I) only supports 0=off or 1=on. Disabling.\n");
    per_iter_timing = 0;
  }
  if (blocking_coll < 0 || blocking_coll > 3) {
    fprintf(stderr, "blocking mode (-z) must be 0, 1, 2, or 3. Using 0.\n");
    blocking_coll = 0;
  }
  if (per_iter_timing && musaGraphLaunches >= 1) {
    fprintf(stderr, "per-iteration timing (-I) is incompatible with MUSA graph mode (-G). Disabling.\n");
    per_iter_timing = 0;
  }
  if (blocking_coll == 3 && musaGraphLaunches >= 1) {
    fprintf(stderr, "blocking mode (-z 3) is incompatible with MUSA graph mode (-G). Using -z 0.\n");
    blocking_coll = 0;
  }
  if (per_iter_skip < 0 || per_iter_skip >= iters) {
    fprintf(stderr, "per-iteration skip (-K) must be between 0 and %d. Disabling.\n", iters - 1);
    per_iter_skip = 0;
  }
  if (per_iter_skip && !per_iter_timing) {
    fprintf(stderr, "per-iteration skip (-K) requires per-iteration timing (-I 1). Disabling.\n");
    per_iter_skip = 0;
  }
  if (deviceImpl > 0) {
    fprintf(stderr, "device implementation (-D > 0) is not implemented in mccl-test yet\n");
    free(output_file);
    return -1;
  }
  if (minBytes > maxBytes) {
    fprintf(stderr,
            "invalid sizes for 'minbytes' and 'maxbytes': %llu > %llu\n",
            (unsigned long long)minBytes, (unsigned long long)maxBytes);
    free(output_file);
    return -1;
  }
#ifdef MPI_SUPPORT
  MPI_Init(&argc, &argv);
  int world_rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
#else
  int world_rank = 0;
#endif
  if (output_file && world_rank == 0)
    jsonOutputInit(output_file, argc, argv, environ);
  free(output_file);

  testResult_t result = run();
  if (result != testSuccess) {
    jsonOutputFinalize();
    char hostname[1024];
    getHostName(hostname, 1024);
    printf(" .. %s pid %d: Test failure %s:%d\n", hostname, getpid(),
           __FILE__, __LINE__);
    return result;
  }
  return 0;
}

testResult_t run() {
  int totalProcs = 1, proc = 0, mcclProcs = 1, mcclProc = 0, color = 0;
  int localRank = 0;
  char hostname[1024];
  getHostName(hostname, 1024);

#ifdef MPI_SUPPORT
  MPI_Comm_size(MPI_COMM_WORLD, &totalProcs);
  MPI_Comm_rank(MPI_COMM_WORLD, &proc);
  uint64_t hostHashs[totalProcs];
  hostHashs[proc] = getHostHash(hostname);
  MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, hostHashs, sizeof(uint64_t),
                MPI_BYTE, MPI_COMM_WORLD);
  for (int p = 0; p < totalProcs; p++) {
    if (p == proc)
      break;
    if (hostHashs[p] == hostHashs[proc])
      localRank++;
  }

  char* str = getenv("MCCL_TESTS_SPLIT_MASK");
  uint64_t mask = str ? strtoul(str, NULL, 16) : 0;
  MPI_Comm mpi_comm;
  color = proc & mask;
  MPI_Comm_split(MPI_COMM_WORLD, color, proc, &mpi_comm);
  MPI_Comm_size(mpi_comm, &mcclProcs);
  MPI_Comm_rank(mpi_comm, &mcclProc);
#endif
  is_main_thread = is_main_proc = (proc == 0) ? 1 : 0;

  PRINT(
      "# nThread %d nGpus %d minBytes %ld maxBytes %ld step: %ld(%s) warmup "
      "iters: %d iters: %d agg iters: %d validation: %d graph: %d\n",
      nThreads, nGpus, minBytes, maxBytes,
      (stepFactor > 1) ? stepFactor : stepBytes,
      (stepFactor > 1) ? "factor" : "bytes", warmup_iters, iters, agg_iters,
       datacheck, musaGraphLaunches);
  if (report_timestamps)
    PRINT("# Timestamp reporting enabled\n");
  if (local_register)
    PRINT("# Local register enabled: %d\n", local_register);
  if (ctaPolicy >= 0)
    PRINT("# CTA policy: %d\n", ctaPolicy);
  if (memory_report)
    PRINT("# Memory report enabled\n");
  if (blocking_coll == 1)
    PRINT("# Blocking Enabled: wait and barrier after each inner iteration (-m)\n");
  if (blocking_coll == 2)
    PRINT("# Blocking Enabled: wait after each inner iteration (-m), no barrier\n");
  if (blocking_coll == 3)
    PRINT("# Blocking Enabled: wait and barrier after each outer iteration (-n); time excludes barrier\n");
  if (per_iter_timing) {
    PRINT("# Per-Iteration Report: MUSA event timing; i_* uses max over process rows");
    if (per_iter_skip)
      PRINT("; summary skips first %d iterations", per_iter_skip);
    PRINT("\n");
  }
  if (parallel_init)
    PRINT(
        "# Parallel Init Enabled: threads call into McclInitRank concurrently "
        "\n");
  PRINT("#\n");

  jsonWriteConfig(nThreads, nGpus, minBytes, maxBytes, stepBytes, stepFactor,
                  warmup_iters, iters, agg_iters, datacheck, blocking_coll,
                  per_iter_timing, per_iter_skip, report_cputime);

  PRINT("# Using devices\n");
#define MAX_LINE 2048
  char line[MAX_LINE];
  int len = 0;
  size_t maxMem = ~0;
  char* envstr = getenv("MCCL_TESTS_DEVICE");
  int gpu0 = envstr ? atoi(envstr) : -1;
  for (int i = 0; i < nThreads * nGpus; i++) {
    int musaDev = (gpu0 != -1 ? gpu0 : localRank * nThreads * nGpus) + i;
    int rank = proc * nThreads * nGpus + i;
    musaDeviceProp prop;
    MUSACHECK(musaGetDeviceProperties(&prop, musaDev));
    len += snprintf(
        line + len, MAX_LINE - len,
        "#  Rank %2d Group %2d Pid %6d on %10s device %2d [0x%02x] %s\n", rank,
        color, getpid(), hostname, musaDev, prop.pciBusID, prop.name);
    maxMem = std::min(maxMem, prop.totalGlobalMem);
  }

#if MPI_SUPPORT
  char* lines = (proc == 0) ? (char*)malloc(totalProcs * MAX_LINE) : NULL;
  // Gather all output in rank order to root (0)
  MPI_Gather(line, MAX_LINE, MPI_BYTE, lines, MAX_LINE, MPI_BYTE, 0,
             MPI_COMM_WORLD);
  if (proc == 0) {
    for (int p = 0; p < totalProcs; p++)
      PRINT("%s", lines + MAX_LINE * p);
    free(lines);
  }
  MPI_Allreduce(MPI_IN_PLACE, &maxMem, 1, MPI_UNSIGNED_LONG, MPI_MIN,
                MPI_COMM_WORLD);
#else
  PRINT("%s", line);
#endif

  // We need sendbuff, recvbuff, expected (when datacheck enabled), plus 1G for
  // the rest. Keep all arithmetic unsigned and avoid underflow on small GPUs.
  size_t reserveBytes = static_cast<size_t>(1) << 30;
  size_t availableBytes = maxMem > reserveBytes ? maxMem - reserveBytes : 0;
  size_t memMaxBytes = availableBytes / (datacheck ? 3 : 2);
  if (maxBytes > memMaxBytes) {
    maxBytes = memMaxBytes;
    if (proc == 0)
      printf("#\n# Reducing maxBytes to %zu due to memory limitation\n",
             maxBytes);
  }

  mcclUniqueId mcclId;
  if (mcclProc == 0) {
    MCCLCHECK(mcclGetUniqueId(&mcclId));
  }
#ifdef MPI_SUPPORT
  MPI_Bcast(&mcclId, sizeof(mcclId), MPI_BYTE, 0, mpi_comm);
#endif
  int gpus[nGpus * nThreads];
  musaStream_t streams[nGpus * nThreads];
  void* sendbuffs[nGpus * nThreads];
  void* recvbuffs[nGpus * nThreads];
  void* expected[nGpus * nThreads];
  void* sendRegHandles[nGpus * nThreads];
  void* recvRegHandles[nGpus * nThreads];
  memset(sendRegHandles, 0, sizeof(sendRegHandles));
  memset(recvRegHandles, 0, sizeof(recvRegHandles));
  mcclWindow_t sendhandle;  // only use for ace
  mcclWindow_t recvhandle;  // only use for ace
  size_t sendBytes, recvBytes;

  mcclTestEngine.getBuffSize(&sendBytes, &recvBytes, (size_t)maxBytes,
                             (size_t)mcclProcs * nGpus * nThreads);

  
  envstr = getenv("MCCL_TESTS_DEVICE");
  gpu0 = envstr ? atoi(envstr) : -1;
  for (int i = 0; i < nGpus * nThreads; i++) {
    gpus[i] = (gpu0 != -1 ? gpu0 : localRank * nThreads * nGpus) + i;
    MUSACHECK(musaSetDevice(gpus[i]));
    TESTCHECK(AllocateBuffs(sendbuffs + i, sendBytes, recvbuffs + i, recvBytes,
                            expected + i, (size_t)maxBytes, use_ace));
    if (streamnull)
      streams[i] = NULL;
    else
      MUSACHECK(musaStreamCreateWithFlags(streams + i, musaStreamNonBlocking));
  }

  // if parallel init is not selected, use main thread to initialize MCCL
  mcclComm_t* comms =
      (mcclComm_t*)malloc(sizeof(mcclComm_t) * nThreads * nGpus);
  if (use_ace) {
    PRINT("# Using ACE mode\n");
    // check only one comm for ACE
    if (nThreads * nGpus > 1) {
      printf("ACE mode only support MPI!\n");
      exit(EXIT_FAILURE);
    }

   /* comms is already an array (mcclComm_t*), pass it directly so the
     library fills comms[0]. Register the first (and only) send buffer. */
   MCCLCHECK(mcclAceCommInitRank(comms, mcclProcs, mcclId, mcclProc));
   MCCLCHECK(mcclCommWindowRegister(comms[0], sendbuffs[0], sendBytes,
                        &sendhandle, MCCL_WIN_COLL_SYMMETRIC));
   MCCLCHECK(mcclCommWindowRegister(comms[0], recvbuffs[0], recvBytes,
                        &recvhandle, MCCL_WIN_COLL_SYMMETRIC));
  } else if (!parallel_init) {
    if (mcclProcs == 1 && ctaPolicy < 0) {
      MCCLCHECK(mcclCommInitAll(comms, nGpus * nThreads, gpus));
    } else {
      MCCLCHECK(mcclGroupStart());
      for (int i = 0; i < nGpus * nThreads; i++) {
        MUSACHECK(musaSetDevice(gpus[i]));
        if (ctaPolicy >= 0) {
          mcclConfig_t config = MCCL_CONFIG_INITIALIZER;
          config.CTAPolicy = ctaPolicy;
          MCCLCHECK(mcclCommInitRankConfig(comms + i, mcclProcs * nThreads * nGpus,
                                           mcclId, mcclProc * nThreads * nGpus + i, &config));
        } else {
          MCCLCHECK(mcclCommInitRank(comms + i, mcclProcs * nThreads * nGpus,
                                     mcclId, mcclProc * nThreads * nGpus + i));
        }
      }
      MCCLCHECK(mcclGroupEnd());
    }
    if (local_register) MCCLCHECK(mcclGroupStart());
    for (int i = 0; i < nGpus * nThreads; i++) {
      if (local_register == SYMMETRIC_REGISTER) {
        MCCLCHECK(mcclCommWindowRegister(comms[i], sendbuffs[i], maxBytes, (mcclWindow_t*)&sendRegHandles[i], MCCL_WIN_COLL_SYMMETRIC));
        MCCLCHECK(mcclCommWindowRegister(comms[i], recvbuffs[i], maxBytes, (mcclWindow_t*)&recvRegHandles[i], MCCL_WIN_COLL_SYMMETRIC));
      } else if (local_register == LOCAL_REGISTER) {
        MCCLCHECK(mcclCommRegister(comms[i], sendbuffs[i], maxBytes, &sendRegHandles[i]));
        MCCLCHECK(mcclCommRegister(comms[i], recvbuffs[i], maxBytes, &recvRegHandles[i]));
      }
    }
    if (local_register) MCCLCHECK(mcclGroupEnd());
  }

  int errors[nThreads];
  double bw[nThreads];
  double* delta;
  MUSACHECK(musaHostAlloc(&delta, sizeof(double) * nThreads * NUM_BLOCKS,
                          musaHostAllocMapped));
  int bw_count[nThreads];
  for (int t = 0; t < nThreads; t++) {
    bw[t] = 0.0;
    errors[t] = bw_count[t] = 0;
  }

  fflush(stdout);

  const char* timeStr = report_cputime ? "cputime" : "time";
  PRINT("#\n");
  if (per_iter_timing) {
    PRINT("# %10s  %12s  %8s  %6s  %6s        out-of-place (wall/CPU + device event)                         in-place (wall/CPU + device event)\n",
          "", "", "", "", "");
    PRINT("# %10s  %12s  %8s  %6s  %6s  %8s  %6s  %6s %6s  %7s %7s %7s %7s  %8s  %6s  %6s %6s  %7s %7s %7s %7s\n",
          "size", "count", "type", "redop", "root", timeStr, "algbw", "busbw", "#wrong",
          "i_min", "i_max", "i_p99", "i_cv%", timeStr, "algbw", "busbw", "#wrong",
          "i_min", "i_max", "i_p99", "i_cv%");
    PRINT("# %10s  %12s  %8s  %6s  %6s  %8s  %6s  %6s %6s  %7s %7s %7s %7s  %8s  %6s  %6s %6s  %7s %7s %7s %7s\n",
          "(B)", "(elements)", "", "", "", "(us)", "(GB/s)", "(GB/s)", "",
          "(us)", "(us)", "(us)", "(%)", "(us)", "(GB/s)", "(GB/s)", "",
          "(us)", "(us)", "(us)", "(%)");
  } else {
    PRINT("# %10s  %12s  %8s  %6s  %6s           out-of-place                       in-place\n",
          "", "", "", "", "");
    PRINT("# %10s  %12s  %8s  %6s  %6s  %8s  %6s  %6s %6s  %8s  %6s  %6s %6s\n",
          "size", "count", "type", "redop", "root", timeStr, "algbw", "busbw",
          "#wrong", timeStr, "algbw", "busbw", "#wrong");
    PRINT("# %10s  %12s  %8s  %6s  %6s  %8s  %6s  %6s %6s  %8s  %6s  %6s %6s\n",
          "(B)", "(elements)", "", "", "", "(us)", "(GB/s)", "(GB/s)", "",
          "(us)", "(GB/s)", "(GB/s)", "");
  }

  
  struct testThread threads[nThreads];
  memset(threads, 0, sizeof(struct testThread) * nThreads);

  for (int t = nThreads - 1; t >= 0; t--) {
    threads[t].args.minbytes = minBytes;
    threads[t].args.maxbytes = maxBytes;
    threads[t].args.stepbytes = stepBytes;
    threads[t].args.stepfactor = stepFactor;
    threads[t].args.localRank = localRank;

    threads[t].args.totalProcs = totalProcs;
    threads[t].args.nProcs = mcclProcs;
    threads[t].args.proc = mcclProc;
    threads[t].args.nThreads = nThreads;
    threads[t].args.thread = t;
    threads[t].args.nGpus = nGpus;
    threads[t].args.gpus = gpus + t * nGpus;
    threads[t].args.sendbuffs = sendbuffs + t * nGpus;
    threads[t].args.recvbuffs = recvbuffs + t * nGpus;
    threads[t].args.expected = expected + t * nGpus;
    threads[t].args.mcclId = mcclId;
    threads[t].args.comms = comms + t * nGpus;
    threads[t].args.streams = streams + t * nGpus;
    threads[t].args.sendRegHandles = sendRegHandles + t * nGpus;
    threads[t].args.recvRegHandles = recvRegHandles + t * nGpus;

    threads[t].args.errors = errors + t;
    threads[t].args.bw = bw + t;
    threads[t].args.bw_count = bw_count + t;

    threads[t].args.reportErrors = datacheck;
    threads[t].args.use_ace = use_ace;

    threads[t].func = parallel_init ? threadInit : threadRunTests;
    if (t) {
      TESTCHECK(threadLaunch(threads + t));
    } else {
      TESTCHECK(threads[t].func(&threads[t].args));
    } 
  }

  // Wait for other threads and accumulate stats and errors
  for (int t = nThreads - 1; t >= 0; t--) {
    if (t)
      pthread_join(threads[t].thread, NULL);
    TESTCHECK(threads[t].ret);
    if (t) {
      errors[0] += errors[t];
      bw[0] += bw[t];
      bw_count[0] += bw_count[t];
    }
  }

#ifdef MPI_SUPPORT
  MPI_Allreduce(MPI_IN_PLACE, &errors[0], 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif

  if (use_ace) {
    MCCLCHECK(mcclCommWindowDeregister(comms[0], sendhandle));
    MCCLCHECK(mcclCommWindowDeregister(comms[0], recvhandle));
  }
  if (!parallel_init) {
    if (local_register) MCCLCHECK(mcclGroupStart());
    for (int i = 0; i < nGpus * nThreads; ++i) {
      if (local_register == SYMMETRIC_REGISTER) {
        MCCLCHECK(mcclCommWindowDeregister(comms[i], (mcclWindow_t)sendRegHandles[i]));
        MCCLCHECK(mcclCommWindowDeregister(comms[i], (mcclWindow_t)recvRegHandles[i]));
      } else if (local_register == LOCAL_REGISTER) {
        MCCLCHECK(mcclCommDeregister(comms[i], sendRegHandles[i]));
        MCCLCHECK(mcclCommDeregister(comms[i], recvRegHandles[i]));
      }
    }
    if (local_register) MCCLCHECK(mcclGroupEnd());
    for (int i = 0; i < nGpus * nThreads; ++i) {
      MCCLCHECK(mcclCommDestroy(comms[i]));
    }
    free(comms);
  }

  // Free off MUSA/MCCL allocated memory
  if (!use_ace) {
    for (int i = 0; i < nGpus * nThreads; i++) {
      if (local_register == SYMMETRIC_REGISTER) {
        if (sendbuffs[i])
          MCCLCHECK(mcclMemFree(sendbuffs[i]));
        if (recvbuffs[i])
          MCCLCHECK(mcclMemFree(recvbuffs[i]));
      } else {
        if (sendbuffs[i])
          MUSACHECK(musaFree((char*)sendbuffs[i]));
        if (recvbuffs[i])
          MUSACHECK(musaFree((char*)recvbuffs[i]));
      }
      if (datacheck)
        MUSACHECK(musaFree(expected[i]));
    }
  } else {
    MCCLCHECK(mcclMemFree(sendbuffs[0]));
    MCCLCHECK(mcclMemFree(recvbuffs[0]));
  }

  MUSACHECK(musaFreeHost(delta));

  envstr = getenv("MCCL_TESTS_MIN_BW");
  double check_avg_bw = envstr ? atof(envstr) : -1;
  bw[0] /= bw_count[0];

  PRINT("# Out of bounds values : %d %s\n", errors[0],
        errors[0] ? "FAILED" : "OK");
  PRINT("# Avg bus bandwidth    : %g %s\n", bw[0],
        check_avg_bw == -1 ? ""
                           : (bw[0] < check_avg_bw * (0.9) ? "FAILED" : "OK"));
  PRINT("#\n");
#ifdef MPI_SUPPORT
  MPI_Finalize();
#endif

  PRINT("%s\n", mcclGetLastError(NULL));
  jsonWriteSummary(errors[0], bw[0], check_avg_bw);
  jsonOutputFinalize();

  // 'musa-memcheck --leak-check full' requires this
  musaDeviceReset();

  if (errors[0] || bw[0] < check_avg_bw * (0.9))
    exit(EXIT_FAILURE);
  else
    exit(EXIT_SUCCESS);
}
