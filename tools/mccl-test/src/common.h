/*************************************************************************
 * Copyright (c) 2016-2022, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
#ifndef __COMMON_H__
#define __COMMON_H__

#include "mccl.h"
#include <stdio.h>
#include <cstdint>
#include <iostream>
#include <algorithm>
#ifdef MPI_SUPPORT
#include "mpi.h"
#endif
#include <pthread.h>
#include "mccl1_compat.h"
#include "timer.h"

// For mccl.h < 2.13 since we define a weak fallback
extern "C" char const* mcclGetLastError(mcclComm_t comm);

#define MUSACHECK(cmd)                                                 \
  do {                                                                 \
    musaError_t err = cmd;                                             \
    if (err != musaSuccess) {                                          \
      char hostname[1024];                                             \
      getHostName(hostname, 1024);                                     \
      printf("%s: Test MUSA failure %s:%d '%s'\n", hostname, __FILE__, \
             __LINE__, musaGetErrorString(err));                       \
      return testMusaError;                                            \
    }                                                                  \
  } while (0)

#if MCCL_VERSION_CODE >= MCCL_VERSION(2, 13, 0)
#define MCCLCHECK(cmd)                                           \
  do {                                                           \
    mcclResult_t res = cmd;                                      \
    if (res != mcclSuccess) {                                    \
      char hostname[1024];                                       \
      getHostName(hostname, 1024);                               \
      printf(                                                    \
          "%s: Test MCCL failure %s:%d "                         \
          "'%s / %s'\n",                                         \
          hostname, __FILE__, __LINE__, mcclGetErrorString(res), \
          mcclGetLastError(NULL));                               \
      return testMcclError;                                      \
    }                                                            \
  } while (0)
#else
#define MCCLCHECK(cmd)                                                 \
  do {                                                                 \
    mcclResult_t res = cmd;                                            \
    if (res != mcclSuccess) {                                          \
      char hostname[1024];                                             \
      getHostName(hostname, 1024);                                     \
      printf("%s: Test MCCL failure %s:%d '%s'\n", hostname, __FILE__, \
             __LINE__, mcclGetErrorString(res));                       \
      return testMcclError;                                            \
    }                                                                  \
  } while (0)
#endif

typedef enum {
  testSuccess = 0,
  testInternalError = 1,
  testMusaError = 2,
  testMcclError = 3,
  testTimeout = 4,
  testNumResults = 5
} testResult_t;

// Relay errors up and trace
#define TESTCHECK(cmd)                                                  \
  do {                                                                  \
    testResult_t r = cmd;                                               \
    if (r != testSuccess) {                                             \
      char hostname[1024];                                              \
      getHostName(hostname, 1024);                                      \
      printf(" .. %s pid %d: Test failure %s:%d\n", hostname, getpid(), \
             __FILE__, __LINE__);                                       \
      return r;                                                         \
    }                                                                   \
  } while (0)

struct testColl {
  const char name[20];
  void (*getCollByteCount)(size_t* sendcount, size_t* recvcount,
                           size_t* paramcount, size_t* sendInplaceOffset,
                           size_t* recvInplaceOffset, size_t count, int nranks);
  testResult_t (*initData)(struct threadArgs* args, mcclDataType_t type,
                           mcclRedOp_t op, int root, int rep, int in_place);
  void (*getBw)(size_t count, size_t typesize, double sec, double* algBw,
                double* busBw, int nranks);
  testResult_t (*runColl)(void* sendbuff, void* recvbuff, size_t count,
                          mcclDataType_t type, mcclRedOp_t op, int root,
                          mcclComm_t comm, musaStream_t stream);
};
extern struct testColl allReduceTest;
extern struct testColl allGatherTest;
extern struct testColl reduceScatterTest;
extern struct testColl broadcastTest;
extern struct testColl reduceTest;
extern struct testColl alltoAllTest;
extern struct testColl alltoAllvTest;

struct testEngine {
  void (*getBuffSize)(size_t* sendcount, size_t* recvcount, size_t count,
                      int nranks);
  testResult_t (*runTest)(struct threadArgs* args, int root,
                          mcclDataType_t type, const char* typeName,
                          mcclRedOp_t op, const char* opName);
};

extern struct testEngine mcclTestEngine;

struct threadArgs {
  size_t nbytes;
  size_t minbytes;
  size_t maxbytes;
  size_t stepbytes;
  size_t stepfactor;

  int totalProcs;
  int nProcs;
  int proc;
  int nThreads;
  int thread;
  int nGpus;
  int* gpus;
  int localRank;
  void** sendbuffs;
  size_t sendBytes;
  size_t sendInplaceOffset;
  void** recvbuffs;
  size_t recvInplaceOffset;
  mcclUniqueId mcclId;
  mcclComm_t* comms;
  musaStream_t* streams;
  musaEvent_t* events;
  float* ms;
  void** sendRegHandles;
  void** recvRegHandles;

  void** expected;
  size_t expectedBytes;
  int* errors;
  double* bw;
  int* bw_count;

  int reportErrors;
  int use_ace;

  struct testColl* collTest;
};

typedef testResult_t (*threadFunc_t)(struct threadArgs* args);
struct testThread {
  pthread_t thread;
  threadFunc_t func;
  struct threadArgs args;
  testResult_t ret;
};

struct IterStats {
  double min, max, avg, p50, p95, p99, stdev;
};

extern void computeIterStats(const double* times, int n,
                              struct IterStats* stats);
extern void getFloatStr(double value, int width, char* str);

// Provided by common.mu
extern void Barrier(struct threadArgs* args);
extern testResult_t TimeTest(struct threadArgs* args, mcclDataType_t type,
                             const char* typeName, mcclRedOp_t op,
                             const char* opName, int root, int inplace = 0);
extern testResult_t InitDataReduce(void* data, const size_t count,
                                   const size_t offset, mcclDataType_t type,
                                   mcclRedOp_t op, const uint64_t seed,
                                   const int nranks);
extern testResult_t InitData(void* data, const size_t count, size_t offset,
                             mcclDataType_t type, mcclRedOp_t op,
                             const uint64_t seed, const int nranks,
                             const int rank);
extern void AllocateBuffs(void** sendbuff, void** recvbuff, void** expected,
                          void** expectedHost, size_t nbytes, int nranks, int use_ace);

#include <unistd.h>

static void getHostName(char* hostname, int maxlen) {
  gethostname(hostname, maxlen);
  for (int i = 0; i < maxlen; i++) {
    if (hostname[i] == '.') {
      hostname[i] = '\0';
      return;
    }
  }
}

#include <stdint.h>

static uint64_t getHash(const char* string, size_t n) {
  // Based on DJB2a, result = result * 33 ^ char
  uint64_t result = 5381;
  for (size_t c = 0; c < n; c++) {
    result = ((result << 5) + result) ^ string[c];
  }
  return result;
}

/* Generate a hash of the unique identifying string for this host
 * that will be unique for both bare-metal and container instances
 * Equivalent of a hash of;
 *
 * $(hostname)$(cat /proc/sys/kernel/random/boot_id)
 *
 */
#define HOSTID_FILE "/proc/sys/kernel/random/boot_id"
static uint64_t getHostHash(const char* hostname) {
  char hostHash[1024];

  // Fall back is the hostname if something fails
  (void)strncpy(hostHash, hostname, sizeof(hostHash));
  int offset = strlen(hostHash);

  FILE* file = fopen(HOSTID_FILE, "r");
  if (file != NULL) {
    char* p;
    if (fscanf(file, "%ms", &p) == 1) {
      strncpy(hostHash + offset, p, sizeof(hostHash) - offset - 1);
      free(p);
    }
  }
  fclose(file);

  // Make sure the string is terminated
  hostHash[sizeof(hostHash) - 1] = '\0';

  return getHash(hostHash, strlen(hostHash));
}

static size_t wordSize(mcclDataType_t type) {
  switch (type) {
    case mcclChar:
#if MARCH_TYPE >= 310
    case mcclFloat8e4m3:
    case mcclFloat8e5m2:
#endif
#if MCCL_MAJOR >= 2
    // case mcclInt8:
    case mcclUint8:
#endif
      return 1;
    case mcclHalf:
    #if MARCH_TYPE >= 220
    case mcclBfloat16:
    #endif
      // case mcclFloat16:
      return 2;
    case mcclInt:
    case mcclFloat:
#if MCCL_MAJOR >= 2
    // case mcclInt32:
    case mcclUint32:
      // case mcclFloat32:
#endif
      return 4;
    case mcclInt64:
    case mcclUint64:
    case mcclDouble:
      // case mcclFloat64:
      return 8;
    default:
      return 0;
  }
}

extern int test_mcclVersion;  // init'd with mcclGetVersion()
constexpr int test_opNumMax =
    (int)mcclNumOps + (MCCL_VERSION_CODE >= MCCL_VERSION(2, 11, 0) ? 1 : 0);
extern int test_opnum;
extern int test_typenum;
extern mcclDataType_t test_types[mcclNumTypes];
extern const char* test_typenames[mcclNumTypes];
extern mcclRedOp_t test_ops[];
extern const char* test_opnames[];

static int mcclstringtotype(char* str) {

  for (int t = 0; t < mcclNumTypes; t++) {
    if (strcmp(str, test_typenames[t]) == 0) {
      return t;
    }
  }
  if (strcmp(str, "all") == 0) {
    return -1;
  }
  printf("invalid type %s, defaulting to %s .. \n", str,
         test_typenames[mcclFloat]);
  return mcclBfloat16;
  return mcclFloat;
}

static int mcclstringtoop(char* str) {
  for (int o = 0; o < test_opnum; o++) {
    if (strcmp(str, test_opnames[o]) == 0) {
      return o;
    }
  }
  if (strcmp(str, "all") == 0) {
    return -1;
  }
  printf("invalid op %s, defaulting to %s .. \n", str, test_opnames[mcclSum]);
  return mcclSum;
}

extern int is_main_proc;
extern thread_local int is_main_thread;
#define PRINT         \
  if (is_main_thread) \
  printf

#endif
