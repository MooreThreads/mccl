/*************************************************************************
 * Copyright (c) 2016-2022, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "musa_runtime.h"
#include "common.h"

#define ALIGN 4

void HyperCubeGetCollByteCount(size_t* sendcount, size_t* recvcount,
                               size_t* paramcount, size_t* sendInplaceOffset,
                               size_t* recvInplaceOffset, size_t count,
                               int nranks) {
  size_t base = (count / (ALIGN * nranks)) * ALIGN;
  *sendcount = base;
  *recvcount = base * nranks;
  *sendInplaceOffset = base;
  *recvInplaceOffset = 0;
  *paramcount = base;
}

testResult_t HyperCubeInitData(struct threadArgs* args, mcclDataType_t type,
                               mcclRedOp_t op, int root, int rep,
                               int in_place) {
  size_t sendcount = args->sendBytes / wordSize(type);
  size_t recvcount = args->expectedBytes / wordSize(type);
  int nranks = args->nProcs * args->nThreads * args->nGpus;

  for (int i = 0; i < args->nGpus; i++) {
    MUSACHECK(musaSetDevice(args->gpus[i]));
    int rank = ((args->proc * args->nThreads + args->thread) * args->nGpus + i);
    MUSACHECK(musaMemset(args->recvbuffs[i], 0, args->expectedBytes));
    void* data = in_place ? ((char*)args->recvbuffs[i]) + rank * args->sendBytes
                          : args->sendbuffs[i];
    TESTCHECK(
        InitData(data, sendcount, 0, type, mcclSum, 33 * rep + rank, 1, 0));
    for (int j = 0; j < nranks; j++) {
      TESTCHECK(InitData((char*)args->expected[i] + args->sendBytes * j,
                         sendcount, 0, type, mcclSum, 33 * rep + j, 1, 0));
    }
    MUSACHECK(musaDeviceSynchronize());
  }
  return testSuccess;
}

void HyperCubeGetBw(size_t count, size_t typesize, double sec, double* algBw,
                    double* busBw, int nranks) {
  double baseBw = (double)(count * typesize * (nranks - 1)) / 1.0E9 / sec;

  *algBw = baseBw;
  double factor = 1;
  *busBw = baseBw * factor;
}

testResult_t HyperCubeRunColl(void* sendbuff, void* recvbuff, size_t count,
                              mcclDataType_t type, mcclRedOp_t op, int root,
                              mcclComm_t comm, musaStream_t stream) {
  char* sbuff = (char*)sendbuff;
  char* rbuff = (char*)recvbuff;
  int nRanks;
  MCCLCHECK(mcclCommCount(comm, &nRanks));
  int rank;
  MCCLCHECK(mcclCommUserRank(comm, &rank));
  size_t rankSize = count * wordSize(type);

  if (rbuff + rank * rankSize != sbuff)
    MUSACHECK(musaMemcpyAsync(rbuff + rank * rankSize, sbuff, rankSize,
                              musaMemcpyDeviceToDevice, stream));

  // Hypercube AllGather
  for (int mask = 1; mask < nRanks; mask <<= 1) {
    MCCLCHECK(mcclGroupStart());
    int s = rank & ~(mask - 1);
    int r = s ^ mask;
    MCCLCHECK(mcclSend(rbuff + s * rankSize, count * mask, type, rank ^ mask,
                       comm, stream));
    MCCLCHECK(mcclRecv(rbuff + r * rankSize, count * mask, type, rank ^ mask,
                       comm, stream));
    MCCLCHECK(mcclGroupEnd());
  }
  return testSuccess;
}

struct testColl hyperCubeTest = {"HyperCube", HyperCubeGetCollByteCount,
                                 HyperCubeInitData, HyperCubeGetBw,
                                 HyperCubeRunColl};

void HyperCubeGetBuffSize(size_t* sendcount, size_t* recvcount, size_t count,
                          int nranks) {
  size_t paramcount, sendInplaceOffset, recvInplaceOffset;
  HyperCubeGetCollByteCount(sendcount, recvcount, &paramcount,
                            &sendInplaceOffset, &recvInplaceOffset, count,
                            nranks);
}

testResult_t HyperCubeRunTest(struct threadArgs* args, int root,
                              mcclDataType_t type, const char* typeName,
                              mcclRedOp_t op, const char* opName) {
  args->collTest = &hyperCubeTest;
  mcclDataType_t* run_types;
  const char** run_typenames;
  int type_count;

  if ((int)type != -1) {
    type_count = 1;
    run_types = &type;
    run_typenames = &typeName;
  } else {
    type_count = test_typenum;
    run_types = test_types;
    run_typenames = test_typenames;
  }

  // Check if this is a power of 2
  int nRanks = args->nProcs * args->nThreads * args->nGpus;
  if (nRanks && !(nRanks & (nRanks - 1))) {
    for (int i = 0; i < type_count; i++) {
      TESTCHECK(TimeTest(args, run_types[i], run_typenames[i], (mcclRedOp_t)0,
                         "", -1));
    }
  } else {
    printf("nRanks %d is not a power of 2, skipping\n", nRanks);
  }

  return testSuccess;
}

struct testEngine hyperCubeEngine = {HyperCubeGetBuffSize, HyperCubeRunTest};

struct testEngine mcclTestEngine = hyperCubeEngine;
