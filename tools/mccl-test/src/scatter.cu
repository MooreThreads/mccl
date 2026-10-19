/*************************************************************************
 * Copyright (c) 2016-2022, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "musa_runtime.h"
#include "common.h"

void ScatterGetCollByteCount(size_t* sendcount, size_t* recvcount,
                             size_t* paramcount, size_t* sendInplaceOffset,
                             size_t* recvInplaceOffset, size_t count,
                             int nranks) {
  *sendcount = (count / nranks) * nranks;
  *recvcount = count / nranks;
  *sendInplaceOffset = 0;
  *recvInplaceOffset = count / nranks;
  *paramcount = count / nranks;
}

testResult_t ScatterInitData(struct threadArgs* args, mcclDataType_t type,
                             mcclRedOp_t op, int root, int rep, int in_place) {
  size_t sendcount = args->sendBytes / wordSize(type);
  size_t recvcount = args->expectedBytes / wordSize(type);

  for (int i = 0; i < args->nGpus; i++) {
    MUSACHECK(musaSetDevice(args->gpus[i]));
    int rank = ((args->proc * args->nThreads + args->thread) * args->nGpus + i);
    MUSACHECK(musaMemset(args->recvbuffs[i], 0, args->expectedBytes));
    void* data = in_place ? args->recvbuffs[i] : args->sendbuffs[i];
    if (rank == root)
      TESTCHECK(InitData(data, sendcount, 0, type, mcclSum, rep, 1, 0));
    TESTCHECK(InitData(args->expected[i], recvcount, rank * recvcount, type,
                       mcclSum, rep, 1, 0));
    MUSACHECK(musaDeviceSynchronize());
  }
  return testSuccess;
}

void ScatterGetBw(size_t count, size_t typesize, double sec, double* algBw,
                  double* busBw, int nranks) {
  double baseBw = (double)(count * nranks * typesize) / 1.0E9 / sec;

  *algBw = baseBw;
  double factor = ((double)(nranks - 1)) / ((double)(nranks));
  *busBw = baseBw * factor;
}

testResult_t ScatterRunColl(void* sendbuff, void* recvbuff, size_t count,
                            mcclDataType_t type, mcclRedOp_t op, int root,
                            mcclComm_t comm, musaStream_t stream) {
  MCCLCHECK(mcclScatter(sendbuff, recvbuff, count, type, root, comm, stream));
  return testSuccess;
}

struct testColl scatterTest = {"Scatter", ScatterGetCollByteCount,
                               ScatterInitData, ScatterGetBw, ScatterRunColl};

void ScatterGetBuffSize(size_t* sendcount, size_t* recvcount, size_t count,
                        int nranks) {
  size_t paramcount, sendInplaceOffset, recvInplaceOffset;
  ScatterGetCollByteCount(sendcount, recvcount, &paramcount, &sendInplaceOffset,
                          &recvInplaceOffset, count, nranks);
}

testResult_t ScatterRunTest(struct threadArgs* args, int root,
                            mcclDataType_t type, const char* typeName,
                            mcclRedOp_t op, const char* opName) {
  args->collTest = &scatterTest;
  mcclDataType_t* run_types;
  const char** run_typenames;
  int type_count;
  int begin_root, end_root;

  if ((int)type != -1) {
    type_count = 1;
    run_types = &type;
    run_typenames = &typeName;
  } else {
    type_count = test_typenum;
    run_types = test_types;
    run_typenames = test_typenames;
  }

  if (root != -1) {
    begin_root = end_root = root;
  } else {
    begin_root = 0;
    end_root = args->nProcs * args->nThreads * args->nGpus - 1;
  }

  for (int i = 0; i < type_count; i++) {
    for (int j = begin_root; j <= end_root; j++) {
      TESTCHECK(TimeTest(args, run_types[i], run_typenames[i], (mcclRedOp_t)0,
                         "none", j));
    }
  }
  return testSuccess;
}

struct testEngine scatterEngine = {ScatterGetBuffSize, ScatterRunTest};

struct testEngine mcclTestEngine = scatterEngine;
