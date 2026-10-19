/*************************************************************************
 * Copyright (c) 2016-2022, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "musa_runtime.h"
#include "common.h"

void AlltoAllGetCollByteCount(size_t* sendcount, size_t* recvcount,
                              size_t* paramcount, size_t* sendInplaceOffset,
                              size_t* recvInplaceOffset, size_t count,
                              int nranks) {
  *sendcount = (count / nranks) * nranks;
  *recvcount = (count / nranks) * nranks;
  *sendInplaceOffset = 0;
  *recvInplaceOffset = 0;
  *paramcount = count / nranks;
}

testResult_t AlltoAllInitData(struct threadArgs* args, mcclDataType_t type,
                              mcclRedOp_t op, int root, int rep, int in_place) {
  size_t sendcount = args->sendBytes / wordSize(type);
  size_t recvcount = args->expectedBytes / wordSize(type);
  int nranks = args->nProcs * args->nThreads * args->nGpus;

  for (int i = 0; i < args->nGpus; i++) {
    MUSACHECK(musaSetDevice(args->gpus[i]));
    int rank = ((args->proc * args->nThreads + args->thread) * args->nGpus + i);
    MUSACHECK(musaMemset(args->recvbuffs[i], 0, args->expectedBytes));
    void* data = in_place ? args->recvbuffs[i] : args->sendbuffs[i];
    TESTCHECK(
        InitData(data, sendcount, 0, type, mcclSum, 33 * rep + rank, 1, 0));
    for (int j = 0; j < nranks; j++) {
      size_t partcount = sendcount / nranks;
      TESTCHECK(InitData(
          (char*)args->expected[i] + j * partcount * wordSize(type), partcount,
          rank * partcount, type, mcclSum, 33 * rep + j, 1, 0));
    }
    MUSACHECK(musaDeviceSynchronize());
  }
  // We don't support in-place alltoall
  args->reportErrors = in_place ? 0 : 1;
  return testSuccess;
}

void AlltoAllGetBw(size_t count, size_t typesize, double sec, double* algBw,
                   double* busBw, int nranks) {
  double baseBw = (double)(count * nranks * typesize) / 1.0E9 / sec;

  *algBw = baseBw;
  double factor = ((double)(nranks - 1)) / ((double)(nranks));
  *busBw = baseBw * factor;
}

testResult_t AlltoAllRunColl(void* sendbuff, void* recvbuff, size_t count,
                             mcclDataType_t type, mcclRedOp_t op, int root,
                             mcclComm_t comm, musaStream_t stream) {
  // MCCL all-to-all does not support in-place operation.
  // The common benchmark invokes an in-place pass for every collective.
  if (sendbuff == recvbuff)
    return testSuccess;

  MCCLCHECK(mcclAlltoAll(sendbuff, recvbuff, count, type, comm, stream));
  return testSuccess;
}

struct testColl alltoAllTest = {"AlltoAll", AlltoAllGetCollByteCount,
                                AlltoAllInitData, AlltoAllGetBw,
                                AlltoAllRunColl};

void AlltoAllGetBuffSize(size_t* sendcount, size_t* recvcount, size_t count,
                         int nranks) {
  size_t paramcount, sendInplaceOffset, recvInplaceOffset;
  AlltoAllGetCollByteCount(sendcount, recvcount, &paramcount,
                           &sendInplaceOffset, &recvInplaceOffset, count,
                           nranks);
}

testResult_t AlltoAllRunTest(struct threadArgs* args, int root,
                             mcclDataType_t type, const char* typeName,
                             mcclRedOp_t op, const char* opName) {
  args->collTest = &alltoAllTest;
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

  for (int i = 0; i < type_count; i++) {
    TESTCHECK(TimeTest(args, run_types[i], run_typenames[i], (mcclRedOp_t)0,
                       "none", -1));
  }
  return testSuccess;
}

struct testEngine alltoAllEngine = {AlltoAllGetBuffSize, AlltoAllRunTest};

struct testEngine mcclTestEngine = alltoAllEngine;
