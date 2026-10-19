/*************************************************************************
 * Copyright (c) 2015-2022, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "musa_runtime.h"
#include "common.h"

void BroadcastGetCollByteCount(size_t* sendcount, size_t* recvcount,
                               size_t* paramcount, size_t* sendInplaceOffset,
                               size_t* recvInplaceOffset, size_t count,
                               int nranks) {
  *sendcount = count;
  *recvcount = count;
  *sendInplaceOffset = 0;
  *recvInplaceOffset = 0;
  *paramcount = *sendcount;
}

testResult_t BroadcastInitData(struct threadArgs* args, mcclDataType_t type,
                               mcclRedOp_t op, int root, int rep,
                               int in_place) {
  size_t sendcount = args->sendBytes / wordSize(type);
  size_t recvcount = args->expectedBytes / wordSize(type);

  for (int i = 0; i < args->nGpus; i++) {
    MUSACHECK(musaSetDevice(args->gpus[i]));
    int rank = ((args->proc * args->nThreads + args->thread) * args->nGpus + i);
    MUSACHECK(musaMemset(args->recvbuffs[i], 0, args->expectedBytes));
    void* data = in_place ? args->recvbuffs[i] : args->sendbuffs[i];
    if (rank == root)
      TESTCHECK(InitData(data, sendcount, 0, type, mcclSum, rep, 1, 0));
    TESTCHECK(
        InitData(args->expected[i], recvcount, 0, type, mcclSum, rep, 1, 0));
    MUSACHECK(musaDeviceSynchronize());
  }
  return testSuccess;
}

void BroadcastGetBw(size_t count, size_t typesize, double sec, double* algBw,
                    double* busBw, int nranks) {
  double baseBw = (double)(count * typesize) / 1.0E9 / sec;

  *algBw = baseBw;
  double factor = 1;
  *busBw = baseBw * factor;
}

testResult_t BroadcastRunColl(void* sendbuff, void* recvbuff, size_t count,
                              mcclDataType_t type, mcclRedOp_t op, int root,
                              mcclComm_t comm, musaStream_t stream) {
  int rank;
  MCCLCHECK(mcclCommUserRank(comm, &rank));
#if MCCL_MAJOR >= 2 && MCCL_MINOR >= 2
  MCCLCHECK(mcclBroadcast(sendbuff, recvbuff, count, type, root, comm, stream));
#else
  if (rank == root) {
    MCCLCHECK(mcclBcast(sendbuff, count, type, root, comm, stream));
  } else {
    MCCLCHECK(mcclBcast(recvbuff, count, type, root, comm, stream));
  }
#endif
  return testSuccess;
}

struct testColl broadcastTest = {"Broadcast", BroadcastGetCollByteCount,
                                 BroadcastInitData, BroadcastGetBw,
                                 BroadcastRunColl};

void BroadcastGetBuffSize(size_t* sendcount, size_t* recvcount, size_t count,
                          int nranks) {
  size_t paramcount, sendInplaceOffset, recvInplaceOffset;
  BroadcastGetCollByteCount(sendcount, recvcount, &paramcount,
                            &sendInplaceOffset, &recvInplaceOffset, count,
                            nranks);
}

testResult_t BroadcastRunTest(struct threadArgs* args, int root,
                              mcclDataType_t type, const char* typeName,
                              mcclRedOp_t op, const char* opName) {
  args->collTest = &broadcastTest;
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

struct testEngine broadcastEngine = {BroadcastGetBuffSize, BroadcastRunTest};

struct testEngine mcclTestEngine = broadcastEngine;
