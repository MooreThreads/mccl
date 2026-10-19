/*************************************************************************
 * Copyright (c) 2016-2022, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "musa_runtime.h"
#include "common.h"

void SendRecvGetCollByteCount(size_t* sendcount, size_t* recvcount,
                              size_t* paramcount, size_t* sendInplaceOffset,
                              size_t* recvInplaceOffset, size_t count,
                              int nranks) {
  *sendcount = count;
  *recvcount = count;
  *sendInplaceOffset = 0;
  *recvInplaceOffset = 0;
  *paramcount = *sendcount;
}

testResult_t SendRecvInitData(struct threadArgs* args, mcclDataType_t type,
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
        InitData(data, sendcount, rank * sendcount, type, mcclSum, rep, 1, 0));
    int peer = (rank - 1 + nranks) % nranks;
    TESTCHECK(InitData(args->expected[i], recvcount, peer * recvcount, type,
                       mcclSum, rep, 1, 0));
    MUSACHECK(musaDeviceSynchronize());
  }
  // We don't support in-place sendrecv
  args->reportErrors = in_place ? 0 : 1;
  return testSuccess;
}

void SendRecvGetBw(size_t count, size_t typesize, double sec, double* algBw,
                   double* busBw, int nranks) {
  double baseBw = (double)(count * typesize) / 1.0E9 / sec;

  *algBw = baseBw;
  double factor = 1;
  *busBw = baseBw * factor;
}

testResult_t SendRecvRunColl(void* sendbuff, void* recvbuff, size_t count,
                             mcclDataType_t type, mcclRedOp_t op, int root,
                             mcclComm_t comm, musaStream_t stream) {
  int nRanks;
  MCCLCHECK(mcclCommCount(comm, &nRanks));
  int rank;
  MCCLCHECK(mcclCommUserRank(comm, &rank));
  int recvPeer = (rank - 1 + nRanks) % nRanks;
  int sendPeer = (rank + 1) % nRanks;

  MCCLCHECK(mcclGroupStart());
  MCCLCHECK(mcclSend(sendbuff, count, type, sendPeer, comm, stream));
  MCCLCHECK(mcclRecv(recvbuff, count, type, recvPeer, comm, stream));
  MCCLCHECK(mcclGroupEnd());
  return testSuccess;
}

struct testColl sendRecvTest = {"SendRecv", SendRecvGetCollByteCount,
                                SendRecvInitData, SendRecvGetBw,
                                SendRecvRunColl};

void SendRecvGetBuffSize(size_t* sendcount, size_t* recvcount, size_t count,
                         int nranks) {
  size_t paramcount, sendInplaceOffset, recvInplaceOffset;
  SendRecvGetCollByteCount(sendcount, recvcount, &paramcount,
                           &sendInplaceOffset, &recvInplaceOffset, count,
                           nranks);
}

testResult_t SendRecvRunTest(struct threadArgs* args, int root,
                             mcclDataType_t type, const char* typeName,
                             mcclRedOp_t op, const char* opName) {
  args->collTest = &sendRecvTest;
  mcclDataType_t* run_types;
  mcclRedOp_t* run_ops;
  const char **run_typenames, **run_opnames;
  int type_count, op_count;

  if ((int)type != -1) {
    type_count = 1;
    run_types = &type;
    run_typenames = &typeName;
  } else {
    type_count = test_typenum;
    run_types = test_types;
    run_typenames = test_typenames;
  }

  if ((int)op != -1) {
    op_count = 1;
    run_ops = &op;
    run_opnames = &opName;
  } else {
    op_count = test_opnum;
    run_ops = test_ops;
    run_opnames = test_opnames;
  }

  for (int i = 0; i < type_count; i++) {
    for (int j = 0; j < op_count; j++) {
      TESTCHECK(TimeTest(args, run_types[i], run_typenames[i], run_ops[j],
                         run_opnames[j], -1));
    }
  }
  return testSuccess;
}

struct testEngine sendRecvEngine = {SendRecvGetBuffSize, SendRecvRunTest};

struct testEngine mcclTestEngine = sendRecvEngine;
