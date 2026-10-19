/*************************************************************************
 * Copyright (c) 2017-2019, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef MCCL1_COMPAT_H
#define MCCL1_COMPAT_H

#ifndef MCCL_MAJOR  // MCCL 1.x
#define MCCL_MAJOR 1
#define MCCL_MINOR 0

#define mcclNumOps mccl_NUM_OPS
#define mcclNumTypes mccl_NUM_TYPES

static mcclResult_t mcclGroupStart() { return mcclSuccess; }
static mcclResult_t mcclGroupEnd() { return mcclSuccess; }

#define CHECKCOUNT(count) \
  if (count > INT_MAX)    \
    return mcclInvalidArgument;

static mcclResult_t mcclReduce(const void* sendbuff, void* recvbuff,
                               size_t count, mcclDataType_t datatype,
                               mcclRedOp_t op, int root, mcclComm_t comm,
                               musaStream_t stream) {
  CHECKCOUNT(count);
  return mcclReduce(sendbuff, recvbuff, (int)count, datatype, op, root, comm,
                    stream);
}
static mcclResult_t mcclAllReduce(const void* sendbuff, void* recvbuff,
                                  size_t count, mcclDataType_t datatype,
                                  mcclRedOp_t op, mcclComm_t comm,
                                  musaStream_t stream) {
  CHECKCOUNT(count);
  return mcclAllReduce(sendbuff, recvbuff, (int)count, datatype, op, comm,
                       stream);
}
static mcclResult_t mcclBcast(void* buff, size_t count, mcclDataType_t datatype,
                              int root, mcclComm_t comm, musaStream_t stream) {
  CHECKCOUNT(count);
  return mcclBcast(buff, (int)count, datatype, root, comm, stream);
}
static mcclResult_t mcclReduceScatter(const void* sendbuff, void* recvbuff,
                                      size_t recvcount, mcclDataType_t datatype,
                                      mcclRedOp_t op, mcclComm_t comm,
                                      musaStream_t stream) {
  CHECKCOUNT(recvcount);
  return mcclReduceScatter(sendbuff, recvbuff, (int)recvcount, datatype, op,
                           comm, stream);
}
static mcclResult_t mcclAllGather(const void* sendbuff, void* recvbuff,
                                  size_t sendcount, mcclDataType_t datatype,
                                  mcclComm_t comm, musaStream_t stream) {
  CHECKCOUNT(sendcount);
  return mcclAllGather(sendbuff, (int)sendcount, datatype, recvbuff, comm,
                       stream);
}
#endif

#endif
