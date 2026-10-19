/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "musa_runtime.h"
#include "mccl.h"
#include "utils.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void* signalExample(int my_rank, int total_ranks, int local_device, int) {
  if (total_ranks < 2) {
    if (my_rank == 0) printf("This example requires at least two ranks\n");
    return (void*)1;
  }

  mcclComm_t comm = nullptr;
  mcclUniqueId id;
  musaStream_t stream = nullptr;
  int* h_send = nullptr;
  int* h_recv = nullptr;
  int* d_send = nullptr;
  int* d_recv = nullptr;
  mcclWindow_t sendWin = nullptr;
  mcclWindow_t recvWin = nullptr;

  const size_t count = 16;
  const size_t bytes = count * sizeof(int);
  const int next = (my_rank + 1) % total_ranks;
  const int prev = (my_rank + total_ranks - 1) % total_ranks;

  if (my_rank == 0) MCCLCHECK(mcclGetUniqueId(&id));
  util_broadcast(0, my_rank, &id);

  MUSACHECK(musaSetDevice(local_device));
  MCCLCHECK(mcclCommInitRank(&comm, total_ranks, id, my_rank));
  MUSACHECK(musaStreamCreate(&stream));

  h_send = (int*)malloc(bytes);
  h_recv = (int*)malloc(bytes);
  if (h_send == nullptr || h_recv == nullptr) {
    fprintf(stderr, "Rank %d failed to allocate host buffers\n", my_rank);
    return (void*)1;
  }

  for (size_t i = 0; i < count; ++i) h_send[i] = my_rank * 1000 + (int)i;
  memset(h_recv, 0, bytes);

  MCCLCHECK(mcclMemAlloc((void**)&d_send, bytes));
  MCCLCHECK(mcclMemAlloc((void**)&d_recv, bytes));
  MUSACHECK(musaMemcpy(d_send, h_send, bytes, musaMemcpyHostToDevice));
  MUSACHECK(musaMemset(d_recv, 0, bytes));

  MCCLCHECK(mcclCommWindowRegister(comm, d_send, bytes, &sendWin, MCCL_WIN_COLL_SYMMETRIC));
  MCCLCHECK(mcclCommWindowRegister(comm, d_recv, bytes, &recvWin, MCCL_WIN_COLL_SYMMETRIC));

  mcclWaitSignalDesc_t desc;
  desc.opCnt = 2;
  desc.peer = prev;
  desc.sigIdx = 0;
  desc.ctx = 0;

  MCCLCHECK(mcclPutSignal(d_send, count, mcclInt32, next, recvWin, 0, 0, 0, 0, comm, stream));
  MCCLCHECK(mcclSignal(next, 0, 0, 0, comm, stream));
  MCCLCHECK(mcclWaitSignal(1, &desc, comm, stream));
  MUSACHECK(musaStreamSynchronize(stream));

  MUSACHECK(musaMemcpy(h_recv, d_recv, bytes, musaMemcpyDeviceToHost));

  bool ok = true;
  for (size_t i = 0; i < count; ++i) {
    int expected = prev * 1000 + (int)i;
    if (h_recv[i] != expected) {
      printf("Rank %d mismatch at %zu: got %d expected %d\n", my_rank, i, h_recv[i], expected);
      ok = false;
      break;
    }
  }
  printf("Rank %d received data from rank %d via mcclPutSignal: %s\n",
         my_rank, prev, ok ? "OK" : "FAILED");

  MCCLCHECK(mcclCommWindowDeregister(comm, sendWin));
  MCCLCHECK(mcclCommWindowDeregister(comm, recvWin));
  MCCLCHECK(mcclMemFree(d_send));
  MCCLCHECK(mcclMemFree(d_recv));
  MUSACHECK(musaStreamDestroy(stream));
  MCCLCHECK(mcclCommFinalize(comm));
  MCCLCHECK(mcclCommDestroy(comm));
  free(h_send);
  free(h_recv);

  return ok ? nullptr : (void*)1;
}

int main(int argc, char* argv[]) {
  return run_example(argc, argv, signalExample);
}
