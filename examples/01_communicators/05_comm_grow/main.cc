/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mccl.h"
#include "musa_runtime.h"
#include "mccl_utils.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
  int rank;
  int initial_ranks;
  int total_ranks;
  pthread_barrier_t* base_barrier;
  pthread_barrier_t* grow_barrier;
  mcclUniqueId* base_id;
  mcclUniqueId* grow_id;
} threadData_t;

static void barrier_wait(pthread_barrier_t* barrier) {
  int ret = pthread_barrier_wait(barrier);
  if (ret != 0 && ret != PTHREAD_BARRIER_SERIAL_THREAD) {
    fprintf(stderr, "pthread_barrier_wait failed with error %d\n", ret);
    exit(EXIT_FAILURE);
  }
}

static void* run_rank(void* arg) {
  threadData_t* data = (threadData_t*)arg;
  int rank = data->rank;
  mcclComm_t base_comm = NULL;
  mcclComm_t grown_comm = NULL;
  musaStream_t stream = NULL;
  float *sendbuff = NULL, *recvbuff = NULL;

  MUSACHECK(musaSetDevice(rank));
  MUSACHECK(musaStreamCreate(&stream));

  if (rank < data->initial_ranks) {
    MCCLCHECK(mcclCommInitRank(&base_comm, data->initial_ranks, *data->base_id, rank));
    printf("  Rank %d joined base communicator (%d ranks)\n", rank, data->initial_ranks);
  }

  if (rank < data->initial_ranks) {
    barrier_wait(data->base_barrier);
    if (rank == 0) {
      MCCLCHECK(mcclCommGetUniqueId(base_comm, data->grow_id));
      printf("  Rank 0 generated grow unique ID\n");
    }
    barrier_wait(data->base_barrier);
  }

  barrier_wait(data->grow_barrier);
  if (rank < data->initial_ranks) {
    const mcclUniqueId* existing_id = (data->initial_ranks == 1) ? data->grow_id : NULL;
    MCCLCHECK(mcclCommGrow(base_comm, data->total_ranks, existing_id, -1, &grown_comm, NULL));
  } else {
    MCCLCHECK(mcclCommGrow(NULL, data->total_ranks, data->grow_id, rank, &grown_comm, NULL));
  }
  printf("  Rank %d joined grown communicator (%d ranks)\n", rank, data->total_ranks);

  MUSACHECK(musaMalloc(&sendbuff, sizeof(float)));
  MUSACHECK(musaMalloc(&recvbuff, sizeof(float)));
  float input = (float)(rank + 1);
  MUSACHECK(musaMemcpy(sendbuff, &input, sizeof(float), musaMemcpyHostToDevice));
  MUSACHECK(musaMemset(recvbuff, 0, sizeof(float)));

  MCCLCHECK(mcclAllReduce(sendbuff, recvbuff, 1, mcclFloat, mcclSum, grown_comm, stream));
  MUSACHECK(musaStreamSynchronize(stream));

  float result = 0.0f;
  float expected = (float)(data->total_ranks * (data->total_ranks + 1) / 2);
  MUSACHECK(musaMemcpy(&result, recvbuff, sizeof(float), musaMemcpyDeviceToHost));
  if (fabsf(result - expected) > 0.001f) {
    fprintf(stderr, "Rank %d received %.3f, expected %.3f\n", rank, result, expected);
    exit(EXIT_FAILURE);
  }

  MCCLCHECK(mcclCommFinalize(grown_comm));
  MCCLCHECK(mcclCommDestroy(grown_comm));
  if (base_comm) {
    MCCLCHECK(mcclCommFinalize(base_comm));
    MCCLCHECK(mcclCommDestroy(base_comm));
  }

  if (sendbuff) MUSACHECK(musaFree(sendbuff));
  if (recvbuff) MUSACHECK(musaFree(recvbuff));
  if (stream) MUSACHECK(musaStreamDestroy(stream));

  if (rank == 0) printf("OK: mcclCommGrow AllReduce result %.0f\n", expected);
  return NULL;
}

int main(int argc, char** argv) {
  int device_count = 0;
  MUSACHECK(musaGetDeviceCount(&device_count));

  int total_ranks = device_count;
  const char* nthreads = getenv("NTHREADS");
  if (nthreads) total_ranks = atoi(nthreads);

  if (total_ranks < 2 || total_ranks > device_count) {
    fprintf(stderr, "mcclCommGrow example requires 2..%d ranks; set NTHREADS accordingly\n", device_count);
    return EXIT_FAILURE;
  }

  int initial_ranks = total_ranks - 1;
  printf("Growing communicator from %d ranks to %d ranks\n", initial_ranks, total_ranks);

  pthread_t* threads = (pthread_t*)calloc(total_ranks, sizeof(pthread_t));
  threadData_t* thread_data = (threadData_t*)calloc(total_ranks, sizeof(threadData_t));
  if (threads == NULL || thread_data == NULL) {
    fprintf(stderr, "Failed to allocate thread resources\n");
    return EXIT_FAILURE;
  }

  mcclUniqueId base_id;
  mcclUniqueId grow_id;
  MCCLCHECK(mcclGetUniqueId(&base_id));

  pthread_barrier_t base_barrier;
  pthread_barrier_t grow_barrier;
  pthread_barrier_init(&base_barrier, NULL, initial_ranks);
  pthread_barrier_init(&grow_barrier, NULL, total_ranks);

  for (int i = 0; i < total_ranks; ++i) {
    thread_data[i].rank = i;
    thread_data[i].initial_ranks = initial_ranks;
    thread_data[i].total_ranks = total_ranks;
    thread_data[i].base_barrier = &base_barrier;
    thread_data[i].grow_barrier = &grow_barrier;
    thread_data[i].base_id = &base_id;
    thread_data[i].grow_id = &grow_id;
    pthread_create(&threads[i], NULL, run_rank, &thread_data[i]);
  }

  for (int i = 0; i < total_ranks; ++i) {
    pthread_join(threads[i], NULL);
  }

  pthread_barrier_destroy(&base_barrier);
  pthread_barrier_destroy(&grow_barrier);
  free(thread_data);
  free(threads);
  return EXIT_SUCCESS;
}
