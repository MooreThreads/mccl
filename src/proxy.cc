/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "info.h"
#include "collectives.h"
#include "socket.h"
#include "shmutils.h"
#define ENABLE_TIMER 0
#include "timer.h"
#include "profiler.h"
#include "transport.h"
#include "cpuset.h"
#include "usdt.h"

#include <sys/syscall.h>
#include <assert.h>
#include <unistd.h>
#include <sys/time.h>
#include <sched.h>
#include <algorithm>

#define MCCL_MAX_PROXY_CONNECTIONS (MCCL_MAX_LOCAL_RANKS+1)
// Fail fast on unrecoverable proxy transport errors by default. The environment
// variable remains an explicit opt-out for staged rollback or diagnosis.
MCCL_PARAM(ProxyErrorAutoAbort, "PROXY_ERROR_AUTO_ABORT", 1);

enum { proxyRecv=0, proxySend=1 };
void* mcclProxyServiceUDS(void* _args);

static bool NeedProxy(int type, int pattern, int root, struct mcclRing* ring, int nranks) {
  if (pattern == mcclPatternRing || pattern == mcclPatternRingTwice) return true;

  /* In chains, one rank does not need a proxy. Let's figure out which one it is */
  /* Which index in the reorganized rings should we compare root against */
  const int myrank = 0, nextrank = 1, prevrank = nranks-1;
  int index = pattern == mcclPatternPipelineFrom ?
      /*                            no recv /  no send    if root = */
      /* bcast  */ (type == proxyRecv ?   myrank : nextrank ):
      /* reduce */ (type == proxyRecv ? prevrank :   myrank );
  int rank = ring->userRanks[index];
  return (root != rank);
}

#define PROXYARGS_ALLOCATE_SIZE MCCL_MAX_OPS
struct mcclProxyPool {
  struct mcclProxyPool *next;
  struct mcclProxyArgs elems[PROXYARGS_ALLOCATE_SIZE];
};

static void expectedProxyResponseFree(struct mcclProxyState* state) {
  struct mcclExpectedProxyResponse* elem = state->expectedResponses;
  struct mcclExpectedProxyResponse* prev = NULL;

  while (elem) {
    prev = elem;
    elem = elem->next;
    free(prev->respBuff);
    free(prev);
  }
}

static mcclResult_t expectedProxyResponseStore(struct mcclProxyState* state, void* opId, void* respBuff, int respSize, mcclResult_t res) {
  struct mcclExpectedProxyResponse* elem = state->expectedResponses;
  while (elem) {
    if (elem->opId == opId) {
      if (respSize != elem->respSize) {
        WARN("Mismatched response size for opId=%p", opId);
        return mcclInternalError;
      }

      if (elem->done) {
        WARN("Storing response for already completed opId=%p", opId);
        return mcclInternalError;
      }

      if (respSize > 0) {
        memcpy(elem->respBuff, respBuff, respSize);
        free(respBuff);
      }
      elem->done = true;
      elem->res  = res;
      return mcclSuccess;
    }
    elem = elem->next;
  }

  WARN("Proxy response for opId=%p doesn't match any expected response", opId);
  return mcclInternalError;
}

static mcclResult_t expectedProxyResponseEnqueue(struct mcclProxyState* state, void* opId, int respSize) {
  struct mcclExpectedProxyResponse* ex;
  MCCLCHECK(mcclCalloc(&ex, 1));
  ex->opId = opId;

  // Pre-alloc response buffer
  ex->respBuff = malloc(respSize);
  ex->respSize = respSize;
  ex->res      = mcclInternalError;
  ex->done     = false;

  // Enqueue
  struct mcclExpectedProxyResponse* list = state->expectedResponses;
  if (list == NULL) {
    state->expectedResponses = ex;
    return mcclSuccess;
  }
  while (list->next) list = list->next;
  list->next = ex;
  return mcclSuccess;
}

static mcclResult_t expectedProxyResponseDequeue(struct mcclProxyState* state, void* opId, void* respBuff, int* found) {
  struct mcclExpectedProxyResponse* elem = state->expectedResponses;
  struct mcclExpectedProxyResponse* prev = NULL;
  *found = 0;
  while (elem) {
    if ((elem->opId == opId) && elem->done) {
      if (prev == NULL) {
        state->expectedResponses = elem->next;
      } else {
        prev->next = elem->next;
      }
      memcpy(respBuff, elem->respBuff, elem->respSize);
      mcclResult_t res = elem->res;
      free(elem->respBuff);
      free(elem);
      *found = 1;
      return res;
    }
    prev = elem;
    elem = elem->next;
  }
  return mcclSuccess;
}

static mcclResult_t expectedProxyResponseRemove(struct mcclProxyState* state, void* opId) {
  struct mcclExpectedProxyResponse* elem = state->expectedResponses;
  struct mcclExpectedProxyResponse* prev = NULL;
  while (elem) {
    if (elem->opId == opId) {
      if (prev == NULL) {
        state->expectedResponses = elem->next;
      } else {
        prev->next = elem->next;
      }
      free(elem->respBuff);
      free(elem);
      return mcclSuccess;
    }
    prev = elem;
    elem = elem->next;
  }
  WARN("Couldn't find opId=%p", opId);
  return mcclInternalError;
}

static mcclResult_t asyncProxyOpEnqueue(struct mcclProxyLocalPeer* peer, mcclProxyAsyncOp* op) {
  mcclProxyAsyncOp* list = peer->asyncOps;
  if (list == NULL) {
    peer->asyncOps = op;
    return mcclSuccess;
  }
  while (list->next) list = list->next;
  list->next = op;
  return mcclSuccess;
}

static mcclResult_t asyncProxyOpDequeue(struct mcclProxyLocalPeer* peer, mcclProxyAsyncOp* op) {
  struct mcclProxyAsyncOp* elem = peer->asyncOps;
  struct mcclProxyAsyncOp* prev = NULL;
  while (elem) {
    if (elem->opId == op->opId) {
      if (prev == NULL) {
        peer->asyncOps = elem->next;
      } else {
        prev->next = elem->next;
      }

      if (elem->reqBuff) {
        free(elem->reqBuff);
      }
      if (elem->respBuff) {
        free(elem->respBuff);
      }
      free(elem);

      return mcclSuccess;
    }
    prev = elem;
    elem = elem->next;
  }
  if (op) {
    WARN("Attempting to dequeue nonexistent async opId=%p", op->opId);
  } else {
    WARN("Attempting to dequeue null operation");
  }
  return mcclInternalError;
}

static mcclResult_t allocateArgs(struct mcclProxyProgressState* state, struct mcclProxyArgs** argsptr) {
  struct mcclProxyArgs* elem;
  if (state->pool == NULL) {
    // Allocate a new pool of elements. Make sure we allocate the memory close
    // to the network thread
    struct mcclProxyPool* newPool;
    MCCLCHECK(mcclCalloc(&newPool, 1));

    struct mcclProxyArgs* newElems = newPool->elems;
    // Chain newly allocated elements
    for (int i=0; i<PROXYARGS_ALLOCATE_SIZE; i++) {
      if (i+1 < PROXYARGS_ALLOCATE_SIZE) newElems[i].next = newElems+i+1;
    }
    // Add them all to the pool list
    state->pool = newElems;
    // Save the pool memory block for later resource release
    newPool->next = state->pools;
    state->pools = newPool;
  }
  elem = state->pool;
  state->pool = state->pool->next;
  elem->next = elem->nextPeer = NULL;
  *argsptr = elem;
  return mcclSuccess;
}

//#define DEBUG_PROXY 1
#ifdef DEBUG_PROXY
#define DEBUG_PROXY_PRINT printf
#else
#define DEBUG_PROXY_PRINT(...)
#endif

#define OP_INDEX(op) ((op) ? (op)-state->pools->elems : -1)
#define OP_SEEN 0x100000

mcclResult_t getOpIndex(struct mcclProxyArgs* op, struct mcclProxyProgressState* state, int* poolIndex, int* opIndex) {
  struct mcclProxyPool* pool = state->pools;
  int p = 0;
  while (pool) {
    uint64_t o = op-pool->elems;
    if (o < PROXYARGS_ALLOCATE_SIZE) {
      *opIndex = o;
      *poolIndex = p;
      return mcclSuccess;
    }
    pool = pool->next;
    p++;
  }
  WARN("Could not find pool of op %p", op);
  return mcclInternalError;
}

mcclResult_t printProxyOp(struct mcclProxyArgs* op, int poolIndex, int opIndex) {
  printf("[%d-%d|%ld| %s", poolIndex, opIndex, op->opCount, op->pattern == mcclPatternSend ? "Send" : op->pattern == mcclPatternRecv ? "Recv" : "Coll");
  for (int s=0; s<op->nsubs; s++) {
    struct mcclProxySubArgs* sub = op->subs+s;
    if (op->state == mcclProxyOpProgress) {
      char status = ' ';
      if (op->pattern == mcclPatternRecv) {
        if (sub->posted < sub->nsteps && sub->posted < sub->done + MCCL_STEPS) status = 'I'; // Init
        else if (sub->received < sub->posted) status = 'R'; // Receiving
        else if (sub->received < sub->transmitted) status = 'R'; // Receiving
        else if (sub->transmitted < sub->received) status = 'F'; // Flushing
        else if (sub->done < sub->transmitted) status = 'G'; // Waiting on GPU
        else status = 'D'; // Done
      } else if (op->pattern == mcclPatternSend) {
        if (sub->posted < sub->nsteps && sub->posted < sub->done + MCCL_STEPS) status = 'I'; // Init
        else if (sub->transmitted < sub->posted) status = 'G'; // Waiting on GPU
        else if (sub->done < sub->transmitted) status = 'S'; // Sending
        else status = 'D'; // Done
      }
      printf(" %d%c/%d", sub->peer, status, sub->channelId);
    } else {
      printf(" %d/%d", sub->peer, sub->channelId);
    }
  }
  printf("]");
  return mcclSuccess;
}
mcclResult_t dumpProxyState(struct mcclProxyProgressState* state) {
  struct mcclProxyArgs* op = state->active;
  int poolIndex, opIndex;
  printf("ACTIVE OPS\n");
  while (op) {
    MCCLCHECK(getOpIndex(op, state, &poolIndex, &opIndex));
    if (op->state & OP_SEEN) {
      WARN("List loop at element %d-%d", poolIndex, opIndex);
    }
    MCCLCHECK(printProxyOp(op, poolIndex, opIndex));
    op->state |= OP_SEEN;
    printf("\n");
    struct mcclProxyArgs* nextOp = op->nextPeer;
    while (nextOp) {
      MCCLCHECK(getOpIndex(nextOp, state, &poolIndex, &opIndex));
      if (nextOp->state & OP_SEEN) {
        WARN("List loop at element %d-%d", poolIndex, opIndex);
      }
      printf("| `-> ");
      MCCLCHECK(printProxyOp(nextOp, poolIndex, opIndex));
      nextOp->state |= OP_SEEN;
      printf("\n");
      if (nextOp->next) {
        WARN("Inactive op has next set!");
      }
      nextOp = nextOp->nextPeer;
    }
    if (op->nextPeer == NULL) printf("|\n");
    op = op->next;
    printf("v\n");
  }
  printf("[X]\n");

# if 0
  printf("FREE OPS\n");
  op = state->pool;
  while (op) {
    MCCLCHECK(getOpIndex(op, state, &poolIndex, &opIndex));
    if (op->state & OP_SEEN) {
      WARN("List loop at element %d-%d", poolIndex, opIndex);
    }
    MCCLCHECK(printProxyOp(op, poolIndex, opIndex));
    op->state |= OP_SEEN;
    printf("->");
    op = op->next;
  }
  printf("[X]\n");
#else
  op = state->pool;
  while (op) {
    MCCLCHECK(getOpIndex(op, state, &poolIndex, &opIndex));
    if (op->state & OP_SEEN) {
      WARN("List loop at element %d-%d", poolIndex, opIndex);
    }
    op->state |= OP_SEEN;
    op = op->next;
  }
#endif

  struct mcclProxyPool* pool = state->pools;
  poolIndex = 0;
  while (pool) {
    struct mcclProxyArgs* elem = pool->elems;
    for (int e=0; e<PROXYARGS_ALLOCATE_SIZE; e++, elem++) {
      if ((elem->state & OP_SEEN) == 0) {
        printf("Elem %d-%d is not in any list:\n", poolIndex, e);
        MCCLCHECK(printProxyOp(elem, poolIndex, e));
        printf("\n");
      } else {
        elem->state -= OP_SEEN;
      }
    }
    pool = pool->next;
    poolIndex++;
  }
  return mcclSuccess;
}

static mcclResult_t mcclProxyOpToArgs(struct mcclProxyOp* op, struct mcclProxyArgs* args, int subIndex) {
  struct mcclProxySubArgs* sub = args->subs+subIndex;
  if (subIndex >= MCCL_PROXY_MAX_SUBS) {
    WARN("Proxy append out of bounds");
    return mcclInternalError;
  }
  //memset(sub, 0, sizeof(struct mcclProxySubArgs));
  sub->connection = op->connection;
  sub->channelId = op->channelId;
  sub->nsteps = op->nsteps;
  sub->collAPI = op->collAPI;
  sub->nbytes = op->nbytes;
  sub->chunkSize = op->chunkSize;
  sub->offset = 0;
  sub->loopSize = op->loopSize;
  sub->loopOffset = op->loopOffset;
  sub->isOneRPN = op->isOneRPN;
  sub->peer = op->peer;
  sub->reg = op->reg;
  sub->regAddrMode = op->regAddrMode;
  sub->sendMhandle = op->sendMhandle;
  sub->recvMhandle = op->recvMhandle;
  sub->sendbuff = op->sendbuff;
  sub->recvbuff = op->recvbuff;
  sub->eActivationMask = op->eActivationMask;
  sub->taskEventHandle = op->taskEventHandle;
  sub->rank = op->rank;
  sub->pid = op->pid;
  sub->profilerContext = op->profilerContext;
  sub->ringAlgo = op->ringAlgo;
  sub->workCounter = op->workCounter;
  args->nsubs = subIndex+1;
  if (subIndex) {
    args->nChannels = std::min(args->nChannels, op->nChannels);
    args->nPeers = std::min(args->nPeers, op->nPeers);
    if ((args->sliceSteps != op->sliceSteps) ||
        (args->chunkSteps != op->chunkSteps) ||
        (args->protocol != op->protocol) ||
        (args->dtype != op->dtype) ||
        (args->redOp != op->redOp) ||
        (args->coll != op->coll)) {
      WARN("Proxy append mismatch");
      return mcclInternalError;
    }
    if (args->state != mcclProxyOpReady) {
      WARN("Proxy append on running operation");
      return mcclInternalError;
    }
    goto exit;
  }
  //memset(&args->progress, 0, sizeof(struct mcclProxyArgs)-offsetof(struct mcclProxyArgs, progress));
  args->done = 0;
  args->opCount = op->opCount;
  args->sliceSteps = op->sliceSteps;
  args->chunkSteps = op->chunkSteps;
  args->chunkSize = op->chunkSize;
  args->dtype = op->dtype;
  args->redOp = op->redOp;
  args->pattern = op->pattern;
  args->protocol = op->protocol;
  args->coll = op->coll;
  args->collAPI = op->collAPI;
  args->algorithm = op->algorithm;
  args->nChannels = op->nChannels;
  args->nPeers = op->nPeers;
  args->specifics = op->specifics;
  args->state = mcclProxyOpReady;
  args->progress = op->connection->tcomm->proxyProgress;
  args->proxyAppendPtr = op->connection->proxyAppendPtr;
exit:
  if (args->pattern != mcclPatternProfiler) {
    mcclProfilerStartProxyOpEvent(subIndex, args);
    MCCL_EBPF_USDT_PROBE9(proxy_op_begin, sub->rank, args->opCount, subIndex,
                          sub->channelId, sub->peer,
                          args->pattern == mcclPatternRecv ? 0 : 1,
                          sub->nbytes, sub->workCounter, sub->nsteps);
  }
  return mcclSuccess;
}

static mcclResult_t ProxyAppend(struct mcclProxyProgressState* state, struct mcclProxyOp* op) {
  struct mcclProxyConnection* connection = op->connection;
  int shared = connection->shared;
  struct mcclProxyArgs* args = *connection->proxyAppendPtr;

  if (args) {
    if (shared && args->opCount == op->opCount) {
      MCCLCHECK(mcclProxyOpToArgs(op, args, args->nsubs));
      DEBUG_PROXY_PRINT("Insert (%d/%5ld/%5ld) as group with %5ld\n", shared, args->opCount, op->opCount, OP_INDEX(args));
    } else {
      struct mcclProxyArgs* prevArgs = args;
      MCCLCHECK(allocateArgs(state, &args));
      MCCLCHECK(mcclProxyOpToArgs(op, args, 0));
      prevArgs->nextPeer = args;
      DEBUG_PROXY_PRINT("Insert  %5ld (%d/%5ld/%5ld) as nextPeer of %5ld\n", OP_INDEX(args), shared, prevArgs->opCount, args->opCount, OP_INDEX(prevArgs));
      *(args->proxyAppendPtr) = args;
    }
  } else {
    // Nothing running for that peer. Add to the list
    MCCLCHECK(allocateArgs(state, &args));
    MCCLCHECK(mcclProxyOpToArgs(op, args, 0));
    if (state->active == NULL) {
      // Create the list
      DEBUG_PROXY_PRINT("Insert  %5ld (%d/%5ld) as first element\n", OP_INDEX(args), shared, args->opCount);
      state->active = args;
    } else {
      // Append element at the end of the list
      struct mcclProxyArgs* last = state->active;
      while (last->next) last = last->next;
      last->next = args;
      DEBUG_PROXY_PRINT("Insert  %5ld (%d/%5ld) as last element\n", OP_INDEX(args), shared, args->opCount);
    }
    *(args->proxyAppendPtr) = args;
  }
  return mcclSuccess;
}

mcclResult_t mcclProxyPost(struct mcclProxyOpsPool* pool, int nextOps, int nextOpsEnd) {
  pthread_mutex_lock(&pool->mutex);
  if (pool->nextOps == -1) {
    pool->nextOps = nextOps;
    pthread_cond_signal(&pool->cond);
  } else {
    pool->ops[pool->nextOpsEnd].next = nextOps;
  }
  pool->nextOpsEnd = nextOpsEnd;
  pthread_mutex_unlock(&pool->mutex);
  return mcclSuccess;
}

static mcclResult_t mcclLocalOpAppend(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, struct mcclProxyOp* proxyOp) {
  int tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  struct mcclProxyOps* proxyOps = comm->proxyState->proxyOps;
  if (proxyOps == NULL) return mcclInternalError;
  proxyOps += proxyConn->tpLocalRank;
  struct mcclProxyOpsPool* pool = proxyOps->pool;

  TIME_START(0);
  int opIndex = proxyOps->freeOp;
  struct mcclProxyOp* op;
  if (opIndex != -1) {
    op = pool->ops+opIndex;
    proxyOps->freeOp = op->next;
  } else {
    // Read the freeOps value and wait for a value different than -1. Once not -1, read the value with acquire and reset -1
    int freeOp = -1;
    while (freeOp == -1) {
      freeOp = __atomic_exchange_n(&pool->freeOps[tpLocalRank], -1, __ATOMIC_ACQUIRE);
      if (freeOp == -1) sched_yield();
    }
    opIndex = freeOp;
    op = pool->ops+opIndex;
    proxyOps->freeOp = op->next;
  }
  if (op->next != -1) __builtin_prefetch(pool->ops+op->next); // Prefetch next free op
  memcpy(op, proxyOp, sizeof(struct mcclProxyOp));
  if (proxyOp->ringAlgo) proxyOp->ringAlgo->incRefCount();
  op->next = -1;
  op->connection = proxyConn->connection;
  if (proxyOps->nextOps == -1) {
    proxyOps->nextOps = proxyOps->nextOpsEnd = opIndex;
  } else {
    pool->ops[proxyOps->nextOpsEnd].next = opIndex;
    proxyOps->nextOpsEnd = opIndex;
  }
  if (++proxyOps->count == MAX_OPS_PER_PEER) {
    // Post what we have so far to free some ops in the pool
    // Do not post last operations as we could have more coming with the same opCount, and posting
    // them in different batches would break proxyArgs aggregation with subs.
    uint64_t lastOpCount = pool->ops[proxyOps->nextOpsEnd].opCount;
    int lastOp = -1;
    int toSend = 0;
    int ops = 0;
    for (int op= proxyOps->nextOps; op != proxyOps->nextOpsEnd; op=pool->ops[op].next) {
      ops++;
      if (pool->ops[op].opCount != lastOpCount) {
        lastOp = op;
        toSend = ops;
      }
    }
    if (lastOp == -1) {
      WARN("Unable to post incomplete proxy op chain %d..%d (opCount %ld)", proxyOps->nextOps, proxyOps->nextOpsEnd, lastOpCount);
      return mcclInternalError;
    }
    // Cut chain at lastOp
    int nextOps = proxyOps->nextOps;
    proxyOps->nextOps = pool->ops[lastOp].next;
    pool->ops[lastOp].next = -1;
    MCCLCHECK(mcclProxyPost(proxyOps->pool, nextOps, lastOp));
    proxyOps->count -= toSend;
  }
  TIME_STOP(0);
  return mcclSuccess;
}

static void incWorkCounter(struct mcclComm* comm, struct mcclProxyOp* op) {
  op->workCounter = (op->incWorkCounter) ? ++comm->profiler.workCounter[op->channelId] : comm->profiler.workCounter[op->channelId];
}

static mcclResult_t SaveProxyProfiler(struct mcclComm* comm, struct mcclProxyOp* op, bool* justInquire) {
  struct mcclProxyConnector* proxyConn = (op->coll == mcclFuncRecv) ? &comm->profiler.recvProxyConn[op->channelId] : &comm->profiler.sendProxyConn[op->channelId];
  if (justInquire) {
    *justInquire = true;
    if (!comm->planner.persistent) incWorkCounter(comm, op);
  } else {
    op->sendbuff = (uint8_t *)comm->profiler.workStarted;
    op->recvbuff = (uint8_t *)comm->profiler.workCompleted;
    // Ensure that in graph capturing the proxy workCounter is incremented to keep up with kernel workCounter
    if (comm->planner.persistent) incWorkCounter(comm, op);
    MCCLCHECK(mcclLocalOpAppend(comm, proxyConn, op));
  }
  return mcclSuccess;
}

static mcclResult_t SaveProxy(struct mcclComm* comm, struct mcclChannel* channel, int type, int peer, struct mcclProxyOp* op, int connIndex, bool* justInquire) {
  if (peer < 0) return mcclSuccess;

  struct mcclChannelPeer* peerComm = channel->peers[peer];
  struct mcclConnector* connector = type == proxyRecv ? peerComm->recv+connIndex : peerComm->send+connIndex;
  if (connector->transportComm == NULL) {
    WARN("Rank %d has no transport for %s peer %d on channel %d/%d", comm->rank,
        type == proxyRecv ? "recv" : "send", peer, channel->id, connIndex);
    return mcclInternalError;
  }
  if (connector->proxyConn.proxyProgress == NULL) return mcclSuccess;

  if (justInquire) *justInquire = true;
  else {
    op->peer = peer;
    MCCLCHECK(mcclLocalOpAppend(comm, &connector->proxyConn, op));
  }
  return mcclSuccess;
}

// justInquire != nullptr means don't actually do anything, just assertain need of
// mcclProxySaveOp for this op.
mcclResult_t mcclProxySaveOp(struct mcclComm* comm, struct mcclProxyOp* op, bool* justInquire) {
  struct mcclChannel* channel = &comm->channels[op->channelId];
  if (justInquire) *justInquire = false;
  switch (op->pattern) {
  case mcclPatternRing:
  case mcclPatternRingTwice:
  case mcclPatternPipelineFrom:
  case mcclPatternPipelineTo: {
      struct mcclRing* ring = &channel->ring;
      if (NeedProxy(proxyRecv, op->pattern, op->root, ring, comm->nRanks)) {
        MCCLCHECK(SaveProxy(comm, channel, proxyRecv, ring->prev, op, 0, justInquire));
      }
      if (NeedProxy(proxySend, op->pattern, op->root, ring, comm->nRanks)) {
        MCCLCHECK(SaveProxy(comm, channel, proxySend, ring->next, op, 0, justInquire));
      }
    } break;
  case mcclPatternTreeUp:
  case mcclPatternTreeDown:
  case mcclPatternTreeUpDown: {
      if (op->pattern != mcclPatternTreeDown) { // Tree up
        struct mcclTree* tree = &channel->tree;
        for (int i=0; i<MCCL_MAX_TREE_ARITY; i++) {
          MCCLCHECK(SaveProxy(comm, channel, proxyRecv, tree->down[i], op, 0, justInquire));
        }
        MCCLCHECK(SaveProxy(comm, channel, proxySend, tree->up, op, 0, justInquire));
      }
      if (op->pattern != mcclPatternTreeUp) { // Tree down
        struct mcclTree* tree = &channel->tree;
        for (int i=0; i< MCCL_MAX_TREE_ARITY; i++) {
          MCCLCHECK(SaveProxy(comm, channel, proxySend, tree->down[i], op, 0, justInquire));
        }
        MCCLCHECK(SaveProxy(comm, channel, proxyRecv, tree->up, op, 0, justInquire));
      }
    } break;
  case mcclPatternCollnetChain: {
      MCCLCHECK(SaveProxy(comm, channel, proxySend, channel->collnetChain.up, op, 1, justInquire));
      MCCLCHECK(SaveProxy(comm, channel, proxyRecv, channel->collnetChain.up, op, 0, justInquire));
    } break;
  case mcclPatternCollnetDirect: {
      MCCLCHECK(SaveProxy(comm, channel, proxySend, channel->collnetDirect.out, op, 1, justInquire));
      MCCLCHECK(SaveProxy(comm, channel, proxyRecv, channel->collnetDirect.out, op, 0, justInquire));
    } break;
  case mcclPatternMtls: {
      MCCLCHECK(SaveProxy(comm, channel, proxySend, channel->mtls.out, op, 1, justInquire));
      MCCLCHECK(SaveProxy(comm, channel, proxyRecv, channel->mtls.out, op, 0, justInquire));
    } break;
  case mcclPatternMtlsTree: {
      MCCLCHECK(SaveProxy(comm, channel, proxyRecv, channel->mtls.treeDown[1], op, 0, justInquire));
      MCCLCHECK(SaveProxy(comm, channel, proxyRecv, channel->mtls.treeDown[2], op, 0, justInquire));
      MCCLCHECK(SaveProxy(comm, channel, proxySend, channel->mtls.treeUp, op, 0, justInquire));
      MCCLCHECK(SaveProxy(comm, channel, proxySend, channel->mtls.treeDown[1], op, 0, justInquire));
      MCCLCHECK(SaveProxy(comm, channel, proxySend, channel->mtls.treeDown[2], op, 0, justInquire));
      MCCLCHECK(SaveProxy(comm, channel, proxyRecv, channel->mtls.treeUp, op, 0, justInquire));
    } break;
  case mcclPatternPatUp: {
      // Run full algorithm to count the number of steps for each peer.
      mcclResult_t result = mcclSuccess;
      const ssize_t size = op->nbytes/comm->nRanks;
      const int rank = comm->rank, nranks = comm->nRanks;
      int *nstepsSend = NULL, *nstepsRecv = NULL;
      PatRSAlgorithm<char> algo(op->chunkSize, MCCL_STEPS, 16, 0, size, size, op->chunkSize, rank, nranks);
      struct mcclPatStep ps = {0};
      MCCLCHECKGOTO(mcclCalloc(&nstepsSend, log2Up(nranks)), result, exit_pat_up);
      MCCLCHECKGOTO(mcclCalloc(&nstepsRecv, log2Up(nranks)), result, exit_pat_up);

      do {
        algo.getNextOp(&ps);
        if (ps.flags & PatSkipped) continue;
        if (ps.recvDim != -1 && ps.postRecv) nstepsRecv[ps.recvDim]++;
        if (ps.sendDim != -1 && ps.postSend) nstepsSend[ps.sendDim]++;
      } while (ps.last != 2);
      for (int i=0; i<log2Up(nranks); i++) {
        if (nstepsSend[i]) {
          int sendPeer = (rank + (1<<i)) % nranks;
          op->nsteps = nstepsSend[i];
          MCCLCHECKGOTO(SaveProxy(comm, channel, proxySend, sendPeer, op, 0, justInquire), result, exit_pat_up);
        }
        if (nstepsRecv[i]) {
          int recvPeer = (rank - (1<<i) + nranks) % nranks;
          op->nsteps = nstepsRecv[i];
          MCCLCHECKGOTO(SaveProxy(comm, channel, proxyRecv, recvPeer, op, 0, justInquire), result, exit_pat_up);
        }
      }
    exit_pat_up:
      free(nstepsSend);
      free(nstepsRecv);
      MCCLCHECK(result);
    } break;
  case mcclPatternPatDown: {
      // Run full algorithm to count the number of steps for each peer.
      mcclResult_t result = mcclSuccess;
      const ssize_t size = op->nbytes/comm->nRanks;
      const int rank = comm->rank, nranks = comm->nRanks;
      int *nstepsSend = NULL, *nstepsRecv = NULL;
      PatAGAlgorithm<char> algo(op->chunkSize, MCCL_STEPS, 16, 0, size, size, op->chunkSize, rank, nranks);
      struct mcclPatStep ps = {0};
      MCCLCHECKGOTO(mcclCalloc(&nstepsSend, log2Up(nranks)), result, exit_pat_down);
      MCCLCHECKGOTO(mcclCalloc(&nstepsRecv, log2Up(nranks)), result, exit_pat_down);

      do {
        algo.getNextOp(&ps);
        if (ps.flags & PatSkipped) continue;
        if (ps.recvDim != -1 && ps.postRecv) nstepsRecv[ps.recvDim]++;
        if (ps.sendDim != -1 && ps.postSend) nstepsSend[ps.sendDim]++;
      } while (ps.last != 2);
      for (int i=0; i<log2Up(nranks); i++) {
        if (nstepsSend[i]) {
          int sendPeer = (rank - (1<<i) + nranks) % nranks;
          op->nsteps = nstepsSend[i];
          MCCLCHECKGOTO(SaveProxy(comm, channel, proxySend, sendPeer, op, 0, justInquire), result, exit_pat_down);
        }
        if (nstepsRecv[i]) {
          int recvPeer = (rank + (1<<i)) % nranks;
          op->nsteps = nstepsRecv[i];
          MCCLCHECKGOTO(SaveProxy(comm, channel, proxyRecv, recvPeer, op, 0, justInquire), result, exit_pat_down);
        }
      }
    exit_pat_down:
      free(nstepsSend);
      free(nstepsRecv);
      MCCLCHECK(result);
    } break;
  case mcclPatternSend:
  case mcclPatternRecv: {
      if (op->root == comm->rank) return mcclSuccess;
      MCCLCHECK(SaveProxy(comm, channel, op->pattern == mcclPatternSend ? proxySend : proxyRecv, op->root, op, 1, justInquire));
    } break;
  case mcclPatternProfiler: {
      if (mcclProfilerNeedsProxy(comm, op)) MCCLCHECK(SaveProxyProfiler(comm, op, justInquire));
      else incWorkCounter(comm, op);
    } break;
  }
  return mcclSuccess;
}

static mcclResult_t removeOp(struct mcclProxyProgressState* state, struct mcclProxyArgs** opPtr, struct mcclProxyArgs** prevOpPtr) {
  struct mcclProxyArgs* freeOp = *opPtr;
  struct mcclProxyArgs* next = freeOp->next;
  DEBUG_PROXY_PRINT("Remove %ld -> %ld -> %ld\n", OP_INDEX(*prevOpPtr), OP_INDEX(freeOp), OP_INDEX(next));
  *opPtr = next;
  if (freeOp->nextPeer) {
    // replace op by nextPeer
    struct mcclProxyArgs* nextPeer = freeOp->nextPeer;
    if (*prevOpPtr) {
      (*prevOpPtr)->next = nextPeer;
    } else {
      state->active = nextPeer;
    }
    nextPeer->next = next;
    *(prevOpPtr) = nextPeer;
  } else {
    *(freeOp->proxyAppendPtr) = NULL;
    if (*prevOpPtr) {
      (*prevOpPtr)->next = next;
    } else {
      state->active = next;
    }
  }
  freeOp->next = state->pool;
  state->pool = freeOp;
  DEBUG_PROXY_PRINT("Removed %5ld (%5ld) : ", OP_INDEX(freeOp), OP_INDEX(*freeOp->proxyAppendPtr));
#ifdef DEBUG_PROXY
  MCCLCHECK(dumpProxyState(state));
#endif
  return mcclSuccess;
}

static void publishProxyConnectionError(struct mcclProxyState* proxyState, struct mcclProxyArgs* op, mcclResult_t ret) {
  bool hasAttributedConnection = false;
  for (int s = 0; s < op->nsubs; s++) {
    struct mcclProxyConnection* connection = op->subs[s].connection;
    if (connection && __atomic_load_n(&connection->asyncResult, __ATOMIC_ACQUIRE) != mcclSuccess) {
      hasAttributedConnection = true;
      break;
    }
  }
  for (int s = 0; s < op->nsubs; s++) {
    struct mcclProxyConnection* connection = op->subs[s].connection;
    if (connection == nullptr) continue;
    if (hasAttributedConnection && __atomic_load_n(&connection->asyncResult, __ATOMIC_ACQUIRE) == mcclSuccess) continue;
    mcclResult_t expected = mcclSuccess;
    __atomic_compare_exchange_n(&connection->asyncResult, &expected, ret, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    if (__atomic_exchange_n(&connection->errorPublished, 1, __ATOMIC_ACQ_REL) != 0) continue;
    struct mcclProxyOpsPool* pool = proxyState->progressState.opsPool;
    if (pool == nullptr) {
      __atomic_store_n(&proxyState->asyncResult, ret, __ATOMIC_RELEASE);
      continue;
    }
    int index = __atomic_fetch_add(&pool->connectionErrorCount, 1, __ATOMIC_ACQ_REL);
    if (index < MCCL_PROXY_CONNECTION_ERROR_CAPACITY) {
      pool->connectionErrors[index].result = __atomic_load_n(&connection->asyncResult, __ATOMIC_ACQUIRE);
      __atomic_store_n(&pool->connectionErrors[index].connection, (uintptr_t)connection, __ATOMIC_RELEASE);
      INFO(MCCL_ALL, "Proxy connection %p published async error %d (rank=%d peer=%d channel=%d)",
           connection, pool->connectionErrors[index].result, op->subs[s].rank, op->subs[s].peer, op->subs[s].channelId);
    } else {
      __atomic_store_n(&proxyState->asyncResult, ret, __ATOMIC_RELEASE);
    }
  }
  if (mcclParamProxyErrorAutoAbort() && proxyState->abortFlagDev != nullptr) {
    __atomic_store_n(proxyState->abortFlagDev, 1, __ATOMIC_RELEASE);
  }
}

static mcclResult_t progressOps(struct mcclProxyState* proxyState, struct mcclProxyProgressState* state, struct mcclProxyArgs* opStart, int* idle) {
  struct mcclProxyArgs* prevOp = NULL;
  struct mcclProxyArgs* op = opStart;
  mcclResult_t status = mcclSuccess;
  while (op) {
    if (op->state == mcclProxyOpNone) return mcclInternalError;
    TIME_START(0); TIME_START(1);
    mcclResult_t ret = mcclSuccess;
    for (int s = 0; s < op->nsubs; s++) {
      if (op->subs[s].connection) {
        ret = __atomic_load_n(&op->subs[s].connection->asyncResult, __ATOMIC_ACQUIRE);
        if (ret != mcclSuccess) break;
      }
    }
    if (ret == mcclSuccess) ret = op->progress(proxyState, op);
    if (op->idle) { TIME_STOP(1); TIME_CANCEL(0); } else { TIME_CANCEL(1); TIME_STOP(0); }
    *idle &= op->idle;
    if (op->state == mcclProxyOpNone || ret != mcclSuccess) {
      if (ret != mcclSuccess) {
        if (mcclParamProxyErrorAutoAbort()) publishProxyConnectionError(proxyState, op, ret);
        else if (status == mcclSuccess) status = ret;
      }
      TIME_START(2);
      MCCLCHECK(removeOp(state, &op, &prevOp));
      TIME_STOP(2);
    } else {
      prevOp = op;
      op = op->next;
    }
  }
  return status;
}

MCCL_PARAM(ProxyAppendBatchSize, "PROXY_APPEND_BATCH_SIZE", 16);

static mcclResult_t mcclProxyGetPostedOps(struct mcclProxyState* proxyState, int* added) {
  struct mcclProxyProgressState* state = &proxyState->progressState;
  if (state->opsPool == NULL) return mcclInternalError;
  struct mcclProxyOpsPool* pool = state->opsPool;

  if (state->nextOps != -1) goto process_nextops;

  void* eHandle;
  // If we have ops to progress, no need to block waiting for something to arrive or even wait for the lock
  // to be available. Exit, continue progress, and come back later.
  if (state->active != NULL && (pool->nextOps == -1 || pthread_mutex_trylock(&pool->mutex) != 0)) return mcclSuccess;

  if (state->active == NULL) {
    pthread_mutex_lock(&pool->mutex);
    if (pool->nextOps == -1 && !state->stop) {
      mcclProfilerStartProxyCtrlEvent(proxyState->profilerContext, &eHandle);
      mcclProfilerRecordProxyCtrlEventState(eHandle, 0, mcclProfilerProxyCtrlSleep);
      MCCL_EBPF_USDT_PROBE7(proxy_state, proxyState->tpRank, proxyState->ebpfCommHash, 0,
                            proxyState->musaDev, mcclProfilerProxyCtrlSleep,
                            state->active != nullptr, 0);
      pthread_cond_wait(&pool->cond, &pool->mutex);
      mcclProfilerRecordProxyCtrlEventState(eHandle, 0, mcclProfilerProxyCtrlWakeup);
      MCCL_EBPF_USDT_PROBE7(proxy_state, proxyState->tpRank, proxyState->ebpfCommHash, 0,
                            proxyState->musaDev, mcclProfilerProxyCtrlWakeup,
                            state->active != nullptr, 0);
      mcclProfilerStopProxyCtrlEvent(eHandle);
    }
  }
  state->nextOps = pool->nextOps;
  pool->nextOps = pool->nextOpsEnd = -1;
  pthread_mutex_unlock(&pool->mutex);

process_nextops:
  mcclProfilerStartProxyCtrlEvent(proxyState->profilerContext, &eHandle);
  mcclProfilerRecordProxyCtrlEventState(eHandle, 0, mcclProfilerProxyCtrlAppend);
  MCCL_EBPF_USDT_PROBE7(proxy_state, proxyState->tpRank, proxyState->ebpfCommHash, 0,
                        proxyState->musaDev, mcclProfilerProxyCtrlAppend,
                        state->active != nullptr, 0);
  TIME_START(2);
  int freeOp[MCCL_MAX_PROXY_CONNECTIONS];
  int freeOpEnd[MCCL_MAX_PROXY_CONNECTIONS];
  for (int i = 0; i < proxyState->tpLocalnRanks; i++) freeOp[i] = -1;

  uint64_t lastOpCount = 0;
  int lastPeer = -1;
  int count = 0;
  for (int opIndex = state->nextOps; opIndex != -1;) {
    struct mcclProxyOp* peerOp = pool->ops+opIndex;
    int peer = opIndex / MAX_OPS_PER_PEER;
    if ((lastOpCount && peerOp->opCount != lastOpCount) || ((lastPeer != -1) && peer != lastPeer)) count++;
    if (count == mcclParamProxyAppendBatchSize()+1) break;
    lastOpCount = peerOp->opCount;
    lastPeer = peer;
    if (peerOp->connection == NULL) return mcclInternalError;
    if (peerOp->next != -1) __builtin_prefetch(pool->ops+peerOp->next);
    MCCLCHECK(ProxyAppend(state, peerOp));
    (*added)++;
    int lastOpIndex = opIndex;
    opIndex = peerOp->next;
    // Return op to peer pool
    if (freeOp[peer] == -1) {
      freeOpEnd[peer] = lastOpIndex;
    } else {
      peerOp->next = freeOp[peer];
    }
    freeOp[peer] = lastOpIndex;
    state->nextOps = opIndex;
  }

  for (int i = 0; i < proxyState->tpLocalnRanks; i++) {
    if (freeOp[i] == -1) continue;
    int oldFree = -1, swap = -1, newFree = freeOp[i];
    // prepend the ops freeOp[i]-freeOpEnd[i] in front of the pool->freeOps[i] op
    oldFree = __atomic_load_n(&pool->freeOps[i], __ATOMIC_ACQUIRE);
    do {
      // Coverity gets confused by the complex code structure here.  The previous "for" loop ensures that freeOpEnd[i]
      // is initialized so long as freeOp[i] is initialized (is not -1).  In the current loop we filter out uninitialized
      // freeOp[i], hence ensuring that freeOpEnd[i] is also initialized.
      // coverity[uninit_use:FALSE]
      pool->ops[freeOpEnd[i]].next = swap = oldFree;
      __atomic_compare_exchange_n(&pool->freeOps[i], &oldFree, newFree, true, /*success=*/__ATOMIC_RELEASE, /*failure=*/__ATOMIC_ACQUIRE);
    } while (swap != oldFree);
  }
  mcclProfilerRecordProxyCtrlEventState(eHandle, *added, mcclProfilerProxyCtrlAppendEnd);
  MCCL_EBPF_USDT_PROBE7(proxy_state, proxyState->tpRank, proxyState->ebpfCommHash, 0,
                        proxyState->musaDev, mcclProfilerProxyCtrlAppendEnd,
                        state->active != nullptr, *added);
  mcclProfilerStopProxyCtrlEvent(eHandle);
  TIME_STOP(2);
  return mcclSuccess;
}

#include <signal.h>
static mcclProxyProgressState* mcclLastProxyState;
void mcclDumpProxyState(int signal) {
  dumpProxyState(mcclLastProxyState);
}

MCCL_PARAM(CreateThreadContext, "CREATE_THREAD_CONTEXT", 0);
static int setProxyThreadContext(struct mcclProxyState* proxyState) {
#if MUSART_VERSION >= 39330
  static int createThreadContext = -1;

  if (createThreadContext == -1) {
    createThreadContext = mcclParamCreateThreadContext();
    if (createThreadContext) {
      if (MUPFN(muCtxCreate) == nullptr || MUPFN(muCtxDestroy) == nullptr || MUPFN(muCtxSetCurrent) == nullptr) {
        WARN("Unable to create thread context due to old driver, disabling.");
        createThreadContext = 0;
        goto exit;
      }
    }
  }
  if (createThreadContext) {
    if (proxyState->musaCtx == NULL) {
      if (MUPFN(muCtxCreate(&proxyState->musaCtx,
                            MU_CTX_SCHED_SPIN|MU_CTX_MAP_HOST, proxyState->musaDev)) != MUSA_SUCCESS) {
        WARN("Failed to create MUSA context on device %d", proxyState->musaDev);
        createThreadContext = 0;
        goto exit;
      }
    } else {
      if (MUPFN(muCtxSetCurrent(proxyState->musaCtx)) != MUSA_SUCCESS) {
        WARN("Failed to set MUSA context on device %d", proxyState->musaDev);
        goto exit;
      }
    }
    return 1;
  }
exit:
#endif
  return 0;
}

// Set to SIGUSR1 or SIGUSR2 to help debug proxy state during hangs
MCCL_PARAM(ProxyDumpSignal, "PROXY_DUMP_SIGNAL", -1);
MCCL_PARAM(ProgressAppendOpFreq, "PROGRESS_APPENDOP_FREQ", 8);

static inline void publishProxyAsyncError(struct mcclProxyState* proxyState, mcclResult_t ret) {
  if (!mcclParamProxyErrorAutoAbort()) {
    __atomic_store_n(&proxyState->asyncResult, ret, __ATOMIC_RELEASE);
    return;
  }
  mcclResult_t expected = mcclSuccess;
  bool firstError = __atomic_compare_exchange_n(&proxyState->asyncResult, &expected, ret, false,
                                                 __ATOMIC_RELEASE, __ATOMIC_RELAXED);
  if (firstError && proxyState->abortFlagDev != nullptr) {
    __atomic_store_n(proxyState->abortFlagDev, 1, __ATOMIC_RELEASE);
    INFO(MCCL_ALL, "Proxy published async error %d and requested device abort", ret);
  }
}

static cpu_set_t proxyCpuset;
static pthread_once_t proxyCpusetOnce = PTHREAD_ONCE_INIT;
void proxyCpusetOnceFunc() {
  const char* setEnv = mcclGetEnv("MCCL_PROXY_CPUSET");
  if (setEnv) {
    mcclResult_t res = mcclStrListToCpuset(setEnv, &proxyCpuset);
    if (res != mcclSuccess) {
      INFO(MCCL_ENV, "failed to decode MCCL_PROXY_CPUSET=%s. Ignoring", setEnv);
      goto fail;
    }
    // debug info
    char msg[1024] = {0};
    cpu_set_t currSet;
    sched_getaffinity(0, sizeof(cpu_set_t), &currSet);
    (void)mcclCpusetToStrList(&currSet, msg, sizeof(msg));
    snprintf(msg + strlen(msg), sizeof(msg) - strlen(msg), " changed to ");
    (void)mcclCpusetToStrList(&proxyCpuset, msg + strlen(msg), sizeof(msg) - strlen(msg));
    INFO(MCCL_ENV, "MCCL_PROXY_CPUSET = %s: %s", setEnv, msg);
    return;
  }
  // if we arrive here we have either no env or we have failed to decode it
fail:
  CPU_ZERO(&proxyCpuset);
  return;
}

void* mcclProxyProgress(void *proxyState_) {
  struct mcclProxyState* proxyState = (struct mcclProxyState*)proxyState_;

  // This thread is created by proxyService, therefore setting the affinity is not needed.
  INFO(MCCL_INIT, "[Proxy Progress] Device %d CPU core %d", proxyState->musaDev, sched_getcpu());

  if (setProxyThreadContext(proxyState)) {
    INFO(MCCL_INIT, "[Proxy Progress] Set MUSA context on device %d", proxyState->musaDev);
  } else if (musaSetDevice(proxyState->musaDev) != musaSuccess) {
    WARN("[Proxy Progress] Failed to set MUSA device %d", proxyState->musaDev);
  }

  struct mcclProxyProgressState* state = &proxyState->progressState;
  state->nextOps = -1;
  const int sig = mcclParamProxyDumpSignal();
  if (sig != -1) signal(sig, mcclDumpProxyState);
  mcclLastProxyState = state;
  char threadName[MCCL_THREAD_NAMELEN];
  snprintf(threadName, MCCL_THREAD_NAMELEN, "MCCL Progress%2d", proxyState->musaDev);
  mttxNameOsThreadA(syscall(SYS_gettid), threadName);

  int lastIdle = 0;
  /* Too frequent call of mcclProxyGetPostedOps() will result in perf regression for small message
   * communication. proxyOpAppendCounter is a counter that helps us decide if we need to append proxy ops.
   * After each progress, proxyOpAppendCounter will increase by 1 and compare with environment variable
   * mcclParamProgressAppendOpFreq(). If they are equal, we will append proxy ops. This will decrease the
   * frequency of calling mcclProxyGetPostedOps() and reduce the perf impact. */
  int proxyOpAppendCounter = 0;
  do {
    int idle = 1;
    mcclResult_t ret = progressOps(proxyState, state, state->active, &idle);
    if (ret != mcclSuccess) {
      publishProxyAsyncError(proxyState, ret);
      INFO(MCCL_ALL,"%s:%d -> %d [Progress Thread]", __FILE__, __LINE__, ret);
      break;
    }
    if ((lastIdle == 0 && idle == 1) || (lastIdle == 1 && idle == 0)) {
      void* eHandle;
      mcclProfilerStartProxyCtrlEvent(proxyState->profilerContext, &eHandle);
      if (lastIdle == 0 && idle == 1) mcclProfilerRecordProxyCtrlEventState(eHandle, 0, mcclProfilerProxyCtrlIdle);
      if (lastIdle == 1 && idle == 0) mcclProfilerRecordProxyCtrlEventState(eHandle, 0, mcclProfilerProxyCtrlActive);
      if (lastIdle == 0 && idle == 1) {
        MCCL_EBPF_USDT_PROBE7(proxy_state, proxyState->tpRank, proxyState->ebpfCommHash, 0,
                              proxyState->musaDev, mcclProfilerProxyCtrlIdle,
                              state->active != nullptr, 0);
      }
      if (lastIdle == 1 && idle == 0) {
        MCCL_EBPF_USDT_PROBE7(proxy_state, proxyState->tpRank, proxyState->ebpfCommHash, 0,
                              proxyState->musaDev, mcclProfilerProxyCtrlActive,
                              state->active != nullptr, 0);
      }
      mcclProfilerStopProxyCtrlEvent(eHandle);
    }
    if (idle || !state->active || (++proxyOpAppendCounter == mcclParamProgressAppendOpFreq())) {
      int added = 0;
      proxyOpAppendCounter = 0;
      TIME_START(3);
      ret = mcclProxyGetPostedOps(proxyState, &added);
      if (added) { TIME_STOP(3); } else { TIME_CANCEL(3); }
      if (ret != mcclSuccess) {
        publishProxyAsyncError(proxyState, ret);
        INFO(MCCL_ALL,"%s:%d -> %d [Progress Thread]", __FILE__, __LINE__, ret);
      }
      if (added == 0) {
        sched_yield(); // No request progressed. Let others run.
      }
    }
    lastIdle = idle;
  } while ((state->stop == 0 || (state->stop == 1 && state->active)) && __atomic_load_n(proxyState->abortFlag, __ATOMIC_ACQUIRE) == 0);
  return NULL;
}

mcclResult_t mcclProxyStart(struct mcclComm* comm) {
  struct mcclProxyOps* proxyOps = comm->proxyState->proxyOps;
  if (proxyOps == NULL) return mcclSuccess;
  TIME_START(1);
  for (int r = 0; r < comm->sharedRes->tpNLocalRanks; r++) {
    struct mcclProxyOps* ops = proxyOps + r;
    if (ops->pool == NULL || ops->nextOps == -1) continue;
    MCCLCHECK(mcclProxyPost(ops->pool, ops->nextOps, ops->nextOpsEnd));
    ops->nextOps = ops->nextOpsEnd = -1;
    ops->count = 0;
  }
  comm->opCount++;
  TIME_STOP(1);
  return mcclSuccess;
}

static mcclResult_t mcclProxyProgressCreate(struct mcclProxyState* proxyState) {
  struct mcclProxyProgressState* state = &proxyState->progressState;
  if (!state->thread) {
    PTHREADCHECK(pthread_create(&state->thread, NULL, mcclProxyProgress, proxyState), "pthread_create");
    mcclSetThreadName(state->thread, "MCCL Progress%2d", proxyState->tpLocalnRanks);
  }
  return mcclSuccess;
}

mcclResult_t mcclProxyProgressDestroy(struct mcclProxyState* proxyState) {
  struct mcclProxyProgressState* state = &proxyState->progressState;

  // Request the proxy to stop and then wake it
  if (state->opsPool) {
    pthread_mutex_lock(&state->opsPool->mutex);
    state->stop = 1;
    pthread_cond_signal(&state->opsPool->cond);
    pthread_mutex_unlock(&state->opsPool->mutex);
    PTHREADCHECK(pthread_join(state->thread, NULL), "pthread_join");
  }

  // Free off any memory allocated for the proxy arg pools
  while (state->pools != NULL) {
    struct mcclProxyPool *next = state->pools->next;
    free(state->pools);
    state->pools = next;
  }

  TIME_PRINT("Proxy");
  return mcclSuccess;
}

#define MCCL_PROXY_CONN_POOL_SIZE_POW2 7
#define MCCL_PROXY_CONN_POOL_SIZE (1<<(MCCL_PROXY_CONN_POOL_SIZE_POW2))
#define MCCL_PROXY_CONN_POOL_MASK ((MCCL_PROXY_CONN_POOL_SIZE)-1)
struct mcclProxyConnectionPool {
  struct mcclProxyConnection** pools;
  int banks;
  int offset;
};

static mcclResult_t mcclProxyNewConnection(struct mcclProxyConnectionPool* pool, int* id) {
  if (pool->offset == MCCL_PROXY_CONN_POOL_SIZE) {
    MCCLCHECK(mcclRealloc(&pool->pools, pool->banks, pool->banks+1));
    MCCLCHECK(mcclCalloc(pool->pools+pool->banks, MCCL_PROXY_CONN_POOL_SIZE));
    pool->banks++;
    pool->offset = 0;
  }
  *id = ((pool->banks-1) << MCCL_PROXY_CONN_POOL_SIZE_POW2) + pool->offset;
  pool->offset++;
  return mcclSuccess;
}

static mcclResult_t mcclProxyGetConnection(struct mcclProxyConnectionPool* pool, int id, struct mcclProxyConnection** conn) {
  int bank = id>>MCCL_PROXY_CONN_POOL_SIZE_POW2;
  int offset = id&MCCL_PROXY_CONN_POOL_MASK;
  if ((pool->pools == NULL) || (bank > pool->banks) || (pool->pools[bank] == NULL)) return mcclInternalError;
  *conn = pool->pools[bank]+offset;
  return mcclSuccess;
}

static mcclResult_t proxyFree(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState) {
  if (connection->send) {
    if (mcclTransports[connection->transport]->send.proxyFree) {
      MCCLCHECK(mcclTransports[connection->transport]->send.proxyFree(connection, proxyState));
    }
  } else {
    if (mcclTransports[connection->transport]->recv.proxyFree) {
      MCCLCHECK(mcclTransports[connection->transport]->recv.proxyFree(connection, proxyState));
    }
  }
  return mcclSuccess;
}

static mcclResult_t mcclProxyFreeConnections(struct mcclProxyConnectionPool* pool, struct mcclProxyState* proxyState) {
  for (int b=0; b<pool->banks; b++) {
    int max = b == pool->banks-1 ? pool->offset : MCCL_PROXY_CONN_POOL_SIZE;
    for (int i=0; i<max; i++) {
      mcclProxyConnection *connection = pool->pools[b]+i;
      if (connection->state != connUninitialized) {
        MCCLCHECK(proxyFree(connection, proxyState));
      }
    }
    free(pool->pools[b]);
  }
  free(pool->pools);
  return mcclSuccess;
}

#include "transport.h"

struct mcclProxyInitReq {
  int transport;
  int send;
  int tpLocalRank;
  int tpRank;
  int sameProcess;
};

struct mcclProxyInitResp {
  mcclProxyConnection* connection;
  char devShmPath[6]; // "XXXXXX" - May or may not be set
};

mcclResult_t mcclProxyConnect(struct mcclComm* comm, int transport, int send, int proxyRank, struct mcclProxyConnector* proxyConn) {
  struct mcclSocket* sock;
  int ready;
  struct mcclProxyState* sharedProxyState = comm->proxyState;
  int tpProxyRank = comm->topParentRanks[proxyRank];

  proxyConn->sameProcess = ((comm->peerInfo[proxyRank].hostHash == comm->peerInfo[comm->rank].hostHash) &&
                            (comm->peerInfo[proxyRank].pidHash == comm->peerInfo[comm->rank].pidHash)) ? 1 : 0;
  // Keep one connection per local rank
  proxyConn->connection = NULL;
  proxyConn->tpRank = tpProxyRank;
  proxyConn->rank = proxyRank;
  if (sharedProxyState->peerSocks == NULL) {
    MCCLCHECK(mcclCalloc(&sharedProxyState->peerSocks, comm->sharedRes->tpNLocalRanks));
    MCCLCHECK(mcclCalloc(&sharedProxyState->proxyOps, comm->sharedRes->tpNLocalRanks));
    MCCLCHECK(mcclCalloc(&sharedProxyState->sharedDevMems, comm->sharedRes->tpNLocalRanks));
    for (int i = 0; i < comm->sharedRes->tpNLocalRanks; ++i) {
      MCCLCHECK(mcclSocketSetFd(-1, &sharedProxyState->peerSocks[i]));
    }
  }

  proxyConn->tpLocalRank = comm->sharedRes->tpRankToLocalRank[proxyConn->tpRank];
  sock = sharedProxyState->peerSocks + proxyConn->tpLocalRank;
  MCCLCHECK(mcclSocketReady(sock, &ready));
  if (!ready) {
    MCCLCHECK(mcclSocketInit(sock, sharedProxyState->peerAddresses+proxyConn->tpRank, comm->sharedRes->magic, mcclSocketTypeProxy, comm->abortFlag));
    MCCLCHECK(mcclSocketConnect(sock));
  }

  struct mcclProxyInitReq req = {0};
  req.transport = transport;
  req.send = send;
  req.tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  req.tpRank = comm->topParentRanks[comm->rank];
  req.sameProcess = proxyConn->sameProcess;

  struct mcclProxyInitResp resp = {0};
  // This usually sends proxyConn->connection to identify which connection this is.
  // However, this is part of the response and therefore is ignored
  MCCLCHECK(mcclProxyCallBlocking(comm, proxyConn, mcclProxyMsgInit, &req, sizeof(req), &resp, sizeof(resp)));
  proxyConn->connection = resp.connection;

  // If we need proxy progress, map progress ops
  struct mcclTransportComm* tcomm = send ? &mcclTransports[transport]->send : &mcclTransports[transport]->recv;
  if (tcomm->proxyProgress) {
    char poolPath[] = "/dev/shm/mccl-XXXXXX";
    strncpy(poolPath+sizeof("/dev/shm/mccl-")-1, resp.devShmPath, sizeof("XXXXXX")-1);
    struct mcclProxyOps* proxyOps = sharedProxyState->proxyOps + proxyConn->tpLocalRank;
    if (proxyOps->pool == NULL) {
      MCCLCHECK(mcclShmOpen(poolPath, sizeof(poolPath), sizeof(struct mcclProxyOpsPool), (void**)(&proxyOps->pool), NULL, -1, &proxyOps->handle));
      proxyOps->nextOps = proxyOps->nextOpsEnd = proxyOps->freeOp = -1;
    }
  }
  proxyConn->initialized = true;
  INFO(MCCL_NET|MCCL_PROXY, "Connected to proxy localRank %d -> connection %p", proxyConn->tpLocalRank, proxyConn->connection);
  return mcclSuccess;
}

static mcclResult_t proxyConnectorAsyncError(struct mcclComm* comm, struct mcclProxyConnector* proxyConn) {
  if (!proxyConn->initialized || proxyConn->connection == nullptr || comm->proxyState->proxyOps == nullptr) return mcclSuccess;
  struct mcclProxyOps* proxyOps = comm->proxyState->proxyOps + proxyConn->tpLocalRank;
  struct mcclProxyOpsPool* pool = proxyOps->pool;
  if (pool == nullptr) return mcclSuccess;
  int count = __atomic_load_n(&pool->connectionErrorCount, __ATOMIC_ACQUIRE);
  count = std::min(count, MCCL_PROXY_CONNECTION_ERROR_CAPACITY);
  uintptr_t connection = (uintptr_t)proxyConn->connection;
  for (int i = 0; i < count; i++) {
    if (__atomic_load_n(&pool->connectionErrors[i].connection, __ATOMIC_ACQUIRE) == connection)
      return pool->connectionErrors[i].result;
  }
  return mcclSuccess;
}

mcclResult_t mcclProxyGetAsyncError(struct mcclComm* comm, mcclResult_t* asyncError) {
  *asyncError = mcclSuccess;
  if (comm->proxyState == nullptr) return mcclSuccess;
  *asyncError = __atomic_load_n(&comm->proxyState->asyncResult, __ATOMIC_ACQUIRE);
  if (*asyncError != mcclSuccess || !mcclParamProxyErrorAutoAbort()) return mcclSuccess;
  if (comm->finalizeCalled) return mcclSuccess;
  for (int c = 0; c < comm->nChannels && *asyncError == mcclSuccess; c++) {
    struct mcclChannel* channel = comm->channels + c;
    if (channel->id == -1 || channel->peers == nullptr) continue;
    for (int r = 0; r < comm->nRanks && *asyncError == mcclSuccess; r++) {
      struct mcclChannelPeer* peer = channel->peers[r];
      if (peer == nullptr) continue;
      for (int b = 0; b < MCCL_MAX_CONNS; b++) {
        *asyncError = proxyConnectorAsyncError(comm, &peer->send[b].proxyConn);
        if (*asyncError == mcclSuccess) *asyncError = proxyConnectorAsyncError(comm, &peer->recv[b].proxyConn);
        if (*asyncError != mcclSuccess) break;
      }
    }
  }
  if (*asyncError != mcclSuccess && comm->abortFlagDev != nullptr)
    __atomic_store_n(comm->abortFlagDev, 1, __ATOMIC_RELEASE);
  return mcclSuccess;
}

// UDS support
mcclResult_t mcclProxyCallBlockingUDS(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, int type, void* reqBuff, int reqSize, void* respBuff, int respSize, int* reqFd, int *respFd) {
  mcclResult_t res = mcclSuccess;
  struct mcclIpcSocket ipcSock = { 0 };
  void *opId;
  MCCLCHECK(getRandomData(&opId, sizeof(opId)));
  int reqFdtmp = -1;

  int rank = comm->topParentLocalRanks[comm->localRank];
  struct mcclProxyState* sharedProxyState = comm->proxyState;
  uint64_t pidHash = sharedProxyState->peerAddressesUDS[proxyConn->tpRank];

  INFO(MCCL_PROXY, "ProxyCall UDS comm %p rank %d tpRank %d(%lx) reqSize %d respSize %d respFd %p opId %p",
       comm, rank, proxyConn->tpRank, pidHash, reqSize, respSize, respFd, opId);

  // muMem: Create a UDS socket to receive the response
  MCCLCHECK(mcclIpcSocketInit(&ipcSock, rank, (uint64_t)opId, comm->abortFlag));

  if (reqFd) {
    reqFdtmp = *reqFd;
  } else {
    // give a dummy fd for the other side of UDS socket
    MCCLCHECK(mcclIpcSocketGetFd(&ipcSock, &reqFdtmp));
  }

  mcclIpcHdr hdr;
  memset(&hdr, '\0', sizeof(hdr));
  hdr.type = type;
  hdr.rank = rank;
  hdr.reqSize = reqSize;
  hdr.respSize = respSize;
  hdr.opId = opId;

  assert(reqSize <= sizeof(hdr.data));
  memcpy(&hdr.data, reqBuff, reqSize);
  MCCLCHECKGOTO(mcclIpcSocketSendMsg(&ipcSock, &hdr, sizeof(hdr), reqFdtmp, proxyConn->tpRank, pidHash), res, error);
  MCCLCHECKGOTO(mcclIpcSocketRecvMsg(&ipcSock, respBuff, respSize, respFd), res, error);
  MCCLCHECKGOTO(mcclIpcSocketClose(&ipcSock), res, error);

  INFO(MCCL_PROXY, "ProxyCall UDS comm %p rank %d tpRank %d(%lx) reqSize %d respSize %d respFd %d opId %p - DONE",
       comm, rank, proxyConn->tpRank, pidHash, reqSize, respSize, (respFd ? *respFd : -1), opId);

  return res;

error:
  MCCLCHECK(mcclIpcSocketClose(&ipcSock));
  WARN("mcclProxyCallBlockingUDS call to tpRank %d(%lx) failed : %d", proxyConn->tpRank, pidHash, res);
  return res;
}

// muMem API support
// The request/response is sent out-of-band using mcclIpcSocket for this specific command
mcclResult_t mcclProxyClientGetFdBlocking(struct mcclComm* comm, int proxyRank, void *handle, int* convertedFd) {
  mcclResult_t ret = mcclSuccess;

  // Request the allocation of a UDS fd for the handle
  if (comm->gproxyConn[proxyRank].initialized == false) {
    MCCLCHECKGOTO(mcclProxyConnect(comm, TRANSPORT_P2P, 1, proxyRank, &comm->gproxyConn[proxyRank]), ret, error);
  }
  MCCLCHECKGOTO(mcclProxyCallBlockingUDS(comm, &comm->gproxyConn[proxyRank], mcclProxyMsgGetFd, handle, sizeof(MUmemGenericAllocationHandle), NULL, 0, NULL, convertedFd), ret, error);

  // We have now received the converted fd over UDS
  INFO(MCCL_PROXY, "UDS: ClientGetFd handle 0x%lx tpRank %d returned fd %d sameProcess %d", *(uint64_t*)handle, comm->topParentRanks[proxyRank], *convertedFd, comm->gproxyConn[proxyRank].sameProcess);

  return ret;

error:
  WARN("mcclProxyClientGetFd call to tpRank %d handle 0x%lx failed : %d", comm->topParentRanks[proxyRank], *(uint64_t*)handle, ret);
  return ret;
}

mcclResult_t mcclProxyClientQueryFdBlocking(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, int localFd, int* rmtFd) {
  mcclResult_t ret = mcclSuccess;
  MCCLCHECKGOTO(mcclProxyCallBlockingUDS(comm, proxyConn, mcclProxyMsgQueryFd, NULL, 0, (void*)rmtFd, sizeof(int), &localFd, NULL), ret, fail);
exit:
  // We have now received the converted fd over UDS
  INFO(MCCL_PROXY, "UDS: ClientQueryFd localFd %d tpRank %d remote fd %d sameProcess %d", localFd, proxyConn->tpRank, *rmtFd, proxyConn->sameProcess);
  return ret;
fail:
  WARN("mcclProxyClientQueryFdBlocking call to tpRank %d localFd %d failed : %d", proxyConn->tpRank, localFd, ret);
  goto exit;
}

const char* mcclProxyMsgTypeStr[] = { "Unknown", "Init", "SharedInit", "Setup", "Connect", "Start", "Close", "Abort", "Stop", "GetFd", "QueryFd", "Register", "Deregister" };
mcclResult_t mcclProxyCallAsync(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, int type, void* reqBuff, int reqSize, int respSize, void* opId) {
  struct mcclSocket* sock;
  mcclResult_t ret = mcclSuccess;
  struct mcclProxyState* sharedProxyState = comm->proxyState;

  if (sharedProxyState->peerSocks == NULL) return mcclInternalError;

  sock = sharedProxyState->peerSocks + proxyConn->tpLocalRank;

  MCCLCHECKGOTO(mcclSocketSend(sock, &type, sizeof(int)), ret, error);
  MCCLCHECKGOTO(mcclSocketSend(sock, &proxyConn->connection, sizeof(void*)), ret, error);
  MCCLCHECKGOTO(mcclSocketSend(sock, &reqSize, sizeof(int)), ret, error);
  MCCLCHECKGOTO(mcclSocketSend(sock, &respSize, sizeof(int)), ret, error);
  if (reqSize) MCCLCHECKGOTO(mcclSocketSend(sock, reqBuff, reqSize), ret, error);

  // Send opId to proxy
  MCCLCHECKGOTO(mcclSocketSend(sock, &opId, sizeof(opId)), ret, error);

  // Add proxyOp to expected response queue
  MCCLCHECK(expectedProxyResponseEnqueue(sharedProxyState, opId, respSize));

  return mcclSuccess;
error:
  return ret;
}

mcclResult_t mcclPollProxyResponse(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, void* respBuff, void* opId) {
  struct mcclProxyState* sharedProxyState = comm->proxyState;
  // Receive the connection pointer from the Proxy
  if (__atomic_load_n(comm->abortFlag, __ATOMIC_ACQUIRE)) {
    WARN("Comm %p is in abort state", comm);
    return mcclInternalError;
  }
  if (sharedProxyState->peerSocks == NULL) return mcclInternalError;

  // Check response queue
  int found = 0;
  mcclResult_t res = expectedProxyResponseDequeue(sharedProxyState, opId, respBuff, &found);
  if (found == 0) {
    // Attempt to read in a new response header from the proxy thread
    struct mcclSocket* sock = sharedProxyState->peerSocks + proxyConn->tpLocalRank;
    mcclProxyRpcResponseHeader resp = {0};
    int offset = 0;
    if (mcclSuccess != mcclSocketProgress(MCCL_SOCKET_RECV, sock, &resp, sizeof(resp), &offset)) {
      WARN("Socket recv failed while polling for opId=%p", opId);
      return mcclInternalError;
    }

    if (offset == 0) {
      return mcclInProgress;
    // If we've returned a partial response, block to receive the rest of it
    } else if (offset < sizeof(resp)) {
      while (offset < sizeof(resp))
        MCCLCHECK(mcclSocketProgress(MCCL_SOCKET_RECV, sock, &resp, sizeof(resp), &offset));
    }

    INFO(MCCL_PROXY, "mcclPollProxyResponse Received new opId=%p", resp.opId);

    // If there's a respSize to recv
    if (resp.respSize > 0) {
      if (resp.opId != opId) {
        // Unexpected response, need to buffer the socket data
        respBuff = malloc(resp.respSize);
      }
      assert(respBuff != NULL);
      MCCLCHECK(mcclSocketRecv(sock, respBuff, resp.respSize));
    }

    if (resp.opId == opId) {
      INFO(MCCL_PROXY, "resp.opId=%p matches expected opId=%p", resp.opId, opId);
      MCCLCHECK(expectedProxyResponseRemove(sharedProxyState, resp.opId));
      return resp.res;
    } else {
      INFO(MCCL_PROXY, "Queuing opId=%p respBuff=%p respSize=%d", resp.opId, respBuff, resp.respSize);
      // Store the result and mark response as completed
      MCCLCHECK(expectedProxyResponseStore(sharedProxyState, resp.opId, respBuff, resp.respSize, resp.res));
      return mcclInProgress;
    }
  } else {
    INFO(MCCL_PROXY, "mcclPollProxyResponse Dequeued cached opId=%p", opId);
  }

  return res;
}

mcclResult_t mcclProxyCallBlocking(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, int type, void* reqBuff, int reqSize, void* respBuff, int respSize) {
  // Alloc some memory to act as a handle
  mcclResult_t res = mcclSuccess;
  void* opId = malloc(1);

  MCCLCHECKGOTO(mcclProxyCallAsync(comm, proxyConn, type, reqBuff, reqSize, respSize, opId), res, fail);

  do {
    res = mcclPollProxyResponse(comm, proxyConn, respBuff, opId);
  } while (res == mcclInProgress);

exit:
  free(opId);
  return res;
fail:
  goto exit;
}

static mcclResult_t proxyProgressInit(struct mcclProxyState* proxyState) {
  struct mcclProxyProgressState* state = &proxyState->progressState;
  if (state->opsPool == NULL) {
    int size = sizeof(struct mcclProxyOpsPool);
    struct mcclProxyOpsPool* pool = NULL;

    char shmPath[sizeof("/dev/shm/mccl-XXXXXX")];
    shmPath[0] = '\0';
    MCCLCHECK(mcclShmOpen(shmPath, sizeof(shmPath), size, (void**)&pool, NULL, proxyState->tpLocalnRanks, &state->handle));
    // Init pool
    pool->nextOps = -1;

    for (int r = 0; r < proxyState->tpLocalnRanks; r++) {
      pool->freeOps[r] = r*MAX_OPS_PER_PEER;
      for (int i=0; i<MAX_OPS_PER_PEER-1; i++) pool->ops[r*MAX_OPS_PER_PEER+i].next = r*MAX_OPS_PER_PEER+i+1;
      pool->ops[(r+1)*MAX_OPS_PER_PEER-1].next = -1;
    }

    // Setup mutex/cond to work inter-process
    pthread_mutexattr_t mutexAttr;
    pthread_mutexattr_init(&mutexAttr);
    pthread_mutexattr_setpshared(&mutexAttr, PTHREAD_PROCESS_SHARED);
    pthread_mutex_init(&pool->mutex, &mutexAttr);
    pthread_mutexattr_destroy(&mutexAttr);
    pthread_condattr_t condAttr;
    pthread_condattr_init(&condAttr);
    pthread_condattr_setpshared(&condAttr, PTHREAD_PROCESS_SHARED);
    pthread_cond_init(&pool->cond, &condAttr);
    pthread_condattr_destroy(&condAttr);
    state->opsPool = pool;

    memcpy(state->opsPoolShmSuffix, shmPath+sizeof("/dev/shm/mccl-")-1, sizeof("XXXXXX")-1);

    // All ops structures are created, we can start the progress thread
    MCCLCHECK(mcclProxyProgressCreate(proxyState));
  }
  return mcclSuccess;
}

static void proxyOpsFree(struct mcclProxyState* proxyState) {
  struct mcclProxyProgressState* state = &proxyState->progressState;
  if (mcclShmClose(state->handle) != mcclSuccess) {
    WARN("[Service thread] shm close failed");
  }
}

mcclResult_t mcclProxyShmUnlink(struct mcclComm* comm) {
  struct mcclProxyProgressState* state = &comm->proxyState->progressState;
  if (state->opsPool == NULL) return mcclSuccess;

  if (mcclShmUnlink(state->handle) != mcclSuccess) {
    WARN("[Service thread] proxy ops shm unlink failed");
  }
  return mcclSuccess;
}

static mcclResult_t proxyConnInit(struct mcclProxyLocalPeer* peer, struct mcclProxyConnectionPool* connectionPool, struct mcclProxyState* proxyState, mcclProxyInitReq* req, mcclProxyInitResp* resp, struct mcclProxyConnection** connection) {
  int id;
  MCCLCHECK(mcclProxyNewConnection(connectionPool, &id));
  MCCLCHECK(mcclProxyGetConnection(connectionPool, id, connection));

  (*connection)->sock = &peer->sock;
  (*connection)->transport = req->transport;
  (*connection)->send = req->send;
  (*connection)->tpLocalRank = req->tpLocalRank;
  (*connection)->sameProcess = req->sameProcess;
  peer->tpLocalRank = req->tpLocalRank;
  peer->tpRank = req->tpRank;

  resp->connection = *connection;

  (*connection)->tcomm = (*connection)->send ? &mcclTransports[(*connection)->transport]->send : &mcclTransports[(*connection)->transport]->recv;
  // If we need proxy progress, let's allocate ops and start the thread
  if ((*connection)->tcomm->proxyProgress) {
    MCCLCHECK(proxyProgressInit(proxyState));
    struct mcclProxyProgressState* state = &proxyState->progressState;
    strncpy(resp->devShmPath, state->opsPoolShmSuffix, sizeof(resp->devShmPath));
  }
  INFO(MCCL_NET|MCCL_PROXY, "New proxy %s connection %d from local rank %d, transport %d", (*connection)->send ? "send":"recv", id, (*connection)->tpLocalRank, (*connection)->transport);
  __atomic_store_n(&(*connection)->state, connInitialized, __ATOMIC_RELEASE);
  return mcclSuccess;
}

static mcclResult_t proxyQueryFd(struct mcclProxyState* proxyState, int rank, void *opId, int rmtFd) {
#if MUSART_VERSION >= 39330
  struct mcclIpcSocket ipcSock = { 0 };
  uint64_t hash = (uint64_t) opId;
  mcclResult_t ret = mcclSuccess;

  MCCLCHECKGOTO(mcclIpcSocketInit(&ipcSock, proxyState->tpRank, hash^1, proxyState->abortFlag), ret, exit);
  MCCLCHECKGOTO(mcclIpcSocketSendMsg(&ipcSock, &rmtFd, sizeof(int), -1, rank, hash), ret, exit);
exit:
  MCCLCHECK(mcclIpcSocketClose(&ipcSock));
  return mcclSuccess;
#else
  return mcclInternalError;
#endif
}

// muMem API support
static mcclResult_t proxyGetFd(struct mcclProxyState* proxyState, int rank, void *opId, uint64_t handle) {
#if MUSART_VERSION >= 39330
  // muMem API support
  mcclResult_t ret = mcclSuccess;
  struct mcclIpcSocket ipcSock = { 0 };
  uint64_t hash = (uint64_t) opId;
  INFO(MCCL_PROXY, "UDS proxyGetFd received handle 0x%lx peer %d opId %lx", handle, rank, hash);

  MUmemAllocationHandleType type = MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  int fd = -1;

  MUCHECK(muMemExportToShareableHandle(&fd, handle, type, 0));
  // Send back the converted fd using UDS
  MCCLCHECKGOTO(mcclIpcSocketInit(&ipcSock, proxyState->tpRank, hash^1, proxyState->abortFlag), ret, error);
  MCCLCHECKGOTO(mcclIpcSocketSendFd(&ipcSock, fd, rank, hash), ret, error);
error:
  MCCLCHECK(mcclIpcSocketClose(&ipcSock));
  // We can now safely close the exported fd
  SYSCHECK(close(fd), "close");
  return ret;
#else
  return mcclInternalError;
#endif
}

static mcclResult_t proxyProgressAsync(struct mcclProxyAsyncOp* op, struct mcclProxyState* proxyState, int* asyncOpCount, struct mcclProxyLocalPeer* peer, struct mcclProxyConnectionPool* connectionPool) {
  int done = 1;
  mcclResult_t res = mcclInternalError;
  if (op->type == mcclProxyMsgSetup) {
    TRACE(MCCL_PROXY, "proxyProgressAsync::proxySetup() opId=%p", op->opId);
    res = op->connection->tcomm->proxySetup(op->connection, proxyState, op->reqBuff, op->reqSize, op->respBuff, op->respSize, &done);
  } else if (op->type == mcclProxyMsgConnect) {
    TRACE(MCCL_PROXY, "proxyProgressAsync::proxyConnect() opId=%p op.reqBuff=%p", op->opId, op->reqBuff);
    res = op->connection->tcomm->proxyConnect(op->connection, proxyState, op->reqBuff, op->reqSize, op->respBuff, op->respSize, &done);
  } else if (op->type == mcclProxyMsgSharedInit) {
    int nChannels = (int) *op->reqBuff;
    TRACE(MCCL_PROXY, "proxyProgressAsync::mcclProxyMsgSharedInit opId=%p op.reqBuff=%p nChannels=%d", op->opId, op->reqBuff, nChannels);
    if (op->connection->tcomm->proxySharedInit) res = op->connection->tcomm->proxySharedInit(op->connection, proxyState, nChannels);
    __atomic_store_n(&op->connection->state, connSharedInitialized, __ATOMIC_RELEASE);
  }
  else if (op->type == mcclProxyMsgInit) {
    TRACE(MCCL_PROXY, "proxyProgressAsync::mcclProxyMsgInit opId=%p op.reqBuff=%p", op->opId, op->reqBuff);
    res = proxyConnInit(peer, connectionPool, proxyState, (mcclProxyInitReq*) op->reqBuff, (mcclProxyInitResp*) op->respBuff, &op->connection);
  } else if (op->type == mcclProxyMsgRegister) {
    TRACE(MCCL_PROXY, "proxyProgressAsync::mcclProxyMsgRegister opId=%p op.reqBuff=%p, op->reqSize=%d, op->respSize=%d", op->opId, op->reqBuff, op->reqSize, op->respSize);
    res = op->connection->tcomm->proxyRegister(op->connection, proxyState, op->reqBuff, op->reqSize, op->respBuff, op->respSize, &done);
  } else if (op->type == mcclProxyMsgDeregister) {
    TRACE(MCCL_PROXY, "proxyProgressAsync::mcclProxyMsgDeregister opId=%p op.reqBuff=%p, op->reqSize=%d, op->respSize=%d", op->opId, op->reqBuff, op->reqSize, op->respSize);
    res = op->connection->tcomm->proxyDeregister(op->connection, proxyState, op->reqBuff, op->reqSize, &done);
  } else return mcclInternalError;

  if (done) {
    INFO(MCCL_PROXY, "proxyProgressAsync opId=%p op.type=%d op.reqBuff=%p op.respSize=%d done", op->opId, op->type, op->reqBuff, op->respSize);
    if (op->type == mcclProxyMsgSetup)
      __atomic_store_n(&op->connection->state, connSetupDone, __ATOMIC_RELEASE);
    else if (op->type == mcclProxyMsgConnect)
      __atomic_store_n(&op->connection->state, connConnected, __ATOMIC_RELEASE);
    /* if setup or connect is done, we should not return any error at this point since
     * mcclSocketSend might already send the respBuff to the requester. If we still choose
     * to abort and close the connection, it can cause segfault if the requester is using
     * the respBuff. */

    mcclProxyRpcResponseHeader resp = {op->opId, res, op->respSize};

    // Send the opId for referencing async operation
    MCCLCHECK(mcclSocketSend(op->connection->sock, &resp, sizeof(resp)));

    if (op->respSize) {
      // Send the response
      MCCLCHECK(mcclSocketSend(op->connection->sock, op->respBuff, op->respSize));
    }

    asyncProxyOpDequeue(peer, op);
    (*asyncOpCount)--;
    return mcclSuccess;

  } else if (__atomic_load_n(proxyState->abortFlag, __ATOMIC_ACQUIRE) != 0) {
    return mcclInternalError;
  }

  return mcclInProgress;
}

static mcclResult_t proxyServiceInitOp(int type, struct mcclProxyLocalPeer* peer, struct mcclProxyConnectionPool* connectionPool, struct mcclProxyState* proxyState, int* asyncOpCount) {
  mcclResult_t ret = mcclSuccess;
  struct mcclSocket* sock = &peer->sock;
  struct mcclProxyAsyncOp* asyncOp;
  MCCLCHECK(mcclCalloc(&asyncOp, 1));

  asyncOp->type = type;
  MCCLCHECKGOTO(mcclSocketRecv(sock, &asyncOp->connection, sizeof(void*)), ret, fail);

  MCCLCHECKGOTO(mcclSocketRecv(sock, &asyncOp->reqSize, sizeof(int)), ret, fail);
  MCCLCHECKGOTO(mcclSocketRecv(sock, &asyncOp->respSize, sizeof(int)), ret, fail);
  if (asyncOp->reqSize) {
    MCCLCHECKGOTO(mcclCalloc(&asyncOp->reqBuff, asyncOp->reqSize), ret, fail);
    MCCLCHECKGOTO(mcclSocketRecv(sock, asyncOp->reqBuff, asyncOp->reqSize), ret, fail);
  }

  // Store opId for completion response
  MCCLCHECKGOTO(mcclSocketRecv(sock, &asyncOp->opId, sizeof(asyncOp->opId)), ret, fail);

  if (asyncOp->respSize) MCCLCHECKGOTO(mcclCalloc(&asyncOp->respBuff, asyncOp->respSize), ret, fail);

  asyncProxyOpEnqueue(peer, asyncOp);

  (*asyncOpCount)++;
  MCCLCHECK(proxyProgressAsync(asyncOp, proxyState, asyncOpCount, peer, connectionPool));
exit:
  return ret;
fail:
  if (asyncOp->reqBuff) free(asyncOp->reqBuff);
  if (asyncOp->respBuff) free(asyncOp->respBuff);
  free(asyncOp);
  goto exit;
}

#include <poll.h>

static bool proxyMatchOpType(int type) {
  switch (type) {
    case mcclProxyMsgInit:
    case mcclProxyMsgSharedInit:
    case mcclProxyMsgSetup:
    case mcclProxyMsgConnect:
    case mcclProxyMsgGetFd:
    case mcclProxyMsgRegister:
    case mcclProxyMsgDeregister:
      return true;
    default:
      return false;
  }
}

enum {
  PROXY_RUNNING = 0,
  PROXY_STOP = 1,
  PROXY_ABORT = 2
};

void* mcclProxyService(void* _args) {
  struct mcclProxyState* proxyState =  (struct mcclProxyState*) _args;

  // set the thread affinity before setting the musa context
  pthread_once(&proxyCpusetOnce,proxyCpusetOnceFunc);
  if (CPU_COUNT(&proxyCpuset)) sched_setaffinity(0, sizeof(cpu_set_t), &proxyCpuset);
  INFO(MCCL_INIT, "[Proxy Service] Device %d CPU core %d", proxyState->musaDev, sched_getcpu());

  if (setProxyThreadContext(proxyState)) {
    INFO(MCCL_INIT, "[Proxy Service] Created MUSA context on device %d", proxyState->musaDev);
  } else if (musaSetDevice(proxyState->musaDev) != musaSuccess) {
    WARN("[Proxy Service] Failed to set MUSA device %d", proxyState->musaDev);
  }

  // Prepare poll descriptor
  struct mcclProxyConnectionPool connectionPool;
  connectionPool.pools = NULL;
  connectionPool.banks = 0;
  connectionPool.offset = MCCL_PROXY_CONN_POOL_SIZE;

  struct pollfd pollfds[MCCL_MAX_PROXY_CONNECTIONS+1]; // one extra for listenSock fd
  struct mcclProxyLocalPeer peers[MCCL_MAX_PROXY_CONNECTIONS];
  memset(&peers, 0, sizeof(struct mcclProxyLocalPeer)*MCCL_MAX_PROXY_CONNECTIONS);
  for (int s=0; s<MCCL_MAX_PROXY_CONNECTIONS; s++) {
    pollfds[s].fd = -1;
    pollfds[s].events = POLLHUP|POLLIN;
  }
  if (mcclSocketGetFd(proxyState->listenSock, &pollfds[MCCL_MAX_PROXY_CONNECTIONS].fd) != mcclSuccess) {
    WARN("[Proxy Service] Get listenSock fd fails");
    return NULL;
  };
  pollfds[MCCL_MAX_PROXY_CONNECTIONS].events = POLLIN;

  int maxnpeers = 0;
  int npeers = 0;
  int stop = PROXY_RUNNING;
  int asyncOpCount = 0;
  while (stop == PROXY_RUNNING || npeers > 0) {
    /* Even if local comm aborts, we cannot let proxy thread exit if we still have peer
     * connections. Need to wait until all other related comms call abort and safely exit
     * together, or we could face segmentation fault. */
    if (__atomic_load_n(proxyState->abortFlag, __ATOMIC_ACQUIRE) != 0) stop = PROXY_ABORT;
    /* never let proxy service thread blocks in poll, or it cannot receive abortFlag. */
    int ret;
    do {
      // poll all fds including the listenSock
      ret = poll(pollfds, MCCL_MAX_PROXY_CONNECTIONS+1, asyncOpCount ? 0 : 500);
    } while (ret < 0 && errno == EINTR);
    if (ret < 0) {
      WARN("[Proxy Service] Poll failed: %s", strerror(errno));
      return NULL;
    }
    if (pollfds[MCCL_MAX_PROXY_CONNECTIONS].revents) {
      // We got an event on the listenSock
      int s = 0;
      while (s < MCCL_MAX_PROXY_CONNECTIONS && pollfds[s].fd >= 0) s++;
      if (s == MCCL_MAX_PROXY_CONNECTIONS) {
        WARN("[Proxy service] Too many connections (%d max)", MCCL_MAX_PROXY_CONNECTIONS);
        return NULL;
      }
      if (maxnpeers < s+1) maxnpeers = s+1;
      if (mcclSocketInit(&peers[s].sock) != mcclSuccess) {
        WARN("[Service thread] Initialize peers[%d].sock fails", s);
        return NULL;
      }
      if (mcclSocketAccept(&peers[s].sock, proxyState->listenSock) != mcclSuccess) {
        WARN("[Service thread] Accept failed %s", strerror(errno));
      } else {
        if (mcclSocketGetFd(&peers[s].sock, &pollfds[s].fd) != mcclSuccess) {
          WARN("[Service thread] Get peers[%d].sock fd fails", s);
          return NULL;
        }
        npeers++;
        peers[s].tpLocalRank = -1;
      }
    }
    for (int s=0; s<maxnpeers; s++) {
      struct mcclProxyLocalPeer* peer = peers+s;
      struct mcclSocket* sock = &peer->sock;
      int closeConn = 0;
      int type = 0;
      mcclResult_t res = mcclSuccess;
      if (pollfds[s].fd == -1) continue;

      // Progress all ops for this mcclProxyLocalPeer
      if (stop == PROXY_ABORT && mcclMuMemEnable() && mcclMuMemHostEnable() && !proxyState->directMode && __atomic_load_n(&proxyState->stop, __ATOMIC_ACQUIRE)) closeConn = 1;
      mcclProxyAsyncOp* op = peer->asyncOps;
      while (op != nullptr) {
        mcclProxyAsyncOp* opnext = op->next; /* in case op is freed in proxyProgressAsync */
        type = op->type;
        // Coverity gets confused here by complex code structure.  Yes, connectionPool.pools gets dereferenced, and
        // while calling proxyProgressAsync() connectionPool.pools is NULL, but that changes before it's dereferenced.
        // coverity[var_deref_model:FALSE]
        res = proxyProgressAsync(op, proxyState, &asyncOpCount, peer, &connectionPool);
        if (res == mcclSuccess || res == mcclInProgress) {
          op = opnext;
        } else {
          // Res is a bad result
          closeConn = 1;
          WARN("[Service thread] Error encountered progressing operation=%s, res=%d, closing connection", mcclProxyMsgTypeStr[type], res);
          break;
        }
      }

      // Check for additional ops coming in
      if (pollfds[s].revents & POLLIN) {
        int closed;
        res = mcclSocketTryRecv(sock, &type, sizeof(int), &closed, false /*blocking*/);
        if (res != mcclSuccess && res != mcclInProgress) {
          if (!__atomic_load_n(proxyState->abortFlag, __ATOMIC_RELAXED))
            WARN("[Service thread] Could not receive type from localRank %d, res=%u, closed=%d", peer->tpLocalRank, res, closed);
          closeConn = 1;
        } else if (closed) {
          INFO(MCCL_INIT|MCCL_NET|MCCL_PROXY, "[Service thread] Connection closed by localRank %d", peer->tpLocalRank);
          closeConn = 1;
        } else if (res == mcclSuccess) { // We received something from the sock
          if (type == mcclProxyMsgStop) {
            stop = PROXY_STOP;
            closeConn = 1;
          } else if (type == mcclProxyMsgClose) {
            closeConn = 1;
          } else if (proxyMatchOpType(type)) {
            res = proxyServiceInitOp(type, peers+s, &connectionPool, proxyState, &asyncOpCount);
          } else {
            WARN("[Service thread] Unknown command %d from localRank %d", type, peer->tpLocalRank);
            closeConn = 1;
          }

          INFO(MCCL_PROXY, "Received and initiated operation=%s res=%d", mcclProxyMsgTypeStr[type], res);
        }
      } else if (pollfds[s].revents & POLLHUP) {
        closeConn = 1;
      }
      if (res != mcclSuccess && res != mcclInProgress) {
        if (!__atomic_load_n(proxyState->abortFlag, __ATOMIC_RELAXED))
          WARN("[Proxy Service %d] Failed to execute operation %s from rank %d, retcode %d", proxyState->tpRank, mcclProxyMsgTypeStr[type], peer->tpRank, res);
        closeConn = 1;
      }

      if (closeConn) {
        (void)mcclSocketClose(sock);

        if (op != nullptr) {
          asyncProxyOpDequeue(peer, op);
          asyncOpCount--;
        }
        pollfds[s].fd = -1;
        npeers--;
      }
    }
  }

  // Wait for all operations to complete and stop progress thread before freeing any resource
  if (mcclProxyProgressDestroy(proxyState) != mcclSuccess) {
    WARN("[Proxy Service] proxyDestroy failed");
  }
  for (int s=0; s<maxnpeers; s++) {
    (void)mcclSocketClose(&peers[s].sock);
  }
  mcclProxyFreeConnections(&connectionPool, proxyState);
  (void)mcclSocketClose(proxyState->listenSock);
  free(proxyState->listenSock);
  proxyOpsFree(proxyState);
  return NULL;
}


// Process a request on the UDS socket
static mcclResult_t proxyUDSRecvReq(struct mcclProxyState* proxyState, int reqFd) {
  mcclIpcHdr hdr;
  int rmtFd = -1;

  MCCLCHECK(mcclIpcSocketRecvMsg(&proxyState->ipcSock, &hdr, sizeof(hdr), &rmtFd));
  if (hdr.type == mcclProxyMsgGetFd) {
    // muMem API support for non-UB case, and rmtFd is not used since UDS proxy thread need to export
    // fd from handle and send it back to the main thread to import the buffer. We just need to close
    // this dummy rmtFd.
    uint64_t handle = *(uint64_t*)hdr.data;
    INFO(MCCL_PROXY, "proxyUDSRecvReq::mcclProxyMsgGetFd rank %d opId %p handle=0x%lx", hdr.rank, hdr.opId, handle);
    close(rmtFd);
    return proxyGetFd(proxyState, hdr.rank, hdr.opId, handle);
  } else if (hdr.type == mcclProxyMsgQueryFd) {
    // remote main thread registers buffer into this rank, it querys rmtFd of this rank through UDS
    // and the rmtFd is returned unchanged back to remote main thread which will use rmtFd to call into
    // proxy service thread for buffer registration.
    INFO(MCCL_PROXY, "proxyUDSRecvReq::proxyQueryFd rank %d opId %p rmtFd %d", hdr.rank, hdr.opId, rmtFd);
    return proxyQueryFd(proxyState, hdr.rank, hdr.opId, rmtFd);
  }

  return mcclInternalError;
}

// UDS fd handle support
void* mcclProxyServiceUDS(void* _args) {
  struct mcclProxyState* proxyState =  (struct mcclProxyState*) _args;
  struct pollfd pollfds[1];

  // set the thread affinity before setting the musa context
  pthread_once(&proxyCpusetOnce,proxyCpusetOnceFunc);
  if (CPU_COUNT(&proxyCpuset)) sched_setaffinity(0, sizeof(cpu_set_t), &proxyCpuset);
  INFO(MCCL_INIT, "[Proxy Service UDS] Device %d CPU core %d", proxyState->musaDev, sched_getcpu());

  if (setProxyThreadContext(proxyState)) {
    INFO(MCCL_INIT, "[Proxy Service UDS] Set MUSA context on device %d", proxyState->musaDev);
  } else if (musaSetDevice(proxyState->musaDev) != musaSuccess) {
    WARN("[Proxy Service UDS] Failed to set MUSA device %d", proxyState->musaDev);
  }

  if (mcclIpcSocketGetFd(&proxyState->ipcSock, &pollfds[0].fd) != mcclSuccess) {
    WARN("[Proxy Service UDS] Get listenSock fd fails");
    return NULL;
  };
  pollfds[0].events = POLLIN|POLLHUP;

  while (1) {
    /* never let proxy service thread blocks in poll, or it cannot receive abortFlag. */
    int ret;
    do {
      ret = poll(pollfds, 1, 500);
    } while (ret < 0 && errno == EINTR);
    if (ret < 0) {
      WARN("[Proxy Service UDS] Poll failed: %s", strerror(errno));
      return NULL;
    }

    // Check for stop/abort
    if (__atomic_load_n(&proxyState->stop, __ATOMIC_ACQUIRE) || __atomic_load_n(proxyState->abortFlag, __ATOMIC_ACQUIRE)) break;

    if (pollfds[0].revents) {
      // A request was seen on the UDS fd
      proxyUDSRecvReq(proxyState, pollfds[0].fd);
    }
  }

  (void)mcclIpcSocketClose(&proxyState->ipcSock);
  INFO(MCCL_PROXY, "[Proxy Service UDS] exit: stop %d abortFlag %d", proxyState->stop, *proxyState->abortFlag);
  return NULL;
}

mcclResult_t mcclProxyInit(struct mcclComm* comm, struct mcclSocket* sock, union mcclSocketAddress* peerAddresses, uint64_t *peerAddressesUDS) {
  assert(comm->sharedRes->proxyState == NULL);
  MCCLCHECK(mcclCalloc(&comm->sharedRes->proxyState, 1));
  comm->proxyState = comm->sharedRes->proxyState;
  comm->proxyState->refCount = 1;
  comm->proxyState->listenSock = sock;
  comm->proxyState->peerAddresses = peerAddresses;
  comm->proxyState->peerAddressesUDS = peerAddressesUDS;
  comm->proxyState->netAttr = MCCL_NET_ATTR_INIT;

  // UDS support
  MCCLCHECK(mcclIpcSocketInit(&comm->proxyState->ipcSock, comm->rank, peerAddressesUDS[comm->rank], comm->abortFlag));
  return mcclSuccess;
}

mcclResult_t mcclProxyCreate(struct mcclComm* comm) {
  /* proxyState is shared among parent comm and split comms. comm->proxyState->thread is
   * pthread_join()'d by commFree() in init.cc when the refCount reduces down to 0. */
  struct mcclProxyState* proxyState = comm->proxyState;
  if (proxyState->refCount == 1) {
    /* we have to make sure all following fields in comm have been initialized. */
    proxyState->tpRank = comm->rank;
    proxyState->tpnRanks = comm->nRanks;
    proxyState->tpLocalnRanks = comm->localRanks;
    proxyState->musaDev = comm->musaDev;
    proxyState->abortFlag = comm->abortFlag;
    proxyState->abortFlagDev = comm->abortFlagDev;
    proxyState->p2pnChannels = comm->p2pnChannels;
    proxyState->p2pChunkSize = comm->p2pChunkSize;
    proxyState->nChannels = comm->nChannels;
    proxyState->allocP2pNetLLBuffers = comm->allocP2pNetLLBuffers;
    proxyState->dmaBufSupport = comm->dmaBufSupport;
    proxyState->mcclNet = comm->mcclNet;
    proxyState->mcclCollNet = comm->mcclCollNet;
    proxyState->ginState = &comm->sharedRes->ginState;
    proxyState->netContext = comm->netContext;
    proxyState->collNetContext = comm->collNetContext;
    proxyState->profilerContext = comm->profilerContext;
    proxyState->ebpfCommHash = comm->commHash;
    proxyState->directMode = comm->directMode;
    memcpy(proxyState->buffSizes, comm->buffSizes, sizeof(comm->buffSizes));

    PTHREADCHECK(pthread_create(&comm->proxyState->thread, NULL, mcclProxyService, comm->proxyState), "pthread_create");
    mcclSetThreadName(comm->proxyState->thread, "MCCL Service %2d", comm->musaDev);

    // UDS support
    INFO(MCCL_PROXY, "UDS: Creating service thread comm %p rank %d", comm, comm->rank);
    PTHREADCHECK(pthread_create(&comm->proxyState->threadUDS, NULL, mcclProxyServiceUDS, comm->proxyState), "pthread_create");
    mcclSetThreadName(comm->proxyState->threadUDS, "MCCL UDS Service %2d", comm->musaDev);
  }
  return mcclSuccess;
}

mcclResult_t mcclProxyStop(struct mcclComm* comm) {
  if (comm->proxyState) {
    struct mcclProxyState* sharedProxyState = comm->proxyState;

    if ((comm->proxyRefCountOld = mcclAtomicRefCountDecrement(&sharedProxyState->refCount)) == 0) {
      if (*comm->abortFlag == 0 && sharedProxyState->peerAddresses) {
        // We need to send a mcclProxyMsgStop message to our own proxy
        struct mcclSocket sock;
        int type = mcclProxyMsgStop;
        MCCLCHECK(mcclSocketInit(&sock, sharedProxyState->peerAddresses + comm->topParentRanks[comm->rank], comm->sharedRes->magic, mcclSocketTypeProxy, comm->abortFlag));
        if (mcclSocketConnect(&sock) == mcclSuccess) {
          (void)mcclSocketSend(&sock, &type, sizeof(int));
        }
        (void)mcclSocketClose(&sock);
      }

      if (sharedProxyState->peerSocks) {
        int tplocalRanks = comm->sharedRes->tpNLocalRanks;
        for (int i = 0; i < tplocalRanks; i++) {
          int fd;
          MCCLCHECK(mcclSocketGetFd(sharedProxyState->peerSocks + i, &fd));
          if (fd >= 0) {
            if (sharedProxyState->proxyOps[i].pool) {
              MCCLCHECK(mcclShmClose(sharedProxyState->proxyOps[i].handle));
            }
            if (sharedProxyState->sharedDevMems[i]) {
              if (!mcclMuMemEnable()) {
                MUSACHECK(musaIpcCloseMemHandle(sharedProxyState->sharedDevMems[i]));
              }
            }
            int type = mcclProxyMsgClose;
            (void)mcclSocketSend(sharedProxyState->peerSocks + i, &type, sizeof(int));
            MCCLCHECK(mcclSocketClose(sharedProxyState->peerSocks + i));
          }
        }
      }
      // Now we notify proxy service and UDS thread to exit.
      __atomic_store_n(&comm->proxyState->stop, 1, __ATOMIC_RELEASE);
    }
  }

  return mcclSuccess;
}

mcclResult_t mcclProxyDestroy(struct mcclComm* comm) {
  struct mcclProxyState* sharedProxyState = comm->sharedRes->proxyState;

  if (sharedProxyState) {
    assert(sharedProxyState->refCount == 0);
    free(sharedProxyState->peerAddresses);
    free(sharedProxyState->peerAddressesUDS);
    free(sharedProxyState->peerSocks);
    free(sharedProxyState->proxyOps);
    free(sharedProxyState->sharedDevMems);
    expectedProxyResponseFree(sharedProxyState);
    free(sharedProxyState);
  }
  return mcclSuccess;
}
