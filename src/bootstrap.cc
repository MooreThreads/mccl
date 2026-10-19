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

#include "mccl.h"
#include "core.h"
#include "utils.h"
#include "bootstrap.h"
#include "net.h"
#include <unistd.h>
#include <sys/types.h>
#include "proxy.h"
#include "param.h"
#include "ras.h"
#include <mutex>

#define BOOTSTRAP_N_CHECK_ABORT           10000
#define BOOTSTRAP_TAG_CONNECT             (0x1 << 31)
#define BOOTSTRAP_TAG_ALLGATHER           (0x1 << 30)
#define BOOTSTRAP_TAG_COMMSPLIT           (0x1 << 29)
#define BOOTSTRAP_TAG_INTRANODE_ALLGATHER (0x1 << 28)
#define BOOTSTRAP_TAG_GROW_BOUNDARY       (0x1 << 27)

#define BOOTSTRAP_INIT_TIME_CREATE 0
#define BOOTSTRAP_INIT_TIME_SEND   1
#define BOOTSTRAP_INIT_TIME_RECV   2
#define BOOTSTRAP_INIT_TIME_RING   3
#define BOOTSTRAP_INIT_TIME_TOTAL  4
#define BOOTSTRAP_INIT_TIME_DELAY  5
#define BOOTSTRAP_INIT_TIME_N      6
#define BOOTSTRAP_INIT_ROOT_WAIT   0
#define BOOTSTRAP_INIT_ROOT_SEND   1
#define BOOTSTRAP_INIT_ROOT_RECV   2
#define BOOTSTRAP_INIT_ROOT_N      3
#define BOOTSTRAP_PROF_OPEN(time) \
  do {                            \
    time = clockNano();           \
  } while (0)
#define BOOTSTRAP_PROF_CLOSE(time) \
  do {                             \
    time = clockNano() - time;     \
  } while (0)

#define BOOTSTRAP_PID(i, n) (((i) + (n)) % (n))
// returns the first rank associated to the root. must have root >=0
// if root >= n_roots, it does NOT assume periodicity
static int firstRankFromRoot(int root, int n_ranks, int nRoots, int offset) {
  if (root == -1) return 0;
  n_ranks -= offset;
  return offset + root * (n_ranks / nRoots) + std::min(root, n_ranks % nRoots);
}
// returns the root of a rank, must have rank >=0
// if rank >= n_ranks, it does NOT assume periodicity
static int rootIdFromRank(int rank, int nRanks, int nRoots, int offset) {
  if (nRoots == 0 || rank < offset) return -1;
  nRanks -= offset;
  rank -= offset;
  int rmr = nRanks % nRoots; // rank mod root
  int rpr = nRanks / nRoots; // rank per root
  int D = rmr * (rpr + 1);
  if (rank < D)
    return rank / (rpr + 1);
  else
    return (rank - D) / rpr + rmr;
}
// return the number of child for a root, root will be periodized
static int nRankFromRoot(int root, int nRanks, int nRoots, int offset) {
  if (root == -1) return 0;
  nRanks -= offset;
  int ir = BOOTSTRAP_PID(root, nRoots);
  int rmr = nRanks % nRoots; // rank mod root
  int rpr = nRanks / nRoots; // rank per root
  return rpr + ((ir < rmr) ? 1 : 0);
}
// return the local id of a given rank for a given root
// root will be periodize, rank will not
static int localIdFromRoot(int rank, int root, int nRanks, int nRoots, int offset) {
  if (root == -1) return rank;
  int ir = BOOTSTRAP_PID(root, nRoots);
  return rank - firstRankFromRoot(ir, nRanks, nRoots, offset);
}
// Check if the given rank is the first rank from the root
static int isFirstFromRoot(int rank, int root, int nRanks, int nRoots, int offset) {
  return (rank == firstRankFromRoot(root, nRanks, nRoots, offset));
}

struct bootstrapRootArgs {
  struct mcclSocket* listenSock;
  uint64_t magic;
};

/* Init functions */
static char bootstrapNetIfName[MAX_IF_NAME_SIZE+1];
static union mcclSocketAddress bootstrapNetIfAddr;
static int bootstrapNetInitDone = 0;
static std::mutex bootstrapNetMutex;

MCCL_PARAM(BootstrapNetEnable,"OOB_NET_ENABLE", 0);

mcclResult_t bootstrapNetInit() {
  if (bootstrapNetInitDone == 0) {
    std::lock_guard<std::mutex> lock(bootstrapNetMutex);
    if (bootstrapNetInitDone == 0) {
      const char* env = mcclGetEnv("MCCL_COMM_ID");
      int nIfs = 0;
      if (env) {
        union mcclSocketAddress remoteAddr;
        if (mcclSocketGetAddrFromString(&remoteAddr, env) != mcclSuccess) {
          WARN("Invalid MCCL_COMM_ID, please use format: <ipv4>:<port> or [<ipv6>]:<port> or <hostname>:<port>");
          return mcclInvalidArgument;
        }
        MCCLCHECK(mcclFindInterfaceMatchSubnet(bootstrapNetIfName, &bootstrapNetIfAddr, &remoteAddr, MAX_IF_NAME_SIZE,
                                               &nIfs));
        if (nIfs <= 0) {
          MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                           "bootstrap interface match failed remote=%s interface=%s matched=%d",
                           env, bootstrapNetIfName, nIfs);
          return mcclSystemError;
        }
      } else {
        MCCLCHECK(mcclFindInterfaces(bootstrapNetIfName, &bootstrapNetIfAddr, MAX_IF_NAME_SIZE, 1, &nIfs));
        if (nIfs <= 0) {
          WARN("Bootstrap : no socket interface found");
          return mcclInvalidUsage;
        }
      }
      char line[SOCKET_NAME_MAXLEN+MAX_IF_NAME_SIZE+2];
      snprintf(line, sizeof(line), " %s:", bootstrapNetIfName);
      mcclSocketToString(&bootstrapNetIfAddr, line+strlen(line));
      INFO(MCCL_BOOTSTRAP, "Bootstrap: Using%s", line);
      bootstrapNetInitDone = 1;
    }
  }
  return mcclSuccess;
}

/* Socket Interface Selection type */
enum bootstrapInterface_t { findSubnetIf = -1, dontCareIf = -2 };

// check abort function
static mcclResult_t checkAbort(volatile uint32_t* flag, int* cntr) {
  if ((*cntr % BOOTSTRAP_N_CHECK_ABORT) == 0) {
    if (flag && __atomic_load_n(flag, __ATOMIC_ACQUIRE)) {
      TRACE(MCCL_BOOTSTRAP, "bootstrap: abort called");
      return mcclInternalError;
    }
  }
  *cntr = (*cntr + 1) % BOOTSTRAP_N_CHECK_ABORT;
  return mcclSuccess;
}
// send/recv functions
static mcclResult_t netReg(mcclNet_t* net, void* comm, void* data, int size, void** handle) {
  MCCLCHECK(net->regMr(comm, data, size, MCCL_PTR_HOST, handle));
  return mcclSuccess;
}
static mcclResult_t netDereg(mcclNet_t* net, void* comm, void** handle) {
  MCCLCHECK(net->deregMr(comm, *handle));
  *handle = NULL;
  return mcclSuccess;
}
static mcclResult_t netIsend(mcclNet_t* net, void* sendComm, void* data, int size, void* dataHandle, int tag, void** sendReq,
                             int* done) {
  if (*done) return mcclSuccess;
  if (!*sendReq) {
    MCCLCHECK(net->isend(sendComm, data, (size_t)size, tag, dataHandle, NULL, sendReq));
  }
  if (*sendReq) {
    MCCLCHECK(net->test(*sendReq, done, NULL));
    if (*done) {
      *sendReq = NULL;
    }
  }
  return mcclSuccess;
}
static mcclResult_t netIrecv(mcclNet_t* net, void* recvComm, void* data, int size, void* dataHandle, int tag, void** recvReq,
                             int* done) {
  if (*done) return mcclSuccess;
  if (!*recvReq) {
    size_t size64 = size;
    MCCLCHECK(net->irecv(recvComm, 1, &data, &size64, &tag, &dataHandle, NULL, recvReq));
  }
  if (*recvReq) {
    MCCLCHECK(net->test(*recvReq, done, NULL));
    if (*done) {
      *recvReq = NULL;
    }
  }
  return mcclSuccess;
}
static mcclResult_t netSendRecv(mcclNet_t* net, void* sendComm, void* sendData, int sendSize, void* sendDataHandle, void* recvComm,
                                void* recvData, int recvSize, void* recvDataHandle, int tag, volatile uint32_t* abortFlag) {
  int abortCounter = 0;
  int doneSend = 0, doneRecv = 0;
  void *sendReq = NULL, *recvReq = NULL;
  do {
    MCCLCHECK(checkAbort(abortFlag, &abortCounter));
    if (!doneRecv) {
      MCCLCHECK(netIrecv(net, recvComm, recvData, recvSize, recvDataHandle, tag, &recvReq, &doneRecv));
    }
    if (!doneSend) {
      MCCLCHECK(netIsend(net, sendComm, sendData, sendSize, sendDataHandle, tag, &sendReq, &doneSend));
    }
  } while (!doneSend || !doneRecv);
  return mcclSuccess;
}

// Additional socket based functions, first send the size, then send the message
static mcclResult_t socketSend(struct mcclSocket* sock, void* data, int size) {
  MCCLCHECK(mcclSocketSend(sock, &size, sizeof(int)));
  if (size > 0)
    MCCLCHECK(mcclSocketSend(sock, data, size));
  return mcclSuccess;
}
static mcclResult_t socketRecv(struct mcclSocket* sock, void* data, int size) {
  int recvSize;
  MCCLCHECK(mcclSocketRecv(sock, &recvSize, sizeof(int)));
  if (recvSize > size) {
    WARN("Message truncated : received %d bytes instead of %d", recvSize, size);
    return mcclInternalError;
  }
  int actualSize = std::min(recvSize, size);
  if (actualSize > 0)
    MCCLCHECK(mcclSocketRecv(sock, data, actualSize));
  return mcclSuccess;
}
static mcclResult_t socketSendRecv(struct mcclSocket* sendSock, void* sendData, int sendSize, struct mcclSocket* recvSock,
                                   void* recvData, int recvSize) {
  int senderRecvSize;
  MCCLCHECK(mcclSocketSendRecv(sendSock, &sendSize, sizeof(int), recvSock, &senderRecvSize, sizeof(int)));
  if (senderRecvSize > recvSize) {
    WARN("Message truncated : received %d bytes instead of %d", senderRecvSize, recvSize);
    return mcclInternalError;
  }
  MCCLCHECK(mcclSocketSendRecv(sendSock, sendData, sendSize, recvSock, recvData, std::min(recvSize, senderRecvSize)));
  return mcclSuccess;
}

static mcclResult_t socketDoubleSendRecv(struct mcclSocketOp ops[4]) {
  // ops synchronously exchange size then asynchronously exchange data in send->recv->send->recv order
  int senderRecvSize1, senderRecvSize2;
  MCCLCHECK(mcclSocketSendRecv(ops[0].sock, &ops[0].size, sizeof(int), ops[1].sock, &senderRecvSize1, sizeof(int)));
  MCCLCHECK(mcclSocketSendRecv(ops[2].sock, &ops[2].size, sizeof(int), ops[3].sock, &senderRecvSize2, sizeof(int)));
  if (senderRecvSize1 > ops[1].size || senderRecvSize2 > ops[3].size) {
    WARN("Message truncated : received %d,%d bytes instead of %d,%d", senderRecvSize1, senderRecvSize2, ops[1].size, ops[3].size);
    return mcclInternalError;
  }
  ops[1].size = std::min(ops[1].size, senderRecvSize1);
  ops[3].size = std::min(ops[3].size, senderRecvSize2);
  MCCLCHECK(mcclSocketMultiOp(ops, 4));
  return mcclSuccess;
}

union ringConnectInfo {
  union mcclSocketAddress addr;
  char handle[MCCL_NET_HANDLE_MAXSIZE];
};

struct extInfo {
  int rank;                                  // rank of the process reaching out
  int nranks;                                // total number of ranks
  int iroot;                                 // current root index
  int nroots;                                // total number of roots
  int offset;                                // ranks below offset are connected through the parent comm
  union mcclSocketAddress listenRootAddress; // address of my listenSocket for the root
  union ringConnectInfo connectInfo;
};
#define NET_HANDLE(h, rank)    ((h) + (rank * MCCL_NET_HANDLE_MAXSIZE))
#define BOOTSTRAP_HANDLE(h, i) ((struct mcclBootstrapHandle*)((char*)h + i * MCCL_UNIQUE_ID_BYTES))

#include <sys/resource.h>

static mcclResult_t setFilesLimit() {
  struct rlimit filesLimit;
  SYSCHECK(getrlimit(RLIMIT_NOFILE, &filesLimit), "getrlimit");
  filesLimit.rlim_cur = filesLimit.rlim_max;
  SYSCHECK(setrlimit(RLIMIT_NOFILE, &filesLimit), "setrlimit");
  return mcclSuccess;
}

static mcclResult_t rootSend(union mcclSocketAddress* addr, uint64_t magic, union ringConnectInfo* info) {
  mcclResult_t res = mcclSuccess;
  struct mcclSocket sock;
  MCCLCHECKGOTO(mcclSocketInit(&sock, addr, magic, mcclSocketTypeBootstrap), res, fail);
  MCCLCHECKGOTO(mcclSocketConnect(&sock), res, fail);
  MCCLCHECKGOTO(socketSend(&sock, info, sizeof(union ringConnectInfo)), res, fail);
  MCCLCHECK(mcclSocketClose(&sock));
  return res;
fail:
  (void)mcclSocketClose(&sock);
  return res;
}
static void* bootstrapRoot(void* rargs) {
  uint64_t timers[BOOTSTRAP_INIT_ROOT_N] = {0};
  struct bootstrapRootArgs* args = (struct bootstrapRootArgs*)rargs;
  struct mcclSocket* listenSock = args->listenSock;
  uint64_t magic = args->magic;
  mcclResult_t res = mcclSuccess;
  int nranks = 0, c = 0;
  int iroot = 0, nroots = 0, localId = 0, offset = 0;
  int nrecv = 0, n2send = 0;
  struct extInfo info;
  union ringConnectInfo* rankInfo = NULL;
  union mcclSocketAddress* rankAddressesRoot = NULL; // for initial rank <-> root information exchange
  // get zeros for comparison
  char zeroHandle[MCCL_NET_HANDLE_MAXSIZE];
  union mcclSocketAddress zeroAddress;
  union ringConnectInfo zeroInfo;
  memset(&zeroAddress, 0, sizeof(union mcclSocketAddress));
  memset(&zeroHandle, 0, MCCL_NET_HANDLE_MAXSIZE);
  memset(&zeroInfo, 0, sizeof(union ringConnectInfo));
  setFilesLimit();

  TRACE(MCCL_BOOTSTRAP, "BEGIN");
  BOOTSTRAP_PROF_OPEN(timers[BOOTSTRAP_INIT_ROOT_WAIT]);
  /* Receive addresses from all ranks */
  do {
    struct mcclSocket sock;
    MCCLCHECKGOTO(mcclSocketInit(&sock), res, out);
    MCCLCHECKGOTO(mcclSocketAccept(&sock, listenSock), res, out);
    MCCLCHECKGOTO(socketRecv(&sock, &info, sizeof(info)), res, out);
    MCCLCHECKGOTO(mcclSocketClose(&sock), res, out);

    if (c == 0) {
      BOOTSTRAP_PROF_CLOSE(timers[BOOTSTRAP_INIT_ROOT_WAIT]);
      BOOTSTRAP_PROF_OPEN(timers[BOOTSTRAP_INIT_ROOT_RECV]);
      nranks = info.nranks;
      iroot = info.iroot;
      nroots = info.nroots;
      offset = info.offset;
      if (offset < 0 || offset >= nranks) {
        WARN("Bootstrap Root : invalid grow offset %d for %d ranks", offset, nranks);
        goto out;
      }
      // If more than one root participates, or existing ranks are bridged through
      // a parent communicator, receive one extra boundary info for the previous rank.
      n2send = nRankFromRoot(iroot, nranks, nroots, offset);
      nrecv = n2send + ((offset > 0 || nroots > 1) ? 1 : 0);
      MCCLCHECKGOTO(mcclCalloc(&rankInfo, nrecv), res, out);
      MCCLCHECKGOTO(mcclCalloc(&rankAddressesRoot, nrecv), res, out);
    }

    if (nranks != info.nranks || nroots != info.nroots || iroot != info.iroot || offset != info.offset) {
      WARN("Bootstrap Root : mismatch in info from procs, nranks %d vs %d, nroots %d vs %d, iroot %d vs %d, offset %d vs %d", nranks, info.nranks, nroots, info.nroots, iroot, info.iroot, offset, info.offset);
      goto out;
    }

    localId = localIdFromRoot(info.rank, iroot, nranks, nroots, offset);
    if (localId < 0 || localId >= nrecv) {
      WARN("Bootstrap Root : rank %d has invalid local id %d for root %d", info.rank, localId, iroot);
      goto out;
    }
    if (memcmp(&zeroAddress, &rankAddressesRoot[localId], sizeof(union mcclSocketAddress)) != 0 ||
        memcmp(&zeroInfo, &rankInfo[localId], sizeof(union ringConnectInfo)) != 0) {
      WARN("Bootstrap Root : rank %d of %d ranks has already checked in", info.rank, nranks);
      goto out;
    }
    // if the previous has already checked in, send the newly received handle, if not save the handle for later
    // if we have more than 1 root, I do not own the previous of local_id = 0
    // if we have prev > n2send, we do not send anything
    int prev = (nroots > 1) ? (localId - 1) : BOOTSTRAP_PID(localId - 1, nrecv);
    if (prev >= 0 && prev < n2send && memcmp(&zeroAddress, &rankAddressesRoot[prev], sizeof(union mcclSocketAddress)) != 0) {
      MCCLCHECKGOTO(rootSend(&rankAddressesRoot[prev], magic, &info.connectInfo), res, out);
    } else {
      memcpy(&rankInfo[localId], &info.connectInfo, sizeof(union ringConnectInfo));
    }
    // if the next rank has checked in, send the newly received info, if not save the addr for later
    // for nroots >=1, I will always own the information of the next connection
    // if the local_id id must be [0 ; n2send[ otherwise we do not answer
    int next = BOOTSTRAP_PID(localId + 1, nrecv);
    if (localId >= 0 && localId < n2send && memcmp(&zeroInfo, &rankInfo[next], sizeof(union ringConnectInfo)) != 0) {
      MCCLCHECKGOTO(rootSend(&info.listenRootAddress, magic, &rankInfo[next]), res, out);
    } else {
      memcpy(rankAddressesRoot + localId, &info.listenRootAddress, sizeof(union mcclSocketAddress));
    }
    ++c;
    TRACE(MCCL_BOOTSTRAP, "Received connect from rank %d total %d/%d", info.rank, c, nrecv);
  } while (c < nrecv);
  TRACE(MCCL_BOOTSTRAP, "COLLECTED ALL %d HANDLES", nrecv);
  BOOTSTRAP_PROF_CLOSE(timers[BOOTSTRAP_INIT_ROOT_RECV]);

  // send the remaining info to the ranks who haven't received anything
  BOOTSTRAP_PROF_OPEN(timers[BOOTSTRAP_INIT_ROOT_SEND]);
  // here we need to send info only to my own local process
  for (int r = 0; r < n2send; ++r) {
    // use nrecv to periodize: if 1 root, we will send the first one to the last one, if >1 roots we will send the additional one we have received
    int next = BOOTSTRAP_PID(r + 1, nrecv);
    if (memcmp(&zeroAddress, &rankAddressesRoot[r], sizeof(union mcclSocketAddress)) != 0 &&
        memcmp(&zeroInfo, &rankInfo[next], sizeof(union ringConnectInfo)) != 0) {
      MCCLCHECKGOTO(rootSend(&rankAddressesRoot[r], magic, &rankInfo[next]), res, out);
    }
  }
  BOOTSTRAP_PROF_CLOSE(timers[BOOTSTRAP_INIT_ROOT_SEND]);
  TRACE(MCCL_BOOTSTRAP | MCCL_PROFILE, "Root timings (wait %f, recv %f, send %f)", timers[BOOTSTRAP_INIT_ROOT_WAIT] / 1e9, timers[BOOTSTRAP_INIT_ROOT_RECV] / 1e9, timers[BOOTSTRAP_INIT_ROOT_SEND] / 1e9);
out:
  if (listenSock != NULL) {
    (void)mcclSocketClose(listenSock);
    free(listenSock);
  }
  if (rankInfo)
    free(rankInfo);
  if (rankAddressesRoot)
    free(rankAddressesRoot);
  free(rargs);

  TRACE(MCCL_BOOTSTRAP, "DONE");
  return NULL;
}

mcclResult_t bootstrapCreateRoot(struct mcclBootstrapHandle* handle, bool idFromEnv) {
  mcclResult_t ret = mcclSuccess;
  struct mcclSocket* listenSock = NULL;
  struct bootstrapRootArgs* args = NULL;
  pthread_t thread;

  MCCLCHECK(mcclCalloc(&listenSock, 1));
  MCCLCHECKGOTO(mcclSocketInit(listenSock, &handle->addr, handle->magic, mcclSocketTypeBootstrap, NULL, 0), ret, fail);
  MCCLCHECKGOTO(mcclSocketListen(listenSock), ret, fail);
  MCCLCHECKGOTO(mcclSocketGetAddr(listenSock, &handle->addr), ret, fail);

  MCCLCHECKGOTO(mcclCalloc(&args, 1), ret, fail);
  args->listenSock = listenSock;
  args->magic = handle->magic;
  PTHREADCHECKGOTO(pthread_create(&thread, NULL, bootstrapRoot, (void*)args), "pthread_create", ret, fail);
  mcclSetThreadName(thread, "MCCL BootstrapR");
  PTHREADCHECKGOTO(pthread_detach(thread), "pthread_detach", ret, fail); // will not be pthread_join()'d
exit:
  return ret;
fail:
  if (listenSock) free(listenSock);
  if (args) free(args);
  goto exit;
}

mcclResult_t bootstrapGetUniqueId(struct mcclBootstrapHandle* handle, struct mcclComm* comm) {
  memset(handle, 0, sizeof(mcclBootstrapHandle));

  const char* env = mcclGetEnv("MCCL_COMM_ID");
  if (env) {
    if (comm) {
      WARN("mcclCommGetUniqueId should not be called when MCCL_COMM_ID is set");
      return mcclInvalidUsage;
    }
    INFO(MCCL_ENV, "MCCL_COMM_ID set by environment to %s", env);
    if (mcclSocketGetAddrFromString(&handle->addr, env) != mcclSuccess) {
      WARN("Invalid MCCL_COMM_ID, please use format: <ipv4>:<port> or [<ipv6>]:<port> or <hostname>:<port>");
      return mcclInvalidArgument;
    }
    handle->magic = MCCL_MAGIC;
  } else {
    if (comm) {
      handle->magic = hashCombine(comm->magic, comm->splitCount + 1);
    } else {
      MCCLCHECK(getRandomData(&handle->magic, sizeof(handle->magic)));
    }
    handle->nRanks = comm ? comm->nRanks : 0;
    memcpy(&handle->addr, &bootstrapNetIfAddr, sizeof(union mcclSocketAddress));
    MCCLCHECK(bootstrapCreateRoot(handle, false));
  }

  return mcclSuccess;
}

mcclResult_t bcastGrowHandle(struct mcclBootstrapHandle* handle, struct mcclComm* parent, bool isRoot) {
  if (!parent || !handle) {
    WARN("bcastGrowHandle: parent comm and handle must be provided");
    return mcclInvalidArgument;
  }

  if (parent->nRanks == 1) return mcclSuccess;
  if (isRoot) {
    MCCLCHECK(bootstrapSend(parent->bootstrap, 0, BOOTSTRAP_TAG_GROW_BOUNDARY, handle, sizeof(struct mcclBootstrapHandle)));
    MCCLCHECK(bootstrapSend(parent->bootstrap, parent->nRanks - 1, BOOTSTRAP_TAG_GROW_BOUNDARY, handle, sizeof(struct mcclBootstrapHandle)));
  } else {
    MCCLCHECK(bootstrapRecv(parent->bootstrap, -1, BOOTSTRAP_TAG_GROW_BOUNDARY, handle, sizeof(struct mcclBootstrapHandle)));
  }

  return mcclSuccess;
}

struct unexConn {
  int peer;
  int tag;
  struct mcclSocket sock;
  struct unexConn* next;
};

struct bootstrapRing_t {
  union {
    struct {
      void *sendComm, *recvComm;
      mcclNetDeviceHandle_t *sendDevHandle, *recvDevHandle;
    } net;
    struct {
      struct mcclSocket recv;
      struct mcclSocket send;
    } socket;
  };
};
struct bootstrapListen_t {
  struct mcclSocket peerSocket; // socket for peers to contact me in P2P
  union {
    struct {
      int dev;
      void* comm;
      char handle[MCCL_NET_HANDLE_MAXSIZE];
    } net;
    struct mcclSocket socket; // socket to be used for the ring
  };
};

struct bootstrapState {
  struct bootstrapRing_t ring;
  struct bootstrapListen_t listen;
  mcclNet_t* net;
  uint64_t* peerProxyAddressesUDS;
  union mcclSocketAddress* peerProxyAddresses;
  union mcclSocketAddress* peerP2pAddresses;
  struct unexConn* unexpectedConnections;
  int musaDev;
  int rank;
  int nranks;
  uint64_t magic;
  volatile uint32_t* abortFlag;
};
#define STATE_RING(s, f) (s->ring.f)
#define STATE_LISTEN(s, f) (s->listen.f)

// helper functions
static mcclResult_t createListenSocket(struct mcclComm* comm, uint64_t magic, struct mcclSocket* socket, union mcclSocketAddress* addr,
                                       mcclSocketType type) {
  MCCLCHECK(mcclSocketInit(socket, &bootstrapNetIfAddr, magic, type, comm->abortFlag));
  MCCLCHECK(mcclSocketListen(socket));
  MCCLCHECK(mcclSocketGetAddr(socket, addr));
  return mcclSuccess;
}
static mcclResult_t getUDS(uint64_t* peerUDS) {
  uint64_t randId;
  MCCLCHECK(getRandomData(&randId, sizeof(randId)));
  *peerUDS = getPidHash() + randId;
  return mcclSuccess;
}
#define MAX_OOB_DEVS 16
static mcclResult_t netGetDevice(int rank, struct mcclComm* comm, int* dev) {
  static int devOOB = -1;
  if (devOOB < 0) {
    std::lock_guard<std::mutex> lock(bootstrapNetMutex);
    if (devOOB < 0) {
      const char* userIfEnv = mcclGetEnv("MCCL_OOB_NET_IFNAME");
      if (userIfEnv && strlen(userIfEnv) > 0) {
        INFO(MCCL_BOOTSTRAP | MCCL_ENV, "MCCL_OOB_NET_IFNAME set to %s", userIfEnv);
        bool searchNot = userIfEnv && userIfEnv[0] == '^';
        if (searchNot) userIfEnv++;
        bool searchExact = userIfEnv && userIfEnv[0] == '=';
        if (searchExact) userIfEnv++;
        struct netIf userIfs[MAX_OOB_DEVS];
        int nUserIfs = parseStringList(userIfEnv, userIfs, MAX_OOB_DEVS);
        // loop over the device and return the first one matching
        int nDev = 0;
        MCCLCHECK(comm->mcclNet->devices(&nDev));
        int devId = 0;
        while (devId < nDev) {
          mcclNetProperties_t props;
          comm->mcclNet->getProperties(devId, &props);
          // check against user specified HCAs/ports
          if (matchIfList(props.name, props.port, userIfs, nUserIfs, searchExact) ^ searchNot) {
            // All plain physical devices have been initialized at this point
            devOOB = devId;
            break;
          }
          devId++;
        }
        if (devOOB == -1) {
          if (!searchNot)
            WARN("no device found matching %s%s, verify MCCL_OOB_NET_IFNAME", searchExact ? "exactly " : "", userIfEnv);
          else
            WARN("no device found after excluding %s%s, verify MCCL_OOB_NET_IFNAME", searchExact ? "exactly " : "", userIfEnv);
          return mcclInvalidArgument;
        }
      } else {
        // default choice is device 0
        devOOB = 0;
      }
      // display info on the chosen device
      mcclNetProperties_t props;
      mcclResult_t res = comm->mcclNet->getProperties(devOOB, &props);
      bool hasProp = res == mcclSuccess;
      INFO(MCCL_BOOTSTRAP, "Bootstrap: Using %s:%d", (hasProp) ? props.name : "N/A", (hasProp) ? props.port : -1);
    }
  }
  *dev = devOOB;
  return mcclSuccess;
}

static mcclResult_t netRingConnect(void* ctx, mcclNet_t* net, struct bootstrapListen_t* listen, char peerHandle[MCCL_NET_HANDLE_MAXSIZE],
                                   void** sendComm, mcclNetDeviceHandle_t** sendDevHandle,
                                   void** recvComm, mcclNetDeviceHandle_t** recvDevHandle, volatile uint32_t* abortFlag) {

  int abortCounter = 0;
  do {
    MCCLCHECK(checkAbort(abortFlag, &abortCounter));
    if (!*sendComm)
      MCCLCHECK(net->connect(ctx, listen->net.dev, peerHandle, sendComm, sendDevHandle));
    if (!*recvComm)
      MCCLCHECK(net->accept(listen->net.comm, recvComm, recvDevHandle));
  } while (!*sendComm || !*recvComm);
  return mcclSuccess;
}
static mcclResult_t socketRingConnect(mcclSocketAddress* addr, struct mcclSocket* sendSocket, struct mcclSocket* listenSock, struct mcclSocket* recvSocket, uint64_t magic, volatile uint32_t* abortFlag) {
  MCCLCHECK(mcclSocketInit(sendSocket, addr, magic, mcclSocketTypeBootstrap, abortFlag));
  MCCLCHECK(mcclSocketConnect(sendSocket));
  MCCLCHECK(mcclSocketInit(recvSocket));
  MCCLCHECK(mcclSocketAccept(recvSocket, listenSock));
  return mcclSuccess;
}
static mcclResult_t ringAllInfo(struct mcclComm* comm, struct bootstrapState* state,
                                union mcclSocketAddress* peerAddresss,
                                union mcclSocketAddress* peerProxy, uint64_t* peerUDS,
                                struct rasRankInit* rasRanks) {
  mcclResult_t res = mcclSuccess;
  int rank = comm->rank;
  int nRanks = comm->nRanks;
  struct bootstrapRingData {
    union mcclSocketAddress peerAddress;
    union mcclSocketAddress peerProxy;
    uint64_t peerUDS;
    struct rasRankInit rasRank;
  }* ringData = NULL;

  MCCLCHECK(mcclCalloc(&ringData, nRanks));
  // pack
  if (peerAddresss)
    memcpy(&(ringData[rank].peerAddress), peerAddresss + rank, sizeof(union mcclSocketAddress));
  if (peerProxy)
    memcpy(&(ringData[rank].peerProxy), peerProxy + rank, sizeof(union mcclSocketAddress));
  if (peerUDS)
    memcpy(&(ringData[rank].peerUDS), peerUDS + rank, sizeof(uint64_t));
  if (rasRanks)
    memcpy(&(ringData[rank].rasRank), rasRanks + rank, sizeof(*rasRanks));

  // allgather
  MCCLCHECKGOTO(bootstrapAllGather(state, ringData, sizeof(struct bootstrapRingData)), res, exit);

  // unpack
  for (int irank = 0; irank < nRanks; ++irank) {
    if (peerAddresss)
      memcpy(peerAddresss + irank, &(ringData[irank].peerAddress), sizeof(union mcclSocketAddress));
    if (peerProxy)
      memcpy(peerProxy + irank, &(ringData[irank].peerProxy), sizeof(union mcclSocketAddress));
    if (peerUDS)
      memcpy(peerUDS + irank, &(ringData[irank].peerUDS), sizeof(uint64_t));
    if (rasRanks)
      memcpy(rasRanks + irank, &(ringData[irank].rasRank), sizeof(*rasRanks));
  }

exit:
  free(ringData);
  return mcclSuccess;
}

static mcclResult_t sendToRoot(struct mcclBootstrapHandle* handle, struct mcclComm* comm, struct extInfo* info) {
  mcclResult_t ret = mcclSuccess;
  struct mcclSocket sock;
  MCCLCHECK(mcclSocketInit(&sock, &handle->addr, handle->magic, mcclSocketTypeBootstrap, comm->abortFlag));
  MCCLCHECKGOTO(mcclSocketConnect(&sock), ret, fail);
  MCCLCHECKGOTO(socketSend(&sock, info, sizeof(struct extInfo)), ret, fail);
  MCCLCHECK(mcclSocketClose(&sock));
  return ret;
fail:
  (void)mcclSocketClose(&sock);
  return ret;
}

MCCL_PARAM(StaggerRate, "UID_STAGGER_RATE", 7000);
MCCL_PARAM(StaggerThreshold, "UID_STAGGER_THRESHOLD", 256);

MCCL_PARAM(RasEnable, "RAS_ENABLE", 1);

mcclResult_t bootstrapInit(int nHandles, void* handles, struct mcclComm* comm, struct mcclComm* parent) {
  mcclResult_t result = mcclSuccess;
  int rank = comm->rank;
  int nranks = comm->nRanks;
  // char nextPeerHandle[MCCL_NET_HANDLE_MAXSIZE];
  struct bootstrapState* state;
  struct mcclSocket* proxySocket;
  struct mcclSocket sock, listenSockRoot;
  struct extInfo info = {0};
  union ringConnectInfo nextPeer;
  bool performRasAddRanks = true;
  struct rasRankInit* rasRanks = nullptr;

  uint64_t timers[BOOTSTRAP_INIT_TIME_N] = {0};

  MCCLCHECK(mcclCalloc(&state, 1));
  state->rank = rank;
  state->nranks = nranks;
  state->musaDev = comm->musaDev;
  state->abortFlag = comm->abortFlag;
  state->net = comm->mcclNet;
  comm->bootstrap = state;
  if (handles != NULL) {
    comm->magic = state->magic = BOOTSTRAP_HANDLE(handles, 0)->magic; // state and comm magic set to the first magic ID
  } else if (parent != NULL) {
    comm->magic = state->magic = hashCombine(parent->magic, parent->splitCount);
  } else {
    WARN("Bootstrap Init : neither handles nor parent communicator provided");
    return mcclInvalidArgument;
  }

  TRACE(MCCL_BOOTSTRAP, "rank %d nranks %d", rank, nranks);

  BOOTSTRAP_PROF_OPEN(timers[BOOTSTRAP_INIT_TIME_TOTAL]);
  // fill up the info
  info.nranks = nranks;
  info.nroots = nHandles;
  int offset = 0;
  if (comm->isGrow) {
    if (parent != NULL) {
      offset = parent->nRanks - 1;
    } else if (handles != NULL) {
      offset = BOOTSTRAP_HANDLE(handles, 0)->nRanks - 1;
    } else {
      WARN("Bootstrap Init : grow communicator requires parent or unique id");
      return mcclInvalidArgument;
    }
    if (offset < 0 || offset >= nranks) {
      WARN("Bootstrap Init : invalid grow offset %d for %d ranks", offset, nranks);
      return mcclInvalidArgument;
    }
  }
  info.offset = offset;
  // get the ring connection info
  memset(&nextPeer, 0, sizeof(union ringConnectInfo));
  BOOTSTRAP_PROF_OPEN(timers[BOOTSTRAP_INIT_TIME_CREATE]);
  if (mcclParamBootstrapNetEnable()) {
    // Create net interface for other ranks to contact me (all gather)
    MCCLCHECK(netGetDevice(rank, comm, &STATE_LISTEN(state, net.dev)));
    MCCLCHECK(state->net->listen(comm->netContext, STATE_LISTEN(state, net.dev), STATE_LISTEN(state, net.handle), &STATE_LISTEN(state, net.comm)));
    memcpy(info.connectInfo.handle, STATE_LISTEN(state, net.handle), MCCL_NET_HANDLE_MAXSIZE);
  } else {
    // create socket for ring neightbor to contact mee
    MCCLCHECK(createListenSocket(comm, comm->magic, &STATE_LISTEN(state, socket), &info.connectInfo.addr, mcclSocketTypeBootstrap));
  }
  // Create socket for root to contact me using the root's magic
  int curr_root = rootIdFromRank(rank, nranks, nHandles, offset);
  if (curr_root >= 0) {
    MCCLCHECK(createListenSocket(comm, BOOTSTRAP_HANDLE(handles, curr_root)->magic, &listenSockRoot, &info.listenRootAddress, mcclSocketTypeBootstrap));
  }
  BOOTSTRAP_PROF_CLOSE(timers[BOOTSTRAP_INIT_TIME_CREATE]);

  // stagger connection times to avoid an overload of the root
  BOOTSTRAP_PROF_OPEN(timers[BOOTSTRAP_INIT_TIME_DELAY]);
  int nRankRoot = nRankFromRoot(curr_root, nranks, nHandles, offset);
  if (nRankRoot > mcclParamStaggerThreshold()) {
    // for socket the message rate in microsec
    double msg_rate = mcclParamStaggerRate() / 1.0e6;
    long musec = localIdFromRoot(rank, curr_root, nranks, nHandles, offset) / msg_rate;
    struct timespec tv;
    long c_1e6 = 1e6;
    tv.tv_sec = musec / c_1e6;
    tv.tv_nsec = 1e3 * (musec % c_1e6);
    TRACE(MCCL_BOOTSTRAP, "rank %d delaying connection to root by %ld microsec", rank, musec);
    (void)nanosleep(&tv, NULL);
  }
  BOOTSTRAP_PROF_CLOSE(timers[BOOTSTRAP_INIT_TIME_DELAY]);

  // send info on my listening socket to root
  BOOTSTRAP_PROF_OPEN(timers[BOOTSTRAP_INIT_TIME_SEND]);
  // send contact info to my own root
  info.rank = rank;
  info.iroot = curr_root;
  if (curr_root >= 0) {
    MCCLCHECK(sendToRoot(BOOTSTRAP_HANDLE(handles, curr_root), comm, &info));
  }
  if (parent && comm->isGrow && rank != 0) {
    MCCLCHECK(bootstrapSend(parent->bootstrap, rank - 1, 0, &info.connectInfo, sizeof(info.connectInfo)));
  }
  // For grow, ranks below offset are bridged through the parent bootstrap ring and
  // do not normally check in with the root. Send rank 0 as an extra boundary entry
  // so the root can hand its connect info to the last grown rank and close the ring.
  if (parent && comm->isGrow && parent->nRanks > 1 && rank == 0 && handles != NULL && nHandles > 0) {
    info.rank = nranks; // local id nRankFromRoot(0, ...), after the root-owned ranks
    info.iroot = 0;
    MCCLCHECK(sendToRoot(BOOTSTRAP_HANDLE(handles, 0), comm, &info));
  }
  // if needed, send the connection info to the previous root
  if (nHandles > 1 && isFirstFromRoot(rank, curr_root, nranks, nHandles, offset)) {
    int prev_rank = BOOTSTRAP_PID(rank - 1, nranks);
    int prev_root = rootIdFromRank(prev_rank, nranks, nHandles, offset);
    info.rank = prev_rank + 1; // my rank as seen by the previous root
    info.iroot = prev_root;
    if (prev_root >= 0) {
      MCCLCHECK(sendToRoot(BOOTSTRAP_HANDLE(handles, prev_root), comm, &info));
    }
  }
  BOOTSTRAP_PROF_CLOSE(timers[BOOTSTRAP_INIT_TIME_SEND]);

  // get info on my "next" rank in the bootstrap ring from root
  BOOTSTRAP_PROF_OPEN(timers[BOOTSTRAP_INIT_TIME_RECV]);
  if (curr_root >= 0) {
    MCCLCHECK(mcclSocketInit(&sock));
    MCCLCHECK(mcclSocketAccept(&sock, &listenSockRoot));
    MCCLCHECK(socketRecv(&sock, &nextPeer, sizeof(nextPeer)));
    MCCLCHECK(mcclSocketClose(&sock));
    MCCLCHECK(mcclSocketClose(&listenSockRoot));
  }
  if (parent && comm->isGrow && rank != parent->nRanks - 1) {
    MCCLCHECK(bootstrapRecv(parent->bootstrap, rank + 1, 0, &nextPeer, sizeof(nextPeer)));
  }
  BOOTSTRAP_PROF_CLOSE(timers[BOOTSTRAP_INIT_TIME_RECV]);

  // accept and connect the ring network
  if (mcclParamBootstrapNetEnable()) {
    MCCLCHECK(netRingConnect(comm->netContext, state->net, &state->listen, nextPeer.handle,
                             &STATE_RING(state, net.sendComm), &STATE_RING(state, net.sendDevHandle),
                             &STATE_RING(state, net.recvComm), &STATE_RING(state, net.recvDevHandle), state->abortFlag));
  } else {
    MCCLCHECK(socketRingConnect(&nextPeer.addr, &STATE_RING(state, socket.send), &STATE_LISTEN(state, socket), &STATE_RING(state, socket.recv), comm->magic, state->abortFlag));
  }

  // AllGather all listen handlers
  // in case of failure, those resources will be free'd when calling bootstrapDestroy, so we can return immediatly
  MCCLCHECK(mcclCalloc(&state->peerProxyAddresses, nranks));
  MCCLCHECK(mcclCalloc(&proxySocket, 1));
  MCCLCHECKGOTO(createListenSocket(comm, comm->magic, proxySocket, state->peerProxyAddresses + rank, mcclSocketTypeProxy), result, fail);

  MCCLCHECKGOTO(mcclCalloc(&state->peerProxyAddressesUDS, nranks), result, fail);
  MCCLCHECKGOTO(getUDS(state->peerProxyAddressesUDS + rank), result, fail);

  // create a socket for others to reach out (P2P)
  union mcclSocketAddress peerSocketAddress;
  MCCLCHECKGOTO(createListenSocket(comm, comm->magic, &STATE_LISTEN(state, peerSocket), &peerSocketAddress, mcclSocketTypeBootstrap), result, fail);
  MCCLCHECKGOTO(mcclCalloc(&state->peerP2pAddresses, nranks), result, fail);
  memcpy(state->peerP2pAddresses + rank, &peerSocketAddress, sizeof(union mcclSocketAddress));

  // Initialize RAS
  if (mcclParamRasEnable() == 1) {
    // The RAS thread will take care of freeing the memory allocated below.
    MCCLCHECK(mcclCalloc(&rasRanks, nranks));
    memcpy(&rasRanks[rank].addr, &bootstrapNetIfAddr, sizeof(rasRanks[rank].addr));
    rasRanks[rank].pid = getpid();
    rasRanks[rank].musaDev = comm->musaDev;
    rasRanks[rank].mtmlDev = comm->mtmlDev;
    rasRanks[rank].hostHash = getHostHash();
    rasRanks[rank].pidHash = getPidHash();
    if (mcclRasCommInit(comm, rasRanks+rank) != mcclSuccess) {
      INFO(MCCL_INIT|MCCL_RAS, "Continuing in spite of a RAS initialization error");
      // We should still participate in the ringAllInfo below as the peers will be waiting for us.
      // Just make sure that the address is clearly invalid...
      memset(rasRanks+rank, '\0', sizeof(*rasRanks));
      performRasAddRanks = false;
    }
  }

  BOOTSTRAP_PROF_OPEN(timers[BOOTSTRAP_INIT_TIME_RING]);
  MCCLCHECKGOTO(ringAllInfo(comm, state, state->peerP2pAddresses, state->peerProxyAddresses, state->peerProxyAddressesUDS, rasRanks), result, fail);
  BOOTSTRAP_PROF_CLOSE(timers[BOOTSTRAP_INIT_TIME_RING]);

  // Create the service proxy and get the UDS
  MCCLCHECKGOTO(mcclProxyInit(comm, proxySocket, state->peerProxyAddresses, state->peerProxyAddressesUDS), result, fail);

  if (mcclParamRasEnable() == 1 && performRasAddRanks) {
    if (mcclRasAddRanks(rasRanks, nranks) != mcclSuccess)
      INFO(MCCL_INIT|MCCL_RAS, "Continuing in spite of a RAS initialization error");
  }

  BOOTSTRAP_PROF_CLOSE(timers[BOOTSTRAP_INIT_TIME_TOTAL]);
  TRACE(MCCL_BOOTSTRAP, "rank %d nranks %d - DONE", rank, nranks);
  INFO(MCCL_BOOTSTRAP | MCCL_PROFILE, "Bootstrap timings total %f (create %f, send %f, recv %f, ring %f, delay %f)", timers[BOOTSTRAP_INIT_TIME_TOTAL] / 1e9,
       timers[BOOTSTRAP_INIT_TIME_CREATE] / 1e9,
       timers[BOOTSTRAP_INIT_TIME_SEND] / 1e9,
       timers[BOOTSTRAP_INIT_TIME_RECV] / 1e9,
       timers[BOOTSTRAP_INIT_TIME_RING] / 1e9,
       timers[BOOTSTRAP_INIT_TIME_DELAY] / 1e9);
exit:
  return result;
fail:
  free(proxySocket);
  goto exit;
}

mcclResult_t bootstrapSplit(uint64_t magic, struct mcclComm* comm, struct mcclComm* parent, int color, int key, int* parentRanks) {
  mcclResult_t ret = mcclSuccess;
  int rank = comm->rank;
  int nranks = comm->nRanks;
  int prev, next;
  union ringConnectInfo info;
  union ringConnectInfo nextPeer;
  struct mcclSocket* proxySocket = NULL;
  struct bootstrapState* state;

  MCCLCHECKGOTO(mcclCalloc(&state, 1), ret, fail);
  state->rank = rank;
  state->nranks = nranks;
  state->musaDev = comm->musaDev;
  state->abortFlag = comm->abortFlag;
  state->net = comm->mcclNet;
  comm->bootstrap = state;
  comm->magic = state->magic = magic;

  prev = parentRanks[(rank - 1 + nranks) % nranks];
  next = parentRanks[(rank + 1) % nranks];

  // create a handle for the others to reach out to me
  if (mcclParamBootstrapNetEnable()) {
    MCCLCHECKGOTO(netGetDevice(rank, comm, &STATE_LISTEN(state, net.dev)), ret, fail);
    MCCLCHECKGOTO(state->net->listen(comm->netContext, STATE_LISTEN(state, net.dev), STATE_LISTEN(state, net.handle), &STATE_LISTEN(state, net.comm)), ret, fail);
    memcpy(info.handle, STATE_LISTEN(state, net.handle), MCCL_NET_HANDLE_MAXSIZE);
  } else {
    // create socket for ring neightbor to contact mee
    MCCLCHECK(createListenSocket(comm, comm->magic, &STATE_LISTEN(state, socket), &info.addr, mcclSocketTypeBootstrap));
  }
  // create a socket for others to reach out (P2P)
  union mcclSocketAddress peerSocketAddress;
  MCCLCHECK(createListenSocket(comm, comm->magic, &STATE_LISTEN(state, peerSocket), &peerSocketAddress, mcclSocketTypeBootstrap));

  if (mcclParamRasEnable() == 1) {
    if (mcclRasCommInit(comm, nullptr) != mcclSuccess)
      INFO(MCCL_INIT|MCCL_RAS, "Continuing in spite of a RAS initialization error");
  }

  // Get addr from next rank using the parent's connections
  MCCLCHECKGOTO(bootstrapSend(parent->bootstrap, prev, BOOTSTRAP_TAG_COMMSPLIT, &info, sizeof(union ringConnectInfo)), ret, fail);
  MCCLCHECKGOTO(bootstrapRecv(parent->bootstrap, next, BOOTSTRAP_TAG_COMMSPLIT, &nextPeer, sizeof(union ringConnectInfo)), ret, fail);
  if (mcclParamBootstrapNetEnable()) {
    MCCLCHECKGOTO(netRingConnect(comm->netContext, state->net, &state->listen, nextPeer.handle,
                                 &STATE_RING(state, net.sendComm), &STATE_RING(state, net.sendDevHandle),
                                 &STATE_RING(state, net.recvComm), &STATE_RING(state, net.recvDevHandle), state->abortFlag),
                  ret, fail);
  } else {
    MCCLCHECK(socketRingConnect(&nextPeer.addr, &STATE_RING(state, socket.send), &STATE_LISTEN(state, socket), &STATE_RING(state, socket.recv), comm->magic, state->abortFlag));
  }

  MCCLCHECKGOTO(mcclCalloc(&state->peerP2pAddresses, nranks), ret, fail);
  memcpy(state->peerP2pAddresses + rank, &peerSocketAddress, sizeof(union mcclSocketAddress));
  if (parent->shareResources) {
    /* map local rank to top parent local rank. */
    for (int i = 0; i < nranks; ++i) {
      comm->topParentRanks[i] = parent->topParentRanks[parentRanks[i]];
    }
    MCCLCHECKGOTO(ringAllInfo(comm, state, state->peerP2pAddresses, NULL, NULL, NULL), ret, fail);
  } else {
    MCCLCHECKGOTO(mcclCalloc(&state->peerProxyAddresses, nranks), ret, fail);
    MCCLCHECKGOTO(mcclCalloc(&state->peerProxyAddressesUDS, nranks), ret, fail);
    // Create the service proxy and get the UDS
    MCCLCHECKGOTO(mcclCalloc(&proxySocket, 1), ret, fail);
    MCCLCHECKGOTO(getUDS(state->peerProxyAddressesUDS + rank), ret, fail);
    MCCLCHECKGOTO(createListenSocket(comm, comm->magic, proxySocket, state->peerProxyAddresses + rank, mcclSocketTypeProxy), ret, fail);
    MCCLCHECKGOTO(ringAllInfo(comm, state, state->peerP2pAddresses, state->peerProxyAddresses, state->peerProxyAddressesUDS, NULL), ret, fail);
    MCCLCHECKGOTO(mcclProxyInit(comm, proxySocket, state->peerProxyAddresses, state->peerProxyAddressesUDS), ret, fail);
  }

  TRACE(MCCL_BOOTSTRAP, "bootstrapSplit: comm %p parent %p rank %d nranks %d color %d key %d prev %d next %d - DONE", comm, parent, rank, nranks,
        color, key, prev, next);

exit:
  return ret;
fail:
  free(proxySocket);
  goto exit;
}

struct socketAckInfo {
  int rank;
  int tag;
};
static mcclResult_t socketConnect(void* commState, int peer, int tag, struct mcclSocket* sock) {
  mcclResult_t ret = mcclSuccess;
  struct bootstrapState* state = (struct bootstrapState*)commState;

  struct socketAckInfo ack = (struct socketAckInfo){.rank = state->rank, .tag = tag};
  MCCLCHECKGOTO(mcclSocketInit(sock, state->peerP2pAddresses + peer, state->magic, mcclSocketTypeBootstrap, state->abortFlag), ret, fail);
  MCCLCHECKGOTO(mcclSocketConnect(sock), ret, fail);
  MCCLCHECKGOTO(socketSend(sock, &ack, sizeof(struct socketAckInfo)), ret, fail);
  return mcclSuccess;
fail:
  (void)mcclSocketClose(sock);
  return ret;
}
mcclResult_t bootstrapSend(void* commState, int peer, int tag, void* data, int size) {
  mcclResult_t ret = mcclSuccess;
  struct mcclSocket sock;
  TRACE(MCCL_BOOTSTRAP, "Sending to peer=%d tag=%d size=%d", peer, tag, size);
  MCCLCHECK(socketConnect(commState, peer, tag, &sock));
  MCCLCHECKGOTO(socketSend(&sock, data, size), ret, fail);
  TRACE(MCCL_BOOTSTRAP, "Sent to peer=%d tag=%d size=%d", peer, tag, size);
  MCCLCHECK(mcclSocketClose(&sock));
  return ret;
fail:
  (void)mcclSocketClose(&sock);
  return ret;
}
// Bootstrap send/receive functions
static mcclResult_t unexpectedEnqueue(struct bootstrapState* state, int peer, int tag, struct mcclSocket* sock) {
  // New unex
  struct unexConn* unex;
  MCCLCHECK(mcclCalloc(&unex, 1));
  unex->peer = peer;
  unex->tag = tag;
  memcpy(&unex->sock, sock, sizeof(struct mcclSocket));

  // Enqueue
  struct unexConn* list = state->unexpectedConnections;
  if (list == NULL) {
    state->unexpectedConnections = unex;
    return mcclSuccess;
  }
  while (list->next) list = list->next;
  list->next = unex;
  return mcclSuccess;
}
static mcclResult_t unexpectedDequeue(struct bootstrapState* state, int peer, int tag, struct mcclSocket* sock, int* found) {
  struct unexConn* elem = state->unexpectedConnections;
  struct unexConn* prev = NULL;
  *found = 0;
  while (elem) {
    if ((peer < 0 || elem->peer == peer) && elem->tag == tag) {
      if (prev == NULL) {
        state->unexpectedConnections = elem->next;
      } else {
        prev->next = elem->next;
      }
      memcpy(sock, &elem->sock, sizeof(struct mcclSocket));
      free(elem);
      *found = 1;
      return mcclSuccess;
    }
    prev = elem;
    elem = elem->next;
  }
  return mcclSuccess;
}

static void unexpectedFree(struct bootstrapState* state) {
  struct unexConn* elem = state->unexpectedConnections;
  struct unexConn* prev = NULL;

  while (elem) {
    prev = elem;
    elem = elem->next;
    free(prev);
  }
  return;
}

// We can't know who we'll receive from, so we need to receive everything at once
static mcclResult_t socketAccept(void* commState, int peer, int tag, struct mcclSocket* sock) {
  mcclResult_t ret = mcclSuccess;
  struct bootstrapState* state = (struct bootstrapState*)commState;

  // Search unexpected connections first
  int found;
  MCCLCHECK(unexpectedDequeue(state, peer, tag, sock, &found));
  if (found) return mcclSuccess;

  // Then look for new connections
  while (1) {
    struct socketAckInfo ack = {0};
    MCCLCHECKGOTO(mcclSocketInit(sock), ret, fail);
    MCCLCHECKGOTO(mcclSocketAccept(sock, &STATE_LISTEN(state, peerSocket)), ret, fail);
    MCCLCHECKGOTO(socketRecv(sock, &ack, sizeof(struct socketAckInfo)), ret, fail);
    if ((peer < 0 || ack.rank == peer) && ack.tag == tag) return mcclSuccess;
    MCCLCHECKGOTO(unexpectedEnqueue(state, ack.rank, ack.tag, sock), ret, fail);
  }
  return mcclSuccess;
fail:
  (void)mcclSocketClose(sock);
  return ret;
}
// We can't know who we'll receive from, so we need to receive everything at once
mcclResult_t bootstrapRecv(void* commState, int peer, int tag, void* data, int size) {
  mcclResult_t ret;
  struct mcclSocket sock;
  MCCLCHECK(socketAccept(commState, peer, tag, &sock));
  TRACE(MCCL_BOOTSTRAP, "Receiving tag=%d peer=%d size=%d", tag, peer, size);
  MCCLCHECKGOTO(socketRecv(&sock, ((char*)data), size), ret, fail);
  MCCLCHECKGOTO(mcclSocketClose(&sock, /*wait*/true), ret, fail);
  return ret;
fail:
  (void)mcclSocketClose(&sock);
  return ret;
}

static mcclResult_t netRingAllGather(mcclNet_t* net, void* sendComm, void* recvComm, int rank, int nranks, char* data, int size, volatile uint32_t* abortFlag) {
  mcclResult_t res;
  uint64_t tFirst = 0, tRest = 0;
  void* sendDataHandle = NULL;
  void* recvDataHandle = NULL;
  MCCLCHECKGOTO(netReg(net, sendComm, data, nranks * size, &sendDataHandle), res, exit);
  MCCLCHECKGOTO(netReg(net, recvComm, data, nranks * size, &recvDataHandle), res, exit);
  /* Simple ring based AllGather
   * At each step i receive data from (rank-i-1) from prev
   * and send previous step's data from (rank-i) to next
   */
  TRACE(MCCL_BOOTSTRAP, "NetRingAllGather started");
  BOOTSTRAP_PROF_OPEN(tFirst);
  for (int i = 0; i < nranks - 1; i++) {
    int tag = i;
    size_t rslice = (rank - i - 1 + nranks) % nranks;
    size_t sslice = (rank - i + nranks) % nranks;
    void* recv_data = data + rslice * size;
    void* send_data = data + sslice * size;
    MCCLCHECKGOTO(netSendRecv(net, sendComm, send_data, size, sendDataHandle, recvComm, recv_data, size, recvDataHandle, tag, abortFlag), res, exit);
    if (i == 0) {
      BOOTSTRAP_PROF_CLOSE(tFirst);
      BOOTSTRAP_PROF_OPEN(tRest);
    }
  }
  BOOTSTRAP_PROF_CLOSE(tRest);
  TRACE(MCCL_BOOTSTRAP | MCCL_PROFILE, "netRingAllGather first message in %f (%f MB/sec), rest in %f (%f MB/sec)", tFirst / 1e9, (size / 1e6) / (tFirst / 1e9), tRest / 1e9, (nranks - 1) * (size / 1e6) / (tRest / 1e9));
exit:
  // do not fail in case of error, try to deregister as much as possible
  if (sendDataHandle) netDereg(net, sendComm, &sendDataHandle);
  if (recvDataHandle) netDereg(net, recvComm, &recvDataHandle);
  return res;
}
static mcclResult_t socketRingAllGather(struct mcclSocket* nextSock, struct mcclSocket* prevSock, int rank, int nranks, char* data, int size) {
  mcclResult_t res = mcclSuccess;
  uint64_t tFirst = 0, tRest = 0;
  /* Simple ring based AllGather
   * At each step i receive data from (rank-i-1) from prev
   * and send previous step's data from (rank-i) to next
   */
  TRACE(MCCL_BOOTSTRAP, "socketRingAllGather started: rank=%d nranks=%d", rank, nranks);
  int totalSteps = nranks / 2;
  TRACE(MCCL_BOOTSTRAP, "bidirectional bootstrap: totalSteps=%d", totalSteps);
  BOOTSTRAP_PROF_OPEN(tFirst);
  for (int step = 0; step < totalSteps; step++) {
    // N ranks requires (N-1)/2 steps for the double ring  algorithm. If N is even, the last step is requires a single send/recv
    bool isFinalUnidirectional = (step == totalSteps - 1) && (nranks % 2 == 0);
    // Ring0: ring from previous to next
    int sendSliceRing0 = (rank - step + nranks) % nranks;      // Send this slice to next neighbor
    int recvSliceRing0 = (rank - step - 1 + nranks) % nranks;  // Receive this slice from prev neighbor
    // Ring1: ring from next to previous
    int sendSliceRing1 = (rank + step) % nranks;               // Send this slice to prev neighbor
    int recvSliceRing1 = (rank + step + 1) % nranks;           // Receive this slice from next neighbor
    if (isFinalUnidirectional) {
      // Final unidirectional step, only Ring0 is used
      MCCLCHECKGOTO(socketSendRecv(nextSock, data + sendSliceRing0 * size, size, prevSock, data + recvSliceRing0 * size, size), res, exit);
    } else {
      // Bidirectional step: Ring0 and Ring1 are used simultaneously
      struct mcclSocketOp ops[4] = {
        {MCCL_SOCKET_SEND, nextSock, data + sendSliceRing0 * size, size, 0},  // Ring0: send to next
        {MCCL_SOCKET_RECV, prevSock, data + recvSliceRing0 * size, size, 0},  // Ring0: recv from prev
        {MCCL_SOCKET_SEND, prevSock, data + sendSliceRing1 * size, size, 0},  // Ring1: send to prev
        {MCCL_SOCKET_RECV, nextSock, data + recvSliceRing1 * size, size, 0}   // Ring1: recv from next
      };
      MCCLCHECKGOTO(socketDoubleSendRecv(ops), res, exit);
    }
    if (step == 0) {
      BOOTSTRAP_PROF_CLOSE(tFirst);
      BOOTSTRAP_PROF_OPEN(tRest);
    }
  }
  BOOTSTRAP_PROF_CLOSE(tRest);
  TRACE(MCCL_BOOTSTRAP | MCCL_PROFILE, "socketRingAllGather first message in %f (%f MB/sec), rest in %f (%f MB/sec)", tFirst / 1e9, (size / 1e6) / (tFirst / 1e9), tRest / 1e9, (nranks - 1) * (size / 1e6) / (tRest / 1e9));
exit:
  return res;
}
mcclResult_t bootstrapAllGather(void* commState, void* allData, int size) {
  mcclResult_t res = mcclSuccess;
  struct bootstrapState* state = (struct bootstrapState*)commState;
  int rank = state->rank;
  int nranks = state->nranks;

  TRACE(MCCL_BOOTSTRAP, "rank %d nranks %d size %d - AllGather", rank, nranks, size);

  uint64_t time = 0;
  BOOTSTRAP_PROF_OPEN(time);
  if (mcclParamBootstrapNetEnable()) {
    MCCLCHECKGOTO(netRingAllGather(state->net, STATE_RING(state, net.sendComm), STATE_RING(state, net.recvComm), rank, nranks, (char*)allData, size, state->abortFlag), res, exit);
  } else {
    MCCLCHECKGOTO(socketRingAllGather(&STATE_RING(state, socket.send), &STATE_RING(state, socket.recv), rank, nranks, (char*)allData, size), res, exit);
  }
exit:
  BOOTSTRAP_PROF_CLOSE(time);
  TRACE(MCCL_BOOTSTRAP | MCCL_PROFILE, "bootstrapAllGather for %d B done in %f sec: %f MB/sec", size, time / 1e9, (nranks * size / 1e6) / (time / 1e9));
  TRACE(MCCL_BOOTSTRAP, "rank %d nranks %d size %d - AllGather DONE", rank, nranks, size);
  return res;
}

static mcclResult_t bootstrapP2PBarrier(void* commState, int* ranks, int rank, int nranks, int tag) {
  if (nranks == 1)
    return mcclSuccess;
  /* Simple [intra] process barrier
   *
   * Based on the dissemination algorithm by Debra Hensgen, Raphael Finkel, and Udi Manbet,
   * "Two Algorithms for Barrier Synchronization," International Journal of Parallel Programming, 17(1):1-17, 1988"
   */
  int data[1] = {0};
  for (int mask = 1; mask < nranks; mask <<= 1) {
    int src = (rank - mask + nranks) % nranks;
    int dst = (rank + mask) % nranks;
    MCCLCHECK(bootstrapSend(commState, ranks ? ranks[dst] : dst, tag, data, sizeof(data)));
    MCCLCHECK(bootstrapRecv(commState, ranks ? ranks[src] : src, tag, data, sizeof(data)));
  }
  return mcclSuccess;
}

mcclResult_t bootstrapIntraNodeBarrier(void* commState, int* ranks, int rank, int nranks, int tag) {
  uint64_t time = 0;
  BOOTSTRAP_PROF_OPEN(time);
  MCCLCHECK(bootstrapP2PBarrier(commState, ranks, rank, nranks, tag));
  BOOTSTRAP_PROF_CLOSE(time);
  TRACE(MCCL_BOOTSTRAP | MCCL_PROFILE, "bootstrapIntraNodeBarrier done in %f sec", time / 1e9);
  return mcclSuccess;
}

mcclResult_t bootstrapBarrier(void* commState, int rank, int nranks, int tag) {
  uint64_t time = 0;
  BOOTSTRAP_PROF_OPEN(time);
  MCCLCHECK(bootstrapP2PBarrier(commState, NULL, rank, nranks, tag));
  BOOTSTRAP_PROF_CLOSE(time);
  TRACE(MCCL_BOOTSTRAP | MCCL_PROFILE, "bootstrapBarrier done in %f sec", time / 1e9);
  return mcclSuccess;
}

mcclResult_t bootstrapIntraNodeAllGather(void* commState, int* ranks, int rank, int nranks, void* allData, int size) {
  if (nranks == 1) return mcclSuccess;
  TRACE(MCCL_INIT, "rank %d nranks %d size %d - ENTER", rank, nranks, size);

  int prevRank = ranks[(rank - 1 + nranks) % nranks];
  int nextRank = ranks[(rank + 1) % nranks];
  // intraNode bootstrap is done defacto using the socket-based implementation
  struct mcclSocket recvSocket, sendSocket;
  MCCLCHECK(socketConnect(commState, nextRank, BOOTSTRAP_TAG_INTRANODE_ALLGATHER, &sendSocket));
  MCCLCHECK(socketAccept(commState, prevRank, BOOTSTRAP_TAG_INTRANODE_ALLGATHER, &recvSocket));

  MCCLCHECK(socketRingAllGather(&sendSocket, &recvSocket, rank, nranks, (char*)allData, size));

  MCCLCHECK(mcclSocketClose(&sendSocket));
  MCCLCHECK(mcclSocketClose(&recvSocket));

  TRACE(MCCL_INIT, "rank %d nranks %d size %d - DONE", rank, nranks, size);
  return mcclSuccess;
}

// [IntraNode] in-place Broadcast
static mcclResult_t bootstrapP2PBroadcast(void* commState, int* ranks, int rank, int nranks, int root, void* bcastData, int size) {
  if (nranks == 1) return mcclSuccess;
  if (rank == root) {
    for (int i = 0; i < nranks; i++) {
      if (i != root) MCCLCHECK(bootstrapSend(commState, ranks ? ranks[i] : i, /*tag=*/ranks ? ranks[i] : i, bcastData, size));
    }
  } else {
    MCCLCHECK(bootstrapRecv(commState, ranks ? ranks[root] : root, /*tag=*/ranks ? ranks[rank] : rank, bcastData, size));
  }
  return mcclSuccess;
}

mcclResult_t bootstrapIntraNodeBroadcast(void* commState, int* ranks, int rank, int nranks, int root, void* bcastData, int size) {
  uint64_t time = 0;
  BOOTSTRAP_PROF_OPEN(time);
  MCCLCHECK(bootstrapP2PBroadcast(commState, ranks, rank, nranks, root, bcastData, size));
  BOOTSTRAP_PROF_CLOSE(time);
  TRACE(MCCL_BOOTSTRAP | MCCL_PROFILE, "bootstrapIntraNodeBroadcast for %d B done in %f sec: %f MB/sec", size, time / 1e9, (nranks * size / 1e6) / (time / 1e9));
  return mcclSuccess;
}
mcclResult_t bootstrapBroadcast(void* commState, int rank, int nranks, int root, void* bcastData, int size) {
  uint64_t time = 0;
  BOOTSTRAP_PROF_OPEN(time);
  MCCLCHECK(bootstrapP2PBroadcast(commState, NULL, rank, nranks, root, bcastData, size));
  BOOTSTRAP_PROF_CLOSE(time);
  TRACE(MCCL_BOOTSTRAP | MCCL_PROFILE, "bootstrapBroadcast done in %f sec", time / 1e9);
  return mcclSuccess;
}

mcclResult_t bootstrapClose(void* commState) {
  if (commState == NULL)
    return mcclSuccess;
  struct bootstrapState* state = (struct bootstrapState*)commState;
  // close unexpected and return an error if we are not aborting and still operations in the pipe
  if (state->unexpectedConnections != NULL) {
    unexpectedFree(state);
    if (__atomic_load_n(state->abortFlag, __ATOMIC_ACQUIRE) == 0) {
      WARN("Unexpected connections are not empty");
      return mcclInternalError;
    }
  }
  if (mcclParamBootstrapNetEnable()) {
    MCCLCHECK(state->net->closeSend(STATE_RING(state, net.sendComm)));
    MCCLCHECK(state->net->closeRecv(STATE_RING(state, net.recvComm)));
    MCCLCHECK(state->net->closeListen(STATE_LISTEN(state, net.comm)));
  } else {
    MCCLCHECK(mcclSocketClose(&STATE_RING(state, socket.send)));
    MCCLCHECK(mcclSocketClose(&STATE_RING(state, socket.recv)));
    MCCLCHECK(mcclSocketClose(&STATE_LISTEN(state, socket)));
  }
  // close the p2p socket
  MCCLCHECK(mcclSocketClose(&STATE_LISTEN(state, peerSocket)));

  // proxy things are free'd elsewhere
  free(state->peerP2pAddresses);
  free(state);
  return mcclSuccess;
}

mcclResult_t bootstrapAbort(void* commState) {
  if (commState == NULL)
    return mcclSuccess;
  struct bootstrapState* state = (struct bootstrapState*)commState;
  // when aborting we need to close the proxy here (maybe?)
  free(state->peerProxyAddresses);
  free(state->peerProxyAddressesUDS);
  MCCLCHECK(bootstrapClose(commState));
  return mcclSuccess;
}
