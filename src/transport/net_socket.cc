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
#include "core.h"
#include "socket.h"
#include "net.h"
#include "param.h"
#include "profiler/net_socket.h"

#include <pthread.h>
#include <stdlib.h>
#include <poll.h>
#include <limits.h>
#include <fcntl.h>
#include <mutex>
#include <condition_variable>

/* Init functions */
static int mcclNetIfs = -1;
struct mcclNetSocketDev {
  union mcclSocketAddress addr;
  char devName[MAX_IF_NAME_SIZE];
  char* pciPath;
};
static struct mcclNetSocketDev mcclNetSocketDevs[MAX_IFS];

static std::mutex mcclNetSocketMutex;

static mcclResult_t mcclNetSocketGetPciPath(char* devName, char** pciPath) {
  char devicePath[PATH_MAX];
  snprintf(devicePath, PATH_MAX, "/sys/class/net/%s/device", devName);
  // May return NULL if the file doesn't exist.
  *pciPath = realpath(devicePath, NULL);
  return mcclSuccess;
}

static mcclProfilerCallback_t mcclProfilerFunction;

// With mcclNet_v11_t the MCCL core initializes the network plugin per-communicator
// rather than once for all communicators. However, the internal plugin implementation
// still assumes the plugin is initialized only once across all communicators. The ref
// counter makes sure the plugin internally initializes only once. When per communicator
// context support is added to the plugin the ref counter can be removed.
static int netRefCount;

mcclResult_t mcclNetSocketInit(void** ctx, uint64_t commId, mcclNetCommConfig_t* config, mcclDebugLogger_t logFunction, mcclProfilerCallback_t profFunction) {
  if (netRefCount++) return mcclSuccess;
  mcclProfilerFunction = profFunction;
  if (mcclNetIfs == -1) {
    std::lock_guard<std::mutex> lock(mcclNetSocketMutex);
    if (mcclNetIfs == -1) {
      char names[MAX_IF_NAME_SIZE*MAX_IFS];
      union mcclSocketAddress addrs[MAX_IFS];
      MCCLCHECK(mcclFindInterfaces(names, addrs, MAX_IF_NAME_SIZE, MAX_IFS, &mcclNetIfs));
      if (mcclNetIfs <= 0) {
        WARN("NET/Socket : no interface found");
        return mcclInternalError;
      } else {
        #define MAX_LINE_LEN (2047)
        char line[MAX_LINE_LEN+1];
        char addrline[SOCKET_NAME_MAXLEN+1];
        line[0] = '\0';
        addrline[SOCKET_NAME_MAXLEN] = '\0';
        for (int i=0; i<mcclNetIfs; i++) {
          strcpy(mcclNetSocketDevs[i].devName, names+i*MAX_IF_NAME_SIZE);
          memcpy(&mcclNetSocketDevs[i].addr, addrs+i, sizeof(union mcclSocketAddress));
          MCCLCHECK(mcclNetSocketGetPciPath(mcclNetSocketDevs[i].devName, &mcclNetSocketDevs[i].pciPath));
          snprintf(line+strlen(line), MAX_LINE_LEN-strlen(line), " [%d]%s:%s", i, names+i*MAX_IF_NAME_SIZE,
              mcclSocketToString(&addrs[i], addrline));
        }
        line[MAX_LINE_LEN] = '\0';
        INFO(MCCL_INIT|MCCL_NET,"NET/Socket : Using%s", line);
      }
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclNetSocketDevices(int* ndev) {
  *ndev = mcclNetIfs;
  return mcclSuccess;
}

static mcclResult_t mcclNetSocketGetSpeed(char* devName, int* speed) {
  mcclResult_t ret = mcclSuccess;
  *speed = 0;
  char speedPath[PATH_MAX];
  snprintf(speedPath, sizeof(speedPath), "/sys/class/net/%s/speed", devName);
  int fd = -1;
  SYSCHECKSYNC(open(speedPath, O_RDONLY), "open", fd);
  if (fd != -1) {
    char speedStr[] = "        ";
    int n;
    // Allow this to silently fail
    n = read(fd, speedStr, sizeof(speedStr)-1);
    if (n > 0) {
      *speed = strtol(speedStr, NULL, 0);
    }
  }
  if (*speed <= 0) {
    INFO(MCCL_NET, "Could not get speed from %s. Defaulting to 10 Gbps.", speedPath);
    *speed = 10000;
  }
  if (fd != -1) SYSCHECK(close(fd), "close");
  return ret;
}

mcclResult_t mcclNetSocketGetProperties(int dev, mcclNetProperties_t* props) {
  props->name = mcclNetSocketDevs[dev].devName;
  props->pciPath = mcclNetSocketDevs[dev].pciPath;
  props->guid = dev;
  props->ptrSupport = MCCL_PTR_HOST;
  props->regIsGlobal = 0;
  props->forceFlush = 0;
  MCCLCHECK(mcclNetSocketGetSpeed(props->name, &props->speed));
  props->latency = 0; // Not set
  props->port = 0;
  props->maxComms = 65536;
  props->maxRecvs = 1;
  props->netDeviceType    = MCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = MCCL_NET_DEVICE_INVALID_VERSION;
  props->maxP2pBytes = MCCL_MAX_NET_SIZE_BYTES;
  props->maxCollBytes = MAX_COLLNET_SIZE;
  props->maxMultiRequestSize = 1;
  return mcclSuccess;
}

/* Communication functions */

#define MAX_SOCKETS 64
#define MAX_THREADS 16
#define MAX_REQUESTS MCCL_NET_MAX_REQUESTS

MCCL_PARAM(SocketInlineSize, "SOCKET_INLINE", /*128 B=*/1 << 7);
MCCL_PARAM(SocketMinTaskSize, "SOCKET_MIN_TASKSIZE", /*64 kiB=*/1 << 16);
MCCL_PARAM(SocketNsocksPerThread, "NSOCKS_PERTHREAD", -2);
MCCL_PARAM(SocketNthreads, "SOCKET_NTHREADS", -2);

enum mcclNetSocketCommState {
  mcclNetSocketCommStateStart = 0,
  mcclNetSocketCommStateConnect = 1,
  mcclNetSocketCommStateAccept = 3,
  mcclNetSocketCommStateSend = 4,
  mcclNetSocketCommStateRecv = 5,
};

struct mcclNetSocketCommStage {
  enum mcclNetSocketCommState state;
  uint8_t iteration;
  struct mcclSocket* sock;
  struct mcclNetSocketComm* comm;
};

struct mcclNetSocketHandle {
  union mcclSocketAddress connectAddr;
  uint64_t magic; // random number to help debugging
  int nSocks;
  int nThreads;
  struct mcclNetSocketCommStage stage;
};

struct mcclNetSocketTask {
  int op;
  void* data;
  int size;
  struct mcclSocket* sock;
  int offset;
  int used;
  mcclResult_t result;
};

struct mcclProfilerInfo {
  void* eHandle;
  void* pHandle;
};

struct mcclNetSocketRequest {
  int op;
  void* data;
  int size;
  void* inlineData;
  struct mcclSocket* ctrlSock;
  int offset;
  int used;
  struct mcclNetSocketComm* comm;
  struct mcclNetSocketTask* tasks[MAX_SOCKETS];
  int nSubs;
  struct mcclProfilerInfo pInfo;
};

struct mcclNetSocketTaskQueue {
  int next;
  int len;
  struct mcclNetSocketTask* tasks;
};

struct mcclNetSocketThreadResources {
  struct mcclNetSocketTaskQueue threadTaskQueue;
  int stop;
  struct mcclNetSocketComm* comm;
  struct mcclProfilerInfo* pInfo;
  std::mutex threadMutex;
  std::condition_variable threadCond;
};

struct mcclNetSocketListenComm {
  struct mcclSocket sock;
  struct mcclNetSocketCommStage stage;
  int nSocks;
  int nThreads;
  int dev;
};

struct mcclNetSocketComm {
  struct mcclSocket ctrlSock;
  struct mcclSocket socks[MAX_SOCKETS];
  int dev;
  int musaDev;
  int nSocks;
  int nThreads;
  int nextSock;
  void* inlineData;
  struct mcclNetSocketRequest requests[MAX_REQUESTS];
  pthread_t helperThread[MAX_THREADS];
  struct mcclNetSocketThreadResources threadResources[MAX_THREADS];
};

void* persistentSocketThread(void *args_) {
  struct mcclNetSocketThreadResources* resource = (struct mcclNetSocketThreadResources*)args_;
  struct mcclNetSocketComm* comm = resource->comm;
  struct mcclNetSocketTaskQueue* myQueue = &resource->threadTaskQueue;
  int nSocksPerThread = comm->nSocks / comm->nThreads;
#ifdef MCCL_ENABLE_NET_PROFILING
  void* eHandle[MAX_REQUESTS*MAX_SOCKETS] = { 0 };
#endif
  while (1) {
    int idle = 1;
    int mark = myQueue->next; // mark newest task seen
    for (int i=0; i<myQueue->len; i+=nSocksPerThread) {
      int repeat;
      do {
        repeat = 0;
        for (int j=0; j<nSocksPerThread; j++) {
          struct mcclNetSocketTask* r = myQueue->tasks+i+j;
          if (r != NULL && r->used == 1 && r->offset < r->size) {
#ifdef MCCL_ENABLE_NET_PROFILING
            if (!eHandle[i+j]) {
              mcclProfilerNetSockDescr_v1_t data;
              data.type = mcclProfileSocket;
              data.sock.fd = r->sock->fd;
              data.sock.op = r->op;
              data.sock.length = r->size;
              mcclProfilerFunction(&eHandle[i+j], mcclProfilerNetEventStart, resource->pInfo->pHandle, MCCL_PROFILER_NET_TYPE_SOCK | 1, &data);
            }
#endif
            r->result = mcclSocketProgress(r->op, r->sock, r->data, r->size, &r->offset);
            if (r->result != mcclSuccess) {
#ifdef MCCL_ENABLE_NET_PROFILING
              mcclProfilerFunction(&eHandle[i+j], mcclProfilerNetEventStop, NULL, 0, NULL);
              eHandle[i+j] = NULL;
#endif
              WARN("NET/Socket : socket progress error");
              return NULL;
            }
            idle = 0;
            if (r->offset < r->size) repeat = 1;
#ifdef MCCL_ENABLE_NET_PROFILING
            if (repeat == 0) {
              mcclProfilerFunction(&eHandle[i+j], mcclProfilerNetEventStop, NULL, 0, NULL);
              eHandle[i+j] = NULL;
            }
#endif
          }
        }
      } while (repeat);
    }
    if (idle) {
      std::unique_lock<std::mutex> lock(resource->threadMutex);
      resource->threadCond.wait(lock, [&] { return mark != myQueue->next || resource->stop; });
    }
    if (resource->stop) return NULL;
  }
}

mcclResult_t mcclNetSocketGetNsockNthread(int dev, int* ns, int* nt) {
  mcclResult_t ret = mcclSuccess;
  int nSocksPerThread = mcclParamSocketNsocksPerThread();
  int nThreads = mcclParamSocketNthreads();
  if (nThreads > MAX_THREADS) {
    WARN("NET/Socket : MCCL_SOCKET_NTHREADS is greater than the maximum allowed, setting to %d", MAX_THREADS);
    nThreads = MAX_THREADS;
  }
  int fd = -1;
  int nSocks;
  if (nThreads == -2 || nSocksPerThread == -2) {
    // Auto-detection
    int autoNt=0, autoNs=1; // By default, we only use the main thread and do not spawn extra threads
    char vendorPath[PATH_MAX];
    snprintf(vendorPath, PATH_MAX, "/sys/class/net/%s/device/vendor", mcclNetSocketDevs[dev].devName);
    // Coverity is wrong.  NULL second argument to realpath() is OK by POSIX.1-2008.
    // coverity[alias_transfer:FALSE]
    char* rPath = realpath(vendorPath, NULL);
    fd = open(rPath, O_RDONLY);
    free(rPath);
    if (fd == -1) {
      // Could not find device vendor. This is handled silently so
      // we don't want to print an INFO error.
      TRACE(MCCL_NET, "Open of %s failed : %s", vendorPath, strerror(errno));
      goto end;
    }
    char vendor[7];
    strncpy(vendor, "0x0000", 7);
    SYSCHECKGOTO(read(fd, vendor, 6), "read", ret, fail);
    if (strcmp(vendor, "0x1d0f") == 0) { // AWS
      autoNt = 2;
      autoNs = 8;
    } else if (strcmp(vendor, "0x1ae0") == 0) { // GCP
      autoNt = 4;
      autoNs = 1;
    }
end:
    if (nThreads == -2) nThreads = autoNt;
    if (nSocksPerThread == -2) nSocksPerThread = autoNs;
  }
  nSocks = nSocksPerThread * nThreads;
  if (nSocks > MAX_SOCKETS) {
    nSocksPerThread = MAX_SOCKETS/nThreads;
    WARN("NET/Socket : the total number of sockets is greater than the maximum allowed, setting MCCL_NSOCKS_PERTHREAD to %d", nSocksPerThread);
    nSocks = nSocksPerThread * nThreads;
  }
  *ns = nSocks;
  *nt = nThreads;
  if (nSocks > 0) INFO(MCCL_INIT, "NET/Socket: Using %d threads and %d sockets per thread", nThreads, nSocksPerThread);
exit:
  if (fd != -1) close(fd);
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclNetSocketListen(void* ctx, int dev, void* opaqueHandle, void** listenComm) {
  if (dev < 0 || dev >= mcclNetIfs) { // data transfer socket is based on specified dev
    WARN("NET/Socket : mcclNetSocketListen dev=%d mcclNetIfs=%d", dev, mcclNetIfs);
    return mcclInternalError;
  }
  mcclResult_t ret = mcclSuccess;
  struct mcclNetSocketHandle* handle = (struct mcclNetSocketHandle*) opaqueHandle;
  memset(handle, 0, sizeof(struct mcclNetSocketHandle));
  static_assert(sizeof(struct mcclNetSocketHandle) <= MCCL_NET_HANDLE_MAXSIZE, "mcclNetSocketHandle size too large");
  struct mcclNetSocketListenComm* comm;
  MCCLCHECK(mcclCalloc(&comm, 1));
  handle->magic = MCCL_SOCKET_MAGIC;
  MCCLCHECKGOTO(mcclSocketInit(&comm->sock, &mcclNetSocketDevs[dev].addr, handle->magic, mcclSocketTypeNetSocket, NULL, 1), ret, fail);
  MCCLCHECKGOTO(mcclSocketListen(&comm->sock), ret, fail);
  MCCLCHECKGOTO(mcclSocketGetAddr(&comm->sock, &handle->connectAddr), ret, fail);
  MCCLCHECKGOTO(mcclNetSocketGetNsockNthread(dev, &comm->nSocks, &comm->nThreads), ret, fail);
  handle->nSocks = comm->nSocks;
  handle->nThreads = comm->nThreads;
  comm->dev = dev;
  *listenComm = comm;
exit:
  return ret;
fail:
  (void)mcclSocketClose(&comm->sock);
  free(comm);
  goto exit;
}

#define SOCKET_CTRL_SIZE (sizeof(int))
mcclResult_t mcclNetSocketConnect(void* ctx, int dev, void* opaqueHandle, void** sendComm, mcclNetDeviceHandle_t** /*sendDevComm*/) {
  if (dev < 0 || dev >= mcclNetIfs) { // data transfer socket is based on specified dev
    return mcclInternalError;
  }

  int ready;
  struct mcclNetSocketHandle* handle = (struct mcclNetSocketHandle*) opaqueHandle;
  struct mcclNetSocketCommStage* stage = &handle->stage;
  struct mcclNetSocketComm* comm = stage->comm;
  uint8_t i = stage->iteration;
  struct mcclSocket* sock = stage->sock;
  *sendComm = NULL;

  if (stage->state == mcclNetSocketCommStateConnect) goto socket_connect_check;
  if (stage->state == mcclNetSocketCommStateSend) goto socket_send;

  comm = new mcclNetSocketComm();
  stage->comm = comm;
  comm->nSocks = handle->nSocks;
  comm->nThreads = handle->nThreads;
  comm->dev = dev;
  MUSACHECK(musaGetDevice(&comm->musaDev));
  for (; i<comm->nSocks+1; i++) {
    sock = (i == comm->nSocks) ? &comm->ctrlSock : comm->socks+i;
    MCCLCHECK(mcclSocketInit(sock, &handle->connectAddr, handle->magic, mcclSocketTypeNetSocket, NULL, 1));

    stage->sock = sock;
    stage->state = mcclNetSocketCommStateConnect;
    stage->iteration = i;
    MCCLCHECK(mcclSocketConnect(sock));

socket_connect_check:
    MCCLCHECK(mcclSocketReady(sock, &ready));
    if (! ready) return mcclSuccess;
    stage->state = mcclNetSocketCommStateSend;

socket_send:
    int done = 0;
    MCCLCHECK(mcclSocketProgress(MCCL_SOCKET_SEND, sock, &i, sizeof(uint8_t), &done));
    if (done == 0) return mcclSuccess;
  }
  MCCLCHECK(mcclCalloc(&comm->inlineData, MAX_REQUESTS * (SOCKET_CTRL_SIZE + mcclParamSocketInlineSize())));
  *sendComm = comm;
  return mcclSuccess;
}

mcclResult_t mcclNetSocketAccept(void* listenComm, void** recvComm, mcclNetDeviceHandle_t** /*recvDevComm*/) {
  struct mcclNetSocketListenComm* lComm = (struct mcclNetSocketListenComm*)listenComm;
  struct mcclNetSocketCommStage* stage = &lComm->stage;
  struct mcclNetSocketComm* rComm = stage->comm;
  uint8_t i = stage->iteration;
  struct mcclSocket* sock = stage->sock;
  int ready;

  *recvComm = NULL;
  if (stage->state == mcclNetSocketCommStateAccept) goto socket_accept_check;
  if (stage->state == mcclNetSocketCommStateRecv) goto socket_recv;

  rComm = new mcclNetSocketComm();
  stage->comm = rComm;
  rComm->nSocks = lComm->nSocks;
  rComm->nThreads = lComm->nThreads;
  rComm->dev = lComm->dev;
  MUSACHECK(musaGetDevice(&rComm->musaDev));
  for (; i<rComm->nSocks+1; i++) {
    uint8_t sendSockIdx;

    MCCLCHECK(mcclCalloc(&sock, 1));
    MCCLCHECK(mcclSocketInit(sock));
    stage->sock = sock;
    stage->state = mcclNetSocketCommStateAccept;
    stage->iteration = i;
    MCCLCHECK(mcclSocketAccept(sock, &lComm->sock));

socket_accept_check:
    MCCLCHECK(mcclSocketReady(sock, &ready));
    if (!ready) return mcclSuccess;

    stage->state = mcclNetSocketCommStateRecv;
socket_recv:
    int done = 0;
    MCCLCHECK(mcclSocketProgress(MCCL_SOCKET_RECV, sock, &sendSockIdx, sizeof(uint8_t), &done));
    if (done == 0) return mcclSuccess;

    if (sendSockIdx == rComm->nSocks)
      rComm->ctrlSock = *sock;
    else
      rComm->socks[sendSockIdx] = *sock;
    free(sock);
  }
  MCCLCHECK(mcclCalloc(&rComm->inlineData, MAX_REQUESTS * (SOCKET_CTRL_SIZE + mcclParamSocketInlineSize())));
  *recvComm = rComm;

  /* reset lComm state */
  stage->state = mcclNetSocketCommStateStart;
  stage->iteration = 0;
  stage->sock = NULL;
  stage->comm = NULL;
  return mcclSuccess;
}

mcclResult_t mcclNetSocketGetRequest(struct mcclNetSocketComm* comm, int op, void* data, int size, struct mcclNetSocketRequest** req) {
  for (int i=0; i<MAX_REQUESTS; i++) {
    struct mcclNetSocketRequest* r = comm->requests+i;
    if (r->used == 0) {
      r->op = op;
      r->data = data;
      r->size = size;
      r->ctrlSock = &comm->ctrlSock;
      r->used = 1;
      r->comm = comm;
      r->nSubs = 0;
      r->inlineData = (uint8_t*)comm->inlineData + i * (SOCKET_CTRL_SIZE + mcclParamSocketInlineSize());
      *req = r;
      return mcclSuccess;
    }
  }
  WARN("NET/Socket : unable to allocate requests");
  return mcclInternalError;
}

mcclResult_t mcclNetSocketGetTask(struct mcclNetSocketComm* comm, struct mcclProfilerInfo* pInfo, int op, void* data, int size, struct mcclNetSocketTask** req) {
  int tid = comm->nextSock % comm->nThreads;
  struct mcclNetSocketThreadResources* res = comm->threadResources+tid;
  struct mcclNetSocketTaskQueue* queue = &res->threadTaskQueue;
  // create helper threads and prepare per-thread task queue
  if (queue->tasks == NULL) {
    // each request can be divided up to nSocks tasks, and
    // these tasks are distributed to nThreads threads,
    // we need to make sure each thread queue has enough slots for MAX_REQUESTS
    queue->len = MAX_REQUESTS * DIVUP(comm->nSocks, comm->nThreads);
    MCCLCHECK(mcclCalloc(&queue->tasks, queue->len));
    queue->next = 0;
    res->comm = comm;
#ifdef MCCL_ENABLE_NET_PROFILING
    res->pInfo = pInfo;
#endif
    PTHREADCHECK(pthread_create(comm->helperThread+tid, NULL, persistentSocketThread, res), "pthread_create");
    mcclSetThreadName(comm->helperThread[tid], "MCCL Sock%c%1u%2u%2u", op == MCCL_SOCKET_SEND ? 'S' : 'R', comm->dev, tid, comm->musaDev);
  }
  struct mcclNetSocketTask* r = queue->tasks+queue->next;
  if (r->used == 0) {
    r->op = op;
    r->data = data;
    r->size = size;
    r->sock = comm->socks + comm->nextSock;
    r->offset = 0;
    r->result = mcclSuccess;
    comm->nextSock = (comm->nextSock + 1) % comm->nSocks;
    r->used = 1;
    *req = r;
    std::lock_guard<std::mutex> lock(res->threadMutex);
    queue->next = (queue->next+1)%queue->len;
    res->threadCond.notify_one();
    return mcclSuccess;
  }
  WARN("NET/Socket : unable to allocate subtasks");
  return mcclInternalError;
}

// if the dataSize is smaller than the inline size, return the inline size; if not, return 0 to avoid the extra copy.
static int mcclNetSocketInlineSize(int dataSize) { return (dataSize <= mcclParamSocketInlineSize()) ? dataSize : 0; }

mcclResult_t mcclNetSocketTest(void* request, int* done, int* size) {
  *done = 0;
  struct mcclNetSocketRequest *r = (struct mcclNetSocketRequest*)request;
  if (r == NULL) {
    WARN("NET/Socket : test called with NULL request");
    return mcclInternalError;
  }
  if (r->used == 1) { /* try to send/recv size (+ inline data if any) */
    int msgSize;
    uint8_t* msg = (uint8_t*)r->inlineData;
    if (r->op == MCCL_SOCKET_SEND) {
      // sender side has the right data size, copy size info + inline data to the buffer
      int inlineSize = mcclNetSocketInlineSize(r->size);
      msgSize = inlineSize + SOCKET_CTRL_SIZE;
      memcpy(msg, &r->size, SOCKET_CTRL_SIZE);
      if (inlineSize > 0) memcpy(msg + SOCKET_CTRL_SIZE, r->data, inlineSize);
    } else {
      // receiver side doesn't have the right data size, wait for the sender to send it
      int sizeOffset = 0, senderSize = 0;
      while (sizeOffset < SOCKET_CTRL_SIZE) {
        MCCLCHECK(mcclSocketProgress(r->op, r->ctrlSock, msg, SOCKET_CTRL_SIZE, &sizeOffset));
        if (sizeOffset == 0) return mcclSuccess; /* not ready yet*/
      }
      memcpy(&senderSize, msg, SOCKET_CTRL_SIZE);
      if (senderSize > r->size) {
        char line[SOCKET_NAME_MAXLEN + 1];
        union mcclSocketAddress addr;
        MCCLCHECK(mcclSocketGetAddr(r->ctrlSock, &addr));
        WARN("NET/Socket : peer %s message truncated : receiving %d bytes instead of %d. If you believe your socket network is in a healthy state, "
             "there may be a mismatch in collective sizes or environment settings (e.g. MCCL_PROTO, MCCL_ALGO) between ranks",
             mcclSocketToString(&addr, line), senderSize, r->size);
        return mcclInvalidUsage;
      }
      // copy to the data buffer if we have received some inline data already
      int receivedInline = sizeOffset - SOCKET_CTRL_SIZE;
      if (receivedInline > 0) memcpy(r->data, msg + SOCKET_CTRL_SIZE, receivedInline);
      // from the actual size, extract the remaining inline size to be received and redirect the msg buffer to the user data
      r->size = senderSize;
      msgSize = mcclNetSocketInlineSize(r->size) - receivedInline;
      msg = (uint8_t*)r->data + receivedInline;
    }
    int offset = 0;
    while (offset < msgSize) {
      MCCLCHECK(mcclSocketProgress(r->op, r->ctrlSock, msg, msgSize, &offset));
      if (offset == 0) return mcclSuccess; /* not ready yet*/
    }
    // done exchanging sizes, r->size now contains the actual size
    r->used = 2;
    r->offset = mcclNetSocketInlineSize(r->size);
    int chunkOffset = r->offset, i = 0;
    if (r->comm->nSocks > 0) {
      // each request can be divided up to nSocks tasks, we use the size left to transfer
      int taskSize = std::max((int)mcclParamSocketMinTaskSize(), DIVUP(r->size - r->offset, r->comm->nSocks));
      while (chunkOffset < r->size) {
        int chunkSize = std::min(taskSize, r->size - chunkOffset);
        MCCLCHECK(mcclNetSocketGetTask(r->comm, &r->pInfo, r->op, (char*)(r->data) + chunkOffset, chunkSize, r->tasks + i++));
        chunkOffset += chunkSize;
      }
    }
    r->nSubs = i;
  }
  if (r->used == 2) { // already exchanged size
    if (r->nSubs > 0) {
      int nCompleted = 0;
      for (int i=0; i<r->nSubs; i++) {
        struct mcclNetSocketTask* sub = r->tasks[i];
        if (sub->result != mcclSuccess) return sub->result;
        if (sub->offset == sub->size) nCompleted++;
      }
      if (nCompleted == r->nSubs) {
        if (size) *size = r->size;
        *done = 1;
        r->used = 0;
        for (int i=0; i<r->nSubs; i++) {
          struct mcclNetSocketTask* sub = r->tasks[i];
          sub->used = 0;
        }
      }
    } else { // progress request using main thread
#ifdef MCCL_ENABLE_NET_PROFILING
      if (!r->pInfo.eHandle) {
        mcclProfilerNetSockDescr_v1_t data;
        data.type = mcclProfileSocket;
        data.sock.fd = r->ctrlSock->fd;
        data.sock.op = r->op;
        data.sock.length = r->size;
        mcclProfilerFunction(&r->pInfo.eHandle, mcclProfilerNetEventStart, r->pInfo.pHandle, MCCL_PROFILER_NET_TYPE_SOCK | 1, &data);
      }
#endif
      if (r->offset < r->size) {
        MCCLCHECK(mcclSocketProgress(r->op, r->ctrlSock, r->data, r->size, &r->offset));
      }
      if (r->offset == r->size) {
        if (size) *size = r->size;
        *done = 1;
        r->used = 0;
#ifdef MCCL_ENABLE_NET_PROFILING
        mcclProfilerFunction(&r->pInfo.eHandle, mcclProfilerNetEventStop, NULL, 0, NULL);
        r->pInfo.eHandle = NULL;
#endif
      }
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclNetSocketRegMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  return (type != MCCL_PTR_HOST) ? mcclInternalError : mcclSuccess;
}
mcclResult_t mcclNetSocketDeregMr(void* comm, void* mhandle) { return mcclSuccess; }

mcclResult_t mcclNetSocketIsend(void* sendComm, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request) {
  struct mcclNetSocketComm* comm = (struct mcclNetSocketComm*)sendComm;
  MCCLCHECK(mcclNetSocketGetRequest(comm, MCCL_SOCKET_SEND, data, (int) size, (struct mcclNetSocketRequest**)request));
#ifdef MCCL_ENABLE_NET_PROFILING
  // MCCL core profiler callback
  struct mcclNetSocketRequest* req = *(struct mcclNetSocketRequest **)request;
  req->pInfo.pHandle = phandle;
#endif
  return mcclSuccess;
}

mcclResult_t mcclNetSocketIrecv(void* recvComm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** phandles, void** request) {
  struct mcclNetSocketComm* comm = (struct mcclNetSocketComm*)recvComm;
  if (n != 1) return mcclInternalError;
  MCCLCHECK(mcclNetSocketGetRequest(comm, MCCL_SOCKET_RECV, data[0], (int)sizes[0], (struct mcclNetSocketRequest**)request));
#ifdef MCCL_ENABLE_NET_PROFILING
  // MCCL core profiler callback
  struct mcclNetSocketRequest* req = *(struct mcclNetSocketRequest **)request;
  if (phandles) req->pInfo.pHandle = phandles[0];
#endif
  return mcclSuccess;
}

mcclResult_t mcclNetSocketIflush(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request) {
  // We don't support MUSA pointers, so we don't need a flush operation
  return mcclInternalError;
}

mcclResult_t mcclNetSocketCloseListen(void* opaqueComm) {
  struct mcclNetSocketListenComm* comm = (struct mcclNetSocketListenComm*)opaqueComm;
  if (comm) {
    int ready;
    MCCLCHECK(mcclSocketReady(&comm->sock, &ready));
    if (ready) MCCLCHECK(mcclSocketClose(&comm->sock));
    free(comm);
  }
  return mcclSuccess;
}

mcclResult_t mcclNetSocketClose(void* opaqueComm) {
  struct mcclNetSocketComm* comm = (struct mcclNetSocketComm*)opaqueComm;
  if (comm) {
    for (int i=0; i<comm->nThreads; i++) {
      struct mcclNetSocketThreadResources* res = comm->threadResources+i;
      if (comm->helperThread[i]) {
        {
          std::lock_guard<std::mutex> lock(res->threadMutex);
          res->stop = 1;
          res->threadCond.notify_one();
        }
        PTHREADCHECK(pthread_join(comm->helperThread[i], NULL), "pthread_join");
      }
      free(res->threadTaskQueue.tasks);
    }
    int ready;
    MCCLCHECK(mcclSocketReady(&comm->ctrlSock, &ready));
    if (ready) MCCLCHECK(mcclSocketClose(&comm->ctrlSock));
    for (int i=0; i<comm->nSocks; i++) {
      MCCLCHECK(mcclSocketReady(&comm->socks[i], &ready));
      if (ready) MCCLCHECK(mcclSocketClose(&comm->socks[i]));
    }
    if(comm->inlineData) free(comm->inlineData);
    delete comm;
  }
  return mcclSuccess;
}

mcclResult_t mcclNetSocketFinalize(void* ctx) {
  netRefCount--;
  return mcclSuccess;
}

mcclNet_t mcclNetSocket = {
  "Socket",
  mcclNetSocketInit,
  mcclNetSocketDevices,
  mcclNetSocketGetProperties,
  mcclNetSocketListen,
  mcclNetSocketConnect,
  mcclNetSocketAccept,
  mcclNetSocketRegMr,
  NULL, // No DMA-BUF support
  mcclNetSocketDeregMr,
  mcclNetSocketIsend,
  mcclNetSocketIrecv,
  mcclNetSocketIflush,
  mcclNetSocketTest,
  mcclNetSocketClose,
  mcclNetSocketClose,
  mcclNetSocketCloseListen,
  NULL /* getDeviceMr */,
  NULL /* irecvConsumed */,
  NULL /* mergeDevices */,
  mcclNetSocketFinalize,
  NULL /* setNetAttr */,
};
