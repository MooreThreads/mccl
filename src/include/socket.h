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

#ifndef MCCL_SOCKET_H_
#define MCCL_SOCKET_H_

#include "mccl.h"
#include <sys/socket.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <netdb.h>
#include <fcntl.h>
#include <poll.h>

#define MAX_IFS 16
#define MAX_IF_NAME_SIZE 16
#define SOCKET_NAME_MAXLEN (NI_MAXHOST+NI_MAXSERV)
#define MCCL_SOCKET_MAGIC 0x564ab9f2fc4b9d6cULL

/* Common socket address storage structure for IPv4/IPv6 */
union mcclSocketAddress {
  struct sockaddr sa;
  struct sockaddr_in sin;
  struct sockaddr_in6 sin6;
};

enum mcclSocketState {
  mcclSocketStateNone = 0,
  mcclSocketStateInitialized = 1,
  mcclSocketStateAccepting = 2,
  mcclSocketStateAccepted = 3,
  mcclSocketStateConnecting = 4,
  mcclSocketStateConnectPolling = 5,
  mcclSocketStateConnected = 6,
  mcclSocketStateReady = 7,
  mcclSocketStateTerminating = 8,
  mcclSocketStateClosed = 9,
  mcclSocketStateError = 10,
  mcclSocketStateNum = 11
};

enum mcclSocketType {
  mcclSocketTypeUnknown = 0,
  mcclSocketTypeBootstrap = 1,
  mcclSocketTypeProxy = 2,
  mcclSocketTypeNetSocket = 3,
  mcclSocketTypeNetIb = 4,
  mcclSocketTypeRasNetwork = 5
};

struct mcclSocket {
  int fd;
  int acceptFd;
  int errorRetries;
  union mcclSocketAddress addr;
  volatile uint32_t* abortFlag;
  int asyncFlag;
  enum mcclSocketState state;
  int salen;
  uint64_t magic;
  enum mcclSocketType type;
  int customRetry;
  int finalizeCounter; // Used to keep track of initial handshake for async sockets.
  char finalizeBuffer[sizeof(uint64_t)]; // Used to keep track of initial handshake for async sockets.
};
struct mcclSocketOp {
  int op;                    // MCCL_SOCKET_SEND or MCCL_SOCKET_RECV
  struct mcclSocket* sock;   // Socket to operate on
  void* ptr;                 // Data pointer
  int size;                  // Size of data
  int offset;                // Current progress offset
};
const char *mcclSocketToString(const union mcclSocketAddress *addr, char *buf, const int numericHostForm = 1);
mcclResult_t mcclSocketGetAddrFromString(union mcclSocketAddress* ua, const char* ip_port_pair);
mcclResult_t mcclFindInterfaceMatchSubnet(char* ifName, union mcclSocketAddress* localAddr,
                                          union mcclSocketAddress* remoteAddr, int ifNameMaxSize, int* found);
mcclResult_t mcclFindInterfaces(char* ifNames, union mcclSocketAddress *ifAddrs, int ifNameMaxSize, int maxIfs,
                                int* nIfs);

// Initialize a socket
mcclResult_t mcclSocketInit(struct mcclSocket* sock, const union mcclSocketAddress* addr = NULL, uint64_t magic = MCCL_SOCKET_MAGIC, enum mcclSocketType type = mcclSocketTypeUnknown, volatile uint32_t* abortFlag = NULL, int asyncFlag = 0, int customRetry = 0);
// Create a listening socket. sock->addr can be pre-filled with IP & port info. sock->fd is set after a successful call
mcclResult_t mcclSocketListen(struct mcclSocket* sock);
mcclResult_t mcclSocketGetAddr(struct mcclSocket* sock, union mcclSocketAddress* addr);
// Connect to sock->addr. sock->fd is set after a successful call.
mcclResult_t mcclSocketConnect(struct mcclSocket* sock);
// Return socket connection state.
mcclResult_t mcclSocketReady(struct mcclSocket* sock, int *running);
// Accept an incoming connection from listenSock->fd and keep the file descriptor in sock->fd, with the remote side IP/port in sock->addr.
mcclResult_t mcclSocketAccept(struct mcclSocket* sock, struct mcclSocket* ulistenSock);
mcclResult_t mcclSocketGetFd(struct mcclSocket* sock, int* fd);
mcclResult_t mcclSocketSetFd(int fd, struct mcclSocket* sock);

#define MCCL_SOCKET_SEND 0
#define MCCL_SOCKET_RECV 1

mcclResult_t mcclSocketProgress(int op, struct mcclSocket* sock, void* ptr, int size, int* offset, int* closed = NULL);
mcclResult_t mcclSocketWait(int op, struct mcclSocket* sock, void* ptr, int size, int* offset);
mcclResult_t mcclSocketSend(struct mcclSocket* sock, void* ptr, int size);
mcclResult_t mcclSocketRecv(struct mcclSocket* sock, void* ptr, int size);
mcclResult_t mcclSocketSendRecv(struct mcclSocket* sendSock, void* sendPtr, int sendSize, struct mcclSocket* recvSock, void* recvPtr, int recvSize);
mcclResult_t mcclSocketMultiOp(struct mcclSocketOp* ops, int numOps);
mcclResult_t mcclSocketTryRecv(struct mcclSocket* sock, void* ptr, int size, int* closed, bool blocking);
mcclResult_t mcclSocketShutdown(struct mcclSocket* sock, int how);
mcclResult_t mcclSocketClose(struct mcclSocket* sock, bool wait = false);
#endif
