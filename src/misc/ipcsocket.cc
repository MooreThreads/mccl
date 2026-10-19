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

#include "ipcsocket.h"
#include "utils.h"
#include <stdlib.h>
#include <string.h>
#include <errno.h>

// Enable Linux abstract socket naming
#define USE_ABSTRACT_SOCKET

#define MCCL_IPC_SOCKNAME_STR "/tmp/mccl-socket-%d-%lx"

/*
 * Create a Unix Domain Socket
 */
mcclResult_t mcclIpcSocketInit(mcclIpcSocket *handle, int rank, uint64_t hash, volatile uint32_t* abortFlag) {
  int fd = -1;
  struct sockaddr_un cliaddr;
  char temp[MCCL_IPC_SOCKNAME_LEN] = "";

  if (handle == NULL) {
    return mcclInternalError;
  }

  handle->fd = -1;
  handle->socketName[0] = '\0';
  if ((fd = socket(AF_UNIX, SOCK_DGRAM, 0)) < 0) {
    int socketErrno = errno;
    MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                     "socket create failed domain=socket rank=%d hash=%lx fd=%d errno=%d error=%s",
                     rank, hash, fd, socketErrno, strerror(socketErrno));
    return mcclSystemError;
  }

  bzero(&cliaddr, sizeof(cliaddr));
  cliaddr.sun_family = AF_UNIX;

  // Create unique name for the socket.
  int len = snprintf(temp, MCCL_IPC_SOCKNAME_LEN, MCCL_IPC_SOCKNAME_STR, rank, hash);
  if (len > (sizeof(cliaddr.sun_path) - 1)) {
    WARN("UDS: Cannot bind provided name to socket. Name too large");
    close(fd);
    return mcclInternalError;
  }
#ifndef USE_ABSTRACT_SOCKET
  unlink(temp);
#endif

  TRACE(MCCL_INIT, "UDS: Creating socket %s", temp);

  strncpy(cliaddr.sun_path, temp, len);
#ifdef USE_ABSTRACT_SOCKET
  cliaddr.sun_path[0] = '\0'; // Linux abstract socket trick
#endif
  if (bind(fd, (struct sockaddr *)&cliaddr, sizeof(cliaddr)) < 0) {
    int bindErrno = errno;
    MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                     "socket bind failed domain=socket rank=%d hash=%lx path=%s fd=%d errno=%d error=%s",
                     rank, hash, temp, fd, bindErrno, strerror(bindErrno));
    close(fd);
    return mcclSystemError;
  }

  handle->fd = fd;
  strcpy(handle->socketName, temp);

  handle->abortFlag = abortFlag;
  // Mark socket as non-blocking
  if (handle->abortFlag) {
    int flags;
    SYSCHECK(flags = fcntl(fd, F_GETFL), "fcntl");
    SYSCHECK(fcntl(fd, F_SETFL, flags | O_NONBLOCK), "fcntl");
  }

  return mcclSuccess;
}

mcclResult_t mcclIpcSocketGetFd(struct mcclIpcSocket* handle, int* fd) {
  if (handle == NULL) {
    WARN("mcclSocketGetFd: pass NULL socket");
    return mcclInvalidArgument;
  }
  if (fd) *fd = handle->fd;
  return mcclSuccess;
}

mcclResult_t mcclIpcSocketClose(mcclIpcSocket *handle) {
  if (handle == NULL) {
    return mcclInternalError;
  }
  if (handle->fd <= 0) {
    return mcclSuccess;
  }
#ifndef USE_ABSTRACT_SOCKET
  if (handle->socketName[0] != '\0') {
    unlink(handle->socketName);
  }
#endif
  close(handle->fd);

  return mcclSuccess;
}

mcclResult_t mcclIpcSocketRecvMsg(mcclIpcSocket *handle, void *hdr, int hdrLen, int *recvFd) {
  struct msghdr msg = {0, 0, 0, 0, 0, 0, 0};
  struct iovec iov[1];

  // Union to guarantee alignment requirements for control array
  union {
    struct cmsghdr cm;
    char control[CMSG_SPACE(sizeof(int))];
  } control_un;

  struct cmsghdr *cmptr;
  char dummy_buffer[1];
  int ret;

  msg.msg_control = control_un.control;
  msg.msg_controllen = sizeof(control_un.control);

  if (hdr == NULL) {
    iov[0].iov_base = (void *)dummy_buffer;
    iov[0].iov_len = sizeof(dummy_buffer);
  } else {
    iov[0].iov_base = hdr;
    iov[0].iov_len = hdrLen;
  }

  msg.msg_iov = iov;
  msg.msg_iovlen = 1;

  while ((ret = recvmsg(handle->fd, &msg, 0)) <= 0) {
    if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
      int recvErrno = errno;
      MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                       "socket recv failed domain=socket socket=%s fd=%d hdrLen=%d recvResult=%d errno=%d error=%s",
                       handle->socketName, handle->fd, hdrLen, ret, recvErrno, strerror(recvErrno));
      return mcclSystemError;
    }
    if (handle->abortFlag && __atomic_load_n(handle->abortFlag, __ATOMIC_ACQUIRE)) return mcclInternalError;
  }

  if (recvFd != NULL) {
    if (((cmptr = CMSG_FIRSTHDR(&msg)) != NULL) && (cmptr->cmsg_len == CMSG_LEN(sizeof(int)))) {
      if ((cmptr->cmsg_level != SOL_SOCKET) || (cmptr->cmsg_type != SCM_RIGHTS)) {
        MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                         "socket control header invalid domain=socket socket=%s fd=%d cmsg_level=%d expected_level=%d cmsg_type=%d expected_type=%d cmsg_len=%zu expected_len=%zu",
                         handle->socketName, handle->fd, cmptr->cmsg_level, SOL_SOCKET,
                         cmptr->cmsg_type, SCM_RIGHTS, cmptr->cmsg_len, CMSG_LEN(sizeof(int)));
        return mcclSystemError;
      }

      memmove(recvFd, CMSG_DATA(cmptr), sizeof(*recvFd));
    } else {
      MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                       "socket control message missing domain=socket socket=%s fd=%d hdrLen=%d hasCmsg=%d actualLen=%zu expectedLen=%zu",
                       handle->socketName, handle->fd, hdrLen, cmptr != NULL,
                       cmptr != NULL ? cmptr->cmsg_len : 0, CMSG_LEN(sizeof(int)));
      return mcclSystemError;
    }
    TRACE(MCCL_INIT|MCCL_P2P, "UDS: Got recvFd %d from socket %s", *recvFd, handle->socketName);
  }

  return mcclSuccess;
}

mcclResult_t mcclIpcSocketRecvFd(mcclIpcSocket *handle, int *recvFd) {
  return mcclIpcSocketRecvMsg(handle, NULL, 0, recvFd);
}

mcclResult_t mcclIpcSocketSendMsg(mcclIpcSocket *handle, void *hdr, int hdrLen, const int sendFd, int rank, uint64_t hash) {
  struct msghdr msg = {0, 0, 0, 0, 0, 0, 0};
  struct iovec iov[1];
  char temp[MCCL_IPC_SOCKNAME_LEN];

  union {
    struct cmsghdr cm;
    char control[CMSG_SPACE(sizeof(int))];
  } control_un;

  struct cmsghdr *cmptr;
  char dummy_buffer[1] = {'\0'};
  struct sockaddr_un cliaddr;

  // Construct client address to send this shareable handle to
  bzero(&cliaddr, sizeof(cliaddr));
  cliaddr.sun_family = AF_UNIX;

  int len = snprintf(temp, MCCL_IPC_SOCKNAME_LEN, MCCL_IPC_SOCKNAME_STR, rank, hash);
  if (len > (sizeof(cliaddr.sun_path) - 1)) {
    WARN("UDS: Cannot connect to provided name for socket. Name too large");
    return mcclInternalError;
  }
  (void) strncpy(cliaddr.sun_path, temp, len);

#ifdef USE_ABSTRACT_SOCKET
  cliaddr.sun_path[0] = '\0'; // Linux abstract socket trick
#endif

  TRACE(MCCL_INIT, "UDS: Sending hdr %p len %d fd %d to UDS socket %s", hdr, hdrLen, sendFd, temp);

  if (sendFd != -1) {
    memset(&control_un, '\0', sizeof(control_un));
    msg.msg_control = control_un.control;
    msg.msg_controllen = sizeof(control_un.control);

    cmptr = CMSG_FIRSTHDR(&msg);
    cmptr->cmsg_len = CMSG_LEN(sizeof(int));
    cmptr->cmsg_level = SOL_SOCKET;
    cmptr->cmsg_type = SCM_RIGHTS;
    memmove(CMSG_DATA(cmptr), &sendFd, sizeof(sendFd));
  }

  msg.msg_name = (void *)&cliaddr;
  msg.msg_namelen = sizeof(struct sockaddr_un);

  if (hdr == NULL) {
    iov[0].iov_base = (void *)dummy_buffer;
    iov[0].iov_len = sizeof(dummy_buffer);
  } else {
    iov[0].iov_base = hdr;
    iov[0].iov_len = hdrLen;
  }
  msg.msg_iov = iov;
  msg.msg_iovlen = 1;
  msg.msg_flags = 0;

  ssize_t sendResult;
  while ((sendResult = sendmsg(handle->fd, &msg, 0)) < 0) {
    if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
      int sendErrno = errno;
      MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                       "socket send failed domain=socket rank=%d hash=%lx path=%s fd=%d sendFd=%d hdrLen=%d sendResult=%zd errno=%d error=%s",
                       rank, hash, temp, handle->fd, sendFd, hdrLen, sendResult,
                       sendErrno, strerror(sendErrno));
      return mcclSystemError;
    }
    if (handle->abortFlag && __atomic_load_n(handle->abortFlag, __ATOMIC_ACQUIRE)) return mcclInternalError;
  }

  return mcclSuccess;
}

mcclResult_t mcclIpcSocketSendFd(mcclIpcSocket *handle, const int sendFd, int rank, uint64_t hash) {
  return mcclIpcSocketSendMsg(handle, NULL, 0, sendFd, rank, hash);
}
