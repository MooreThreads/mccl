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

#include "socket.h"
#include "utils.h"
#include <stdlib.h>

#include <unistd.h>
#include <ifaddrs.h>
#include <net/if.h>
#include "param.h"
#include <time.h>

MCCL_PARAM(RetryCnt, "SOCKET_RETRY_CNT", 34);
MCCL_PARAM(RetryTimeOut, "SOCKET_RETRY_SLEEP_MSEC", 100);
static void msleep(unsigned int time_msec) {
  const long c_1e6 = 1e6;
  struct timespec tv = (struct timespec){
      .tv_sec = time_msec / 1000,
      .tv_nsec = (time_msec % 1000) * c_1e6,
  };
  nanosleep(&tv, NULL);
}

static mcclResult_t socketProgressOpt(int op, struct mcclSocket* sock, void* ptr, int size, int* offset, int block, int* closed) {
  int bytes = 0;
  *closed = 0;
  char* data = (char*)ptr;
  char line[SOCKET_NAME_MAXLEN+1];
  do {
    if (op == MCCL_SOCKET_RECV) bytes = recv(sock->fd, data+(*offset), size-(*offset), block ? 0 : MSG_DONTWAIT);
    if (op == MCCL_SOCKET_SEND) bytes = send(sock->fd, data+(*offset), size-(*offset), block ? MSG_NOSIGNAL : MSG_DONTWAIT | MSG_NOSIGNAL);
    if (op == MCCL_SOCKET_RECV && bytes == 0) {
      *closed = 1;
      return mcclSuccess;
    }
    if (bytes == -1) {
      if ((op == MCCL_SOCKET_SEND && errno == EPIPE) || (op == MCCL_SOCKET_RECV && errno == ECONNRESET)) {
        *closed = 1;
        return mcclSuccess;
      }
      if (errno != EINTR && errno != EWOULDBLOCK && errno != EAGAIN) {
        WARN("socketProgressOpt: Call to %s %s failed : %s", (op == MCCL_SOCKET_RECV ? "recv from" : "send to"),
             mcclSocketToString(&sock->addr, line), strerror(errno));
        return mcclRemoteError;
      } else {
        bytes = 0;
      }
    }
    (*offset) += bytes;
    if (sock->abortFlag && __atomic_load_n(sock->abortFlag, __ATOMIC_ACQUIRE)) {
      INFO(MCCL_NET, "socketProgressOpt: abort called");
      return mcclInternalError;
    }
  } while (sock->asyncFlag == 0 && bytes > 0 && (*offset) < size);
  return mcclSuccess;
}

static mcclResult_t socketProgress(int op, struct mcclSocket* sock, void* ptr, int size, int* offset, int* pclosed = NULL) {
  int closed;
  MCCLCHECK(socketProgressOpt(op, sock, ptr, size, offset, 0 /*block*/, &closed));
  if (closed) {
    if (pclosed) {
      *pclosed = closed;
      return mcclSuccess;
    } else {
      char line[SOCKET_NAME_MAXLEN+1];
      WARN("socketProgress: Connection closed by remote peer %s",
           mcclSocketToString(&sock->addr, line, /*numericHostForm*/0));
      return mcclRemoteError;
    }
  }
  return mcclSuccess;
}

static mcclResult_t socketWait(int op, struct mcclSocket* sock, void* ptr, int size, int* offset) {
  while (*offset < size)
    MCCLCHECK(socketProgress(op, sock, ptr, size, offset));
  return mcclSuccess;
}

/* Format a string representation of a (union mcclSocketAddress *) socket address using getnameinfo()
 *
 * Output: "IPv4/IPv6 address<port>"
 */
const char *mcclSocketToString(const union mcclSocketAddress *addr, char *buf, const int numericHostForm /*= 1*/) {
  const struct sockaddr *saddr;
  char host[NI_MAXHOST], service[NI_MAXSERV];
  int flag = NI_NUMERICSERV | (numericHostForm ? NI_NUMERICHOST : 0);
  if (buf == NULL || addr == NULL) goto fail;
  saddr = &addr->sa;
  if (saddr->sa_family != AF_INET && saddr->sa_family != AF_INET6) goto fail;
  /* NI_NUMERICHOST: If set, then the numeric form of the hostname is returned.
   * (When not set, this will still happen in case the node's name cannot be determined.)
   */
  if (getnameinfo(saddr, sizeof(union mcclSocketAddress), host, NI_MAXHOST, service, NI_MAXSERV, flag)) goto fail;
  sprintf(buf, "%s<%s>", host, service);
  return buf;
fail:
  if (buf)
    buf[0] = '\0';
  return buf;
}

static uint16_t socketToPort(union mcclSocketAddress *addr) {
  struct sockaddr *saddr = &addr->sa;
  return ntohs(saddr->sa_family == AF_INET ? addr->sin.sin_port : addr->sin6.sin6_port);
}

/* Allow the user to force the IPv4/IPv6 interface selection */
static int envSocketFamily(void) {
  int family = -1; // Family selection is not forced, will use first one found
  const char* env = mcclGetEnv("MCCL_SOCKET_FAMILY");
  if (env == NULL)
    return family;

  INFO(MCCL_ENV, "MCCL_SOCKET_FAMILY set by environment to %s", env);

  if (strcmp(env, "AF_INET") == 0)
    family = AF_INET;  // IPv4
  else if (strcmp(env, "AF_INET6") == 0)
    family = AF_INET6; // IPv6
  return family;
}

static mcclResult_t findInterfaces(const char* prefixList, char* names, union mcclSocketAddress *addrs, int sock_family,
                                   int maxIfNameSize, int maxIfs, int* found) {
#ifdef ENABLE_TRACE
  char line[SOCKET_NAME_MAXLEN+1];
#endif
  struct netIf userIfs[MAX_IFS];
  bool searchNot = prefixList && prefixList[0] == '^';
  if (searchNot) prefixList++;
  bool searchExact = prefixList && prefixList[0] == '=';
  if (searchExact) prefixList++;
  int nUserIfs = parseStringList(prefixList, userIfs, MAX_IFS);

  *found = 0;
  struct ifaddrs *interfaces, *interface;
  SYSCHECK(getifaddrs(&interfaces), "getifaddrs");
  for (interface = interfaces; interface && *found < maxIfs; interface = interface->ifa_next) {
    if (interface->ifa_addr == NULL) continue;

    /* We only support IPv4 & IPv6 */
    int family = interface->ifa_addr->sa_family;
    if (family != AF_INET && family != AF_INET6)
      continue;

    /* Only consider running interfaces, i.e. UP and physically attached. */
    if (!(interface->ifa_flags & IFF_RUNNING)) continue;

    TRACE(MCCL_INIT|MCCL_NET,"Found interface %s:%s", interface->ifa_name, mcclSocketToString((union mcclSocketAddress *) interface->ifa_addr, line));

    /* Allow the caller to force the socket family type */
    if (sock_family != -1 && family != sock_family)
      continue;

    /* We also need to skip IPv6 loopback interfaces */
    if (family == AF_INET6) {
      struct sockaddr_in6* sa = (struct sockaddr_in6*)(interface->ifa_addr);
      if (IN6_IS_ADDR_LOOPBACK(&sa->sin6_addr)) continue;
    }

    // check against user specified interfaces
    if (!(matchIfList(interface->ifa_name, -1, userIfs, nUserIfs, searchExact) ^ searchNot)) {
      continue;
    }

    // Check that this interface has not already been saved
    // getifaddrs() normal order appears to be; IPv4, IPv6 Global, IPv6 Link
    bool duplicate = false;
    for (int i = 0; i < *found; i++) {
      if (strcmp(interface->ifa_name, names+i*maxIfNameSize) == 0) { duplicate = true; break; }
    }

    if (!duplicate) {
      // Store the interface name
      strncpy(names + (*found)*maxIfNameSize, interface->ifa_name, maxIfNameSize);
      // Store the IP address
      int salen = (family == AF_INET) ? sizeof(struct sockaddr_in) : sizeof(struct sockaddr_in6);
      memset(addrs + *found, '\0', sizeof(*addrs));
      memcpy(addrs + *found, interface->ifa_addr, salen);
      (*found)++;
    }
  }

  freeifaddrs(interfaces);
  return mcclSuccess;
}

static bool matchSubnet(struct ifaddrs local_if, union mcclSocketAddress* remote) {
  /* Check family first */
  int family = local_if.ifa_addr->sa_family;
  if (family != remote->sa.sa_family) {
    return false;
  }

  if (family == AF_INET) {
    struct sockaddr_in* local_addr = (struct sockaddr_in*)(local_if.ifa_addr);
    struct sockaddr_in* mask = (struct sockaddr_in*)(local_if.ifa_netmask);
    struct sockaddr_in& remote_addr = remote->sin;
    struct in_addr local_subnet, remote_subnet;
    local_subnet.s_addr = local_addr->sin_addr.s_addr & mask->sin_addr.s_addr;
    remote_subnet.s_addr = remote_addr.sin_addr.s_addr & mask->sin_addr.s_addr;
    return (local_subnet.s_addr ^ remote_subnet.s_addr) ? false : true;
  } else if (family == AF_INET6) {
    struct sockaddr_in6* local_addr = (struct sockaddr_in6*)(local_if.ifa_addr);
    struct sockaddr_in6* mask = (struct sockaddr_in6*)(local_if.ifa_netmask);
    struct sockaddr_in6& remote_addr = remote->sin6;
    struct in6_addr& local_in6 = local_addr->sin6_addr;
    struct in6_addr& mask_in6 = mask->sin6_addr;
    struct in6_addr& remote_in6 = remote_addr.sin6_addr;
    bool same = true;
    int len = 16;  //IPv6 address is 16 unsigned char
    for (int c = 0; c < len; c++) {  //Network byte order is big-endian
      char c1 = local_in6.s6_addr[c] & mask_in6.s6_addr[c];
      char c2 = remote_in6.s6_addr[c] & mask_in6.s6_addr[c];
      if (c1 ^ c2) {
        same = false;
        break;
      }
    }
    // At last, we need to compare scope id
    // Two Link-type addresses can have the same subnet address even though they are not in the same scope
    // For Global type, this field is 0, so a comparison wouldn't matter
    same &= (local_addr->sin6_scope_id == remote_addr.sin6_scope_id);
    return same;
  } else {
    INFO(MCCL_NET, "Net : Unsupported address family type");
    return false;
  }
}

mcclResult_t mcclFindInterfaceMatchSubnet(char* ifName, union mcclSocketAddress* localAddr,
                                          union mcclSocketAddress* remoteAddr, int ifNameMaxSize, int* found) {
#ifdef ENABLE_TRACE
  char line[SOCKET_NAME_MAXLEN+1];
  char line_a[SOCKET_NAME_MAXLEN+1];
#endif
  *found = 0;
  struct ifaddrs *interfaces, *interface;
  SYSCHECK(getifaddrs(&interfaces), "getifaddrs");
  for (interface = interfaces; interface && !*found; interface = interface->ifa_next) {
    if (interface->ifa_addr == NULL) continue;

    /* We only support IPv4 & IPv6 */
    int family = interface->ifa_addr->sa_family;
    if (family != AF_INET && family != AF_INET6)
      continue;

    // check against user specified interfaces
    if (!matchSubnet(*interface, remoteAddr)) {
      continue;
    }

    // Store the local IP address
    int salen = (family == AF_INET) ? sizeof(struct sockaddr_in) : sizeof(struct sockaddr_in6);
    memcpy(localAddr, interface->ifa_addr, salen);

    // Store the interface name
    strncpy(ifName, interface->ifa_name, ifNameMaxSize);

    TRACE(MCCL_INIT|MCCL_NET,"NET : Found interface %s:%s in the same subnet as remote address %s",
          interface->ifa_name, mcclSocketToString(localAddr, line), mcclSocketToString(remoteAddr, line_a));
    *found = 1;
  }

  freeifaddrs(interfaces);
  return mcclSuccess;
}

mcclResult_t mcclSocketGetAddrFromString(union mcclSocketAddress* ua, const char* ip_port_pair) {
  if (!(ip_port_pair && strlen(ip_port_pair) > 1)) {
    WARN("Net : string is null");
    return mcclInvalidArgument;
  }

  bool ipv6 = ip_port_pair[0] == '[';
  /* Construct the sockaddress structure */
  if (!ipv6) {
    struct netIf ni;
    // parse <ip_or_hostname>:<port> string, expect one pair
    if (parseStringList(ip_port_pair, &ni, 1) != 1) {
      WARN("Net : No valid <IPv4_or_hostname>:<port> pair found");
      return mcclInvalidArgument;
    }

    struct addrinfo hints, *p;
    int rv;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    if ( (rv = getaddrinfo(ni.prefix, NULL, &hints, &p)) != 0) {
      WARN("Net : error encountered when getting address info : %s", gai_strerror(rv));
      return mcclInvalidArgument;
    }

    // use the first
    if (p->ai_family == AF_INET) {
      struct sockaddr_in& sin = ua->sin;
      memcpy(&sin, p->ai_addr, sizeof(struct sockaddr_in));
      sin.sin_family = AF_INET;                        // IPv4
      //inet_pton(AF_INET, ni.prefix, &(sin.sin_addr));  // IP address
      sin.sin_port = htons(ni.port);                   // port
    } else if (p->ai_family == AF_INET6) {
      struct sockaddr_in6& sin6 = ua->sin6;
      memcpy(&sin6, p->ai_addr, sizeof(struct sockaddr_in6));
      sin6.sin6_family = AF_INET6;                     // IPv6
      sin6.sin6_port = htons(ni.port);                 // port
      sin6.sin6_flowinfo = 0;                          // needed by IPv6, but possibly obsolete
      sin6.sin6_scope_id = 0;                          // should be global scope, set to 0
    } else {
      WARN("Net : unsupported IP family");
      freeaddrinfo(p);
      return mcclInvalidArgument;
    }

    freeaddrinfo(p); // all done with this structure

  } else {
    int i, j = -1, len = strlen(ip_port_pair);
    for (i = 1; i < len; i++) {
      if (ip_port_pair[i] == '%') j = i;
      if (ip_port_pair[i] == ']') break;
    }
    if (i == len) {
      WARN("Net : No valid [IPv6]:port pair found");
      return mcclInvalidArgument;
    }
    bool global_scope = (j == -1 ? true : false);     // If no % found, global scope; otherwise, link scope

    char ip_str[NI_MAXHOST], port_str[NI_MAXSERV], if_name[IFNAMSIZ];
    memset(ip_str, '\0', sizeof(ip_str));
    memset(port_str, '\0', sizeof(port_str));
    memset(if_name, '\0', sizeof(if_name));
    strncpy(ip_str, ip_port_pair+1, global_scope ? i-1 : j-1);
    strncpy(port_str, ip_port_pair+i+2, len-i-1);
    int port = atoi(port_str);
    if (!global_scope) strncpy(if_name, ip_port_pair+j+1, i-j-1); // If not global scope, we need the intf name

    struct sockaddr_in6& sin6 = ua->sin6;
    sin6.sin6_family = AF_INET6;                       // IPv6
    inet_pton(AF_INET6, ip_str, &(sin6.sin6_addr));    // IP address
    sin6.sin6_port = htons(port);                      // port
    sin6.sin6_flowinfo = 0;                            // needed by IPv6, but possibly obsolete
    sin6.sin6_scope_id = global_scope ? 0 : if_nametoindex(if_name);  // 0 if global scope; intf index if link scope
  }
  return mcclSuccess;
}

mcclResult_t mcclFindInterfaces(char* ifNames, union mcclSocketAddress *ifAddrs, int ifNameMaxSize, int maxIfs,
                                int* nIfs) {
  static int shownIfName = 0;
  // Allow user to force the INET socket family selection
  int sock_family = envSocketFamily();
  // User specified interface
  const char* env = mcclGetEnv("MCCL_SOCKET_IFNAME");
  *nIfs = 0;
  if (env && strlen(env) > 1) {
    INFO(MCCL_ENV, "MCCL_SOCKET_IFNAME set by environment to %s", env);
    // Specified by user : find or fail
    if (shownIfName++ == 0) INFO(MCCL_NET, "MCCL_SOCKET_IFNAME set to %s", env);
    MCCLCHECK(findInterfaces(env, ifNames, ifAddrs, sock_family, ifNameMaxSize, maxIfs, nIfs));
  } else {
    // Try to automatically pick the right one
    // Start with IB
    MCCLCHECK(findInterfaces("ib", ifNames, ifAddrs, sock_family, ifNameMaxSize, maxIfs, nIfs));
    // else see if we can get some hint from COMM ID
    if (*nIfs == 0) {
      const char* commId = mcclGetEnv("MCCL_COMM_ID");
      if (commId && strlen(commId) > 1) {
        INFO(MCCL_ENV, "MCCL_COMM_ID set by environment to %s", commId);
        // Try to find interface that is in the same subnet as the IP in comm id
        union mcclSocketAddress idAddr;
        MCCLCHECK(mcclSocketGetAddrFromString(&idAddr, commId));
        MCCLCHECK(mcclFindInterfaceMatchSubnet(ifNames, ifAddrs, &idAddr, ifNameMaxSize, nIfs));
      }
    }
    // Then look for anything else (but not docker,lo, or virtual)
    if (*nIfs == 0) MCCLCHECK(findInterfaces("^docker,lo,virbr", ifNames, ifAddrs, sock_family, ifNameMaxSize, maxIfs, nIfs));
    // Finally look for docker, then lo.
    if (*nIfs == 0) MCCLCHECK(findInterfaces("docker", ifNames, ifAddrs, sock_family, ifNameMaxSize, maxIfs, nIfs));
    if (*nIfs == 0) MCCLCHECK(findInterfaces("lo", ifNames, ifAddrs, sock_family, ifNameMaxSize, maxIfs, nIfs));
    if (*nIfs == 0) MCCLCHECK(findInterfaces("virbr", ifNames, ifAddrs, sock_family, ifNameMaxSize, maxIfs, nIfs));
  }
  return mcclSuccess;
}

mcclResult_t mcclSocketListen(struct mcclSocket* sock) {
  if (sock == NULL) {
    WARN("mcclSocketListen: pass NULL socket");
    return mcclInvalidArgument;
  }
  if (sock->fd == -1) {
    WARN("mcclSocketListen: file descriptor is -1");
    return mcclInvalidArgument;
  }

  if (socketToPort(&sock->addr)) {
    // Port is forced by env. Make sure we get the port.
    int opt = 1;
    SYSCHECK(setsockopt(sock->fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)), "setsockopt");
#if defined(SO_REUSEPORT)
    SYSCHECK(setsockopt(sock->fd, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt)), "setsockopt");
#endif
  }

  // addr port should be 0 (Any port)
  SYSCHECK(bind(sock->fd, &sock->addr.sa, sock->salen), "bind");

  /* Get the assigned Port */
  socklen_t size = sock->salen;
  SYSCHECK(getsockname(sock->fd, &sock->addr.sa, &size), "getsockname");

#ifdef ENABLE_TRACE
  char line[SOCKET_NAME_MAXLEN+1];
  TRACE(MCCL_INIT|MCCL_NET,"Listening on socket %s", mcclSocketToString(&sock->addr, line));
#endif

  /* Put the socket in listen mode
   * NB: The backlog will be silently truncated to the value in /proc/sys/net/core/somaxconn
   */
  SYSCHECK(listen(sock->fd, 16384), "listen");
  sock->state = mcclSocketStateReady;
  return mcclSuccess;
}

mcclResult_t mcclSocketGetAddr(struct mcclSocket* sock, union mcclSocketAddress* addr) {
  if (sock == NULL) {
    WARN("mcclSocketGetAddr: pass NULL socket");
    return mcclInvalidArgument;
  }
  if (sock->state != mcclSocketStateReady) return mcclInternalError;
  memcpy(addr, &sock->addr, sizeof(union mcclSocketAddress));
  return mcclSuccess;
}

static mcclResult_t socketTryAccept(struct mcclSocket* sock) {
  socklen_t socklen = sizeof(union mcclSocketAddress);
  sock->fd = accept(sock->acceptFd, (struct sockaddr*)&sock->addr, &socklen);
  if (sock->fd != -1) {
    sock->state = mcclSocketStateAccepted;
  } else if (errno == ENETDOWN || errno == EPROTO || errno == ENOPROTOOPT || errno == EHOSTDOWN ||
             errno == ENONET || errno == EHOSTUNREACH || errno == EOPNOTSUPP || errno == ENETUNREACH ||
             errno == EINTR) {
    /* per accept's man page, for linux sockets, the following errors might be already pending errors
     * and should be considered as EAGAIN. To avoid infinite loop in case of errors, we use the retry count*/
    if (++sock->errorRetries == mcclParamRetryCnt()) {
      int acceptErrno = errno;
      MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                       "socket accept retry exhausted attempts=%d retry_limit=%lld errno=%d error=%s accept_fd=%d state=%d",
                       sock->errorRetries, (long long)mcclParamRetryCnt(), acceptErrno, strerror(acceptErrno),
                       sock->acceptFd, sock->state);
      return mcclSystemError;
    }
    INFO(MCCL_NET|MCCL_INIT, "Call to accept returned %s, retrying", strerror(errno));
  } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
    int acceptErrno = errno;
    MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                     "socket accept failed errno=%d error=%s accept_fd=%d state=%d",
                     acceptErrno, strerror(acceptErrno), sock->acceptFd, sock->state);
    return mcclSystemError;
  }
  return mcclSuccess;
}

MCCL_PARAM(SocketMaxRecvBuff, "SOCKET_RCVBUF", -1);
MCCL_PARAM(SocketMaxSendBuff, "SOCKET_SNDBUF", -1);

static mcclResult_t socketSetFlags(struct mcclSocket* sock) {
  const int one = 1;
  /* Set socket as non-blocking if async or if we need to be able to abort */
  if ((sock->asyncFlag || sock->abortFlag) && sock->fd >= 0) {
    int flags;
    SYSCHECK(flags = fcntl(sock->fd, F_GETFL), "fcntl");
    SYSCHECK(fcntl(sock->fd, F_SETFL, flags | O_NONBLOCK), "fcntl");
  }
  SYSCHECK(setsockopt(sock->fd, IPPROTO_TCP, TCP_NODELAY, (char*)&one, sizeof(int)), "setsockopt TCP NODELAY");
  // setsockopt should not fail even if the sizes are too large, do not change the default if unset by the user (=-1)
  int rcvBuf = mcclParamSocketMaxRecvBuff(), sndBuf = mcclParamSocketMaxSendBuff();
  if (sndBuf > 0) SYSCHECK(setsockopt(sock->fd, SOL_SOCKET, SO_SNDBUF, (char*)&sndBuf, sizeof(int)), "setsockopt SO_SNDBUF");
  if (rcvBuf > 0) SYSCHECK(setsockopt(sock->fd, SOL_SOCKET, SO_RCVBUF, (char*)&rcvBuf, sizeof(int)), "setsockopt SO_RCVBUF");
  return mcclSuccess;
}

static void socketResetAccept(struct mcclSocket* sock) {
  char line[SOCKET_NAME_MAXLEN+1];
  INFO(MCCL_NET|MCCL_INIT, "socketFinalizeAccept: didn't receive a valid magic from %s",
       mcclSocketToString(&sock->addr, line));
  // Ignore spurious connection and accept again
  (void)close(sock->fd);
  sock->fd = -1;
  sock->state = mcclSocketStateAccepting;
  sock->finalizeCounter = 0;
}

static mcclResult_t socketFinalizeAccept(struct mcclSocket* sock) {
  uint64_t magic;
  enum mcclSocketType type;
  int received;
  char line[SOCKET_NAME_MAXLEN+1];
  // once accepted, linux sockets do NOT inherit file status flags such as O_NONBLOCK (BSD ones do)
  MCCLCHECK(socketSetFlags(sock));

  if (sock->asyncFlag == 0 || sock->finalizeCounter < sizeof(magic)) {
    if (sock->asyncFlag == 0) {
      received = 0;
      if (socketWait(MCCL_SOCKET_RECV, sock, &magic, sizeof(magic), &received) != mcclSuccess) {
        socketResetAccept(sock);
        return mcclSuccess;
      }
    } else {
      int closed = 0;
      received = sock->finalizeCounter;
      MCCLCHECK(socketProgress(MCCL_SOCKET_RECV, sock, sock->finalizeBuffer, sizeof(magic), &received, &closed));
      sock->finalizeCounter = received;
      if (received < sizeof(magic)) {
        if (closed) {
          socketResetAccept(sock);
        }
        return mcclSuccess;
      }
      memcpy(&magic, sock->finalizeBuffer, sizeof(magic));
    }
    if (magic != sock->magic) {
      socketResetAccept(sock);
      return mcclSuccess;
    }
  }
  if (sock->asyncFlag == 0) {
    received = 0;
    MCCLCHECK(socketWait(MCCL_SOCKET_RECV, sock, &type, sizeof(type), &received));
  } else {
    received = sock->finalizeCounter - sizeof(magic);
    MCCLCHECK(socketProgress(MCCL_SOCKET_RECV, sock, sock->finalizeBuffer, sizeof(type), &received));
    sock->finalizeCounter = received + sizeof(magic);
    if (received < sizeof(type)) return mcclSuccess;
    memcpy(&type, sock->finalizeBuffer, sizeof(type));
  }
  if (type != sock->type) {
    WARN("socketFinalizeAccept from %s: wrong type %d != %d", mcclSocketToString(&sock->addr, line), type, sock->type);
    sock->state = mcclSocketStateError;
    close(sock->fd);
    sock->fd = -1;
    return mcclInternalError;
  } else {
    sock->state = mcclSocketStateReady;
  }
  return mcclSuccess;
}

static mcclResult_t socketResetFd(struct mcclSocket* sock) {
  mcclResult_t ret = mcclSuccess;
  int fd = -1;
  SYSCHECKGOTO(fd = socket(sock->addr.sa.sa_family, SOCK_STREAM, 0), "socket", ret, cleanup);
  // if sock->fd is valid, close it and reuse its number
  if (sock->fd != -1) {
    SYSCHECKGOTO(dup2(fd, sock->fd), "dup2", ret, cleanup);
    SYSCHECKGOTO(close(fd), "close", ret, cleanup);
  } else {
    sock->fd = fd;
  }
  MCCLCHECKGOTO(socketSetFlags(sock), ret, exit);
exit:
  return ret;
cleanup:
  // cleanup fd, leave sock->fd untouched
  if (fd != -1) {
    (void)close(fd);
  }
  goto exit;
}

static mcclResult_t socketConnectCheck(struct mcclSocket* sock, int errCode, const char funcName[]) {
  char line[SOCKET_NAME_MAXLEN+1];
  if (errCode == 0) {
    sock->state = mcclSocketStateConnected;
  } else if (errCode == EINPROGRESS) {
    sock->state = mcclSocketStateConnectPolling;
  } else if (errCode == EINTR || errCode == EWOULDBLOCK || errCode == EAGAIN || errCode == ETIMEDOUT ||
             errCode == EHOSTUNREACH || errCode == ECONNREFUSED) {
    if (sock->customRetry == 0) {
      if (sock->errorRetries++ == mcclParamRetryCnt()) {
        sock->state = mcclSocketStateError;
        WARN("%s: connect to %s returned %s, exceeded error retry count after %d attempts",
             funcName, mcclSocketToString(&sock->addr, line), strerror(errCode), sock->errorRetries);
        return mcclRemoteError;
      }
      unsigned int sleepTime = sock->errorRetries * mcclParamRetryTimeOut();
      INFO(MCCL_NET|MCCL_INIT, "%s: connect to %s returned %s, retrying (%d/%ld) after sleep for %u msec",
           funcName, mcclSocketToString(&sock->addr, line), strerror(errCode),
           sock->errorRetries, mcclParamRetryCnt(), sleepTime);
      msleep(sleepTime);
    }
    MCCLCHECK(socketResetFd(sock)); /* in case of failure in connect, socket state is unspecified */
    sock->state = mcclSocketStateConnecting;
  } else {
    sock->state = mcclSocketStateError;
    MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                     "socket connect failed function=%s peer=%s fd=%d err=%d error=%s state=%d",
                     funcName, mcclSocketToString(&sock->addr, line), sock->fd, errCode,
                     strerror(errCode), sock->state);
    return mcclSystemError;
  }
  return mcclSuccess;
}

static mcclResult_t socketStartConnect(struct mcclSocket* sock) {
  /* blocking/non-blocking connect() is determined by asyncFlag. */
  int ret = connect(sock->fd, &sock->addr.sa, sock->salen);
  return socketConnectCheck(sock, (ret == -1) ? errno : 0, __func__);
}

static mcclResult_t socketPollConnect(struct mcclSocket* sock) {
  struct pollfd pfd;
  int timeout = 1, ret;
  socklen_t rlen = sizeof(int);
  char line[SOCKET_NAME_MAXLEN+1];

  memset(&pfd, 0, sizeof(struct pollfd));
  pfd.fd = sock->fd;
  pfd.events = POLLOUT;
  ret = poll(&pfd, 1, timeout);

  if (ret == 0 || (ret < 0 && errno == EINTR)) {
    return mcclSuccess;
  } else if (ret < 0) {
    int pollErrno = errno;
    MCCL_ERROR_EVENT(MCCL_DOMAIN_SOCKET,
                     "socket connect poll failed peer=%s fd=%d timeout_ms=%d revents=%d errno=%d error=%s",
                     mcclSocketToString(&sock->addr, line), sock->fd, timeout, pfd.revents,
                     pollErrno, strerror(pollErrno));
    return mcclSystemError;
  }

  /* check socket status */
  SYSCHECK(getsockopt(sock->fd, SOL_SOCKET, SO_ERROR, (void*)&ret, &rlen), "getsockopt");
  return socketConnectCheck(sock, ret, __func__);
}

mcclResult_t mcclSocketPollConnect(struct mcclSocket* sock) {
  if (sock == NULL) {
    WARN("mcclSocketPollConnect: pass NULL socket");
    return mcclInvalidArgument;
  }
  MCCLCHECK(socketPollConnect(sock));
  return mcclSuccess;
}

static mcclResult_t socketFinalizeConnect(struct mcclSocket* sock) {
  int sent;
  if (sock->asyncFlag == 0) {
    sent = 0;
    MCCLCHECK(socketWait(MCCL_SOCKET_SEND, sock, &sock->magic, sizeof(sock->magic), &sent));
    sent = 0;
    MCCLCHECK(socketWait(MCCL_SOCKET_SEND, sock, &sock->type, sizeof(sock->type), &sent));
  } else {
    if (sock->finalizeCounter < sizeof(sock->magic)) {
      sent = sock->finalizeCounter;
      MCCLCHECK(socketProgress(MCCL_SOCKET_SEND, sock, &sock->magic, sizeof(sock->magic), &sent));
      sock->finalizeCounter = sent;
      if (sent < sizeof(sock->magic)) return mcclSuccess;
    }
    sent = sock->finalizeCounter - sizeof(sock->magic);
    MCCLCHECK(socketProgress(MCCL_SOCKET_SEND, sock, &sock->type, sizeof(sock->type), &sent));
    sock->finalizeCounter = sent + sizeof(sock->magic);
    if (sent < sizeof(sock->type)) return mcclSuccess;
  }
  sock->state = mcclSocketStateReady;
  return mcclSuccess;
}

static mcclResult_t socketProgressState(struct mcclSocket* sock) {
  if (sock->state == mcclSocketStateAccepting) {
    MCCLCHECK(socketTryAccept(sock));
  }
  if (sock->state == mcclSocketStateAccepted) {
    MCCLCHECK(socketFinalizeAccept(sock));
  }
  if (sock->state == mcclSocketStateConnecting) {
    MCCLCHECK(socketStartConnect(sock));
  }
  if (sock->state == mcclSocketStateConnectPolling) {
    MCCLCHECK(socketPollConnect(sock));
  }
  if (sock->state == mcclSocketStateConnected) {
    MCCLCHECK(socketFinalizeConnect(sock));
  }
  return mcclSuccess;
}

mcclResult_t mcclSocketReady(struct mcclSocket* sock, int *running) {
  if (sock == NULL) {
    *running = 0;
    return mcclSuccess;
  }
  if (sock->state == mcclSocketStateError || sock->state == mcclSocketStateClosed) {
    WARN("mcclSocketReady: unexpected socket state %d", sock->state);
    return mcclRemoteError;
  }
  *running = (sock->state == mcclSocketStateReady) ? 1 : 0;
  if (*running == 0) {
    MCCLCHECK(socketProgressState(sock));
    *running = (sock->state == mcclSocketStateReady) ? 1 : 0;
  }
  return mcclSuccess;
}

mcclResult_t mcclSocketConnect(struct mcclSocket* sock) {
#ifdef ENABLE_TRACE
  char line[SOCKET_NAME_MAXLEN+1];
#endif

  if (sock == NULL) {
    WARN("mcclSocketConnect: pass NULL socket");
    return mcclInvalidArgument;
  }
  if (sock->fd == -1) {
    WARN("mcclSocketConnect: file descriptor is -1");
    return mcclInvalidArgument;
  }

  if (sock->state != mcclSocketStateInitialized) {
    WARN("mcclSocketConnect: wrong socket state %d", sock->state);
    if (sock->state == mcclSocketStateError) return mcclRemoteError;
    return mcclInternalError;
  }
  TRACE(MCCL_INIT|MCCL_NET,"Connecting to socket %s", mcclSocketToString(&sock->addr, line));

  sock->state = mcclSocketStateConnecting;
  sock->finalizeCounter = 0;
  do {
    MCCLCHECK(socketProgressState(sock));
  } while (sock->asyncFlag == 0 &&
      (sock->abortFlag == NULL || __atomic_load_n(sock->abortFlag, __ATOMIC_ACQUIRE) == 0) &&
      (sock->state == mcclSocketStateConnecting ||
       sock->state == mcclSocketStateConnectPolling ||
       sock->state == mcclSocketStateConnected));

  if (sock->abortFlag && __atomic_load_n(sock->abortFlag, __ATOMIC_ACQUIRE)) return mcclInternalError;

  switch (sock->state) {
    case mcclSocketStateConnecting:
    case mcclSocketStateConnectPolling:
    case mcclSocketStateConnected:
    case mcclSocketStateReady:
      return mcclSuccess;
    case mcclSocketStateError:
      return mcclSystemError;
    default:
      WARN("mcclSocketConnect: wrong socket state %d", sock->state);
      return mcclInternalError;
  }
}

mcclResult_t mcclSocketAccept(struct mcclSocket* sock, struct mcclSocket* listenSock) {
  mcclResult_t ret = mcclSuccess;

  if (listenSock == NULL || sock == NULL) {
    WARN("mcclSocketAccept: pass NULL socket");
    ret = mcclInvalidArgument;
    goto exit;
  }
  if (listenSock->state != mcclSocketStateReady) {
    WARN("mcclSocketAccept: wrong socket state %d", listenSock->state);
    if (listenSock->state == mcclSocketStateError)
      ret = mcclSystemError;
    else
      ret = mcclInternalError;
    goto exit;
  }

  if (sock->acceptFd == -1) {
    memcpy(sock, listenSock, sizeof(struct mcclSocket));
    sock->acceptFd = listenSock->fd;
    sock->state = mcclSocketStateAccepting;
    sock->finalizeCounter = 0;
  }

  do {
    MCCLCHECKGOTO(socketProgressState(sock), ret, exit);
  } while (sock->asyncFlag == 0 &&
      (sock->abortFlag == NULL || __atomic_load_n(sock->abortFlag, __ATOMIC_ACQUIRE) == 0) &&
      (sock->state == mcclSocketStateAccepting ||
       sock->state == mcclSocketStateAccepted));

  if (sock->abortFlag && __atomic_load_n(sock->abortFlag, __ATOMIC_ACQUIRE)) return mcclInternalError;

  switch (sock->state) {
    case mcclSocketStateAccepting:
    case mcclSocketStateAccepted:
    case mcclSocketStateReady:
      ret = mcclSuccess;
      break;
    case mcclSocketStateError:
      ret = mcclSystemError;
      break;
    default:
      WARN("mcclSocketAccept: wrong socket state %d", sock->state);
      ret = mcclInternalError;
      break;
  }

exit:
  return ret;
}

mcclResult_t mcclSocketInit(struct mcclSocket* sock, const union mcclSocketAddress* addr, uint64_t magic, enum mcclSocketType type, volatile uint32_t* abortFlag, int asyncFlag, int customRetry) {
  mcclResult_t ret = mcclSuccess;

  if (sock == NULL) goto exit;
  sock->errorRetries = 0;
  sock->abortFlag = abortFlag;
  sock->asyncFlag = asyncFlag;
  sock->state = mcclSocketStateInitialized;
  sock->magic = magic;
  sock->type = type;
  sock->fd = -1;
  sock->acceptFd = -1;
  sock->customRetry = customRetry;

  if (addr) {
    /* IPv4/IPv6 support */
    int family;
    memcpy(&sock->addr, addr, sizeof(union mcclSocketAddress));
    family = sock->addr.sa.sa_family;
    if (family != AF_INET && family != AF_INET6) {
      char line[SOCKET_NAME_MAXLEN+1];
      WARN("mcclSocketInit: connecting to address %s with family %d is neither AF_INET(%d) nor AF_INET6(%d)",
          mcclSocketToString(&sock->addr, line), family, AF_INET, AF_INET6);
      ret = mcclInternalError;
      goto exit;
    }
    sock->salen = (family == AF_INET) ? sizeof(struct sockaddr_in) : sizeof(struct sockaddr_in6);
    // in case of error, we close the fd before returning as it's unclear if the caller has to use mcclSocketClose for cleanup
    MCCLCHECKGOTO(socketResetFd(sock), ret, fail);
  } else {
    memset(&sock->addr, 0, sizeof(union mcclSocketAddress));
  }
exit:
  return ret;
fail:
  if (sock->fd != -1) {
    close(sock->fd);
    sock->fd = -1;
  }
  goto exit;
}

mcclResult_t mcclSocketProgress(int op, struct mcclSocket* sock, void* ptr, int size, int* offset, int* closed) {
  if (sock == NULL) {
    WARN("mcclSocketProgress: pass NULL socket");
    return mcclInvalidArgument;
  }
  MCCLCHECK(socketProgress(op, sock, ptr, size, offset, closed));
  return mcclSuccess;
}

mcclResult_t mcclSocketWait(int op, struct mcclSocket* sock, void* ptr, int size, int* offset) {
  if (sock == NULL) {
    WARN("mcclSocketWait: pass NULL socket");
    return mcclInvalidArgument;
  }
  MCCLCHECK(socketWait(op, sock, ptr, size, offset));
  return mcclSuccess;
}

mcclResult_t mcclSocketSend(struct mcclSocket* sock, void* ptr, int size) {
  int offset = 0;
  if (sock == NULL) {
    WARN("mcclSocketSend: pass NULL socket");
    return mcclInvalidArgument;
  }
  if (sock->state != mcclSocketStateReady) {
    WARN("mcclSocketSend: socket state (%d) is not ready", sock->state);
    return mcclInternalError;
  }
  MCCLCHECK(socketWait(MCCL_SOCKET_SEND, sock, ptr, size, &offset));
  return mcclSuccess;
}

mcclResult_t mcclSocketRecv(struct mcclSocket* sock, void* ptr, int size) {
  int offset = 0;
  if (sock == NULL) {
    WARN("mcclSocketRecv: pass NULL socket");
    return mcclInvalidArgument;
  }
  if (sock->state != mcclSocketStateReady && sock->state != mcclSocketStateTerminating) {
    WARN("mcclSocketRecv: socket state (%d) is not ready", sock->state);
    return mcclInternalError;
  }
  MCCLCHECK(socketWait(MCCL_SOCKET_RECV, sock, ptr, size, &offset));
  return mcclSuccess;
}

mcclResult_t mcclSocketSendRecv(struct mcclSocket* sendSock, void* sendPtr, int sendSize, struct mcclSocket* recvSock, void* recvPtr, int recvSize) {
  int sendOffset = 0, recvOffset = 0;
  if (sendSock == NULL || recvSock == NULL) {
    WARN("mcclSocketSendRecv: invalid socket %p/%p", sendSock, recvSock);
    return mcclInternalError;
  }
  if (sendSock->state != mcclSocketStateReady ||
      (recvSock->state != mcclSocketStateReady && recvSock->state != mcclSocketStateTerminating)) {
    WARN("mcclSocketSendRecv: socket state (%d/%d) is not ready", sendSock->state, recvSock->state);
    return mcclInternalError;
  }
  while (sendOffset < sendSize || recvOffset < recvSize) {
    if (sendOffset < sendSize) MCCLCHECK(socketProgress(MCCL_SOCKET_SEND, sendSock, sendPtr, sendSize, &sendOffset));
    if (recvOffset < recvSize) MCCLCHECK(socketProgress(MCCL_SOCKET_RECV, recvSock, recvPtr, recvSize, &recvOffset));
  }
  return mcclSuccess;
}


mcclResult_t mcclSocketMultiOp(struct mcclSocketOp* ops, int numOps) {
  if (ops == NULL || numOps <= 0) {
    WARN("mcclSocketMultiOp: invalid arguments ops=%p numOps=%d", ops, numOps);
    return mcclInvalidArgument;
  }

  for (int i = 0; i < numOps; i++) {
    if (ops[i].sock == NULL) {
      WARN("mcclSocketMultiOp: invalid socket at index %d", i);
      return mcclInvalidArgument;
    }
    ops[i].offset = 0;
  }
  int completedOps=0, i=0;
  while(completedOps < numOps){
    if (ops[i].offset < ops[i].size){
      MCCLCHECK(socketProgress(ops[i].op, ops[i].sock, ops[i].ptr, ops[i].size, &ops[i].offset));
      if(ops[i].offset >= ops[i].size) completedOps++;
    }
    i=(i+1)%numOps;
  }
  return mcclSuccess;
}
// Receive or detect connection closed
mcclResult_t mcclSocketTryRecv(struct mcclSocket* sock, void* ptr, int size, int* closed, bool blocking) {
  int offset = 0;
  if (sock == NULL) {
    WARN("mcclSocketTryRecv: pass NULL socket");
    return mcclInvalidArgument;
  }
  *closed = 0;
  // Block until connection closes or nbytes received
  if (blocking) {
    while (offset < size) {
      MCCLCHECK(socketProgressOpt(MCCL_SOCKET_RECV, sock, ptr, size, &offset, 0, closed));
      if (*closed) return mcclSuccess;
    }
  } else {
    MCCLCHECK(socketProgressOpt(MCCL_SOCKET_RECV, sock, ptr, size, &offset, 0, closed));
    if (*closed) return mcclSuccess;

    // If any bytes were received, block waiting for the rest
    if (offset > 0) {
      while (offset < size) {
        MCCLCHECK(socketProgressOpt(MCCL_SOCKET_RECV, sock, ptr, size, &offset, 0, closed));
        if (*closed) return mcclSuccess;
      }
    // No bytes were received, return mcclInProgress
    } else {
      return mcclInProgress;
    }
  }
  return mcclSuccess;
}

// Make it possible to close just one part of a socket.
mcclResult_t mcclSocketShutdown(struct mcclSocket* sock, int how) {
  if (sock != NULL) {
    if (sock->fd >= 0) {
      SYSCHECK(shutdown(sock->fd, how), "shutdown");
    }
    sock->state = mcclSocketStateTerminating;
  }
  return mcclSuccess;
}

mcclResult_t mcclSocketClose(struct mcclSocket* sock, bool wait) {
  if (sock != NULL) {
    if (sock->state > mcclSocketStateNone && sock->state < mcclSocketStateNum && sock->fd >= 0) {
      if (wait) {
        char data;
        int closed = 0;
        do {
          int offset = 0;
          if (mcclSocketProgress(MCCL_SOCKET_RECV, sock, &data, sizeof(char), &offset, &closed) != mcclSuccess) break;
        } while (closed == 0);
      }
      /* shutdown() is needed to send FIN packet to proxy thread; shutdown() is not affected
       * by refcount of fd, but close() is. close() won't close a fd and send FIN packet if
       * the fd is duplicated (e.g. fork()). So shutdown() guarantees the correct and graceful
       * connection close here. */
      (void)shutdown(sock->fd, SHUT_RDWR);
      (void)close(sock->fd);
    }
    sock->state = mcclSocketStateClosed;
    sock->fd = -1;
  }
  return mcclSuccess;
}

mcclResult_t mcclSocketGetFd(struct mcclSocket* sock, int* fd) {
  if (sock == NULL) {
    WARN("mcclSocketGetFd: pass NULL socket");
    return mcclInvalidArgument;
  }
  if (fd) *fd = sock->fd;
  return mcclSuccess;
}

mcclResult_t mcclSocketSetFd(int fd, struct mcclSocket* sock) {
  if (sock == NULL) {
    WARN("mcclSocketGetFd: pass NULL socket");
    return mcclInvalidArgument;
  }
  sock->fd = fd;
  return mcclSuccess;
}
