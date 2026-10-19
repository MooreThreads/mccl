/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "register.h"
#include "transport.h"
#include "enqueue.h"
#include "register_inline.h"

static mcclResult_t registerCheckP2PConnection(struct mcclComm* comm, struct mcclConnector* conn, struct mcclTopoGraph* graph, int peer, bool* needReg) {
  if (conn->connected) {
    if (conn->conn.flags & (MCCL_P2P_READ | MCCL_P2P_WRITE)) {
      *needReg = true;
    } else {
      // network connection
      *needReg = false;
    }
  } else {
    struct mcclPeerInfo* peerInfo = &comm->peerInfo[peer];
    struct mcclPeerInfo* myInfo = &comm->peerInfo[comm->rank];
    int canConnect = 0;
    MCCLCHECK(mcclTransports[0]->canConnect(&canConnect, comm, graph, myInfo, peerInfo));
    if (canConnect) {
      *needReg = true;
    } else {
      *needReg = false;
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclRegisterCollMtlsBuffers(
    struct mcclComm* comm, struct mcclTaskColl* info,
    void* outRegBufSend[MCCL_MAX_LOCAL_RANKS],
    void* outRegBufRecv[MCCL_MAX_LOCAL_RANKS],
    struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue,
    bool* regNeedConnect
  ) {
  mcclResult_t result = mcclSuccess;

  info->regBufType = MCCL_REGULAR_BUFFER;
  *regNeedConnect = true;
  if (!(mcclParamLocalRegister() || (comm->planner.persistent && mcclParamGraphRegister()))) goto exit;
#if MUSART_VERSION >= 39330
  if (info->algorithm == MCCL_ALGO_MTLS || info->algorithm == MCCL_ALGO_MTLS_TREE) {
    if (!comm->mtlsRegSupport || info->opDev.op == mcclDevPreMulSum) goto exit;
    int mtlsReged = 0;
    int collnetReged = 0;
    const void *sendbuff = info->sendbuff;
    void *recvbuff = info->recvbuff;
    void *recvHandle = NULL, *sendHandle = NULL;
    if (info->func == mcclFuncAllGather) sendbuff = NULL;
    if (info->func == mcclFuncReduceScatter) recvbuff = NULL;
    size_t elementSize = mcclTypeSize(info->datatype);
    size_t sendbuffSize = elementSize*mcclFuncSendCount(info->func, comm->nRanks, info->count);
    size_t recvbuffSize = elementSize*mcclFuncRecvCount(info->func, comm->nRanks, info->count);

    /* first try graph registration. */
    if (comm->planner.persistent && mcclParamGraphRegister()) {
      mcclMtlsGraphRegisterBuffer(comm, sendbuff, recvbuff, sendbuffSize, recvbuffSize, &mtlsReged, outRegBufSend, outRegBufRecv, cleanupQueue, &info->nCleanupQueueElts);
    }

    if (mtlsReged == 0 && mcclParamLocalRegister()) {
      mcclMtlsLocalRegisterBuffer(comm, sendbuff, recvbuff, sendbuffSize, recvbuffSize, &mtlsReged, outRegBufSend, outRegBufRecv);
    }

    if (mtlsReged && comm->nNodes > 1 && info->algorithm == MCCL_ALGO_MTLS) {
      if (comm->planner.persistent && mcclParamGraphRegister()) {
        if (info->func == mcclFuncAllGather) {
          mcclCollnetGraphRegisterBuffer(comm, info->sendbuff, sendbuffSize, collNetSend, &collnetReged, &sendHandle, cleanupQueue, &info->nCleanupQueueElts);
        } else if (info->func == mcclFuncReduceScatter) {
          mcclCollnetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetRecv, &collnetReged, &recvHandle, cleanupQueue, &info->nCleanupQueueElts);
        } else if (info->func == mcclFuncAllReduce) {
          mcclCollnetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetRecv, &collnetReged, &recvHandle, cleanupQueue, &info->nCleanupQueueElts);
          if (collnetReged) mcclCollnetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetSend, &collnetReged, &sendHandle, cleanupQueue, &info->nCleanupQueueElts);
        }
      }

      if (collnetReged == 0 && mcclParamLocalRegister()) {
        if (info->func == mcclFuncAllGather) {
          mcclCollnetLocalRegisterBuffer(comm, info->sendbuff, sendbuffSize, collNetSend, &collnetReged, &sendHandle);
        } else if (info->func == mcclFuncReduceScatter) {
          mcclCollnetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetRecv, &collnetReged, &recvHandle);
        } else if (info->func == mcclFuncAllReduce) {
          mcclCollnetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetRecv, &collnetReged, &recvHandle);
          if (collnetReged) mcclCollnetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetSend, &collnetReged, &sendHandle);
        }
      }
    }

    if (mtlsReged) {
      *regNeedConnect = 0;
      /* tweak MTLS channels usage; for registered MTLS buffer to saturate bandwidth. */
      int recChannels;
      MCCLCHECK(mcclMtlsRegResourcesQuery(comm, info, &recChannels));
      info->nMaxChannels = recChannels;
      info->regBufType |= MCCL_MTLS_REG_BUFFER;
    }

    if (collnetReged) {
      info->regBufType |= MCCL_NET_REG_BUFFER;
      info->sendMhandle = sendHandle;
      info->recvMhandle = recvHandle;
    }
  }
exit:
#endif
  return result;
}

mcclResult_t mcclRegisterCollBuffers(
    struct mcclComm* comm, struct mcclTaskColl* info,
    void* outRegBufSend[MCCL_MAX_LOCAL_RANKS],
    void* outRegBufRecv[MCCL_MAX_LOCAL_RANKS],
    struct mcclIntruQueue<struct mcclCommCallback, &mcclCommCallback::next>* cleanupQueue,
    bool* regNeedConnect
  ) {
  mcclResult_t result = mcclSuccess;

  info->regBufType = MCCL_REGULAR_BUFFER;
  *regNeedConnect = true;
  if (!(mcclParamLocalRegister() || (comm->planner.persistent && mcclParamGraphRegister()))) goto exit;
#if MUSART_VERSION >= 39330
  if (info->algorithm == MCCL_ALGO_MTLS || info->algorithm == MCCL_ALGO_MTLS_TREE) {
    /* this part of mtls reg code is temporarily not used and obsolete. */
    if (!comm->mtlsRegSupport || info->opDev.op == mcclDevPreMulSum) goto exit;
    int mtlsReged = 0;
    int collnetReged = 0;
    const void *sendbuff = info->sendbuff;
    void *recvbuff = info->recvbuff;
    void *recvHandle = NULL, *sendHandle = NULL;
    if (info->func == mcclFuncAllGather) sendbuff = NULL;
    if (info->func == mcclFuncReduceScatter) recvbuff = NULL;
    size_t elementSize = mcclTypeSize(info->datatype);
    size_t sendbuffSize = elementSize*mcclFuncSendCount(info->func, comm->nRanks, info->count);
    size_t recvbuffSize = elementSize*mcclFuncRecvCount(info->func, comm->nRanks, info->count);

    /* first try local registration. */
    if (mcclParamLocalRegister()) {
      mcclMtlsLocalRegisterBuffer(comm, sendbuff, recvbuff, sendbuffSize, recvbuffSize, &mtlsReged, outRegBufSend, outRegBufRecv);
    }

    if (mtlsReged == 0 && comm->planner.persistent && mcclParamGraphRegister()) {
      mcclMtlsGraphRegisterBuffer(comm, sendbuff, recvbuff, sendbuffSize, recvbuffSize, &mtlsReged, outRegBufSend, outRegBufRecv, cleanupQueue, &info->nCleanupQueueElts);
    }

    if (comm->nNodes > 1 && info->algorithm == MCCL_ALGO_MTLS) {
      if (mcclParamLocalRegister()) {
        mcclCollnetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetSend, &collnetReged, &sendHandle);
        if (collnetReged) mcclCollnetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetRecv, &collnetReged, &recvHandle);
      }

      if (collnetReged == 0 && comm->planner.persistent && mcclParamGraphRegister()) {
        mcclCollnetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetSend, &collnetReged, &sendHandle, cleanupQueue, &info->nCleanupQueueElts);
        if (collnetReged) mcclCollnetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetRecv, &collnetReged, &recvHandle, cleanupQueue, &info->nCleanupQueueElts);
      }
    }

    if (mtlsReged) {
      *regNeedConnect = 0;
      /* tweak MTLS channels usage; for registered MTLS buffer, we only need 4/5 channels to
       * saturate bandwidth. */
      if (comm->nNodes == 1) {
        if (info->func == mcclFuncReduceScatter)
          info->nMaxChannels = std::max(comm->config.minCTAs, std::min(comm->config.maxCTAs, 5));
        else
          info->nMaxChannels = std::max(comm->config.minCTAs, std::min(comm->config.maxCTAs, 4));
      } else {
        info->nMaxChannels = std::max(comm->config.minCTAs, std::min(comm->config.maxCTAs, 6));
      }
      info->regBufType |= MCCL_MTLS_REG_BUFFER;
    }

    if (collnetReged) {
      info->regBufType |= MCCL_NET_REG_BUFFER;
      info->sendMhandle = sendHandle;
      info->recvMhandle = recvHandle;
    }
  } else if (info->protocol == MCCL_PROTO_SIMPLE) {
    // IPC buffer registration
    if (info->func == mcclFuncReduceScatter && info->algorithm != MCCL_ALGO_COLLNET_DIRECT) goto exit;
    if (info->algorithm == MCCL_ALGO_RING && ((info->func == mcclFuncAllReduce && info->sendbuff == info->recvbuff) || info->func == mcclFuncReduce)) goto exit;
    if (info->algorithm == MCCL_ALGO_TREE && info->sendbuff == info->recvbuff) goto exit;
    if (info->algorithm == MCCL_ALGO_COLLNET_CHAIN && info->sendbuff == info->recvbuff && comm->maxLocalRanks > 1) goto exit;
    if (info->func == mcclFuncAllGather && info->algorithm == MCCL_ALGO_PAT) goto exit;

    int peerRanks[MCCL_MAX_LOCAL_RANKS];
    int nPeers = 0;
    size_t elementSize = mcclTypeSize(info->datatype);
    size_t sendbuffSize = elementSize*mcclFuncSendCount(info->func, comm->nRanks, info->count);
    size_t recvbuffSize = elementSize*mcclFuncRecvCount(info->func, comm->nRanks, info->count);
    int regBufFlag = 0;
    memset(peerRanks, 0xff, sizeof(int) * MCCL_MAX_LOCAL_RANKS);

    if (info->algorithm == MCCL_ALGO_COLLNET_DIRECT) {
      struct mcclChannel* channel = comm->channels;
      int ipcRegFlag = 0, netSendRegFlag = 0, netRecvRegFlag = 0;
      void *sendHandle, *recvHandle;
      if (info->func != mcclFuncReduceScatter && comm->isAllDirectP2p) {
        for (int r = 0; r < MCCL_MAX_DIRECT_ARITY; ++r) {
          for (int down = 0; down < 2; ++down) {
            int peer = down ? channel->collnetDirect.down[r] : channel->collnetDirect.up[r];
            if (peer != -1) {
              struct mcclConnector* peerConn = &channel->peers[peer]->recv[0];
              bool needReg = false;

              MCCLCHECK(registerCheckP2PConnection(comm, peerConn, &comm->graphs[MCCL_ALGO_COLLNET_DIRECT], peer, &needReg));
              if (needReg) {
                bool found = false;
                for (int p = 0; p < nPeers; ++p) {
                  if (peerRanks[p] == peer) {
                    found = true;
                    break;
                  }
                }
                if (!found) peerRanks[nPeers++] = peer;
              }
            }
          }
        }

        if (nPeers > 0) {
          if (comm->planner.persistent && mcclParamGraphRegister()) {
            mcclIpcGraphRegisterBuffer(comm, info->sendbuff, sendbuffSize, peerRanks, nPeers, MCCL_IPC_COLLECTIVE, &ipcRegFlag, &info->sendbuffOffset, &info->sendbuffRmtAddrs, cleanupQueue, &info->nCleanupQueueElts);
            if (ipcRegFlag) mcclIpcGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, peerRanks, nPeers, MCCL_IPC_COLLECTIVE, &ipcRegFlag, &info->recvbuffOffset, &info->recvbuffRmtAddrs, cleanupQueue, &info->nCleanupQueueElts);
          }
          if (!ipcRegFlag && mcclParamLocalRegister()) {
            mcclIpcLocalRegisterBuffer(comm, info->sendbuff, sendbuffSize, peerRanks, nPeers, MCCL_IPC_COLLECTIVE, &ipcRegFlag, &info->sendbuffOffset, &info->sendbuffRmtAddrs);
            if (ipcRegFlag) mcclIpcLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, peerRanks, nPeers, MCCL_IPC_COLLECTIVE, &ipcRegFlag, &info->recvbuffOffset, &info->recvbuffRmtAddrs);
          }
        }
        if (ipcRegFlag) {
          info->regBufType |= MCCL_IPC_REG_BUFFER;
        }
      }

      // register collnet buffer
      if (info->opDev.op != mcclDevPreMulSum && info->opDev.op != mcclDevSumPostDiv && !(info->func == mcclFuncAllReduce && !comm->isOneRPN)) {
        if (comm->planner.persistent && mcclParamGraphRegister()) {
          mcclCollnetGraphRegisterBuffer(comm, info->sendbuff, sendbuffSize, collNetSend, &netSendRegFlag, &sendHandle, cleanupQueue, &info->nCleanupQueueElts);
          info->sendMhandle = sendHandle;
          if (netSendRegFlag) {
            mcclCollnetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetRecv, &netRecvRegFlag, &recvHandle, cleanupQueue, &info->nCleanupQueueElts);
            info->recvMhandle = recvHandle;
          }
        }

        if ((netSendRegFlag == 0 || netRecvRegFlag == 0) && mcclParamLocalRegister()) {
          if (!netSendRegFlag) {
            mcclCollnetLocalRegisterBuffer(comm, info->sendbuff, sendbuffSize, collNetSend, &netSendRegFlag, &sendHandle);
            info->sendMhandle = sendHandle;
          }
          if (netSendRegFlag && !netRecvRegFlag) {
            mcclCollnetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetRecv, &netRecvRegFlag, &recvHandle);
            info->recvMhandle = recvHandle;
          }
        }
      }

      if (netSendRegFlag && netRecvRegFlag) {
        if (comm->isOneRPN) info->nMaxChannels = 1;
        info->regBufType |= MCCL_NET_REG_BUFFER;
      }
    } else if (info->algorithm == MCCL_ALGO_RING) {
      struct mcclReg* recvRegRecord = NULL;
      struct mcclReg* sendRegRecord = NULL;
      int sendNetPeers = comm->nChannels;
      int recvNetPeers = comm->nChannels;
      struct mcclConnector** sendNetConns = NULL;
      struct mcclConnector** recvNetConns = NULL;
      void** sendNetHandles = NULL;
      void** recvNetHandles = NULL;
      void** srecvNetHandles = NULL;
      bool hasRecvNetPeer = false;
      bool hasSendNetPeer = false;

      MCCLCHECK(mcclRegFind(comm, info->recvbuff, recvbuffSize, &recvRegRecord));
      if (recvRegRecord == NULL && !(comm->planner.persistent && mcclParamGraphRegister())) goto exit;
      MCCLCHECK(mcclRegFind(comm, info->sendbuff, sendbuffSize, &sendRegRecord));
      if (sendRegRecord == NULL && !(comm->planner.persistent && mcclParamGraphRegister())) goto exit;
      MCCLCHECK(mcclCalloc(&sendNetConns, comm->nChannels));
      MCCLCHECK(mcclCalloc(&sendNetHandles, comm->nChannels));
      MCCLCHECK(mcclCalloc(&recvNetConns, comm->nChannels));
      MCCLCHECK(mcclCalloc(&recvNetHandles, comm->nChannels));
      MCCLCHECK(mcclCalloc(&srecvNetHandles, comm->nChannels));

      for (int c = 0; c < comm->nChannels; ++c) {
        struct mcclChannel* channel = comm->channels + c;
        for (int r = 0; r < 2; ++r) {
          int peer;
          struct mcclConnector* peerConn;
          if (r == 0) {
            peer = channel->ring.prev;
            peerConn = &channel->peers[peer]->recv[0];
            if (peerConn->conn.flags & MCCL_DIRECT_NIC) {
              recvNetConns[c] = peerConn;
              hasRecvNetPeer = true;
            }
          } else {
            peer = channel->ring.next;
            peerConn = &channel->peers[peer]->send[0];
            if (peerConn->conn.flags & MCCL_DIRECT_NIC) {
              sendNetConns[c] = peerConn;
              hasSendNetPeer = true;
            }
          }
          if (peerConn->conn.flags & (MCCL_P2P_READ | MCCL_P2P_WRITE)) {
            bool found = false;
            for (int p = 0; p < nPeers; ++p) {
              if (peerRanks[p] == peer) {
                found = true;
                break;
              }
            }
            if (!found) peerRanks[nPeers++] = peer;
          }
        }
      }
      if (nPeers > 0 && comm->isAllDirectP2p) {
        if (comm->planner.persistent && mcclParamGraphRegister()) {
          mcclIpcGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, peerRanks, nPeers, MCCL_IPC_COLLECTIVE, &regBufFlag, &info->recvbuffOffset, &info->recvbuffRmtAddrs, cleanupQueue, &info->nCleanupQueueElts);
        }
        if (!regBufFlag && mcclParamLocalRegister()) {
          mcclIpcLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, peerRanks, nPeers, MCCL_IPC_COLLECTIVE, &regBufFlag, &info->recvbuffOffset, &info->recvbuffRmtAddrs);
        }
      }
      if (regBufFlag) {
        info->regBufType = MCCL_IPC_REG_BUFFER;
      }

      // start net registration
      regBufFlag = 0;
      if (!comm->useNetPXN && comm->useGdr && comm->netDeviceType != MCCL_NET_DEVICE_UNPACK) {
        if (comm->planner.persistent && mcclParamGraphRegister()) {
          if (hasSendNetPeer) {
            mcclNetGraphRegisterBuffer(comm, info->sendbuff, sendbuffSize, sendNetConns, sendNetPeers, &regBufFlag, sendNetHandles, cleanupQueue, &info->nCleanupQueueElts);
            if (regBufFlag)
              mcclNetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, sendNetConns, sendNetPeers, &regBufFlag, srecvNetHandles, cleanupQueue, &info->nCleanupQueueElts);
          }
          if ((regBufFlag || !hasSendNetPeer) && hasRecvNetPeer)
            mcclNetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, recvNetConns, recvNetPeers, &regBufFlag, recvNetHandles, cleanupQueue, &info->nCleanupQueueElts);
        }
        if (!regBufFlag && mcclParamLocalRegister()) {
          if (hasSendNetPeer) {
            mcclNetLocalRegisterBuffer(comm, info->sendbuff, sendbuffSize, sendNetConns, sendNetPeers, &regBufFlag, sendNetHandles);
            if (regBufFlag)
              mcclNetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, sendNetConns, sendNetPeers, &regBufFlag, srecvNetHandles);
          }
          if ((regBufFlag || !hasSendNetPeer) && hasRecvNetPeer)
            mcclNetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, recvNetConns, recvNetPeers, &regBufFlag, recvNetHandles);
        }
      }

      if (regBufFlag) {
        info->regBufType |= MCCL_NET_REG_BUFFER;
        info->sendNetHandles = sendNetHandles;
        info->recvNetHandles = recvNetHandles;
        info->srecvNetHandles = srecvNetHandles;
        if (comm->isOneRPN && (info->func == mcclFuncAllGather || info->func == mcclFuncBroadcast)) {
          info->nMaxChannels = 1;
        }
      } else {
        free(sendNetHandles);
        free(recvNetHandles);
        free(srecvNetHandles);
      }

      free(sendNetConns);
      free(recvNetConns);
    } else if (info->algorithm == MCCL_ALGO_TREE || info->algorithm == MCCL_ALGO_COLLNET_CHAIN) {
      struct mcclReg* recvRegRecord;
      int netSendRegFlag = 0, netRecvRegFlag = 0;
      void *sendHandle, *recvHandle;
      MCCLCHECK(mcclRegFind(comm, info->recvbuff, recvbuffSize, &recvRegRecord));
      if (recvRegRecord == NULL && !(comm->planner.persistent && mcclParamGraphRegister())) goto exit;
      if (comm->isAllDirectP2p) {
        for (int c = 0; c < comm->nChannels; ++c) {
          struct mcclChannel* channel = comm->channels + c;
          struct mcclTree* tree = NULL;
          int peers[MCCL_MAX_TREE_ARITY + 1];

          if (info->algorithm == MCCL_ALGO_TREE)
            tree = &channel->tree;
          else
            tree = &channel->collnetChain;
          for (int p = 0; p < MCCL_MAX_TREE_ARITY; ++p) peers[p] = tree->down[p];
          peers[MCCL_MAX_TREE_ARITY] = tree->up;
          for (int p = 0; p < MCCL_MAX_TREE_ARITY + 1; ++p) {
            int peer = peers[p];
            bool peerNeedReg = false;
            struct mcclConnector* recvConn = NULL;
            // P2P transport
            if (peer == -1 || peer == comm->nRanks) continue;
            recvConn = &channel->peers[peer]->recv[0];
            MCCLCHECK(registerCheckP2PConnection(comm, recvConn, &comm->graphs[info->algorithm], peer, &peerNeedReg));

            if (peerNeedReg) {
              bool found = false;
              for (int pindex = 0; pindex < nPeers; ++pindex) {
                if (peerRanks[pindex] == peer) {
                  found = true;
                  break;
                }
              }
              if (!found) peerRanks[nPeers++] = peer;
            }
          }
        }
        if (nPeers > 0) {
          if (comm->planner.persistent && mcclParamGraphRegister()) {
            mcclIpcGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, peerRanks, nPeers, MCCL_IPC_COLLECTIVE, &regBufFlag, &info->recvbuffOffset, &info->recvbuffRmtAddrs, cleanupQueue, &info->nCleanupQueueElts);
          }
          if (!regBufFlag && mcclParamLocalRegister()) {
            mcclIpcLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, peerRanks, nPeers, MCCL_IPC_COLLECTIVE, &regBufFlag, &info->recvbuffOffset, &info->recvbuffRmtAddrs);
          }
        }
        if (regBufFlag) {
          info->regBufType = MCCL_IPC_REG_BUFFER;
        }
      }

      // register collnet chain 1RPN buffer
      if (info->algorithm == MCCL_ALGO_COLLNET_CHAIN && info->opDev.op != mcclDevPreMulSum && info->opDev.op != mcclDevSumPostDiv && comm->isOneRPN) {
        if (comm->planner.persistent && mcclParamGraphRegister()) {
          mcclCollnetGraphRegisterBuffer(comm, info->sendbuff, sendbuffSize, collNetSend, &netSendRegFlag, &sendHandle, cleanupQueue, &info->nCleanupQueueElts);
          info->sendMhandle = sendHandle;
          if (netSendRegFlag) {
            mcclCollnetGraphRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetRecv, &netRecvRegFlag, &recvHandle, cleanupQueue, &info->nCleanupQueueElts);
            info->recvMhandle = recvHandle;
          }
        }

        if ((netSendRegFlag == 0 || netRecvRegFlag == 0) && mcclParamLocalRegister()) {
          if (!netSendRegFlag) {
            mcclCollnetLocalRegisterBuffer(comm, info->sendbuff, sendbuffSize, collNetSend, &netSendRegFlag, &sendHandle);
            info->sendMhandle = sendHandle;
          }
          if (netSendRegFlag && !netRecvRegFlag) {
            mcclCollnetLocalRegisterBuffer(comm, info->recvbuff, recvbuffSize, collNetRecv, &netRecvRegFlag, &recvHandle);
            info->recvMhandle = recvHandle;
          }
        }
      }

      if (netSendRegFlag && netRecvRegFlag) {
        if (comm->isOneRPN) info->nMaxChannels = 1;
        info->regBufType |= MCCL_NET_REG_BUFFER;
      }
    }

    if (info->regBufType == MCCL_IPC_REG_BUFFER && comm->nNodes == 1 && 16 < info->nMaxChannels && info->nMaxChannels <= 24) {
      info->nMaxChannels = 16;
    }
  }
exit:
#endif
  return result;
}
