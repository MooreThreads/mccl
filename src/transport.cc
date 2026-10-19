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
#include "bootstrap.h"
#define ENABLE_TIMER 0
#include "timer.h"
#include "transport.h"

struct mcclTransport* mcclTransports[NTRANSPORTS+1] = {
  &p2pTransport,
  &shmTransport,
  &netTransport,
  &collNetTransport,
  &profilerTransport // Not really used for transport, only to create proxy ops polling on profiler counters.
};

template <int type>
static mcclResult_t selectTransport(struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclConnect* connect, int channelId, int peer, int connIndex, int* transportType) {
  struct mcclPeerInfo* myInfo = comm->peerInfo+comm->rank;
  struct mcclPeerInfo* peerInfo = comm->peerInfo+peer;
  struct mcclConnector* connector = (type == 1) ? comm->channels[channelId].peers[peer]->send + connIndex :
                                                  comm->channels[channelId].peers[peer]->recv + connIndex;
  for (int t=0; t<NTRANSPORTS; t++) {
    struct mcclTransport *transport = mcclTransports[t];
    struct mcclTransportComm* transportComm = type == 1 ? &transport->send : &transport->recv;
    int ret = 0;
    MCCLCHECK(transport->canConnect(&ret, comm, graph, myInfo, peerInfo));
    if (ret) {
      connector->transportComm = transportComm;
      MCCLCHECK(transportComm->setup(comm, graph, myInfo, peerInfo, connect, connector, channelId, connIndex));
      if (transportType) *transportType = t;
      return mcclSuccess;
    }
  }
  MCCL_ERROR_EVENT(MCCL_DOMAIN_UNKNOWN,
                   "transport selection failed local_rank=%d peer_rank=%d local_bus_id=%lx peer_bus_id=%lx channel=%d conn_index=%d direction=%d",
                   myInfo->rank, peerInfo->rank, myInfo->busId, peerInfo->busId,
                   channelId, connIndex, type);
  return mcclSystemError;
}

mcclResult_t mcclTransportP2pConnect(struct mcclComm* comm, int channelId, int nrecv, int* peerRecv, int nsend, int* peerSend, int connIndex) {
  TRACE(MCCL_INIT, "nsend %d nrecv %d", nsend, nrecv);
  struct mcclChannel* channel = &comm->channels[channelId];
  uint64_t mask = 1UL << channel->id;
  for (int i=0; i<nrecv; i++) {
    int peer = peerRecv[i];
    if (peer == -1 || peer >= comm->nRanks || peer == comm->rank || channel->peers[peer]->recv[connIndex].connected) continue;
    comm->connectRecv[peer] |= mask;
  }
  for (int i=0; i<nsend; i++) {
    int peer = peerSend[i];
    if (peer == -1 || peer >= comm->nRanks || peer == comm->rank || channel->peers[peer]->send[connIndex].connected) continue;
    comm->connectSend[peer] |= mask;
  }
  return mcclSuccess;
}

void dumpData(struct mcclConnect* data, int ndata) {
  for (int n=0; n<ndata; n++) {
    printf("[%d] ", n);
    uint8_t* d = (uint8_t*)data;
    for (int i=0; i<sizeof(struct mcclConnect); i++) printf("%02x", d[i]);
    printf("\n");
  }
}

MCCL_PARAM(ConnectRoundMaxPeers, "CONNECT_ROUND_MAX_PEERS", 128);
MCCL_PARAM(ReportConnectProgress, "REPORT_CONNECT_PROGRESS", 0);
#include <sys/time.h>

// Tests communicator for MUSA P2P connectivity (local ranks only).
// *isAllDirectP2p returns 1 if all local ranks have MUSA P2P connectivity with each other
// and are no further than MCCL_P2P_LEVEL apart.
// *directMode returns 1 if *any* two local ranks are managed by the same process.
// *isAllMusaP2p returns 1 if all local ranks have MUSA P2P connectivity with each other, irrespective of the distance.
mcclResult_t mcclTransportCheckP2pType(struct mcclComm* comm, bool* isAllDirectP2p, bool* directMode,
                                       bool* isAllMusaP2p) {
  bool mcclP2pFlag = true;
  bool directFlag = false;
  bool musaP2pFlag = true;
  for (int i = 0; i < comm->localRanks; ++i) {
    for (int j = i + 1; j < comm->localRanks; ++j) {
      int ipeer = comm->localRankToRank[i];
      int jpeer = comm->localRankToRank[j];
      struct mcclPeerInfo* ipeerInfo = &comm->peerInfo[ipeer];
      struct mcclPeerInfo* jpeerInfo = &comm->peerInfo[jpeer];
      int canConnect = 0;
      int intermediateRank = -1;
      int musaP2p = 0;
      MCCLCHECK(mcclTopoCheckP2p(comm, comm->topo, ipeerInfo->rank, jpeerInfo->rank,
                                 &canConnect, NULL, &intermediateRank, &musaP2p));
      if (!canConnect || intermediateRank != -1) {
        mcclP2pFlag = false;
      }
      if (!musaP2p) {
        musaP2pFlag = false;
      }
      if (ipeerInfo->hostHash == jpeerInfo->hostHash && ipeerInfo->pidHash == jpeerInfo->pidHash) {
        directFlag = true;
      }
      if (!mcclP2pFlag && directFlag && !musaP2pFlag) {
        break;
      }
    }
  }
  *isAllDirectP2p = mcclP2pFlag;
  *directMode = directFlag;
  *isAllMusaP2p = musaP2pFlag;
  INFO(MCCL_INIT, "Check P2P Type isAllDirectP2p %d directMode %d isAllMusaP2p %d",
       *isAllDirectP2p, *directMode, *isAllMusaP2p);
  return mcclSuccess;
}

mcclResult_t mcclTransportP2pSetup(struct mcclComm* comm, struct mcclTopoGraph* graph, int connIndex) {
  // Stream used during transport setup; need for P2P pre-connect + MUSA Graph
  mcclResult_t ret = mcclSuccess;
  struct mcclConnect** data; // Store intermediate send/recvData structs for connect
  struct mcclConnect** recvData = NULL; // Points to entries inside data for given recv connection within a channel
  struct mcclConnect** sendData = NULL; // Points to entries inside data for given send connection within a channel
  int done = 0;
  int maxPeers = mcclParamConnectRoundMaxPeers();

  struct timeval timeStart, timeLast;
  gettimeofday(&timeStart, NULL);
  timeLast = timeStart; // struct copy
  bool timeReported = false;
  musaStream_t hostStream, deviceStream;

  MCCLCHECK(mcclCalloc(&data, maxPeers));
  MCCLCHECKGOTO(mcclCalloc(&recvData, maxPeers), ret, fail);
  MCCLCHECKGOTO(mcclCalloc(&sendData, maxPeers), ret, fail);

  MCCLCHECKGOTO(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->hostStream, /*concurrent=*/false, &hostStream), ret, fail);
  MCCLCHECKGOTO(mcclStrongStreamAcquire(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream), ret, fail);
  // First time initialization
  for (int i=1; i<comm->nRanks; i++) {
    int bootstrapTag = (i<<8) + (graph ? graph->id+1 : 0);
    int recvPeer = (comm->rank - i + comm->nRanks) % comm->nRanks;
    int sendPeer = (comm->rank + i) % comm->nRanks;
    uint64_t recvMask = comm->connectRecv[recvPeer];
    uint64_t sendMask = comm->connectSend[sendPeer];

    // Data[i] contains all mcclConnect information for all send and receive connections with a given send and recv peer
    // This data is packed in the array based on the number of sendChannels and recvChannels connected with these peers
    // The first N entries contain recvData, connection information for recv connections
    // The next M entries contain sendData, connection information for send connections
    // It's not guaranteed that each entry of data has the same number of total or send/recv specific connections
    int p = i-(done+1);
    if (recvMask || sendMask) {
      if (data[p] == NULL) MCCLCHECKGOTO(mcclCalloc(data + p, 2 * MAXCHANNELS), ret, fail);
      else memset(data[p], 0, 2 * MAXCHANNELS * sizeof(struct mcclConnect));
    }
    recvData[p] = data[p];
    int sendChannels = 0, recvChannels = 0;
    int type;
    TIME_START(0);
    for (int c=0; c<MAXCHANNELS; c++) {
      if (recvMask & (1UL<<c)) {
        MCCLCHECKGOTO(selectTransport<0>(comm, graph, recvData[p]+recvChannels++, c, recvPeer, connIndex, &type), ret, fail);
      }
    }
    TIME_STOP(0);
    TIME_START(1);
    sendData[p] = recvData[p]+recvChannels;
    for (int c=0; c<MAXCHANNELS; c++) {
      if (sendMask & (1UL<<c)) {
        MCCLCHECKGOTO(selectTransport<1>(comm, graph, sendData[p]+sendChannels++, c, sendPeer, connIndex, &type), ret, fail);
      }
    }
    TIME_STOP(1);

    TIME_START(2);
    if (sendPeer == recvPeer) {
      if (recvChannels+sendChannels) {
        MCCLCHECKGOTO(bootstrapSend(comm->bootstrap, recvPeer, bootstrapTag, data[p], sizeof(struct mcclConnect)*(recvChannels+sendChannels)), ret, fail);
        MCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, recvPeer, bootstrapTag, data[p], sizeof(struct mcclConnect)*(recvChannels+sendChannels)), ret, fail);
        sendData[p] = data[p];
        recvData[p] = data[p]+sendChannels;
      }
    } else {
      if (recvChannels) MCCLCHECKGOTO(bootstrapSend(comm->bootstrap, recvPeer, bootstrapTag, recvData[p], sizeof(struct mcclConnect)*recvChannels), ret, fail);
      if (sendChannels) MCCLCHECKGOTO(bootstrapSend(comm->bootstrap, sendPeer, bootstrapTag, sendData[p], sizeof(struct mcclConnect)*sendChannels), ret, fail);
      if (sendChannels) MCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, sendPeer, bootstrapTag, sendData[p], sizeof(struct mcclConnect)*sendChannels), ret, fail);
      if (recvChannels) MCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, recvPeer, bootstrapTag, recvData[p], sizeof(struct mcclConnect)*recvChannels), ret, fail);
    }
    TIME_STOP(2);

    if (i-done == maxPeers || i == comm->nRanks-1) {
      // Loop until all channels with all ranks have been connected
      bool allChannelsConnected;
      allChannelsConnected = false;
      while (!allChannelsConnected) {
        allChannelsConnected = true;
        for (int j=done+1; j<=i; j++) {
          int recvPeer = (comm->rank - j + comm->nRanks) % comm->nRanks;
          int sendPeer = (comm->rank + j) % comm->nRanks;
          uint64_t recvMask = comm->connectRecv[recvPeer];
          uint64_t sendMask = comm->connectSend[sendPeer];

          int p = j-(done+1);
          int sendDataOffset = 0;
          int recvDataOffset = 0;
          for (int c=0; c<MAXCHANNELS; c++) {
            TIME_START(3);
            if (sendMask & (1UL<<c)) {
              struct mcclConnector* conn = comm->channels[c].peers[sendPeer]->send + connIndex;
              // This connector hasn't completed connection yet
              if (conn->connected == 0) {
                MCCLCHECKGOTO(conn->transportComm->connect(comm, sendData[p] + sendDataOffset, 1, comm->rank, conn), ret, fail);
                if (ret == mcclSuccess) {
                  conn->connected = 1;
                  /* comm->channels[c].devPeers[sendPeer]->send[connIndex] is a device memory access. */
                  MUSACHECKGOTO(musaMemcpyAsync(&comm->channels[c].devPeersHostPtr[sendPeer]->send[connIndex], &conn->conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice, hostStream), ret, fail);
                } else if (ret == mcclInProgress) {
                  allChannelsConnected = false;
                }
              }
              sendDataOffset++;
            }
            TIME_STOP(3);

            // Start with recv channels
            TIME_START(4);
            if (recvMask & (1UL<<c)) {
              struct mcclConnector* conn = comm->channels[c].peers[recvPeer]->recv + connIndex;
              // This connector hasn't completed connection yet
              if (conn->connected == 0) {
                MCCLCHECKGOTO(conn->transportComm->connect(comm, recvData[p] + recvDataOffset, 1, comm->rank, conn), ret, fail);
                if (ret == mcclSuccess) {
                  conn->connected = 1;
                  /* comm->channels[c].devPeers[recvPeer]->recv[connIndex] is a device memory access. */
                  MUSACHECKGOTO(musaMemcpyAsync(&comm->channels[c].devPeersHostPtr[recvPeer]->recv[connIndex], &conn->conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice, hostStream), ret, fail);
                } else if (ret == mcclInProgress) {
                  allChannelsConnected = false;
                }
              }
              recvDataOffset++;
            }
            TIME_STOP(4);
          }
        }
        if (mcclParamReportConnectProgress() && comm->rank == 0 && done > 0) {
          struct timeval now;
          gettimeofday(&now, NULL);
          if (((now.tv_sec - timeLast.tv_sec) * 1.0 + (now.tv_usec - timeLast.tv_usec) * 1e-6) > 1) {
            float elapsed = (now.tv_sec - timeStart.tv_sec) * 1.0 + (now.tv_usec - timeStart.tv_usec) * 1e-6;
            float remaining = elapsed * (comm->nRanks - done) / done;
            printf("%sP2p connect: %g%% Elapsed %d:%02d Remaining %d:%02d                                       ",
              timeReported ? "\r" : "", done * 100.0 / comm->nRanks, ((int)elapsed) / 60, ((int)elapsed) % 60, ((int)remaining) / 60, ((int)remaining) % 60);
            fflush(stdout);
            timeReported = true;
            timeLast = now; // struct copy;
          }
        }
      }
      done = i;
    }
  }

  {
    struct timeval now;
    gettimeofday(&now, NULL);
    float elapsed = (now.tv_sec - timeStart.tv_sec)*1.0 + (now.tv_usec-timeStart.tv_usec)*1e-6;
    if (elapsed > 1.0) INFO(MCCL_PROFILE, "timings: rank %d nranks %d P2p connect done in %.2f", comm->rank, comm->nRanks, elapsed);
    if (timeReported) {
      printf("\rP2p connect done in %d:%02d                                                                       \n",
             ((int)elapsed)/60, ((int)elapsed)%60);
      fflush(stdout);
    }
  }

  /* We need to sync ranks here since some ranks might run too fast after connection setup
   * and start to destroy the connection after returning from this function; however, the
   * others might still be trying to connect and import the buffer. No sync can lead to invalid
   * shmem/musa buffer. In addition, we also clear all connect masks and free each connectInfo array */
  for (int i = 1; i < comm->nRanks; i++) {
    int bootstrapTag = (i << 8) + (1 << 7) + (graph ? graph->id + 1 : 0);
    int recvPeer = (comm->rank - i + comm->nRanks) % comm->nRanks;
    int sendPeer = (comm->rank + i) % comm->nRanks;

    if (recvPeer != sendPeer) {
      if (comm->connectSend[sendPeer] != 0UL) MCCLCHECKGOTO(bootstrapSend(comm->bootstrap, sendPeer, bootstrapTag, NULL, 0), ret, fail);
      if (comm->connectRecv[recvPeer] != 0UL) MCCLCHECKGOTO(bootstrapSend(comm->bootstrap, recvPeer, bootstrapTag, NULL, 0), ret, fail);
      if (comm->connectSend[sendPeer] != 0UL) MCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, sendPeer, bootstrapTag, NULL, 0), ret, fail);
      if (comm->connectRecv[recvPeer] != 0UL) MCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, recvPeer, bootstrapTag, NULL, 0), ret, fail);
    } else {
      if (comm->connectSend[sendPeer] != 0UL || comm->connectRecv[recvPeer] != 0UL) {
        MCCLCHECKGOTO(bootstrapSend(comm->bootstrap, sendPeer, bootstrapTag, NULL, 0), ret, fail);
        MCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, sendPeer, bootstrapTag, NULL, 0), ret, fail);
      }
    }
    comm->connectRecv[recvPeer] = comm->connectSend[sendPeer] = 0UL;
  }

  TIME_PRINT("P2P Setup/Connect");
exit:
  for(int i=0; i<maxPeers; ++i){
    if(data[i]) free(data[i]);
  }
  free(data);
  if (sendData) free(sendData);
  if (recvData) free(recvData);

  MCCLCHECK(mcclStreamWaitStream(deviceStream, hostStream, comm->sharedRes->scratchEvent));
  MCCLCHECK(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->hostStream, /*concurrent=*/false));
  MCCLCHECK(mcclStrongStreamRelease(mcclMusaGraphNoneForComm(comm), &comm->sharedRes->deviceStream, /*concurrent=*/false));
  return ret;
fail:
  goto exit;
}

extern struct mcclTransport collNetTransport;

// All ranks must participate in collNetSetup call
// We do not MCCLCHECK this call because we would fall back to P2P network in case CollNet setup fails
bool mcclTransportCollNetSetup(struct mcclComm* comm, struct mcclTopoGraph* collNetGraph, struct mcclChannel* channel, int masterRank, int masterPeer, int collNetGraphChannelId, int type, mcclConnect* connect) {
  mcclResult_t ret = mcclSuccess;
  int rank = comm->rank;
  int nranks = comm->nRanks;
  int nMasters = comm->nNodes;
  int isMaster = (rank == masterRank) ? 1 : 0;

  // check if we can connect to collnet, whose root is the nranks-th rank
  struct mcclPeerInfo *myInfo = comm->peerInfo+rank, *peerInfo = comm->peerInfo+nranks;
  peerInfo->rank = nranks;

  if (isMaster && type == collNetSend) {
    TRACE(MCCL_INIT, "CollNet [send] : rank %d collNetRank %d collNetNranks %d received connect from rank %d", rank, comm->node, nMasters, masterPeer);
  }

  // select
  struct mcclChannelPeer* root = channel->peers[nranks];
  // connector index: 0 for recv, 1 for send
  struct mcclConnector* conn = (type == collNetRecv) ? root->recv+type : root->send+type;
  struct mcclTransportComm* transportComm = (type == collNetRecv) ? &(collNetTransport.recv) : &(collNetTransport.send);
  conn->transportComm = transportComm;
  // setup
  struct mcclConnect myConnect = { 0 };
  struct {
    int isMaster;
    mcclConnect connect;
  } *allConnects = NULL;
  mcclConnect *masterConnects = NULL;
  if (isMaster) {
    MCCLCHECK(transportComm->setup(comm, collNetGraph, myInfo, peerInfo, &myConnect, conn, collNetGraphChannelId, type));
  }
  // prepare connect handles
  MCCLCHECK(mcclCalloc(&masterConnects, nMasters));
  if (type == collNetRecv) {  // recv side: AllGather
    // all ranks must participate
    MCCLCHECKGOTO(mcclCalloc(&allConnects, nranks), ret, cleanup);
    allConnects[rank].isMaster = isMaster;
    memcpy(&(allConnects[rank].connect), &myConnect, sizeof(struct mcclConnect));
    MCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allConnects, sizeof(*allConnects)), ret, cleanup);
    // consolidate
    int c = 0;
    for (int r = 0; r < nranks; r++) {
      if (allConnects[r].isMaster) {
        memcpy(masterConnects+c, &(allConnects[r].connect), sizeof(struct mcclConnect));
        c++;
      }
    }
  } else { // send side : copy in connect info received from peer recv master
    if (isMaster) memcpy(masterConnects+comm->node, connect, sizeof(struct mcclConnect));
  }
  // connect
  if (isMaster) {
    MCCLCHECKGOTO(transportComm->connect(comm, masterConnects, nMasters, comm->node, conn), ret, cleanup);
    struct mcclDevChannelPeer* devRoot;
    MUSACHECKGOTO(musaMemcpy(&devRoot, channel->devPeers + nranks, sizeof(struct mcclDevChannelPeer*), musaMemcpyDeviceToHost), ret, cleanup);
    struct mcclConnInfo* devConnInfo = (type == collNetRecv) ? devRoot->recv + type : devRoot->send + type;
    MUSACHECKGOTO(musaMemcpy(devConnInfo, &conn->conn, sizeof(struct mcclConnInfo), musaMemcpyHostToDevice), ret, cleanup);
  }
  if (isMaster && type == collNetRecv) {
    memcpy(connect, masterConnects+comm->node, sizeof(struct mcclConnect));
    TRACE(MCCL_INIT, "CollNet [recv] : rank %d collNetRank %d collNetNranks %d sent connect to rank %d", rank, comm->node, nMasters, masterPeer);
  }
cleanup:
  if (allConnects != NULL) free(allConnects);
  if (masterConnects != NULL) free(masterConnects);
  return ret != mcclSuccess;
}

mcclResult_t mcclTransportCollNetCheck(struct mcclComm* comm, int collNetSetupFail) {
  // AllGather collNet setup results
  int allGatherFailures[MCCL_MAX_LOCAL_RANKS] = {0};
  allGatherFailures[comm->localRank] = collNetSetupFail;
  MCCLCHECK(bootstrapIntraNodeAllGather(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, allGatherFailures, sizeof(int)));
  for (int i=0; i<comm->localRanks; i++) {
    if (allGatherFailures[i] != 0) {
      collNetSetupFail = 1;
      break;
    }
  }
  if (collNetSetupFail) {
    if (comm->localRank == 0) {
      MCCL_ERROR_EVENT(MCCL_DOMAIN_COLLNET,
                       "CollNet setup failed local_rank=%d local_ranks=%d local_failure=%d",
                       comm->localRank, comm->localRanks, collNetSetupFail);
    }
    return mcclSystemError;
  }
  return mcclSuccess;
}

mcclResult_t mcclTransportCollNetFree(struct mcclComm* comm) {
  // Free collNet resources
  for (int r=0; r<comm->nChannels; r++) {
    struct mcclChannel* channel = comm->channels+r;
    struct mcclChannelPeer* peer = channel->peers[comm->nRanks];
    if (peer) {
      if (mcclAtomicRefCountDecrement(&peer->refCount) == 0) {
        for (int b=0; b<MCCL_MAX_CONNS; b++) {
          struct mcclConnector* send = peer->send + b;
          if (send->transportResources && send->transportComm) MCCLCHECK(send->transportComm->free(send));
          send->transportResources = NULL; // avoid double free
        }
        for (int b=0; b<MCCL_MAX_CONNS; b++) {
          struct mcclConnector* recv = peer->recv + b;
          if (recv->transportResources && recv->transportComm) MCCLCHECK(recv->transportComm->free(recv));
          recv->transportResources = NULL; // avoid double free
        }
      }
    }
  }
  return mcclSuccess;
}
