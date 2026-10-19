/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef MCCL_AUTO_TUNING_H_
#define MCCL_AUTO_TUNING_H_

// Host-only policy: no communicator, transport, environment or MUSA dependency.
// Callers retain allocation, capability checks and work/proxy construction.
#include <stddef.h>
#include <stdint.h>

namespace mcclTuning {
constexpr int DefaultSimpleBuffer = 4 << 20;
constexpr int RootChunkLimit = 1 << 19;
// A multi-node Gather fans several NET senders into one root endpoint.
// Keep its work step and chunk below the historical 512 KiB root cap.
constexpr int GatherChunkLimit = 1 << 18;
// General default: physical SIMPLE step for native/non-AllToAll P2P paths.
// Native Broadcast/Reduce opt into a separate per-channel threshold below;
// Multi-node AllToAll retains its historical 4x P2P small-message threshold;
// single-node AllToAll keeps the physical P2P step.
constexpr int AutoSimpleThresholdMultiplier = 0;
// Native root collectives need enough per-channel work to amortize a large step.
constexpr int RootSmallChunkThresholdMultiplier = 16;
constexpr int AllToAllSmallChunkThresholdMultiplier = 4;
// The matching device specialization is checked at the planner call site.
constexpr int SendRecvCoalescedSteps = 4;

enum class Api { Generic, Gather, Scatter, AllToAll };
struct Topology {
  int nodes;
  int ranks;
  float netBw;
};
struct Channels {
  int minimum;
  int maximum;
  int threads;
  const char* rule;
};
struct Chunk {
  int step;
  int bytes;
  const char* rule;
};
struct P2pGeometry {
  int bytes;
  int chunkSteps;
  int sliceSteps;
  const char* rule;
};

// All inputs here must be communicator-wide agreements, not local topology.
bool bandwidthProfile(int minCompCap, int maxCompCap, int nodes, int ranks,
                      bool allRanksMtlink, float minNetBw);
// Calibrated collective width, separate from the mp_31 work-step profile.
// MP-bounded target; inputs must be agreed across ranks.
// Zero means use the existing policy.
int collectiveChannelTarget(int minCompCap, int maxCompCap, int nodes, int ranks,
                            bool allRanksMtlink, bool explicitChannels,
                            int minMultiProcessorCount);
int collectiveChannelPool(int baseline, int target, int limit);
int collectiveWorkChannels(int baseline, int pool, int target, bool eligible,
                           size_t bytes, bool limitToMPs = true);
int simpleBuffer(int64_t requested);
int p2pBufferChunk(Topology topo, bool allMtlink, int simpleBytes, int steps,
                   int64_t netChunk, int64_t mtlChunk, int64_t pciChunk,
                   bool explicitNet, int sharedLimit);
int resolveMaxP2pPeers(int nRanks, int64_t requested);
int netPeerChannels(int nRanks, int maxPeers, int pool, int netCountByBw);
int p2pPoolFloor(Topology topo);
Channels p2pChannels(Topology topo, int pool, int perPeer, bool gather,
                     bool scatter, bool denseAllToAll, int maxThreads,
                     bool mp32Local = false, int maxPeers = 0);
int sendRecvWorkChannels(int baseline, int maximum, size_t directionBytes);
int scatterSegments(int nodes, size_t peerBytes, bool mp32Local = false,
                    bool mp31Local20MiB = false);
int simpleWorkStep(bool automatic, bool bandwidthOperation, size_t bytes,
                   int channels, int physicalStep, int steps,
                   int thresholdMultiplier = AutoSimpleThresholdMultiplier);
Chunk p2pChunk(Topology topo, Api api, bool simple, bool network,
               bool automatic, int64_t bytes, int physicalStep,
               int64_t requestedChunk, int steps, size_t tuningBytes = 0);
// Apply after protocol, API, registration and dedicated-buffer eligibility is
// known. A larger logical chunk must never change the physical FIFO stride.
P2pGeometry p2pSendRecvGeometry(Topology topo, int musaArch,
                               int minCompCap, int maxCompCap,
                               bool explicitChunk, bool eligible,
                               int64_t bytes, int simpleBytes, int steps,
                               int workStep, int chunkBytes);
Chunk rootCollectiveChunk(int nodes, bool rootCollective, bool simple,
                          int chunk, int chunkSteps, int proxyStep);
} // namespace mcclTuning
#endif
