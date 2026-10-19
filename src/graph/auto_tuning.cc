/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "auto_tuning.h"
#include <algorithm>
#include <limits.h>

namespace mcclTuning {
/*
 * Planner policy overview (call sites remain in init.cc / enqueue.cc):
 *
 * Capacity and work geometry are separate. SIMPLE capacity is MCCL_BUFFSIZE
 * (default 4 MiB); a physical FIFO slot is capacity / MCCL_STEPS. Thus a
 * 20 MiB buffer has eight 2.5 MiB slots. Work chunk caps do not resize this
 * buffer or change the FIFO slot count. P2P physical steps additionally obey
 * transport parameters and shared-communicator capacity limits.
 *
 * Automatic work-step selection requires the communicator-wide bandwidth
 * profile: homogeneous mp_31, >1 rank, all ranks MTLink-capable, and either
 * one node or minimum reported NET bandwidth >= 40 GB/s. Without it,
 * simpleWorkStep() preserves the supplied physical step. The API/topology
 * caps below are independent of that profile and must remain in force.
 *
 * API / path                       Single node           Multiple nodes
 * AllReduce/AllGather/ReduceScatter Physical SIMPLE step  Physical SIMPLE step
 * Broadcast/Reduce                 Size-selected step    Chunk <= 512 KiB
 * Gather (tagged P2P)               Physical P2P step     Step/chunk <= 256 KiB
 * Scatter / generic SendRecv P2P    Physical P2P step     Physical P2P step
 * AllToAll (tagged P2P)             Physical P2P step     4x step threshold
 *
 * Native step selection above is for SIMPLE/RING; Broadcast/Reduce's final
 * SIMPLE chunk cap is applied by rootCollectiveChunk(), which also adjusts
 * the proxy step when needed. Multi-node Gather caps both NET peers and
 * local peers in that communicator. Never apply these root-pipeline caps to
 * single-node Gather/Broadcast/Reduce. Gather retains the physical step;
 * native Broadcast/Reduce use the legacy step below 16 physical steps of
 * per-channel work and the physical step above it. Their caller supplies
 * the already-partitioned work size; do not use total API bytes as that size.
 * A 512 KiB step is the 4 MiB default's step, not a universal buffer limit.
 *
 * With automatic P2P tuning, multi-node AllToAll retains the physical step
 * only when selectionBytes >= 4 * physicalStep; below that it uses the legacy
 * step. Single-node AllToAll keeps the physical P2P step for all sizes.
 * NET work chunks may shrink further for small messages. Explicit chunk
 * overrides still obey physical-slot, NET-step and multi-node Gather caps.
 * LL/LL128 and other native algorithms retain their caller-side rules.
 *
 * Channel policy is separate from work chunking: the communicator pool and
 * per-peer capability bound planner width. Multi-node Gather caps width at
 * 1 for 2 nodes / 16 ranks, otherwise 2. Scatter uses up to 4 channels (8 on
 * the guarded mp_32 local path); dense AllToAll uses up to 4 (8 on positive
 * NET bandwidth < 40 GB/s). Generic P2P retains its capability-based width.
 * Scatter segmentation is ~16 MiB per segment, at most 32, only on the
 * non-mp_32 single-node path; multi-node and guarded mp_32 local use one.
 * These channel/segmentation rules do not change FIFO capacity or imply
 * that every API implemented via Send/Recv inherits an explicit API tag.
 * Dedicated R0 SIMPLE SendRecv on the calibrated two-node mp_31, 20 MiB
 * path may coalesce four slots after registration eligibility is known.
 * p2pSendRecvGeometry() owns that choice; the physical stride stays unchanged.
 */
bool bandwidthProfile(int minCompCap, int maxCompCap, int nodes, int ranks,
                      bool allRanksMtlink, float minNetBw) {
  // mcclMusaCompCap uses major*10+minor; __MUSA_ARCH__ uses 310 instead.
  return minCompCap == 31 && maxCompCap == 31 && ranks > 1 && nodes > 0 &&
         allRanksMtlink &&
         (nodes == 1 || minNetBw >= 40.0f);
}

static constexpr int mp32CollectiveChannels = 42;

int collectiveChannelTarget(int minCompCap, int maxCompCap, int nodes, int ranks,
                            bool allRanksMtlink, bool explicitChannels,
                            int minMultiProcessorCount) {
  // 2026-11-11 S6000 8-rank calibration. Do not extrapolate this width to
  // mixed architectures, partial/PCI topologies, or multi-node collectives.
  if (explicitChannels || minCompCap != 32 || maxCompCap != 32 ||
      nodes != 1 || ranks != 8 || !allRanksMtlink || minMultiProcessorCount <= 0)
    return 0;
  // Some eligible kernels allow only one resident block per MP. Keep the
  // calibrated grid within every rank's MP count to avoid another scheduling
  // wave on smaller ranks, without extrapolating beyond 42 channels.
  return std::min(mp32CollectiveChannels, minMultiProcessorCount);
}

int collectiveChannelPool(int baseline, int target, int limit) {
  // Automatic growth may never bypass physical, user or parent capacity.
  // Retain capacity for APIs whose calibrated width remains faster than the
  // MP-bounded width. The planner applies it to eligible native collective
  // work; P2P APIs keep their separate channel strategy.
  int poolTarget = target > 0 ? std::max(target, mp32CollectiveChannels) : 0;
  return std::min(limit, std::max(baseline, poolTarget));
}

int collectiveWorkChannels(int baseline, int pool, int target, bool eligible,
                           size_t bytes, bool limitToMPs) {
  // Below the measured 4 MiB region keep the original channel budget; the
  // caller still applies its existing thread/work thresholds afterwards.
  if (!eligible || target <= 0 || bytes < (size_t(4) << 20))
    return std::min(baseline, pool);
  return std::min(limitToMPs ? target : mp32CollectiveChannels, pool);
}

int simpleBuffer(int64_t requested) {
  if (requested == -2) return DefaultSimpleBuffer;
  return requested > 0 && requested <= INT_MAX ? int(requested) : 0;
}

int p2pBufferChunk(Topology topo, bool allMtlink, int simpleBytes, int steps,
                   int64_t netChunk, int64_t mtlChunk, int64_t pciChunk,
                   bool explicitNet, int sharedLimit) {
  if (steps <= 0 || simpleBytes < steps) return 0;
  const int capacity = simpleBytes / steps;
  int64_t requested = topo.nodes > 1 ? netChunk : (allMtlink ? mtlChunk : pciChunk);
  if (topo.nodes > 1 && topo.netBw >= 40.0f && !explicitNet) requested = capacity;
  if (requested <= 0) return 0;
  requested = std::min<int64_t>(requested, capacity);
  if (sharedLimit > 0) requested = std::min<int64_t>(requested, sharedLimit);
  return int(requested);
}

int resolveMaxP2pPeers(int nRanks, int64_t requested) {
  return requested < 1 || requested > nRanks ? nRanks : int(requested);
}

int netPeerChannels(int nRanks, int maxPeers, int pool, int netCountByBw) {
  const int peerBudget = resolveMaxP2pPeers(nRanks, maxPeers);
  int nChannelsMax = 2;
  while (int64_t(nChannelsMax) * peerBudget > int64_t(pool) * 4 && nChannelsMax > 1)
    nChannelsMax /= 2;
  return std::max(netCountByBw, nChannelsMax);
}

int p2pPoolFloor(Topology topo) {
  return topo.nodes == 1 || (topo.netBw > 0.0f && topo.netBw < 40.0f) ? 8 : 0;
}

Channels p2pChannels(Topology topo, int pool, int perPeer, bool gather,
                     bool scatter, bool denseAllToAll, int maxThreads,
                     bool mp32Local, int maxPeers) {
  // A communicator's actual channel pool has already been bounded/rounded.
  Channels out = {perPeer, perPeer, topo.nodes > 1 ? maxThreads : 512, "p2p-generic"};
  const int peerBudget =
      topo.nodes > 1 && maxPeers > 0 && maxPeers < topo.ranks ? maxPeers : topo.ranks;
  while (int64_t(out.minimum) * peerBudget > pool && out.minimum > 1) out.minimum /= 2;
  if (mp32Local && (scatter || denseAllToAll))
    out.threads = std::max(out.threads, std::min(640, maxThreads));
  if (gather && topo.nodes > 1) {
    const int cap = topo.nodes == 2 && topo.ranks == 16 ? 1 : 2;
    out.maximum = std::min(out.maximum, cap);
    out.minimum = std::min(out.minimum, out.maximum);
    out.rule = cap == 1 ? "gather-2n16r" : "gather-net";
  }
  if (scatter) {
    out.minimum = out.maximum = std::min(out.maximum, mp32Local ? 8 : 4);
    out.rule = "scatter-fanout";
  }
  if (denseAllToAll) {
    const int cap = topo.nodes > 1 && topo.netBw > 0.0f && topo.netBw < 40.0f ? 8 : 4;
    out.minimum = out.maximum = std::min(out.maximum, cap);
    out.rule = cap == 8 ? "alltoall-lowbw" : "alltoall-dense";
  }
  return out;
}

int sendRecvWorkChannels(int baseline, int maximum, size_t directionBytes) {
  if (directionBytes < (4u << 20) || directionBytes > (256u << 20)) return baseline;
  return std::max(baseline, std::min(maximum, 8));
}

int scatterSegments(int nodes, size_t peerBytes, bool mp32Local, bool mp31Local20MiB) {
  if (mp32Local || nodes != 1 || peerBytes == 0) return 1;
  const bool coarse = mp31Local20MiB && peerBytes > (16u << 20) && peerBytes <= (1u << 30);
  const size_t segmentBytes = size_t(coarse ? 256 : 16) << 20;
  // Avoid overflow in both ceil division and conversion to int.
  return int(std::min<size_t>(32, 1 + (peerBytes - 1) / segmentBytes));
}

int simpleWorkStep(bool automatic, bool bandwidthOperation, size_t bytes,
                   int channels, int physicalStep, int steps,
                   int thresholdMultiplier) {
  if (!automatic || physicalStep <= 0 || steps <= 0) return physicalStep;
  const int legacy = std::min(physicalStep, DefaultSimpleBuffer / steps);
  // `steps` describes the pipeline slot count. The automatic bandwidth
  // threshold is an independent policy input, not a reuse of that count.
  if (bandwidthOperation && channels > 0 &&
      bytes / size_t(channels) >=
          size_t(physicalStep) * size_t(thresholdMultiplier)) {
    return physicalStep;
  }
  return legacy;
}

Chunk p2pChunk(Topology topo, Api api, bool simple, bool network,
               bool automatic, int64_t bytes, int physicalStep,
               int64_t requestedChunk, int steps, size_t tuningBytes) {
  Chunk out = {physicalStep, physicalStep, "p2p-default"};
  if (physicalStep <= 0) return {physicalStep, 0, "invalid-step"};
  if (simple && requestedChunk == 0) {
    // Local Gather retains the physical SIMPLE step for large buffers.
    // Multi-node Gather keeps its separate 256 KiB pipeline cap below.
    const bool bandwidthOperation = api != Api::Gather || topo.nodes == 1;
    const int thresholdMultiplier = api == Api::AllToAll && topo.nodes > 1
        ? AllToAllSmallChunkThresholdMultiplier : AutoSimpleThresholdMultiplier;
    const size_t selectionBytes = std::max(bytes > 0 ? size_t(bytes) : size_t(0), tuningBytes);
    out.step = simpleWorkStep(automatic, bandwidthOperation, selectionBytes,
                              1, physicalStep, steps, thresholdMultiplier);
    if (automatic) out.rule = out.step == physicalStep ? "p2p-bandwidth" : "p2p-latency";
  }
  if (simple && topo.nodes > 1 && api == Api::Gather) {
    out.step = std::min(out.step, GatherChunkLimit);
    out.rule = "gather-pipeline";
  }
  int64_t chunk = out.step;
  if (requestedChunk != 0) {
    if (requestedChunk < 0) return {out.step, 0, "invalid-override"};
    chunk = requestedChunk;
    out.rule = "explicit-chunk";
  } else if (network) {
    if (simple && bytes < out.step) chunk /= 4;
    else if (bytes < int64_t(8) * out.step) chunk /= 2;
  }
  // This stage selects a one-slot SIMPLE chunk. Only the separately guarded
  // p2pSendRecvGeometry() may later coalesce adjacent dedicated FIFO slots.
  if (simple) chunk = std::min<int64_t>(chunk, physicalStep);
  if (simple && network) chunk = std::min<int64_t>(chunk, out.step);
  if (simple && topo.nodes > 1 && api == Api::Gather) {
    chunk = std::min<int64_t>(chunk, GatherChunkLimit);
    out.rule = "gather-pipeline";
  }
  out.bytes = chunk > 0 && chunk <= INT_MAX ? int(chunk) : 0;
  return out;
}

P2pGeometry p2pSendRecvGeometry(Topology topo, int musaArch,
                               int minCompCap, int maxCompCap,
                               bool explicitChunk, bool eligible,
                               int64_t bytes, int simpleBytes, int steps,
                               int workStep, int chunkBytes) {
  P2pGeometry out = {chunkBytes, 1, 1, "p2p-single-step"};
  // Preserve the measured scope. Smaller work steps, registered/direct work,
  // shared allocation and other protocols/APIs keep the original geometry.
  // Both endpoints must use the same device specialization. Checking only
  // this rank would let a mixed MP31/MP32 communicator choose 4/1 steps.
  // Explicit NET chunk settings are user limits and must not be enlarged by
  // a post-planner coalescing policy.
  if (!eligible || explicitChunk || minCompCap != 31 || maxCompCap != 31 ||
      topo.nodes != 2 || musaArch < 310 || musaArch >= 320 ||
      bytes < (int64_t(64) << 20) || simpleBytes != (20 << 20) || steps != 8 ||
      workStep != simpleBytes / steps || chunkBytes != workStep) return out;
  static_assert(8 % SendRecvCoalescedSteps == 0 &&
                8 / SendRecvCoalescedSteps >= 2, "Invalid SendRecv FIFO geometry");
  return {chunkBytes * SendRecvCoalescedSteps, SendRecvCoalescedSteps,
          SendRecvCoalescedSteps, "sendrecv-mp31-2n-step4"};
}

Chunk rootCollectiveChunk(int nodes, bool rootCollective, bool simple,
                          int chunk, int chunkSteps, int proxyStep) {
  Chunk out = {proxyStep, chunk, "native-default"};
  if (nodes > 1 && rootCollective && simple) {
    out.bytes = std::min(chunk, RootChunkLimit);
    if (out.bytes != chunk && chunkSteps > 0) out.step = out.bytes / chunkSteps;
    out.rule = "root-net-pipeline";
  }
  return out;
}
} // namespace mcclTuning
