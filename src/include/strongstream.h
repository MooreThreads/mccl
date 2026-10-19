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

#ifndef MCCL_STRONGSTREAM_H_
#define MCCL_STRONGSTREAM_H_

#include "mccl.h"
#include "checks.h"

#include <musa.h>
#include <musa_runtime.h>
#include <stdint.h>

/*
 * Complete graph edge-data support requires all of the following Runtime APIs
 * to be available with compatible semantics:
 *   - musaStreamGetCaptureInfo_v3
 *   - musaGraphAddDependencies_v2
 *   - musaStreamUpdateCaptureDependencies_v2
 *
 * MUSA Runtime 5.2 currently lacks the last exported symbol. Keep the complete
 * MCCL implementation in-tree, but do not introduce an unresolved reference in
 * the default build. Runtime-integrated builds can enable the full path with:
 *   -DMCCL_MUSA_HAS_GRAPH_EDGE_DATA=1
 */
#ifndef MCCL_MUSA_HAS_GRAPH_EDGE_DATA
#define MCCL_MUSA_HAS_GRAPH_EDGE_DATA 0
#endif

#if MCCL_MUSA_HAS_GRAPH_EDGE_DATA && MUSART_VERSION < 40330
#error "MCCL_MUSA_HAS_GRAPH_EDGE_DATA=1 requires MUSA Runtime graph edge-data APIs"
#endif

// mcclMusaContext: wraps a MUSA context with per-context state.
struct mcclMusaContext;

// Get a mcclMusaContext to track the currently active MUSA context.
mcclResult_t mcclMusaContextTrack(struct mcclMusaContext** out);
// Drop reference.
void mcclMusaContextDrop(struct mcclMusaContext* cxt);

/* mcclMusaGraph: Wraps a musaGraph_t so that we can support pre-graph MUSA runtimes
 * easily.
 */
struct mcclMusaGraph {
#if MUSART_VERSION >= 39330
  musaStream_t origin;
  musaGraph_t graph;
  unsigned long long graphId;
  int graphUsageMode;
#endif
};

inline struct mcclMusaGraph mcclMusaGraphNone(int graphUsageMode) {
  struct mcclMusaGraph tmp;
  #if MUSART_VERSION >= 39330
    tmp.origin = nullptr;
    tmp.graph = nullptr;
    tmp.graphId = ULLONG_MAX;
    tmp.graphUsageMode = graphUsageMode;
  #endif
  return tmp;
}

inline bool mcclMusaGraphValid(struct mcclMusaGraph graph) {
  #if MUSART_VERSION >= 39330
    return graph.graphId != ULLONG_MAX;
  #else
    return false;
  #endif
}

inline bool mcclMusaGraphSame(struct mcclMusaGraph a, struct mcclMusaGraph b) {
  #if MUSART_VERSION >= 39330
    return a.graphId == b.graphId;
  #else
    return true;
  #endif
}

mcclResult_t mcclMusaGetCapturingGraph(
  struct mcclMusaGraph* graph, musaStream_t stream, int graphUsageMode
);
mcclResult_t mcclMusaGraphAddDestructor(struct mcclMusaGraph graph, musaHostFn_t fn, void* arg);

/* mcclStrongStream: An abstraction over MUSA streams that do not lose their
 * identity while being captured. Regular streams have the deficiency that the
 * captured form of a stream in one graph launch has no relation to the
 * uncaptured stream or to the captured form in other graph launches. This makes
 * streams unfit for the use of serializing access to a persistent resource.
 * Strong streams have been introduced to address this need.
 *
 * All updates to a strong stream must be enclosed by a Acquire/Release pair.
 *
 * Acquire retrieves a "work" stream (musaStream_t) which may be used to add
 * work.
 *
 * Release publishes the work streams work into the strong stream. The Release
 * must be issued by the same thread that did the Acquire.
 */
struct mcclStrongStream;

mcclResult_t mcclStrongStreamConstruct(struct mcclStrongStream* ss);
mcclResult_t mcclStrongStreamDestruct(struct mcclStrongStream* ss);

// Acquire the strong stream. Upon return `*workStream` will be usable to add work.
// `concurrent` indicates if other threads may be using the strong stream.
mcclResult_t mcclStrongStreamAcquire(
  struct mcclMusaGraph graph, struct mcclStrongStream* ss, bool concurrent, musaStream_t* workStream
);

// Get the workStream for an already acquired strong stream.
// `concurrent` indicates if other threads may be using the strong stream.
mcclResult_t mcclStrongStreamAcquiredWorkStream(
  struct mcclMusaGraph graph, struct mcclStrongStream* ss, bool concurrent, musaStream_t* workStream
);

// Release of the strong stream.
// `concurrent` indicates if other threads may be using the strong stream.
mcclResult_t mcclStrongStreamRelease(struct mcclMusaGraph graph, struct mcclStrongStream* ss, bool concurrent);

mcclResult_t mcclStreamWaitStream(
  musaStream_t a, musaStream_t b, musaEvent_t scratchEvent
);

// Like musaStreamWaitEvent except `e` must be strictly ahead of everything in `s`.
mcclResult_t mcclStreamAdvanceToEvent(struct mcclMusaGraph g, musaStream_t s, musaEvent_t e);

// Synchrnoization does not need the strong stream to be acquired.
mcclResult_t mcclStrongStreamSynchronize(struct mcclStrongStream* ss);

////////////////////////////////////////////////////////////////////////////////

struct mcclStrongStreamCapture; // internal to mcclStrongStream

struct mcclStrongStream {
  // The stream to use for non-captured work.
  musaStream_t liveStream;
  void* liveAcquiredBy;
#if MUSART_VERSION >= 39330
  // This stream ever appeared in a graph capture.
  bool everCaptured;
  pthread_mutex_t lock;
  struct mcclStrongStreamCapture* captureHead;
  // The event used to establish order between graphs and streams. During acquire
  // this event is waited on, during release it is recorded to.
  musaEvent_t serialEvent;
#endif
};

struct mcclMusaContext {
  struct mcclMusaContext* next;
  MUcontext hcontext;
  int refCount;
  struct mcclStrongStream launchOrder;
};

#endif
