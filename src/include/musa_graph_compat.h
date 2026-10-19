/* Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef MCCL_MUSA_GRAPH_COMPAT_H_
#define MCCL_MUSA_GRAPH_COMPAT_H_

#include <musa_runtime.h>

/*
 * Use the explicit versioned graph capture symbols when the installed runtime
 * headers provide them; keep the legacy plain-name calls otherwise.
 *
 * The default build keeps the pre-edge-data behavior: query and update
 * dependencies without annotated edge data. MCCL_MUSA_HAS_GRAPH_EDGE_DATA=1
 * builds keep using their own explicit versioned calls in strongstream.cc.
 */
#if (MUSART_VERSION / 10000) <= 5
#define MCCL_MUSA_GRAPH_CAPTURE_V3 0
#else
#define MCCL_MUSA_GRAPH_CAPTURE_V3 1
#endif

static inline musaError_t mcclStreamGetCaptureInfo(
    musaStream_t stream, musaStreamCaptureStatus* captureStatus,
    unsigned long long* id, musaGraph_t* graph,
    const musaGraphNode_t** dependencies, size_t* numDependencies) {
#if MCCL_MUSA_GRAPH_CAPTURE_V3
  return musaStreamGetCaptureInfo_v3(
      stream, captureStatus, id, graph, dependencies, nullptr, numDependencies);
#else
  return musaStreamGetCaptureInfo(
      stream, captureStatus, id, graph, dependencies, numDependencies);
#endif
}

static inline musaError_t mcclStreamUpdateCaptureDependencies(
    musaStream_t stream, musaGraphNode_t* dependencies, size_t numDependencies,
    unsigned int flags) {
#if MCCL_MUSA_GRAPH_CAPTURE_V3
  return musaStreamUpdateCaptureDependencies_v2(
      stream, dependencies, nullptr, numDependencies, flags);
#else
  return musaStreamUpdateCaptureDependencies(
      stream, dependencies, numDependencies, flags);
#endif
}

static inline musaError_t mcclGraphAddDependencies(
    musaGraph_t graph, const musaGraphNode_t* from, const musaGraphNode_t* to,
    size_t numDependencies) {
#if MCCL_MUSA_GRAPH_CAPTURE_V3
  return musaGraphAddDependencies_v2(graph, from, to, nullptr, numDependencies);
#else
  return musaGraphAddDependencies(graph, from, to, numDependencies);
#endif
}

#endif
