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

#include "strongstream.h"
#include "fake_wa.h"
#include "musawrap.h"
#include "musa_graph_compat.h"
#include "checks.h"
#include "param.h"
#include <mutex>

#if MCCL_MUSA_HAS_GRAPH_EDGE_DATA
/*
 * Runtime 5.2 exposes the expected API metadata but omits both the public
 * declaration and exported symbol. Keep the expected ABI visible only in the
 * explicitly enabled full-feature build. A future Runtime declaration with the
 * same signature is a compatible redeclaration.
 */
extern "C" musaError_t MUSARTAPI musaStreamGetCaptureInfo_v3(
  musaStream_t stream, musaStreamCaptureStatus* captureStatus_out,
  unsigned long long* id_out, musaGraph_t* graph_out,
  const musaGraphNode_t** dependencies_out,
  const musaGraphEdgeData** edgeData_out, size_t* numDependencies_out
);
extern "C" musaError_t MUSARTAPI musaStreamUpdateCaptureDependencies_v2(
  musaStream_t stream, musaGraphNode_t* dependencies,
  const musaGraphEdgeData* dependencyData, size_t numDependencies,
  unsigned int flags
);
extern "C" musaError_t MUSARTAPI musaGraphAddDependencies_v2(
  musaGraph_t graph, const musaGraphNode_t* from, const musaGraphNode_t* to,
  const musaGraphEdgeData* edgeData, size_t numDependencies
);
#endif

// Tracks the captured work a given graph captured identified by its graph id.
struct mcclStrongStreamCapture {
  struct mcclStrongStreamCapture* next;
  musaGraph_t graph;
  unsigned long long graphId;
  musaStream_t captureStream;
  void* acquiredBy;
};

////////////////////////////////////////////////////////////////////////////////

static mcclMusaContext* cxtListHead = nullptr;
static std::mutex cxtListMutex;

mcclResult_t mcclMusaContextTrack(struct mcclMusaContext** out) {
  if (!out) return mcclInvalidArgument;
  mcclResult_t result = mcclSuccess;
  MUcontext hcontext;
  MUCHECK(muCtxGetCurrent(&hcontext));

  std::lock_guard<std::mutex> lock(cxtListMutex);
  struct mcclMusaContext* p = cxtListHead;
  while (1) {
    if (p == nullptr) {
      p = (struct mcclMusaContext*)calloc(1, sizeof(struct mcclMusaContext));
      if (p == nullptr) {
        result = mcclSystemError;
        break;
      }
      p->refCount = 1;
      p->hcontext = hcontext;
      MCCLCHECKGOTO(mcclStrongStreamConstruct(&p->launchOrder), result, leave);
      p->next = cxtListHead;
      cxtListHead = p;
      break;
    }
    if (p->hcontext == hcontext) {
      p->refCount += 1;
      break;
    }
    p = p->next;
  }
leave:
  if (result != mcclSuccess && p != nullptr) free(p);
  *out = (result == mcclSuccess) ? p : nullptr;
  return result;
}

void mcclMusaContextDrop(struct mcclMusaContext* cxt) {
  std::lock_guard<std::mutex> lock(cxtListMutex);
  if (0 == --cxt->refCount) {
    struct mcclMusaContext** pp = &cxtListHead;
    while (*pp != cxt) pp = &(*pp)->next;
    *pp = cxt->next; // remove from list
    // Destroy resources held in cxt
    mcclStrongStreamDestruct(&cxt->launchOrder);
    free(cxt);
  }
}

////////////////////////////////////////////////////////////////////////////////

mcclResult_t mcclMusaGetCapturingGraph(
    struct mcclMusaGraph* graph, musaStream_t stream, int graphUsageMode
  ) {
  #if MUSART_VERSION >= 38300 // musaStreamGetCaptureInfo
    int driver;
    MCCLCHECK(mcclMusaDriverVersion(&driver));
    if (MUSART_VERSION < 39330 || driver < 11030) {
      musaStreamCaptureStatus status;
      MUSACHECK(mcclStreamGetCaptureInfo(stream, &status, nullptr, nullptr, nullptr, nullptr));
      #if MUSART_VERSION >= 39330
        graph->origin = nullptr;
        graph->graph = nullptr;
        graph->graphId = ULLONG_MAX;
        graph->graphUsageMode = graphUsageMode;
      #endif
      if (status != musaStreamCaptureStatusNone) {
        WARN("MCCL cannot be captured in a graph if either it wasn't built with MUSA runtime >= 11.3 or if the installed MUSA driver < R465.");
        return mcclInvalidUsage;
      }
    } else {
      #if MUSART_VERSION >= 39330
        musaStreamCaptureStatus status;
        #if MCCL_MUSA_HAS_GRAPH_EDGE_DATA
        MUSACHECK(musaStreamGetCaptureInfo_v3(stream, &status, &graph->graphId, &graph->graph, nullptr, nullptr, nullptr));
        #else
        MUSACHECK(mcclStreamGetCaptureInfo(stream, &status, &graph->graphId, &graph->graph, nullptr, nullptr));
        #endif
        if (status != musaStreamCaptureStatusActive) {
          graph->origin = nullptr;
          graph->graph = nullptr;
          graph->graphId = ULLONG_MAX;
        } else {
          graph->origin = stream;
        }
        graph->graphUsageMode = graphUsageMode;
      #endif
    }
  #endif
  return mcclSuccess;
}

mcclResult_t mcclMusaGraphAddDestructor(struct mcclMusaGraph graph, musaHostFn_t fn, void* arg) {
  #if MUSART_VERSION >= 39330
    musaUserObject_t object;
    MUSACHECK(musaUserObjectCreate(
      &object, arg, fn, /*initialRefcount=*/1, musaUserObjectNoDestructorSync
    ));
    // Hand over ownership to MUSA Graph
    MUSACHECK(musaGraphRetainUserObject(graph.graph, object, 1, musaGraphUserObjectMove));
    return mcclSuccess;
  #else
    return mcclInvalidUsage;
  #endif
}

////////////////////////////////////////////////////////////////////////////////

mcclResult_t mcclStrongStreamConstruct(struct mcclStrongStream* ss) {
  mcclResult_t ret = mcclSuccess;
  bool lockInitialized = false;
  ss->liveStream = nullptr;
  ss->liveAcquiredBy = nullptr;
  #if MUSART_VERSION >= 39330
    ss->serialEvent = nullptr;
  #endif
  MUSACHECKGOTO(musaStreamCreateWithFlags(&ss->liveStream, musaStreamNonBlocking), ret, fail);
  #if MUSART_VERSION >= 39330
    ss->everCaptured = false;
    ss->captureHead = nullptr;
    if (pthread_mutex_init(&ss->lock, nullptr) != 0) {
      ret = mcclSystemError;
      goto fail;
    }
    lockInitialized = true;
    MUSACHECKGOTO(musaEventCreateWithFlags(&ss->serialEvent, musaEventDisableTiming), ret, fail);
  #endif
  return mcclSuccess;
fail:
  if (ss->liveStream) {
    musaStreamDestroy(ss->liveStream);
    ss->liveStream = nullptr;
  }
  #if MUSART_VERSION >= 39330
    if (ss->serialEvent) {
      musaEventDestroy(ss->serialEvent);
      ss->serialEvent = nullptr;
    }
    if (lockInitialized) {
      pthread_mutex_destroy(&ss->lock);
    }
  #endif
  return ret;
}

mcclResult_t mcclStrongStreamDestruct(struct mcclStrongStream* ss) {
  MUSACHECK(musaStreamDestroy(ss->liveStream));
  #if MUSART_VERSION >= 39330
    struct mcclStrongStreamCapture* cap = ss->captureHead;
    while (cap) {
      struct mcclStrongStreamCapture* next = cap->next;
      MUSACHECK(musaStreamDestroy(cap->captureStream));
      free(cap);
      cap = next;
    }
    MUSACHECK(musaEventDestroy(ss->serialEvent));
    pthread_mutex_destroy(&ss->lock);
  #endif
  return mcclSuccess;
}

MCCL_PARAM(LaunchRaceFatal, "LAUNCH_RACE_FATAL", 1);
constexpr char const* launchRaceFatalMsg = "Fatal: host threads racing to launch MCCL on same device.";

static __thread char threadIdMarker;
static void* localThreadId() { return &threadIdMarker; }

struct mcclCaptureDeps {
  musaGraphNode_t const* nodes;
  musaGraphEdgeData const* edgeData;
  size_t count;
};

static mcclResult_t mcclGetCaptureDeps(musaStream_t stream, struct mcclCaptureDeps* deps) {
  musaStreamCaptureStatus status;
  deps->nodes = nullptr;
  deps->edgeData = nullptr;
  deps->count = 0;

  #if MCCL_MUSA_HAS_GRAPH_EDGE_DATA
    musaError_t res = musaStreamGetCaptureInfo_v3(
        stream, &status, nullptr, nullptr, &deps->nodes, nullptr, &deps->count);
    if (res == musaErrorLossyQuery) {
      MUSACHECK(musaStreamGetCaptureInfo_v3(
          stream, &status, nullptr, nullptr, &deps->nodes, &deps->edgeData, &deps->count));
      return mcclSuccess;
    }
    MUSACHECK(res);
  #elif MUSART_VERSION >= 39330
    musaError_t res = mcclStreamGetCaptureInfo(
        stream, &status, nullptr, nullptr, &deps->nodes, &deps->count);
    #if MUSART_VERSION >= 40330
    if (res == musaErrorLossyQuery) {
      WARN("MUSA graph capture dependencies contain edge data, but MCCL was built without MCCL_MUSA_HAS_GRAPH_EDGE_DATA=1");
      return mcclInvalidUsage;
    }
    #endif
    MUSACHECK(res);
  #endif
  return mcclSuccess;
}

mcclResult_t mcclStrongStreamAcquire(
   struct mcclMusaGraph graph, struct mcclStrongStream* ss, bool concurrent,
   musaStream_t* workStream
  ) {
  #if MUSART_VERSION >= 39330
    bool mixing = graph.graphUsageMode == 2;
    if (graph.graphId == ULLONG_MAX) {
      *workStream = ss->liveStream;
      ss->liveAcquiredBy = localThreadId();
      if (mixing && __atomic_load_n(&ss->everCaptured, __ATOMIC_RELAXED)) {
        MUSACHECK(musaStreamWaitEvent(ss->liveStream, ss->serialEvent, 0));
      }
    } else {
      bool firstCapture = !ss->everCaptured;
      __atomic_store_n(&ss->everCaptured, true, __ATOMIC_RELAXED);

      mcclResult_t ret = mcclSuccess;
      if (concurrent) pthread_mutex_lock(&ss->lock);

      // Look for capture in our list of active captures.
      struct mcclStrongStreamCapture** pcap = &ss->captureHead;
      struct mcclStrongStreamCapture* cap;
      struct mcclStrongStreamCapture* spare = nullptr;
      bool capInserted = false;
      while (*pcap != nullptr) {
        cap = *pcap;
        if (cap->graphId == graph.graphId) { // Capture node already exists.
          *workStream = cap->captureStream;
          cap->acquiredBy = localThreadId();
          if (concurrent) pthread_mutex_unlock(&ss->lock);
          return mcclSuccess;
        } else {
          musaStreamCaptureStatus status;
          MUSACHECKGOTO(musaStreamIsCapturing(cap->captureStream, &status), ret, do_unlock);
          if (status == musaStreamCaptureStatusActive) {
            pcap = &cap->next; // Active capture doesn't match, on to next.
          } else { // Capture no longer active
            *pcap = cap->next; // Remove from current list
            if (spare == nullptr) { // Keep one spare to reuse below.
              spare = cap;
            } else {
              musaStreamDestroy(cap->captureStream);
              free(cap);
            }
          }
        }
      }
      // No matching capture, need a new entry.
      cap = spare;
      if (cap == nullptr) {
        cap = (struct mcclStrongStreamCapture*)calloc(1, sizeof(struct mcclStrongStreamCapture));
        if (cap == nullptr) {
          ret = mcclSystemError;
          goto do_unlock;
        }
        MUSACHECKGOTO(musaStreamCreateWithFlags(&cap->captureStream, musaStreamNonBlocking), ret, do_unlock);
      }
      cap->graphId = graph.graphId;
      cap->acquiredBy = localThreadId();
      // Push to capturing list.
      cap->next = ss->captureHead;
      ss->captureHead = cap;
      capInserted = true;

    do_unlock:
      if (concurrent) pthread_mutex_unlock(&ss->lock);
      if (ret != mcclSuccess) {
        if (!capInserted && cap != nullptr && cap != spare) free(cap);
        return ret;
      }

      *workStream = cap->captureStream;

      // Bring captureStream into the graph but without any dependencies.
      musaEvent_t scratch;
      MUSACHECK(musaEventCreateWithFlags(&scratch, musaEventDisableTiming));
      MUSACHECK(musaEventRecord(scratch, graph.origin));
      MUSACHECK(musaStreamWaitEvent(cap->captureStream, scratch, 0));
      MUSACHECK(musaEventDestroy(scratch));
      #if MCCL_MUSA_HAS_GRAPH_EDGE_DATA
      MUSACHECK(musaStreamUpdateCaptureDependencies_v2(cap->captureStream, nullptr, nullptr, 0, musaStreamSetCaptureDependencies));
      #else
      MUSACHECK(mcclStreamUpdateCaptureDependencies(cap->captureStream, nullptr, 0, musaStreamSetCaptureDependencies));
      #endif

      if (mixing && firstCapture) {
        MUSACHECK(musaEventRecord(ss->serialEvent, ss->liveStream));
      }
      if (mixing) {
        MUSACHECK(musaStreamWaitEvent(cap->captureStream, ss->serialEvent, musaEventWaitExternal));
      }
    }
  #endif
  return mcclSuccess;
}

#if MUSART_VERSION >= 39330
static mcclResult_t mcclGraphRecordEventOnStream(
    struct mcclMusaGraph graph, musaEvent_t event, musaStream_t stream,
    bool updateFrontier
  ) {
  struct mcclCaptureDeps deps;
  MCCLCHECK(mcclGetCaptureDeps(stream, &deps));

  musaGraphNode_t recordNode;
  #if MCCL_MUSA_HAS_GRAPH_EDGE_DATA
  MUSACHECK(musaGraphAddEventRecordNode(
              &recordNode,
              graph.graph,
              nullptr,
              0,
              event));
  if (deps.edgeData) {
    for (int i = 0; i < (int)deps.count; i++) {
      MUSACHECK(musaGraphAddDependencies_v2(graph.graph, &deps.nodes[i], &recordNode, &deps.edgeData[i], 1));
    }
  } else {
    for (int i = 0; i < (int)deps.count; i++) {
      MUSACHECK(musaGraphAddDependencies_v2(graph.graph, &deps.nodes[i], &recordNode, nullptr, 1));
    }
  }
  #else
  MUSACHECK(musaGraphAddEventRecordNode(
              &recordNode,
              graph.graph,
              nullptr,
              0,
              event));
  for (int i = 0; i < (int)deps.count; i++) {
    MUSACHECK(mcclGraphAddDependencies(graph.graph, &deps.nodes[i], &recordNode, 1));
  }
  #endif

  if (updateFrontier) {
    #if MCCL_MUSA_HAS_GRAPH_EDGE_DATA
    MUSACHECK(musaStreamUpdateCaptureDependencies_v2(
                stream,
                &recordNode,
                nullptr,
                1,
                musaStreamSetCaptureDependencies));
    #else
    MUSACHECK(mcclStreamUpdateCaptureDependencies(
                stream,
                &recordNode,
                1,
                musaStreamSetCaptureDependencies));
    #endif
  }
  return mcclSuccess;
}
#endif

mcclResult_t mcclStrongStreamAcquiredWorkStream(
    struct mcclMusaGraph graph, struct mcclStrongStream* ss, bool concurrent,
    musaStream_t* workStream
  ) {
  #if MUSART_VERSION >= 39330
    if (graph.graphId == ULLONG_MAX) {
      *workStream = ss->liveStream;
    } else {
      if (concurrent) pthread_mutex_lock(&ss->lock);
      struct mcclStrongStreamCapture* cap = ss->captureHead;
      while (cap->graphId != graph.graphId) cap = cap->next;
      *workStream = cap->captureStream;
      if (concurrent) pthread_mutex_unlock(&ss->lock);
    }
  #else
    *workStream = ss->liveStream;
  #endif
  return mcclSuccess;
}

mcclResult_t mcclStrongStreamRelease(
    struct mcclMusaGraph graph, struct mcclStrongStream* ss, bool concurrent
  ) {
  #if MUSART_VERSION >= 39330
    bool mixing = graph.graphUsageMode == 2;
    if (mixing) {
      if (graph.graphId == ULLONG_MAX) {
        if (ss->liveAcquiredBy != localThreadId() && mcclParamLaunchRaceFatal()) {
          WARN("%s", launchRaceFatalMsg);
          return mcclInvalidUsage;
        }
        if (__atomic_load_n(&ss->everCaptured, __ATOMIC_RELAXED)) {
          MUSACHECK(musaEventRecord(ss->serialEvent, ss->liveStream));
        }
      } else {
        if (concurrent) pthread_mutex_lock(&ss->lock);
        struct mcclStrongStreamCapture* cap = ss->captureHead;
        while (cap->graphId != graph.graphId) cap = cap->next;
        if (concurrent) pthread_mutex_unlock(&ss->lock);

        if (cap->acquiredBy != localThreadId() && mcclParamLaunchRaceFatal()) {
          WARN("%s", launchRaceFatalMsg);
          return mcclInvalidUsage;
        }
        MCCLCHECK(mcclGraphRecordEventOnStream(
                    graph,
                    ss->serialEvent,
                    cap->captureStream,
                    /*updateFrontier=*/true));
      }
    }
  #endif
  return mcclSuccess;
}

mcclResult_t mcclStreamWaitStream(musaStream_t a, musaStream_t b, musaEvent_t scratchEvent) {
  MUSACHECK(musaEventRecord(scratchEvent, b));
  MUSACHECK(musaStreamWaitEvent(a, scratchEvent, 0));
  return mcclSuccess;
}

mcclResult_t mcclStreamAdvanceToEvent(struct mcclMusaGraph g, musaStream_t s, musaEvent_t e) {
  if (g.graphId == ULLONG_MAX) {
    /*In non-capturing mode, no async task will be recorded on deviceStream*/
    //MUSACHECK(musaStreamWaitEvent(s, e, 0));
  } else {
    mcclResult_t ret = mcclSuccess;
    musaStream_t tmp = nullptr;
    MUSACHECKGOTO(musaStreamCreateWithFlags(&tmp, musaStreamNonBlocking), ret, cleanup);
    MUSACHECKGOTO(musaStreamWaitEvent(tmp, e, 0), ret, cleanup);

    struct mcclCaptureDeps deps;
    MCCLCHECKGOTO(mcclGetCaptureDeps(tmp, &deps), ret, cleanup);
    #if MCCL_MUSA_HAS_GRAPH_EDGE_DATA
    if (deps.edgeData) {
      INFO(MCCL_GRAPH, "strongstream: update capture dependencies with v2, stream=%p count=%zu", s, deps.count);
      MUSACHECKGOTO(musaStreamUpdateCaptureDependencies_v2(
                  s,
                  (musaGraphNode_t*)deps.nodes,
                  deps.edgeData,
                  deps.count,
                  musaStreamSetCaptureDependencies), ret, cleanup);
    } else {
    #endif
      MUSACHECKGOTO(mcclStreamUpdateCaptureDependencies(
                  s,
                  (musaGraphNode_t*)deps.nodes,
                  deps.count,
                  musaStreamSetCaptureDependencies), ret, cleanup);
    #if MCCL_MUSA_HAS_GRAPH_EDGE_DATA
    }
    #endif

  cleanup:
    if (tmp) (void)musaStreamDestroy(tmp);
    return ret;
  }
  return mcclSuccess;
}

mcclResult_t mcclStrongStreamSynchronize(struct mcclStrongStream* ss) {
  #if MUSART_VERSION >= 39330
    MUSACHECK(musaStreamWaitEvent(ss->liveStream, ss->serialEvent, 0));
  #endif
  MUSACHECK(musaStreamSynchronize(ss->liveStream));
  return mcclSuccess;
}
