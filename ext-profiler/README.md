# MCCL Profiler Plugin Documentation

This page describes the MCCL Profiler plugin API and how to implement a profiler plugin for MCCL.

# Overview

To allow MCCL to better integrate with DL frameworks, MCCL v2.23 introduced a profiler plugin
interface. Any MCCL user can write profiler plugins to extract performance data from MCCL and
use it for debugging and analysis.

Similarly to other plugins (e.g., network plugin), the profiler plugins come as a shared library
called `libmccl-profiler.so`. That shared library contains one or more implementations of the
MCCL PROFILER API, in the form of versioned structs, filled with pointers to all required
functions.

# Plugin architecture

## Plugin name and supporting multiple profiler plugins

When MCCL is initialized, it will look for a `libmccl-profiler.so` library and dynamically load
it, then look for symbols inside the library.

The `MCCL_PROFILER_PLUGIN` environment variable allows multiple plugins to coexist. If set, MCCL
will look for a library with a name of `libmccl-profiler-${MCCL_PROFILER_PLUGIN}.so`. It is therefore
advised to name the library following that pattern, with a symlink pointing `libmccl-profiler.so`
to `libmccl-profiler-${MCCL_PROFILER_PLUGIN}.so`. That way, if there are multiple plugins in the
path, setting `MCCL_PROFILER_PLUGIN` will allow users to select the right plugin. Alternatively,
the user can also set `MCCL_PROFILER_PLUGIN` to the pathname of the `libmccl-profiler.so` library.

## Struct versioning

Once a library is found, MCCL will look for a symbol named `mcclProfiler_vX`, with `X` increasing
over time. The versioning ensures that the plugin and the MCCL core are compatible.

Plugins are encouraged to provide multiple of those symbols, implementing multiple versions of the
MCCL PROFILER API, so that the same plugin can be compiled and support a wide range of MCCL versions.

Conversely, and to ease transition, MCCL can choose to support different plugin versions, looking
for the latest mcclProfiler struct version, but also looking for older ones so that older plugins
would still work.

## Headers management

To help users build plugins effortlessly, plugins should copy the `mcclProfiler_vX` definitions
they support to their internal includes. An example is shown in `ext-profiler/example` where we
keep all headers in the `mccl/` directory and provide thin layers to implement old version on top
of newer ones.

The `mccl/` directory is populated with `profiler_vX.h` files extracting all relevant definitions
from old API versions. It also provides error codes in `err.h`.

# API (v5)

Below is the main `mcclProfiler_v5` struct. Each function is explained in later sections.

```
typedef struct {
  const char* name;

  // init - initialize the profiler plugin
  // Input
  //  - context        : opaque profiler context object for separating profiler behavior across comms
  //  - commId         : communicator id
  //  - commName       : user assigned communicator name
  //  - nNodes         : number of nodes in communicator
  //  - nranks         : number of ranks in communicator
  //  - rank           : rank identifier in communicator
  //  - logfn          : logger function
  // Output
  //  - eActivationMask: bitmask of active events set by the plugin
  mcclResult_t (*init)(void** context, uint64_t commId, int* eActivationMask, const char* commName, int nNodes, int nranks, int rank, mcclDebugLogger_t logfn);

  // startEvent - initialize and start a new event for the supplied event descriptor inside the eventset
  // Input
  //  - context: opaque profiler context object
  //  - eDescr : pointer to mcclProfilerEventDescr_t object
  // Output
  //  - eHandle: return event handle for supplied event descriptor object
  mcclResult_t (*startEvent)(void* context, void** eHandle, mcclProfilerEventDescr_v5_t* eDescr);

  // stopEvent - stop/finalize an event inside and event set
  // Input
  //  - eHandle: handle to event object
  mcclResult_t (*stopEvent)(void* eHandle);

  // recordEventState - record event state transitions and event attribute updates
  // Input
  //  - eHandle   : handle to event object created through startEvent
  //  - eStateArgs: optional argument used to capture event attribute updates associated with the state transition
  //  - eState    : event state transition
  mcclResult_t (*recordEventState)(void* eHandle, mcclProfilerEventState_v5_t eState, mcclProfilerEventStateArgs_v5_t* eStateArgs);

  // finalize - finalize the profiler plugin
  // Input
  //  - context: opaque profiler context object
  mcclResult_t (*finalize)(void* context);
} mcclProfiler_v5_t;
```

## Error codes

As rule of thumb, profiler generated errors should not be propagated to MCCL and alter its normal
functioning. Nevertheless, the profiler interface returns MCCL error codes, in case any need for
them arises in the future. For now, any profiler interface call should only return `mcclSuccess`.
The only exception is `init` that can return an error so that MCCL can disable the plugin.

## Operation overview

MCCL will call the `init` function first for every new communicator that is initialized. The profiler
returns an opaque context handle that is used to isolate profiler instances across communicators.
Similarly, MCCL will call `finalize` to destroy the profiler context, thus freeing resources.

The MCCL core code is instrumented with calls to `startEvent`, `stopEvent` and `recordEventState`.
These are used to start, stop and update events in the profiler, respectively.

## API Functions

### Initialization

#### name

The `name` field should point to a character string with the name of the profiler plugin. This will
be used for all logging, especially when `MCCL_DEBUG=INFO` is set.

#### init

As soon as MCCL finds the plugin and the correct mcclProfiler symbol, it calls its `init` function.
This allows the plugin to initialize its internal context, used during profiling of MCCL events.
If the `init` function does not return `mcclSuccess`, MCCL disables the plugin.

#### finalize

When the profiler is no longer needed, a call to `finalize` destroys the profiler context and frees
up resources.

### Profiling

#### startEvent

When MCCL needs to start profiling a new event it calls `startEvent`. `startEvent` takes the profiler
context, previously created by `init`, an event descriptor of type `mcclProfilerEventDescr_t` and
returns an opaque profiler event handle that can be passed to other profiler functions, as discussed
later in the document.


The event descriptor contains all the event metadata. Every event type has its own descriptor. Below
is the `mcclProfilerEventDescr_t` struct.

```
typedef struct {
  uint64_t type;             // event type descriptor: mcclProfileGroupApi, mcclProfileCollApi, ...
  void* parentObj;           // pointer to parent event used to expose the event hierarchy to the profiler
  int rank;                  // rank that generated the event
  union {
    struct {                 // GroupAPI event metadata
      bool graphCaptured;    // Set to true if the Group API event is emitted inside a MUSA graph capture
      int groupDepth;        // Determines the depth of a mcclGroup. A depth of 1 implies that the Group API call is implicit (internal to MCCL)
                             // and not called by the user. Any depth greater than 1 means that the user made the Group API call.
    } groupApi;

    struct {                 // Collective API call metadata
      const char* func;      // string containing name of the collective operation during
      size_t count;          // data count
      const char* datatype;  // string containing the name of the datatype
      int root;              // root rank
      void* stream;          // Opaque handle that points to the MUSA stream that the operation is enqueued in
      bool graphCaptured;    // Set to true if the Collective API event is emitted inside a MUSA graph capture
    } collApi;

    struct {                // Point-to-point API call metadata
      const char* func;     // string containing name of the p2p operation
      size_t count;         // data count
      const char* datatype; // string containing the name of the datatype
      void* stream;         // Opaque handle that points to a MUSA stream object
      bool graphCaptured;   // Set to true if the Collective API event is emitted inside a MUSA graph capture
    } p2pApi;

    struct {                // Kernel Launch event metadata
      void* stream;         // Opaque handle that points to the MUSA stream that the operation is enqueued in
    } kernelLaunch;

    struct {                // collective events metadata
      uint64_t seqNumber;   // sequence number of this collective operation in the communicator
      const char* func;     // string containing name of the collective
      void const* sendBuff; // address of send buffer
      void* recvBuff;       // address of recv buffer
      size_t count;         // data count
      int root;             // root rank
      const char* datatype; // string containing the name of the datatype
      uint8_t nChannels;    // number of channels for this collective
      uint8_t nWarps;       // number of GPU warps for this collective
      const char* algo;     // string containing name of the algorithm for this collective
      const char* proto;    // string containing name of the protocol for this collective
      void* parentGroup;    // for backward compatibility with v4 - this points to the legacy v4 group parent
    } coll;

    struct {                // point-to-point events metadata
      const char* func;
      void* buff;
      const char* datatype;
      size_t count;
      int peer;             // peer rank for this point-to-point
      uint8_t nChannels;    // number of channels for this p2p
      void* parentGroup;    // for backward compatibility with v4 - this points to the legacy v4 group parent
    } p2p;

    struct {                // proxyOp events metadata
      pid_t pid;            // process id that generated the associated `mcclProxyOp` object
      uint8_t channelId;    // id of the channel used by the associated `mcclProxyOp` object
      int peer;             // peer rank
      int nSteps;           // number of network transfers/steps required by the `mcclProxyOp`
      int chunkSize;        // chunk size for this `mcclProxyOp`
      int isSend;           // type of network operation
    } proxyOp;

    struct {                // proxyStep events metadata
      int step;             // individual step in `mcclProxyOp`
    } proxyStep;

    struct {
      uint8_t channelId;    // id of the channel used by the kernel
      uint64_t ptimer;      // kernel supplied timestamp
    } kernelCh;

    struct {
      int64_t id;           // net plugin id (used by net and profiler plugins to agree on event definitions)
      void* data;           // pointer to network plugin defined event
    } netPlugin;
  };
} mcclProfilerEventDescr_v5_t;
```

MCCL defines the following events: `mcclProfileGroupApi`, `mcclProfileCollApi`, `mcclProfileP2pApi`, `mcclProfileKernelLaunch`,
`mcclProfileGroup`, `mcclProfileColl`, `mcclProfileP2p`,`mcclProfileProxyOp`, `mcclProfileProxyStep`, `mcclProfileProxyCtrl`,
`mcclProfileKernelCh` and `mcclProfileNetPlugin`.

#### stopEvent

`stopEvent` takes the event handle returned by `startEvent` to stop the event. After the event
has been stopped the handle can no longer be used with other profiler calls. Using the event
handle after `eventStop` is undefined behavior.

#### recordEventState

Some events can only be started and stopped. For example, `mcclProfileP2pApi`, `mcclProfileCollApi`, `mcclProfileGroup`,
`mcclProfileColl`, `mcclProfileP2p` cannot be updated through calls to `recordEventState`.

`mcclProfileGroupApi`, `mcclProfileProxyOp`, `mcclProfileProxyStep`, `mcclProfileNetPlugin`, `mcclProfileKernelCh`, and
`mcclProfileProxyCtrl` can be updated through calls to `recordEventState`.

The state of these events can be updated, along with event attributes, using `recordEventState`.
These events can go through several states during their lifecycle.

The list of supported states for the updatable events is reported below.

```
typedef enum {
  // mcclProfileProxyOp event states
  mcclProfilerProxyOpSendPosted        = 0, // deprecated in v4
  mcclProfilerProxyOpSendRemFifoWait   = 1, // deprecated in v4
  mcclProfilerProxyOpSendTransmitted   = 2, // deprecated in v4
  mcclProfilerProxyOpSendDone          = 3, // deprecated in v4
  mcclProfilerProxyOpRecvPosted        = 4, // deprecated in v4
  mcclProfilerProxyOpRecvReceived      = 5, // deprecated in v4
  mcclProfilerProxyOpRecvTransmitted   = 6, // deprecated in v4
  mcclProfilerProxyOpRecvDone          = 7, // deprecated in v4
  mcclProfilerProxyOpInProgress_v4     = 19,// state marks transition of proxy op to progress

  // mcclProfileProxyStep event states
  mcclProfilerProxyStepSendGPUWait     = 8, // state marks the waiting of send data from GPU for given network transfer/step
  mcclProfilerProxyStepSendPeerWait_v4 = 20,// state marks the waiting of recv clear to send credits for given network transfer/step
  mcclProfilerProxyStepSendWait        = 9, // state marks the waiting of send data from network for given network transfer/step
  mcclProfilerProxyStepRecvWait        = 10,// state marks the waiting of recv data from network for given network transfer/step
  mcclProfilerProxyStepRecvFlushWait   = 11,// state marks the waiting of recv data flush to GPU for given network transfer/step
  mcclProfilerProxyStepRecvGPUWait     = 12,// state marks the waiting of recv data consumption from GPU for given network transfer/step

  // mcclProfileProxyCtrl event states
  mcclProfilerProxyCtrlIdle            = 13,// state marks proxy progress thread idle
  mcclProfilerProxyCtrlActive          = 14,// state marks proxy progress thread active
  mcclProfilerProxyCtrlSleep           = 15,// state marks proxy progress thread sleeping
  mcclProfilerProxyCtrlWakeup          = 16,// state marks proxy progress thread waking up
  mcclProfilerProxyCtrlAppend          = 17,// state marks append of new network work item begin
  mcclProfilerProxyCtrlAppendEnd       = 18,// state marks append of new network work item end

  // mcclProfileNetPlugin event states
  mcclProfilerNetPluginUpdate          = 21,// state marks update of network defined event

  // mcclProfileKernelCh event states
  mcclProfilerKernelChStop             = 22,// state marks stop of kernelCh event and timestamp update

  // Group API States
  mcclProfilerGroupStartApiStop        = 23,// state marks the end of a mcclGroupStart() API call
  mcclProfilerEndGroupApiStart         = 24 // state marks the start of a mcclGroupEnd() API call
} mcclProfilerEventState_v5_t;
```

MCCL profile API events are generated when the API calls are made, right after MCCL checks
for graph capture information. They parent collective, point-to-point and kernel launch events
and persist across multiple operations in a group.

`mcclProfileKernelLaunch` events are generated when the MUSA call to a kernel launch is made. In the
case of graph capture, the event start indicates that the kernel launch operation has been recorded,
not launched.

`mcclProfileProxyOp` events are generated by the proxy progress thread while it is processing
network requests for the GPU kernel. ProxyOp events are generated for every active channel and
provide a summary of the activity of the proxy progress thread for that channel. Most of the
states for this event were duplicated with `mcclProfileProxyStep` events. Therefore, starting
with version 4 of the profiler interface these states have been deprecated. The same level of
information can still be obtained through the `mcclProfileProxyStep` events.

`mcclProfileProxyStep` events are generated by the proxy progress thread while it is processing
network requests for the GPU kernel. ProxyStep events describe individual network transfer in
the channel. Thus, they provide a more fine-grained view w.r.t. ProxyOp events.

`mcclProfileProxyCtrl` events are generated by the proxy progress thread while it is not processing
network requests for the GPU kernel. This includes everything else that the proxy thread might be
doing, including appending new `mcclProxyOp` objects to the list of work elements to process.

`mcclProfileKernelCh` events are generated by the profiler proxy progress function while the kernel
processes work items for the enqueued MCCL operations.

`mcclProfileNetPlugin` events are generated by the network plugin. Network plugins are free to define
their own set of events and communicate them to the profiler plugin using `mcclProfileNetPlugin` and
the `mcclProfilerCallback\_t` MCCL core callback. The network and profiler plugin can agree on the
network defined event definition using the plugin id in the event descriptor. The plugin identifier
is a 64-bit integer that has two parts: the 16 LSB are assigned to the plugin event version, the next
16 bits are assigned to the plugin type (MCCL\_PROFILER\_NET\_TYPE\_IB, ...). The rest of the bits are
unused and available for future extensions.

A network IB plugin can use this infrastructure to define a QP event as:

```C
#define MCCL_PROFILER_NET_IB_VER 1

enum {
  mcclProfileQp = (1 << 0),
};

// The data structure version is encoded in the plugin identifier bitmask and
// passed to MCCL core through the profiler callback. MCCL copies the plugin
// identifier in the event descriptor before calling the profiler startEvent
// function. The profiler should inspect the plugin id to find out the source
// plugin as well as the version of the event struct
typedef struct {
  uint8_t type;        // event type (plugin defined)
  union {
    struct {
      int device;      // network device id
      uint64_t wr_id;  // work request id
      int opcode;      // ibv opcode
      int qpNum;       // QP number
      size_t length;   // work request data length
    } qp;
  };
} mcclProfilerNetIbDescr_v1_t;
```

The network event infrastructure is network agnostic. A different network socket plugin can
use it to define a socket event as:

```C
#define MCCL_PROFILER_NET_SOCKET_VER 1

enum {
  mcclProfileSocket = (1 << 0),
};

// The data structure version is encoded in the plugin identifier bitmask and
// passed to MCCL core through the profiler callback. MCCL copies the plugin
// identifier in the event descriptor before calling the profiler startEvent
// function. The profiler should inspect the plugin id to find out the source
// plugin as well as the version of the event struct
typedef struct {
  uint8_t type;        // event type (plugin defined)
  union {
    struct {
      int fd;
      int op;
      size_t length;
    } sock;
  };
} mcclProfilerNetSockDescr_v1_t;
```

The network plugin creates an event (descriptor) and passes it to the profiler callback,
along with the network type and version (plugin id). MCCL then creates a `mcclProfileNetPlugin`
event descriptor, attaches the network plugin defined event as external data, and calls
the profiler `startEvent` function.

```C
mcclResult_t isend(..., void* phandle, ...) {
  ...
  int pluginId = MCCL_PROFILER_NET_TYPE_IB | MCCL_PROFILER_NET_IB_VER;
  mcclProfilerNetIbDescr_v1_t eDescr = { };
  eDescr.type = mcclProfileQp;
  eDescr.qp = { ... };
  mcclProfilerCallback(&eHandle, 0 /* start net event */, phandle, pluginId, &eDescr);
  ...
}
```

State transitions for the events described can also come with event attribute updates. For this
reason the profiler defines the `mcclProfilerEventStateArgs_t` struct, reported below.

```
typedef union {
  struct {                // attributes for update for mcclProfileProxyStep events
    size_t transSize;     // transfer size field for this proxy step
  } proxyStep;

  struct {                // attributes to update for mcclProfileProxyCtrl events
    int appendedProxyOps; // number of appended proxy ops thus far
  } proxyCtrl;

  struct {                // attributes to update for mcclProfileNetPlugin events
    void* data;           // network plugin opaque update data field
  } netPlugin;

  struct {                // attribute to update for mcclProfileKernelCh events
    uint64_t pTimer;      // timestamp provided by the MCCL kernel
  } kernelCh;
} mcclProfilerEventStateArgs_v5_t;
```

The example profiler in `ext-profiler/example` contains details on how to capture and use the events above.

### Event hierarchy

MCCL core events (reported above) are organized into a hierarchy as reported below:

```
Group API event
   |
   +- Collective API event
   |  |
   |  +- Collective event
   |     |
   |     +- ProxyOp event
   |     |  |
   |     |  +- ProxyStep event
   |     |     |
   |     |     +- NetPlugin event
   |     |
   |     +- KernelCh event
   |
   +- Point-to-point API event
   |  |
   |  +- Point-to-point event
   |     |
   |     +- ProxyOp event
   |     |  |
   |     |  +- ProxyStep event
   |     |     |
   |     |     +- NetPlugin event
   |     |
   |     +- KernelCh event
   |
   +- Kernel Launch event

ProxyCtrl event
```

# Profiler instrumentation and logging

## Profiling of collective and p2p operations

The MCCL code is instrumented with profiler callbacks at different levels to capture start/stop of groups,
collective and point-to-point operations, as well as proxy, kernel and network activity. Due to the asynchronous nature
of MCCL operations, events associated to collective and point-to-point operations are not easy to delimit
precisely. For example, without both proxy and/or kernel activity it is impossible for the profiler to
figure out when a collective operation completes. Therefore, `stopEvent` for collectives simply indicates to
the profiler that the collective has been enqueued. The profiler can leverage proxy and/or kernel event information, if
these are enabled, to estimate when the collective ends. For example, the profiler can look at the `stopEvent`
call of the last `mcclProfileProxyOp` event to mark the completion of the associated collective event. This
can be achieved by reference counting the collective event and letting calls to `startEvent` and `stopEvent`
increment and decrement the reference counter, respectively.

## PXN

PXN causes some proxy operations to be processed in a remote proxy thread that differs from the one that
generated the operation. When this happens, the event hierarchy reported above breaks. Because the
profiler can use the hierarchy information, provided by MCCL in the event descriptor, to dereference the
parent event during `startEvent`, the remote proxy thread must be in the same address space of the proxy
thread originating the operation. To avoid the profiler instance in the remote proxy address space to
dereference a pointer from another address space the event descriptor includes the PID of the originator.
The profiler plugin needs to check that the originator PID matches the local PID before dereferencing the
parent event.

# Known Limitations

In intra-node communication, or whenever a rank does not have any network activity for which proxy events
are unavailable, the profiler will only report the enqueue events (e.g., mcclAllReduce). The events from
enqueue can be time stamped by the profiler (at start and stop) to reconstruct the execution time of the
collective. However, this time only represents the launch time of the collective and not the actual
execution time. To reconstruct the execution time more accurately proxy and kernel events are provided.

With version 3 of the profiler interface network activity is no longer required to do intra-node profiling.
Kernel events instrumentation leverages counters exposed by the kernel to the host and the proxy progress
thread. Thus, the proxy progress thread infrastructure is shared between the network and the profiler. If
the proxy is serving network requests the kernel profiling probing can be delayed, causing loss of
accuracy. Similarly, if the CPU is under heavy load and the scheduling of the proxy progress thread is
delayed, a similar loss of accuracy can be encountered.

To mitigate this effect, with version 4 of the profiler MCCL uses a per-channel ring buffer of 64 elements.
Every counter is complemented by two timestamps (ptimers) supplied by the MCCL kernel (one for start and one
for stop of the operation in the kernel). MCCL propagates these timestamps to the profiler plugin that it can
convert them to CPU time domain.
