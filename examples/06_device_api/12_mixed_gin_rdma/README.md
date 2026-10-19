# Mixed-window real RDMA GET/PUT

Validation status (2026-11-04): the dispatch mock and four invalid-input guards
pass on hardware, but the expanded real signal matrix is NOT validated yet.
The first GDAKI indexed-signal case passed; subsequent `signalSend` execution
timed out. Runner ownership/cancellation also malfunctioned, so a clean,
isolated backend rerun is required before treating this feature as verified.

P1 payload regression: `MCCL_RDMA_PAYLOAD_ONLY=1` passed real proxy (backend 2)
and GDAKI (backend 3) on worker32016, eight GET plus eight PUT cases per rank,
with complete payload/sentinel checks and teardown. Both returned exit 0 and
MUDUMP 0. The GDAKI retry's remote suite passed, although its outer borrowing
controller subsequently recorded a foreign-process yield. These payload
results do not validate the skipped signal/scalar matrices.

This is a two-rank, two-GPU pthread example using the production proxy or GDAKI GIN
backend. It does not replace the network backend with a copy mock. Select the
IB network explicitly; a successful payload check alone does not establish the
transport, so retain the MCCL IB/RMA initialization logs as well.

Build using the registered `mccl-local-build` examples target. Run the packaged
binary using `mccl-run` on a machine with two available GPUs and RDMA support:

```sh
NTHREADS=2 MCCL_NET=IB MCCL_IB_DISABLE=0 MCCL_DEBUG=INFO ./mixed_gin_rdma
NTHREADS=2 MCCL_NET=IB MCCL_IB_DISABLE=0 MCCL_DEBUG=INFO MCCL_GIN_TYPE=3 ./mixed_gin_rdma
```

The executable deliberately forces `MCCL_FORCE_VMM_GRANULE_SCAN=1` and MUSA VMM.
`MCCL_GIN_TYPE=2` (default) selects proxy; `3` selects GDAKI. The communicator's
reported backend must match the requested one; otherwise the test fails.
Native mixed-range discovery is **not** tested by this example.
Unsupported configurations fail rather than being reported as skipped passes.

Set `MCCL_GIN_CONTEXTS=7` or `8` to run the logical-context stress mode. The
example requests that count in `mcclDevCommRequirements`, prints the materialized
context count and every `contextIndex -> (connectionId, contextId)` mapping, and
first runs a five-GFD, boundary-mismatched D/H/D GET on the last context while
context 0's completion index is still zero. This guards against both polling the
wrong context and a false success caused by an already-advanced context 0. The
example then rotates the GET/PUT payload matrix over all materialized contexts and runs
64-byte GET, PUT, and PUT-with-remote-indexed-signal-and-local-counter operations
with Thread, Warp, and CTA cooperative groups on the first and last contexts.
Every operation is flushed and its complete destination is verified on the host;
the completion case also waits for and resets both the signal and counter. This
mode skips the unrelated 120-case signal/scalar matrix below.

The materialized count is rounded up to a multiple of the discovered physical
connection count; it is not always `7 -> 8`. For example, seven requested
contexts on three connections materialize nine contexts, three per connection.

Set `MCCL_GIN_RAIL_TEST=1` only in a two-node MPI run with the same number of
ranks on each host and at least two ranks per host. The example then requests
`MCCL_GIN_CONNECTION_RAIL`, verifies `devComm.ginIsRailed` and
`lsaSize == ranksPerHost`, and pairs each rank with the same local rank on the
other host. Use `MCCL_CROSS_NIC=0` to make communicator discovery expose RAIL
rather than FULL support. Two hosts with only one rank each are intentionally
rejected because their rail team is indistinguishable from the two-rank world
team.

For a logical custom-stride team, use `MCCL_GIN_CUSTOM_STRIDE=N` in a two-node
MPI run with FULL physical connectivity (do not set `MCCL_GIN_RAIL_TEST`). With
four ranks per host, `MCCL_GIN_CUSTOM_STRIDE=2` selects dense logical groups
whose world ranks differ by two, while the established FULL GIN connection
remains stride one. This is distinct from FULL (stride one) and RAIL (stride
`ranksPerHost`). The example requires an even number of ranks in each logical
group and pairs adjacent logical members (`logicalRank ^ 1`) so bidirectional
GET, PUT, and signal checks use the same peer. This is a test-driver pairing
rule, not an additional custom-stride API restriction.

Each rank owns three independent contiguous D/H/D buffers (source, destination,
and VA signals). The two device
granules have separate MUSA allocation handles; the middle granule is a real
shared memfd mapping, populated and locked before registration. Each buffer is
registered collectively with `MCCL_WIN_GIN_ONLY`. The example reads back the
published device segment tables and checks the three lengths and memory types.

Calling contract:

- Supply offsets relative to the registered window, never absolute addresses
  and never offsets from a null LSA pointer. GIN-only does not provide LSA.
- GET follows NCCL 2.32: **remote source window/offset, then local destination window/offset**.
  PUT takes **remote destination window/offset, then local source window/offset**.
- Pass `mcclGin_SegmentMixed{}` explicitly as the final argument. The default
  device-only dispatch must not be used for a mixed window.
- Host memory is RDMA payload memory. Do not dereference it on the GPU or pass
  the host overlay to `musaMemcpy`. Populate/read it using CPU memory accesses;
  use runtime copies only for the device segments.
- Populate source and destination before the host rank barrier. Flush GIN and
  synchronize the GPU, then synchronize ranks before reading peer PUT results
  or reusing buffers. The source remains immutable during all requests.
- Complete all requests and rank synchronization before deregistration. Destroy
  windows and the device communicator before unmapping/freeing the payload.
- `putValue` also accepts `mcclGin_SegmentMixed{}` as its final argument;
  `sizeof(T) <= 8`, and the value must fit entirely in one segment. Scalar
  writes are not split across registrations.
- PUT, putValue and standalone `signal` accept `SignalInc`, `SignalAdd`,
  `VASignalInc`, and `VASignalAdd`. A VA signal is an aligned 64-bit scalar,
  wholly inside one segment of a separately registered signal window. VA
  signal addressing automatically resolves that segment; it needs no segment
  tag. Window registration is selected by physical connection, while indexed
  signal and counter storage is selected by logical context.
- GET has no remote signal/local counter action. Complete GET with `flush`;
  a later standalone signal is a separate operation, not an attached GET action.
- Chunked PUT emits its signal and counter once on the final chunk. Even a
  zero-payload PUT emits its actions. Counters are local, signals are remote.
- On GIN_ONLY windows, VA read/wait/reset uses the original local VA, not LSA.
  GPU VA read/wait/reset requires a device segment; fake-UVA host signals must
  be observed/reset on CPU after completion and rank synchronization. Never
  mix Inc with Add on the same signal without a completed reset in between.
- Device-window ABI changed (including `localBase`); rebuild the library and
  all external device-code consumers with the same headers.
- Invalid scalar ranges/cross-segment values and unaligned/out-of-range VA
  signals are guarded without submitting a network operation. These void
  device APIs do not return an error status: callers must satisfy the above
  preconditions. Invalid local host VA read returns zero; wait/reset does
  nothing. This is a safety guard, never a successful completion indication.

For each GET/PUT, both ranks validate every byte in the destination, including
untouched sentinel bytes. Cases cover the whole window, both individual
boundaries with different source/destination offsets, host-only, device-only,
crossing both boundaries, and zero bytes. Normal teardown checks every API.
The signal matrix has 120 cases per rank: PUT/putValue/standalone signal/empty
PUT/GET followed by flush and standalone signal,
four Inc/Add indexed/VA actions, and first/last aligned scalar in each
segment. It checks payload, untouched bytes, exact signal values, local PUT
counters, GPU indexed/device-VA wait/read/reset, and CPU host-VA observation.
For PUT to a device-observable signal, the GPU also waits and checks both
device payload segments before flushing its own send. Host payload ordering
is checked only after flush and host synchronization, not with a concurrent
CPU consumer. There are another 48 scalar cases per rank for 1/2/4/8 bytes,
both raw-window and typed-symmetric-pointer overloads, and the same six offsets.
Multi-process/multi-node behavior, native discovery, and
negative/failure-injection paths are outside this hardware example's coverage.

### Signal diagnostic controls

`MCCL_RDMA_PAYLOAD_ONLY=1` runs just the eight GET and eight PUT payload
cases per rank, followed by the normal complete teardown. It skips the signal
and scalar matrices, allowing host-destination GET completion/CPU readback to
be regressed independently of the pre-flush serial signal-check experiment.
It is not evidence that the skipped signal/scalar matrices passed.

Set `MCCL_SIGNAL_CONTROL` in the managed run job to select a six-iteration,
6 MiB PUT + indexed SignalInc + CounterInc control instead of the full matrix:

- `device`: one VMM device allocation, SegmentDevice dispatch.
- `mixed-device`: the same device layout, SegmentMixed dispatch.
- `mixed`: D/H/D VMM layout, SegmentMixed dispatch.

All controls use GIN_ONLY, forced fallback registration, the original
send -> waitSignal -> payload check -> flush -> waitCounter order, and print
progress before/after waits. The default pre-flush check scans each device
byte on one GPU thread. `MCCL_SIGNAL_VERIFY_STRIDE=4096` samples at 4 KiB
intervals instead; `1` preserves the full-scan reproducer. Both modes still
perform complete CPU payload verification after completion, but sampling
does not prove full-buffer visibility at the instant of the signal.

Use `diagnostics.musa_print_env=true` to record effective runtime settings.
Do not interpret a control timeout as a GIN deadlock without identifying its
last progress marker: the single-thread verification itself can be expensive.
Passing device controls on this modified library does not replace a comparison
against an unmodified base revision.

For isolated experiments, submit each combination as a separate runner job:

- `MCCL_SIGNAL_ITERATIONS=1`: one iteration per rank, rather than six.
- `MCCL_SIGNAL_CHECK=none`: wait for the signal, skip GPU payload inspection,
  then flush and wait for the counter. Full CPU readback remains enabled.
- `MCCL_SIGNAL_CHECK=serial`: single-thread inspection (default); stride 1
  checks every device byte, with a progress marker every 256 KiB.
- `MCCL_SIGNAL_CHECK=parallel`: one block of 256 threads checks every device
  byte when stride is 1. Only thread 0 submits/waits/flushes GIN; block barriers
  bracket inspection, which remains strictly before flush.
- `MCCL_SIGNAL_VERIFY_ONLY=1`: initialize destination to the expected peer
  pattern locally, then run inspection without PUT, signal wait, flush or
  counter wait. This isolates local read/check cost from RDMA ordering.

Use the same runtime, backend, layout and full-check stride when comparing
serial versus parallel. Each process prints check-begin/check-progress/check-end
and the number of inspected bytes. Host overlay remains CPU-only in all modes.
Local-only mode still creates the GIN communicator and windows; a setup failure
is not evidence about kernel scanning. Runtime initialization/readback uses
`musaMemcpy`/`musaMemset`; the timed GPU inspection itself does not call either.
