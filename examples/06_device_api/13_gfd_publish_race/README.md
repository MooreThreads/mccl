# 13_gfd_publish_race

Regression test for the GIN proxy GFD publication race.

## What it covers

`mccl::gin::proxy::postGfd` publishes a 64-byte descriptor into a ring in
mapped host memory.  The CPU proxy polls qword 0 for the valid flag, then reads
qwords 1-7.  When a ring slot is reused, a consumer that only tests
`flag != 0` on each qword can pair the new header with payload left over from
the previous lap.  The resulting RDMA operation mixes offsets, handles, sizes
and completion fields from two different requests.

The example publishes a generation-tagged pattern from one MUSA kernel thread
into a mapped host ring while a CPU thread consumes it exactly like the proxy.
Every qword keeps a flag in bit 0; qword 0 carries the generation in the header
size field.  The consumer rejects a descriptor if any qword does not match the
generation in qword 0.

## Modes

| mode | publication shape |
| --- | --- |
| `postgfd` | the in-tree implementation; the mode under test |
| `raw` | pre-fix shape: four 16-byte write-through stores, header first; negative control |
| `clear8` | clear the slot with 8-byte stores, then publish qwords 1-7 and qword 0 |
| `fence8` | `clear8` with an explicit system release fence between the phases |
| `release` | payload stores followed by a system-scope release store of qword 0 |
| `fence16` | the production shape: flag-masked 16-byte clear, release fence, republish |

`raw` is expected to fail.  `make test` asserts that it does, which proves the
checker can still detect the original bug.

Two host-side knobs isolate the consumer half of the protocol:

- `--host-fence` issues a full fence after clearing the slot and before
  publishing the credit.  Without it the clear is only ordered by the release
  store on the credit, which is not enough when the ring is mapped
  write-combining.
- `--no-host-zero` stops the consumer from clearing the slot at all; only useful
  while experimenting with producer-side publication.

```sh
./gfd_publish_race --mode raw --expect-corruption --host-fence
```

## Running

```sh
make
./gfd_publish_race --iterations 1000000 --queue-size 256 --mode postgfd
./gfd_publish_race --iterations 1000000 --queue-size 1 --mode postgfd
./gfd_publish_race --iterations 200000 --queue-size 256 --mode raw --expect-corruption
```

`make test` runs a short pass over the production path plus the negative
control.  `make stress` runs 1M descriptors through a 256-deep and a 64-deep
ring.

A 1-deep ring (`--queue-size 1`) is a useful worst case for slot reuse, but on
MUSA 5.3 it occasionally aborts the kernel after roughly 400k descriptors even
with a correct publication shape (`operation aborted`, `done=0`).  The pre-fix
`raw` shape does not abort, so the abort tracks the two-phase write, not the
data race.  It is therefore not part of `make stress`; use it for focused
debugging:

```sh
./gfd_publish_race --queue-size 1 --iterations 1000000 --mode postgfd
```

Exit status: `0` pass, `1` mixed-generation descriptor or poll timeout, `2`
usage/setup error, `3` device abort or a kernel that stopped making progress.
`3` exits immediately without MUSA teardown because a wedged kernel can block
`musaFreeHost`.

## Notes

- The host records progress every 100k descriptors and dumps every qword of the
  first mismatching descriptor.
- `done` in the progress line is a mapped marker written by the kernel after the
  last publish.  It separates "the publication was lost" from "the kernel
  stopped".
