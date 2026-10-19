# GIN Strong-signal visibility stress test

This example validates the ordering guarantee of an explicit
`mcclGin_StrongSignalInc` action. For every epoch, rank 0 submits several
ordinary PUTs followed by one marker PUT carrying the Strong signal. Rank 1
waits for the signal with acquire ordering and immediately validates every
payload slot and the marker on the device.

The sender does not call `gin.flush()` inside the visibility window. Rank 1
sends an acknowledgement only after validation, allowing rank 0 to reuse the
same source and destination region for the next epoch. A separate flush kernel
runs only after all validation stages have finished and cannot affect any
stage's verdict.

At the start of every stage, each flow first snapshots its local data/ACK
signal counter and then enters a GIN world barrier. The sender cannot submit the
first PUT until both ranks have completed that bootstrap, so an already-arrived
signal cannot be mistaken for the next stage's baseline.

Stress increases only after the preceding stage passes:

| Stage | PUTs before marker | concurrent flows | epochs |
| --- | ---: | ---: | ---: |
| baseline | 1 | 1 | 32 |
| depth-4 | 4 | 1 | 128 |
| depth-8 | 8 | 2 | 256 |
| concurrent-4 | 8 | 4 | 512 |
| concurrent-16 | 16 | 16 | 1000 |
| saturation | 32 | 32 | 2000 |

`--stress-multiplier N` multiplies the epoch count of every stage.
`--max-stage N` stops after stage `N` (1-based).
`--explicit-source-release` is a diagnostic A/B that inserts a system-scope
release after writing each epoch's source payload and before posting its PUTs.
The default path intentionally relies on the GIN `alreadyReleased` /
`expected_scope` contract.
`--inline-marker` is a second diagnostic A/B. It carries the marker value
inline with `putValue` while keeping all preceding operations as window-backed
PUTs, separating source-window publication from signal/remote ordering.
`--explicit-destination-acquire` inserts a system-scope acquire immediately
after the signal wait and before the first payload load, separating signal
arrival from NIC-to-GPU cache visibility.

Build with MPI support and run with exactly two ranks:

```text
make MPI=1
MCCL_GIN_TYPE=3 mpirun -np 2 ./gin_strong_signal
MCCL_GIN_TYPE=2 mpirun -np 2 ./gin_strong_signal
```

The first command selects direct GDAKI; the second selects the Proxy backend.
Every passing stage prints `GIN_STRONG_STAGE ... valid=1`. A mismatch reports
the first failing stage, epoch, flow, slot, expected value, observed value, and
the total mismatch count before exiting non-zero.
