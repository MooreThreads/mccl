# Mixed GIN-only window

This example documents the MCCL mixed-segment contract used when MUSA cannot
map a host-backed VMM allocation into LSA.

The backing allocation must be one contiguous VA range:

```text
[device VMM segment][Linux host overlay segment]
^ user_ptr            ^ user_ptr + device_bytes
```

Register the complete range with `MCCL_WIN_GIN_ONLY`:

```cpp
mcclWindow_t window = nullptr;
MCCLCHECK(mcclCommWindowRegister(
    comm, mixed_base, device_bytes + host_bytes, &window,
    MCCL_WIN_GIN_ONLY));
```

The first segment is registered with the GIN backend as `MCCL_PTR_MUSA`; the
second is registered as `MCCL_PTR_HOST`. MCCL publishes one opaque GIN window
handle per segment to device code and splits `mcclGin_SegmentMixed` operations
at segment boundaries.

MCCL device GET follows NCCL 2.32: **remote source first, local destination second**:

```cpp
mcclGin gin{devComm, 0};
gin.get(mcclTeamWorld(devComm), peer,
        srcWindow, srcOffset,
        dstWindow, dstOffset,
        bytes,
        mcclCoopCta{}, mcclGin_None{},
        mcclGinOptFlagsDefault,
        mcclGin_SegmentMixed{});
```

Do not use `mcclGetLsaPointer` or `mcclGetPeerPointer` for a GIN-only window;
they are intentionally invalid because the window has no LSA mapping. Keep
the `(window, offset)` pair and pass it to GIN instead. `MCCL_WIN_GIN_ONLY`
cannot be combined with `MCCL_WIN_COLL_SYMMETRIC`.

The host overlay creator is responsible for reserving one contiguous VA,
mapping the device prefix, mapping the host suffix with `memfd`/`MAP_FIXED`,
and preserving the suffix mapping until `mcclCommWindowDeregister` returns.
