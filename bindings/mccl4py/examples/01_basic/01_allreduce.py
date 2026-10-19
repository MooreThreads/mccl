#!/usr/bin/env python3
#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

#
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#

import sys

import numpy as np

import mccl4py.core as mccl
from mccl4py.core.musa import Device, memcpy_device_to_host, memcpy_host_to_device, system


def main():
    try:
        nranks = system.get_num_devices()
    except RuntimeError as exc:
        print(f"SKIPPED: MUSA runtime is not available ({exc})")
        return 0

    if nranks == 0:
        print("SKIPPED: no MUSA devices are visible")
        return 0

    comms = mccl.Communicator.init_all(nranks)
    bufs = []
    try:
        print(f"Running AllReduce with {nranks} local MUSA rank(s)...")
        for rank in range(nranks):
            Device(rank).set_current()
            buf = mccl.mem_alloc(np.dtype(np.float32).itemsize, device=rank).typed(np.float32)
            memcpy_host_to_device(buf.ptr, np.array([rank], dtype=np.float32))
            bufs.append(buf)

        with mccl.group():
            for comm, buf in zip(comms, bufs):
                Device(comm.device.device_id).set_current()
                comm.reduce(buf, buf, mccl.SUM)

        results = []
        for rank, buf in enumerate(bufs):
            Device(rank).set_current()
            system.synchronize()
            out = np.empty(1, dtype=np.float32)
            memcpy_device_to_host(out, buf.ptr)
            results.append(float(out[0]))
    finally:
        for comm in comms:
            comm.destroy()
        for buf in bufs:
            buf.close()

    expected = float(nranks * (nranks - 1) // 2)
    ok = all(actual == expected for actual in results)
    for rank, actual in enumerate(results):
        print(f"Rank {rank}: AllReduce result = {actual:.0f} (expected {expected:.0f})")
    print("SUCCESS!" if ok else "FAILED!")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
