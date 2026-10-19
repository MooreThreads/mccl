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
        device_count = system.get_num_devices()
    except RuntimeError as exc:
        print(f"SKIPPED: MUSA runtime is not available ({exc})")
        return 0

    if device_count < 2:
        print("SKIPPED: Send/Recv example requires at least 2 visible MUSA devices")
        return 0

    comms = mccl.Communicator.init_all(2)
    send_bufs = []
    recv_bufs = []
    try:
        print("Running Send/Recv between 2 local MUSA ranks...")
        for rank in range(2):
            Device(rank).set_current()
            send_buf = mccl.mem_alloc(np.dtype(np.float32).itemsize, device=rank).typed(np.float32)
            recv_buf = mccl.mem_alloc(np.dtype(np.float32).itemsize, device=rank).typed(np.float32)
            memcpy_host_to_device(send_buf.ptr, np.array([100 + rank], dtype=np.float32))
            memcpy_host_to_device(recv_buf.ptr, np.zeros(1, dtype=np.float32))
            send_bufs.append(send_buf)
            recv_bufs.append(recv_buf)

        with mccl.group():
            for rank, comm in enumerate(comms):
                Device(rank).set_current()
                comm.send(send_bufs[rank], peer=1 - rank)
                comm.recv(recv_bufs[rank], peer=1 - rank)

        results = []
        for rank, buf in enumerate(recv_bufs):
            Device(rank).set_current()
            system.synchronize()
            out = np.empty(1, dtype=np.float32)
            memcpy_device_to_host(out, buf.ptr)
            results.append(float(out[0]))
    finally:
        for comm in comms:
            comm.destroy()
        for buf in send_bufs + recv_bufs:
            buf.close()

    expected = [101.0, 100.0]
    ok = results == expected
    for rank, actual in enumerate(results):
        print(f"Rank {rank}: Received {actual:.0f} (expected {expected[rank]:.0f})")
    print("SUCCESS!" if ok else "FAILED!")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
