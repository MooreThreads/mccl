#!/usr/bin/env python3
#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE.txt for more license information.

"""Python EP test — replicates ep_test.cu using the mccl_wrapper.py API.

Usage:
    mpirun -np <N> python ep_test.py [OPTIONS]

Options (identical to ep_test.cu):
    -a {ll,ht}                          Algorithm mode (default: ll)
    -m                                   Disable max_dispatch_tokens_per_rank (HT only, not yet supported)
    -s {none,dispatch,combine,both}      Send-only mode (default: none)
    -c                                   Enable cached mode (HT only)
    -r                                   Enable random mode
    -t NUM                               Number of tokens (default: 50)
    -d NUM                               Hidden dimension size (default: 7168)
"""

import argparse
import ctypes
import os
import random
import struct
import sys

from mpi4py import MPI

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "python"))

from mccl_ep.mccl_wrapper import (
    MCCL_EP_API_VERSION,
    MCCL_EP_MAGIC,
    MCCL_EP_TENSOR_MAGIC,
    MCCLLibrary,
    mcclDataTypeEnum,
    mcclEpAlgorithm_t,
    mcclEpAllocFn_t,
    mcclEpCombineConfig_t,
    mcclEpCombineInput_t,
    mcclEpCombineOutput_t,
    mcclEpDispatchConfig_t,
    mcclEpDispatchInput_t,
    mcclEpDispatchOutput_t,
    mcclEpFreeFn_t,
    mcclEpGroupConfig_t,
    mcclEpHandleConfig_t,
    mcclEpLayoutInfo_t,
    mcclEpLayout_t,
    mcclEpTensorFlags_t,
    mcclEpTensor_t,
    mcclEpTensorTag_t,
    mcclNDTensor_t,
    mcclUniqueId,
)

# ---------------------------------------------------------------------------
# MUSA runtime helpers (ctypes bindings for the small subset we need)
# ---------------------------------------------------------------------------

_musa_rt = ctypes.CDLL("libmusart.so")

# Declare argtypes/restype for every MUSA runtime function we use.
# Without these, ctypes defaults to passing Python ints as 32-bit C ints,
# which silently truncates 64-bit device pointers — especially fatal
# inside CFUNCTYPE callbacks (the allocator/free callbacks).
_musa_rt.musaSetDevice.argtypes = [ctypes.c_int]
_musa_rt.musaSetDevice.restype = ctypes.c_int
_musa_rt.musaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
_musa_rt.musaStreamCreate.restype = ctypes.c_int
_musa_rt.musaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
_musa_rt.musaMalloc.restype = ctypes.c_int
_musa_rt.musaFree.argtypes = [ctypes.c_void_p]
_musa_rt.musaFree.restype = ctypes.c_int
_musa_rt.musaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_musa_rt.musaMemcpy.restype = ctypes.c_int
_musa_rt.musaStreamSynchronize.argtypes = [ctypes.c_void_p]
_musa_rt.musaStreamSynchronize.restype = ctypes.c_int
_musa_rt.musaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
_musa_rt.musaHostAlloc.restype = ctypes.c_int
_musa_rt.musaFreeHost.argtypes = [ctypes.c_void_p]
_musa_rt.musaFreeHost.restype = ctypes.c_int
_musa_rt.musaDeviceReset.argtypes = []
_musa_rt.musaDeviceReset.restype = ctypes.c_int

MUSA_MEMCPY_H2D = 1
MUSA_MEMCPY_D2H = 2
MUSA_MEMCPY_D2D = 3
MUSA_HOST_ALLOC_MAPPED = 2
MCCL_EP_AUTO = 0


def _musa_check(ret, name="MUSA"):
    if ret != 0:
        raise RuntimeError(f"{name} failed with error code {ret}")


def musa_set_device(dev):
    _musa_check(_musa_rt.musaSetDevice(dev), "musaSetDevice")


def musa_stream_create():
    s = ctypes.c_void_p()
    _musa_check(_musa_rt.musaStreamCreate(ctypes.byref(s)), "musaStreamCreate")
    return s


def musa_malloc(size):
    ptr = ctypes.c_void_p()
    _musa_check(_musa_rt.musaMalloc(ctypes.byref(ptr), size), "musaMalloc")
    return ptr


def musa_free(ptr):
    _musa_check(_musa_rt.musaFree(ptr), "musaFree")


def musa_memcpy(dst, src, size, kind):
    _musa_check(_musa_rt.musaMemcpy(dst, src, size, kind), "musaMemcpy")


def musa_stream_synchronize(stream):
    _musa_check(_musa_rt.musaStreamSynchronize(stream), "musaStreamSynchronize")


def musa_host_alloc(size):
    ptr = ctypes.c_void_p()
    _musa_check(_musa_rt.musaHostAlloc(ctypes.byref(ptr), size, MUSA_HOST_ALLOC_MAPPED), "musaHostAlloc")
    return ptr


def musa_free_host(ptr):
    _musa_check(_musa_rt.musaFreeHost(ptr), "musaFreeHost")


def musa_device_reset():
    _musa_check(_musa_rt.musaDeviceReset(), "musaDeviceReset")


# ---------------------------------------------------------------------------
# Tensor helpers (mcclEpTensor* not exposed as high-level wrapper methods)
# ---------------------------------------------------------------------------

def tensor_create(mccl, ep_group, ndim, datatype, tag, data, *sizes):
    tensor = mcclNDTensor_t()
    padded = list(sizes) + [1] * (5 - len(sizes))
    mccl.MCCL_CHECK(mccl._funcs["mcclEpTensorCreate"](
        ep_group, ctypes.byref(tensor),
        ctypes.c_uint(ndim), ctypes.c_int(datatype), ctypes.c_int(tag),
        data,
        ctypes.c_uint(padded[0]), ctypes.c_uint(padded[1]),
        ctypes.c_uint(padded[2]), ctypes.c_uint(padded[3]),
        ctypes.c_uint(padded[4]),
    ))
    return tensor


def tensor_destroy(mccl, ep_group, tensor):
    mccl.MCCL_CHECK(mccl._funcs["mcclEpNDTensorDestroy"](ep_group, tensor))


def tensor_get_data(mccl, tensor):
    data = ctypes.c_void_p()
    mccl.MCCL_CHECK(mccl._funcs["mcclEpTensorGetData"](tensor, ctypes.byref(data)))
    return data


def make_ep_tensor_desc(
    mccl,
    tensor,
    data_type,
    num_tokens,
    hidden_dim,
    num_topk=0,
    flags=mcclEpTensorFlags_t.MCCL_EP_TENSOR_FLAG_NONE,
):
    desc = mcclEpTensor_t()
    desc.size = ctypes.sizeof(mcclEpTensor_t)
    desc.magic = MCCL_EP_TENSOR_MAGIC
    if tensor is not None:
        desc.data = tensor_get_data(mccl, tensor)
    desc.datatype = data_type
    desc.flags = flags
    desc.ndim = 1 if hidden_dim == 0 and num_topk == 0 else 2
    sizes = (ctypes.c_size_t * desc.ndim)()
    sizes[0] = num_tokens
    if desc.ndim > 1:
        sizes[1] = num_topk if num_topk != 0 else hidden_dim
    desc.sizes = sizes
    desc._sizes_storage = sizes
    return desc


def make_ep_layout_info(layout, rows, columns, ranks):
    del layout, rows, columns, ranks
    info = mcclEpLayoutInfo_t()
    info.size = ctypes.sizeof(mcclEpLayoutInfo_t)
    info.magic = MCCL_EP_MAGIC
    return info


# ---------------------------------------------------------------------------
# bfloat16 conversion (matches the C++ float_to_bf16 exactly)
# ---------------------------------------------------------------------------

def float_to_bf16(f):
    x = struct.unpack("I", struct.pack("f", f))[0]
    rounding_bias = 0x00007FFF + ((x >> 16) & 1)
    return ((x + rounding_bias) >> 16) & 0xFFFF


# ---------------------------------------------------------------------------
# Custom allocator callbacks (matching torchMalloc / torchFree in ep_test.cu)
# ---------------------------------------------------------------------------

@mcclEpAllocFn_t
def _alloc_fn(ptr, size, context):
    del context
    return _musa_rt.musaMalloc(ptr, size)


@mcclEpFreeFn_t
def _free_fn(ptr, context):
    del context
    # ptr arrives as a Python int from the CFUNCTYPE c_void_p parameter.
    # With argtypes set on musaFree, ctypes auto-converts to c_void_p.
    return _musa_rt.musaFree(ptr)


# ---------------------------------------------------------------------------
# DJB2 hostname hash (matches getHostHash in ep_test.cu)
# ---------------------------------------------------------------------------

def _host_hash(name):
    h = 5381
    for c in name:
        h = ((h << 5) + h + ord(c)) & 0xFFFFFFFFFFFFFFFF
    return h


# ---------------------------------------------------------------------------
# Main test
# ---------------------------------------------------------------------------

def main():  # noqa: C901 — intentionally kept as a single function to mirror ep_test.cu
    mpi_comm = MPI.COMM_WORLD
    my_rank = mpi_comm.Get_rank()
    n_ranks = mpi_comm.Get_size()

    # -- argument parsing (same flags as the C++ test) ----------------------
    parser = argparse.ArgumentParser(description="EP Test (Python)")
    parser.add_argument("-a", choices=["ll", "ht"], default="ll", help="Algorithm mode")
    parser.add_argument("-m", action="store_true", help="Disable max_dispatch_tokens_per_rank (HT only)")
    parser.add_argument("-s", choices=["none", "dispatch", "combine", "both"], default="none",
                        help="Send-only mode")
    parser.add_argument("-c", action="store_true", help="Enable cached mode (HT only)")
    parser.add_argument("-r", action="store_true", help="Enable random mode")
    parser.add_argument("-t", type=int, default=50, help="Number of tokens")
    parser.add_argument("-d", type=int, default=7168, help="Hidden dimension size")
    args = parser.parse_args()

    algorithm = (mcclEpAlgorithm_t.MCCL_EP_ALGO_LOW_LATENCY
                 if args.a == "ll" else mcclEpAlgorithm_t.MCCL_EP_ALGO_HIGH_THROUGHPUT)
    disable_max_tokens = args.m
    dispatch_send_only = args.s in ("dispatch", "both")
    combine_send_only = args.s in ("combine", "both")
    cached_mode = args.c
    random_mode = args.r
    num_tokens = args.t
    hidden = args.d

    if n_ranks not in (2, 4) and n_ranks % 8 != 0:
        if my_rank == 0:
            print("Error: nRanks must be 2, 4 or multiple of 8 for this test")
        sys.exit(1)

    if disable_max_tokens:
        if my_rank == 0:
            if algorithm != mcclEpAlgorithm_t.MCCL_EP_ALGO_HIGH_THROUGHPUT:
                print("Error: -m is only applicable to HT mode (-a ht)")
            else:
                print("Error: -m (MCCL_EP_AUTO for max_dispatch_tokens_per_rank) is not yet supported.\n"
                      "       This feature will be available in a future release for HT mode.")
        sys.exit(1)

    # -- derived parameters -------------------------------------------------
    ELEMENTS_TESTED_PER_TOKEN = 10
    top_k = min(8, n_ranks)
    num_experts = min(256, top_k * n_ranks)
    num_local_experts = num_experts // n_ranks
    local_experts_start = num_local_experts * my_rank
    local_experts_end = local_experts_start + num_local_experts

    if num_experts % n_ranks != 0:
        if my_rank == 0:
            print(f"Error: num_experts ({num_experts}) must be divisible by nRanks ({n_ranks})")
        sys.exit(1)
    if top_k > num_local_experts:
        if my_rank == 0:
            print(f"Error: top_k ({top_k}) must be <= num_local_experts ({num_local_experts})")
        sys.exit(1)

    # -- calculate localRank via hostname hash (same as C++ test) -----------
    hostname = MPI.Get_processor_name().split(".")[0]
    my_hash = _host_hash(hostname)
    all_hashes = mpi_comm.allgather(my_hash)
    local_rank = sum(1 for p in range(my_rank) if all_hashes[p] == my_hash)

    # -- MUSA setup ---------------------------------------------------------
    musa_set_device(local_rank)
    stream = musa_stream_create()

    # -- MCCL setup ---------------------------------------------------------
    mccl = MCCLLibrary()

    if my_rank == 0:
        unique_id = mccl.mcclGetUniqueId()
    else:
        unique_id = mcclUniqueId()

    id_bytes = bytearray(unique_id.internal)
    id_bytes = mpi_comm.bcast(id_bytes, root=0)
    for i in range(128):
        unique_id.internal[i] = id_bytes[i]

    comm = mccl.mcclCommInitRank(n_ranks, unique_id, my_rank)

    # -- EP group -----------------------------------------------------------
    config = mcclEpGroupConfig_t()
    config.size = ctypes.sizeof(mcclEpGroupConfig_t)
    config.magic = MCCL_EP_MAGIC
    config.version = MCCL_EP_API_VERSION
    config.algorithm = algorithm
    config.num_experts_per_rank = num_local_experts
    config.max_dispatch_tokens_per_rank = MCCL_EP_AUTO if disable_max_tokens else num_tokens
    config.max_recv_tokens_per_rank = MCCL_EP_AUTO
    config.max_token_bytes = hidden * 2  # bfloat16
    config.rdma_buffer_size = MCCL_EP_AUTO
    config.num_qp_per_rank = MCCL_EP_AUTO
    config.num_channels = MCCL_EP_AUTO
    config.alloc.alloc_fn = _alloc_fn
    config.alloc.free_fn = _free_fn

    is_ll = algorithm == mcclEpAlgorithm_t.MCCL_EP_ALGO_LOW_LATENCY
    algorithm_name = "LOW_LATENCY" if is_ll else "HIGH_THROUGHPUT"
    extra = " (no max_dispatch_tokens_per_rank)" if disable_max_tokens else ""
    print(f"Rank {my_rank}: Testing mcclEpCreateGroup with algorithm: {algorithm_name}{extra}")

    ep_group = mccl.mcclEpCreateGroup(comm, config)

    # -- topk_idx tensor [num_tokens, top_k] int64 --------------------------
    topk_idx = tensor_create(
        mccl, ep_group, 2, mcclDataTypeEnum.mcclInt64,
        mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOPK_IDX,
        None, num_tokens, top_k,
    )

    topk_idx_host = (ctypes.c_int64 * (num_tokens * top_k))()
    if random_mode:
        random.seed(my_rank + 42)
        for i in range(num_tokens):
            first_expert = random.randint(0, num_experts - 1)
            topk_idx_host[i * top_k] = first_expert
            for j in range(1, top_k):
                topk_idx_host[i * top_k + j] = (first_expert + j) % num_experts
        if my_rank == 0:
            print("Random mode enabled: first expert random, rest deterministic (no repetitions)")
    else:
        for i in range(num_tokens):
            for j in range(top_k):
                topk_idx_host[i * top_k + j] = (local_experts_end + j) % num_experts

    topk_idx_data = tensor_get_data(mccl, topk_idx)
    musa_memcpy(topk_idx_data, topk_idx_host, num_tokens * top_k * 8, MUSA_MEMCPY_H2D)

    # -- recv_expert_counter for handle (only when disable_max_tokens) ------
    handle_local_tensors = []
    handle_recv_expert_counter = None
    recv_counter_host_ptr = None
    if disable_max_tokens:
        recv_counter_host_ptr = musa_host_alloc(num_local_experts * 4)
        handle_recv_expert_counter = tensor_create(
            mccl, ep_group, 1, mcclDataTypeEnum.mcclInt32,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST,
            recv_counter_host_ptr, num_local_experts,
        )
        handle_local_tensors.append(handle_recv_expert_counter)

    # -- EP handle ----------------------------------------------------------
    print(f"Rank {my_rank}: Testing mcclEpCreateHandle")
    topk_idx_desc = make_ep_tensor_desc(
        mccl, topk_idx, mcclDataTypeEnum.mcclInt64, num_tokens, 0, top_k)
    handle_counter_desc = None
    if handle_recv_expert_counter is not None:
        handle_counter_desc = make_ep_tensor_desc(
            mccl, handle_recv_expert_counter, mcclDataTypeEnum.mcclInt32,
            num_local_experts, 0, 0, mcclEpTensorFlags_t.MCCL_EP_TENSOR_FLAG_HOST)
    handle_config = mcclEpHandleConfig_t()
    handle_config.size = ctypes.sizeof(mcclEpHandleConfig_t)
    handle_config.magic = MCCL_EP_MAGIC
    handle_layout_info = make_ep_layout_info(
        mcclEpLayout_t.MCCL_EP_LAYOUT_EXPERT_MAJOR if is_ll else mcclEpLayout_t.MCCL_EP_LAYOUT_FLAT,
        num_tokens, hidden, n_ranks)
    if handle_counter_desc is not None:
        handle_layout_info.expert_counters = ctypes.pointer(handle_counter_desc)
    ep_handle = mccl.mcclEpCreateHandle(
        ep_group,
        mcclEpLayout_t.MCCL_EP_LAYOUT_EXPERT_MAJOR if is_ll else mcclEpLayout_t.MCCL_EP_LAYOUT_FLAT,
        topk_idx_desc, handle_layout_info, handle_config, stream,
    )
    musa_stream_synchronize(stream)

    if disable_max_tokens:
        num_recv_tokens = mccl.mcclEpHandleGetNumRecvTokens(ep_handle)
    else:
        num_recv_tokens = config.max_dispatch_tokens_per_rank * num_local_experts
    assert num_recv_tokens > 0

    # -- dispatch config ----------------------------------------------------
    dispatch_config = mcclEpDispatchConfig_t()
    dispatch_config.size = ctypes.sizeof(mcclEpDispatchConfig_t)
    dispatch_config.magic = MCCL_EP_MAGIC
    dispatch_config.round_scales = 0
    dispatch_config.send_only = int(dispatch_send_only)

    # -- input/output tensors for dispatch ----------------------------------
    input_tokens = tensor_create(
        mccl, ep_group, 2, mcclDataTypeEnum.mcclBfloat16,
        mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS,
        None, num_tokens, hidden,
    )

    topk_weights = tensor_create(
        mccl, ep_group, 2, mcclDataTypeEnum.mcclFloat32,
        mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS,
        None, num_tokens, top_k,
    )

    if is_ll:
        output_tokens = tensor_create(
            mccl, ep_group, 3, mcclDataTypeEnum.mcclBfloat16,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS,
            None, num_local_experts, config.max_dispatch_tokens_per_rank * n_ranks, hidden,
        )
    else:
        output_tokens = tensor_create(
            mccl, ep_group, 2, mcclDataTypeEnum.mcclBfloat16,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS,
            None, num_recv_tokens, hidden,
        )

    local_tensor_recv_count = None
    if is_ll:
        local_tensor_recv_count = tensor_create(
            mccl, ep_group, 1, mcclDataTypeEnum.mcclInt32,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE,
            None, num_local_experts,
        )

    output_topk_weights = None
    output_topk_idx = None
    if not is_ll:
        output_topk_weights = tensor_create(
            mccl, ep_group, 2, mcclDataTypeEnum.mcclFloat32,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS,
            None, num_recv_tokens, top_k,
        )
        output_topk_idx = tensor_create(
            mccl, ep_group, 2, mcclDataTypeEnum.mcclInt64,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOPK_IDX,
            None, num_recv_tokens, top_k,
        )

    # -- fill input tokens: first ELEMENTS_TESTED_PER_TOKEN elems = 0x1000 + rank
    input_host = (ctypes.c_uint16 * (num_tokens * hidden))()
    for i in range(num_tokens):
        for j in range(ELEMENTS_TESTED_PER_TOKEN):
            input_host[i * hidden + j] = 0x1000 + my_rank
    input0_data = tensor_get_data(mccl, input_tokens)
    musa_memcpy(input0_data, input_host, num_tokens * hidden * 2, MUSA_MEMCPY_H2D)

    # -- fill topk_weights: 1.0 / top_k
    tw_host = (ctypes.c_float * (num_tokens * top_k))()
    for i in range(num_tokens * top_k):
        tw_host[i] = 1.0 / top_k
    tw_data = tensor_get_data(mccl, topk_weights)
    musa_memcpy(tw_data, tw_host, num_tokens * top_k * 4, MUSA_MEMCPY_H2D)

    # -- dispatch -----------------------------------------------------------
    print(f"Rank {my_rank}: Testing mcclEpDispatch (send_only={'true' if dispatch_send_only else 'false'})")
    dispatch_input = mcclEpDispatchInput_t()
    dispatch_input.size = ctypes.sizeof(mcclEpDispatchInput_t)
    dispatch_input.magic = MCCL_EP_MAGIC
    dispatch_input_tokens = make_ep_tensor_desc(
        mccl, input_tokens, mcclDataTypeEnum.mcclBfloat16, num_tokens, hidden)
    dispatch_input.tokens = ctypes.pointer(dispatch_input_tokens)
    dispatch_input_topk_weights = None
    if not is_ll:
        dispatch_input_topk_weights = make_ep_tensor_desc(
            mccl, topk_weights, mcclDataTypeEnum.mcclFloat32, num_tokens, 0, top_k)
        dispatch_input.topk_weights = ctypes.pointer(dispatch_input_topk_weights)

    dispatch_output = mcclEpDispatchOutput_t()
    dispatch_output.size = ctypes.sizeof(mcclEpDispatchOutput_t)
    dispatch_output.magic = MCCL_EP_MAGIC
    if is_ll:
        dispatch_output_tokens = make_ep_tensor_desc(
            mccl, output_tokens, mcclDataTypeEnum.mcclBfloat16,
            config.max_dispatch_tokens_per_rank * n_ranks, hidden)
        dispatch_output.tokens = ctypes.pointer(dispatch_output_tokens)
        dispatch_output_counter = make_ep_tensor_desc(
            mccl, local_tensor_recv_count, mcclDataTypeEnum.mcclInt32, num_local_experts, 0)
    else:
        dispatch_output_tokens = make_ep_tensor_desc(
            mccl, output_tokens, mcclDataTypeEnum.mcclBfloat16, num_recv_tokens, hidden)
        dispatch_output.tokens = ctypes.pointer(dispatch_output_tokens)
        dispatch_output_topk_weights = make_ep_tensor_desc(
            mccl, output_topk_weights, mcclDataTypeEnum.mcclFloat32, num_recv_tokens, 0, top_k)
        dispatch_output.topk_weights = ctypes.pointer(dispatch_output_topk_weights)
        dispatch_output_topk_idx = make_ep_tensor_desc(
            mccl, output_topk_idx, mcclDataTypeEnum.mcclInt64, num_recv_tokens, 0, top_k)
        dispatch_output.topk_idx = ctypes.pointer(dispatch_output_topk_idx)

    dispatch_layout = make_ep_layout_info(
        mcclEpLayout_t.MCCL_EP_LAYOUT_EXPERT_MAJOR if is_ll else mcclEpLayout_t.MCCL_EP_LAYOUT_FLAT,
        num_recv_tokens, hidden, n_ranks)
    if is_ll:
        dispatch_layout.expert_counters = ctypes.pointer(dispatch_output_counter)
    mccl.mcclEpDispatch(
        ep_handle, dispatch_input, dispatch_output, dispatch_layout, dispatch_config, stream,
    )

    print(f"Rank {my_rank}: Testing mcclEpComplete")
    mccl.mcclEpComplete(ep_handle, None, stream)
    musa_stream_synchronize(stream)

    # -- read recv_count ----------------------------------------------------
    recv_count_host = None
    should_free_recv_count = False
    if is_ll:
        recv_count_host = (ctypes.c_int * num_local_experts)()
        lt0_data = tensor_get_data(mccl, local_tensor_recv_count)
        musa_memcpy(recv_count_host, lt0_data, num_local_experts * 4, MUSA_MEMCPY_D2H)
        should_free_recv_count = True
    elif disable_max_tokens and handle_recv_expert_counter is not None:
        hlt0_data = tensor_get_data(mccl, handle_recv_expert_counter)
        recv_count_host = ctypes.cast(hlt0_data, ctypes.POINTER(ctypes.c_int))

    recv_from_expert_start = (local_experts_start + num_experts - num_local_experts) % num_experts
    recv_rank = recv_from_expert_start // num_local_experts

    # -- verify dispatch output ---------------------------------------------
    dispatch_check_passed = True
    first_dispatch_output0_host = None

    if not random_mode and is_ll and recv_count_host is not None:
        total_elems = num_local_experts * config.max_dispatch_tokens_per_rank * n_ranks * hidden
        output_host = (ctypes.c_uint16 * total_elems)()
        out0_data = tensor_get_data(mccl, output_tokens)
        musa_memcpy(output_host, out0_data, total_elems * 2, MUSA_MEMCPY_D2H)

        for e in range(num_local_experts):
            expected_count = num_tokens
            if recv_count_host[e] != expected_count:
                print(f"Recv_count check failed! Rank {my_rank}, expert {e}: "
                      f"expected {expected_count}, got {recv_count_host[e]}")
                dispatch_check_passed = False
                break
            max_t = config.max_dispatch_tokens_per_rank * n_ranks
            for t in range(min(recv_count_host[e], max_t)):
                token_off = (e * max_t + t) * hidden
                for j in range(ELEMENTS_TESTED_PER_TOKEN):
                    expected = 0x1000 + recv_rank
                    actual = output_host[token_off + j]
                    if actual != expected:
                        print(f"Dispatch data check failed! Rank {my_rank}, expert {e}, "
                              f"token {t}, element {j}: expected {expected}, got {actual}")
                        dispatch_check_passed = False
                        break
                if not dispatch_check_passed:
                    break
            if not dispatch_check_passed:
                break

    elif not random_mode:
        if recv_count_host is not None:
            for e in range(num_local_experts):
                expected_count = num_tokens
                if recv_count_host[e] != expected_count:
                    print(f"Recv_count check failed! Rank {my_rank}, expert {e}: "
                          f"expected {expected_count}, got {recv_count_host[e]}")
                    dispatch_check_passed = False
                    break

        output_host = (ctypes.c_uint16 * (num_recv_tokens * hidden))()
        out0_data = tensor_get_data(mccl, output_tokens)
        musa_memcpy(output_host, out0_data, num_recv_tokens * hidden * 2, MUSA_MEMCPY_D2H)
        check_count = num_recv_tokens if disable_max_tokens else num_tokens
        for i in range(check_count):
            for j in range(ELEMENTS_TESTED_PER_TOKEN):
                expected = 0x1000 + recv_rank
                actual = output_host[i * hidden + j]
                if actual != expected:
                    print(f"Dispatch check failed! Rank {my_rank}, token {i}, "
                          f"element {j}: expected {expected}, got {actual}")
                    dispatch_check_passed = False
                    break
            if not dispatch_check_passed:
                break
        first_dispatch_output0_host = output_host

    # recv_count cleanup (matches C++ should_free_recv_count logic)
    del should_free_recv_count

    # -- verify HT recv_topk_weights / recv_topk_idx -----------------------
    if not random_mode and not is_ll:
        recv_tw = (ctypes.c_float * (num_recv_tokens * top_k))()
        out1_data = tensor_get_data(mccl, output_topk_weights)
        musa_memcpy(recv_tw, out1_data, num_recv_tokens * top_k * 4, MUSA_MEMCPY_D2H)

        recv_ti = (ctypes.c_int64 * (num_recv_tokens * top_k))()
        out2_data = tensor_get_data(mccl, output_topk_idx)
        musa_memcpy(recv_ti, out2_data, num_recv_tokens * top_k * 8, MUSA_MEMCPY_D2H)

        ht_outputs_valid = True
        print(f"Rank {my_rank}: Verifying recv_topk_weights and recv_topk_idx")
        expected_weight = 1.0 / top_k
        weight_errors = 0
        idx_errors = 0

        for i in range(num_tokens):
            for j in range(top_k):
                off = i * top_k + j
                if recv_tw[off] != expected_weight:
                    if weight_errors < 5:
                        print(f"Rank {my_rank}: recv_topk_weights[{i}][{j}] = {recv_tw[off]}, "
                              f"expected {expected_weight}")
                    weight_errors += 1
                    ht_outputs_valid = False
                idx_val = recv_ti[off]
                if idx_val < 0 or idx_val >= num_experts:
                    if idx_errors < 5:
                        print(f"Rank {my_rank}: recv_topk_idx[{i}][{j}] = {idx_val}, "
                              f"expected range [0, {num_experts})")
                    idx_errors += 1
                    ht_outputs_valid = False

        if weight_errors > 0:
            print(f"Rank {my_rank}: recv_topk_weights verification failed with {weight_errors} errors")
        if idx_errors > 0:
            print(f"Rank {my_rank}: recv_topk_idx verification failed with {idx_errors} errors")
        if ht_outputs_valid:
            print(f"Rank {my_rank}: {algorithm_name} mode recv_topk_weights and recv_topk_idx verification passed")
        else:
            dispatch_check_passed = False

    if random_mode:
        print(f"Rank {my_rank}: {algorithm_name} Dispatch flow completed (random mode, checks skipped)")
    elif dispatch_check_passed:
        print(f"Rank {my_rank}: {algorithm_name} Dispatch flow passed successfully")
    else:
        print(f"Rank {my_rank}: Exiting test due to dispatch failure")
        sys.exit(1)

    # ===================================================================
    # Combine phase
    # ===================================================================
    print(f"Rank {my_rank}: Testing {algorithm_name} Combine flow")

    if is_ll:
        expert_outputs = tensor_create(
            mccl, ep_group, 3, mcclDataTypeEnum.mcclBfloat16,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS,
            None, num_local_experts, config.max_dispatch_tokens_per_rank * n_ranks, hidden,
        )
        eo_host = (ctypes.c_uint16 * (config.max_dispatch_tokens_per_rank * hidden))()
        for t in range(config.max_dispatch_tokens_per_rank):
            for j in range(ELEMENTS_TESTED_PER_TOKEN):
                eo_host[t * hidden + j] = float_to_bf16(float((j + 1) * 2))
        eo_data = tensor_get_data(mccl, expert_outputs)
        for e in range(num_local_experts):
            offset_bytes = e * config.max_dispatch_tokens_per_rank * hidden * n_ranks * 2
            dst = ctypes.c_void_p(eo_data.value + offset_bytes)
            musa_memcpy(dst, eo_host, config.max_dispatch_tokens_per_rank * hidden * 2, MUSA_MEMCPY_H2D)
    else:
        expert_outputs = tensor_create(
            mccl, ep_group, 2, mcclDataTypeEnum.mcclBfloat16,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS,
            None, num_recv_tokens, hidden,
        )
        eo_host = (ctypes.c_uint16 * (num_recv_tokens * hidden))()
        for t in range(num_recv_tokens):
            for j in range(ELEMENTS_TESTED_PER_TOKEN):
                eo_host[t * hidden + j] = float_to_bf16(float((j + 1) * 2))
        eo_data = tensor_get_data(mccl, expert_outputs)
        musa_memcpy(eo_data, eo_host, num_recv_tokens * hidden * 2, MUSA_MEMCPY_H2D)

    combined_output = tensor_create(
        mccl, ep_group, 2, mcclDataTypeEnum.mcclBfloat16,
        mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS,
        None, num_tokens, hidden,
    )

    print(f"Rank {my_rank}: Testing mcclEpCombine (send_only={'true' if combine_send_only else 'false'})")
    combine_input = mcclEpCombineInput_t()
    combine_input.size = ctypes.sizeof(mcclEpCombineInput_t)
    combine_input.magic = MCCL_EP_MAGIC
    if is_ll:
        combine_input_tokens = make_ep_tensor_desc(
            mccl, expert_outputs, mcclDataTypeEnum.mcclBfloat16,
            config.max_dispatch_tokens_per_rank * n_ranks, hidden)
        combine_input.tokens = ctypes.pointer(combine_input_tokens)
        combine_input_topk_weights = make_ep_tensor_desc(
            mccl, topk_weights, mcclDataTypeEnum.mcclFloat32, num_tokens, 0, top_k)
        combine_input.topk_weights = ctypes.pointer(combine_input_topk_weights)
    else:
        combine_input_tokens = make_ep_tensor_desc(
            mccl, expert_outputs, mcclDataTypeEnum.mcclBfloat16, num_recv_tokens, hidden)
        combine_input.tokens = ctypes.pointer(combine_input_tokens)

    combine_output = mcclEpCombineOutput_t()
    combine_output.size = ctypes.sizeof(mcclEpCombineOutput_t)
    combine_output.magic = MCCL_EP_MAGIC
    combine_output_tokens = make_ep_tensor_desc(
        mccl, combined_output, mcclDataTypeEnum.mcclBfloat16, num_tokens, hidden)
    combine_output.tokens = ctypes.pointer(combine_output_tokens)
    combine_config = mcclEpCombineConfig_t()
    combine_config.size = ctypes.sizeof(mcclEpCombineConfig_t)
    combine_config.magic = MCCL_EP_MAGIC
    combine_config.send_only = int(combine_send_only)
    mccl.mcclEpCombine(
        ep_handle, combine_input, combine_output, combine_config, stream,
    )

    mccl.mcclEpComplete(ep_handle, None, stream)
    musa_stream_synchronize(stream)

    # -- verify combine output ---------------------------------------------
    combine_errors = 0
    if not random_mode:
        co_host = (ctypes.c_uint16 * (num_tokens * hidden))()
        co_data = tensor_get_data(mccl, combined_output)
        musa_memcpy(co_host, co_data, num_tokens * hidden * 2, MUSA_MEMCPY_D2H)

        for i in range(num_tokens):
            for j in range(ELEMENTS_TESTED_PER_TOKEN):
                expected = float_to_bf16(float((j + 1) * 2))
                actual = co_host[i * hidden + j]
                if actual != expected:
                    print(f"Combine check failed! Rank {my_rank}, token {i}, "
                          f"element {j}: expected {expected}, got {actual}")
                    combine_errors += 1
                    if combine_errors >= 5:
                        break
            if combine_errors >= 5:
                break

    if random_mode:
        print(f"Rank {my_rank}: Combine flow completed (random mode, checks skipped)")
    elif combine_errors == 0:
        print(f"Rank {my_rank}: Combine verification PASSED! "
              f"All {num_tokens} tokens with {hidden} elements each correctly combined")
    else:
        print(f"Rank {my_rank}: Combine verification FAILED with {combine_errors} errors")
        print(f"Rank {my_rank}: Exiting test due to combine failure")
        sys.exit(1)

    # ===================================================================
    # Cached mode test (HT only — repeat dispatch + combine, compare)
    # ===================================================================
    if cached_mode:
        if is_ll:
            print(f"Rank {my_rank}: Error - cached mode is only supported in HT modes (not LL)")
            sys.exit(1)

        print(f"Rank {my_rank}: Testing cached mode ({algorithm_name})")

        # save first-phase outputs
        first_d0 = first_d1 = first_d2 = first_co = None
        if not random_mode:
            first_d0 = (ctypes.c_uint16 * (num_recv_tokens * hidden))()
            d0 = tensor_get_data(mccl, output_tokens)
            musa_memcpy(first_d0, d0, num_recv_tokens * hidden * 2, MUSA_MEMCPY_D2H)

            first_d1 = (ctypes.c_float * (num_recv_tokens * top_k))()
            d1 = tensor_get_data(mccl, output_topk_weights)
            musa_memcpy(first_d1, d1, num_recv_tokens * top_k * 4, MUSA_MEMCPY_D2H)

            first_d2 = (ctypes.c_int64 * (num_recv_tokens * top_k))()
            d2 = tensor_get_data(mccl, output_topk_idx)
            musa_memcpy(first_d2, d2, num_recv_tokens * top_k * 8, MUSA_MEMCPY_D2H)

            first_co = (ctypes.c_uint16 * (num_tokens * hidden))()
            co = tensor_get_data(mccl, combined_output)
            musa_memcpy(first_co, co, num_tokens * hidden * 2, MUSA_MEMCPY_D2H)

        # new output tensors for second dispatch
        cached_out_tokens = tensor_create(
            mccl, ep_group, 2, mcclDataTypeEnum.mcclBfloat16,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS,
            None, num_recv_tokens, hidden,
        )
        cached_combined_output = tensor_create(
            mccl, ep_group, 2, mcclDataTypeEnum.mcclBfloat16,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS,
            None, num_tokens, hidden,
        )
        cached_combined_tw = tensor_create(
            mccl, ep_group, 2, mcclDataTypeEnum.mcclFloat32,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS,
            None, num_tokens, top_k,
        )

        # topk_weights input for combine (copy from dispatch output)
        cached_ctw_in = tensor_create(
            mccl, ep_group, 2, mcclDataTypeEnum.mcclFloat32,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS,
            None, num_recv_tokens, top_k,
        )
        ctw_dst = tensor_get_data(mccl, cached_ctw_in)
        ctw_src = tensor_get_data(mccl, output_topk_weights)
        musa_memcpy(ctw_dst, ctw_src, num_recv_tokens * top_k * 4, MUSA_MEMCPY_D2D)

        # second dispatch (cached - only tokens, 1 input / 1 output)
        print(f"Rank {my_rank}: Testing cached mode - second mcclEpDispatch call "
              f"(send_only={'true' if dispatch_send_only else 'false'})")
        cached_dispatch_input = mcclEpDispatchInput_t()
        cached_dispatch_input.size = ctypes.sizeof(mcclEpDispatchInput_t)
        cached_dispatch_input.magic = MCCL_EP_MAGIC
        cached_dispatch_input_tokens = make_ep_tensor_desc(
            mccl, input_tokens, mcclDataTypeEnum.mcclBfloat16, num_tokens, hidden)
        cached_dispatch_input.tokens = ctypes.pointer(cached_dispatch_input_tokens)
        cached_dispatch_output = mcclEpDispatchOutput_t()
        cached_dispatch_output.size = ctypes.sizeof(mcclEpDispatchOutput_t)
        cached_dispatch_output.magic = MCCL_EP_MAGIC
        cached_dispatch_output_tokens = make_ep_tensor_desc(
            mccl, cached_out_tokens, mcclDataTypeEnum.mcclBfloat16, num_recv_tokens, hidden)
        cached_dispatch_output.tokens = ctypes.pointer(cached_dispatch_output_tokens)
        cached_dispatch_layout = make_ep_layout_info(
            mcclEpLayout_t.MCCL_EP_LAYOUT_FLAT, num_recv_tokens, hidden, n_ranks)
        mccl.mcclEpDispatch(
            ep_handle, cached_dispatch_input, cached_dispatch_output,
            cached_dispatch_layout, dispatch_config, stream,
        )

        print(f"Rank {my_rank}: Testing cached mode - second mcclEpComplete (dispatch)")
        mccl.mcclEpComplete(ep_handle, None, stream)
        musa_stream_synchronize(stream)

        print(f"Rank {my_rank}: Testing cached mode - second mcclEpCombine call "
              f"(send_only={'true' if combine_send_only else 'false'})")
        cached_combine_input = mcclEpCombineInput_t()
        cached_combine_input.size = ctypes.sizeof(mcclEpCombineInput_t)
        cached_combine_input.magic = MCCL_EP_MAGIC
        cached_combine_input_tokens = make_ep_tensor_desc(
            mccl, expert_outputs, mcclDataTypeEnum.mcclBfloat16, num_recv_tokens, hidden)
        cached_combine_input.tokens = ctypes.pointer(cached_combine_input_tokens)
        cached_combine_input_topk_weights = make_ep_tensor_desc(
            mccl, cached_ctw_in, mcclDataTypeEnum.mcclFloat32, num_recv_tokens, 0, top_k)
        cached_combine_input.topk_weights = ctypes.pointer(cached_combine_input_topk_weights)
        cached_combine_output = mcclEpCombineOutput_t()
        cached_combine_output.size = ctypes.sizeof(mcclEpCombineOutput_t)
        cached_combine_output.magic = MCCL_EP_MAGIC
        cached_combine_output_tokens = make_ep_tensor_desc(
            mccl, cached_combined_output, mcclDataTypeEnum.mcclBfloat16, num_tokens, hidden)
        cached_combine_output.tokens = ctypes.pointer(cached_combine_output_tokens)
        cached_combine_output_topk_weights = make_ep_tensor_desc(
            mccl, cached_combined_tw, mcclDataTypeEnum.mcclFloat32, num_tokens, 0, top_k)
        cached_combine_output.topk_weights = ctypes.pointer(cached_combine_output_topk_weights)
        mccl.mcclEpCombine(
            ep_handle, cached_combine_input, cached_combine_output, combine_config, stream,
        )

        print(f"Rank {my_rank}: Testing cached mode - second mcclEpComplete (combine)")
        mccl.mcclEpComplete(ep_handle, None, stream)
        musa_stream_synchronize(stream)

        # compare first vs second phase
        cached_dispatch_errors = 0
        cached_combine_errors = 0

        if not random_mode:
            sec_d0 = (ctypes.c_uint16 * (num_recv_tokens * hidden))()
            sd0 = tensor_get_data(mccl, cached_out_tokens)
            musa_memcpy(sec_d0, sd0, num_recv_tokens * hidden * 2, MUSA_MEMCPY_D2H)

            sec_co = (ctypes.c_uint16 * (num_tokens * hidden))()
            sco = tensor_get_data(mccl, cached_combined_output)
            musa_memcpy(sec_co, sco, num_tokens * hidden * 2, MUSA_MEMCPY_D2H)

            sec_tw = (ctypes.c_float * (num_tokens * top_k))()
            stw = tensor_get_data(mccl, cached_combined_tw)
            musa_memcpy(sec_tw, stw, num_tokens * top_k * 4, MUSA_MEMCPY_D2H)

            for i in range(num_recv_tokens * hidden):
                if first_d0[i] != sec_d0[i]:
                    if cached_dispatch_errors < 5:
                        print(f"Rank {my_rank}: Cached dispatch output0 mismatch at {i}: "
                              f"first={first_d0[i]}, second={sec_d0[i]}")
                    cached_dispatch_errors += 1

            for i in range(num_tokens * hidden):
                if first_co[i] != sec_co[i]:
                    if cached_combine_errors < 5:
                        print(f"Rank {my_rank}: Cached combine output mismatch at {i}: "
                              f"first={first_co[i]}, second={sec_co[i]}")
                    cached_combine_errors += 1

            expected_w = 1.0 / top_k
            for i in range(num_tokens * top_k):
                if sec_tw[i] != expected_w:
                    if cached_combine_errors < 5:
                        print(f"Rank {my_rank}: Cached combine topk_weights mismatch at {i}: "
                              f"expected={expected_w}, got={sec_tw[i]}")
                    cached_combine_errors += 1

        if random_mode:
            print(f"Rank {my_rank}: Cached mode completed (random mode, checks skipped)")
        elif cached_dispatch_errors == 0 and cached_combine_errors == 0:
            print(f"Rank {my_rank}: Cached mode verification PASSED - dispatch and combine outputs match")
        else:
            print(f"Rank {my_rank}: Cached mode verification FAILED - "
                  f"dispatch errors: {cached_dispatch_errors}, combine errors: {cached_combine_errors}")
            sys.exit(1)

        # cleanup cached tensors
        tensor_destroy(mccl, ep_group, cached_out_tokens)
        tensor_destroy(mccl, ep_group, cached_combined_output)
        tensor_destroy(mccl, ep_group, cached_combined_tw)
        tensor_destroy(mccl, ep_group, cached_ctw_in)

        print(f"Rank {my_rank}: Cached mode - second dispatch and combine calls completed successfully")

    # ===================================================================
    # Cleanup — all tensor destroys must happen before mcclEpGroupDestroy
    # because GroupDestroy free()s the ep_group struct whose free_fn is
    # needed by TensorDestroy to release owned device memory.
    # ===================================================================
    tensor_destroy(mccl, ep_group, expert_outputs)
    tensor_destroy(mccl, ep_group, topk_weights)
    tensor_destroy(mccl, ep_group, combined_output)
    tensor_destroy(mccl, ep_group, topk_idx)
    if disable_max_tokens and handle_recv_expert_counter is not None:
        rc_data = tensor_get_data(mccl, handle_recv_expert_counter)
        musa_free_host(rc_data)
        tensor_destroy(mccl, ep_group, handle_recv_expert_counter)
    tensor_destroy(mccl, ep_group, input_tokens)
    tensor_destroy(mccl, ep_group, output_tokens)
    if not is_ll:
        tensor_destroy(mccl, ep_group, output_topk_weights)
        tensor_destroy(mccl, ep_group, output_topk_idx)
    if is_ll:
        tensor_destroy(mccl, ep_group, local_tensor_recv_count)

    mccl.mcclEpHandleDestroy(ep_handle)
    mccl.mcclEpGroupDestroy(ep_group)

    # mcclCommDestroy (not exposed in wrapper — call underlying library)
    _mccl_base = MCCLLibrary._mccl_base_lib or mccl.lib
    _mccl_base.mcclCommDestroy(comm)

    musa_device_reset()
    print(f"[MPI Rank {my_rank}] Success ")


if __name__ == "__main__":
    main()
