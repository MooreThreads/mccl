#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure Python ctypes wrapper for MCCL with EP extensions.

This module provides a zero-compilation interface to MCCL EP by directly
loading the shared library and wrapping its functions using ctypes.
"""

import ctypes
import ctypes.util
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

# Optional torch import for communicator creation
try:
    import torch
    import torch.distributed as dist
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
    torch = None
    dist = None

if TYPE_CHECKING:
    from typing import Type

# Type Definitions
mcclResult_t = ctypes.c_int
mcclComm_t = ctypes.c_void_p
musaStream_t = ctypes.c_void_p
buffer_type = ctypes.c_void_p
mcclDataType_t = ctypes.c_int

# EP-specific types (opaque pointers)
mcclEpGroup_t = ctypes.c_void_p
mcclEpHandle_t = ctypes.c_void_p

# Allocator callback function types:
# typedef musaError_t (*mcclEpAllocFn_t)(void** ptr, size_t size, void* context);
# typedef musaError_t (*mcclEpFreeFn_t)(void* ptr, void* context);
mcclEpAllocFn_t = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_void_p)
mcclEpFreeFn_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)

# musaError_t values
MUSA_SUCCESS = 0
MUSA_ERROR_MEMORY_ALLOCATION = 2
MCCL_EP_MAGIC = 0xC00FFFEE
MCCL_EP_TENSOR_MAGIC = 0xCAFECAFE
MCCL_EP_API_VERSION = 1
MCCL_EP_AUTO = 0


class mcclUniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * 128)]


class mcclDataTypeEnum:
    """MCCL data type enumerations."""
    mcclInt8 = 0
    mcclUint8 = 1
    mcclInt32 = 2
    mcclInt64 = 4
    mcclFloat16 = 6
    mcclFloat32 = 7
    mcclFloat64 = 8
    mcclBfloat16 = 9

    @classmethod
    def from_torch(cls, dtype) -> int:
        """Convert torch.dtype to MCCL data type enum.

        Note: Requires PyTorch to be installed.
        """
        if not HAVE_TORCH:
            raise RuntimeError("from_torch() requires PyTorch to be installed")

        dtype_map = {
            torch.int8: cls.mcclInt8,
            torch.uint8: cls.mcclUint8,
            torch.int32: cls.mcclInt32,
            torch.int64: cls.mcclInt64,
            torch.float16: cls.mcclFloat16,
            torch.float32: cls.mcclFloat32,
            torch.float64: cls.mcclFloat64,
            torch.bfloat16: cls.mcclBfloat16,
        }
        if dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype: {dtype}")
        return dtype_map[dtype]


class mcclEpTensorFlags_t:
    MCCL_EP_TENSOR_FLAG_NONE = 0
    MCCL_EP_TENSOR_FLAG_HOST = 1


class mcclEpTensorTag_t:
    """Tensor tags for MCCL EP operations."""
    MCCL_EP_TENSOR_TAG_NONE = 0
    MCCL_EP_TENSOR_TAG_TOKENS = 1
    MCCL_EP_TENSOR_TAG_TOPK_IDX = 2
    MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS = 3
    MCCL_EP_TENSOR_TAG_SCALES = 4
    MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE = 5
    MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST = 6
    MCCL_EP_TENSOR_TAG_TOKENS_PER_EXPERTS = 7


class mcclEpAlgorithm_t:
    MCCL_EP_ALGO_LOW_LATENCY = 0
    MCCL_EP_ALGO_HIGH_THROUGHPUT = 1


class mcclEpLayout_t:
    MCCL_EP_LAYOUT_UNSET = 0
    MCCL_EP_LAYOUT_EXPERT_MAJOR = 1
    MCCL_EP_LAYOUT_RANK_MAJOR = 2
    MCCL_EP_LAYOUT_FLAT = 3


class mcclEpPassDirection_t:
    MCCL_EP_FWD_PASS = 0
    MCCL_EP_BWD_PASS = 1
    MCCL_EP_PASS_DIR_FORWARD = MCCL_EP_FWD_PASS
    MCCL_EP_PASS_DIR_BACKWARD = MCCL_EP_BWD_PASS


# mcclNDTensor_t is an opaque pointer type
mcclNDTensor_t = ctypes.c_void_p


class mcclEpAllocator_t(ctypes.Structure):
    _fields_ = [
        ("alloc_fn", mcclEpAllocFn_t),
        ("free_fn", mcclEpFreeFn_t),
        ("context", ctypes.c_void_p),
    ]


class mcclEpTensor_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
        ("ndim", ctypes.c_uint),
        ("datatype", ctypes.c_int),
        ("data", ctypes.c_void_p),
        ("win_hdl", ctypes.c_void_p),
        ("win_offset", ctypes.c_uint64),
        ("sizes", ctypes.POINTER(ctypes.c_size_t)),
        ("flags", ctypes.c_int),
    ]


class mcclEpTensorAllocConfig_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
    ]


class mcclEpLayoutInfo_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
        ("expert_counters", ctypes.POINTER(mcclEpTensor_t)),
        ("src_rank_counters", ctypes.POINTER(mcclEpTensor_t)),
        ("expert_offsets", ctypes.POINTER(mcclEpTensor_t)),
        ("recv_total_counter", ctypes.POINTER(mcclEpTensor_t)),
    ]


class mcclEpGroupConfig_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
        ("version", ctypes.c_uint),
        ("algorithm", ctypes.c_int),
        ("num_experts", ctypes.c_uint),
        ("max_dispatch_tokens_per_rank", ctypes.c_uint),
        ("max_recv_tokens_per_rank", ctypes.c_uint),
        ("max_token_bytes", ctypes.c_uint),
        ("rdma_buffer_size", ctypes.c_ulong),
        ("num_qp_per_rank", ctypes.c_uint),
        ("num_channels", ctypes.c_uint),
        ("max_num_sms", ctypes.c_uint),
        ("alloc", mcclEpAllocator_t),
        ("enable_mask", ctypes.c_uint),
        ("timeout_ns", ctypes.c_uint64),
        ("num_experts_per_rank", ctypes.c_uint),
        ("num_ranks_per_node", ctypes.c_uint),
        ("num_nodes", ctypes.c_uint),
        ("use_fp8", ctypes.c_uint),
    ]


class mcclEpHandleConfig_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
        ("dispatch_output_per_expert_alignment", ctypes.c_size_t),
        ("use_fp8", ctypes.c_uint),
        ("pass_direction", ctypes.c_int),
    ]


class mcclEpDispatchConfig_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
        ("send_only", ctypes.c_uint),
        ("round_scales", ctypes.c_uint),
        ("pass_direction", ctypes.c_int),
    ]


class mcclEpDispatchInput_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
        ("tokens", ctypes.POINTER(mcclEpTensor_t)),
        ("topk_weights", ctypes.POINTER(mcclEpTensor_t)),
        ("scales", ctypes.POINTER(mcclEpTensor_t)),
    ]


class mcclEpDispatchOutput_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
        ("tokens", ctypes.POINTER(mcclEpTensor_t)),
        ("topk_weights", ctypes.POINTER(mcclEpTensor_t)),
        ("scales", ctypes.POINTER(mcclEpTensor_t)),
        ("topk_idx", ctypes.POINTER(mcclEpTensor_t)),
    ]


class mcclEpCombineInput_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
        ("tokens", ctypes.POINTER(mcclEpTensor_t)),
        ("topk_weights", ctypes.POINTER(mcclEpTensor_t)),
    ]


class mcclEpCombineOutput_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
        ("tokens", ctypes.POINTER(mcclEpTensor_t)),
        ("topk_weights", ctypes.POINTER(mcclEpTensor_t)),
    ]


class mcclEpCombineConfig_t(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("magic", ctypes.c_uint),
        ("send_only", ctypes.c_uint),
        ("pass_direction", ctypes.c_int),
    ]


@dataclass
class Function:
    name: str
    restype: Any
    argtypes: list[Any]


class MCCLLibrary:
    """Pure Python wrapper for MCCL library with EP extensions."""

    exported_functions = [
        Function("mcclGetErrorString", ctypes.c_char_p, [mcclResult_t]),
        Function("mcclGetVersion", mcclResult_t, [ctypes.POINTER(ctypes.c_int)]),
        Function("mcclGetUniqueId", mcclResult_t, [ctypes.POINTER(mcclUniqueId)]),
        Function("mcclCommInitRank", mcclResult_t, [
            ctypes.POINTER(mcclComm_t), ctypes.c_int, mcclUniqueId, ctypes.c_int
        ]),
        Function("mcclAllReduce", mcclResult_t, [
            buffer_type, buffer_type, ctypes.c_size_t, mcclDataType_t,
            ctypes.c_int, mcclComm_t, musaStream_t
        ]),
        # mcclEpCreateGroup with per-group allocator callbacks in config
        Function("mcclEpGetVersion", mcclResult_t, [
            ctypes.POINTER(ctypes.c_int)
        ]),
        Function("mcclEpCreateGroup", mcclResult_t, [
            ctypes.POINTER(mcclEpGroup_t), mcclComm_t,
            ctypes.POINTER(mcclEpGroupConfig_t)
        ]),
        Function("mcclEpGroupDestroy", mcclResult_t, [mcclEpGroup_t]),
        Function("mcclEpHandleMemSize", mcclResult_t, [
            mcclEpGroup_t,
            ctypes.c_int,
            ctypes.POINTER(mcclEpHandleConfig_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int,
        ]),
        Function("mcclEpInitHandle", mcclResult_t, [
            ctypes.POINTER(mcclEpHandle_t),
            mcclEpGroup_t,
            ctypes.c_int,
            ctypes.POINTER(mcclEpHandleConfig_t),
            ctypes.c_int,
            ctypes.POINTER(mcclEpTensor_t),
        ]),
        Function("mcclEpCreateHandle", mcclResult_t, [
            ctypes.POINTER(mcclEpHandle_t), mcclEpGroup_t,
            ctypes.c_int,
            ctypes.POINTER(mcclEpTensor_t),
            ctypes.POINTER(mcclEpLayoutInfo_t),
            ctypes.POINTER(mcclEpHandleConfig_t),
            musaStream_t
        ]),
        Function("mcclEpUpdateHandle", mcclResult_t, [
            mcclEpHandle_t,
            ctypes.POINTER(mcclEpTensor_t),
            ctypes.POINTER(mcclEpLayoutInfo_t),
            musaStream_t,
        ]),
        Function("mcclEpHandleDestroy", mcclResult_t, [mcclEpHandle_t]),
        Function("mcclEpDispatch", mcclResult_t, [
            mcclEpHandle_t,
            ctypes.POINTER(mcclEpDispatchInput_t),
            ctypes.POINTER(mcclEpDispatchOutput_t),
            ctypes.POINTER(mcclEpLayoutInfo_t),
            ctypes.POINTER(mcclEpDispatchConfig_t),
            musaStream_t,
        ]),
        Function("mcclEpCombine", mcclResult_t, [
            mcclEpHandle_t,
            ctypes.POINTER(mcclEpCombineInput_t),
            ctypes.POINTER(mcclEpCombineOutput_t),
            ctypes.POINTER(mcclEpCombineConfig_t),
            musaStream_t,
        ]),
        Function("mcclEpHandleGetNumRecvTokens", mcclResult_t, [
            mcclEpHandle_t, ctypes.POINTER(ctypes.c_uint)
        ]),
        Function("mcclEpComplete", mcclResult_t, [
            mcclEpHandle_t, ctypes.c_void_p, musaStream_t
        ]),
        Function("mcclEpMaskQuery", mcclResult_t, [
            mcclEpGroup_t, ctypes.POINTER(ctypes.c_int), musaStream_t
        ]),
        Function("mcclEpMaskUpdate", mcclResult_t, [
            mcclEpGroup_t, ctypes.POINTER(ctypes.c_int), musaStream_t
        ]),
        Function("mcclEpMaskClean", mcclResult_t, [
            mcclEpGroup_t, musaStream_t
        ]),
        Function("mcclEpGetAsyncError", mcclResult_t, [
            mcclEpGroup_t, ctypes.POINTER(ctypes.c_int)
        ]),
        Function("mcclEpErrorClear", mcclResult_t, [mcclEpGroup_t]),
        Function("mcclEpTensorCreate", mcclResult_t, [
            mcclEpGroup_t,
            ctypes.POINTER(mcclNDTensor_t),  # OUT tensor handle
            ctypes.c_uint,  # ndim
            ctypes.c_int,   # datatype
            ctypes.c_int,   # tag
            ctypes.c_void_p,  # data (nullptr = library allocates)
            ctypes.c_uint,  # size0
            ctypes.c_uint,  # size1
            ctypes.c_uint,  # size2
            ctypes.c_uint,  # size3
            ctypes.c_uint,  # size4
        ]),
        Function("mcclEpNDTensorDestroy", mcclResult_t, [
            mcclEpGroup_t,
            mcclNDTensor_t,  # tensor handle
        ]),
        Function("mcclEpTensorAlloc", mcclResult_t, [
            ctypes.POINTER(ctypes.POINTER(mcclEpTensor_t)),
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(mcclEpTensorAllocConfig_t),
        ]),
        Function("mcclEpTensorDestroy", mcclResult_t, [
            ctypes.POINTER(mcclEpTensor_t),
        ]),
        Function("mcclEpTensorGetData", mcclResult_t, [
            mcclNDTensor_t,  # tensor handle
            ctypes.POINTER(ctypes.c_void_p),  # OUT data pointer
        ]),
        Function("mcclEpTensorGetSizes", mcclResult_t, [
            mcclNDTensor_t,  # tensor handle
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint)),  # OUT sizes
            ctypes.POINTER(ctypes.c_uint),  # OUT ndim
        ]),
    ]

    ep_function_names = [
        "mcclEpGetVersion",
        "mcclEpCreateGroup", "mcclEpGroupDestroy",
        "mcclEpHandleMemSize", "mcclEpInitHandle",
        "mcclEpCreateHandle", "mcclEpUpdateHandle", "mcclEpHandleDestroy",
        "mcclEpDispatch", "mcclEpCombine", "mcclEpHandleGetNumRecvTokens",
        "mcclEpComplete",
        "mcclEpMaskQuery", "mcclEpMaskUpdate", "mcclEpMaskClean",
        "mcclEpGetAsyncError", "mcclEpErrorClear",
        "mcclEpTensorCreate", "mcclEpNDTensorDestroy",
        "mcclEpTensorAlloc", "mcclEpTensorDestroy",
        "mcclEpTensorGetData", "mcclEpTensorGetSizes",
    ]

    path_to_library_cache = {}
    path_to_dict_mapping = {}
    _mccl_base_lib = None  # Cache for base MCCL library (ctypes.CDLL object)
    _mccl_base_lib_path = None  # Path to base MCCL library

    def __init__(self, so_file=None):
        if so_file is None:
            so_file = self._find_mccl_library()

        if so_file not in MCCLLibrary.path_to_library_cache:
            # If loading libmccl_ep.so, first load base MCCL with RTLD_GLOBAL
            # so that its symbols (like mcclCommCuDevice) are available
            if 'libmccl_ep' in so_file:
                self._load_base_mccl_library(so_file)

            lib = ctypes.CDLL(so_file)
            MCCLLibrary.path_to_library_cache[so_file] = lib

        self.lib = MCCLLibrary.path_to_library_cache[so_file]
        self.so_file = so_file

        if so_file not in MCCLLibrary.path_to_dict_mapping:
            _funcs = {}

            # For EP library: get standard MCCL functions from base library,
            # and EP functions from EP library
            is_ep_lib = 'libmccl_ep' in so_file
            base_lib = MCCLLibrary._mccl_base_lib if is_ep_lib else None

            for func in MCCLLibrary.exported_functions:
                is_ep_func = func.name in MCCLLibrary.ep_function_names

                # Choose which library to get the function from
                if is_ep_lib and not is_ep_func and base_lib is not None:
                    # Standard MCCL function - get from base library
                    target_lib = base_lib
                else:
                    # EP function or single library mode - get from main lib
                    target_lib = self.lib

                try:
                    f = getattr(target_lib, func.name)
                    f.restype = func.restype
                    f.argtypes = func.argtypes
                    _funcs[func.name] = f
                except AttributeError:
                    if not is_ep_func:
                        raise
            MCCLLibrary.path_to_dict_mapping[so_file] = _funcs

        self._funcs = MCCLLibrary.path_to_dict_mapping[so_file]
        self.ep_available = all(name in self._funcs for name in MCCLLibrary.ep_function_names)

    def _load_base_mccl_library(self, ep_so_file):
        """Load base MCCL library with RTLD_GLOBAL flag.

        When loading libmccl_ep.so, we need to first load the base libmccl.so
        with RTLD_GLOBAL so that its symbols (like mcclCommCuDevice) are available
        to the EP library.

        Args:
            ep_so_file: Path to the EP library (used to find base MCCL in same dir)
        """
        # Only load once
        if MCCLLibrary._mccl_base_lib is not None:
            return

        # Find base MCCL library
        base_mccl_path = None

        # Try in the same directory as the EP library
        ep_dir = os.path.dirname(ep_so_file)
        for candidate in ['libmccl.so.2', 'libmccl.so']:
            candidate_path = os.path.join(ep_dir, candidate)
            if os.path.exists(candidate_path):
                base_mccl_path = candidate_path
                break

        # Try in MCCL_HOME if specified
        if base_mccl_path is None:
            mccl_home = os.environ.get('MCCL_HOME')
            if mccl_home:
                for candidate in ['libmccl.so.2', 'libmccl.so']:
                    candidate_path = os.path.join(mccl_home, 'lib', candidate)
                    if os.path.exists(candidate_path):
                        base_mccl_path = candidate_path
                        break

        # Try system library path
        if base_mccl_path is None:
            try:
                for lib_name in ['mccl.2', 'mccl']:
                    lib = ctypes.util.find_library(lib_name)
                    if lib:
                        base_mccl_path = lib
                        break
            except:
                pass

        if base_mccl_path is None:
            raise RuntimeError(
                f"Could not find base MCCL library (libmccl.so.2 or libmccl.so) "
                f"to load with EP library {ep_so_file}. "
                f"Ensure MCCL is installed and MCCL_HOME is set."
            )

        # Load with RTLD_GLOBAL flag so symbols are available to EP library
        try:
            MCCLLibrary._mccl_base_lib = ctypes.CDLL(base_mccl_path, mode=ctypes.RTLD_GLOBAL)
            MCCLLibrary._mccl_base_lib_path = base_mccl_path
        except Exception as e:
            raise RuntimeError(
                f"Failed to load base MCCL library from {base_mccl_path}: {e}"
            )

    def _find_mccl_library(self):
        """Find MCCL EP library.

        Search order:
        1. MCCL_HOME/lib/libmccl_ep.so (preferred - dedicated EP library)
        2. MCCL_HOME/lib/libmccl.so (fallback - if EP symbols are in main library)
        3. System library path for mccl_ep or mccl
        """
        # Find MCCL EP library
        mccl_home = os.environ.get('MCCL_HOME')
        if mccl_home:
            # First try the dedicated EP library
            ep_lib_path = os.path.join(mccl_home, 'lib', 'libmccl_ep.so')
            if os.path.exists(ep_lib_path):
                return ep_lib_path

            # Fall back to main MCCL library (if EP symbols are linked in)
            lib_path = os.path.join(mccl_home, 'lib', 'libmccl.so')
            if os.path.exists(lib_path):
                return lib_path

        try:
            # Try mccl_ep first (C library name)
            lib = ctypes.util.find_library('mccl_ep')
            if lib:
                return lib
            # Fall back to mccl
            lib = ctypes.util.find_library('mccl')
            if lib:
                return lib
        except:
            pass

        raise RuntimeError(
            "Could not find MCCL library. Set MCCL_HOME or add libmccl.so to LD_LIBRARY_PATH."
        )

    def mcclGetErrorString(self, result):
        return self._funcs["mcclGetErrorString"](result).decode("utf-8")

    def MCCL_CHECK(self, result):
        if result != 0:
            raise RuntimeError(f"MCCL error: {self.mcclGetErrorString(result)}")

    def mcclGetVersion(self):
        version = ctypes.c_int()
        self.MCCL_CHECK(self._funcs["mcclGetVersion"](ctypes.byref(version)))
        v = str(version.value)
        return f"{v[0]}.{v[1:3].lstrip('0') or '0'}.{v[3:].lstrip('0') or '0'}"

    def mcclEpGetVersion(self):
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")
        version = ctypes.c_int()
        self.MCCL_CHECK(self._funcs["mcclEpGetVersion"](ctypes.byref(version)))
        return version.value

    def mcclGetUniqueId(self):
        unique_id = mcclUniqueId()
        self.MCCL_CHECK(self._funcs["mcclGetUniqueId"](ctypes.byref(unique_id)))
        return unique_id

    def mcclCommInitRank(self, world_size, unique_id, rank):
        comm = mcclComm_t()
        self.MCCL_CHECK(self._funcs["mcclCommInitRank"](ctypes.byref(comm), world_size, unique_id, rank))
        return comm

    def mcclAllReduce(self, sendbuff, recvbuff, count, datatype, op, comm, stream):
        """Perform an all-reduce operation using MCCL."""
        self.MCCL_CHECK(self._funcs["mcclAllReduce"](sendbuff, recvbuff, count, datatype, op, comm, stream))

    def mcclEpCreateGroup(self, comm, config):
        """Create MCCL EP group for distributed EP operations.

        Args:
            comm: MCCL communicator
            config: EP group configuration (mcclEpGroupConfig_t)
        Returns:
            mcclEpGroup_t: Opaque handle to the EP group
        """
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")

        ep_group = mcclEpGroup_t()
        self.MCCL_CHECK(self._funcs["mcclEpCreateGroup"](
            ctypes.byref(ep_group), comm, ctypes.byref(config)
        ))
        return ep_group

    def mcclEpGroupDestroy(self, ep_group):
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")
        self.MCCL_CHECK(self._funcs["mcclEpGroupDestroy"](ep_group))

    def mcclEpCreateHandle(self, ep_group, layout, topk_tensor, layout_info, config, stream):
        """Create EP handle for a specific dispatch/combine operation.

        This triggers the notify_dispatch phase in HT mode, computing token distribution.

        Args:
            ep_group: MCCL EP group handle
            layout: mcclEpLayout_t describing the dispatch output layout
            topk_tensor: mcclEpTensor_t descriptor with topk indices
            layout_info: Optional mcclEpLayoutInfo_t descriptor with counter tensors
            config: mcclEpHandleConfig_t configuration
            stream: MUSA stream

        Returns:
            mcclEpHandle_t: Handle for dispatch/combine operations
        """
        handle = mcclEpHandle_t()
        config_ptr = ctypes.byref(config) if config else None
        topk_ptr = ctypes.byref(topk_tensor) if topk_tensor else None
        layout_info_ptr = ctypes.byref(layout_info) if layout_info else None

        self.MCCL_CHECK(self._funcs["mcclEpCreateHandle"](
            ctypes.byref(handle), ep_group, ctypes.c_int(layout),
            topk_ptr, layout_info_ptr, config_ptr, stream
        ))
        return handle

    def mcclEpUpdateHandle(self, handle, topk_tensor, layout_info, stream):
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")
        topk_ptr = ctypes.byref(topk_tensor) if topk_tensor else None
        layout_info_ptr = ctypes.byref(layout_info) if layout_info else None
        self.MCCL_CHECK(self._funcs["mcclEpUpdateHandle"](
            handle, topk_ptr, layout_info_ptr, stream
        ))

    def mcclEpHandleDestroy(self, handle):
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")
        self.MCCL_CHECK(self._funcs["mcclEpHandleDestroy"](handle))

    def mcclEpDispatch(self, handle, dispatch_input, dispatch_output, layout_info, config, stream):
        config_ptr = ctypes.byref(config) if config else None
        layout_info_ptr = ctypes.byref(layout_info) if layout_info else None
        self.MCCL_CHECK(self._funcs["mcclEpDispatch"](
            handle, ctypes.byref(dispatch_input), ctypes.byref(dispatch_output),
            layout_info_ptr, config_ptr, stream))

    def mcclEpCombine(self, handle, combine_input, combine_output, config, stream):
        config_ptr = ctypes.byref(config) if config else None
        self.MCCL_CHECK(self._funcs["mcclEpCombine"](
            handle, ctypes.byref(combine_input), ctypes.byref(combine_output),
            config_ptr, stream))

    def mcclEpHandleGetNumRecvTokens(self, handle):
        """Get the number of tokens this rank will receive after dispatch.

        In HT mode with max_tokens_per_rank=0, returns actual count from notify_dispatch.
        Otherwise, returns max_tokens_per_rank.
        """
        num_tokens = ctypes.c_uint()
        self.MCCL_CHECK(self._funcs["mcclEpHandleGetNumRecvTokens"](handle, ctypes.byref(num_tokens)))
        return num_tokens.value

    def mcclEpComplete(self, handle, config, stream):
        """Complete a staged EP operation.

        This must be called after mcclEpDispatch or mcclEpCombine to complete the operation.
        In HT mode, this is always required regardless of send_only setting.

        Args:
            handle: MCCL EP handle
            config: Complete configuration (must be None/NULL)
            stream: MUSA stream

        Note: Internally calls mcclEpComplete (the C++ library symbol name).
        """
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")
        self.MCCL_CHECK(self._funcs["mcclEpComplete"](handle, None, stream))

    def mcclEpMaskQuery(self, ep_group, mask_status, stream):
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")
        self.MCCL_CHECK(self._funcs["mcclEpMaskQuery"](ep_group, mask_status, stream))

    def mcclEpMaskUpdate(self, ep_group, mask, stream):
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")
        self.MCCL_CHECK(self._funcs["mcclEpMaskUpdate"](ep_group, mask, stream))

    def mcclEpMaskClean(self, ep_group, stream):
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")
        self.MCCL_CHECK(self._funcs["mcclEpMaskClean"](ep_group, stream))

    def mcclEpGetAsyncError(self, ep_group):
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")
        error = ctypes.c_int()
        self.MCCL_CHECK(self._funcs["mcclEpGetAsyncError"](ep_group, ctypes.byref(error)))
        return error.value

    def mcclEpErrorClear(self, ep_group):
        if not self.ep_available:
            raise RuntimeError("MCCL EP not available")
        self.MCCL_CHECK(self._funcs["mcclEpErrorClear"](ep_group))


def get_mccl_comm_from_group(group=None, mccl_lib: Optional['MCCLLibrary'] = None) -> mcclComm_t:
    """Create MCCL communicator for the given ProcessGroup.

    Following vLLM's approach, we always create a new MCCL communicator rather than
    extracting from PyTorch's ProcessGroup (which is fragile and version-dependent).

    Args:
        group: PyTorch distributed process group (or None for default group or MPI-only mode).
              If PyTorch is not available, this is ignored and MPI is used.
        mccl_lib: MCCLLibrary instance for creating new communicator (required)

    Returns:
        MCCL communicator pointer (mcclComm_t)

    Raises:
        RuntimeError: If MCCL communicator cannot be created
    """
    if mccl_lib is None:
        raise RuntimeError(
            "Cannot create MCCL communicator without MCCLLibrary instance. "
            "Pass mccl_lib parameter to get_mccl_comm_from_group."
        )

    return _create_mccl_comm_for_group(group, mccl_lib)


def _create_mccl_comm_for_group(group, mccl_lib: 'MCCLLibrary') -> mcclComm_t:
    """Create MCCL communicator using mcclCommInitRank.

    Follows vLLM's approach of always creating a new communicator rather than
    extracting from PyTorch's ProcessGroup.

    Args:
        group: PyTorch distributed process group (or None for MPI-only mode).
              If PyTorch is not available, falls back to MPI mode.
        mccl_lib: MCCLLibrary instance for MCCL API calls

    Returns:
        MCCL communicator pointer (mcclComm_t)
    """
    # Get rank and world size
    rank = None
    world_size = None

    if HAVE_TORCH and group is not None:
        rank = dist.get_rank(group)
        world_size = dist.get_world_size(group)
    elif HAVE_TORCH and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()

    # MPI-only mode or PyTorch not available: read from environment
    if rank is None or world_size is None:
        if 'OMPI_COMM_WORLD_RANK' in os.environ:
            rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
            world_size = int(os.environ['OMPI_COMM_WORLD_SIZE'])
        elif 'MV2_COMM_WORLD_RANK' in os.environ:
            rank = int(os.environ['MV2_COMM_WORLD_RANK'])
            world_size = int(os.environ['MV2_COMM_WORLD_SIZE'])
        elif 'SLURM_PROCID' in os.environ:
            rank = int(os.environ['SLURM_PROCID'])
            world_size = int(os.environ['SLURM_NTASKS'])
        else:
            raise RuntimeError(
                "Cannot determine rank/world_size. Run with mpirun/srun or initialize PyTorch distributed."
            )

    # Get MUSA device (use environment variable if torch not available)
    if HAVE_TORCH:
        device = torch.musa.current_device()
    else:
        # Use MUSA_VISIBLE_DEVICES or local rank from environment
        import subprocess
        try:
            device = int(os.environ.get('MUSA_VISIBLE_DEVICES', '0').split(',')[0])
        except:
            device = 0

    # Create and broadcast unique ID
    if rank == 0:
        unique_id = mccl_lib.mcclGetUniqueId()
    else:
        unique_id = mcclUniqueId()

    if HAVE_TORCH and (group is not None or dist.is_initialized()):
        # PyTorch distributed mode: use PyTorch broadcast
        backend_name = "mccl"
        try:
            backend_name = dist.get_backend(group) if group else dist.get_backend()
        except:
            pass

        # MCCL backend needs GPU tensor, gloo/mpi use CPU
        if backend_name == "mccl":
            tensor = torch.tensor(list(unique_id.internal), dtype=torch.uint8, device=device)
        else:
            tensor = torch.ByteTensor(list(unique_id.internal))

        # Broadcast from appropriate source
        if group is not None:
            ranks = dist.get_process_group_ranks(group)
            dist.broadcast(tensor, src=ranks[0], group=group)
        else:
            dist.broadcast(tensor, src=0)

        # Convert back to mcclUniqueId
        byte_list = tensor.cpu().tolist() if backend_name == "mccl" else tensor.tolist()
        for i, byte in enumerate(byte_list):
            unique_id.internal[i] = byte
    else:
        # MPI-only mode: use file-based broadcast
        import time
        import binascii

        temp_file = os.path.join(os.getcwd(), '.mccl_unique_id.tmp')
        ready_file = os.path.join(os.getcwd(), '.mccl_unique_id_ready.tmp')

        if rank == 0:
            # Write unique ID to file
            unique_id_hex = binascii.hexlify(bytes(unique_id.internal)).decode('ascii')
            temp_write = temp_file + '.write'
            with open(temp_write, 'w') as f:
                f.write(unique_id_hex)
                f.flush()
                os.fsync(f.fileno())
            os.rename(temp_write, temp_file)

            with open(ready_file, 'w') as f:
                f.write('ready')
                f.flush()
                os.fsync(f.fileno())
        else:
            # Read unique ID from file
            start_time = time.time()
            while not os.path.exists(ready_file):
                if time.time() - start_time > 30:
                    raise RuntimeError(f"Rank {rank}: Timeout waiting for unique ID")
                time.sleep(0.1)

            with open(temp_file, 'r') as f:
                unique_id_hex = f.read().strip()

            if len(unique_id_hex) != 256:
                raise RuntimeError(f"Rank {rank}: Invalid unique ID length")

            unique_id_bytes = binascii.unhexlify(unique_id_hex)
            for i in range(128):
                unique_id.internal[i] = unique_id_bytes[i]

        # Simple barrier using files
        barrier_file = os.path.join(os.getcwd(), f'.mccl_barrier_r{rank}.tmp')
        with open(barrier_file, 'w') as f:
            f.write('done')
            f.flush()
            os.fsync(f.fileno())

        start_time = time.time()
        for r in range(world_size):
            bf = os.path.join(os.getcwd(), f'.mccl_barrier_r{r}.tmp')
            while not os.path.exists(bf):
                if time.time() - start_time > 30:
                    break
                time.sleep(0.1)

    # Initialize MCCL communicator
    if HAVE_TORCH:
        with torch.musa.device(device):
            comm = mccl_lib.mcclCommInitRank(world_size, unique_id, rank)
    else:
        # Without torch, just call directly (assumes MUSA device already set)
        comm = mccl_lib.mcclCommInitRank(world_size, unique_id, rank)

    # Cleanup temp files (best effort) - only in MPI mode
    if not HAVE_TORCH or (group is None and not dist.is_initialized()):
        try:
            os.remove(os.path.join(os.getcwd(), f'.mccl_barrier_r{rank}.tmp'))
            if rank == 0:
                for f in [temp_file, ready_file]:
                    if os.path.exists(f):
                        os.remove(f)
                for r in range(world_size):
                    bf = os.path.join(os.getcwd(), f'.mccl_barrier_r{r}.tmp')
                    if os.path.exists(bf):
                        os.remove(bf)
        except:
            pass

    return comm
