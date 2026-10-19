#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCCL EP: Low-level Python bindings for MCCL EP operations.

This package provides low-level ctypes bindings to the MCCL EP C API.

Pure Python (ctypes) implementation - no compilation needed!
Works immediately with LD_PRELOAD setup.
"""

from ._version import __version__

try:
    from .mccl_wrapper import (
        HAVE_TORCH,
        MCCLLibrary,
        get_mccl_comm_from_group,
        mcclDataTypeEnum,
        mcclEpAlgorithm_t,
        mcclEpAllocator_t,
        mcclEpCombineConfig_t,
        mcclEpCombineInput_t,
        mcclEpCombineOutput_t,
        mcclEpDispatchConfig_t,
        mcclEpDispatchInput_t,
        mcclEpDispatchOutput_t,
        mcclEpGroupConfig_t,
        mcclEpHandleConfig_t,
        mcclEpLayoutInfo_t,
        mcclEpLayout_t,
        mcclEpPassDirection_t,
        mcclEpTensorFlags_t,
        mcclEpTensorAllocConfig_t,
        mcclEpTensor_t,
        mcclEpTensorTag_t,
        mcclNDTensor_t,
        mcclEpAllocFn_t,
        mcclEpFreeFn_t,
        MCCL_EP_API_VERSION,
        MCCL_EP_MAGIC,
        MCCL_EP_TENSOR_MAGIC,
        MUSA_SUCCESS,
        MUSA_ERROR_MEMORY_ALLOCATION,
    )

    HAVE_MCCL_EP = True
    MCCL_EP_ALGO_LOW_LATENCY = mcclEpAlgorithm_t.MCCL_EP_ALGO_LOW_LATENCY
    MCCL_EP_ALGO_HIGH_THROUGHPUT = mcclEpAlgorithm_t.MCCL_EP_ALGO_HIGH_THROUGHPUT
    MCCL_EP_FWD_PASS = mcclEpPassDirection_t.MCCL_EP_FWD_PASS
    MCCL_EP_BWD_PASS = mcclEpPassDirection_t.MCCL_EP_BWD_PASS

except ImportError as e:
    HAVE_MCCL_EP = False
    HAVE_TORCH = False
    _import_error = str(e)
    MCCL_EP_ALGO_LOW_LATENCY = 0
    MCCL_EP_ALGO_HIGH_THROUGHPUT = 1
    MCCL_EP_FWD_PASS = 0
    MCCL_EP_BWD_PASS = 1

__all__ = [
    '__version__',
    'HAVE_MCCL_EP',
    'HAVE_TORCH',
    'MCCLLibrary',
    'get_mccl_comm_from_group',
    'mcclDataTypeEnum',
    'mcclEpAlgorithm_t',
    'mcclEpAllocator_t',
    'mcclEpCombineConfig_t',
    'mcclEpCombineInput_t',
    'mcclEpCombineOutput_t',
    'mcclEpDispatchConfig_t',
    'mcclEpDispatchInput_t',
    'mcclEpDispatchOutput_t',
    'mcclEpGroupConfig_t',
    'mcclEpHandleConfig_t',
    'mcclEpLayoutInfo_t',
    'mcclEpLayout_t',
    'mcclEpPassDirection_t',
    'mcclEpTensorFlags_t',
    'mcclEpTensorAllocConfig_t',
    'mcclEpTensor_t',
    'mcclEpTensorTag_t',
    'mcclNDTensor_t',
    'mcclEpAllocFn_t',
    'mcclEpFreeFn_t',
    'MCCL_EP_API_VERSION',
    'MCCL_EP_MAGIC',
    'MCCL_EP_TENSOR_MAGIC',
    'MUSA_SUCCESS',
    'MUSA_ERROR_MEMORY_ALLOCATION',
    'MCCL_EP_ALGO_LOW_LATENCY',
    'MCCL_EP_ALGO_HIGH_THROUGHPUT',
    'MCCL_EP_FWD_PASS',
    'MCCL_EP_BWD_PASS',
]

if not HAVE_MCCL_EP:
    import warnings
    warnings.warn(
        f"MCCL EP bindings are not available. Error: {_import_error}\n"
        "Make sure:\n"
        "  1. MCCL_HOME points to your MCCL EP build\n"
        "  2. LD_PRELOAD is set to force PyTorch to use custom MCCL\n"
        "  3. MCCL library has EP extensions"
    )
