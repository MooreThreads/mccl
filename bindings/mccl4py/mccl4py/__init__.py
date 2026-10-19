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

"""
MCCL4Py: Python bindings for Moore Threads Collective Communications Library (MCCL).

MCCL4Py provides Pythonic access to MCCL for efficient multi-GPU and multi-node
communication. It supports all MCCL collective operations, point-to-point
communication, and advanced features like buffer registration and custom reduction
operators.
"""

from mccl4py._version import __version__

__all__ = [
    "__version__",
]
