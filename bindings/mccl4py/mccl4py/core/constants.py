#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""
MCCL constants and enums.

This module centralizes all MCCL constants for easy access and organization.
"""

from enum import IntEnum, IntFlag

__all__ = [
    "MCCL_UNDEF_INT",
    "MCCL_UNDEF_FLOAT",
    "MCCL_SPLIT_NOCOLOR",
    "CTAPolicy",
    "CommShrinkFlag",
    "CommSuspendFlag",
    "WindowFlag",
]

# MCCL sentinel values for undefined config fields
MCCL_UNDEF_INT: int = -2147483648  # INT_MIN
"""MCCL sentinel value for undefined integer configuration fields."""

MCCL_UNDEF_FLOAT: float = -1.0
"""MCCL sentinel value for undefined float fields."""

# Communicator split constants
MCCL_SPLIT_NOCOLOR: int = -1
"""Color value for mcclCommSplit to indicate rank will not be part of any group."""

# MCCL magic number
MCCL_MAGIC: int = 0xCAFEBEEF
"""magic number for MCCL structs."""


# CTA (Cooperative Thread Array) Policy flags
class CTAPolicy(IntFlag):
    """
    MCCL performance policy for CTA scheduling.

    Policies can be combined with ``|`` so that MCCL can use different
    scheduling in various cases.
    """

    Default = 0x00
    """Default CTA policy."""
    Efficiency = 0x01
    """Optimize for efficiency."""
    Zero = 0x02
    """Zero-CTA optimization."""


# Communicator shrink flags
class CommShrinkFlag(IntEnum):
    """
    Flags for mcclCommShrink behavior.
    """

    Default = 0x00
    """Shrink the parent communicator."""
    Abort = 0x01
    """First terminate ongoing parent operations, then shrink the parent communicator."""


# Communicator suspend flags
class CommSuspendFlag(IntFlag):
    """
    Flags for mcclCommSuspend behavior.
    """

    Mem = 0x01
    """Suspend memory (release dynamic GPU memory allocations)."""


# Window registration flags
class WindowFlag(IntFlag):
    """
    Flags for window registration.
    """

    Default = 0x00
    """Default window registration."""
    CollSymmetric = 0x01
    """Collective symmetric window registration."""
    StrictOrdering = 0x02
    """Strict ordering for window operations."""
