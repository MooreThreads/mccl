#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

from mccl4py.bindings import mccl


def main() -> None:
    print(f"MCCL version: {mccl.get_version()}")


if __name__ == "__main__":
    main()
