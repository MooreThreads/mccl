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

# NCCL Shared Memory Examples

EXAMPLES = 01_allreduce 02_get_lsa_device_pointer 03_win_get_user_ptr

# Default target
all: $(EXAMPLES)

# Build individual examples
$(EXAMPLES):
	$(MAKE) -C $@

# Clean all build artifacts
clean:
	for example in $(EXAMPLES); do \
		$(MAKE) -C $$example clean; \
	done

# Test all examples
test: all
	for example in $(EXAMPLES); do \
		echo "Testing $$example..."; \
		$(MAKE) -C $$example test; \
	done

# Help
help:
	@echo "MCCL Symmetric Memeory Examples"
	@echo "==============================="
	@echo ""
	@echo "Targets:"
	@echo "  all     - Build all examples"
	@echo "  clean   - Clean all build artifacts"
	@echo "  test    - Test all examples"
	@echo "  help    - Show this help"
	@echo ""
	@echo "Examples:"
	@echo "  01_allreduce              - AllReduce collective operation on symmetric windows"
	@echo "  02_get_lsa_device_pointer - Query LSA device pointer from each rank (host API)"
	@echo "  03_win_get_user_ptr       - Query the original user pointer from a symmetric window"
	@echo ""
	@echo "To build/run individual examples:"
	@echo "  make -C 01_allreduce"
	@echo "  make -C 02_get_lsa_device_pointer"
	@echo "  make -C 03_win_get_user_ptr"

.PHONY: all clean test help $(EXAMPLES)
