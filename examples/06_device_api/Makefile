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

# NCCL Device API Examples

EXAMPLES = 01_allreduce_lsa 02_alltoall_gin 03_alltoall_hybrid \
           04_runtime_properties 05_reduce_copy_lsa 06_symmetric_fallback \
           07_gin_flushasync_smoke 07_gin_rma_perf 08_gin_collective_perf \
           09_alltoall_gin_resource_sharing 10_gin_strong_signal \
           10_mixed_gin_window 11_vmm_gap_probe 12_mixed_gin_rdma \
           13_gfd_publish_race 14_devcomm_resource_window_lifecycle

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
	@echo "MCCL Device API Examples"
	@echo "========================"
	@echo ""
	@echo "Targets:"
	@echo "  all     - Build all examples"
	@echo "  clean   - Clean all build artifacts"
	@echo "  test    - Test all examples"
	@echo "  help    - Show this help"
	@echo ""
	@echo "Examples:"
	@echo "  01_allreduce_lsa          - AllReduce collective operation with LSA"
	@echo "  02_alltoall_gin           - GIN AlltoAll (network-only)"
	@echo "  03_alltoall_hybrid        - Hybrid GIN+LSA AlltoAll (optimized)"
	@echo "  04_runtime_properties     - Device API host runtime and capability checks"
	@echo "  05_reduce_copy_lsa        - reduce_copy LSA/local primitive checks"
	@echo "  06_symmetric_fallback     - Symmetric registered collective fallback checks"
	@echo "  07_gin_flushasync_smoke   - GIN put/get + flushAsync/wait smoke test"
	@echo "  07_gin_rma_perf           - GIN RMA correctness and performance benchmark"
	@echo "  08_gin_collective_perf    - GIN collective correctness and performance benchmark"
	@echo "  09_alltoall_gin_resource_sharing - GIN AlltoAll resource-sharing mode example"
	@echo "  10_mixed_gin_window       - Mixed device/host GIN-only registration contract"
	@echo "  10_gin_strong_signal      - Progressive Strong-signal visibility stress test"
	@echo ""
	@echo "To build/run individual examples:"
	@echo "  make -C 01_allreduce_lsa"
	@echo "  make -C 02_alltoall_gin"
	@echo "  make -C 03_alltoall_hybrid"
	@echo "  make -C 04_runtime_properties"
	@echo "  make -C 05_reduce_copy_lsa"
	@echo "  make -C 06_symmetric_fallback"
	@echo "  make -C 07_gin_flushasync_smoke"
	@echo "  make -C 07_gin_rma_perf"
	@echo "  make -C 08_gin_collective_perf"
	@echo "  make -C 09_alltoall_gin_resource_sharing"
	@echo "  make -C 10_gin_strong_signal"

.PHONY: all clean test help $(EXAMPLES)
