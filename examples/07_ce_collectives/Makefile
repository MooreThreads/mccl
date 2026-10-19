#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

EXAMPLES = allreduce reduce_scatter allgather alltoall alltoallv gather scatter

all: $(EXAMPLES)

$(EXAMPLES):
	$(MAKE) -C $@

clean:
	for example in $(EXAMPLES); do \
		$(MAKE) -C $$example clean; \
	done

test: all
	for example in $(EXAMPLES); do \
		echo "Testing $$example..."; \
		$(MAKE) -C $$example test; \
	done

help:
	@echo "MCCL CE Collectives Examples"
	@echo "============================="
	@echo ""
	@echo "Targets:"
	@echo "  all            - Build all CE collective examples"
	@echo "  clean          - Clean all build artifacts"
	@echo "  test           - Build and test all examples"
	@echo "  help           - Show this help"
	@echo ""
	@echo "Examples:"
	@echo "  allreduce      - AllReduce via ACE (MUSA Graph + hardware atomics)"
	@echo "  reduce_scatter - ReduceScatter via ACE (MUSA Graph + hardware atomics)"
	@echo "  allgather      - AllGather via CE"
	@echo "  alltoall       - AlltoAll via CE"
	@echo "  alltoallv      - AlltoAllv via CE (uniform counts)"
	@echo "  gather         - Gather via CE (root=0)"
	@echo "  scatter        - Scatter via CE (root=0)"
	@echo ""
	@echo "Requirements:"
	@echo "  - MCCL_INCLUDE: path to MCCL include directory"
	@echo "  - MCCL_LIB:     path to MCCL library directory"
	@echo "  - MPI_HOME:      path to MPI installation"
	@echo ""
	@echo "Usage:"
	@echo "  MCCL_INCLUDE=/path/to/mccl/include MCCL_LIB=/path/to/mccl/lib make"

.PHONY: all clean test help $(EXAMPLES)
