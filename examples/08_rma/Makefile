#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

EXAMPLES = 01_signal 02_rma_perf 03_large_window_register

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
	@echo "MCCL RMA Examples"
	@echo "================="
	@echo ""
	@echo "Targets:"
	@echo "  all     - Build all examples"
	@echo "  clean   - Clean all build artifacts"
	@echo "  test    - Test all examples"
	@echo "  help    - Show this help"

.PHONY: all clean test help $(EXAMPLES)
