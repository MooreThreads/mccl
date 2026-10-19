UV ?= uv
# Ensure only UV-managed Python versions are used
export UV_PYTHON_PREFERENCE := only-managed
export UV_PYTHON := 3.13

# Root Makefile passes BUILDDIR; default to ../../build if not set
MKFILE_DIR           := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
BUILDDIR             ?= $(abspath $(MKFILE_DIR)/../../build)
MCCL4PY_DIR          := $(abspath $(MKFILE_DIR))
MCCL4PY_BINDINGS_DIR := $(MCCL4PY_DIR)/mccl4py/bindings
DIST_DIR             := $(BUILDDIR)/dist

.DEFAULT_GOAL := build
.PHONY: all build clean

all: build

build:
	@echo "Using Python: $$($(UV) run python --version)"
	$(UV) build --out-dir "$(DIST_DIR)" "$(MCCL4PY_DIR)"
	@echo "Wheel built successfully in $(DIST_DIR)"

clean:
	@rm -rf $(DIST_DIR) \
			$(MCCL4PY_DIR)/*.egg-info \
			$(MCCL4PY_DIR)/build \
			$(MCCL4PY_DIR)/dist
	@find $(MCCL4PY_DIR) -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find $(MCCL4PY_DIR) -type f -name "*.pyc" -delete 2>/dev/null || true
	@find $(MCCL4PY_BINDINGS_DIR) -type f \( -name "*.so" -o -name "*.cpp" -o -name "*.c" \) -delete 2>/dev/null || true
