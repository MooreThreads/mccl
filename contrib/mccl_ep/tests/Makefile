#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

CXXSTD := -std=c++17
include ../../../makefiles/common.mk

BUILDDIR ?= $(abspath ../../../build)
LIBDIR := $(BUILDDIR)/lib
INCDIR := $(BUILDDIR)/include
DST_DIR := $(BUILDDIR)/test/mccl_ep
MCCL_ROOT ?= $(BUILDDIR)
MCCL_INC ?= $(MCCL_ROOT)/include
MCCL_LIBDIR ?= $(MCCL_ROOT)/lib

MPI_CFLAGS ?= -DMPI_SUPPORT $(shell mpicxx --showme:compile 2>/dev/null)
MPI_LDFLAGS ?= $(shell mpicxx --showme:link 2>/dev/null || echo -lmpi)

TEST_SRCS := \
	test_tensor_create.cu \
	test_lifecycle.cu \
	test_ht_stale_routing_map.cu \
	test_ht_bwd.cu \
	test_output_layout.cu \
	test_handle_maps.cu

TEST_BINS := $(TEST_SRCS:%.cu=$(DST_DIR)/%)

TEST_MTMUFLAGS := -x musa -mtgpu $(MCC_GENCODE) \
	-I$(MCCL_INC) -I. -I.. -I../include -I$(INCDIR) $(MPI_CFLAGS) -fPIC $(CXXSTD)
TEST_LDFLAGS := -L$(LIBDIR) -L$(MCCL_LIBDIR) -L$(MUSA_LIB) -lmccl_ep -lmccl \
	$(MPI_LDFLAGS) -lpthread -lrt -ldl -lmusart -lmusa

.PHONY: all clean

all: $(TEST_BINS)

$(DST_DIR)/%.o: %.cu test_common.h ../mccl_ep_test_internal.h
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $(TEST_MTMUFLAGS) -c $<

$(DST_DIR)/%: $(DST_DIR)/%.o $(LIBDIR)/libmccl_ep.so
	@printf "Linking    %-35s > %s\n" $< $@
	$(MCC) -o $@ $< $(TEST_LDFLAGS)

clean:
	rm -f $(TEST_BINS) $(TEST_BINS:%=%.o)
