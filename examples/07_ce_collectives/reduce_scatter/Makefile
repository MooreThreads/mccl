#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

MPI_HOME   ?= /usr/lib/x86_64-linux-gnu/openmpi
MUSA_HOME  ?= /usr/local/musa-5.1.0

ifneq ($(filter command line environment,$(origin MPI_HOME)),)
MPICXX ?= $(MPI_HOME)/bin/mpicxx
else
MPICXX ?= mpicxx
endif
MPI_FLAGS ?= $(shell $(MPICXX) --showme:compile 2>/dev/null) $(shell $(MPICXX) --showme:link 2>/dev/null)
ifeq ($(strip $(MPI_FLAGS)),)
MPI_FLAGS := $(shell $(MPICXX) -show 2>/dev/null | sed 's/^[^ ]* //')
endif

# Support MCCL_HOME as a single base directory, e.g.:
#   MCCL_HOME=/path/to/mccl/build make
MCCL_HOME    ?= /usr/local/mccl
MCCL_INCLUDE ?= $(MCCL_HOME)/include
MCCL_LIB     ?= $(MCCL_HOME)/lib

TARGET = reduce_scatter_ce

all:
	$(MUSA_HOME)/bin/mcc -x musa main.cu \
	    -I$(MCCL_INCLUDE) \
	    -I$(MUSA_HOME)/include \
	    -L$(MCCL_LIB) \
	    -L$(MUSA_HOME)/lib \
	    $(MPI_FLAGS) \
	    -lmccl -lmusart \
	    -Wl,-rpath,$(MCCL_LIB) \
	    -Wl,-rpath,$(MUSA_HOME)/lib \
	    -o $(TARGET)

clean:
	rm -f $(TARGET)

test: all
	mpirun --allow-run-as-root -np 2 ./$(TARGET)

.PHONY: all clean test
