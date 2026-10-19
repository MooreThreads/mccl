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

# Include common build rules

include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = alltoall_gin

# Common utilities
COMMON_INC = ../../common/include
COMMON_SRC = ../../common/src

# Build configuration
# Prepend MCCL_HOME include and lib paths so the project-local mccl.h /
# libmccl.so are preferred over any older copy installed under MUSA_HOME
# (which may lack the newer Device API query helpers).
INCLUDES := -I$(MCCL_HOME)/include $(INCLUDES) -I$(COMMON_INC)
LIBRARIES := -L$(MCCL_HOME)/lib $(LIBRARIES)

CTA_COUNT ?= 16
MTMUFLAGS += -DMCCL_DEVICE_CTA_COUNT=$(CTA_COUNT)

SOURCES = main.cu $(COMMON_SRC)/utils.cc
OBJECTS = $(SOURCES:.cu=.o)
OBJECTS := $(OBJECTS:.cc=.o)

all: $(TARGET)

$(TARGET): $(OBJECTS)
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(OBJECTS) $(LIBRARIES) $(LDFLAGS) -o $@
else
	$(CXX) $(CXXBINFLAGS) $(OBJECTS) $(LIBRARIES) $(LDFLAGS) -lpthread -o $@
endif
	@echo "Built target $@"

%.o: %.cu
	$(MCC) $(MTLDFLAGS) $(MTMUFLAGS) $(INCLUDES) -c $< -o $@

%.o: %.cc
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@
else
	$(CXX) $(CXXBINFLAGS) $(INCLUDES) -c $< -o $@
endif

test: $(TARGET)
	@echo "Testing $(TARGET)..."
ifeq ($(MPI),1)
	$(MPIRUN) -np 2 ./$(TARGET)
else
	./$(TARGET)
endif

clean:
	rm -f $(OBJECTS) $(TARGET)

install: $(TARGET)
	@mkdir -p $(PREFIX)/bin
	cp $(TARGET) $(PREFIX)/bin/

help:
	@echo "MCCL Example: Pure GIN AlltoAll Device API"
	@echo "  all   - Build (default, CTA_COUNT=$(CTA_COUNT))"
	@echo "  test  - Build and run"
	@echo "  clean - Remove build artifacts"

.PHONY: all test clean install help
