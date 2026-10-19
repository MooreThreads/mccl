#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = alltoall_gin_resource_sharing

COMMON_INC = ../../common/include
COMMON_SRC = ../../common/src

INCLUDES := -I$(MCCL_HOME)/include $(INCLUDES) -I$(COMMON_INC)
LIBRARIES := -L$(MCCL_HOME)/lib $(LIBRARIES)

CTA_COUNT ?= 16
MTMUFLAGS += -DMCCL_DEVICE_CTA_COUNT=$(CTA_COUNT)

SOURCES = main.cu
ifeq ($(MPI),1)
OBJ_SUFFIX = .mpi
else
OBJ_SUFFIX = .thr
endif

MAIN_OBJ = main$(OBJ_SUFFIX).o
UTILS_OBJ = utils$(OBJ_SUFFIX).o
OBJECTS = $(MAIN_OBJ) $(UTILS_OBJ)

all: $(TARGET)

$(TARGET): $(OBJECTS)
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(OBJECTS) $(LIBRARIES) $(LDFLAGS) -o $@
else
	$(CXX) $(CXXBINFLAGS) $(OBJECTS) $(LIBRARIES) $(LDFLAGS) -lpthread -o $@
endif
	@echo "Built target $@"

# Compile the shared example utilities inside this example directory. A
# single common/src/utils.o would be rebuilt concurrently by every category
# when the top-level examples Makefile runs with -j.
$(UTILS_OBJ): $(COMMON_SRC)/utils.cc
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@
else
	$(CXX) $(CXXBINFLAGS) $(INCLUDES) -c $< -o $@
endif

$(MAIN_OBJ): main.cu
	$(MCC) $(MTLDFLAGS) $(MTMUFLAGS) $(INCLUDES) -c $< -o $@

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
	@echo "MCCL Example: Pure GIN AlltoAll Resource Sharing"
	@echo "  all   - Build (default, CTA_COUNT=$(CTA_COUNT))"
	@echo "  test  - Build and run"
	@echo "  clean - Remove build artifacts"
	@echo "  run with MPI, optionally: --sharing-mode gpu|cta|both"

.PHONY: all test clean install help
