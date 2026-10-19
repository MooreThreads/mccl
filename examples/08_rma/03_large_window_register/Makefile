#
# Copyright (c) 2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = large_window_register

COMMON_INC = ../../common/include
COMMON_SRC = ../../common/src
INCLUDES += -I$(COMMON_INC)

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

$(MAIN_OBJ): main.cc
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@
else
	$(CXX) $(CXXBINFLAGS) $(INCLUDES) -c $< -o $@
endif

$(UTILS_OBJ): $(COMMON_SRC)/utils.cc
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
	NTHREADS=2 ./$(TARGET)
endif

clean:
	rm -f main.o main.thr.o main.mpi.o utils.o utils.thr.o utils.mpi.o $(TARGET)

install: $(TARGET)
	@mkdir -p $(PREFIX)/bin
	cp $(TARGET) $(PREFIX)/bin/

help:
	@echo "MCCL Example: large symmetric-window registration across 2 GiB"
	@echo "============================================================="
	@echo ""
	@echo "Targets:"
	@echo "  all       - Build the example"
	@echo "  test      - Register/deregister windows across the 2 GiB boundary"
	@echo "  clean     - Clean build artifacts"
	@echo "  install   - Install to PREFIX/bin"

.PHONY: all test clean install help
