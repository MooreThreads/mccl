#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = gin_flushasync_smoke

COMMON_INC = ../../common/include
COMMON_SRC = ../../common/src

INCLUDES := -I$(MCCL_HOME)/include $(INCLUDES) -I$(COMMON_INC)
LIBRARIES := -L$(MCCL_HOME)/lib $(LIBRARIES)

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
	MCCL_GIN_TYPE=2 $(MPIRUN) -np 2 ./$(TARGET)
else
	MCCL_GIN_TYPE=2 NTHREADS=2 ./$(TARGET)
endif

clean:
	rm -f $(OBJECTS) $(TARGET)

install: $(TARGET)
	@mkdir -p $(PREFIX)/bin
	cp $(TARGET) $(PREFIX)/bin/

help:
	@echo "MCCL Example: GIN flushAsync/wait smoke test"
	@echo "  all   - Build (default)"
	@echo "  test  - Build and run with 2 ranks"
	@echo "  clean - Remove build artifacts"

.PHONY: all test clean install help
