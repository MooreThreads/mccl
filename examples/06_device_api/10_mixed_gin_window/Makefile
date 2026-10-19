# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = mixed_gin_window
COMMON_INC = ../../common/include
COMMON_SRC = ../../common/src
INCLUDES := -I$(MCCL_HOME)/include $(INCLUDES) -I$(COMMON_INC)
LIBRARIES := -L$(MCCL_HOME)/lib $(LIBRARIES) -L$(MUSA_HOME)/lib/stubs -lmusa
SOURCES = main.cc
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
	$(CXX) $(CXXBINFLAGS) $(OBJECTS) $(LIBRARIES) $(LDFLAGS) -lpthread -lmpi_cxx -lmpi -o $@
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

$(MAIN_OBJ): main.cc
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@
else
	$(CXX) $(CXXBINFLAGS) $(INCLUDES) -c $< -o $@
endif

test: $(TARGET)
	@echo "$(TARGET) is a registration-contract example; run with an overlay producer."

clean:
	rm -f $(OBJECTS) $(TARGET)

.PHONY: all test clean
