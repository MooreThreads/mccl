#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = gin_collective_perf
COMMON_INC = ../../common/include
COMMON_SRC = ../../common/src
MCCL_BUILD_DIR ?= $(abspath ../../../build)
MCCL_SOURCE_INCLUDE ?= $(abspath ../../../src/include)
INCLUDES := -I$(COMMON_INC) -I$(MCCL_SOURCE_INCLUDE) -I$(MCCL_BUILD_DIR)/include \
            -I$(MCCL_BUILD_DIR)/include/mccl_device/gin/gdaki \
            -I$(MCCL_HOME)/include $(INCLUDES)
LIBRARIES := -L$(MCCL_BUILD_DIR)/lib -L$(MCCL_HOME)/lib $(LIBRARIES)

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

$(MAIN_OBJ): main.cu
	$(MCC) $(MTLDFLAGS) $(MTMUFLAGS) $(INCLUDES) -c $< -o $@

$(UTILS_OBJ): $(COMMON_SRC)/utils.cc
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@
else
	$(CXX) $(CXXBINFLAGS) $(INCLUDES) -c $< -o $@
endif

test: $(TARGET)
	NTHREADS=2 MCCL_GIN_TYPE=3 ./$(TARGET) --case alltoall -b 4 -e 4096 -w 2 -n 10

clean:
	rm -f main.o main.thr.o main.mpi.o utils.o utils.thr.o utils.mpi.o $(TARGET)

.PHONY: all test clean
