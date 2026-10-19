#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = gin_rma_perf
COMMON_INC = ../../common/include
COMMON_SRC = ../../common/src

MCCL_BUILD_DIR ?= $(abspath ../../../build)
MCCL_SOURCE_INCLUDE ?= $(abspath ../../../src/include)
INCLUDES := -I$(COMMON_INC) -I$(MCCL_SOURCE_INCLUDE) -I$(MCCL_BUILD_DIR)/include \
            -I$(MCCL_BUILD_DIR)/include/mccl_device/gin/gdaki \
            -I$(MCCL_HOME)/include $(INCLUDES)
LIBRARIES := -L$(MCCL_BUILD_DIR)/lib -L$(MCCL_HOME)/lib $(LIBRARIES)

CTA_COUNT ?= 4
SPECIALIZED_CALLERS ?= 4
PERF_COUNTERS ?= 0
MTMUFLAGS += -DMCCL_GIN_PERF_CTA_COUNT=$(CTA_COUNT) \
              -DMCCL_GIN_PERF_SPECIALIZED_CALLERS=$(SPECIALIZED_CALLERS) \
              -DMCCL_DEVICE_GIN_GDAKI_ENABLE_PERF_COUNTERS=$(PERF_COUNTERS)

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
	NTHREADS=2 ./$(TARGET) -b 4 -e 4096 -w 2 -n 10 -o put_signal

clean:
	rm -f main.o main.thr.o main.mpi.o utils.o utils.thr.o utils.mpi.o $(TARGET)

.PHONY: all test clean
