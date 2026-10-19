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
SPECIALIZED_STRIDE ?= 1
PERF_COUNTERS ?= 0
WARP_COOPERATIVE_WQE ?= 0
GIN_MULTI_CTA_TEST_ENV = MCCL_GIN_TYPE=3 MCCL_GIN_GDAKI_NIC_HANDLER=0 \
                         MCCL_GDAKI_USE_RELIABLE_DB=2 MCCL_CROSS_NIC=1 \
                         MCCL_GIN_GDAKI_QP_DEPTH=128 MCCL_DEBUG=INFO \
                         MCCL_DEBUG_SUBSYS=INIT,NET,TUNING MUSA_EXECUTION_TIMEOUT=20000
MTMUFLAGS += -DMCCL_GIN_PERF_CTA_COUNT=$(CTA_COUNT) \
              -DMCCL_GIN_PERF_SPECIALIZED_CALLERS=$(SPECIALIZED_CALLERS) \
              -DMCCL_GIN_PERF_SPECIALIZED_STRIDE=$(SPECIALIZED_STRIDE) \
              -DMCCL_GIN_GDAKI_WARP_COOPERATIVE_WQE=$(WARP_COOPERATIVE_WQE) \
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
	$(MAKE) gin-multi-cta-test

gin-multi-cta-test: $(TARGET)
ifeq ($(MPI),1)
	$(GIN_MULTI_CTA_TEST_ENV) $(MPIRUN) -np 2 ./$(TARGET) --case gin_multi_cta_test -b 4 -e 4
else
	$(GIN_MULTI_CTA_TEST_ENV) NTHREADS=2 ./$(TARGET) --case gin_multi_cta_test -b 4 -e 4
endif

clean:
	rm -f main.o main.thr.o main.mpi.o utils.o utils.thr.o utils.mpi.o $(TARGET)

.PHONY: all test gin-multi-cta-test clean
