include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = mixed_gin_rdma
DEVICE_HEADERS := $(shell find $(MCCL_HOME)/include/mccl_device -type f) $(MCCL_HOME)/include/mccl_device.h
INCLUDES := -I$(MCCL_HOME)/include $(INCLUDES) -I../../common/include
LIBRARIES := -L$(MCCL_HOME)/lib $(LIBRARIES) -L$(MUSA_HOME)/lib/stubs -lmusa
ifeq ($(MPI),1)
OBJ_SUFFIX = .mpi
else
OBJ_SUFFIX = .thr
endif
MAIN_OBJ = main$(OBJ_SUFFIX).o
UTILS_OBJ = utils$(OBJ_SUFFIX).o
all: $(TARGET)
$(MAIN_OBJ): main.cu Makefile $(DEVICE_HEADERS)
	$(MCC) $(MTLDFLAGS) $(MTMUFLAGS) -O2 $(INCLUDES) -c $< -o $@
$(UTILS_OBJ): ../../common/src/utils.cc
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@
else
	$(CXX) $(CXXBINFLAGS) $(INCLUDES) -c $< -o $@
endif
$(TARGET): $(MAIN_OBJ) $(UTILS_OBJ)
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $^ $(LIBRARIES) $(LDFLAGS) -o $@
else
	$(CXX) $(CXXBINFLAGS) $^ $(LIBRARIES) $(LDFLAGS) -lpthread -o $@

endif
clean:
	rm -f main.o main.thr.o main.mpi.o utils.o utils.thr.o utils.mpi.o $(TARGET)
.PHONY: all clean
