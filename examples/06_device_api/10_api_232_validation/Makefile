MUSA_HOME ?= /usr/local/musa
MCCL_HOME ?= ../../../build
ARCH ?= mp_31
MCC := $(MUSA_HOME)/bin/mcc
TRAP_HANDLER ?= $(shell $(MCC) -print-resource-dir)/lib/linux/trap_handler.o
MPI_CFLAGS := $(shell mpicxx --showme:compile)
MPI_LIBS := $(shell mpicxx --showme:link)
CPPFLAGS := -I$(MCCL_HOME)/include -I$(MCCL_HOME)/include/mccl_device/gin/gdaki -I$(MUSA_HOME)/include/cccl
FLAGS := -std=c++17 -O2 -fPIC -mtgpu --cuda-gpu-arch=$(ARCH)
LIBS := -L$(MCCL_HOME)/lib -Wl,-rpath,$(abspath $(MCCL_HOME))/lib -lmccl -L$(MUSA_HOME)/lib -lmusart $(MPI_LIBS)
HEADERS := $(shell find $(MCCL_HOME)/include/mccl_device -name '*.h')

all: api_232_validation
host_validation: host.c $(HEADERS)
	$(CC) -std=c11 -I$(MCCL_HOME)/include -I$(MUSA_HOME)/include $< -o $@
legacy_validation: legacy.cu
	$(MCC) $(FLAGS) -I$(LEGACY_INCLUDE) -I$(LEGACY_INCLUDE)/mccl_device/gin/gdaki -I$(MUSA_HOME)/include/cccl $(MPI_CFLAGS) $< -o $@ $(LIBS)
api_232_validation: main.cu $(HEADERS)
	$(MCC) $(FLAGS) $(CPPFLAGS) $(MPI_CFLAGS) $< -o $@ $(LIBS)
test: all
	MUSA_VISIBLE_DEVICES=0,1 timeout 120s mpirun -np 2 ./api_232_validation
jit_validation: jit.cc $(HEADERS)
	mpicxx -std=c++17 $(CPPFLAGS) -I$(MUSA_HOME)/include $< -o $@ $(LIBS) -lmtrtc -lmusa
ir_validation: jit.cc $(HEADERS)
	mpicxx -std=c++17 -DMCCL_TEST_IR $(CPPFLAGS) -I$(MUSA_HOME)/include $< -o $@ $(LIBS) -lmusa
ir_consumer.bc: ir_kernel.cu $(HEADERS) $(MCCL_HOME)/include/mccl_device_wrapper.h
	$(MCC) $(FLAGS) -fgpu-rdc --cuda-device-only -c -emit-llvm $(CPPFLAGS) $< -o $@
ir_linked.bc: ir_consumer.bc $(MCCL_HOME)/lib/libmccl_device_$(ARCH).bc
	$(MUSA_HOME)/bin/llvm-link $^ -o $@
ir_optimized.bc: ir_linked.bc
	$(MUSA_HOME)/bin/opt -internalize -internalize-public-api-list=irGin -globaldce -O2 $< -o $@
ir_module.o: ir_optimized.bc
	$(MUSA_HOME)/bin/llc -march=mtgpu -mcpu=$(ARCH) -filetype=obj -relocation-model=pic -mtgpu-linktime-metadata-fixup -mtgpu-linktime-shared-fixup -O2 $< -o $@
ir_module.out: ir_module.o
	$(MUSA_HOME)/bin/ld.lld -shared --no-undefined --mtgpu-linktime-metadata-fixup $< $(TRAP_HANDLER) -o $@
ir-test-build: ir_validation ir_module.out
ir:
	$(MAKE) -C ../../../bindings/ir BUILDDIR=$(abspath $(MCCL_HOME)) ARCH=$(ARCH)
.PHONY: all test ir ir-test-build
