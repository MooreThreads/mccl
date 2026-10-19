#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
#
# MCCL_EP: Expert Parallelism extension for MCCL
#
# Build with: make -C contrib/mccl_ep
# Requires MCCL to be built first: make src.build

# std::optional and other C++17 features used in mccl_moe.cc
CXXSTD := -std=c++17
include ../../makefiles/common.mk

# Accept MCCL/MUSA architectures supported by this port.
# This MUSA-only port accepts mp_22+.
MP_ARCHES := $(shell echo '$(MCC_GENCODE)' | grep -oE 'mp_([0-9]+)' | sed 's/mp_//' | sort -u)
SM_ARCHES := $(shell echo '$(MCC_GENCODE)' | grep -oE 'sm_([0-9]+)' | sed 's/sm_//' | sort -u)
HAS_SUPPORTED_MP := $(shell for mp in $(MP_ARCHES); do if [ $$mp -ge 22 ]; then echo yes; break; fi; done)
HAS_UNSUPPORTED_MP := $(shell for mp in $(MP_ARCHES); do if [ $$mp -lt 22 ]; then echo yes; break; fi; done)
ifneq ($(SM_ARCHES),)
  $(error ERROR: MCC_GENCODE for MCCL_EP is MUSA-only and does not support sm_* architectures. Current value: $(MCC_GENCODE))
endif
ifeq ($(HAS_UNSUPPORTED_MP),yes)
  $(error ERROR: MCC_GENCODE for MCCL_EP supports mp_22+. Found incompatible MUSA architecture. Current value: $(MCC_GENCODE))
endif
ifneq ($(HAS_SUPPORTED_MP),yes)
  $(error ERROR: MCC_GENCODE for MCCL_EP must include mp_22+. Current value: $(MCC_GENCODE))
endif

.PHONY: all clean lib ep_test ep_bench ep_unit_tests ll_profile_harness

BUILDDIR ?= $(abspath ../../build)
OBJDIR := $(BUILDDIR)/obj/mccl_ep
LIBDIR := $(BUILDDIR)/lib
MCCL_LIBDIR ?= $(LIBDIR)
INCDIR := $(BUILDDIR)/include
DST_DIR := $(BUILDDIR)/test/mccl_ep

# Include paths - add current directory so common.hpp can find device/ep headers
# Include MCCL source headers for GIN support
INCFLAGS = -I. -I./include -I./device -I$(BUILDDIR)/include -I$(BUILDDIR)/include/mccl_device -I../../src/include

# GIN (Global Input Network) support - adds multinode RDMA capabilities


# Rebuild MTMUFLAGS with our MCC_GENCODE (after INCFLAGS is complete)
# Add --expt-relaxed-constexpr for std::max, std::min, etc. in device code
# MUSA code MUST use -fvisibility=hidden for kernel registration to work correctly.
# The mcclEp* API is in mccl_ep.cc (compiled with CXXFLAGS), so it still gets exported.
MTMUFLAGS := -x musa -mtgpu -fPIC -pthread -fvisibility=hidden $(MCC_GENCODE) $(INCFLAGS) $(CXXSTD)
CXXFLAGS += $(INCFLAGS) -fPIC -fvisibility=default

# Configurable LSA team size range for compile-time instantiation.
# Restricting the range reduces build time during development.  Example:
#   make _MCCL_EP_LSA_TEAM_SIZE_MIN=8 _MCCL_EP_LSA_TEAM_SIZE_MAX=8
_MCCL_EP_LSA_TEAM_SIZE_MIN ?= 4
_MCCL_EP_LSA_TEAM_SIZE_MAX ?= 32
MTMUFLAGS += -D_MCCL_EP_LSA_TEAM_SIZE_MIN=$(_MCCL_EP_LSA_TEAM_SIZE_MIN)
MTMUFLAGS += -D_MCCL_EP_LSA_TEAM_SIZE_MAX=$(_MCCL_EP_LSA_TEAM_SIZE_MAX)

# Configurable NUM_LSA_TEAMS list for compile-time instantiation.
# Restricting the list reduces build time during development.  Example:
#   make _MCCL_EP_NUM_LSA_TEAMS_LIST="1 2" MPI=1 -j8
_MCCL_EP_NUM_LSA_TEAMS_LIST ?= 1 2 3 4 8
MTMUFLAGS += $(foreach N,$(_MCCL_EP_NUM_LSA_TEAMS_LIST),-D_MCCL_EP_NUM_LSA_TEAMS_$(N)=1)

# Dependency generation flags for automatic header tracking
DEPFLAGS = -MMD -MP

# Source files for library
HOST_SRC := mccl_ep.cc
DEVICE_SRC := device/low_latency.cu device/hybridep_adapter.cu
# Object files
HOST_OBJ := $(HOST_SRC:%.cc=$(OBJDIR)/%.o)
DEVICE_OBJ := $(DEVICE_SRC:%.cu=$(OBJDIR)/%.o)
ALL_OBJ := $(HOST_OBJ) $(DEVICE_OBJ)

# Library output
LIBNAME := libmccl_ep.a
LIBTARGET := $(LIBDIR)/$(LIBNAME)

# Shared library output
SOLIBNAME := libmccl_ep.so
SOLIBTARGET := $(LIBDIR)/$(SOLIBNAME)

# Header installation
HEADERS := include/mccl_ep.h include/common.hpp
HEADER_TARGETS := $(HEADERS:include/%=$(INCDIR)/%)

# Build targets
all: lib ep_test ep_bench

lib: $(LIBTARGET) $(SOLIBTARGET) $(HEADER_TARGETS)

# Compile host code
$(OBJDIR)/%.o: %.cc
	@echo "Compiling $<"
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile device code (with automatic header dependency generation)
$(OBJDIR)/%.o: %.cu
	@echo "Compiling $<"
	@mkdir -p $(dir $@)
	$(MCC) $(MTMUFLAGS) $(DEPFLAGS) -c $< -o $@

# Create static library
$(LIBTARGET): $(ALL_OBJ)
	@echo "Creating library $@"
	@mkdir -p $(dir $@)
	ar rcs $@ $^

# Create shared library (for Python ctypes)
# Links against libmccl.so for MCCL symbols (mcclCommMuDevice, etc.)
# Uses rpath so the library can find libmccl.so at runtime
$(SOLIBTARGET): $(ALL_OBJ)
	@echo "Creating shared library $@"
	@mkdir -p $(dir $@)
	$(CXX) -shared -o $@ $^ -L$(MCCL_LIBDIR) -lmccl $(LDFLAGS)

# Install headers
$(INCDIR)/%.h: include/%.h
	@echo "Installing $<"
	@mkdir -p $(dir $@)
	cp $< $@

$(INCDIR)/%.hpp: include/%.hpp
	@echo "Installing $<"
	@mkdir -p $(dir $@)
	cp $< $@

# Include generated dependency files (the - prefix silences errors if files don't exist yet)
-include $(ALL_OBJ:.o=.d)

LL_PROFILE_MTMUFLAGS := -x musa -mtgpu $(MCC_GENCODE) $(INCFLAGS) -fPIC $(CXXSTD)
LL_PROFILE_NVLDFLAGS := -L$(MCCL_LIBDIR) -L$(MUSA_LIB) -lmccl -lpthread -lrt -ldl -lmusart -lmusa

ll_profile_harness: $(OBJDIR)/device/low_latency.o $(HEADER_TARGETS) $(DST_DIR)/ll_profile_harness

$(DST_DIR)/ll_profile_harness.o: ll_profile_harness.cu
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $(LL_PROFILE_MTMUFLAGS) -c $<

$(DST_DIR)/ll_profile_harness: $(DST_DIR)/ll_profile_harness.o $(OBJDIR)/device/low_latency.o
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $^ $(LL_PROFILE_NVLDFLAGS)

ep_unit_tests: lib
	$(MAKE) -C tests BUILDDIR=$(BUILDDIR) MCCL_LIBDIR=$(MCCL_LIBDIR)

# Build ep_test and ep_bench (require MPI)
ifeq ($(MPI), 1)
MPI_CFLAGS := -DMPI_SUPPORT -I$(MPI_HOME)/include
MPI_LDFLAGS := -L$(MPI_HOME)/lib -lmpi

EP_TEST_MTMUFLAGS := -x musa -mtgpu $(MCC_GENCODE) -I$(INCDIR) $(MPI_CFLAGS) -fPIC $(CXXSTD)
EP_TEST_NVLDFLAGS := -L$(LIBDIR) -L$(MUSA_LIB) -lmccl_ep -lmccl $(MPI_LDFLAGS) -lpthread -lrt -ldl -lmusart -lmusa

# ep_bench: performance benchmark (NVTX for profiling, MUPTI for kernel timing)
EP_BENCH_MTMUFLAGS := -x musa -mtgpu $(MCC_GENCODE) -I$(INCDIR) $(MPI_CFLAGS) -fPIC $(CXXSTD)
EP_BENCH_NVLDFLAGS := -L$(LIBDIR) -L$(MUSA_LIB) -lmccl_ep -lmccl $(MPI_LDFLAGS) -lpthread -lrt -ldl -lmusart -lmusa -lmupti
ep_test: lib $(DST_DIR)/ep_test
ep_bench: lib $(DST_DIR)/ep_bench

$(DST_DIR)/ep_test.o: ep_test.cu
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $(EP_TEST_MTMUFLAGS) -c $<

$(DST_DIR)/ep_test: $(DST_DIR)/ep_test.o $(SOLIBTARGET)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $< $(EP_TEST_NVLDFLAGS)

$(DST_DIR)/ep_bench.o: ep_bench.cu
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $(EP_BENCH_MTMUFLAGS) -c $<

$(DST_DIR)/ep_bench: $(DST_DIR)/ep_bench.o $(SOLIBTARGET)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $< $(EP_BENCH_NVLDFLAGS)
else
ifeq ($(MPI_IBM),1)
MPI_CFLAGS := -DMPI_SUPPORT
MPI_LDFLAGS := -lmpi_ibm

EP_TEST_MTMUFLAGS := -x musa -mtgpu $(MCC_GENCODE) -I$(INCDIR) $(MPI_CFLAGS) -fPIC $(CXXSTD)
EP_TEST_NVLDFLAGS := -L$(LIBDIR) -L$(MUSA_LIB) -lmccl_ep -lmccl $(MPI_LDFLAGS) -lpthread -lrt -ldl -lmusart -lmusa
EP_BENCH_MTMUFLAGS := -x musa -mtgpu $(MCC_GENCODE) -I$(INCDIR) $(MPI_CFLAGS) -fPIC $(CXXSTD)
EP_BENCH_NVLDFLAGS := -L$(LIBDIR) -L$(MUSA_LIB) -lmccl_ep -lmccl $(MPI_LDFLAGS) -lpthread -lrt -ldl -lmusart -lmusa -lmupti
ep_test: lib $(DST_DIR)/ep_test
ep_bench: lib $(DST_DIR)/ep_bench

$(DST_DIR)/ep_test.o: ep_test.cu
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $(EP_TEST_MTMUFLAGS) -c $<

$(DST_DIR)/ep_test: $(DST_DIR)/ep_test.o $(SOLIBTARGET)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $< $(EP_TEST_NVLDFLAGS)

$(DST_DIR)/ep_bench.o: ep_bench.cu
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $(EP_BENCH_MTMUFLAGS) -c $<

$(DST_DIR)/ep_bench: $(DST_DIR)/ep_bench.o $(SOLIBTARGET)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(MCC) -o $@ $< $(EP_BENCH_NVLDFLAGS)
else
ep_test ep_bench:
	@echo "Skipping ep_test/ep_bench (MPI not enabled). Use MPI=1 to build."
endif
endif

clean:
	rm -rf $(OBJDIR) $(LIBTARGET) $(SOLIBTARGET) $(HEADER_TARGETS) $(DST_DIR)
	$(MAKE) -C tests BUILDDIR=$(BUILDDIR) clean
