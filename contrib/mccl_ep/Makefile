#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
#
# MCCL_EP: Expert Parallelism extension for MCCL
#
# Build with: make -C contrib/mccl_ep MCCL_ROOT=/path/to/mccl/package
# MCCL_ROOT must contain a matching include/ and lib/.  If it is not supplied,
# the build selects one complete root in this order:
#   1. MCCL_INSTALL_PREFIX (default: /usr/local/musa)
#   2. MCCL_PACKAGE_ROOT  (default: ../../package/mccl)
#   3. BUILDDIR           (source-build compatibility fallback)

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

.PHONY: all clean lib ep_test ep_bench ep_unit_tests ll_profile_harness check_mccl package

BUILDDIR ?= $(abspath ../../build)
OBJDIR := $(BUILDDIR)/obj/mccl_ep
LIBDIR := $(BUILDDIR)/lib
# Keep the MCCL dependency independent from MUSA_HOME.  Select MCCL headers and
# libmccl.so atomically from one root; never fall back header-by-header across
# an installed package, an extracted package and the source tree.
MCCL_INSTALL_PREFIX ?= /usr/local/musa
MCCL_PACKAGE_ROOT ?= $(abspath ../../package/mccl)

# Backward-compatible spelling used by earlier integration scripts.
ifneq ($(strip $(MCCL_PREFIX)),)
  MCCL_ROOT ?= $(MCCL_PREFIX)
endif

ifndef MCCL_ROOT
  ifneq ($(and $(wildcard $(MCCL_INSTALL_PREFIX)/include/mccl.h),$(wildcard $(MCCL_INSTALL_PREFIX)/include/mccl_device.h),$(wildcard $(MCCL_INSTALL_PREFIX)/lib/libmccl.so)),)
    MCCL_ROOT := $(MCCL_INSTALL_PREFIX)
  else ifneq ($(and $(wildcard $(MCCL_PACKAGE_ROOT)/include/mccl.h),$(wildcard $(MCCL_PACKAGE_ROOT)/include/mccl_device.h),$(wildcard $(MCCL_PACKAGE_ROOT)/lib/libmccl.so)),)
    MCCL_ROOT := $(MCCL_PACKAGE_ROOT)
  else
    MCCL_ROOT := $(BUILDDIR)
  endif
endif

MCCL_INC ?= $(MCCL_ROOT)/include
MCCL_LIBDIR ?= $(MCCL_ROOT)/lib
MCCL_INCFLAGS := -I$(MCCL_INC)
INCDIR := $(BUILDDIR)/include
DST_DIR := $(BUILDDIR)/test/mccl_ep
MCCL_EP_VERSION ?= 0.1.0
PACKAGE_OUTPUT_DIR ?= $(BUILDDIR)/pkg/mccl_ep

# Include paths - add current directory so common.hpp can find device/ep headers.
# MCCL_INC is intentionally the only MCCL header root in this list.
INCFLAGS = $(MCCL_INCFLAGS) -I. -I./include -I./device

# GIN (Global Input Network) support - adds multinode RDMA capabilities


# Rebuild MTMUFLAGS with our MCC_GENCODE (after INCFLAGS is complete)
# Add --expt-relaxed-constexpr for std::max, std::min, etc. in device code
# MUSA code MUST use -fvisibility=hidden for kernel registration to work correctly.
# The mcclEp* API is in mccl_ep.cc (compiled with CXXFLAGS), so it still gets exported.
MTMUFLAGS := -x musa -mtgpu -fPIC -pthread -fvisibility=hidden $(MCC_GENCODE) $(INCFLAGS) $(CXXSTD)
# Optional compile-time switches used for reversible kernel A/B experiments.
# Example: make ... MCCL_EP_EXTRA_MTMUFLAGS=-DMCCL_EP_HT_DIRECT_BLOCK_SIZE=128
MCCL_EP_EXTRA_MTMUFLAGS ?=
MTMUFLAGS += $(MCCL_EP_EXTRA_MTMUFLAGS)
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
LIBNAME := libmccl_ep_static.a
LIBTARGET := $(LIBDIR)/$(LIBNAME)

# Shared library output
SOLIBNAME := libmccl_ep.so
SOLIBTARGET := $(LIBDIR)/$(SOLIBNAME)

# Header installation
HEADERS := include/mccl_ep.h include/common.hpp
HEADER_TARGETS := $(HEADERS:include/%=$(INCDIR)/%)

# Build targets
all: lib ep_test ep_bench

check_mccl:
	@test -f "$(MCCL_INC)/mccl.h" || { echo "ERROR: missing $(MCCL_INC)/mccl.h"; exit 1; }
	@test -f "$(MCCL_INC)/mccl_device.h" || { echo "ERROR: missing $(MCCL_INC)/mccl_device.h"; exit 1; }
	@test -f "$(MCCL_INC)/mccl_device/core.h" || { echo "ERROR: missing $(MCCL_INC)/mccl_device/core.h"; exit 1; }
	@test -e "$(MCCL_LIBDIR)/libmccl.so" || { echo "ERROR: missing $(MCCL_LIBDIR)/libmccl.so"; exit 1; }
	@echo "Using MCCL_ROOT=$(MCCL_ROOT)"

lib: check_mccl $(LIBTARGET) $(SOLIBTARGET) $(HEADER_TARGETS)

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
	$(MAKE) -C tests \
		BUILDDIR=$(BUILDDIR) \
		MCCL_ROOT=$(MCCL_ROOT) \
		MCCL_INC=$(MCCL_INC) \
		MCCL_LIBDIR=$(MCCL_LIBDIR)

package: lib
	@mkdir -p $(PACKAGE_OUTPUT_DIR)
	@./pkg/create_package.sh \
		--build-dir "$(BUILDDIR)" \
		--output-dir "$(PACKAGE_OUTPUT_DIR)" \
		--version "$(MCCL_EP_VERSION)" \
		--mccl-root "$(MCCL_ROOT)" \
		--musa-root "$(MUSA_HOME)"

# Build ep_test and ep_bench (require MPI)
ifeq ($(MPI), 1)
MPI_CFLAGS := -DMPI_SUPPORT -I$(MPI_HOME)/include
# ep_bench uses the legacy C++ MPI bindings (MPI::Comm, MPI::Datatype, ...),
# which are provided by libmpi_cxx in OpenMPI.  Keep libmpi last so the
# C++ wrapper's references are resolved reliably when MPI_HOME is unset.
MPI_LDFLAGS := -L$(MPI_HOME)/lib -lmpi_cxx -lmpi

EP_TEST_MTMUFLAGS := -x musa -mtgpu $(MCC_GENCODE) $(MCCL_INCFLAGS) -I$(INCDIR) $(MPI_CFLAGS) -fPIC $(CXXSTD)
EP_TEST_NVLDFLAGS := -L$(LIBDIR) -L$(MCCL_LIBDIR) -L$(MUSA_LIB) -lmccl_ep -lmccl $(MPI_LDFLAGS) -lpthread -lrt -ldl -lmusart -lmusa

# ep_bench: performance benchmark (NVTX for profiling, MUPTI for kernel timing)
EP_BENCH_MTMUFLAGS := -x musa -mtgpu $(MCC_GENCODE) $(MCCL_INCFLAGS) -I$(INCDIR) $(MPI_CFLAGS) -fPIC $(CXXSTD)
EP_BENCH_NVLDFLAGS := -L$(LIBDIR) -L$(MCCL_LIBDIR) -L$(MUSA_LIB) -lmccl_ep -lmccl $(MPI_LDFLAGS) -lpthread -lrt -ldl -lmusart -lmusa -lmupti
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

EP_TEST_MTMUFLAGS := -x musa -mtgpu $(MCC_GENCODE) $(MCCL_INCFLAGS) -I$(INCDIR) $(MPI_CFLAGS) -fPIC $(CXXSTD)
EP_TEST_NVLDFLAGS := -L$(LIBDIR) -L$(MCCL_LIBDIR) -L$(MUSA_LIB) -lmccl_ep -lmccl $(MPI_LDFLAGS) -lpthread -lrt -ldl -lmusart -lmusa
EP_BENCH_MTMUFLAGS := -x musa -mtgpu $(MCC_GENCODE) $(MCCL_INCFLAGS) -I$(INCDIR) $(MPI_CFLAGS) -fPIC $(CXXSTD)
EP_BENCH_NVLDFLAGS := -L$(LIBDIR) -L$(MCCL_LIBDIR) -L$(MUSA_LIB) -lmccl_ep -lmccl $(MPI_LDFLAGS) -lpthread -lrt -ldl -lmusart -lmusa -lmupti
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
	rm -rf $(OBJDIR) $(LIBTARGET) $(LIBDIR)/libmccl_ep.a $(SOLIBTARGET) $(HEADER_TARGETS) $(DST_DIR)
	$(MAKE) -C tests BUILDDIR=$(BUILDDIR) clean
