#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

#
# SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#

include ../makefiles/common.mk
include ../makefiles/version.mk

##### src files
INCEXPORTS  := mccl.h mccl_common.h mccl_device.h atomic_ref_wa.h \
	$(patsubst include/%,%,$(wildcard include/mccl_device/*.h include/mccl_device/*/*.h include/mccl_device/*/*/*.h)) \
	$(patsubst include/%,%,$(wildcard include/plugin/*.h include/plugin/*/*.h))

LIBSRCFILES := \
	bootstrap.cc channel.cc collectives.cc debug.cc enqueue.cc group.cc \
	init.cc init_mttx.cc proxy.cc transport.cc mnmtl.cc allocator.cc mem_manager.cc dev_runtime.cc sym_kernels.cc ce_coll.cc \
	$(wildcard graph/*.cc) \
	$(wildcard rma/*.cc) \
	$(wildcard misc/*.cc) \
	$(wildcard transport/*.cc) \
	$(wildcard transport/net_ib/*.cc) \
	$(wildcard transport/gdaki/*.cc) \
	$(wildcard register/*.cc) \
	$(wildcard plugin/*.cc) \
	$(wildcard plugin/net/*.cc) \
	$(wildcard plugin/tuner/*.cc) \
	$(wildcard plugin/profiler/*.cc) \
	$(wildcard plugin/env/*.cc) $(wildcard plugin/rma/*.cc) \
	$(wildcard mccl_device/*.cc) \
	$(wildcard scheduler/*.cc) \
	$(wildcard gin/*.cc) \
	$(filter-out ras/client.cc,$(wildcard ras/*.cc))
BINSRCFILES := ras/client.cc

##### lib files
LIBNAME     := libmccl.so
STATICLIBNAME := libmccl_static.a
##### binaries
BINNAME := mcclras
##### pkgconfig files
PKGCONFIGFILE := mccl.pc
##### dirs
BUILDDIR ?= $(abspath ../build)
INCDIR := $(BUILDDIR)/include
LIBDIR := $(BUILDDIR)/lib
OBJDIR := $(BUILDDIR)/obj
PKGDIR := $(BUILDDIR)/lib/pkgconfig
BINDIR := $(BUILDDIR)/bin

##### target files
MUSARTLIB  ?= musart_static

# Use compatibility shim only with static musart
ifeq ($(MUSARTLIB), musart_static)
	LIBSRCFILES += enhcompat.cc
endif

INCTARGETS := $(INCEXPORTS:%=$(INCDIR)/%)
LIBSONAME  := $(LIBNAME:%=%.$(MCCL_MAJOR))
LIBTARGET  := $(LIBNAME:%=%.$(MCCL_MAJOR).$(MCCL_MINOR).$(MCCL_PATCH))
STATICLIBTARGET := $(STATICLIBNAME)
PKGTARGET  := $(PKGCONFIGFILE)
LIBOBJ     := $(LIBSRCFILES:%.cc=$(OBJDIR)/%.o)
BINOBJ     := $(BINSRCFILES:%.cc=$(OBJDIR)/%.o)
DEPFILES   := $(LIBOBJ:%.o=%.d) $(BINOBJ:%.o=%.d)
LDFLAGS    += -L${MUSA_LIB} -lmusart -lpthread -lrt -ldl
INCPLUGIN  := include/plugin

MCCL_DEVICE_ARCHS ?= mp_31 mp_32
override MCCL_DEVICE_ARCHS := $(sort $(strip $(MCCL_DEVICE_ARCHS)))
MCCL_SUPPORTED_DEVICE_ARCHS := mp_31 mp_32 mp_42 mp_43
MCCL_UNKNOWN_DEVICE_ARCHS := $(filter-out $(MCCL_SUPPORTED_DEVICE_ARCHS),$(MCCL_DEVICE_ARCHS))
ifneq ($(strip $(MCCL_UNKNOWN_DEVICE_ARCHS)),)
$(error Unsupported MCCL_DEVICE_ARCHS: $(MCCL_UNKNOWN_DEVICE_ARCHS); supported values: $(MCCL_SUPPORTED_DEVICE_ARCHS))
endif
ifeq ($(strip $(MCCL_DEVICE_ARCHS)),)
$(error MCCL_DEVICE_ARCHS must contain at least one architecture)
endif

MCCL_HOST_ARCH := $(firstword $(MCCL_DEVICE_ARCHS))
DEVICE_ARCH_MANIFESTS := $(addsuffix /manifest,$(addprefix $(BUILDDIR)/obj/device/,$(MCCL_DEVICE_ARCHS)))
DEVICE_GLUES := $(addsuffix /device_glue.o,$(addprefix $(BUILDDIR)/obj/device/,$(MCCL_DEVICE_ARCHS)))
DEVICE_HOST_MANIFEST := $(BUILDDIR)/obj/device/$(MCCL_HOST_ARCH)/host_manifest
comma := ,
empty :=
space := $(empty) $(empty)
MCCL_DEVICE_ARCH_KEY := $(subst $(space),_,$(MCCL_DEVICE_ARCHS))
DEVICE_STAGEDIR := $(BUILDDIR)/obj/device/stage-$(MCCL_DEVICE_ARCH_KEY)
DEVICE_COMBINED_BUNDLE := $(DEVICE_STAGEDIR)/device_glue.musafb
DEVICE_INSERT_HOST := $(DEVICE_STAGEDIR)/common.host_insert
DEVMANIFEST := $(DEVICE_STAGEDIR)/manifest
BUILD_ARCHS_FILE := $(BUILDDIR)/obj/device/build_archs
DEVICE_BUNDLER_TARGETS := $(subst $(space),,$(foreach arch,$(MCCL_DEVICE_ARCHS),$(comma)musa-mtgpu-mt-musa--$(arch)))
DEVICE_BUNDLER_TARGETS := host-x86_64-unknown-linux$(DEVICE_BUNDLER_TARGETS)
DEVICE_BUNDLER_INPUTS := $(subst $(space),,$(foreach arch,$(MCCL_DEVICE_ARCHS),$(comma)$(BUILDDIR)/obj/device/$(arch)/device_glue.o))
DEVICE_BUNDLER_INPUTS := /dev/null$(DEVICE_BUNDLER_INPUTS)
DEVICE_INCFLAGS := -I./device -I. -I$(INCDIR) -I$(INCDIR)/mccl_device/gin/gdaki -Iinclude -Iinclude/plugin
DEVICE_FATBIN_FLAGS := $(DEVICE_INCFLAGS) -mtgpu -c -fgpu-rdc --cuda-host-only -fPIC -g -pthread -std=c++17 -Xclang -fcuda-include-gpubinary

# DOCA GPUNetIO definitions
DOCA_HOME        ?= transport/gdaki/doca-gpunetio
DOCA_INC_INSTALL := $(INCDIR)/mccl_device/gin/gdaki/doca_gpunetio
DOCA_OBJDIR      := $(OBJDIR)/transport/gdaki/doca-gpunetio
DOCA_INCLUDES    := $(DOCA_HOME)/include/doca_gpunetio_device.h $(wildcard $(DOCA_HOME)/include/common/*.h) $(wildcard $(DOCA_HOME)/include/device/*.cuh)
DOCA_INCTARGETS  := $(DOCA_INCLUDES:$(DOCA_HOME)/include/%=$(DOCA_INC_INSTALL)/%)
INCTARGETS       += $(DOCA_INCTARGETS)
DOCA_LIBSRC      := doca_verbs_qp.cpp doca_verbs_cq.cpp doca_verbs_device_attr.cpp doca_verbs_umem.cpp doca_verbs_srq.cpp doca_verbs_uar.cpp doca_gpunetio.cpp doca_gpunetio_log.cpp doca_gpunetio_high_level.cpp doca_verbs_musa_wrapper.cpp doca_verbs_mlx5dv_wrapper.cpp doca_verbs_ibv_wrapper.cpp doca_gpunetio_gdrcopy.cpp
DOCA_LIBOBJ      := $(DOCA_LIBSRC:%.cpp=$(DOCA_OBJDIR)/%.o)
LIBOBJ           += $(DOCA_LIBOBJ)

##### rules
build : lib staticlib binary

lib : $(INCTARGETS) $(LIBDIR)/$(LIBTARGET) $(PKGDIR)/$(PKGTARGET)

staticlib : $(LIBDIR)/$(STATICLIBTARGET)

binary : $(BINDIR)/$(BINNAME)

$(BUILDDIR)/obj/device/%/manifest: ALWAYS_REBUILD $(INCTARGETS)
	$(MAKE) -C ./device all BUILDDIR=$(BUILDDIR) MCCL_DEVICE_ARCH=$* MCC_GENCODE="--cuda-gpu-arch=$*"

$(BUILDDIR)/obj/device/%/device_glue.o: $(BUILDDIR)/obj/device/%/manifest
	@test -f $@ || { echo "error: $@ was not produced by the device sub-make" >&2; exit 1; }

$(BUILDDIR)/obj/device/%/host_manifest: $(BUILDDIR)/obj/device/%/manifest
	@test -f $@ || { echo "error: $@ was not produced by the device sub-make" >&2; exit 1; }

$(DEVICE_COMBINED_BUNDLE): $(DEVICE_GLUES)
	@printf "Bundling   %-35s > %s\n" "$(MCCL_DEVICE_ARCHS)" $@
	mkdir -p $(dir $@)
	$(MUSA_HOME)/bin/clang-offload-bundler -type=o -bundle-align=4096 \
		-targets=$(DEVICE_BUNDLER_TARGETS) \
		-inputs=$(DEVICE_BUNDLER_INPUTS) \
		-outputs=$@

$(DEVICE_INSERT_HOST): device/common.cu $(DEVICE_COMBINED_BUNDLE) $(INCTARGETS)
	@printf "Embedding  %-35s > %s\n" "$(MCCL_DEVICE_ARCHS)" $@
	mkdir -p $(dir $@)
	$(MCC) device/common.cu $(DEVICE_FATBIN_FLAGS) -Xclang $(DEVICE_COMBINED_BUNDLE) -o $@

$(DEVMANIFEST): ALWAYS_REBUILD $(DEVICE_ARCH_MANIFESTS) $(DEVICE_HOST_MANIFEST) $(DEVICE_INSERT_HOST)
	@cat $(DEVICE_HOST_MANIFEST) > $@
	@echo $(DEVICE_INSERT_HOST) >> $@

# Empty target to force rebuild
.PHONY: ALWAYS_REBUILD
ALWAYS_REBUILD:

-include $(DEPFILES)
$(LIBDIR)/$(LIBTARGET) $(LIBDIR)/$(STATICLIBTARGET) : $(LIBOBJ)

$(INCDIR)/mccl.h : mccl.h.in ../makefiles/version.mk
# MCCL_VERSION(X,Y,Z) ((X) * 10000 + (Y) * 100 + (Z))
	@$(eval MCCL_VERSION := $(shell printf "%d%02d%02d" $(MCCL_MAJOR) $(MCCL_MINOR) $(MCCL_PATCH)))
	mkdir -p $(INCDIR)
	@printf "Generating %-35s > %s\n" $< $@
	sed -e "s/\$${mccl:Major}/$(MCCL_MAJOR)/g" \
	    -e "s/\$${mccl:Minor}/$(MCCL_MINOR)/g" \
	    -e "s/\$${mccl:Patch}/$(MCCL_PATCH)/g" \
	    -e "s/\$${mccl:Suffix}/$(MCCL_SUFFIX)/g" \
	    -e "s/\$${mccl:Version}/$(MCCL_VERSION)/g" \
	    $< > $@

$(LIBDIR)/$(LIBTARGET): $(LIBOBJ) $(DEVMANIFEST) libmccl.map
	@printf "Linking    %-35s > %s\n" $(LIBTARGET) $@
	@rm -f $(BUILD_ARCHS_FILE)
	mkdir -p $(LIBDIR)
	$(CXX) $(CXXBINFLAGS) -shared -Wl,--version-script=libmccl.map -Wl,--no-as-needed -Wl,-soname,$(LIBSONAME) -o $@ $(LIBOBJ) $$(cat $(DEVMANIFEST)) $(LDFLAGS)
	ln -sf $(LIBSONAME) $(LIBDIR)/$(LIBNAME)
	ln -sf $(LIBTARGET) $(LIBDIR)/$(LIBSONAME)
	@mkdir -p $(dir $(BUILD_ARCHS_FILE))
	@printf '%s\n' '$(MCCL_DEVICE_ARCHS)' > $(BUILD_ARCHS_FILE).tmp
	@mv $(BUILD_ARCHS_FILE).tmp $(BUILD_ARCHS_FILE)

$(LIBDIR)/$(STATICLIBTARGET): $(LIBOBJ) $(DEVMANIFEST)
	@printf "Archiving  %-35s > %s\n" $(STATICLIBTARGET) $@
	mkdir -p $(LIBDIR)
	ar cr $@ $(LIBOBJ) $$(cat $(DEVMANIFEST))

$(BINDIR)/$(BINNAME): $(BINOBJ)
	@printf "Linking    %-35s > %s\n" $(BINNAME) $@
	mkdir -p $(BINDIR)
	$(CXX) $(CXXBINFLAGS) $^ -o $@ $(LDFLAGS)

$(PKGDIR)/mccl.pc : mccl.pc.in
	mkdir -p $(PKGDIR)
	@printf "Generating %-35s > %s\n" $< $@
	sed -e 's|$${mccl:Prefix}|\$(PREFIX)|g' \
	    -e "s/\$${mccl:Major}/$(MCCL_MAJOR)/g" \
	    -e "s/\$${mccl:Minor}/$(MCCL_MINOR)/g" \
	    -e "s/\$${mccl:Patch}/$(MCCL_PATCH)/g" \
	    $< > $@

$(INCDIR)/%.h : %.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(INCDIR)
	install -m 644 $< $@

$(INCDIR)/mccl_%.h : include/mccl_%.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(INCDIR)
	install -m 644 $< $@

$(INCDIR)/atomic_ref_wa.h: include/atomic_ref_wa.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(INCDIR)
	install -m 644 $< $@

$(INCDIR)/plugin/%.h: include/plugin/%.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p `dirname $@`
	install -m 644 $< $@

$(INCDIR)/mccl_device/%.h: include/mccl_device/%.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(INCDIR)/mccl_device
	install -m 644 $< $@

$(INCDIR)/mccl_device/impl/%.h: include/mccl_device/impl/%.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(INCDIR)/mccl_device/impl
	install -m 644 $< $@

$(INCDIR)/mccl_device/gin/%.h: include/mccl_device/gin/%.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(INCDIR)/mccl_device/gin
	install -m 644 $< $@

$(INCDIR)/mccl_device/gin/gdaki/%.h: include/mccl_device/gin/gdaki/%.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(INCDIR)/mccl_device/gin/gdaki
	install -m 644 $< $@

$(INCDIR)/mccl_device/gin/proxy/%.h: include/mccl_device/gin/proxy/%.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(INCDIR)/mccl_device/gin/proxy
	install -m 644 $< $@

$(DOCA_INC_INSTALL)/%.h: $(DOCA_HOME)/include/%.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(DOCA_INC_INSTALL)
	install -m 644 $< $@

$(DOCA_INC_INSTALL)/common/%.h: $(DOCA_HOME)/include/common/%.h
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(DOCA_INC_INSTALL)/common
	install -m 644 $< $@

$(DOCA_INC_INSTALL)/device/%.cuh: $(DOCA_HOME)/include/device/%.cuh
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(DOCA_INC_INSTALL)/device
	install -m 644 $< $@

$(PKGDIR)/%.pc : %.pc
	@printf "Grabbing   %-35s > %s\n" $< $@
	mkdir -p $(PKGDIR)
	install -m 644 $< $@

$(OBJDIR)/%.o : %.cc $(INCTARGETS)
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p `dirname $@`
	$(CXX) -x musa -I. -I$(INCDIR) $(CXXBINFLAGS) $(GCOV_FLAGS) -Iinclude -I$(INCPLUGIN) -I$(DOCA_HOME)/include -c $< -o $@
	$(CXX) -x musa -I.  -I$(INCDIR) $(CXXFLAGS) -Iinclude -I$(INCPLUGIN) -I$(DOCA_HOME)/include -M $< > $(@:%.o=%.d.tmp)
	@sed "0,/^.*:/s//$(subst /,\/,$@):/" $(@:%.o=%.d.tmp) > $(@:%.o=%.d)
	@sed -e 's/.*://' -e 's/\\$$//' < $(@:%.o=%.d.tmp) | fmt -1 | \
                sed -e 's/^ *//' -e 's/$$/:/' >> $(@:%.o=%.d)
	@rm -f $(@:%.o=%.d.tmp)

$(DOCA_OBJDIR)/%.o : $(DOCA_HOME)/src/%.cpp
	@printf "Compiling  %-35s > %s\n" $< $@
	mkdir -p `dirname $@`
	$(CXX) -I$(DOCA_HOME)/src -I$(DOCA_HOME)/include $(CXXFLAGS) -c $< -o $@
	@$(CXX) -I$(DOCA_HOME)/src -I$(DOCA_HOME)/include $(CXXFLAGS) -M $< > $(@:%.o=%.d.tmp)
	@sed "0,/^.*:/s//$(subst /,\/,$@):/" $(@:%.o=%.d.tmp) > $(@:%.o=%.d)
	@sed -e 's/.*://' -e 's/\\$$//' < $(@:%.o=%.d.tmp) | fmt -1 | \
                sed -e 's/^ *//' -e 's/$$/:/' >> $(@:%.o=%.d)
	@rm -f $(@:%.o=%.d.tmp)

clean :
	$(MAKE) -C device clean
	rm -rf ${BINDIR} ${INCDIR} ${LIBDIR} ${PKGDIR} ${OBJDIR}

install : build
	mkdir -p $(PREFIX)/lib
	mkdir -p $(PREFIX)/lib/pkgconfig
	mkdir -p $(PREFIX)/include
	mkdir -p $(PREFIX)/bin
	cp -P -v $(BUILDDIR)/lib/lib* $(PREFIX)/lib/
	cp -P -v $(BUILDDIR)/lib/pkgconfig/* $(PREFIX)/lib/pkgconfig/
	cp -v -r $(BUILDDIR)/include/* $(PREFIX)/include/
	cp -v $(BUILDDIR)/bin/mcclras $(PREFIX)/bin/

FILESTOFORMAT := $(shell find . -name ".\#*" -prune -o \( -name "*.cc" -o -name "*.h" \) -print | grep -v -E 'ibvwrap.h|mtmlwrap.h|gdrwrap.h|mccl.h')
# Note that formatting.mk defines a new target so in order to not overwrite the default target,
# it shouldn't be included at the top. Also, it uses the above definition of FILESTOFORMAT as well
# as the BUILDDIR variable.
include ../makefiles/formatting.mk
