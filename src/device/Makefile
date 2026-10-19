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

SHELL := /usr/bin/env bash
MAKEFLAGS += -r
.SUFFIXES:
.SECONDARY:

MCCLDIR := ../..
include $(MCCLDIR)/makefiles/common.mk
include $(MCCLDIR)/makefiles/version.mk

BUILDDIR ?= $(abspath ../../build)
# Internal per-architecture entry point.  The top-level src/Makefile passes
# MCCL_DEVICE_ARCH for each requested architecture; this default is only for
# direct manual debugging of one architecture.
MCCL_DEVICE_ARCH ?= mp_31
OBJDIR := $(BUILDDIR)/obj/device/$(MCCL_DEVICE_ARCH)

MANIFEST := $(OBJDIR)/manifest
HOST_MANIFEST := $(OBJDIR)/host_manifest
INCFLAGS  = -I. -I.. -I$(BUILDDIR)/include -I$(BUILDDIR)/include/mccl_device/gin/gdaki -I../include -I../include/plugin
MCC_LD := $(MUSA_HOME)/bin/lld
MCC_BASE_FLAGS = -mtgpu -c -fgpu-rdc -fPIC -pthread -fvisibility=hidden -std=c++17
MCC_DEVICE_FLAGS = $(MCC_BASE_FLAGS) --cuda-gpu-arch=$(MCCL_DEVICE_ARCH) --cuda-device-only
MCC_HOST_FLAGS = $(MCC_BASE_FLAGS) --cuda-host-only -g
ifneq ($(SAFETY),0)
MCC_HOST_FLAGS += -fstack-protector-strong -D_FORTIFY_SOURCE=3
endif

ifeq ($(DEBUG), 0)
MCC_HOST_FLAGS  += -O2
else
MCC_HOST_FLAGS  += -O0 -g
endif
COMPILE.cu = $(MCC)  $(INCFLAGS) $(MCC_DEVICE_FLAGS) $2 -o $1
COMPILE.kernel = $(MCC)  $(INCFLAGS) $(MCC_DEVICE_FLAGS) $2 -o $1
COMPILE.cc = $(CXX) -x musa  $(INCFLAGS) $(MCC_DEVICE_FLAGS) $2 -o $1
COMPILE.host = $(CXX) -x musa  $(INCFLAGS) $(MCC_HOST_FLAGS) $2 -o $1
define COMPILE_HOST
@$(SAY) "Compiling" $2;\
 mkdir -p $(dir $1);\
 $(call COMPILE.host,$1,$2)
endef
DEVGLUE_OBJ  := $(OBJDIR)/device_glue.o

MTMUFLAGS += $(INCFLAGS) 
CXXFLAGS  += $(INCFLAGS)

MTMUFLAGS_SYM += $(CXXSTD)  -x musa 
MTMUFLAGS_SYM += $(INCFLAGS) 

SAY = @bash -c 'path="$$2"; [[ "$$(realpath "$$2")" =~ ^$(subst .,\.,$(abspath $(MCCLDIR)))/(.*)$$ ]] && path="$${BASH_REMATCH[1]}"; printf "%-15s %s\n" "$$1" "$$path"' SAY

define COMPILE
@$(SAY) "Compiling" $2;\
 mkdir -p $(dir $1);\
 $(call COMPILE$(or $3,$(suffix $2)),$1,$2)
endef

ifeq ($(shell echo "$$((1000*$(MUSA_MAJOR) + 10*$(MUSA_MINOR) >= 12090))"),1)
#echo "do nothing for gen code ldmc fp8"
else ifeq ($(shell echo "$$((1000*$(MUSA_MAJOR) + 10*$(MUSA_MINOR) >= 12070))"),1)
#echo "do nothing for gen code ldmc fp8"
else
#echo "do nothing for gen code ldmc fp8"
endif

define COMPILE_SYM
@$(SAY) "Compiling" $2;\
 mkdir -p $(dir $1);\
	if [[ -n "$3" ]]; then\
	 $(MCC)  $(INCFLAGS) $(MCC_DEVICE_FLAGS) -c $2 -o $1;\
 else\
 touch $2.empty.cu; $(MCC)  $(INCFLAGS) $(MCC_DEVICE_FLAGS) -c $2.empty.cu -o $1; rm $2.empty.cu;\
 fi
endef

DEPENDS.cu = $(MCC) $(INCFLAGS) $(MCC_DEVICE_FLAGS) -M -c $1
DEPENDS.cc = $(DEPENDS.cu)
DEPENDS.host = $(MCC) $(INCFLAGS) $(MCC_HOST_FLAGS) -M -c $1
define DEPENDS
@$(SAY) "Dependencies" $2;\
 mkdir -p $(dir $1);\
 mk=$$($(call DEPENDS$(suffix $2),$2));\
 [[ $$mk =~ ^[^:]*:(.*)$$ ]];\
 files=$${BASH_REMATCH[1]};\
 files=$$(for x in $$files; do case "$$x" in '\'|$$'\t') ;; *) echo "$$x"; esac; done);\
 files=$$(for x in $$files; do [[ "$$(realpath "$$x")" == "$$(realpath "$(MCCLDIR)")"* ]] && echo "$$x"; done);\
 echo "$(patsubst %.d,%.o,$1) $1: " $$files > $1
endef

all: $(MANIFEST) $(HOST_MANIFEST)

$(OBJDIR)/gensrc: generate.py
	@mkdir -p $@
	(which python3 >/dev/null || \
	  (bar='!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!'; \
	   printf "\n$${bar}\nERROR: Building MCCL requires a Python 3 installation invokable as 'python3'.\n$${bar}\n\n" 1>&2; \
	   exit 1)) \
	&& ./generate.py $@ "$(ONLY_FUNCS)"

$(OBJDIR)/gensrc/symmetric: $(OBJDIR)/gensrc symmetric/generate.py
	@mkdir -p $@
	./symmetric/generate.py $@

# The trailing ";" is necessary to make this an "empty recipe":
# https://www.gnu.org/software/make/manual/html_node/Empty-Recipes.html
$(OBJDIR)/gensrc/rules.mk: $(OBJDIR)/gensrc ;

$(OBJDIR)/gensrc/symmetric/rules.mk: $(OBJDIR)/gensrc/symmetric ;

-include $(OBJDIR)/gensrc/rules.mk
# "gensrc/rules.mk" populates $(LIB_OBJS_GEN)

-include $(OBJDIR)/gensrc/symmetric/rules.mk
# "gensrc/symmetric/rules.mk" populates $(LIB_OBJS_SYM_GEN)

SRCS_HOST_COMMON = common.cu
SRCS_HOST_ONERANK = onerank.cu
LIB_HOST_OBJS = $(patsubst %, $(OBJDIR)/%.host, $(SRCS_HOST_ONERANK))
MCC_LD_FLAGS = -flavor gnu --no-undefined -plugin $(MUSA_HOME)/lib/LLVMgold.so -plugin-opt=mcpu=$(MCCL_DEVICE_ARCH) -plugin-opt=O2 -error-limit=0
$(OBJDIR)/%.host: % $(OBJDIR)/%.d
	$(call COMPILE_HOST,$@,$<)
# onerank.cu contains both the host launcher and the one-rank device kernels.
# It must be compiled into the device glue as well as the host launcher object.
SRCS = common.cu onerank.cu

LIB_OBJS = $(patsubst %, $(OBJDIR)/%.o, $(SRCS)) $(LIB_OBJS_GEN) $(LIB_OBJS_SYM_GEN)

$(OBJDIR)/%.o: % $(OBJDIR)/%.d
	$(call COMPILE,$@,$<)

$(OBJDIR)/genobj/%.o: $(OBJDIR)/gensrc $(OBJDIR)/genobj/%.d
	$(call COMPILE,$@,$(OBJDIR)/gensrc/$*)

$(OBJDIR)/genobj/symmetric/%.o: $(OBJDIR)/gensrc/symmetric $(OBJDIR)/genobj/symmetric/%.d
	$(call COMPILE,$@,$(OBJDIR)/gensrc/symmetric/$*)

$(OBJDIR)/%.d: %
	$(call DEPENDS,$@,$<)

$(OBJDIR)/genobj/%.d: $(OBJDIR)/gensrc/%
	$(call DEPENDS,$@,$<)

$(OBJDIR)/genobj/symmetric/%.d: $(OBJDIR)/gensrc/symmetric/%
	$(call DEPENDS,$@,$<)

$(DEVGLUE_OBJ): $(LIB_OBJS)
	$(MCC_LD) $(MCC_LD_FLAGS) $^ -o $@

ALL_HOST_OBJS = $(LIB_HOST_OBJS) $(LIB_OBJS_SYM_GEN_HOST) $(LIB_OBJS_DEV_GEN_HOST)
$(HOST_MANIFEST): $(ALL_HOST_OBJS)
	@echo $(ALL_HOST_OBJS) > $@

$(MANIFEST): $(LIB_OBJS) $(DEVGLUE_OBJ)
	@echo $(DEVGLUE_OBJ) > $@

-include $(wildcard $(OBJDIR)/*.d)
-include $(wildcard $(OBJDIR)/genobj/*.d)
-include $(wildcard $(OBJDIR)/genobj/symmetric/*.d)

.PHONY: clean
clean:
	rm -rf $(BUILDDIR)/obj/device
