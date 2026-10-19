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
OBJDIR := $(BUILDDIR)/obj/device

MANIFEST := $(OBJDIR)/manifest
INCFLAGS  = -I. -I.. -I$(BUILDDIR)/include -I$(BUILDDIR)/include/mccl_device/gin/gdaki -I../include -I../include/plugin
DEVGLUE_BUNDLE := $(OBJDIR)/device_glue.musafb
MCC_LD := /usr/local/musa/bin/lld
MCC_BASE_FLAGS = -mtgpu -c -fgpu-rdc -fPIC -pthread -fvisibility=hidden -std=c++17 --cuda-gpu-arch=mp_31
MCC_DEVICE_FLAGS = $(MCC_BASE_FLAGS) --cuda-device-only
MCC_HOST_FLAGS = $(MCC_BASE_FLAGS) --cuda-host-only -g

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
 $(MCC)  $(INCFLAGS) $(MCC_DEVICE_FLAGS) $3 -c $2 -o $1;\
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

all: $(MANIFEST)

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

MCC_BUNDLER = $(MUSA_HOME)/bin/clang-offload-bundler
MCC_BUNDLER_FLAGS = -type=o -bundle-align=4096 -targets=host-x86_64-unknown-linux,musa-mtgpu-mt-musa--mp_31 -inputs=/dev/null,$(DEVGLUE_OBJ) -outputs=$(DEVGLUE_BUNDLE)
SRCS_HOST_COMMON = common.cu
SRCS_HOST_ONERANK = onerank.cu
LIB_HOST_OBJS = $(patsubst %, $(OBJDIR)/%.host, $(SRCS_HOST_ONERANK))
INSERT_HOST_OBJS = $(patsubst %, $(OBJDIR)/%.host_insert, $(SRCS_HOST_COMMON))
FAT_BIN_FLAGS = $(INCFLAGS) -mtgpu -c -fgpu-rdc --cuda-host-only -fPIC -g -pthread -std=c++17 -Xclang -fcuda-include-gpubinary
COMPILE_INSERT_FATBIN = $(MCC) $(SRCS_HOST_COMMON) $(FAT_BIN_FLAGS) -Xclang $(DEVGLUE_OBJ) -o $(INSERT_HOST_OBJS)
MCC_LD_FLAGS = -flavor gnu --no-undefined -plugin /usr/local/musa//lib/LLVMgold.so -plugin-opt=mcpu=mp_31 -plugin-opt=O2 -error-limit=0
$(OBJDIR)/%.host: % $(OBJDIR)/%.d
	$(call COMPILE_HOST,$@,$<)
SRCS = common.cu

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
	$(MCC_BUNDLER) $(MCC_BUNDLER_FLAGS)
	$(COMPILE_INSERT_FATBIN)

ALL_OBJS = $(INSERT_HOST_OBJS) $(LIB_HOST_OBJS) $(LIB_OBJS_SYM_GEN_HOST) $(LIB_OBJS_DEV_GEN_HOST)
$(MANIFEST): $(LIB_OBJS) $(DEVGLUE_OBJ) $(LIB_HOST_OBJS) $(LIB_OBJS_SYM_GEN_HOST) $(LIB_OBJS_DEV_GEN_HOST)
	@echo $(ALL_OBJS) > $@

-include $(wildcard $(OBJDIR)/*.d)
-include $(wildcard $(OBJDIR)/genobj/*.d)
-include $(wildcard $(OBJDIR)/genobj/symmetric/*.d)

.PHONY: clean
clean:
	rm -rf $(OBJDIR)