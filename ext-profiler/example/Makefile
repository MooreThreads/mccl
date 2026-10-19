#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#

.DEFAULT_GOAL: build
include ../../makefiles/common.mk
BUILDDIR ?= .
MCCLDIR  := $(BUILDDIR)

SRC_FILES := $(wildcard *.cc)
DST_DIR   := $(BUILDDIR)
OBJ_FILES := $(SRC_FILES:%.cc=${DST_DIR}/%.o)
DEP_FILES := $(OBJ_FILES:%.o=%.dep)

build: ${DST_DIR}/libmccl-profiler-example.so

${DST_DIR}/libmccl-profiler-example.so: ${SRC_FILES}
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p ${DST_DIR}
	$(CXX) -Imccl -I${MUSA_INC} -fPIC -shared -o $@ $^

clean:
	rm -f ${DST_DIR}/libmccl-profiler-example.so
