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

MUSA_HOME ?= /usr/local/musa
PREFIX ?= /usr/local
VERBOSE ?= 0
KEEP ?= 0
DEBUG ?= 0
ASAN ?= 0
SAFETY ?= 1
UBSAN ?= 0
TRACE ?= 1
USDT ?= 1
WERROR ?= 0
PROFAPI ?= 0
MTTX ?= 1
RDMA_CORE ?= 0
NET_PROFILER ?= 0
MLX5DV ?= 0
MAX_EXT_NET_PLUGINS ?= 0

MCC = $(MUSA_HOME)/bin/mcc 
CXX = $(MUSA_HOME)/bin/mcc

MUSA_LIB ?= $(MUSA_HOME)/lib
MUSA_INC ?= $(MUSA_HOME)/include
MUSA_VERSION = $(strip $(shell which $(MCC) >/dev/null && $(MCC) --version | grep "mcc version" | sed 's/.*version //' | sed 's/\,.*//'))
#MUSA_VERSION ?= $(shell ls $(MUSA_LIB)/libmusart.so.* | head -1 | rev | cut -d "." -f -2 | rev)
MUSA_MAJOR = $(shell echo $(MUSA_VERSION) | cut -d "." -f 1)
MUSA_MINOR = $(shell echo $(MUSA_VERSION) | cut -d "." -f 2)
#$(info MUSA_VERSION ${MUSA_MAJOR}.${MUSA_MINOR})

# You should define MCC_GENCODE in your environment to the minimal set
# of archs to reduce compile time.
MUSA8_GENCODE = -gencode=arch=compute_60,code=sm_60 \
                -gencode=arch=compute_61,code=sm_61
MUSA9_GENCODE = -gencode=arch=compute_70,code=sm_70
MUSA10_GENCODE = -gencode=arch=compute_75,code=sm_75
MUSA11_GENCODE = -gencode=arch=compute_80,code=sm_80
MUSA12_GENCODE = -gencode=arch=compute_90,code=sm_90
MUSA12_8_GENCODE = -gencode=arch=compute_100,code=sm_100 \
                   -gencode=arch=compute_120,code=sm_120
MUSA13_GENCODE = -gencode=arch=compute_110,code=sm_110

MUSA8_MTX     = -gencode=arch=compute_61,code=compute_61
MUSA9_MTX     = -gencode=arch=compute_70,code=compute_70
MUSA11_MTX    = -gencode=arch=compute_80,code=compute_80
MUSA12_MTX    = -gencode=arch=compute_90,code=compute_90
MUSA13_MTX    = -gencode=arch=compute_120,code=compute_120

ifeq ($(shell test "0$(MUSA_MAJOR)" -ge 13; echo $$?),0)
# Prior to SM75 is deprecated from MUSA13.0 onwards
MCC_GENCODE ?= --cuda-gpu-arch=mp_31
else ifeq ($(shell test "0$(MUSA_MAJOR)" -eq 12 -a "0$(MUSA_MINOR)" -ge 8; echo $$?),0)
# Include Blackwell support if we're using MUSA12.8 or above
MCC_GENCODE ?= --cuda-gpu-arch=mp_31
else ifeq ($(shell test "0$(MUSA_MAJOR)" -eq 11 -a "0$(MUSA_MINOR)" -ge 8 -o "0$(MUSA_MAJOR)" -gt 11; echo $$?),0)
# Include Hopper support if we're using MUSA11.8 or above
MCC_GENCODE ?= --cuda-gpu-arch=mp_31
else ifeq ($(shell test "0$(MUSA_MAJOR)" -ge 11; echo $$?),0)
MCC_GENCODE ?= --cuda-gpu-arch=mp_31
# Include Volta support if we're using MUSA9 or above
else ifeq ($(shell test "0$(MUSA_MAJOR)" -ge 9; echo $$?),0)
MCC_GENCODE ?= --cuda-gpu-arch=mp_31
else
MCC_GENCODE ?= --cuda-gpu-arch=mp_31
endif
MARCH ?= $(shell echo $(MCC_GENCODE) | cut -d "=" -f 2 | cut -d "_" -f 2)
MARCH_TYPE := $(shell echo "$$(($(MARCH) * 10))")
$(info MCC_GENCODE is ${MCC_GENCODE})

# MUSA 13.0 requires c++17
ifeq ($(shell test "0$(MUSA_MAJOR)" -ge 13; echo $$?),0)
  CXXSTD ?= -std=c++17
else
  CXXSTD ?= -std=c++17
endif

CXXBINFLAGS := -fPIC -fvisibility=hidden -Wnull-character -Wno-undefined-inline -Wall -Wno-unused-function -Wno-sign-compare $(CXXSTD) -Wvla
CXXBINFLAGS += -DMUSA_MAJOR=$(MUSA_MAJOR) -DMUSA_MINOR=$(MUSA_MINOR)
MCCL_MUSA_HAS_GRAPH_EDGE_DATA ?= 0
ifeq ($(MCCL_MUSA_HAS_GRAPH_EDGE_DATA),1)
MCCL_MUSART_SO := $(firstword $(wildcard $(MUSA_LIB)/libmusart.so $(MUSA_LIB)/libmusart.so.*))
MCCL_MUSA_GRAPH_EDGE_DATA_SYMBOLS := $(shell \
  if test -n "$(MCCL_MUSART_SO)" && \
     nm -D "$(MCCL_MUSART_SO)" 2>/dev/null | grep -q "musaStreamGetCaptureInfo_v3" && \
     nm -D "$(MCCL_MUSART_SO)" 2>/dev/null | grep -q "musaGraphAddDependencies_v2" && \
     nm -D "$(MCCL_MUSART_SO)" 2>/dev/null | grep -q "musaStreamUpdateCaptureDependencies_v2"; then \
    echo 1; \
  fi)
ifneq ($(MCCL_MUSA_GRAPH_EDGE_DATA_SYMBOLS),1)
$(error MCCL_MUSA_HAS_GRAPH_EDGE_DATA=1 requires libmusart exports musaStreamGetCaptureInfo_v3, musaGraphAddDependencies_v2, and musaStreamUpdateCaptureDependencies_v2)
endif
endif
CXXBINFLAGS += -DMCCL_MUSA_HAS_GRAPH_EDGE_DATA=$(MCCL_MUSA_HAS_GRAPH_EDGE_DATA)
ifeq ($(DEBUG), 0)
CXXBINFLAGS  += -O3
else
CXXBINFLAGS  += -O2 -g -ggdb3
endif
CXXFLAGS   := -DMUSA_MAJOR=$(MUSA_MAJOR) -DMUSA_MINOR=$(MUSA_MINOR) -fPIC -fvisibility=hidden \
              -x musa -Wnull-character -Wno-undefined-inline -Wall -Wno-unused-function -Wno-sign-compare $(CXXSTD) -Wvla -DMARCH_TYPE=$(MARCH_TYPE) -DMARCH=$(MARCH) -mtgpu  \
              -I $(MUSA_INC) -I $(MUSA_INC)/cccl \
              $(CXXFLAGS)
CXXFLAGS   += -DMCCL_MUSA_HAS_GRAPH_EDGE_DATA=$(MCCL_MUSA_HAS_GRAPH_EDGE_DATA)
# Maxrregcount needs to be set accordingly to MCCL_MAX_NTHREADS (otherwise it will cause kernel launch errors)
# 512 : 120, 640 : 96, 768 : 80, 1024 : 60
# We would not have to set this if we used __launch_bounds__, but this only works on kernels, not on functions.
MTMUFLAGS  := -mtgpu -fPIC -pthread $(MCC_GENCODE)  -DMARCH_TYPE=$(MARCH_TYPE) $(CXXSTD)
# Use addprefix so that we can specify more than one path
MTLDFLAGS  := -L${MUSA_LIB} -lmusart -lrt

MTMUFLAGS_SYM :=

#safety_make
ifneq ($(SAFETY),0)
CXXFLAGS    += -fstack-protector-strong -D_FORTIFY_SOURCE=2
CXXBINFLAGS += -fstack-protector-strong -D_FORTIFY_SOURCE=2
LDFLAGS     += -Wl,-z,relro -Wl,-z,now -Wl,-s
MTMUFLAGS   += -fstack-protector-strong -D_FORTIFY_SOURCE=3
MTLDFLAGS   += -Wl,-z,relro -Wl,-z,now -Wl,-s -fPIC -pie
endif

########## GCOV ##########
GCOV ?= 0 # disable by default.
GCOV_FLAGS := $(if $(filter 0,${GCOV} ${DEBUG}),,--coverage) # only gcov=1 and debug =1
CXXFLAGS  += ${GCOV_FLAGS}
MTMUFLAGS += ${GCOV_FLAGS:%=-Xcompiler %}
LDFLAGS   += ${GCOV_FLAGS} -latomic -lmusart
MTLDFLAGS   += ${GCOV_FLAGS:%=-Xcompiler %} -latomic -lmusart
# $(warning GCOV_FLAGS=${GCOV_FLAGS})
########## GCOV ##########

ifeq ($(DEBUG), 0)
MTMUFLAGS += -O3
CXXFLAGS  += -O3 -g
else
MTMUFLAGS += -O2 -G -g
CXXFLAGS  += -O2 -g -ggdb3
endif

# Make sure to run with ASAN_OPTIONS=protect_shadow_gap=0 otherwise MUSA will fail with OOM
ifneq ($(ASAN), 0)
CXXFLAGS += -fsanitize=address
LDFLAGS += -fsanitize=address -static-libasan -latomic -lmusart
MTLDFLAGS += -Xcompiler -fsanitize=address,-static-libasan -latomic -lmusart
endif

ifneq ($(UBSAN), 0)
CXXFLAGS += -fsanitize=undefined
LDFLAGS += -fsanitize=undefined -static-libubsan -latomic -lmusart
MTLDFLAGS += -Xcompiler -fsanitize=undefined,-static-libubsan -latomic -lmusart
endif

ifneq ($(VERBOSE), 0)
MTMUFLAGS += -Xmtxas -v -Xcompiler -Wall,-Wextra,-Wno-unused-parameter
CXXFLAGS  += -Wall -Wextra
else
.SILENT:
endif

ifneq ($(TRACE), 0)
CXXFLAGS  += -DENABLE_TRACE
endif

ifneq ($(USDT), 0)
CXXFLAGS  += -DENABLE_USDT
CXXBINFLAGS += -DENABLE_USDT
endif

ifeq ($(MTTX), 0)
CXXFLAGS  += -DMTTX_DISABLE
endif

ifneq ($(WERROR), 0)
CXXFLAGS  += -Werror
endif

ifneq ($(KEEP), 0)
MTMUFLAGS += -keep
endif

ifneq ($(PROFAPI), 0)
CXXFLAGS += -DPROFAPI
CXXBINFLAGS += -DPROFAPI
endif

ifneq ($(RDMA_CORE), 0)
CXXFLAGS += -DMCCL_BUILD_RDMA_CORE=1 -libverbs
endif

ifneq ($(MLX5DV), 0)
CXXFLAGS += -DMCCL_BUILD_MLX5DV=1 -lmlx5
endif

ifneq ($(NET_PROFILER), 0)
CXXFLAGS += -DMCCL_ENABLE_NET_PROFILING=1
endif

ifneq ($(MAX_EXT_NET_PLUGINS), 0)
CXXFLAGS += -DMCCL_NET_MAX_PLUGINS=$(MAX_EXT_NET_PLUGINS)
endif

CXXFLAGS += -DDOCA_VERBS_USE_NET_WRAPPER
MTMUFLAGS += -DDOCA_VERBS_USE_NET_WRAPPER

CXXFLAGS += -DMCCL_GIN_PROXY_ENABLE=1
