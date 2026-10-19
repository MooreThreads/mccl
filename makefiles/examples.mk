#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

#
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#

# Make sure NCCL headers are found and libraries are linked

ifneq ($(MCCL_HOME), "")
MTMUFLAGS += -I$(MCCL_HOME)/include/
MTLDFLAGS += -L$(MCCL_HOME)/lib
endif

# Build configuration
INCLUDES = -I$(MCCL_HOME)/include -I$(MUSA_HOME)/include
LIBRARIES = -L$(MCCL_HOME)/lib -L$(MUSA_HOME)/lib
LDFLAGS = -lmusart -lmccl -Wl,-rpath,$(MCCL_HOME)/lib

# Host-only CXXFLAGS for compiling .cc with MPICXX (g++/mpicxx)
HOST_CXXFLAGS := -std=c++17 -fPIC -O3 -Wall -Wno-unused-function -Wno-sign-compare -Wvla \
	-DMUSA_MAJOR=$(MUSA_MAJOR) -DMUSA_MINOR=$(MUSA_MINOR) \
	-I$(MCCL_HOME)/include -I$(MUSA_INC)

# MPI configuration
ifeq ($(MPI), 1)

ifdef MPI_HOME
MPICXX ?= $(MPI_HOME)/bin/mpicxx
MPIRUN ?= $(MPI_HOME)/bin/mpirun
else
MPICXX ?= mpicxx
MPIRUN ?= mpirun
endif

HOST_CXXFLAGS += -DMPI_SUPPORT
CXXFLAGS := $(HOST_CXXFLAGS)
endif
