#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = devcomm_resource_window_lifecycle

COMMON_INC = ../../common/include

INCLUDES := -I$(MCCL_HOME)/include $(INCLUDES) -I$(COMMON_INC)
LIBRARIES := -L$(MCCL_HOME)/lib $(LIBRARIES)

SOURCES = main.cc
OBJECTS = $(SOURCES:.cc=.o)

all: $(TARGET)

$(TARGET): $(OBJECTS)
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(OBJECTS) $(LIBRARIES) $(LDFLAGS) -o $@
else
	$(CXX) $(CXXBINFLAGS) $(OBJECTS) $(LIBRARIES) $(LDFLAGS) -lpthread -o $@
endif
	@echo "Built target $@"

%.o: %.cc
ifeq ($(MPI),1)
	$(MPICXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@
else
	$(CXX) $(CXXBINFLAGS) $(INCLUDES) -c $< -o $@
endif

test: $(TARGET)
	@./run_test.sh

clean:
	rm -f $(OBJECTS) $(TARGET) devcomm_resource_window_lifecycle.log \
	      devcomm_resource_window_lifecycle.console.log

install: $(TARGET)
	@mkdir -p $(PREFIX)/bin
	cp $(TARGET) $(PREFIX)/bin/

.PHONY: all test clean install
