#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = comm_grow

COMMON_INC = ../../common/include
INCLUDES := -I$(MCCL_HOME)/include $(INCLUDES) -I$(COMMON_INC)
LIBRARIES := -L$(MCCL_HOME)/lib $(LIBRARIES)
LDFLAGS += -lpthread

SOURCES = main.cc
OBJECTS = $(SOURCES:.cc=.o)

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(CXXBINFLAGS) $(OBJECTS) $(LIBRARIES) $(LDFLAGS) -o $@
	@echo "Built target $@"

%.o: %.cc
	$(CXX) $(CXXBINFLAGS) $(INCLUDES) -c $< -o $@

test: $(TARGET)
	@echo "Testing $(TARGET)..."
	./$(TARGET)

clean:
	rm -f $(OBJECTS) $(TARGET)

install: $(TARGET)
	@mkdir -p $(PREFIX)/bin
	cp $(TARGET) $(PREFIX)/bin/

help:
	@echo "MCCL Example: Grow Communicator"
	@echo "==============================="
	@echo ""
	@echo "Creates a base communicator, grows it with mcclCommGrow, and verifies"
	@echo "the grown communicator with an AllReduce."
	@echo ""
	@echo "Targets:"
	@echo "  all     - Build the example (default)"
	@echo "  test    - Build and run test"
	@echo "  clean   - Remove build artifacts"
	@echo "  install - Install to PREFIX/bin (default: /usr/local/bin)"
	@echo "  help    - Show this help"

.PHONY: all test clean install help
