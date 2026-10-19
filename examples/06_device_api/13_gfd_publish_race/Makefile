#
# GIN proxy GFD publication race.
#
# `make test` runs the production publication path and then the pre-fix
# publication shape.  The pre-fix shape must be rejected by the checker, so the
# second run passes only if it detects mixed-generation descriptors.
#
# `make stress` exercises the long-running, slot-reuse-heavy cases used to
# validate a fix (1M descriptors through a 256-deep and a 64-deep ring).
#

include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = gfd_publish_race
DEVICE_HEADERS := $(shell find $(MCCL_HOME)/include/mccl_device -type f) $(MCCL_HOME)/include/mccl_device.h
INCLUDES := -I$(MCCL_HOME)/include $(INCLUDES)
LIBRARIES := -L$(MCCL_HOME)/lib $(LIBRARIES) -L$(MUSA_HOME)/lib/stubs -lmusa

all: $(TARGET)

main.o: main.cu Makefile $(DEVICE_HEADERS)
	$(MCC) $(MTLDFLAGS) $(MTMUFLAGS) -O2 $(INCLUDES) -c $< -o $@

$(TARGET): main.o
	$(CXX) $(CXXBINFLAGS) $< $(LIBRARIES) $(LDFLAGS) -lpthread -latomic -o $@

test: $(TARGET)
	./$(TARGET) --iterations 200000 --queue-size 256 --mode postgfd
	./$(TARGET) --iterations 200000 --queue-size 256 --mode raw --expect-corruption

stress: $(TARGET)
	./$(TARGET) --iterations 1000000 --queue-size 256 --mode postgfd
	./$(TARGET) --iterations 1000000 --queue-size 64 --mode postgfd

clean:
	rm -f main.o $(TARGET)

.PHONY: all test stress clean
