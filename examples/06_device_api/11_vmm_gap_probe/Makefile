include ../../../makefiles/common.mk
include ../../../makefiles/examples.mk

TARGET = vmm_gap_probe
INCLUDES := -I../../../src/include -I$(MUSA_HOME)/include
LIBRARIES := -L$(MUSA_HOME)/lib -L$(MUSA_HOME)/lib/stubs
LDFLAGS := -lmusa -lmusart -Wl,-rpath,$(MUSA_HOME)/lib

all: $(TARGET)

$(TARGET): main.cc ../../../src/include/musa_context_compat.h
	$(CXX) $(CXXBINFLAGS) $(INCLUDES) $< $(LIBRARIES) $(LDFLAGS) -o $@

test: $(TARGET)
	@echo "Run MCCL_VMM_GAP_PROBE=1 ./$(TARGET) on a MUSA host."

clean:
	rm -f $(TARGET)

.PHONY: all test clean
