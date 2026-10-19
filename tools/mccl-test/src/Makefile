#
# Copyright (c) 2015-2022, MTHREADS CORPORATION. All rights reserved.
#
# See LICENSE.txt for license information
#

include ../makefiles/common.mk

# MUSA_VERSION = $(strip $(shell which $(MCC) >/dev/null && $(MCC) --version | grep release | sed 's/.*release //' | sed 's/\,.*//'))
# MUSA_MAJOR = $(shell echo $(MUSA_VERSION) | cut -d "." -f 1)

# # Better define MCC_GENCODE in your environment to the minimal set
# # of archs to reduce compile time.
# ifeq ($(shell test "0$(MUSA_MAJOR)" -ge 11; echo $$?),0)
# MCC_GENCODE ?= -gencode=arch=compute_60,code=sm_60 \
#                 -gencode=arch=compute_61,code=sm_61 \
#                 -gencode=arch=compute_70,code=sm_70 \
#                 -gencode=arch=compute_80,code=sm_80 \
#                 -gencode=arch=compute_80,code=compute_80
# else
# MCC_GENCODE ?= -gencode=arch=compute_35,code=sm_35 \
#                 -gencode=arch=compute_50,code=sm_50 \
#                 -gencode=arch=compute_60,code=sm_60 \
#                 -gencode=arch=compute_61,code=sm_61 \
#                 -gencode=arch=compute_70,code=sm_70 \
#                 -gencode=arch=compute_70,code=compute_70
# endif


SAFETY ?= 1

MTCUFLAGS  := $(GENCODE) -DMARCH_TYPE=$(MARCH_TYPE) -std=c++11
MTHOSTFLAGS := -DMARCH_TYPE=$(MARCH_TYPE) -std=c++11
MTLDFLAGS  := -L${MUSA_LIB} -l${MUSARTLIB} -lrt
MTCUFLAGS  += -DMARCH_TYPE=$(MARCH_TYPE)

# SAFETY
ifneq ($(SAFETY),0)
MTCUFLAGS += -fstack-protector-strong -D_FORTIFY_SOURCE=3 -fPIE 
MTLDFLAGS += -Wl,-z,relro -Wl,-z,now -Wl,-s -pie
endif

ifeq ($(DEBUG), 0)
MTCUFLAGS += -O3 -g
else
MTCUFLAGS += -O0 -G -g
endif

ifneq ($(VERBOSE), 0)
MTCUFLAGS += -Wall,-Wextra,-Wno-unused-parameter
else
.SILENT:
endif

.PHONY: build clean

BUILDDIR ?= ../build
ifneq ($(MCCL_HOME), "")
MTCUFLAGS += -I$(MCCL_HOME)/include/
MTLDFLAGS += -L$(MCCL_HOME)/lib
endif

ifeq ($(MPI), 1)
MTCUFLAGS += -DMPI_SUPPORT -I$(MPI_HOME)/include
MTLDFLAGS += -L$(MPI_HOME)/lib -L$(MPI_HOME)/lib64 -lmpi
endif
ifeq ($(MPI_IBM),1)
MTCUFLAGS += -DMPI_SUPPORT
MTLDFLAGS += -lmpi_ibm
endif

MUSA_GRAPH ?= 1
ifeq ($(MUSA_GRAPH),1)
MTCUFLAGS += -DENABLE_MUSA_GRAPH
endif

MTLDFLAGS += $(LIBRARIES:%=-l%)

DST_DIR := $(BUILDDIR)
SRC_FILES := $(wildcard *.cu)
OBJ_FILES := $(SRC_FILES:%.cu=${DST_DIR}/%.o)
BIN_FILES_LIST := all_reduce all_gather broadcast reduce_scatter reduce alltoall alltoallv scatter gather sendrecv
BIN_FILES := $(BIN_FILES_LIST:%=${DST_DIR}/%_perf)

build: ${BIN_FILES}

clean:
	rm -rf ${DST_DIR}

TEST_VERIFIABLE_BUILDDIR := $(BUILDDIR)/verifiable


TEST_VERIFIABLE_HDRS = verifiable.h
TEST_VERIFIABLE_OBJS = $(TEST_VERIFIABLE_BUILDDIR)/verifiable.o

#delete the intermediate files
.INTERMEDIATE: $(OBJ_FILES) ${DST_DIR}/timer.o ${DST_DIR}/json_output.o $(TEST_VERIFIABLE_OBJS)

$(TEST_VERIFIABLE_BUILDDIR)/verifiable.o: verifiable.cu $(TEST_VERIFY_REDUCE_HDRS)
	@printf "Compiling %s\n" $@
	@mkdir -p $(TEST_VERIFIABLE_BUILDDIR)
	$(MCC) $(MCC_GPUFLAG) -o $@ $(MTCUFLAGS) $(MCC_GENCODE) -c verifiable.cu


${DST_DIR}/%.o: %.cu common.h $(TEST_VERIFIABLE_HDRS)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p ${DST_DIR}
	$(MCC) $(MCC_GPUFLAG) -o $@ $(MTCUFLAGS) $(MCC_GENCODE) -c $<

${DST_DIR}/timer.o: timer.cc timer.h
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p ${DST_DIR}
	$(MCC) $(MTHOSTFLAGS) -o $@ -c timer.cc

${DST_DIR}/json_output.o: json_output.cu json_output.h
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p ${DST_DIR}
	$(MCC) $(MCC_GPUFLAG) -o $@ $(MTCUFLAGS) $(MCC_GENCODE) -c json_output.cu

${DST_DIR}/%_perf:${DST_DIR}/%.o ${DST_DIR}/common.o ${DST_DIR}/timer.o ${DST_DIR}/json_output.o $(TEST_VERIFIABLE_OBJS)
	@printf "Linking  %-35s > %s\n" $< $@
	@mkdir -p ${DST_DIR}
	$(MCC) $(MCC_GPUFLAG) -o $@ $(MTCUFLAGS) $(MCC_GENCODE) $^ ${MTLDFLAGS}
