GENCODE ?= --cuda-gpu-arch=mp_31
MARCH ?= $(shell echo $(GENCODE) | cut -d "=" -f 2 | cut -d "_" -f 2)
MARCH_TYPE := $(shell echo "$$(($(MARCH) * 10))")

ifeq ("$(TARGET_GPU)", "mt-musa")
	MUSA_HOME ?= /usr/local/musa
	MCC = $(MUSA_HOME)/bin/mcc
	MUSARTLIB ?= musart
	MCC_GENCODE ?= -gencode=arch=compute_60,code=sm_60 \
                	-gencode=arch=compute_61,code=sm_61 \
                	-gencode=arch=compute_70,code=sm_70 \
                	-gencode=arch=compute_80,code=sm_80 \
                	-gencode=arch=compute_80,code=compute_80

	LIBRARIES += mccl
	MCC_GPUFLAG :=  
	MCCL_LIB_PATH ?= 
else 
	MUSA_HOME ?= /usr/local/musa
	MCC = $(MUSA_HOME)/bin/mcc
	MUSARTLIB ?= musart
	LIBRARIES += mccl pthread
	MCC_GPUFLAG := -mtgpu
	MCCL_LIB_PATH ?= 
endif
		
PREFIX ?= /usr/local
VERBOSE ?= 0
DEBUG ?= 0

MUSA_LIB ?= $(MUSA_HOME)/lib64
MUSA_INC ?= $(MUSA_HOME)/include



