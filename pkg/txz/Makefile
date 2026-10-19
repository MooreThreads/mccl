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

include ../../makefiles/common.mk
include ../../makefiles/version.mk
BUILDDIR ?= $(abspath ../../build)
BUILD_ARCHS_FILE := $(BUILDDIR)/obj/device/build_archs
MCCL_DEVICE_ARCHS ?= $(strip $(shell cat $(BUILD_ARCHS_FILE) 2>/dev/null))
override MCCL_DEVICE_ARCHS := $(sort $(strip $(MCCL_DEVICE_ARCHS)))
MCCL_PRIMARY_ARCH := $(firstword $(MCCL_DEVICE_ARCHS))
TXZPREPDIR  := $(BUILDDIR)/txz
PKGROOT := $(BUILDDIR)/pkg/txz
PKGDIR  := $(PKGROOT)

TXZGEN_IN  := $(wildcard *.in)
TXZGEN     := $(TXZGEN_IN:.in=)
TXZTARGETS := $(patsubst %, $(TXZPREPDIR)/%, $(TXZGEN))

PKG_ARCH   := $(shell uname -m)
MCCL_PACKAGE_ARCH ?= $(if $(strip $(MCCL_DEVICE_ARCHS)),$(shell printf '%s' '$(MCCL_DEVICE_ARCHS)' | tr ' ' ';'),$(MARCH))

.PHONY: prep build clean FORCE

prep: $(TXZTARGETS)
	$(MAKE) -C ../.. lic BUILDDIR=$(BUILDDIR)

build: prep
	@test -n "$(strip $(MCCL_DEVICE_ARCHS))" || { \
	  echo "Error: Cannot determine MCCL device architectures."; \
	  echo "       $(BUILD_ARCHS_FILE) is missing or empty."; \
	  echo "       Run setup.sh -l first, or pass MCCL_DEVICE_ARCHS explicitly."; \
	  exit 1; \
	}
	$(MAKE) -C ../.. src.build BUILDDIR=$(BUILDDIR) \
	  MCCL_DEVICE_ARCHS="$(MCCL_DEVICE_ARCHS)" \
	  MCC_GENCODE="--cuda-gpu-arch=$(MCCL_PRIMARY_ARCH)"
	@printf "Building tar.xz package\n"
	(cd $(BUILDDIR); bash txz/create_txz.sh)
	mkdir -p $(PKGDIR)
	PKG_NAME=$$(cd $(BUILDDIR); bash txz/create_txz.sh --print-name); \
	  mv $(BUILDDIR)/../$${PKG_NAME}.txz $(PKGDIR)

clean:
	rm -Rf $(TXZPREPDIR) $(PKGROOT)

$(TXZPREPDIR)/% : %.in
	@printf "Generating %-35s > %s\n" $< $@
	mkdir -p $(TXZPREPDIR)
	sed -e "s/\$${mccl:Major}/$(MCCL_MAJOR)/g" \
	    -e "s/\$${mccl:Minor}/$(MCCL_MINOR)/g" \
	    -e "s/\$${mccl:Patch}/$(MCCL_PATCH)/g" \
	    -e "s/\$${mccl:Suffix}/$(MCCL_SUFFIX)/g" \
	    -e "s/\$${musa:Major}/$(MUSA_MAJOR)/g" \
	    -e "s/\$${musa:Minor}/$(MUSA_MINOR)/g" \
	    -e "s/\$${pkg:Revision}/$(PKG_REVISION)/g" \
	    -e "s/\$${pkg:Arch}/$(PKG_ARCH)/g" \
	    -e "s/\$${pkg:MusaArchs}/$(MCCL_PACKAGE_ARCH)/g" \
	    $< > $@

$(TXZTARGETS): FORCE

FORCE:
