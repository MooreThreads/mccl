# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
.PHONY: build-CoMMA

all: build-CoMMA

build-CoMMA: clone-CoMMA
	cd CoMMA && cargo build

clone-CoMMA:
	@if [ ! -d CoMMA ] ; then \
		git clone https://github.com/google/CoMMA.git; \
		ln -s $(PWD)/.. CoMMA/third_party/mccl/ext-profiler; \
	fi

clean:
	@if [ -d CoMMA ] ; then \
		cd CoMMA && cargo clean; \
	fi

delete:
	@if [ -d CoMMA ] ; then \
		rm -rf CoMMA; \
	fi
