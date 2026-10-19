# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
MUSA_HOME?=/usr/local/musa
INC:=-I$(MUSA_HOME)/include
PLUGIN_SO:=libmccl-net.so

default: $(PLUGIN_SO)

$(PLUGIN_SO): mccl-fastsocket/*.cc
	$(CC) $(INC) -fPIC -shared -o $@ -Wl,-soname,$(PLUGIN_SO) $^

mccl-fastsocket/*.cc:
	git clone https://github.com/google/nccl-fastsocket.git mccl-fastsocket

install: $(BUILDDIR)/lib/$(PLUGIN_SO)

$(BUILDDIR)/lib/$(PLUGIN_SO): $(PLUGIN_SO)
	@printf "Grabbing %-35s > %s\n" $< $@
	mkdir -p $(BUILDDIR)/lib
	install -m 644 $< $@

clean:
	rm -f $(PLUGIN_SO)
	rm -Rf mccl-fastsocket
