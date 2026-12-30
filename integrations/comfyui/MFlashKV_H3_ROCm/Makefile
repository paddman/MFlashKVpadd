ROOT := ../../..
HIPCC ?= hipcc
ARCH ?= gfx90a
libmf_video.so: store.hip $(ROOT)/src/hip/ram.hip $(ROOT)/include/mflashkv/hip_ram.hpp $(ROOT)/src/ram/ram_store.inc
	$(HIPCC) -I$(ROOT)/include -I$(ROOT)/src/hip -std=c++17 -O2 -fPIC --offload-arch=$(ARCH) -shared $< -o $@.tmp
	mv $@.tmp $@
