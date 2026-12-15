NVCC ?= nvcc
ARCH ?= sm_80
ROOT := ../../..
.PHONY: all
all: libmf_h3.so
libmf_h3.so: store.cu $(ROOT)/src/cuda/ram.cu $(ROOT)/src/ram/ram_store.inc $(ROOT)/include/mflashkv/ram.hpp
	$(NVCC) $(NVCCFLAGS) -std=c++17 -O3 -arch=$(ARCH) -Xcompiler=-fPIC --shared --cudart shared -I$(ROOT)/include -I$(ROOT)/src/cuda $< -o $@
