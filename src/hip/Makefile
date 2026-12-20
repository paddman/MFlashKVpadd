# Run from the repository root via make hip-ram.
ARCH ?= gfx90a
HIPCC ?= hipcc
BUILD ?= build/hip-ram/$(ARCH)
GPU ?= 0
BLOCKS ?= 1024
LLAMA_SRC ?= llama.cpp
LLAMA_BUILD ?= $(LLAMA_SRC)/build
HIP_FLAGS := -std=c++17 -O2 -Wall -Wextra -fPIC --offload-arch=$(ARCH) -Iinclude
LIBRARY := $(BUILD)/libmflashkv_hip_ram.a
HEADER := include/mflashkv/hip_ram.hpp

.PHONY: hip-ram hip-ram-test hip-ram-llama
hip-ram: $(LIBRARY) $(BUILD)/ram_smoke
hip-ram-test: hip-ram
	$(BUILD)/ram_smoke $(GPU) $(BLOCKS)
hip-ram-llama: $(BUILD)/ram_llama

$(BUILD):
	mkdir -p $@

$(BUILD)/hip_ram.o: src/hip/ram.hip src/ram/ram_store.inc $(HEADER) src/hip/Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIP_FLAGS) $(HIPFLAGS) -x hip -c $< -o $@

$(LIBRARY): $(BUILD)/hip_ram.o
	$(AR) rcs $@ $^

$(BUILD)/ram_smoke: examples/hip/ram_smoke.cpp $(LIBRARY) $(HEADER)
	$(HIPCC) $(CPPFLAGS) $(HIP_FLAGS) $(HIPFLAGS) $< $(LIBRARY) $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD)/ram_llama: integrations/llama.cpp/ram_llama.cpp integrations/llama.cpp/ram_runtime.hpp \
                    $(LIBRARY) $(HEADER) $(LLAMA_SRC)/include/llama.h
	$(HIPCC) $(CPPFLAGS) $(HIP_FLAGS) $(HIPFLAGS) -DMFLASHKV_USE_HIP \
		-I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include $< $(LIBRARY) \
		-L$(LLAMA_BUILD)/bin -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin) \
		$(LDFLAGS) -lllama -lggml-base -lggml-cpu -pthread $(LDLIBS) -o $@
