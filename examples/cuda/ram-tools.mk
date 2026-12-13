# Run from the repository root. Optional targets keep NVML and llama.cpp out of cuda-ram.
CUDA ?= /usr/local/cuda
ARCH ?= sm_80
DEPTH ?= 2048
BUILD ?= build/cuda-ram/$(ARCH)/d$(DEPTH)
LLAMA_SRC ?= llama.cpp
LLAMA_BUILD ?= $(LLAMA_SRC)/build
RAM_LIB := $(BUILD)/libmflashkv_ram.a
INC := -Iinclude -I$(CUDA)/include
CUDA_LINK := -L$(CUDA)/lib64 -L$(CUDA)/lib64/stubs -Xlinker -rpath -Xlinker $(CUDA)/lib64 -lcudart
FLAGS := -std=c++17 -O2 -Wall -Wextra
.PHONY: tools validate scale llama backend
tools: validate scale
backend:
	$(MAKE) cuda-ram BUILD="$(BUILD)" CUDA="$(CUDA)" ARCH="$(ARCH)" CXX="$(CXX)"
validate scale llama: backend
validate:
	$(CXX) $(FLAGS) $(INC) examples/cuda/ram_validate.cpp $(RAM_LIB) -Wl,--wrap=cudaHostAlloc $(CUDA_LINK) -lnvidia-ml -pthread -o $(BUILD)/ram_validate
scale:
	$(CUDA)/bin/nvcc -std=c++17 -O2 -arch=$(ARCH) -ccbin $(CXX) $(INC) examples/cuda/ram_scale.cu $(RAM_LIB) $(CUDA_LINK) -o $(BUILD)/ram_scale
llama:
	$(CXX) $(FLAGS) $(INC) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include integrations/llama.cpp/ram_llama.cpp $(RAM_LIB) $(CUDA_LINK) -L$(LLAMA_BUILD)/bin -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin) -lllama -lggml-base -lggml-cpu -pthread -o $(BUILD)/ram_llama
