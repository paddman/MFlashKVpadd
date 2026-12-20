.DEFAULT_GOAL := help
.PHONY: help cuda cuda-local cuda-ram hip-ram hip-ram-test hip-ram-llama ascend ascend950 all examples target target-hbm clean

help:
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make cuda-local                Build CUDA with local NVMe support only"
	@echo "make cuda-ram                  Build the System RAM KV backend (A30/SM80+)"
	@echo "make hip-ram                   Build the ROCm RAM backend and smoke test (MI210/gfx90a)"
	@echo "make hip-ram-test GPU=0        Verify mapped RAM on the selected AMD GPU"
	@echo "make hip-ram-llama             Build the ROCm state round trip with LLAMA_SRC=DIR"
	@echo "make target TRANSPORT=local    Build the CUDA SSD target without RDMA dependencies"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make target TRANSPORT=verbs    Build the CUDA SSD target with local and RoCE access"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make target-hbm                Build the CUDA HBM target and owner"

cuda ascend:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

cuda-local:
	$(MAKE) -C src/cuda LOCAL_ONLY=1 $(if $(BUILD),BUILD="$(abspath $(BUILD))")

cuda-ram:
	$(MAKE) -C src/cuda RAM_ONLY=1 $(if $(BUILD),BUILD="$(abspath $(BUILD))")

hip-ram hip-ram-test hip-ram-llama:
	$(MAKE) -f src/hip/Makefile $@

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make cuda', 'make cuda-local', 'make cuda-ram', 'make hip-ram' or 'make ascend'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
clean:
	rm -rf build
