CXX = g++

CXXFLAGS = -I../../runtime/include -I../../target/release/include \
           -I../../vm/compat/include \
		   -I../../third_party/spdlog/include \
		   -I../../vm/vm-core/include

.DEFAULT_GOAL := help

out := ../../target/release
LDFLAGS = -L$(out)
LDLIBS = -lbpftimetool -lbpftime_runtime -lpthread -lm -ldl -lrt

# Cargo's native link arguments do not travel with the static archive.
ifneq ($(shell readelf --archive-index $(out)/libbpftimetool.a 2>/dev/null | grep -w bpftime_nv_init),)
BPFTIME_CUDA_ROOT ?= /usr/local/cuda
LLVM_CONFIG ?= llvm-config
LDFLAGS += -Wl,-u,bpftime_nv_init $(addprefix -L$(BPFTIME_CUDA_ROOT)/,lib64 lib lib64/stubs lib/stubs)
LDLIBS += $(addprefix $(out)/cuda/,ptxpass.o compiler.o libfrida-gum.a) \
          $(shell $(LLVM_CONFIG) --ldflags --libs --system-libs) -lcuda -lcudart -lcrypto -lelf -lz
endif

SHM_SRC = main.cpp

SHM_TARGET = shm_example

help:
	@echo "Available targets:"
	@grep -E '^[a-zA-Z_-]+:.*## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf " %-20s %s\n", $$1, $$2}'


shm_example: $(SHM_SRC) $(out)/libbpftimetool.a ## build shared memory example
	$(CXX) -o $(SHM_TARGET) $(SHM_SRC) $(CXXFLAGS) $(LDFLAGS) $(LDLIBS)

.PHONY: clean
clean: ## clean the build
	rm -f $(SHM_TARGET) example_shm.json
