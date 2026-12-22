CXX = g++

CXXFLAGS = -I../../runtime/include -I../../target/release/include \
           -I../../vm/compat/include \
		   -I../../third_party/spdlog/include \
		   -I../../vm/vm-core/include

.DEFAULT_GOAL := help

LDFLAGS = -L../../target/release
LDLIBS = -lbpftimetool -lbpftime_runtime -lpthread -lm -ldl -lrt

SHM_SRC = main.cpp

SHM_TARGET = shm_example

help:
	@echo "Available targets:"
	@grep -E '^[a-zA-Z_-]+:.*## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf " %-20s %s\n", $$1, $$2}'


shm_example: $(SHM_SRC) ../../target/release/libbpftimetool.a ## build shared memory example
	$(CXX) -o $(SHM_TARGET) $(SHM_SRC) $(CXXFLAGS) $(LDFLAGS) $(LDLIBS)

.PHONY: clean
clean: ## clean the build
	rm -f $(SHM_TARGET) example_shm.json
