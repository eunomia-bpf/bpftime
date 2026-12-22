ifeq ($(shell uname),Darwin)
CPPFLAGS += -I../../runtime/compat/darwin/include
endif
ROOT := ../..
OUT ?= $(ROOT)/target/release
CPPFLAGS += -I$(ROOT)/runtime/include -I$(OUT)/include -I$(ROOT)/vm/vm-core/include -I$(ROOT)/vm/compat/include \
            -I$(ROOT)/attach/simple_attach_impl/include -I$(ROOT)/attach/base_attach_impl \
            -I$(ROOT)/third_party/spdlog/include
runtime_library: main.cpp $(OUT)/libbpftime_simple.a $(OUT)/libbpftime_runtime.a
	$(CXX) -std=c++20 $(CPPFLAGS) $(CXXFLAGS) $^ -ldl -lpthread -lm -o $@
.PHONY: test clean
test: runtime_library
	python3 test.py ./runtime_library interpreter
	python3 test.py ./runtime_library jit
clean:
	rm -f runtime_library
