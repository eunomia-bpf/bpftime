ifeq ($(shell uname),Darwin)
CPPFLAGS += -I../../runtime/compat/darwin/include
GC_LDFLAGS := -Wl,-dead_strip
else
GC_LDFLAGS := -Wl,--gc-sections
endif
ROOT := ../..
OUT ?= $(ROOT)/target/release
CPPFLAGS += -I$(ROOT)/runtime/include -I$(OUT)/include -I$(ROOT)/vm/vm-core/include
runtime_library: main.cpp $(OUT)/libbpftime_runtime.a
	$(CXX) -std=c++20 $(CPPFLAGS) $(CXXFLAGS) $(GC_LDFLAGS) $^ -ldl -lpthread -lm -o $@
.PHONY: test clean
test: runtime_library
	python3 test.py ./runtime_library interpreter
	python3 test.py ./runtime_library jit
clean:
	rm -f runtime_library
