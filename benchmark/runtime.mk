ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
BPFTIME_BUILD_DIR ?= $(ROOT)/build
BUILD := $(abspath $(BPFTIME_BUILD_DIR))
OUT := $(BUILD)/benchmark
CORE := bpftime_runtime_rs
PREBUILT := $(wildcard $(BUILD)/runtime/rust-target/release/lib$(CORE).a)
UBPF := $(firstword $(wildcard $(BUILD)/vm/compat/ubpf-vm/ubpf/lib/libubpf.a) $(OUT)/libubpf.a)
VM := $(firstword $(wildcard $(BUILD)/vm/vm-core/libbpftime_vm.a) $(OUT)/release/libbpftime_vm.a)
PERSONALITY := $(firstword $(wildcard $(BUILD)/runtime/libbpftime_abort_personality.a) $(OUT)/personality.o)

CPPFLAGS += -I$(ROOT)/runtime/include
ifneq ($(PREBUILT),)
CPPFLAGS += -I$(BUILD)/runtime/generated
LDLIBS += $(PREBUILT)
else
CPPFLAGS += -I$(OUT)
LDLIBS += $(OUT)/release/lib$(CORE).a
endif
LDLIBS += $(VM) $(UBPF) $(PERSONALITY) -pthread -ldl -lrt -lm

ifdef PROGRAM
.PHONY: all build
all:
	$(MAKE) -C .. $(notdir $(CURDIR)) BPFTIME_BUILD_DIR=$(BUILD)

build:
	mkdir -p $(OUT)/$(notdir $(CURDIR))
	$(CXX) $(CPPFLAGS) -O2 -std=c++20 $(CXXFLAGS) $(SOURCE) $(LDFLAGS) $(LDLIBS) \
		-o $(OUT)/$(notdir $(CURDIR))/$(PROGRAM)
endif
