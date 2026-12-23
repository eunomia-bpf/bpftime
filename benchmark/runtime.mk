ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
BPFTIME_BUILD_DIR ?= $(ROOT)/build
BUILD := $(abspath $(BPFTIME_BUILD_DIR))
OUT := $(BUILD)/benchmark
TARGET := $(abspath $(or $(CARGO_TARGET_DIR),$(ROOT)/target))
LIBDIR ?= $(TARGET)/release
CPPFLAGS += -I$(ROOT)/benchmark/uprobe/.output -DBPFTIME='"$(TARGET)/release/bpftime"' -DLIBDIR='"$(LIBDIR)"'
LDLIBS += $(ROOT)/benchmark/uprobe/.output/libbpf.a -lelf -lz -pthread -ldl -lrt -lm

ifdef PROGRAM
.PHONY: all build
all:
	$(MAKE) -C .. $(notdir $(CURDIR)) BPFTIME_BUILD_DIR=$(BUILD)

build:
	mkdir -p $(OUT)/$(notdir $(CURDIR))
	$(CXX) $(CPPFLAGS) -O2 -std=c++20 $(CXXFLAGS) $(SOURCE) $(LDFLAGS) $(LDLIBS) \
		-o $(OUT)/$(notdir $(CURDIR))/$(PROGRAM)
endif
