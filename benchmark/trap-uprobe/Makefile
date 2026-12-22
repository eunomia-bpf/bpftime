PROGRAM := trap-uprobe-bench
SOURCE := trap_bench.cpp
LDFLAGS += -Wl,-z,now,--gc-sections
LDLIBS += $(OUT)/release/libbpftime_trap.a
include ../runtime.mk

.PHONY: trap-backend
build: trap-backend
trap-backend:
	+cargo build --release --locked --target-dir $(OUT) -p bpftime_trap --features bpftime_attach_base
