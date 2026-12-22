PROGRAM := trap-uprobe-bench
SOURCE := trap_bench.cpp
LDFLAGS += -Wl,-z,now,--gc-sections
LDLIBS += $(TARGET)/release/libbpftime_trap.a
include ../runtime.mk

.PHONY: trap-backend
build: trap-backend
trap-backend:
	+cargo build --release --locked --offline --target-dir $(TARGET) -p bpftime_trap --features bpftime_attach_base,bpftime_runtime/std
