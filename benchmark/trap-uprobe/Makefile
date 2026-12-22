PROGRAM := trap-uprobe-bench
SOURCE := trap_bench.cpp
LDFLAGS += -Wl,-z,now
LDLIBS += $(OUT)/release/libbpftime_trap.a $(OUT)/release/libbpftime_uprobe.a $(OUT)/base.o
include ../runtime.mk

.PHONY: trap-backend
build: trap-backend
trap-backend:
	+cargo build --release --locked --target-dir $(OUT) -p bpftime_uprobe -p bpftime_trap
	+cargo rustc --release --locked --target-dir $(OUT) -p bpftime_attach_base \
		-- -C linker-plugin-lto=no --emit=obj=$(OUT)/base.o
