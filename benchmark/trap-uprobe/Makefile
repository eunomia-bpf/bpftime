PROGRAM := trap-uprobe-bench
SOURCE := trap_bench.cpp
LIBDIR = $(OUT)/trap-uprobe/release
include ../runtime.mk

.PHONY: trap-backend
build: trap-backend
trap-backend:
	+cargo build --release --locked --offline --target-dir $(OUT)/trap-uprobe \
		--lib --no-default-features --features bpftime_trap,bpftime_syscall_server_rs/default
