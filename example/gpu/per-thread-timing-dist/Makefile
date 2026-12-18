# SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
OUTPUT := $(abspath .output)
CLANG ?= clang
THIRD_PARTY := $(abspath ../../../third_party)
LIBBPF_SRC := $(THIRD_PARTY)/libbpf/src
LIBBPF_OBJ := $(OUTPUT)/libbpf.a
BPFTOOL_OUTPUT ?= $(OUTPUT)/bpftool
BPFTOOL ?= $(BPFTOOL_OUTPUT)/bootstrap/bpftool
ARCH ?= $(shell uname -m | sed 's/x86_64/x86/;s/arm.*/arm/;s/aarch64/arm64/;s/ppc64le/powerpc/;s/mips.*/mips/;s/riscv64/riscv/;s/loongarch64/loongarch/')
VMLINUX := $(THIRD_PARTY)/vmlinux/$(ARCH)/vmlinux.h
INCLUDES := -I$(OUTPUT) -I$(THIRD_PARTY)/libbpf/include/uapi -I$(dir $(VMLINUX))
CFLAGS := -g -Wall
CLANG_BPF_SYS_INCLUDES ?= $(shell $(CLANG) -v -E - </dev/null 2>&1 \
	| sed -n '/<...> search starts here:/,/End of search list./{ s| \(/.*\)|-idirafter \1|p }')

.PHONY: all clean
.DELETE_ON_ERROR:
.SECONDARY:

all: timing-dist timed_work_kernel

timed_work_kernel: timed_work_kernel.cu
	@command -v nvcc >/dev/null 2>&1 || { echo "Error: nvcc not found; timed_work_kernel needs the CUDA toolkit" >&2; exit 1; }
	nvcc -cudart shared $< -o $@ -g

$(OUTPUT) $(OUTPUT)/libbpf $(BPFTOOL_OUTPUT):
	mkdir -p $@

$(LIBBPF_OBJ): $(wildcard $(LIBBPF_SRC)/*.[ch] $(LIBBPF_SRC)/Makefile) | $(OUTPUT)/libbpf
	$(MAKE) -C $(LIBBPF_SRC) BUILD_STATIC_ONLY=1 OBJDIR=$(OUTPUT)/libbpf DESTDIR=$(OUTPUT)/ INCLUDEDIR= LIBDIR= UAPIDIR= install

$(BPFTOOL): | $(BPFTOOL_OUTPUT)
	$(MAKE) ARCH= CROSS_COMPILE= OUTPUT=$(BPFTOOL_OUTPUT)/ -C $(THIRD_PARTY)/bpftool/src bootstrap

$(OUTPUT)/%.bpf.o: %.bpf.c $(LIBBPF_OBJ) $(VMLINUX) | $(OUTPUT)
	$(CLANG) -g -O2 -target bpf -D__TARGET_ARCH_$(ARCH) $(INCLUDES) $(CLANG_BPF_SYS_INCLUDES) -c $< -o $@

$(OUTPUT)/%.skel.h: $(OUTPUT)/%.bpf.o | $(OUTPUT) $(BPFTOOL)
	$(BPFTOOL) gen skeleton $< > $@

timing-dist: timing-dist.c $(OUTPUT)/timing-dist.skel.h $(LIBBPF_OBJ)
	$(CC) $(CFLAGS) $(INCLUDES) $< $(LIBBPF_OBJ) $(LDFLAGS) $(EXTRA_LDFLAGS) -lelf -lz -o $@

clean:
	rm -rf $(OUTPUT) timing-dist timed_work_kernel
