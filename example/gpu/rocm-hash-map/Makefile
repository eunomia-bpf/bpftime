# SPDX-License-Identifier: MIT
include ../../rocm-ebpf/Makefile

# Rebuild the standalone wrappers when their shared implementation changes.
rocm_ebpf: ../../rocm-ebpf/rocm_ebpf.cpp
$(OUTPUT)/rocm_ebpf.bpf.o: ../../rocm-ebpf/rocm_ebpf.bpf.c
victim: ../../rocm-ebpf/victim.hip
