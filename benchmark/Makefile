BENCHES := lpm-trie-bench shm-handler-name-bench stackid-bench trap-uprobe
.PHONY: all $(BENCHES) syscall fuse uprobe embed runtime
all: $(BENCHES) syscall fuse uprobe test embed

include runtime.mk

$(BENCHES): runtime
	$(MAKE) -C $@ build BPFTIME_BUILD_DIR=$(BUILD)

syscall uprobe:
	$(MAKE) -C $@

fuse:
	$(MAKE) -C fuse filebench

test: test.c
	$(CC) $(CFLAGS) -O3 -g $< -pthread -o $@

# The uprobe driver uses this path and its own pair of BPF objects.
embed: runtime uprobe
	$(CC) $(CPPFLAGS) $(CFLAGS) -O2 -Iuprobe/.output test_embed.c $(LDFLAGS) \
		uprobe/.output/libbpf.a $(LDLIBS) -lelf -lz \
		-o $(OUT)/simple-benchmark-with-embed-ebpf-calling

# GPU map support comes from the caller's CUDA-enabled runtime.
.PHONY: gpu-host
gpu-host: $(patsubst gpu/host/%.cpp,$(OUT)/gpu/host/%,$(wildcard gpu/host/*_host_perf.cpp))

$(OUT)/gpu/host/%: gpu/host/%.cpp | runtime
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -O2 -std=c++20 $(CXXFLAGS) $< $(LDFLAGS) $(GPU_LDLIBS) $(LDLIBS) -lcuda -o $@

# Reuse existing runtime and VM archives when available.
runtime: $(UBPF) $(PERSONALITY) vm
ifeq ($(PREBUILT),)
	+BPFTIME_RS_HEADER_OUT=$(OUT)/$(CORE).h \
		cargo build --release --locked --target-dir $(OUT) -p bpftime_runtime
endif

.PHONY: vm
vm:
ifeq ($(VM),$(OUT)/release/libbpftime_vm.a)
	+cargo build --release --locked --target-dir $(OUT) -p bpftime_vm
endif

$(OUT)/personality.o: ../runtime/compat/abort_personality.c
	mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

# A source-only checkout needs the native interpreter as well.
UBPF_SRC := ../third_party/ubpf/vm
$(OUT)/libubpf.a: $(wildcard $(UBPF_SRC)/ubpf_*.c)
	mkdir -p $(OUT)/ubpf
	echo '#define UBPF_HAS_ELF_H' > $(OUT)/ubpf/ubpf_config.h
	cd $(OUT)/ubpf && $(CC) $(CFLAGS) -O2 -I. -I$(abspath $(UBPF_SRC))/inc \
		-c $(abspath $^)
	$(AR) rcs $@ $(OUT)/ubpf/*.o
