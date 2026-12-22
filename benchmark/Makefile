BENCHES := lpm-trie-bench shm-handler-name-bench stackid-bench trap-uprobe
.PHONY: all $(BENCHES) syscall fuse uprobe embed runtime
all: $(BENCHES) syscall fuse uprobe test embed

include runtime.mk

.PHONY: check
check: embed lpm-trie-bench stackid-bench trap-uprobe
	./test
	$(OUT)/simple-benchmark-with-embed-ebpf-calling uprobe/.output/uprobe.bpf.o uprobe/.output/uprobe.bpf.o
	$(OUT)/lpm-trie-bench/lpm-trie-bench
	$(OUT)/stackid-bench/stackid-bench
	$(OUT)/trap-uprobe/trap-uprobe-bench

$(BENCHES): runtime
	$(MAKE) -C $@ build BPFTIME_BUILD_DIR=$(BUILD)

syscall uprobe:
	$(MAKE) -C $@

fuse:
	$(MAKE) -C fuse filebench

test: test.c
	$(CC) $(CFLAGS) -O3 -g $< -pthread -o $@

# The uprobe driver uses this path and its own pair of BPF objects.
embed: runtime uprobe test
	$(CC) $(CPPFLAGS) $(CFLAGS) -O2 -Iuprobe/.output test_embed.c $(LDFLAGS) \
		uprobe/.output/libbpf.a $(LDLIBS) -lelf -lz \
		-o $(OUT)/simple-benchmark-with-embed-ebpf-calling

# GPU map support comes from the caller's CUDA-enabled runtime.
.PHONY: gpu-host
gpu-host: $(patsubst gpu/host/%.cpp,$(OUT)/gpu/host/%,$(wildcard gpu/host/*_host_perf.cpp))

$(OUT)/gpu/host/%: gpu/host/%.cpp | runtime
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -O2 -std=c++20 $(CXXFLAGS) $< $(LDFLAGS) $(GPU_LDLIBS) $(LDLIBS) -lcuda -o $@

runtime:
	mkdir -p $(OUT)
	+cargo build --release --locked --offline --target-dir $(TARGET) -p bpftime_runtime --features std
