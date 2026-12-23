BENCHES := lpm-trie-bench stackid-bench trap-uprobe
.PHONY: all check native $(BENCHES) syscall fuse uprobe embed gpu-host
all: $(BENCHES) syscall fuse uprobe test embed

include runtime.mk

native: embed $(BENCHES)
	./test
	$(OUT)/simple-benchmark-with-embed-ebpf-calling uprobe/.output/uprobe.bpf.o uprobe/.output/uprobe.bpf.o

check: native
	$(OUT)/lpm-trie-bench/lpm-trie-bench --load
	$(OUT)/stackid-bench/stackid-bench
	$(OUT)/trap-uprobe/trap-uprobe-bench

$(TARGET)/release/bpftime:
	$(MAKE) -C .. release

$(BENCHES): uprobe $(TARGET)/release/bpftime
	$(MAKE) -C $@ build BPFTIME_BUILD_DIR=$(BUILD)

syscall uprobe:
	$(MAKE) -C $@

fuse:
	$(MAKE) -C fuse filebench

test: test.c
	$(CC) $(CFLAGS) -O3 -g $< -pthread -o $@

# The uprobe driver uses this path and its own pair of BPF objects.
embed: uprobe test
	mkdir -p $(OUT)
	+cargo build --release --locked --offline --target-dir $(TARGET) -p bpftime_vm --features std
	$(CC) $(CPPFLAGS) $(CFLAGS) -O2 -I../vm/vm-core/include -I../vm/compat/include test_embed.c $(LDFLAGS) \
		$(TARGET)/release/libbpftime_vm.a $(LDLIBS) \
		-o $(OUT)/simple-benchmark-with-embed-ebpf-calling

gpu-host: $(addprefix $(OUT)/gpu/host/,gpu_array_map_host_perf gpu_per_thread_array_map_host_perf)

$(OUT)/gpu/host/gpu_per_thread_array_map_host_perf: CPPFLAGS += -DPER_THREAD=1
$(OUT)/gpu/host/gpu_array_map_host_perf: CPPFLAGS += -DPER_THREAD=0
$(OUT)/gpu/host/%: gpu/host/gpu_array_map_host_perf.cpp probe.h | uprobe
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -O2 -std=c++20 $(CXXFLAGS) \
		$< $(LDFLAGS) $(LDLIBS) -o $@
