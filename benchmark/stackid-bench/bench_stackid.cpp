// SPDX-License-Identifier: MIT
#include "../probe.h"
#include <chrono>
#include <iterator>
#include <thread>

// Leave room for the entry patch. Both functions return invalid results
// if the replacement probe did not run.
__attribute__((noinline, patchable_function_entry(16))) static uint64_t stack_id()
{
	asm volatile("nop");
	return UINT64_MAX;
}

__attribute__((noinline, patchable_function_entry(16))) static uint64_t stack_bytes()
{
	asm volatile("nop");
	return 0;
}

static constexpr uint32_t entries = 4096;

static bool measure(const char *name, uint64_t (*probe)(), int count,
		    bool is_id)
{
	const auto start = std::chrono::steady_clock::now();
	uint64_t result = 0;
	for (int i = 0; i < count; ++i) {
		result = probe();
		if (is_id ? result >= entries : result == 0 || result > 256)
			return false;
	}
	const auto elapsed = std::chrono::steady_clock::now() - start;
	std::printf("RESULT %s %.2f ns/op %s=%llu\n", name,
		    std::chrono::duration<double, std::nano>(elapsed).count() / count,
		    is_id ? "stack_id" : "frames",
		    (unsigned long long)(is_id ? result : result / sizeof(uint64_t)));
	return true;
}

static bool load(int map, const char *path, const char *count)
{
	const bpf_insn id_code[] = {
		{ BPF_LD | BPF_DW | BPF_IMM, 2, BPF_PSEUDO_MAP_FD, 0, map },
		{},
		{ BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0, BPF_F_USER_STACK },
		{ BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_get_stackid },
		{ BPF_JMP | BPF_EXIT },
	};
	const bpf_insn stack_code[] = {
		{ BPF_ALU64 | BPF_MOV | BPF_X, 2, 10 },
		{ BPF_ALU64 | BPF_ADD | BPF_K, 2, 0, 0, -256 },
		{ BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0, 256 },
		{ BPF_ALU64 | BPF_MOV | BPF_K, 4, 0, 0, BPF_F_USER_STACK },
		{ BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_get_stack },
		{ BPF_JMP | BPF_EXIT },
	};
	// bpftime's replacement uprobe returns the BPF result to the caller.
	constexpr unsigned replace = 1009;
	int id = bpf_prog_load(BPF_PROG_TYPE_KPROBE, "stack_id", "GPL",
			       id_code, std::size(id_code), nullptr);
	int stack = bpf_prog_load(BPF_PROG_TYPE_KPROBE, "stack", "GPL",
				  stack_code, std::size(stack_code), nullptr);
	uint32_t key;
	uint64_t frames[127];
	probe ids, bytes;
	return ids.attach(id, reinterpret_cast<const void *>(stack_id),
			  replace) &&
	       bytes.attach(stack, reinterpret_cast<const void *>(stack_bytes),
			    replace) &&
	       launch("start", path, count, "run") &&
	       !bpf_map_get_next_key(map, nullptr, &key) &&
	       !bpf_map_lookup_elem(map, &key, frames);
}

int main(int argc, char **argv)
{
	const char *iters = argc > 1 ? argv[1] : "50000";
	int count = std::atoi(iters);
	if (count <= 0)
		return 1;
	if (argc < 3)
		return !launch("load", argv[0], iters, "load");
	if (!std::strcmp(argv[2], "load")) {
		int map = bpf_map_create(BPF_MAP_TYPE_STACK_TRACE, "stacks", 4,
					 127 * sizeof(uint64_t), entries, nullptr);
		return map < 0 || !load(map, argv[0], iters);
	}
	if (!measure("get_stackid", stack_id, count, true) ||
	    !measure("get_stack", stack_bytes, count, false))
		return 1;
	std::thread threads[4];
	bool passed[4] = {};
	for (int i = 0; i < 4; ++i)
		threads[i] = std::thread([&, i] {
			passed[i] = measure("MT get_stackid", stack_id, count, true) &&
				    measure("MT get_stack", stack_bytes, count, false);
		});
	for (auto &t : threads)
		t.join();
	for (bool result : passed)
		if (!result)
			return 1;
	return 0;
}
