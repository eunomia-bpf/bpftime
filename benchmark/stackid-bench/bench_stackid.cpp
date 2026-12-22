// SPDX-License-Identifier: MIT
#include "bpftime_shm.h"
#include "../event.h"
#include <linux/bpf.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <execinfo.h>
#include <iterator>
#include <thread>

static int walk(void *, uint64_t *frames, size_t capacity)
{
	return backtrace(reinterpret_cast<void **>(frames), capacity);
}

static constexpr uint32_t entries = 4096;

static bool measure(const char *name, const bench_event &src, int count,
		    bool stack_id)
{
	const auto start = std::chrono::steady_clock::now();
	uint64_t result = 0;
	for (int i = 0; i < count; ++i) {
		if (src.run(src.data, nullptr, 0, &result) ||
		    (stack_id ? result >= entries : result == 0 || result > 256))
			return false;
	}
	const auto elapsed = std::chrono::steady_clock::now() - start;
	std::printf("RESULT %s %.2f ns/op %s=%llu\n", name,
		    std::chrono::duration<double, std::nano>(elapsed).count() / count,
		    stack_id ? "stack_id" : "frames",
		    (unsigned long long)(stack_id ? result : result / sizeof(uint64_t)));
	return true;
}

static bool run(int map, int count)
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
	bench_event id{ nullptr, nullptr, -1, -1, -1 }, stack = id;
	auto *ctx = bpftime_attach_ctx_create();
	if (!ctx)
		return false;
	int failed = 0;
	bool ok = bench_load(ctx, &id, 2001, "stack_id",
			     reinterpret_cast<const ebpf_inst *>(id_code),
			     std::size(id_code), walk) &&
		  bench_load(ctx, &stack, 2002, "stack",
			     reinterpret_cast<const ebpf_inst *>(stack_code),
			     std::size(stack_code), walk) &&
		  !bpftime_attach_ctx_init_from_handlers(ctx, &failed) &&
		  !failed && id.run && stack.run;
	uint64_t key = 0, bytes = 0;
	ok = ok && !id.run(id.data, nullptr, 0, &key) &&
	     key < entries && bpftime_map_lookup_elem(map, &key) &&
	     !stack.run(stack.data, nullptr, 0, &bytes) && bytes > 0 && bytes <= 256 &&
	     measure("get_stackid", id, count, true) &&
	     measure("get_stack", stack, count, false);
	if (ok) {
		std::thread threads[4];
		bool passed[4] = {};
		for (int i = 0; i < 4; ++i)
			threads[i] = std::thread([&, i] {
				passed[i] = measure("MT get_stackid", id, count, true) &&
					    measure("MT get_stack", stack, count, false);
			});
		for (auto &t : threads)
			t.join();
		for (bool result : passed)
			ok &= result;
	}
	// Action 3 detaches one link before its event goes out of scope.
	if (id.run && bpftime_ctx_run(ctx, 3, id.link))
		ok = false;
	if (stack.run && bpftime_ctx_run(ctx, 3, stack.link))
		ok = false;
	bpftime_ctx_destroy(ctx);
	bench_close(&stack);
	bench_close(&id);
	return ok;
}

int main(int argc, char **argv)
{
	int count = argc > 1 ? std::atoi(argv[1]) : 50000;
	char name[64];
	std::snprintf(name, sizeof(name), "bpftime-stack-%d", getpid());
	if (count <= 0 || setenv("BPFTIME_GLOBAL_SHM_NAME", name, 1))
		return 1;
	bpftime_initialize_global_shm(SHM_CREATE_ONLY);
	if (!bpftime_global_shm_is_initialized())
		return 1;
	bpftime_config()->enable_kernel_helper_group = true;
	int map = bpftime_maps_create(-1, "stacks",
		{ .type = BPF_MAP_TYPE_STACK_TRACE, .key_size = 4,
		  .value_size = 127 * sizeof(uint64_t), .max_ents = entries });
	bool ok = map >= 0 && run(map, count);
	if (map >= 0) {
		bpftime_close(map);
		close(map);
	}
	bpftime_destroy_global_shm();
	bpftime_remove_global_shm();
	if (!ok)
		std::fprintf(stderr, "Stack helper benchmark failed\n");
	return ok ? 0 : 1;
}
