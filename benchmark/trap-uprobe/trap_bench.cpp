// SPDX-License-Identifier: MIT
#include "bpftime_shm.h"
#include <linux/bpf.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" int bpftime_trap_uprobe_register(bpftime_attach_ctx *ctx);

__attribute__((noinline)) static uint64_t target(const char *a, int b, uint64_t c)
{
	asm volatile("nop" : "+r"(c) : : "memory");
	return a[b] + c;
}

static double measure(int count)
{
	auto start = std::chrono::steady_clock::now();
	for (int i = 0; i < count; ++i) {
		auto result = target("hello", i % 4, i);
		asm volatile("" : : "r"(result));
	}
	auto elapsed = std::chrono::steady_clock::now() - start;
	return std::chrono::duration<double, std::nano>(elapsed).count() / count;
}

static void report(const char *name, int count)
{
	std::printf("Benchmarking %s in thread 1\n"
		    "Average time usage %lf ns, iter %d times\n\n",
		    name, measure(count), count);
}

struct probes {
	bpftime_attach_ctx *ctx = nullptr;
	std::vector<int> fds;

	int keep(int fd)
	{
		if (fd >= 0)
			fds.push_back(fd);
		return fd;
	}

	bool attach(uintptr_t offset, bool entry, bool ret)
	{
		const bpf_insn code[] = {
			{ BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0 },
			{ BPF_JMP | BPF_EXIT },
		};
		int prog = keep(bpftime_progs_create(-1,
			reinterpret_cast<const ebpf_inst *>(code), std::size(code),
			"noop", BPF_PROG_TYPE_KPROBE));
		if (prog < 0)
			return false;
		for (bool returning : { false, true }) {
			if (!(returning ? ret : entry))
				continue;
			int event = keep(bpftime_uprobe_create(-1, getpid(),
				"/proc/self/exe", offset, returning, 0));
			if (event < 0)
				return false;
			bpf_link_create_args args{};
			args.prog_fd = prog;
			args.target_fd = event;
			args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
			if (keep(bpftime_link_create(-1, &args)) < 0)
				return false;
		}
		ctx = bpftime_attach_ctx_create();
		if (!ctx || bpftime_trap_uprobe_register(ctx) < 0)
			return false;
		int failed = 0;
		return !bpftime_attach_ctx_init_from_handlers(ctx, &failed) &&
		       failed == 0;
	}

	~probes()
	{
		bpftime_ctx_destroy(ctx);
		for (auto it = fds.rbegin(); it != fds.rend(); ++it) {
			bpftime_close(*it);
			close(*it);
		}
	}
};

static bool run(int count, int threads)
{
	Dl_info info{};
	if (!dladdr(reinterpret_cast<void *>(target), &info))
		return false;
	auto offset = reinterpret_cast<uintptr_t>(target) -
		      reinterpret_cast<uintptr_t>(info.dli_fbase);
	auto *site = reinterpret_cast<const volatile unsigned char *>(target);
	const auto original = *site;
	report("baseline", count);
	for (int mode : { 1, 2, 3 }) {
		probes active;
		if (*site != original || !active.attach(offset, mode & 1, mode & 2) ||
		    *site == original || target("hello", 0, 1) != 'h' + 1)
			return false;
		report(mode == 1 ? "__trap_bench_uprobe" :
		       mode == 2 ? "__trap_bench_uretprobe" :
				   "__trap_bench_uprobe_uretprobe", count);
		if (mode == 3 && threads > 1) {
			std::vector<std::thread> workers;
			for (int i = 1; i <= threads; ++i)
				workers.emplace_back([=] {
					std::printf("Thread %d: Average time usage %lf ns, iter %d times\n",
						    i, measure(count), count);
				});
			for (auto &worker : workers)
				worker.join();
		}
	}
	return *site == original;
}

int main(int argc, char **argv)
{
	int count = argc > 1 ? std::atoi(argv[1]) : 100000;
	int threads = argc > 2 ? std::atoi(argv[2]) : 1;
	char name[64];
	std::snprintf(name, sizeof(name), "bpftime-trap-%d", getpid());
	if (count <= 0 || threads <= 0 || setenv("BPFTIME_GLOBAL_SHM_NAME", name, 1))
		return 1;
	bpftime_initialize_global_shm(SHM_CREATE_ONLY);
	if (!bpftime_global_shm_is_initialized())
		return 1;
	bpftime_config()->jit_enabled = true;
	bool ok = run(count, threads);
	bpftime_destroy_global_shm();
	bpftime_remove_global_shm();
	if (!ok)
		std::fprintf(stderr, "Cannot verify trap attachment or removal\n");
	return ok ? 0 : 1;
}
