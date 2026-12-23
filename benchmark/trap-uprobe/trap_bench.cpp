// SPDX-License-Identifier: MIT
#include "../probe.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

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

int main(int argc, char **argv)
{
	const char *iters = argc > 1 ? argv[1] : "100000";
	const char *workers = argc > 2 ? argv[2] : "1";
	int count = std::atoi(iters), threads = std::atoi(workers);
	if (count <= 0 || threads <= 0)
		return 1;
	auto *site = reinterpret_cast<const volatile unsigned char *>(target);
	if (argc < 4) {
		report("baseline", count);
		std::fflush(stdout);
		for (const char *mode : { "1", "2", "3" })
			if (!launch("load", argv[0], iters, workers, mode))
				return 1;
		return 0;
	}
	int mode = std::atoi(argv[3]);
	if (argc == 4) {
		unsigned type;
		auto *file = std::fopen("/sys/bus/event_source/devices/uprobe/type", "r");
		if (!file || std::fscanf(file, "%u", &type) != 1)
			return 1;
		std::fclose(file);
		const bpf_insn code[] = {
			{ BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0 },
			{ BPF_JMP | BPF_EXIT },
		};
		int prog = bpf_prog_load(BPF_PROG_TYPE_KPROBE, "noop", "GPL",
					 code, std::size(code), nullptr);
		auto addr = reinterpret_cast<const void *>(target);
		char original[4];
		std::snprintf(original, sizeof(original), "%u", *site);
		probe entry, ret;
		if ((mode & 1) && !entry.attach(prog, addr, type))
			return 1;
		if ((mode & 2) && !ret.attach(prog, addr, type, true))
			return 1;
		return !launch("start", argv[0], iters, workers, argv[3], original);
	}
	int original = std::atoi(argv[4]);
	if (*site == original || target("hello", 0, 1) != 'h' + 1)
		return 1;
	report(mode == 1 ? "__trap_bench_uprobe" :
	       mode == 2 ? "__trap_bench_uretprobe" :
			   "__trap_bench_uprobe_uretprobe", count);
	if (mode == 3 && threads > 1) {
		std::vector<std::thread> group;
		for (int i = 1; i <= threads; ++i)
			group.emplace_back([=] {
				std::printf("Thread %d: Average time usage %lf ns, iter %d times\n",
					    i, measure(count), count);
			});
		for (auto &worker : group)
			worker.join();
	}
	return !launch("detach") || *site != original;
}
