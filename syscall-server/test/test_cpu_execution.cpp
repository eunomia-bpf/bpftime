#include "bpftime_shm.h"
#include "program.hpp"
#include "common_def.hpp"
#include <algorithm>
#include <atomic>
#include <barrier>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <csignal>
#include <ebpf_inst.h>
#include <linux/bpf.h>
#include <iterator>
#include <sched.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace bpftime;

#ifdef __linux__
TEST_CASE("CPU identity remains pinned until execution returns", "[percpu][execution]")
{
	cpu_set_t allowed;
	REQUIRE(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
	struct restore_affinity {
		cpu_set_t saved;
		~restore_affinity() { sched_setaffinity(0, sizeof(saved), &saved); }
	} restore{ allowed };
	const int first = sched_getcpu();
	REQUIRE(first >= 0);
	CPU_CLR(first, &allowed);
	if (!CPU_COUNT(&allowed))
		SKIP("Migration requires two CPUs");
	auto pin = [](int cpu) {
		cpu_set_t one;
		CPU_ZERO(&one);
		CPU_SET(cpu, &one);
		REQUIRE(sched_setaffinity(0, sizeof(one), &one) == 0);
	};
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(shm_open_type::SHM_NO_CREATE);
	pin(first);
	REQUIRE(bpftime_enter_bpf_exec(false));
	CHECK(my_sched_getcpu() == first);
	CHECK(sched_setaffinity(0, sizeof(allowed), &allowed) == 0);
	CHECK(my_sched_getcpu() == first);
	bpftime_leave_bpf_exec();
	const int next = sched_getcpu();
	REQUIRE(next >= 0);
	pin(next);
	REQUIRE(bpftime_enter_bpf_exec(false));
	CHECK(my_sched_getcpu() == next);
	CHECK(bpftime_get_perf_output_cpu() == next);
	bpftime_leave_bpf_exec();
}
#endif

namespace
{

std::atomic<int> active;
std::atomic<bool> overlap;
std::atomic<uint64_t> g_scratch_corruptions{ 0 };
std::atomic<uint64_t> g_scratch_completed{ 0 };

uint64_t percpu_scratch_helper(uint64_t token, uint64_t, uint64_t, uint64_t,
			       uint64_t) noexcept
{
	uint32_t key = 0;
	auto *words =
		static_cast<uint64_t *>(const_cast<void *>(
			bpftime_map_lookup_elem_with_origin(7, &key, false)));
	if (!words)
		return 0;
	if (++active > 1)
		overlap = true;
	for (int w = 0; w < 64; ++w)
		words[w] = token ^ static_cast<uint64_t>(w);
	std::this_thread::sleep_for(std::chrono::milliseconds(5));
	for (int w = 0; w < 64; ++w) {
		if (words[w] != (token ^ static_cast<uint64_t>(w))) {
			g_scratch_corruptions.fetch_add(
				1, std::memory_order_relaxed);
			break;
		}
	}
	--active;
	g_scratch_completed.fetch_add(1, std::memory_order_relaxed);
	return 0;
}
} // namespace

TEST_CASE("Preempted threads on one physical CPU get distinct slots without scratch corruption",
	  "[percpu][execution]")
{
	const int ncpu = std::max<int>(1, sysconf(_SC_NPROCESSORS_ONLN));
	const int workers = std::min<int>(4, ncpu);
	// All workers share one CPU, so all but one borrow other CPUs' slots.
	test_global_shm session("bpftime_vcpu_scratch");
	const bpf_map_attr attr{ .type = BPF_MAP_TYPE_PERCPU_ARRAY, .key_size = 4,
				 .value_size = 512, .max_ents = 1 };
	REQUIRE(bpftime_maps_create(7, "scratch", attr) == 7);
	overlap = false;
	g_scratch_corruptions = 0;
	g_scratch_completed = 0;

	const ebpf_inst insns[] = {
		{ EBPF_OP_LDXW, 1, 1, 0, 0 },
		{ EBPF_OP_CALL, 0, 0, 0, 502 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
	};
	bpftime_prog prog(insns, std::size(insns), "vcpu_scratch_isolation");
	bpftime_helper_info helper{
		502, "percpu_scratch_helper",
		percpu_scratch_helper
	};
	REQUIRE(prog.bpftime_prog_register_raw_helper(std::move(helper)) == 0);
	REQUIRE(prog.bpftime_prog_load(true) == 0);

#ifdef __linux__
	const int pinned_cpu = sched_getcpu();
	REQUIRE(pinned_cpu >= 0);
#endif

	std::atomic<bool> failed = false;
	std::barrier start(workers + 1);
	std::vector<std::thread> threads;
	for (int t = 0; t < workers; ++t) {
		threads.emplace_back([&, t] {
#ifdef __linux__
			cpu_set_t affinity;
			CPU_ZERO(&affinity);
			CPU_SET(pinned_cpu, &affinity);
			if (sched_setaffinity(0, sizeof(affinity), &affinity))
				failed = true;
#endif
			start.arrive_and_wait();
			for (int iter = 0; iter < 16; ++iter) {
				uint32_t ctx = static_cast<uint32_t>(
					0x10000U + t * 256 + iter);
				uint64_t ret = 0;
				if (prog.bpftime_prog_exec(&ctx, sizeof(ctx), &ret))
					failed = true;
			}
		});
	}
	start.arrive_and_wait();
	for (auto &th : threads)
		th.join();

	REQUIRE_FALSE(failed.load());
	if (workers > 1)
		REQUIRE(overlap.load());
	REQUIRE(g_scratch_corruptions.load() == 0);
	REQUIRE(g_scratch_completed.load() ==
		static_cast<uint64_t>(workers * 16));
}

#ifdef __linux__
TEST_CASE("vCPU slot recovers after holder process dies mid-BPF execution",
	  "[percpu][execution]")
{
	test_global_shm session("bpftime_vcpu_dead_owner");

	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		// Die while holding CPU 0's slot.
		if (bpftime_try_lease_vcpu(0) != 0)
			_exit(2);
		raise(SIGKILL);
		_exit(0);
	}
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFSIGNALED(status));
	// The holder must die from the intended SIGKILL, not another signal.
	REQUIRE(WTERMSIG(status) == SIGKILL);

	const int slots = bpftime_possible_cpus();
	REQUIRE(bpftime_try_lease_vcpu(0) == 0);
	bpftime_release_vcpu(0);

	cpu_set_t saved, one;
	REQUIRE(sched_getaffinity(0, sizeof(saved), &saved) == 0);
	const int cpu = sched_getcpu();
	CPU_ZERO(&one);
	CPU_SET(cpu, &one);
	REQUIRE(sched_setaffinity(0, sizeof(one), &one) == 0);
	// On its own slot, the CPU id a program sees is its real CPU, for perf
	// output as well, even before anything leases a slot.
	REQUIRE(bpftime_enter_bpf_exec(false));
	REQUIRE(bpftime_get_perf_output_cpu() == cpu);
	REQUIRE(my_sched_getcpu() == cpu);
	bpftime_leave_bpf_exec();
	// With its own slot taken it borrows the next one, and every CPU id it
	// sees (per-CPU maps, bpf_get_smp_processor_id, perf output) is that slot.
	REQUIRE(bpftime_try_lease_vcpu(cpu) == cpu);
	REQUIRE(bpftime_enter_bpf_exec(false));
	const int vcpu = my_sched_getcpu();
	REQUIRE(vcpu == (slots > 1 ? (cpu + 1) % slots : -1));
	REQUIRE(bpftime_get_perf_output_cpu() == (vcpu >= 0 ? vcpu : cpu));
	REQUIRE(bpftime_get_current_cpu() == cpu);
	bpftime_leave_bpf_exec();
	bpftime_release_vcpu(cpu);
	REQUIRE(sched_setaffinity(0, sizeof(saved), &saved) == 0);
}
#endif
