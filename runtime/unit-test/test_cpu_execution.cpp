#include "bpf_map/userspace/per_cpu_array_map.hpp"
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "bpftime_thread_ctx.hpp"
#include "platform_utils.hpp"
#include <algorithm>
#include <atomic>
#include <barrier>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <ebpf_inst.h>
#include <iterator>
#include <sched.h>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace bpftime;

namespace
{
std::atomic<int> active_helpers;
std::atomic<int> maximum_active_helpers;

uint64_t overlap_helper(uint64_t, uint64_t, uint64_t, uint64_t,
			uint64_t) noexcept
{
	int active = active_helpers.fetch_add(1, std::memory_order_acq_rel) + 1;
	int maximum = maximum_active_helpers.load(std::memory_order_relaxed);
	while (active > maximum &&
	       !maximum_active_helpers.compare_exchange_weak(
		       maximum, active, std::memory_order_relaxed)) {
	}
	std::this_thread::sleep_for(std::chrono::milliseconds(5));
	active_helpers.fetch_sub(1, std::memory_order_release);
	return 0;
}
} // namespace

TEST_CASE("BPF executions on one CPU do not block or serialize each other",
	  "[percpu][execution]")
{
	const std::string shm_name =
		"bpftime_cpu_exec_test_" + std::to_string(getpid());
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_ONLY);
	struct cleanup {
		const std::string &name;
		~cleanup()
		{
			bpftime_destroy_global_shm();
			boost::interprocess::shared_memory_object::remove(
				name.c_str());
			unsetenv("BPFTIME_GLOBAL_SHM_NAME");
		}
	} cleanup{ shm_name };

	const ebpf_inst insns[] = {
		{ EBPF_OP_CALL, 0, 0, 0, 500 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
	};
	bpftime_prog prog(insns, std::size(insns), "non_blocking_cpu_exec");
	bpftime_helper_info helper{ 500, "overlap_helper", overlap_helper };
	REQUIRE(prog.bpftime_prog_register_raw_helper(std::move(helper)) == 0);
	REQUIRE(prog.bpftime_prog_load(true) == 0);

#ifdef __linux__
	cpu_set_t allowed;
	CPU_ZERO(&allowed);
	REQUIRE(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
	int cpu = 0;
	while (cpu < CPU_SETSIZE && !CPU_ISSET(cpu, &allowed))
		++cpu;
	REQUIRE(cpu < CPU_SETSIZE);
#endif

	active_helpers = 0;
	maximum_active_helpers = 0;
	std::atomic<int> failures = 0;
	std::barrier start(3);
	auto run = [&] {
#ifdef __linux__
		cpu_set_t affinity;
		CPU_ZERO(&affinity);
		CPU_SET(cpu, &affinity);
		if (sched_setaffinity(0, sizeof(affinity), &affinity) != 0)
			failures.fetch_add(1, std::memory_order_relaxed);
#endif
		start.arrive_and_wait();
		for (int i = 0; i < 4; ++i) {
			uint64_t result = 0;
			uint64_t context = 0;
			if (prog.bpftime_prog_exec(&context, sizeof(context),
						   &result) != 0)
				failures.fetch_add(1,
						   std::memory_order_relaxed);
		}
	};
	std::thread first(run);
	std::thread second(run);
	start.arrive_and_wait();
	first.join();
	second.join();

	REQUIRE(failures == 0);
	REQUIRE(maximum_active_helpers >= 2);
}

#ifdef __linux__
namespace
{
int migrate_target_cpu = -1;

uint64_t cpu_pin_probe_helper(uint64_t, uint64_t, uint64_t, uint64_t,
			      uint64_t) noexcept
{
	int first = my_sched_getcpu();
	if (migrate_target_cpu >= 0) {
		cpu_set_t target;
		CPU_ZERO(&target);
		CPU_SET(migrate_target_cpu, &target);
		(void)sched_setaffinity(0, sizeof(target), &target);
	}
	int second = my_sched_getcpu();
	return (static_cast<uint64_t>(static_cast<uint32_t>(first)) << 32) |
	       static_cast<uint32_t>(second);
}
} // namespace

TEST_CASE("Lazy CPU ID stays pinned within one BPF call and refreshes on next",
	  "[percpu][execution]")
{
	cpu_set_t allowed;
	CPU_ZERO(&allowed);
	REQUIRE(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
	int cpu_a = -1, cpu_b = -1;
	for (int c = 0; c < CPU_SETSIZE; ++c) {
		if (!CPU_ISSET(c, &allowed))
			continue;
		if (cpu_a < 0)
			cpu_a = c;
		else {
			cpu_b = c;
			break;
		}
	}
	if (cpu_b < 0)
		return; // Single-CPU environment cannot test migration.

	struct restore_affinity {
		cpu_set_t orig;
		~restore_affinity()
		{
			(void)sched_setaffinity(0, sizeof(orig), &orig);
		}
	} restore{ allowed };

	cpu_set_t start_set;
	CPU_ZERO(&start_set);
	CPU_SET(cpu_a, &start_set);
	REQUIRE(sched_setaffinity(0, sizeof(start_set), &start_set) == 0);

	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(shm_open_type::SHM_NO_CREATE);
	const ebpf_inst insns[] = {
		{ EBPF_OP_CALL, 0, 0, 0, 501 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
	};
	runtime_config config;
	config.set_vm_name(DEFAULT_VM_NAME);
	bpftime_prog prog(insns, std::size(insns), "lazy_cpu_pin",
			  std::move(config));
	bpftime_helper_info helper{ 501, "cpu_pin_probe_helper",
				    cpu_pin_probe_helper };
	REQUIRE(prog.bpftime_prog_register_raw_helper(std::move(helper)) == 0);
	REQUIRE(prog.bpftime_prog_load(true) == 0);

	migrate_target_cpu = cpu_b;
	uint64_t ret = 0, ctx = 0;
	REQUIRE(prog.bpftime_prog_exec(&ctx, sizeof(ctx), &ret) == 0);
	REQUIRE(static_cast<int>(ret >> 32) == cpu_a);
	REQUIRE(static_cast<int>(ret & 0xffffffffU) == cpu_a);

	// Next invocation starts on cpu_b and must observe cpu_b.
	migrate_target_cpu = -1;
	REQUIRE(prog.bpftime_prog_exec(&ctx, sizeof(ctx), &ret) == 0);
	REQUIRE(static_cast<int>(ret >> 32) == cpu_b);
	REQUIRE(static_cast<int>(ret & 0xffffffffU) == cpu_b);
}
#endif

TEST_CASE("Map-free local programs run without shared memory",
	  "[percpu][execution]")
{
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(shm_open_type::SHM_NO_CREATE);
	REQUIRE(std::string(shm_holder.global_shared_memory.get_runtime_config()
				    .get_vm_name()) ==
		construct_runtime_config_from_env().get_vm_name());
	const ebpf_inst insns[] = {
		{ EBPF_OP_MOV64_IMM, 0, 0, 0, 42 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
	};
	runtime_config config;
	config.set_vm_name(DEFAULT_VM_NAME);
	bpftime_prog prog(insns, std::size(insns), "map_free_local",
			  std::move(config));
	REQUIRE(prog.bpftime_prog_load(true) == 0);
	uint64_t result = 0;
	REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &result) == 0);
	REQUIRE(result == 42);
}

TEST_CASE("Without vCPU slots BPF programs see the real CPU",
	  "[percpu][execution]")
{
	// A destroyed segment leaves no slots behind, like a process that never
	// created one or a segment from an older version.
	const std::string shm_name =
		"bpftime_no_vcpu_test_" + std::to_string(getpid());
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_ONLY);
	REQUIRE(shm_holder.global_shared_memory.has_vcpu_locks());
	bpftime_destroy_global_shm();
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	REQUIRE_FALSE(shm_holder.global_shared_memory.has_vcpu_locks());
	REQUIRE(bpftime_enter_bpf_exec());
	const int cpu = my_sched_getcpu();
	const int real = bpftime_get_current_cpu();
	const int perf = bpftime_get_perf_output_cpu();
	bpftime_leave_bpf_exec();
	CHECK(cpu >= 0);
	CHECK(cpu == real);
	CHECK(perf == cpu);
}

TEST_CASE("PERCPU_ARRAY helper paths reject out-of-range CPU index safely",
	  "[percpu][execution]")
{
	const std::string shm_name =
		"bpftime_percpu_bounds_" + std::to_string(getpid());
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	struct cleanup_shm {
		const std::string &name;
		~cleanup_shm()
		{
			boost::interprocess::shared_memory_object::remove(
				name.c_str());
		}
	} cleanup_shm{ shm_name };
	boost::interprocess::managed_shared_memory mem(
		boost::interprocess::create_only, shm_name.c_str(), 1 << 20);
	per_cpu_array_map_impl map(mem, sizeof(uint64_t), 4, 0);
	uint32_t key = 0;
	uint64_t val = 99;
	int err = 0;
	errno = EDOM;
	REQUIRE(map.elem_lookup(&key, &err) == nullptr);
	REQUIRE(err == -EINVAL);
	REQUIRE(map.elem_update(&key, &val, 0) == -EINVAL);
	REQUIRE(errno == EDOM);
}

namespace
{
per_cpu_array_map_impl *g_scratch_map = nullptr;
std::atomic<uint64_t> g_scratch_corruptions{ 0 };
std::atomic<uint64_t> g_scratch_completed{ 0 };

uint64_t percpu_scratch_helper(uint64_t token, uint64_t, uint64_t, uint64_t,
			       uint64_t) noexcept
{
	uint32_t key = 0;
	auto *words =
		static_cast<uint64_t *>(g_scratch_map->elem_lookup(&key));
	if (!words)
		return 0;
	for (int w = 0; w < 64; ++w)
		words[w] = token ^ static_cast<uint64_t>(w);
	std::this_thread::sleep_for(std::chrono::microseconds(200));
	for (int w = 0; w < 64; ++w) {
		if (words[w] != (token ^ static_cast<uint64_t>(w))) {
			g_scratch_corruptions.fetch_add(
				1, std::memory_order_relaxed);
			break;
		}
	}
	g_scratch_completed.fetch_add(1, std::memory_order_relaxed);
	return 0;
}
} // namespace

TEST_CASE("Preempted threads on one physical CPU get distinct slots without scratch corruption",
	  "[percpu][execution]")
{
	const int ncpu = std::max<int>(1, sysconf(_SC_NPROCESSORS_ONLN));
	const int workers = std::min<int>(4, ncpu);
	const std::string shm_name =
		"bpftime_vcpu_scratch_" + std::to_string(getpid());
	const std::string map_shm_name = shm_name + "_map";
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	// All workers share one CPU, so all but one borrow other CPUs' slots.
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	boost::interprocess::shared_memory_object::remove(map_shm_name.c_str());
	bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_ONLY);
	struct cleanup {
		const std::string &name;
		const std::string &map_name;
		~cleanup()
		{
			g_scratch_map = nullptr;
			bpftime_destroy_global_shm();
			boost::interprocess::shared_memory_object::remove(
				map_name.c_str());
			boost::interprocess::shared_memory_object::remove(
				name.c_str());
			unsetenv("BPFTIME_GLOBAL_SHM_NAME");
		}
	} cleanup{ shm_name, map_shm_name };

	boost::interprocess::managed_shared_memory map_mem(
		boost::interprocess::create_only, map_shm_name.c_str(),
		2 << 20);
	per_cpu_array_map_impl map(map_mem, 64 * sizeof(uint64_t), 1,
				   bpftime_possible_cpus());
	g_scratch_map = &map;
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
	cpu_set_t allowed;
	CPU_ZERO(&allowed);
	REQUIRE(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
	int pinned_cpu = 0;
	while (pinned_cpu < CPU_SETSIZE && !CPU_ISSET(pinned_cpu, &allowed))
		++pinned_cpu;
	REQUIRE(pinned_cpu < CPU_SETSIZE);
#endif

	std::barrier start(workers + 1);
	std::vector<std::thread> threads;
	for (int t = 0; t < workers; ++t) {
		threads.emplace_back([&, t] {
#ifdef __linux__
			cpu_set_t affinity;
			CPU_ZERO(&affinity);
			CPU_SET(pinned_cpu, &affinity);
			(void)sched_setaffinity(0, sizeof(affinity), &affinity);
#endif
			start.arrive_and_wait();
			for (int iter = 0; iter < 16; ++iter) {
				uint32_t ctx = static_cast<uint32_t>(
					0x10000U + t * 256 + iter);
				uint64_t ret = 0;
				REQUIRE(prog.bpftime_prog_exec(
						&ctx, sizeof(ctx), &ret) == 0);
			}
		});
	}
	start.arrive_and_wait();
	for (auto &th : threads)
		th.join();

	REQUIRE(g_scratch_corruptions.load() == 0);
	REQUIRE(g_scratch_completed.load() ==
		static_cast<uint64_t>(workers * 16));
}

#ifdef __linux__
TEST_CASE("vCPU slot recovers after holder process dies mid-BPF execution",
	  "[percpu][execution]")
{
	const std::string shm_name =
		"bpftime_vcpu_dead_owner_" + std::to_string(getpid());
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	boost::interprocess::shared_memory_object::remove(shm_name.c_str());
	bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_ONLY);
	struct cleanup {
		const std::string &name;
		~cleanup()
		{
			bpftime_destroy_global_shm();
			boost::interprocess::shared_memory_object::remove(
				name.c_str());
			unsetenv("BPFTIME_GLOBAL_SHM_NAME");
		}
	} cleanup{ shm_name };

	auto &shm = shm_holder.global_shared_memory;
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		// Die while holding CPU 0's slot.
		if (shm.try_lease_vcpu(0) != 0)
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
	// CPU 0's slot recovers from the dead holder; while it is held, CPU 0
	// borrows the next slots in order, and with every slot held gets none.
	std::vector<int> leased{ shm.try_lease_vcpu(0) };
	REQUIRE(leased[0] == 0);
	for (int i = 1; i < slots; ++i) {
		leased.push_back(shm.try_lease_vcpu(0));
		REQUIRE(leased.back() == i);
	}
	uint64_t skips_before = get_shm_trylock_skip_count();
	REQUIRE(shm.try_lease_vcpu(0) == -1);
	REQUIRE(get_shm_trylock_skip_count() == skips_before + 1);
	for (int s : leased)
		shm.release_vcpu(s);

	cpu_set_t saved, one;
	REQUIRE(sched_getaffinity(0, sizeof(saved), &saved) == 0);
	const int cpu = sched_getcpu();
	CPU_ZERO(&one);
	CPU_SET(cpu, &one);
	REQUIRE(sched_setaffinity(0, sizeof(one), &one) == 0);
	// On its own slot, the CPU id a program sees is its real CPU, for perf
	// output as well, even before anything leases a slot.
	REQUIRE(bpftime_enter_bpf_exec());
	REQUIRE(bpftime_get_perf_output_cpu() == cpu);
	REQUIRE(my_sched_getcpu() == cpu);
	bpftime_leave_bpf_exec();
	// With its own slot taken it borrows the next one, and every CPU id it
	// sees (per-CPU maps, bpf_get_smp_processor_id, perf output) is that slot.
	REQUIRE(shm.try_lease_vcpu(cpu) == cpu);
	REQUIRE(bpftime_enter_bpf_exec());
	const int vcpu = my_sched_getcpu();
	REQUIRE(vcpu == (slots > 1 ? (cpu + 1) % slots : -1));
	REQUIRE(bpftime_get_perf_output_cpu() == (vcpu >= 0 ? vcpu : cpu));
	REQUIRE(bpftime_get_current_cpu() == cpu);
	bpftime_leave_bpf_exec();
	shm.release_vcpu(cpu);
	REQUIRE(sched_setaffinity(0, sizeof(saved), &saved) == 0);
}
#endif

// Without a bound context slot (pool exhaustion, teardown, hook re-entry),
// async tail-call hit counting returns null instead of dereferencing it.
TEST_CASE("Async tail-call hit counting fails open without a thread slot",
	  "[cpu]")
{
	bool entered = true;
	uint8_t *hits = nullptr;
	std::thread([&] {
		bpftime::thread_ctx_reentry_enter();
		entered = bpftime_enter_bpf_exec();
		hits = bpftime_async_tail_call_hit_slot(0);
		bpftime::thread_ctx_reentry_leave();
	}).join();
	REQUIRE_FALSE(entered);
	REQUIRE(hits == nullptr);
}

// A thread with a live demand-paged .bss slot drives the normal bound path:
// the exec bracket binds once, the hit pointer addresses that exact slot, and
// the next bracket clears the previous run's dirty counters before reuse.
TEST_CASE("Async tail-call hit counting binds a live slot and resets per exec",
	  "[cpu]")
{
	struct bound_result {
		bool first_enter = false;
		bool second_enter = false;
		bool ctx_present = false;
		bool hit_in_slot = false;
		uint8_t hit_value = 0;
		bool dirty_after_hit = false;
		uint8_t hit_after_reenter = 0;
		bool dirty_cleared = false;
	} r;
	std::thread([&] {
		r.first_enter = bpftime_enter_bpf_exec();
		auto *ctx = bpftime::current_thread_ctx_if_present();
		r.ctx_present = ctx != nullptr;
		if (ctx == nullptr)
			return;
		uint8_t *hits = bpftime_async_tail_call_hit_slot(3);
		r.hit_in_slot = hits == &ctx->async_tc_hits[3];
		if (hits != nullptr) {
			*hits = 7;
			r.hit_value = ctx->async_tc_hits[3];
		}
		r.dirty_after_hit =
			(ctx->flags &
			 bpftime_thread_ctx::FLAG_ASYNC_TC_DIRTY) != 0;
		bpftime_leave_bpf_exec();

		// Re-entering with dirty hits zeroes the counter array and
		// clears the flag before the next program runs.
		r.second_enter = bpftime_enter_bpf_exec();
		r.hit_after_reenter = ctx->async_tc_hits[3];
		r.dirty_cleared =
			(ctx->flags &
			 bpftime_thread_ctx::FLAG_ASYNC_TC_DIRTY) == 0;
		bpftime_leave_bpf_exec();
	}).join();
	REQUIRE(r.first_enter);
	REQUIRE(r.second_enter);
	REQUIRE(r.ctx_present);
	REQUIRE(r.hit_in_slot);
	REQUIRE(r.hit_value == 7);
	REQUIRE(r.dirty_after_hit);
	REQUIRE(r.hit_after_reenter == 0);
	REQUIRE(r.dirty_cleared);
}

// The pthread-key destructor memsets a released slot to zero before returning
// it to the freelist. The next thread pops that same LIFO slot and must observe
// none of the previous owner's tail-call or per-thread state.
TEST_CASE("A recycled thread slot is zeroed before the next thread binds it",
	  "[cpu]")
{
	constexpr uint64_t word_a = 0xCAFEBABEDEADBEEFULL;
	constexpr uint64_t tail_ret = 0x123456789ABCDEF0ULL;
	constexpr uint64_t prng = 0x0F0F0F0F0F0F0F0FULL;
	constexpr int64_t saved_tid = 987654;
	constexpr uint32_t depth = 321;
	constexpr uint32_t hint = 0x77;
	int exec_marker = 0;

	bpftime_thread_ctx *first_slot = nullptr;
	bool first_dirtied = false;
	std::thread([&] {
		if (!bpftime_enter_bpf_exec())
			return;
		auto *ctx = bpftime::get_thread_ctx();
		if (ctx == nullptr)
			return;
		set_thread_bpf_cookie(word_a);
		set_thread_tail_call_ret(tail_ret);
		set_thread_exec_ctx(&exec_marker, sizeof(exec_marker));
		if (uint8_t *h = bpftime_async_tail_call_hit_slot(5))
			*h = 0x5A;
		ctx->tail_call_depth = depth;
		ctx->prng_state = prng;
		ctx->cached_tid = saved_tid;
		ctx->async_hint = hint;
		first_dirtied = ctx->bpf_cookie == word_a &&
				ctx->tail_call_ret == tail_ret &&
				ctx->async_tc_hits[5] == 0x5A &&
				ctx->tail_call_depth == depth;
		first_slot = ctx;
		bpftime_leave_bpf_exec();
	}).join();
	REQUIRE(first_dirtied);
	REQUIRE(first_slot != nullptr);

	struct recycled_state {
		bool same_slot;
		bool enter_ok;
		uint8_t flags;
		uint64_t bpf_cookie, tail_call_ret, prng_state;
		uint64_t cached_host_identity;
		int64_t cached_tid;
		uint32_t tail_call_depth, async_hint;
		int32_t bpf_cpu, real_cpu, async_slot;
		const void *exec_ctx_ptr;
		size_t exec_ctx_size;
		const void *perf_override;
		uint8_t hits[16];
	} st{};
	std::thread([&] {
		// get_thread_ctx binds the freed LIFO head without writing any
		// slot field, so these bytes are exactly what the previous
		// owner's destructor left behind.
		auto *ctx = bpftime::get_thread_ctx();
		st.same_slot = ctx == first_slot;
		if (ctx == nullptr)
			return;
		st.flags = ctx->flags;
		st.bpf_cookie = ctx->bpf_cookie;
		st.tail_call_ret = ctx->tail_call_ret;
		st.prng_state = ctx->prng_state;
		st.cached_host_identity = ctx->cached_host_identity;
		st.cached_tid = ctx->cached_tid;
		st.tail_call_depth = ctx->tail_call_depth;
		st.bpf_cpu = ctx->bpf_cpu;
		st.real_cpu = ctx->real_cpu;
		st.async_slot = ctx->async_slot;
		st.async_hint = ctx->async_hint;
		st.exec_ctx_ptr = ctx->exec_ctx_ptr;
		st.exec_ctx_size = ctx->exec_ctx_size;
		st.perf_override = ctx->perf_override;
		for (uint32_t i = 0; i < 16; ++i)
			st.hits[i] = ctx->async_tc_hits[i];
		st.enter_ok = bpftime_enter_bpf_exec();
		bpftime_leave_bpf_exec();
	}).join();

	REQUIRE(st.same_slot);
	REQUIRE(st.enter_ok);
	REQUIRE(st.flags == 0);
	REQUIRE(st.bpf_cookie == 0);
	REQUIRE(st.tail_call_ret == 0);
	REQUIRE(st.prng_state == 0);
	REQUIRE(st.cached_host_identity == 0);
	REQUIRE(st.cached_tid == 0);
	REQUIRE(st.tail_call_depth == 0);
	REQUIRE(st.bpf_cpu == 0);
	REQUIRE(st.real_cpu == 0);
	REQUIRE(st.async_slot == 0);
	REQUIRE(st.async_hint == 0);
	REQUIRE(st.exec_ctx_ptr == nullptr);
	REQUIRE(st.exec_ctx_size == 0);
	REQUIRE(st.perf_override == nullptr);
	for (uint8_t h : st.hits)
		REQUIRE(h == 0);
}
