#include "catch2/catch_test_macros.hpp"

#include "handler/perf_event_handler.hpp"
#include "bpftime_shm.hpp"
#include "bpf_attach_ctx.hpp"
#include "common_def.hpp"
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include "perf_event_sampler.hpp"
#include <csignal>
#include <sys/wait.h>
#endif
#include <atomic>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#if __linux__
#include <linux/bpf.h>
#include <sched.h>

extern "C" uint64_t bpf_perf_event_output(uint64_t, uint64_t, uint64_t,
					  uint64_t, uint64_t);

TEST_CASE("Perf output never changes the calling thread's CPU affinity",
	  "[perf_event][affinity]")
{
	cpu_set_t before;
	REQUIRE(sched_getaffinity(0, sizeof(before), &before) == 0);
	if (CPU_COUNT(&before) < 2)
		SKIP("The out-of-range section requires at least two allowed CPUs");

	const char *old_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	struct cleanup {
		cpu_set_t affinity;
		bool had_name;
		std::string old_name;
		int map_fd = -1;
		int perf_fd = -1;
		~cleanup()
		{
			sched_setaffinity(0, sizeof(affinity), &affinity);
			for (int fd : { map_fd, perf_fd }) {
				if (fd >= 0) {
					bpftime_close(fd);
					close(fd);
				}
			}
			bpftime_destroy_global_shm();
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
			if (had_name)
				setenv("BPFTIME_GLOBAL_SHM_NAME",
				       old_name.c_str(), 1);
			else
				unsetenv("BPFTIME_GLOBAL_SHM_NAME");
		}
	} cleanup{ before, old_name != nullptr, old_name ? old_name : "" };
	const std::string name =
		"PerfOutputAffinityTestShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1) == 0);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);

	int &map_fd = cleanup.map_fd;
	uint64_t expected_ret = static_cast<uint64_t>(-1);
	int expected_errno = ENOENT;
	SECTION("Unknown map")
	{
	}
	SECTION("CPU index outside the perf array")
	{
		// A one-entry map has no slot for any CPU other than CPU 0.
		CPU_CLR(0, &before);
		if (CPU_COUNT(&before) < 2)
			SKIP("This case requires two allowed nonzero CPUs");
		REQUIRE(sched_setaffinity(0, sizeof(before), &before) == 0);
		map_fd = bpftime_maps_create(
			-1, "short_perf_array",
			{ .type = BPF_MAP_TYPE_PERF_EVENT_ARRAY,
			  .key_size = 4,
			  .value_size = 4,
			  .max_ents = 1 });
		REQUIRE(map_fd >= 0);
		expected_errno = EINVAL;
	}
	SECTION("Successful output")
	{
		map_fd = bpftime_maps_create(
			-1, "perf_array",
			{ .type = BPF_MAP_TYPE_PERF_EVENT_ARRAY,
			  .key_size = 4,
			  .value_size = 4,
			  .max_ents = CPU_SETSIZE });
		REQUIRE(map_fd >= 0);
		int &perf_fd = cleanup.perf_fd;
		perf_fd = bpftime_add_software_perf_event(0, 0, 0);
		REQUIRE(perf_fd >= 0);
		REQUIRE(bpftime_get_software_perf_event_raw_buffer(
				perf_fd, 2 * getpagesize()) != nullptr);
		for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
			if (CPU_ISSET(cpu, &before))
				REQUIRE(bpftime_map_update_elem(map_fd, &cpu,
								&perf_fd,
								0) == 0);
		}
		expected_ret = 0;
		expected_errno = 0;
	}

	uint32_t payload = 42;
	errno = 0;
	const auto ret =
		bpf_perf_event_output(0, map_fd, 0,
				      reinterpret_cast<uint64_t>(&payload),
				      sizeof(payload));
	const int output_errno = errno;
	cpu_set_t after;
	REQUIRE(sched_getaffinity(0, sizeof(after), &after) == 0);
	CHECK(ret == expected_ret);
	if (expected_ret == static_cast<uint64_t>(-1))
		CHECK(output_errno == expected_errno);
	// The helper must not touch scheduler state at all: the mask set by the
	// test itself stays identical on every success and error path.
	CHECK(CPU_EQUAL(&before, &after));
}
#endif

namespace
{
struct event_payload {
	int producer;
	int sequence;
};

constexpr size_t aligned_perf_record_size(size_t payload_size)
{
	constexpr size_t alignment = sizeof(uint64_t);
	return (sizeof(bpftime::perf_sample_raw) + payload_size + alignment -
		1) &
	       ~(alignment - 1);
}

void copy_from_perf_ring(uint8_t *base, size_t ring_size, uint64_t offset,
			 void *dst, size_t size)
{
	uint8_t *copy_start_1 = base + (offset & (ring_size - 1));
	if (size + copy_start_1 <= base + ring_size) {
		memcpy(dst, copy_start_1, size);
	} else {
		size_t len_first = base + ring_size - copy_start_1;
		size_t len_second = size - len_first;
		memcpy(dst, copy_start_1, len_first);
		memcpy((uint8_t *)dst + len_first, base, len_second);
	}
}
} // namespace

TEST_CASE("Software perf event buffers shard concurrent producers by thread",
	  "[perf_event][software_perf_event]")
{
	const std::string shared_memory_name =
		"SoftwarePerfEventShardTestShm-" + std::to_string(getpid());
	const size_t shared_memory_size = 16 * 1024 * 1024;
	shm_remove remover{ std::string(shared_memory_name) };

	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, shared_memory_name.c_str(),
		shared_memory_size);

	auto *perf = shm.construct<bpftime::software_perf_event_data>(
		"perf")(0, 0, 0, shm);
	REQUIRE(perf != nullptr);

	const size_t ring_size = 1024 * 1024;
	void *raw_buffer = perf->ensure_mmap_buffer(getpagesize() + ring_size);
	REQUIRE(raw_buffer != nullptr);

	constexpr int producer_count = 4;
	constexpr int events_per_producer = 256;
	std::atomic<bool> start{ false };
	std::atomic<bool> output_failed{ false };
	std::vector<std::thread> producers;
	producers.reserve(producer_count);
	for (int producer = 0; producer < producer_count; producer++) {
		producers.emplace_back([&, producer]() {
			while (!start.load(std::memory_order_acquire)) {
				std::this_thread::yield();
			}
			for (int sequence = 0; sequence < events_per_producer;
			     sequence++) {
				event_payload payload{ producer, sequence };
				if (perf->output_data(&payload,
						      sizeof(payload)) != 0) {
					output_failed.store(
						true,
						std::memory_order_release);
				}
			}
		});
	}

	start.store(true, std::memory_order_release);
	for (auto &producer : producers) {
		producer.join();
	}
	REQUIRE_FALSE(output_failed.load(std::memory_order_acquire));

	REQUIRE(perf->has_data());
	// Shards of exited threads are only reclaimed once every
	// `software_perf_event_reclaim_drain_interval` (64) drains, and a joined
	// thread can still answer `tgkill` until the kernel reaps it, so retry a
	// few reclamation rounds instead of relying on a single one.
	bool shards_reclaimed = false;
	for (int round = 0; round < 32 && !shards_reclaimed; round++) {
		for (int i = 0; i < 64; i++) {
			REQUIRE(perf->has_data());
		}
		shards_reclaimed = perf->producer_shards.empty();
		if (!shards_reclaimed) {
			std::this_thread::sleep_for(
				std::chrono::milliseconds(10));
		}
	}
	REQUIRE(shards_reclaimed);

	auto *header = (perf_event_mmap_page *)raw_buffer;
	auto *base = (uint8_t *)raw_buffer + getpagesize();
	uint64_t tail = header->data_tail;
	uint64_t head = header->data_head;
	REQUIRE(head > tail);

	std::vector<int> seen(producer_count * events_per_producer, 0);
	int record_count = 0;
	while (tail < head) {
		bpftime::perf_sample_raw sample;
		copy_from_perf_ring(base, ring_size, tail, &sample,
				    sizeof(sample));
		REQUIRE(sample.header.type == PERF_RECORD_SAMPLE);
		REQUIRE(sample.header.size ==
			aligned_perf_record_size(sizeof(event_payload)));
		REQUIRE(sample.size ==
			sample.header.size - sizeof(bpftime::perf_sample_raw));

		event_payload payload;
		copy_from_perf_ring(base, ring_size,
				    tail + sizeof(bpftime::perf_sample_raw),
				    &payload, sizeof(payload));
		REQUIRE(payload.producer >= 0);
		REQUIRE(payload.producer < producer_count);
		REQUIRE(payload.sequence >= 0);
		REQUIRE(payload.sequence < events_per_producer);
		seen[payload.producer * events_per_producer +
		     payload.sequence]++;
		record_count++;
		tail += sample.header.size;
	}

	REQUIRE(record_count == producer_count * events_per_producer);
	for (int count : seen) {
		REQUIRE(count == 1);
	}

	constexpr size_t max_payload_size =
		std::numeric_limits<uint16_t>::max() -
		sizeof(bpftime::perf_sample_raw) - (sizeof(uint64_t) - 1);
	std::vector<uint8_t> boundary_payload(max_payload_size + 1);
	const uint64_t head_before_boundary = header->data_head;
	REQUIRE(perf->output_data(boundary_payload.data(), max_payload_size) ==
		0);
	REQUIRE(perf->has_data());
	REQUIRE(header->data_head - head_before_boundary ==
		aligned_perf_record_size(max_payload_size));
	errno = 0;
	REQUIRE(perf->output_data(boundary_payload.data(),
				  boundary_payload.size()) == -1);
	REQUIRE(errno == E2BIG);
}

TEST_CASE("Software perf event records wrap on aligned boundaries after resize",
	  "[perf_event][software_perf_event]")
{
	const std::string shared_memory_name =
		"SoftwarePerfEventResizeTestShm-" + std::to_string(getpid());
	const size_t shared_memory_size = 16 * 1024 * 1024;
	shm_remove remover{ std::string(shared_memory_name) };

	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, shared_memory_name.c_str(),
		shared_memory_size);

	auto *perf = shm.construct<bpftime::software_perf_event_data>(
		"perf")(0, 0, 0, shm);
	REQUIRE(perf != nullptr);

	event_payload dropped_before_mmap{ 0, 0 };
	REQUIRE(perf->output_data(&dropped_before_mmap,
				  sizeof(dropped_before_mmap)) == 0);
	REQUIRE_FALSE(perf->has_data());

	const size_t ring_size = 64;
	void *raw_buffer = perf->ensure_mmap_buffer(getpagesize() + ring_size);
	REQUIRE(raw_buffer != nullptr);

	auto *header = (perf_event_mmap_page *)raw_buffer;
	auto *base = (uint8_t *)raw_buffer + getpagesize();
	// Without 8-byte record alignment, the fourth 20-byte record would
	// start at offset 60 and split its 8-byte perf_event_header.
	for (int sequence = 0; sequence < 4; sequence++) {
		event_payload payload{ 1, sequence };
		REQUIRE(perf->output_data(&payload, sizeof(payload)) == 0);
		REQUIRE(perf->has_data());

		const uint64_t tail = header->data_tail;
		const uint64_t head = header->data_head;
		REQUIRE((tail & (ring_size - 1)) + sizeof(perf_event_header) <=
			ring_size);

		perf_event_header record_header;
		copy_from_perf_ring(base, ring_size, tail, &record_header,
				    sizeof(record_header));
		REQUIRE(record_header.type == PERF_RECORD_SAMPLE);
		REQUIRE(record_header.size ==
			aligned_perf_record_size(sizeof(event_payload)));

		event_payload actual;
		copy_from_perf_ring(base, ring_size,
				    tail + sizeof(bpftime::perf_sample_raw),
				    &actual, sizeof(actual));
		REQUIRE(actual.producer == payload.producer);
		REQUIRE(actual.sequence == payload.sequence);
		REQUIRE(tail + record_header.size == head);
		header->data_tail = head;
	}
}

TEST_CASE("Software perf event mmap reports shared memory exhaustion",
	  "[perf_event][software_perf_event]")
{
	const std::string shared_memory_name =
		"SoftwarePerfEventExhaustionTestShm-" +
		std::to_string(getpid());
	const size_t shared_memory_size = 1024 * 1024;
	shm_remove remover{ std::string(shared_memory_name) };

	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, shared_memory_name.c_str(),
		shared_memory_size);

	auto *perf = shm.construct<bpftime::software_perf_event_data>(
		"perf")(0, 0, 0, shm);
	REQUIRE(perf != nullptr);

	const size_t ring_size = 2 * 1024 * 1024;
	errno = 0;
	REQUIRE(perf->ensure_mmap_buffer(getpagesize() + ring_size) == nullptr);
	REQUIRE(errno == ENOMEM);
}

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
TEST_CASE("Collector resolves target thread TLS fsbase without LD_PRELOAD via tcbhead_t scan",
	  "[perf_event][software_perf_event]")
{
#if !defined(__x86_64__)
	SKIP("tcbhead_t dual self-pointer scan is x86_64 glibc specific");
#else
	auto read_fsbase = []() -> uint64_t {
		uint64_t v = 0;
		__asm__ volatile("mov %%fs:0, %0" : "=r"(v));
		return v;
	};
	struct entry_t {
		int tid;
		uint64_t fsbase;
	};
	constexpr int kWorkers = 16;
	int pipefd[2];
	REQUIRE(pipe(pipefd) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(pipefd[0]);
		entry_t entries[kWorkers + 1]{};
		entries[0] = { static_cast<int>(syscall(SYS_gettid)),
			       read_fsbase() };
		std::atomic<int> ready{ 0 };
		std::vector<std::thread> ths;
		ths.reserve(kWorkers);
		for (int i = 0; i < kWorkers; ++i) {
			ths.emplace_back([&, i] {
				entries[i + 1] = {
					static_cast<int>(syscall(SYS_gettid)),
					read_fsbase()
				};
				ready.fetch_add(1, std::memory_order_release);
				for (;;)
					pause();
			});
		}
		while (ready.load(std::memory_order_acquire) < kWorkers)
			usleep(1000);
		(void)write(pipefd[1], entries, sizeof(entries));
		close(pipefd[1]);
		for (;;)
			pause();
		_exit(0);
	}
	close(pipefd[1]);
	struct child_guard {
		pid_t pid;
		~child_guard()
		{
			if (pid > 0) {
				kill(pid, SIGKILL);
				waitpid(pid, nullptr, 0);
			}
		}
	} cg{ child };

	entry_t gt[kWorkers + 1]{};
	size_t got = 0;
	while (got < sizeof(gt)) {
		ssize_t r = read(pipefd[0], reinterpret_cast<char *>(gt) + got,
				 sizeof(gt) - got);
		REQUIRE(r > 0);
		got += static_cast<size_t>(r);
	}
	close(pipefd[0]);

	bpftime::software_perf_event_sampler sampler;
	for (int i = 0; i <= kWorkers; ++i) {
		REQUIRE(sampler.lookup_cached_or_scan_tls(child, gt[i].tid) ==
			gt[i].fsbase);
	}
#endif
}

TEST_CASE("Out-of-process software perf_event sampler captures real child samples without signals",
	  "[perf_event][software_perf_event]")
{
	// Probe kernel permission without mocking: restricted containers/CI
	// with perf_event_paranoid >= 3 deny unprivileged perf_event_open.
	struct perf_event_attr probe {};
	probe.type = PERF_TYPE_SOFTWARE;
	probe.size = sizeof(probe);
	probe.config = PERF_COUNT_SW_CPU_CLOCK;
	probe.sample_period = 10000000ULL;
	probe.sample_type = PERF_SAMPLE_IP | PERF_SAMPLE_TID |
			    PERF_SAMPLE_REGS_USER | PERF_SAMPLE_STACK_USER;
	probe.exclude_kernel = 1;
	probe.exclude_hv = 1;
#if defined(__x86_64__)
	probe.sample_regs_user = (1ULL << PERF_REG_X86_IP) |
				 (1ULL << PERF_REG_X86_SP);
#elif defined(__aarch64__)
	probe.sample_regs_user = (1ULL << 31) | (1ULL << 32);
#endif
	probe.sample_stack_user = 4096;
	int64_t probe_fd = bpftime::seccomp::raw_syscall(
		SYS_perf_event_open, reinterpret_cast<int64_t>(&probe), 0, -1,
		-1, PERF_FLAG_FD_CLOEXEC, 0);
	if (probe_fd < 0) {
		SKIP("Kernel denied unprivileged perf_event_open (errno=" +
		     std::to_string(-probe_fd) + ")");
	}
	close(static_cast<int>(probe_fd));

	const char *old_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	const std::string shm_name =
		"SoftwarePerfSamplerShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(shm_name) };
	struct cleanup {
		bool had;
		std::string prev;
		pid_t child = -1;
		~cleanup()
		{
			if (child > 0) {
				kill(child, SIGKILL);
				waitpid(child, nullptr, 0);
			}
			bpftime_destroy_global_shm();
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
			if (had)
				setenv("BPFTIME_GLOBAL_SHM_NAME", prev.c_str(),
				       1);
			else
				unsetenv("BPFTIME_GLOBAL_SHM_NAME");
		}
	} guard{ old_name != nullptr, old_name ? old_name : "" };
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);

	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		volatile uint64_t acc = 0;
		for (;;) {
			acc = acc * 1664525ULL + 1013904223ULL;
		}
		_exit(0);
	}
	guard.child = child;

	// Create a 2-slot u64 array map: [0] = sample count, [1] = last pid_tgid.
	int map_fd = bpftime_maps_create(
		-1, "perf_test_stats",
		{ .type = BPF_MAP_TYPE_ARRAY,
		  .key_size = 4,
		  .value_size = 8,
		  .max_ents = 2 });
	REQUIRE(map_fd >= 0);

	// Minimal eBPF program:
	//   r6 = bpf_get_current_pid_tgid()
	//   key=0 -> val[0] += 1; key=1 -> val[1] = r6
	auto mk = [](uint8_t code, uint8_t dst, uint8_t src, int16_t off,
		     int32_t imm) {
		ebpf_inst insn{};
		insn.code = code;
		insn.dst_reg = dst;
		insn.src_reg = src;
		insn.off = off;
		insn.imm = imm;
		return insn;
	};
	const std::vector<ebpf_inst> prog = {
		// r6 = bpf_get_current_pid_tgid() (helper 14)
		mk(0x85, 0, 0, 0, 14),
		mk(0xbf, 6, 0, 0, 0),
		// *(u32*)(r10 - 4) = 0
		mk(0x62, 10, 0, -4, 0),
		// r1 = map_fd (pseudo LD_IMM64 with src=1), r2 = r10 - 4
		mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),
		// r0 = bpf_map_lookup_elem(r1, r2) (helper 1)
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 2, 0), // if r0 == 0 skip 2
		mk(0x79, 3, 0, 0, 0), // r3 = *(u64*)r0
		mk(0x07, 3, 0, 0, 1), // r3 += 1
		mk(0x7b, 0, 3, 0, 0), // *(u64*)r0 = r3
		// *(u32*)(r10 - 4) = 1
		mk(0x62, 10, 0, -4, 1),
		mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 1, 0), // if r0 == 0 skip 1
		mk(0x7b, 0, 6, 0, 0), // *(u64*)r0 = r6 (pid_tgid)
		mk(0xb7, 0, 0, 0, 0),
		mk(0x95, 0, 0, 0, 0),
	};
	int prog_fd = bpftime_progs_create(-1, prog.data(), prog.size(),
					   "test_sw_perf_sampler",
					   BPF_PROG_TYPE_PERF_EVENT);
	REQUIRE(prog_fd >= 0);

	// Register 4 per-CPU software perf fds for the same (prog, config, pid)
	// to verify deduplication.
	int pfds[4];
	for (int cpu = 0; cpu < 4; ++cpu) {
		pfds[cpu] = bpftime_add_software_perf_event(
			cpu, 0, PERF_COUNT_SW_CPU_CLOCK);
		REQUIRE(pfds[cpu] >= 0);
		REQUIRE(bpftime_configure_software_perf_event(
				pfds[cpu], 200, true, child, true) == 0);
		REQUIRE(bpftime_attach_perf_to_bpf(pfds[cpu], prog_fd) >= 0);
	}

	bpftime::software_perf_event_sampler sampler;
	const auto deadline = std::chrono::steady_clock::now() +
			      std::chrono::milliseconds(400);
	while (std::chrono::steady_clock::now() < deadline) {
		sampler.poll();
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}

	uint32_t k0 = 0, k1 = 1;
	auto *cnt_ptr = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k0));
	auto *pt_ptr = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k1));
	REQUIRE(cnt_ptr != nullptr);
	REQUIRE(pt_ptr != nullptr);
	const uint64_t count_after = *cnt_ptr;
	const uint64_t pid_tgid = *pt_ptr;
	REQUIRE(count_after >= 5);
	REQUIRE(static_cast<int>(pid_tgid >> 32) == child);
	REQUIRE(static_cast<int>(pid_tgid & 0xffffffffu) == child);

	// Disable all perf fds and confirm sampler stops collecting.
	for (int cpu = 0; cpu < 4; ++cpu)
		REQUIRE(bpftime_perf_event_disable(pfds[cpu]) == 0);
	sampler.poll();
	const uint64_t frozen = *cnt_ptr;
	for (int i = 0; i < 10; ++i) {
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
		sampler.poll();
	}
	REQUIRE(*cnt_ptr == frozen);
}

TEST_CASE("parse_proc_syscall_sp_pc and Off-CPU wall-clock sampling capture sleeping child without LD_PRELOAD",
	  "[perf_event][software_perf_event]")
{
	uint64_t sp = 0, pc = 0;
	REQUIRE(bpftime::software_perf_event_sampler::parse_proc_syscall_sp_pc(
		"230 0x1 0x1 0x7fff4a649250 0x0 0x0 0x7fff4a649240 0x7fff4a649210 0x7fc9ed6440bc\n",
		sp, pc));
	REQUIRE(sp == 0x7fff4a649210ULL);
	REQUIRE(pc == 0x7fc9ed6440bcULL);
	REQUIRE_FALSE(
		bpftime::software_perf_event_sampler::parse_proc_syscall_sp_pc(
			"running\n", sp, pc));

	const char *old_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	const char *old_wall = getenv("BPFTIME_PERF_WALL_CLOCK");
	const std::string shm_name =
		"SoftwarePerfOffCpuShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(shm_name) };
	struct cleanup {
		bool had_name;
		std::string prev_name;
		bool had_wall;
		std::string prev_wall;
		pid_t child = -1;
		~cleanup()
		{
			if (child > 0) {
				kill(child, SIGKILL);
				waitpid(child, nullptr, 0);
			}
			bpftime_destroy_global_shm();
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
			if (had_name)
				setenv("BPFTIME_GLOBAL_SHM_NAME",
				       prev_name.c_str(), 1);
			else
				unsetenv("BPFTIME_GLOBAL_SHM_NAME");
			if (had_wall)
				setenv("BPFTIME_PERF_WALL_CLOCK",
				       prev_wall.c_str(), 1);
			else
				unsetenv("BPFTIME_PERF_WALL_CLOCK");
		}
	} guard{ old_name != nullptr, old_name ? old_name : "",
		 old_wall != nullptr, old_wall ? old_wall : "" };
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	REQUIRE(setenv("BPFTIME_PERF_WALL_CLOCK", "1", 1) == 0);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);

	// Fork a sleeping child (0% CPU, no LD_PRELOAD).
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		for (;;)
			pause();
		_exit(0);
	}
	guard.child = child;
	std::this_thread::sleep_for(std::chrono::milliseconds(80));

	int map_fd = bpftime_maps_create(
		-1, "perf_offcpu_stats",
		{ .type = BPF_MAP_TYPE_ARRAY,
		  .key_size = 4,
		  .value_size = 8,
		  .max_ents = 2 });
	REQUIRE(map_fd >= 0);
	auto mk = [](uint8_t code, uint8_t dst, uint8_t src, int16_t off,
		     int32_t imm) {
		ebpf_inst insn{};
		insn.code = code;
		insn.dst_reg = dst;
		insn.src_reg = src;
		insn.off = off;
		insn.imm = imm;
		return insn;
	};
	const std::vector<ebpf_inst> prog = {
		mk(0x85, 0, 0, 0, 14), // r0 = bpf_get_current_pid_tgid()
		mk(0xbf, 6, 0, 0, 0),
		mk(0x62, 10, 0, -4, 0),
		mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 2, 0),
		mk(0x79, 3, 0, 0, 0),
		mk(0x07, 3, 0, 0, 1),
		mk(0x7b, 0, 3, 0, 0),
		mk(0x62, 10, 0, -4, 1),
		mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 1, 0),
		mk(0x7b, 0, 6, 0, 0),
		mk(0xb7, 0, 0, 0, 0),
		mk(0x95, 0, 0, 0, 0),
	};
	int prog_fd = bpftime_progs_create(-1, prog.data(), prog.size(),
					   "test_sw_perf_offcpu",
					   BPF_PROG_TYPE_PERF_EVENT);
	REQUIRE(prog_fd >= 0);
	int pfd = bpftime_add_software_perf_event(0, 0,
						  PERF_COUNT_SW_CPU_CLOCK);
	REQUIRE(pfd >= 0);
	REQUIRE(bpftime_configure_software_perf_event(pfd, 20, true, child,
						      true) == 0);
	REQUIRE(bpftime_attach_perf_to_bpf(pfd, prog_fd) >= 0);

	bpftime::software_perf_event_sampler sampler;
	const auto deadline = std::chrono::steady_clock::now() +
			      std::chrono::milliseconds(350);
	while (std::chrono::steady_clock::now() < deadline) {
		sampler.poll();
		std::this_thread::sleep_for(std::chrono::milliseconds(15));
	}
	uint32_t k0 = 0, k1 = 1;
	auto *cnt_ptr = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k0));
	auto *pt_ptr = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k1));
	REQUIRE(cnt_ptr != nullptr);
	REQUIRE(pt_ptr != nullptr);
	REQUIRE(*cnt_ptr >= 3);
	REQUIRE(static_cast<int>(*pt_ptr >> 32) == child);
	REQUIRE(static_cast<int>(*pt_ptr & 0xffffffffu) == child);
}

TEST_CASE("parse_proc_stat_cpu_ticks handles comm containing ')' and spaces",
	  "[perf_event][software_perf_event]")
{
	uint64_t ticks = 0;
	const char *line =
		"4242 (worker (pool) 0:0) R 1 2 3 4 5 6 7 8 9 10 123 456 0 0";
	REQUIRE(bpftime::software_perf_event_sampler::parse_proc_stat_cpu_ticks(
		line, ticks));
	REQUIRE(ticks == 123 + 456);
	REQUIRE_FALSE(
		bpftime::software_perf_event_sampler::parse_proc_stat_cpu_ticks(
			"broken_stat_line", ticks));
}

extern "C" {
uint64_t bpftime_get_current_task(uint64_t, uint64_t, uint64_t, uint64_t,
				  uint64_t);
long bpftime_get_current_task_tpbase_offset() noexcept;
int64_t bpftime_probe_read(uint64_t, int64_t, uint64_t, uint64_t, uint64_t);
int64_t bpf_probe_read_str(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
}

TEST_CASE("perf_sample_override routes fsbase, synthetic task_struct, stack snapshot, and probe_read_str",
	  "[perf_event][software_perf_event]")
{
	const uint8_t fake_stack[64] = { 0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
					 0x77, 0x88 };
	const char target_str[] = "hello_override_str";
	bpftime::perf_sample_override ov{};
	ov.pid = getpid();
	ov.tid = static_cast<int>(syscall(SYS_gettid));
	ov.fsbase = 0x7f1234567800ULL;
	ov.stack_rsp = 0x7fff00001000ULL;
	ov.stack_data = fake_stack;
	ov.stack_len = sizeof(fake_stack);

	struct override_guard {
		const bpftime::perf_sample_override *prev;
		~override_guard()
		{
			bpftime::current_perf_sample_override = prev;
		}
	} guard{ bpftime::current_perf_sample_override };
	bpftime::current_perf_sample_override = &ov;

	// 1. Synthetic task_struct exposes overridden fsbase and is readable
	//    via legacy bpf_probe_read (helper 4) without hitting process_vm_readv.
	const uint64_t task_ptr = bpftime_get_current_task(0, 0, 0, 0, 0);
	REQUIRE(task_ptr != 0);
	const long tp_off = bpftime_get_current_task_tpbase_offset();
	uint64_t read_fsbase = 0;
	REQUIRE(bpftime_probe_read(reinterpret_cast<uint64_t>(&read_fsbase),
				   sizeof(read_fsbase),
				   task_ptr + static_cast<uint64_t>(tp_off), 0,
				   0) == 0);
	REQUIRE(read_fsbase == ov.fsbase);

	// 2. Stack snapshot fastpath serves reads within [stack_rsp, stack_rsp + stack_len).
	uint64_t stack_word = 0;
	REQUIRE(bpftime_probe_read(reinterpret_cast<uint64_t>(&stack_word),
				   sizeof(stack_word), ov.stack_rsp, 0, 0) ==
		0);
	REQUIRE(stack_word == 0x8877665544332211ULL);

	// 3. bpf_probe_read_str reads from target pid under override.
	char str_buf[32] = {};
	const int64_t n = bpf_probe_read_str(
		reinterpret_cast<uint64_t>(str_buf), sizeof(str_buf),
		reinterpret_cast<uint64_t>(target_str), 0, 0);
	REQUIRE(n == static_cast<int64_t>(sizeof(target_str)));
	REQUIRE(std::string(str_buf) == target_str);
}

TEST_CASE("Out-of-process sampler filters >64 threads by CPU activity and bounds idle_scans_",
	  "[perf_event][software_perf_event]")
{
	struct perf_event_attr probe {};
	probe.type = PERF_TYPE_SOFTWARE;
	probe.size = sizeof(probe);
	probe.config = PERF_COUNT_SW_CPU_CLOCK;
	probe.sample_period = 10000000ULL;
	probe.sample_type = PERF_SAMPLE_IP | PERF_SAMPLE_TID |
			    PERF_SAMPLE_REGS_USER | PERF_SAMPLE_STACK_USER;
	probe.exclude_kernel = 1;
	probe.exclude_hv = 1;
#if defined(__x86_64__)
	probe.sample_regs_user = (1ULL << PERF_REG_X86_IP) |
				 (1ULL << PERF_REG_X86_SP);
#elif defined(__aarch64__)
	probe.sample_regs_user = (1ULL << 31) | (1ULL << 32);
#endif
	probe.sample_stack_user = 4096;
	int64_t probe_fd = bpftime::seccomp::raw_syscall(
		SYS_perf_event_open, reinterpret_cast<int64_t>(&probe), 0, -1,
		-1, PERF_FLAG_FD_CLOEXEC, 0);
	if (probe_fd < 0) {
		SKIP("Kernel denied unprivileged perf_event_open (errno=" +
		     std::to_string(-probe_fd) + ")");
	}
	close(static_cast<int>(probe_fd));

	const char *old_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	const std::string shm_name =
		"SoftwarePerfFilterIdleShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(shm_name) };
	struct cleanup {
		bool had;
		std::string prev;
		pid_t child = -1;
		~cleanup()
		{
			if (child > 0) {
				kill(child, SIGKILL);
				waitpid(child, nullptr, 0);
			}
			bpftime_destroy_global_shm();
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
			if (had)
				setenv("BPFTIME_GLOBAL_SHM_NAME", prev.c_str(),
				       1);
			else
				unsetenv("BPFTIME_GLOBAL_SHM_NAME");
		}
	} guard{ old_name != nullptr, old_name ? old_name : "" };
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);

	// Fork a child with 70 threads (>64 threshold): 2 busy + 68 sleeping.
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		std::vector<std::thread> sleepers;
		for (int i = 0; i < 68; ++i) {
			sleepers.emplace_back([] {
				for (;;)
					pause();
			});
		}
		std::thread busy([] {
			volatile uint64_t x = 1;
			for (;;)
				x = x * 1664525ULL + 1013904223ULL;
		});
		volatile uint64_t y = 2;
		for (;;)
			y = y * 1664525ULL + 1013904223ULL;
		_exit(0);
	}
	guard.child = child;
	std::this_thread::sleep_for(std::chrono::milliseconds(150));

	int map_fd = bpftime_maps_create(
		-1, "perf_filter_stats",
		{ .type = BPF_MAP_TYPE_ARRAY,
		  .key_size = 4,
		  .value_size = 8,
		  .max_ents = 1 });
	REQUIRE(map_fd >= 0);
	auto mk = [](uint8_t code, uint8_t dst, uint8_t src, int16_t off,
		     int32_t imm) {
		ebpf_inst insn{};
		insn.code = code;
		insn.dst_reg = dst;
		insn.src_reg = src;
		insn.off = off;
		insn.imm = imm;
		return insn;
	};
	const std::vector<ebpf_inst> prog = {
		mk(0x62, 10, 0, -4, 0),
		mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 2, 0),
		mk(0x79, 3, 0, 0, 0),
		mk(0x07, 3, 0, 0, 1),
		mk(0x7b, 0, 3, 0, 0),
		mk(0xb7, 0, 0, 0, 0),
		mk(0x95, 0, 0, 0, 0),
	};
	int prog_fd = bpftime_progs_create(-1, prog.data(), prog.size(),
					   "test_sw_perf_filter_idle",
					   BPF_PROG_TYPE_PERF_EVENT);
	REQUIRE(prog_fd >= 0);
	int pfd = bpftime_add_software_perf_event(0, 0,
						  PERF_COUNT_SW_CPU_CLOCK);
	REQUIRE(pfd >= 0);
	REQUIRE(bpftime_configure_software_perf_event(pfd, 200, true, child,
						      true) == 0);
	REQUIRE(bpftime_attach_perf_to_bpf(pfd, prog_fd) >= 0);

	bpftime::software_perf_event_sampler sampler;
	const auto deadline = std::chrono::steady_clock::now() +
			      std::chrono::milliseconds(700);
	while (std::chrono::steady_clock::now() < deadline) {
		sampler.poll();
		std::this_thread::sleep_for(std::chrono::milliseconds(15));
	}
	uint32_t k0 = 0;
	auto *cnt_ptr = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k0));
	REQUIRE(cnt_ptr != nullptr);
	REQUIRE(*cnt_ptr >= 5);
	// Idle-filtering (>64 threads) must avoid attaching all 70 sleeping threads.
	REQUIRE(sampler.attached_count() > 0);
	REQUIRE(sampler.attached_count() < 30);

	// Terminate child and reconcile once: idle_scans_ must prune back to 0.
	kill(child, SIGKILL);
	waitpid(child, nullptr, 0);
	guard.child = -1;
	std::this_thread::sleep_for(std::chrono::milliseconds(520));
	sampler.poll();
	REQUIRE(sampler.attached_count() == 0);
	REQUIRE(sampler.idle_scans_size() == 0);
}
#endif
