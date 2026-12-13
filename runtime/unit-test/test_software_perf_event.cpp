#include "catch2/catch_test_macros.hpp"

#include "handler/perf_event_handler.hpp"
#include "bpftime_shm.hpp"
#include "bpf_attach_ctx.hpp"
#include "common_def.hpp"
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include "perf_event_sampler.hpp"
#include "shm_allocation_test_paths.hpp"
#include <dlfcn.h>
#include <csignal>
#include <sys/mman.h>
#include <sys/wait.h>
#endif
#include <array>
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
#include <sys/prctl.h>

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
namespace
{
int64_t probe_unprivileged_perf_open()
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
	int64_t fd = bpftime::seccomp::raw_syscall(
		SYS_perf_event_open, reinterpret_cast<int64_t>(&probe), 0, -1,
		-1, PERF_FLAG_FD_CLOEXEC, 0);
	if (fd >= 0)
		close(static_cast<int>(fd));
	return fd;
}

struct scoped_perf_shm {
	std::string shm_name;
	shm_remove remover;
	bool had_prev;
	std::string prev;
	pid_t child = -1;

	explicit scoped_perf_shm(const char *tag)
		: shm_name(std::string(tag) + "-" + std::to_string(getpid())),
		  remover{ std::string(shm_name) },
		  had_prev(getenv("BPFTIME_GLOBAL_SHM_NAME") != nullptr),
		  prev(had_prev ? getenv("BPFTIME_GLOBAL_SHM_NAME") : "")
	{
		REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(),
			       1) == 0);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	}
	void kill_child()
	{
		if (child > 0) {
			kill(child, SIGKILL);
			waitpid(child, nullptr, 0);
			child = -1;
		}
	}
	~scoped_perf_shm()
	{
		kill_child();
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		if (had_prev)
			setenv("BPFTIME_GLOBAL_SHM_NAME", prev.c_str(), 1);
		else
			unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	}
};

// Creates a 2-slot array map ([0]=sample count, [1]=last pid_tgid) and an eBPF
// program that increments slot 0 and stores bpf_get_current_pid_tgid() in slot 1.
std::pair<int, int> create_counting_perf_prog(const char *name)
{
	int map_fd = bpftime_maps_create(
		-1, name,
		{ .type = BPF_MAP_TYPE_ARRAY,
		  .key_size = 4,
		  .value_size = 8,
		  .max_ents = 2 });
	REQUIRE(map_fd >= 0);
	auto mk = [](uint8_t c, uint8_t d, uint8_t s, int16_t o, int32_t i) {
		return ebpf_inst{ c, d, s, o, i };
	};
	const std::vector<ebpf_inst> prog = {
		mk(0x85, 0, 0, 0, 14),  mk(0xbf, 6, 0, 0, 0),
		mk(0x62, 10, 0, -4, 0), mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),   mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),  mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 2, 0),   mk(0x79, 3, 0, 0, 0),
		mk(0x07, 3, 0, 0, 1),   mk(0x7b, 0, 3, 0, 0),
		mk(0x62, 10, 0, -4, 1), mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),   mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),  mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 1, 0),   mk(0x7b, 0, 6, 0, 0),
		mk(0xb7, 0, 0, 0, 0),   mk(0x95, 0, 0, 0, 0),
	};
	int prog_fd = bpftime_progs_create(-1, prog.data(), prog.size(), name,
					   BPF_PROG_TYPE_PERF_EVENT);
	REQUIRE(prog_fd >= 0);
	return { map_fd, prog_fd };
}
} // namespace

TEST_CASE("Collector resolves target thread TLS fsbase without LD_PRELOAD via tcbhead_t scan",
	  "[perf_event][software_perf_event]")
{
#if !defined(__x86_64__)
	SKIP("tcbhead_t dual self-pointer scan is x86_64 glibc specific");
#else
	auto read_fs = []() -> uint64_t {
		uint64_t v = 0;
		__asm__ volatile("mov %%fs:0, %0" : "=r"(v));
		return v;
	};
	struct entry_t {
		int tid;
		uint64_t fsbase;
	};
	constexpr int kWorkers = 16;
	int pfd[2];
	REQUIRE(pipe(pfd) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(pfd[0]);
		entry_t entries[kWorkers + 1]{};
		entries[0] = { static_cast<int>(syscall(SYS_gettid)),
			       read_fs() };
		std::atomic<int> ready{ 0 };
		std::vector<std::thread> ths;
		for (int i = 0; i < kWorkers; ++i) {
			ths.emplace_back([&, i] {
				entries[i + 1] = {
					static_cast<int>(syscall(SYS_gettid)),
					read_fs()
				};
				ready.fetch_add(1, std::memory_order_release);
				for (;;)
					pause();
			});
		}
		while (ready.load(std::memory_order_acquire) < kWorkers)
			usleep(1000);
		(void)write(pfd[1], entries, sizeof(entries));
		close(pfd[1]);
		for (;;)
			pause();
		_exit(0);
	}
	close(pfd[1]);
	struct child_guard {
		pid_t pid;
		~child_guard() { kill(pid, SIGKILL); waitpid(pid, nullptr, 0); }
	} cg{ child };

	entry_t gt[kWorkers + 1]{};
	for (size_t got = 0; got < sizeof(gt);) {
		ssize_t r = read(pfd[0], reinterpret_cast<char *>(gt) + got,
				 sizeof(gt) - got);
		REQUIRE(r > 0);
		got += static_cast<size_t>(r);
	}
	close(pfd[0]);

	bpftime::software_perf_event_sampler sampler;
	for (int i = 0; i <= kWorkers; ++i)
		REQUIRE(sampler.lookup_cached_or_scan_tls(child, gt[i].tid) ==
			gt[i].fsbase);
#endif
}

TEST_CASE("Collector resolves TLS fsbase when thread TCB mappings carry an anonymous name",
	  "[perf_event][software_perf_event]")
{
#if !defined(__x86_64__)
	SKIP("tcbhead_t dual self-pointer scan is x86_64 glibc specific");
#else
#ifndef PR_SET_VMA
#define PR_SET_VMA 0x53564d41
#endif
#ifndef PR_SET_VMA_ANON_NAME
#define PR_SET_VMA_ANON_NAME 0
#endif
	// glibc.mem.decorate_maps and PR_SET_VMA_ANON_NAME users show thread
	// stacks as "[anon:...]" in /proc/<pid>/maps; the scan must still read
	// them.
	struct entry_t {
		int tid;
		uint64_t fsbase;
		int named;
	};
	constexpr int kWorkers = 4;
	int pfd[2];
	REQUIRE(pipe(pfd) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(pfd[0]);
		auto describe_self = []() -> entry_t {
			uint64_t fs = 0;
			__asm__ volatile("mov %%fs:0, %0" : "=r"(fs));
			entry_t e{ static_cast<int>(syscall(SYS_gettid)), fs, 0 };
			FILE *f = fopen("/proc/self/maps", "r");
			if (f == nullptr)
				return e;
			char line[512];
			while (fgets(line, sizeof(line), f)) {
				unsigned long start = 0, end = 0;
				if (sscanf(line, "%lx-%lx", &start, &end) == 2 &&
				    start <= fs && fs < end) {
					e.named = prctl(PR_SET_VMA,
							PR_SET_VMA_ANON_NAME,
							start, end - start,
							"tls test") == 0;
					break;
				}
			}
			fclose(f);
			return e;
		};
		entry_t entries[kWorkers + 1]{};
		entries[0] = describe_self();
		std::atomic<int> ready{ 0 };
		std::vector<std::thread> ths;
		for (int i = 0; i < kWorkers; ++i) {
			ths.emplace_back([&, i] {
				entries[i + 1] = describe_self();
				ready.fetch_add(1, std::memory_order_release);
				for (;;)
					pause();
			});
		}
		while (ready.load(std::memory_order_acquire) < kWorkers)
			usleep(1000);
		(void)write(pfd[1], entries, sizeof(entries));
		close(pfd[1]);
		for (;;)
			pause();
		_exit(0);
	}
	close(pfd[1]);
	struct child_guard {
		pid_t pid;
		~child_guard() { kill(pid, SIGKILL); waitpid(pid, nullptr, 0); }
	} cg{ child };

	entry_t gt[kWorkers + 1]{};
	for (size_t got = 0; got < sizeof(gt);) {
		ssize_t r = read(pfd[0], reinterpret_cast<char *>(gt) + got,
				 sizeof(gt) - got);
		REQUIRE(r > 0);
		got += static_cast<size_t>(r);
	}
	close(pfd[0]);
	for (int i = 1; i <= kWorkers; ++i) {
		if (!gt[i].named)
			SKIP("kernel does not support PR_SET_VMA_ANON_NAME");
	}

	bpftime::software_perf_event_sampler sampler;
	for (int i = 1; i <= kWorkers; ++i)
		REQUIRE(sampler.lookup_cached_or_scan_tls(child, gt[i].tid) ==
			gt[i].fsbase);
#endif
}

TEST_CASE("Out-of-process software perf_event sampler captures real child samples without signals",
	  "[perf_event][software_perf_event]")
{
	if (int64_t r = probe_unprivileged_perf_open(); r < 0)
		SKIP("Kernel denied unprivileged perf_event_open (errno=" +
		     std::to_string(-r) + ")");

	scoped_perf_shm env("SoftwarePerfSamplerShm");
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		volatile uint64_t acc = 0;
		for (;;)
			acc = acc * 1664525ULL + 1013904223ULL;
		_exit(0);
	}
	env.child = child;

	auto [map_fd, prog_fd] = create_counting_perf_prog("test_sw_perf");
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
	const auto end = std::chrono::steady_clock::now() +
			 std::chrono::milliseconds(400);
	while (std::chrono::steady_clock::now() < end) {
		sampler.poll();
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}

	uint32_t k0 = 0, k1 = 1;
	auto *cnt = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k0));
	auto *pt = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k1));
	REQUIRE(cnt != nullptr);
	REQUIRE(pt != nullptr);
	REQUIRE(*cnt >= 5);
	REQUIRE(static_cast<int>(*pt >> 32) == child);
	REQUIRE(static_cast<int>(*pt & 0xffffffffu) == child);

	for (int fd : pfds)
		REQUIRE(bpftime_perf_event_disable(fd) == 0);
	sampler.poll();
	const uint64_t frozen = *cnt;
	for (int i = 0; i < 10; ++i) {
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
		sampler.poll();
	}
	REQUIRE(*cnt == frozen);
}

TEST_CASE("parse_proc_stat_cpu_ticks handles comm containing ')' and spaces",
	  "[perf_event][software_perf_event]")
{
	uint64_t ticks = 0;
	REQUIRE(bpftime::software_perf_event_sampler::parse_proc_stat_cpu_ticks(
		"4242 (worker (pool) 0:0) R 1 2 3 4 5 6 7 8 9 10 123 456 0 0",
		ticks));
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
	bpftime::perf_sample_override ov{ getpid(),
					  static_cast<int>(syscall(SYS_gettid)),
					  0x7f1234567800ULL,
					  0x7fff00001000ULL,
					  fake_stack,
					  sizeof(fake_stack),
					  nullptr };
	struct ov_guard {
		const bpftime::perf_sample_override *prev;
		~ov_guard() { bpftime::current_perf_sample_override = prev; }
	} guard{ bpftime::current_perf_sample_override };
	bpftime::current_perf_sample_override = &ov;

	const uint64_t task_ptr = bpftime_get_current_task(0, 0, 0, 0, 0);
	REQUIRE(task_ptr != 0);
	uint64_t read_fsbase = 0;
	REQUIRE(bpftime_probe_read(
			reinterpret_cast<uint64_t>(&read_fsbase), 8,
			task_ptr + static_cast<uint64_t>(
					   bpftime_get_current_task_tpbase_offset()),
			0, 0) == 0);
	REQUIRE(read_fsbase == ov.fsbase);

	uint64_t stack_word = 0;
	REQUIRE(bpftime_probe_read(reinterpret_cast<uint64_t>(&stack_word), 8,
				   ov.stack_rsp, 0, 0) == 0);
	REQUIRE(stack_word == 0x8877665544332211ULL);

	char str_buf[32] = {};
	REQUIRE(bpf_probe_read_str(reinterpret_cast<uint64_t>(str_buf),
				   sizeof(str_buf),
				   reinterpret_cast<uint64_t>(target_str), 0,
				   0) ==
		static_cast<int64_t>(sizeof(target_str)));
	REQUIRE(std::string(str_buf) == target_str);
}

TEST_CASE("Out-of-process sampler filters >64 threads by CPU activity and bounds idle_scans_",
	  "[perf_event][software_perf_event]")
{
	if (int64_t r = probe_unprivileged_perf_open(); r < 0)
		SKIP("Kernel denied unprivileged perf_event_open (errno=" +
		     std::to_string(-r) + ")");

	scoped_perf_shm env("SoftwarePerfFilterIdleShm");
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		std::vector<std::thread> sleepers;
		for (int i = 0; i < 68; ++i)
			sleepers.emplace_back([] { for (;;) pause(); });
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
	env.child = child;
	std::this_thread::sleep_for(std::chrono::milliseconds(150));

	auto [map_fd, prog_fd] = create_counting_perf_prog("test_sw_filter");
	int pfd = bpftime_add_software_perf_event(0, 0,
						  PERF_COUNT_SW_CPU_CLOCK);
	REQUIRE(pfd >= 0);
	REQUIRE(bpftime_configure_software_perf_event(pfd, 200, true, child,
						      true) == 0);
	REQUIRE(bpftime_attach_perf_to_bpf(pfd, prog_fd) >= 0);

	bpftime::software_perf_event_sampler sampler;
	const auto end = std::chrono::steady_clock::now() +
			 std::chrono::milliseconds(700);
	while (std::chrono::steady_clock::now() < end) {
		sampler.poll();
		std::this_thread::sleep_for(std::chrono::milliseconds(15));
	}
	uint32_t k0 = 0;
	auto *cnt = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k0));
	REQUIRE(cnt != nullptr);
	REQUIRE(*cnt >= 5);
	REQUIRE(sampler.attached_count() > 0);
	REQUIRE(sampler.attached_count() < 30);

	env.kill_child();
	std::this_thread::sleep_for(std::chrono::milliseconds(520));
	sampler.poll();
	REQUIRE(sampler.attached_count() == 0);
	REQUIRE(sampler.idle_scans_size() == 0);
}

TEST_CASE("Collector perf_sample_override blocks probe_write_user and isolates probe_read_kernel",
	  "[perf_event][software_perf_event]")
{
	scoped_perf_shm env("PerfOverrideSafetyShm");
	int map_fd = bpftime_maps_create(
		-1, "safety_out",
		{ .type = BPF_MAP_TYPE_ARRAY,
		  .key_size = 4,
		  .value_size = 8,
		  .max_ents = 3 });
	REQUIRE(map_fd >= 0);

	// Test helper calls through a real instantiated eBPF program under
	// current_perf_sample_override:
	//   [0] = bpf_probe_write_user(&collector_word, &src, 8) -> must be -EPERM
	//   [1] = bpf_probe_read_kernel(&tmp, 8, 0x1000)         -> must be -EFAULT
	//   [2] = bpf_probe_read_kernel(&tmp, 8, fake_sp)        -> reads stack snapshot
	uint64_t collector_word = 0x1122334455667788ULL;
	const uint64_t target_word = 0xdeadbeefcafebabeULL;
	const uint64_t fake_sp = 0x7fff20000000ULL;
	auto mk = [](uint8_t c, uint8_t d, uint8_t s, int16_t o, int32_t i) {
		return ebpf_inst{ c, d, s, o, i };
	};
	auto ld64 = [&](uint8_t r, uint64_t v) {
		return std::array<ebpf_inst, 2>{
			mk(0x18, r, 0, 0, static_cast<int32_t>(v)),
			mk(0x00, 0, 0, 0, static_cast<int32_t>(v >> 32)),
		};
	};
	std::vector<ebpf_inst> insns;
	auto push = [&](std::initializer_list<ebpf_inst> l) {
		insns.insert(insns.end(), l.begin(), l.end());
	};
	auto store_slot = [&](int32_t slot, uint8_t src_reg) {
		push({ mk(0x62, 10, 0, -4, slot), mk(0x18, 1, 1, 0, map_fd),
		       mk(0x00, 0, 0, 0, 0), mk(0xbf, 2, 10, 0, 0),
		       mk(0x07, 2, 0, 0, -4), mk(0x85, 0, 0, 0, 1),
		       mk(0x15, 0, 0, 1, 0), mk(0x7b, 0, src_reg, 0, 0) });
	};
	// [0]: probe_write_user(&collector_word, r10-16, 8)
	auto a_dst = ld64(1, reinterpret_cast<uintptr_t>(&collector_word));
	push({ mk(0x62, 10, 0, -16, 0), a_dst[0], a_dst[1],
	       mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -16),
	       mk(0xb7, 3, 0, 0, 8), mk(0x85, 0, 0, 0, 36),
	       mk(0xbf, 6, 0, 0, 0) });
	store_slot(0, 6);
	// [1]: probe_read_kernel(r10-16, 8, &collector_word) must NOT read collector memory
	auto a_col = ld64(3, reinterpret_cast<uintptr_t>(&collector_word));
	push({ mk(0xbf, 1, 10, 0, 0), mk(0x07, 1, 0, 0, -16),
	       mk(0xb7, 2, 0, 0, 8), a_col[0], a_col[1],
	       mk(0x85, 0, 0, 0, 113), mk(0xbf, 6, 0, 0, 0) });
	store_slot(1, 6);
	// [2]: probe_read_kernel(r10-16, 8, fake_sp) reads snapshot word
	auto a_sp = ld64(3, fake_sp);
	push({ mk(0xbf, 1, 10, 0, 0), mk(0x07, 1, 0, 0, -16),
	       mk(0xb7, 2, 0, 0, 8), a_sp[0], a_sp[1],
	       mk(0x85, 0, 0, 0, 113), mk(0x79, 6, 10, -16, 0) });
	store_slot(2, 6);
	push({ mk(0xb7, 0, 0, 0, 0), mk(0x95, 0, 0, 0, 0) });

	int prog_fd = bpftime_progs_create(-1, insns.data(), insns.size(),
					   "test_override_safety",
					   BPF_PROG_TYPE_PERF_EVENT);
	REQUIRE(prog_fd >= 0);

	bpftime::bpf_attach_ctx ctx;
	REQUIRE(ctx.instantiate_progs_from_handlers(
			bpftime::bpftime_get_runtime_config()) == 0);
	bpftime::bpftime_prog *prog = ctx.find_instantiated_prog(prog_fd);
	REQUIRE(prog != nullptr);

	// Use a non-existent remote PID so any fallback process_vm_readv fails
	// with ESRCH, proving probe_read_kernel never reads collector memory.
	bpftime::perf_sample_override ov{
		std::numeric_limits<int>::max(), 1, 0, fake_sp,
		reinterpret_cast<const uint8_t *>(&target_word),
		sizeof(target_word), nullptr
	};
	bpftime::current_perf_sample_override = &ov;
	uint64_t ret = 0;
	REQUIRE(prog->bpftime_prog_exec(nullptr, 0, &ret) == 0);
	bpftime::current_perf_sample_override = nullptr;

	auto val = [&](uint32_t k) {
		return *static_cast<const int64_t *>(
			bpftime_map_lookup_elem(map_fd, &k));
	};
	REQUIRE(collector_word == 0x1122334455667788ULL);
	REQUIRE(val(0) == -EPERM);
	REQUIRE(val(1) == -EFAULT);
	REQUIRE(static_cast<uint64_t>(val(2)) == target_word);
}

TEST_CASE("Out-of-process uprobe: preloaded agent pushes the hit, collector runs it",
	  "[perf_event][software_perf_event]")
{
	// Only the collector opts in; the agent finds the ring by name.
	// Use single-shard inline mode (workers=0) for deterministic slot tests.
	REQUIRE(setenv("BPFTIME_UPROBE_OUT_OF_PROCESS", "1", 1) == 0);
	REQUIRE(setenv("BPFTIME_UPROBE_OOP_WORKERS", "0", 1) == 0);
	scoped_perf_shm env("UprobeOopShm");
	unsetenv("BPFTIME_UPROBE_OUT_OF_PROCESS");
	unsetenv("BPFTIME_UPROBE_OOP_WORKERS");
	auto *ring = bpftime::shm_holder.global_shared_memory.get_uprobe_oop_ring();
	REQUIRE(ring != nullptr);
	bpftime::runtime_config cfg;
	cfg.set_vm_name(DEFAULT_VM_NAME);
	bpftime::shm_holder.global_shared_memory.set_runtime_config(std::move(cfg));
	auto [map_fd, prog_fd] = create_counting_perf_prog("oop_uprobe");
	Dl_info libc{};
	REQUIRE(dladdr(reinterpret_cast<void *>(&getpgid), &libc) != 0);
	bpf_link_create_args args{};
	args.prog_fd = prog_fd;
	args.target_fd = bpftime_uprobe_create(-1, -1, libc.dli_fname,
					       (uintptr_t)&getpgid - (uintptr_t)libc.dli_fbase,
					       false, 0);
	args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	REQUIRE(bpftime_link_create(-1, &args) >= 0);

	// The helper calls getpgid(0) once, then exits on EOF of its pipe.
	int ctrl[2];
	REQUIRE(pipe(ctrl) == 0);
	const pid_t child = env.child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(ctrl[1]);
		freopen("/dev/null", "w", stdout);
		setenv("LD_PRELOAD", BPFTIME_AGENT_LIBRARY, 1);
		execl(BPFTIME_AGENT_DLOPEN_HELPER, "helper", "/nonexistent",
		      std::to_string(ctrl[0]).c_str(), nullptr);
		_exit(127);
	}
	close(ctrl[0]);
	close(ctrl[1]);
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	env.child = -1;
	REQUIRE((WIFEXITED(status) && WEXITSTATUS(status) == 0));

	auto value = [&](uint32_t k) {
		return *static_cast<const uint64_t *>(bpftime_map_lookup_elem(map_fd, &k));
	};
	REQUIRE(value(0) == 0); // the target ran no BPF
	bpftime::software_perf_event_sampler sampler;
	sampler.poll();
	REQUIRE(value(0) == 1);
	REQUIRE((value(1) >> 32) == static_cast<uint64_t>(child));
	REQUIRE(ring->dropped() == 0);

	// 1) Wrap-around stale dead-PID safety, SIGKILL mid-write reclaim, and
	//    completed-event preservation on dead PID.
	pid_t dead = fork();
	REQUIRE(dead >= 0);
	if (dead == 0)
		_exit(0);
	REQUIRE(waitpid(dead, &status, 0) == dead);
	uint8_t dummy_regs[168]{};
	for (size_t i = 0; i < ring->capacity(); ++i) {
		REQUIRE(ring->try_push(prog_fd, dead, dead, 0, 0, 0, dummy_regs,
				       sizeof(dummy_regs), nullptr, 0));
		uint64_t pos = 0;
		auto *s = ring->peek_ready(pos);
		REQUIRE(s != nullptr);
		ring->finish_pop(pos);
	}
	// Slot 0 wrapped to pos == CAPACITY+1; finish_pop must have cleared pid,
	// so an in-flight writer before pid publish cannot be prematurely reclaimed.
	const uint64_t stuck_pos = ring->shard_head(0).fetch_add(1);
	auto &slot0 = ring->slot_at(stuck_pos);
	REQUIRE(slot0.pid.load() == 0);
	uint64_t out_pos = 0;
	REQUIRE(ring->peek_ready(out_pos) == nullptr);
	REQUIRE(ring->shard_tail(0).load() == stuck_pos);
	// Now simulate SIGKILL after writer published dead pid (seq still stuck_pos).
	slot0.pid.store(dead, std::memory_order_release);
	REQUIRE(ring->peek_ready(out_pos) == nullptr);
	REQUIRE(ring->shard_tail(0).load() == stuck_pos + 1);
	REQUIRE(slot0.pid.load() == 0);
	// Corrupt oversized lengths in SHM must be clamped safely on drain.
	REQUIRE(ring->try_push(prog_fd, dead, dead, 0, 0, 0, dummy_regs,
			       sizeof(dummy_regs), nullptr, 0));
	auto &slot1 = ring->slot_at(stuck_pos + 1);
	slot1.regs_len = 0x100000;
	slot1.stack_len = 0x100000;
	slot1.extra_len = 0x100000;
	slot1.chain_len = 0xFF;
	sampler.poll();
	REQUIRE(value(0) == 2);

	// 2) Collector reads target stack bytes via bpf_probe_read_user (112)
	//    directly from slot_stack, even when the target address is unmapped
	//    or the target process has already exited.
	auto mk = [](uint8_t c, uint8_t d, uint8_t s, int16_t o, int32_t i) {
		return ebpf_inst{ c, d, s, o, i };
	};
#if defined(__x86_64__)
	constexpr int16_t ctx_sp_off = 19 * 8;
#else
	constexpr int16_t ctx_sp_off = 31 * 8;
#endif
	int stack_map = bpftime_maps_create(
		-1, "oop_stack_map",
		{ .type = BPF_MAP_TYPE_ARRAY,
		  .key_size = 4,
		  .value_size = 8,
		  .max_ents = 3 });
	REQUIRE(stack_map >= 0);
	// r6 = ctx->sp; probe_read_user(&fp[-16], 8, r6 + 64) -> store rc in [0]
	// and read value in [1]; probe_write_user(0, &fp[-16], 8) -> store rc in [2].
	const std::vector<ebpf_inst> stack_prog = {
		mk(0x79, 6, 1, ctx_sp_off, 0),       // r6 = *(u64 *)(ctx + sp_off)
		mk(0x07, 6, 0, 0, 64),               // r6 += 64
		mk(0xb7, 0, 0, 0, 0),
		mk(0x7b, 10, 0, -16, 0),             // *(u64 *)(fp - 16) = 0
		mk(0xbf, 1, 10, 0, 0), mk(0x07, 1, 0, 0, -16),
		mk(0xb7, 2, 0, 0, 8),
		mk(0xbf, 3, 6, 0, 0),
		mk(0x85, 0, 0, 0, 112),              // bpf_probe_read_user
		mk(0xbf, 7, 0, 0, 0),                // r7 = read rc
		mk(0xb7, 1, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -16),
		mk(0xb7, 3, 0, 0, 8),
		mk(0x85, 0, 0, 0, 36),               // bpf_probe_write_user -> -EPERM
		mk(0xbf, 8, 0, 0, 0),                // r8 = write rc
		// map[0] = r7
		mk(0x62, 10, 0, -4, 0),
		mk(0x18, 1, 1, 0, stack_map), mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -4),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 1, 0),
		mk(0x7b, 0, 7, 0, 0),
		// map[1] = *(u64 *)(fp - 16)
		mk(0x62, 10, 0, -4, 1),
		mk(0x18, 1, 1, 0, stack_map), mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -4),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 2, 0),
		mk(0x79, 9, 10, -16, 0),
		mk(0x7b, 0, 9, 0, 0),
		// map[2] = r8
		mk(0x62, 10, 0, -4, 2),
		mk(0x18, 1, 1, 0, stack_map), mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -4),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 1, 0),
		mk(0x7b, 0, 8, 0, 0),
		mk(0xb7, 0, 0, 0, 0), mk(0x95, 0, 0, 0, 0),
	};
	int stack_prog_fd = bpftime_progs_create(
		-1, stack_prog.data(), stack_prog.size(), "oop_stack_read_prog",
		BPF_PROG_TYPE_KPROBE);
	REQUIRE(stack_prog_fd >= 0);
	// Unmapped synthetic user_sp proves the read comes strictly from slot_stack.
	const uint64_t synthetic_sp = 0x10000ULL;
	const uint64_t magic = 0xCAFEBABE12345678ULL;
	uint8_t stack_regs[bpftime::uprobe_oop_ring::MAX_REGS_BYTES]{};
	std::memcpy(stack_regs + ctx_sp_off, &synthetic_sp, sizeof(synthetic_sp));
	std::vector<uint8_t> snap(256, 0);
	std::memcpy(snap.data() + 64, &magic, sizeof(magic));
	REQUIRE(ring->try_push(stack_prog_fd, dead, dead, 0, 0, synthetic_sp,
			       stack_regs, sizeof(stack_regs), snap.data(),
			       snap.size()));
	sampler.poll();
	auto sval = [&](uint32_t k) {
		return *static_cast<const int64_t *>(
			bpftime_map_lookup_elem(stack_map, &k));
	};
	REQUIRE(sval(0) == 0);
	REQUIRE(static_cast<uint64_t>(sval(1)) == magic);
	REQUIRE(sval(2) == -EPERM);

	// Also verify a live preloaded child's captured stack snapshot is readable
	// on the collector after the child has exited (dead PID -> only slot_stack).
	bpf_link_create_args st_args{};
	st_args.prog_fd = stack_prog_fd;
	st_args.target_fd = bpftime_uprobe_create(
		-1, -1, libc.dli_fname,
		(uintptr_t)&getpgid - (uintptr_t)libc.dli_fbase, false, 0);
	st_args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	REQUIRE(bpftime_link_create(-1, &st_args) >= 0);
	uint64_t zero = 0;
	for (uint32_t k = 0; k < 3; ++k) {
		uint64_t sentinel = 12345;
		REQUIRE(bpftime_map_update_elem(stack_map, &k, &sentinel, 0) == 0);
	}
	(void)zero;
	REQUIRE(pipe(ctrl) == 0);
	const pid_t child2 = env.child = fork();
	REQUIRE(child2 >= 0);
	if (child2 == 0) {
		close(ctrl[1]);
		freopen("/dev/null", "w", stdout);
		setenv("LD_PRELOAD", BPFTIME_AGENT_LIBRARY, 1);
		execl(BPFTIME_AGENT_DLOPEN_HELPER, "helper", "/nonexistent",
		      std::to_string(ctrl[0]).c_str(), nullptr);
		_exit(127);
	}
	close(ctrl[0]);
	close(ctrl[1]);
	REQUIRE(waitpid(child2, &status, 0) == child2);
	env.child = -1;
	REQUIRE((WIFEXITED(status) && WEXITSTATUS(status) == 0));
	// Must NOT have run in-process (sentinel untouched before poll).
	REQUIRE(sval(0) == 12345);
	sampler.poll();
	REQUIRE(sval(0) == 0);
	REQUIRE(sval(2) == -EPERM);

	// 3) bpf_override_return (58) and bpf_set_retval (187) have no target call
	//    to change on the collector. They must fail with -EOPNOTSUPP instead
	//    of throwing, which would terminate the collector.
	int ret_map = bpftime_maps_create(
		-1, "oop_retval_map",
		{ .type = BPF_MAP_TYPE_ARRAY,
		  .key_size = 4,
		  .value_size = 8,
		  .max_ents = 2 });
	REQUIRE(ret_map >= 0);
	const std::vector<ebpf_inst> ret_prog = {
		mk(0xb7, 2, 0, 0, 0),
		mk(0x85, 0, 0, 0, 58),               // bpf_override_return(ctx, 0)
		mk(0xbf, 7, 0, 0, 0),
		mk(0xb7, 1, 0, 0, 0),
		mk(0x85, 0, 0, 0, 187),              // bpf_set_retval(0)
		mk(0xbf, 8, 0, 0, 0),
		// map[0] = r7
		mk(0x62, 10, 0, -4, 0),
		mk(0x18, 1, 1, 0, ret_map), mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -4),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 1, 0),
		mk(0x7b, 0, 7, 0, 0),
		// map[1] = r8
		mk(0x62, 10, 0, -4, 1),
		mk(0x18, 1, 1, 0, ret_map), mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -4),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 1, 0),
		mk(0x7b, 0, 8, 0, 0),
		mk(0xb7, 0, 0, 0, 0), mk(0x95, 0, 0, 0, 0),
	};
	int ret_prog_fd = bpftime_progs_create(
		-1, ret_prog.data(), ret_prog.size(), "oop_retval_prog",
		BPF_PROG_TYPE_KPROBE);
	REQUIRE(ret_prog_fd >= 0);
	REQUIRE(ring->try_push(ret_prog_fd, dead, dead, 0, 0, synthetic_sp,
			       stack_regs, sizeof(stack_regs), nullptr, 0));
	sampler.poll();
	auto rval = [&](uint32_t k) {
		return *static_cast<const int64_t *>(
			bpftime_map_lookup_elem(ret_map, &k));
	};
	REQUIRE(rval(0) == -EOPNOTSUPP);
	REQUIRE(rval(1) == -EOPNOTSUPP);
}

TEST_CASE("Software perf_event sampler honors configurable stack and ring sizes",
	  "[perf_event][software_perf_event]")
{
	struct env_guard {
		~env_guard()
		{
			unsetenv("BPFTIME_PERF_STACK_BYTES");
			unsetenv("BPFTIME_PERF_RING_PAGES");
		}
	} eg;
	using S = bpftime::software_perf_event_sampler;

	unsetenv("BPFTIME_PERF_STACK_BYTES");
	unsetenv("BPFTIME_PERF_RING_PAGES");
	REQUIRE(S::configured_stack_sample_bytes() == 8192);
	REQUIRE(S::configured_ring_data_pages(8192, 4096) == 16);

	// Validation, 8-byte alignment, clamping, power-of-two & auto-sizing.
	setenv("BPFTIME_PERF_STACK_BYTES", "24581", 1);
	REQUIRE(S::configured_stack_sample_bytes() == 24576);
	setenv("BPFTIME_PERF_STACK_BYTES", "128", 1);
	REQUIRE(S::configured_stack_sample_bytes() == 1024);
	setenv("BPFTIME_PERF_STACK_BYTES", "999999", 1);
	REQUIRE(S::configured_stack_sample_bytes() == 65528);
	setenv("BPFTIME_PERF_STACK_BYTES", "invalid", 1);
	REQUIRE(S::configured_stack_sample_bytes() == 8192);
	setenv("BPFTIME_PERF_STACK_BYTES", " -1", 1);
	REQUIRE(S::configured_stack_sample_bytes() == 8192);

	// Large stack must automatically raise ring pages above default 16.
	REQUIRE(S::configured_ring_data_pages(32768, 4096) == 32);
	REQUIRE(S::configured_ring_data_pages(65528, 4096) == 64);
	setenv("BPFTIME_PERF_RING_PAGES", "20", 1);
	REQUIRE(S::configured_ring_data_pages(8192, 4096) == 32);
	setenv("BPFTIME_PERF_RING_PAGES", "999999", 1);
	REQUIRE(S::configured_ring_data_pages(8192, 4096) == 1024);
	setenv("BPFTIME_PERF_RING_PAGES", "bogus", 1);
	REQUIRE(S::configured_ring_data_pages(8192, 4096) == 16);

	if (int64_t r = probe_unprivileged_perf_open(); r < 0)
		SKIP("Kernel denied unprivileged perf_event_open (errno=" +
		     std::to_string(-r) + ")");

	setenv("BPFTIME_PERF_STACK_BYTES", "32768", 1);
	setenv("BPFTIME_PERF_RING_PAGES", "64", 1);
	scoped_perf_shm env("SoftwarePerfConfigShm");
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		volatile uint64_t pad[2048]{};
		volatile uint64_t acc = 0;
		for (size_t i = 0; i < 2048; ++i)
			pad[i] = i;
		for (;;)
			acc = acc * 1664525ULL + pad[acc & 2047] + 1013904223ULL;
		_exit(0);
	}
	env.child = child;

	auto [map_fd, prog_fd] = create_counting_perf_prog("test_sw_perf_cfg");
	int pfd = bpftime_add_software_perf_event(0, 0, PERF_COUNT_SW_CPU_CLOCK);
	REQUIRE(pfd >= 0);
	REQUIRE(bpftime_configure_software_perf_event(pfd, 200, true, child,
						      true) == 0);
	REQUIRE(bpftime_attach_perf_to_bpf(pfd, prog_fd) >= 0);

	bpftime::software_perf_event_sampler sampler;
	const auto end = std::chrono::steady_clock::now() +
			 std::chrono::milliseconds(400);
	while (std::chrono::steady_clock::now() < end) {
		sampler.poll();
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}
	uint32_t k0 = 0;
	auto *cnt = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k0));
	REQUIRE(cnt != nullptr);
	REQUIRE(*cnt >= 5);
	REQUIRE(bpftime_perf_event_disable(pfd) == 0);
}

TEST_CASE("Out-of-process uprobe ring honors configurable capacity and stack bytes",
	  "[perf_event][software_perf_event]")
{
	struct env_guard {
		~env_guard()
		{
			unsetenv("BPFTIME_UPROBE_OUT_OF_PROCESS");
			unsetenv("BPFTIME_UPROBE_OOP_RING_CAPACITY");
			unsetenv("BPFTIME_UPROBE_OOP_STACK_BYTES");
			unsetenv("BPFTIME_UPROBE_OOP_WORKERS");
			unsetenv("BPFTIME_UPROBE_OOP_SPIN_US");
			unsetenv("BPFTIME_UPROBE_OOP_ADAPTIVE_STACK");
		}
	} eg;
	using R = bpftime::uprobe_oop_ring;

	unsetenv("BPFTIME_UPROBE_OOP_RING_CAPACITY");
	unsetenv("BPFTIME_UPROBE_OOP_STACK_BYTES");
	unsetenv("BPFTIME_UPROBE_OOP_WORKERS");
	unsetenv("BPFTIME_UPROBE_OOP_SPIN_US");
	unsetenv("BPFTIME_UPROBE_OOP_ADAPTIVE_STACK");
	REQUIRE(R::configured_capacity() == 1024);
	REQUIRE(R::configured_stack_bytes() == 8192);
	REQUIRE(R::configured_workers() == 4);
	REQUIRE(R::configured_spin_us() == 200);
	REQUIRE(R::configured_adaptive_stack());

	setenv("BPFTIME_UPROBE_OOP_WORKERS", "0", 1);
	REQUIRE(R::configured_workers() == 0);
	setenv("BPFTIME_UPROBE_OOP_WORKERS", "3", 1);
	REQUIRE(R::configured_workers() == 2);
	setenv("BPFTIME_UPROBE_OOP_WORKERS", "16", 1);
	REQUIRE(R::configured_workers() == 4);
	setenv("BPFTIME_UPROBE_OOP_WORKERS", "bad", 1);
	REQUIRE(R::configured_workers() == 4);

	setenv("BPFTIME_UPROBE_OOP_SPIN_US", "0", 1);
	REQUIRE(R::configured_spin_us() == 0);
	setenv("BPFTIME_UPROBE_OOP_SPIN_US", "999999", 1);
	REQUIRE(R::configured_spin_us() == 10000);
	setenv("BPFTIME_UPROBE_OOP_ADAPTIVE_STACK", "0", 1);
	REQUIRE_FALSE(R::configured_adaptive_stack());
	unsetenv("BPFTIME_UPROBE_OOP_ADAPTIVE_STACK");

	setenv("BPFTIME_UPROBE_OOP_RING_CAPACITY", "50", 1);
	REQUIRE(R::configured_capacity() == 64);
	setenv("BPFTIME_UPROBE_OOP_RING_CAPACITY", "4", 1);
	REQUIRE(R::configured_capacity() == 16);
	setenv("BPFTIME_UPROBE_OOP_RING_CAPACITY", "999999", 1);
	REQUIRE(R::configured_capacity() == 16384);
	setenv("BPFTIME_UPROBE_OOP_RING_CAPACITY", "bad", 1);
	REQUIRE(R::configured_capacity() == 1024);

	setenv("BPFTIME_UPROBE_OOP_STACK_BYTES", "24581", 1);
	REQUIRE(R::configured_stack_bytes() == 24576);
	setenv("BPFTIME_UPROBE_OOP_STACK_BYTES", "100", 1);
	REQUIRE(R::configured_stack_bytes() == 1024);
	setenv("BPFTIME_UPROBE_OOP_STACK_BYTES", "999999", 1);
	REQUIRE(R::configured_stack_bytes() == 65536);
	setenv("BPFTIME_UPROBE_OOP_STACK_BYTES", "0", 1);
	REQUIRE(R::configured_stack_bytes() == 0);
	setenv("BPFTIME_UPROBE_OOP_STACK_BYTES", "-4096", 1);
	REQUIRE(R::configured_stack_bytes() == 8192);

	// The ring adds to the configured segment size, capped at 10240 MiB,
	// and a configured size above the cap is kept as it is.
	const std::size_t ring_mb =
		(R::required_bytes(1024, 8192) + (2ULL << 20) - 1) >> 20;
	REQUIRE(R::shm_size_mb(50, 1024, 8192) == 50 + ring_mb);
	REQUIRE(R::shm_size_mb(10239, 1024, 8192) == 10240);
	REQUIRE(R::shm_size_mb(20480, 1024, 8192) == 20480);

	setenv("BPFTIME_UPROBE_OUT_OF_PROCESS", "1", 1);
	setenv("BPFTIME_UPROBE_OOP_RING_CAPACITY", "64", 1);
	setenv("BPFTIME_UPROBE_OOP_STACK_BYTES", "24576", 1);
	setenv("BPFTIME_UPROBE_OOP_WORKERS", "0", 1);
	scoped_perf_shm env("UprobeOopConfigShm");
	auto *ring = bpftime::shm_holder.global_shared_memory.get_uprobe_oop_ring();
	REQUIRE(ring != nullptr);
	REQUIRE(ring->capacity() == 64);
	REQUIRE(ring->max_stack_bytes() == 24576);

	std::vector<uint8_t> deep_stack(24576, 0xA5);
	const uint64_t deep_sentinel = 0xDEADBEEFCAFE1234ULL;
	std::memcpy(deep_stack.data() + 20000, &deep_sentinel, sizeof(deep_sentinel));
	uint8_t dummy_regs[bpftime::uprobe_oop_ring::MAX_REGS_BYTES]{};
	REQUIRE(ring->try_push(7, getpid(), 1, 0, 0, 0x7fff00000000ULL,
			       dummy_regs, sizeof(dummy_regs),
			       deep_stack.data(), deep_stack.size()));
	uint64_t pos = 0;
	auto *s = ring->peek_ready(pos);
	REQUIRE(s != nullptr);
	REQUIRE(s->stack_len == 24576);
	uint64_t got = 0;
	std::memcpy(&got, ring->slot_stack(pos) + 20000, sizeof(got));
	REQUIRE(got == deep_sentinel);
	ring->finish_pop(pos);

	for (size_t i = 0; i < 64; ++i) {
		REQUIRE(ring->try_push(7, getpid(), 1, 0, 0, 0, dummy_regs, 8,
				       nullptr, 0));
	}
	REQUIRE_FALSE(ring->try_push(7, getpid(), 1, 0, 0, 0, dummy_regs, 8,
				     nullptr, 0));
	REQUIRE(ring->dropped() == 1);
	for (size_t i = 0; i < 64; ++i) {
		REQUIRE(ring->peek_ready(pos) != nullptr);
		ring->finish_pop(pos);
	}

	// BPFTIME_UPROBE_OOP_STACK_BYTES=0 disables stack snapshots cleanly.
	{
		setenv("BPFTIME_UPROBE_OUT_OF_PROCESS", "1", 1);
		setenv("BPFTIME_UPROBE_OOP_RING_CAPACITY", "32", 1);
		setenv("BPFTIME_UPROBE_OOP_STACK_BYTES", "0", 1);
		scoped_perf_shm env0("UprobeOopZeroStackShm");
		auto *r0 = bpftime::shm_holder.global_shared_memory
				   .get_uprobe_oop_ring();
		REQUIRE(r0 != nullptr);
		REQUIRE(r0->capacity() == 32);
		REQUIRE(r0->max_stack_bytes() == 0);
		REQUIRE(r0->try_push(7, getpid(), 1, 0, 0, 0x7fff00000000ULL,
				     dummy_regs, 8, deep_stack.data(), 256));
		auto *s0 = r0->peek_ready(pos);
		REQUIRE(s0 != nullptr);
		REQUIRE(s0->stack_len == 0);
		REQUIRE(r0->slot_stack(pos) == nullptr);
		r0->finish_pop(pos);
	}
}

TEST_CASE("Out-of-process uprobe: PID-sharded workers, adaptive stack, and cache invalidation",
	  "[perf_event][software_perf_event]")
{
	struct env_guard {
		~env_guard()
		{
			unsetenv("BPFTIME_UPROBE_OUT_OF_PROCESS");
			unsetenv("BPFTIME_UPROBE_OOP_WORKERS");
			unsetenv("BPFTIME_UPROBE_OOP_SPIN_US");
			unsetenv("BPFTIME_UPROBE_OOP_ADAPTIVE_STACK");
		}
	} eg;

	// 1) Multi-process PID-sharded drain with 4 dedicated adaptive-spin workers.
	{
		setenv("BPFTIME_UPROBE_OUT_OF_PROCESS", "1", 1);
		setenv("BPFTIME_UPROBE_OOP_WORKERS", "4", 1);
		setenv("BPFTIME_UPROBE_OOP_SPIN_US", "200", 1);
		setenv("BPFTIME_UPROBE_OOP_ADAPTIVE_STACK", "1", 1);
		scoped_perf_shm env("UprobeOopShardedWorkersShm");
		auto *ring = bpftime::shm_holder.global_shared_memory
				     .get_uprobe_oop_ring();
		REQUIRE(ring != nullptr);
		REQUIRE(ring->active_shards() == 4);
		REQUIRE(ring->worker_count() == 4);
		REQUIRE(ring->shard_capacity() == ring->capacity() / 4);

		bpftime::runtime_config cfg;
		cfg.set_vm_name(DEFAULT_VM_NAME);
		bpftime::shm_holder.global_shared_memory.set_runtime_config(
			std::move(cfg));
		auto [map_fd, prog_fd] =
			create_counting_perf_prog("oop_mt_uprobe");
		Dl_info libc{};
		REQUIRE(dladdr(reinterpret_cast<void *>(&getpgid), &libc) != 0);
		bpf_link_create_args args{};
		args.prog_fd = prog_fd;
		args.target_fd = bpftime_uprobe_create(
			-1, -1, libc.dli_fname,
			(uintptr_t)&getpgid - (uintptr_t)libc.dli_fbase, false,
			0);
		args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
		REQUIRE(bpftime_link_create(-1, &args) >= 0);

		bpftime::software_perf_event_sampler sampler;
		sampler.poll(); // starts the 4 adaptive-spin worker threads

		constexpr int kChildren = 8;
		std::vector<pid_t> pids;
		for (int i = 0; i < kChildren; ++i) {
			int ctrl[2];
			REQUIRE(pipe(ctrl) == 0);
			pid_t c = fork();
			REQUIRE(c >= 0);
			if (c == 0) {
				close(ctrl[1]);
				freopen("/dev/null", "w", stdout);
				setenv("LD_PRELOAD", BPFTIME_AGENT_LIBRARY, 1);
				execl(BPFTIME_AGENT_DLOPEN_HELPER, "helper",
				      "/nonexistent",
				      std::to_string(ctrl[0]).c_str(), nullptr);
				_exit(127);
			}
			close(ctrl[0]);
			close(ctrl[1]);
			pids.push_back(c);
		}
		for (pid_t c : pids) {
			int st = 0;
			REQUIRE(waitpid(c, &st, 0) == c);
			REQUIRE((WIFEXITED(st) && WEXITSTATUS(st) == 0));
		}

		auto count = [&]() {
			uint32_t k0 = 0;
			return *static_cast<const uint64_t *>(
				bpftime_map_lookup_elem(map_fd, &k0));
		};
		const auto deadline = std::chrono::steady_clock::now() +
				      std::chrono::seconds(3);
		while (count() < static_cast<uint64_t>(kChildren) &&
		       std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(
				std::chrono::milliseconds(5));
		}
		REQUIRE(count() == static_cast<uint64_t>(kChildren));
		REQUIRE(ring->dropped() == 0);
		// Stack-free counter program must shrink adaptive stack hint to 0 B.
		REQUIRE(ring->hint_stack_limit(prog_fd, 0) == 0);

		// A subsequent real preloaded child must now copy 0 stack bytes.
		const uint64_t zero_before = ring->zero_stack_pushed();
		int ctrl2[2];
		REQUIRE(pipe(ctrl2) == 0);
		pid_t c_after = fork();
		REQUIRE(c_after >= 0);
		if (c_after == 0) {
			close(ctrl2[1]);
			freopen("/dev/null", "w", stdout);
			setenv("LD_PRELOAD", BPFTIME_AGENT_LIBRARY, 1);
			execl(BPFTIME_AGENT_DLOPEN_HELPER, "helper",
			      "/nonexistent",
			      std::to_string(ctrl2[0]).c_str(), nullptr);
			_exit(127);
		}
		close(ctrl2[0]);
		close(ctrl2[1]);
		int st_after = 0;
		REQUIRE(waitpid(c_after, &st_after, 0) == c_after);
		REQUIRE((WIFEXITED(st_after) && WEXITSTATUS(st_after) == 0));
		const auto dl2 = std::chrono::steady_clock::now() +
				 std::chrono::seconds(3);
		while (count() < static_cast<uint64_t>(kChildren + 1) &&
		       std::chrono::steady_clock::now() < dl2) {
			std::this_thread::sleep_for(
				std::chrono::milliseconds(5));
		}
		REQUIRE(count() == static_cast<uint64_t>(kChildren + 1));
		REQUIRE(ring->zero_stack_pushed() > zero_before);

		// Explicit SHM destruction while OOP workers are running must
		// cleanly join the workers via the pre-destroy hook before unmap.
		bpftime_destroy_global_shm();
		REQUIRE_FALSE(bpftime_global_shm_is_initialized());
	}

	// 2) Per-event collector read-ahead cache invalidation across mutated
	//    target memory.
	{
		setenv("BPFTIME_UPROBE_OUT_OF_PROCESS", "1", 1);
		setenv("BPFTIME_UPROBE_OOP_WORKERS", "0", 1);
		setenv("BPFTIME_UPROBE_OOP_ADAPTIVE_STACK", "1", 1);
		scoped_perf_shm env("UprobeOopReadCacheShm");
		auto *ring = bpftime::shm_holder.global_shared_memory
				     .get_uprobe_oop_ring();
		REQUIRE(ring != nullptr);
		bpftime::runtime_config cfg;
		cfg.set_vm_name(DEFAULT_VM_NAME);
		bpftime::shm_holder.global_shared_memory.set_runtime_config(
			std::move(cfg));

		auto mk = [](uint8_t c, uint8_t d, uint8_t s, int16_t o,
			     int32_t i) {
			return ebpf_inst{ c, d, s, o, i };
		};
		auto mutable_word =
			std::make_unique<uint64_t>(0xAAAABBBBCCCCDDDDULL);
		int out_map = bpftime_maps_create(
			-1, "oop_cache_map",
			{ .type = BPF_MAP_TYPE_ARRAY,
			  .key_size = 4,
			  .value_size = 8,
			  .max_ents = 1 });
		REQUIRE(out_map >= 0);

		// Program receives ctx[0]=&mutable_word, calls probe_read_user
		// twice (same 512 B cache window) and writes the result to map[0].
		const std::vector<ebpf_inst> read_prog = {
			mk(0x79, 6, 1, 0, 0),
			mk(0xbf, 1, 10, 0, 0), mk(0x07, 1, 0, 0, -8),
			mk(0xb7, 2, 0, 0, 8), mk(0xbf, 3, 6, 0, 0),
			mk(0x85, 0, 0, 0, 112),
			mk(0xbf, 1, 10, 0, 0), mk(0x07, 1, 0, 0, -16),
			mk(0xb7, 2, 0, 0, 8), mk(0xbf, 3, 6, 0, 0),
			mk(0x85, 0, 0, 0, 112),
			mk(0x62, 10, 0, -20, 0),
			mk(0x18, 1, 1, 0, out_map), mk(0x00, 0, 0, 0, 0),
			mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -20),
			mk(0x85, 0, 0, 0, 1),
			mk(0x15, 0, 0, 2, 0),
			mk(0x79, 2, 10, -16, 0), mk(0x7b, 0, 2, 0, 0),
			mk(0xb7, 0, 0, 0, 0), mk(0x95, 0, 0, 0, 0),
		};
		int read_prog_fd = bpftime_progs_create(
			-1, read_prog.data(), read_prog.size(),
			"oop_cache_prog", BPF_PROG_TYPE_KPROBE);
		REQUIRE(read_prog_fd >= 0);

		uint64_t ctx_regs[2]{ reinterpret_cast<uint64_t>(
					      mutable_word.get()),
				      0 };
		const int my_pid = getpid();
		bpftime::software_perf_event_sampler sampler;

		auto mval = [&]() {
			uint32_t k0 = 0;
			return *static_cast<const uint64_t *>(
				bpftime_map_lookup_elem(out_map, &k0));
		};

		REQUIRE(ring->try_push(read_prog_fd, my_pid, my_pid, 77, 0, 0,
				       ctx_regs, sizeof(ctx_regs), nullptr, 0));
		sampler.poll();
		REQUIRE(mval() == 0xAAAABBBBCCCCDDDDULL);

		*mutable_word = 0x123456789ABCDEF0ULL;
		REQUIRE(ring->try_push(read_prog_fd, my_pid, my_pid, 77, 0, 0,
				       ctx_regs, sizeof(ctx_regs), nullptr, 0));
		sampler.poll();
		REQUIRE(mval() == 0x123456789ABCDEF0ULL);
	}
}

TEST_CASE("Out-of-process uprobe workers: a forked collector child exits cleanly",
	  "[perf_event][software_perf_event]")
{
	struct env_guard {
		~env_guard()
		{
			unsetenv("BPFTIME_UPROBE_OUT_OF_PROCESS");
			unsetenv("BPFTIME_UPROBE_OOP_WORKERS");
		}
	} eg;
	setenv("BPFTIME_UPROBE_OUT_OF_PROCESS", "1", 1);
	setenv("BPFTIME_UPROBE_OOP_WORKERS", "2", 1);
	scoped_perf_shm env("UprobeOopForkedCollectorShm");
	REQUIRE(bpftime::shm_holder.global_shared_memory.get_uprobe_oop_ring() !=
		nullptr);
	bpftime::software_perf_event_sampler sampler;
	sampler.poll(); // starts the worker threads in this process

	pid_t c = fork();
	REQUIRE(c >= 0);
	if (c == 0) {
		// The parent's workers do not exist here. Draining must start
		// this process's own workers, and tearing the sampler down must
		// not destroy the parent's joinable std::thread copies.
		sampler.poll();
		sampler.~software_perf_event_sampler();
		_exit(0);
	}
	int status = 0;
	REQUIRE(waitpid(c, &status, 0) == c);
	INFO("child status " << status);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("Out-of-process uprobe: opt-in TLS pointer-chain extra slab snapshot",
	  "[perf_event][software_perf_event]")
{
	struct env_guard {
		~env_guard()
		{
			unsetenv("BPFTIME_UPROBE_OUT_OF_PROCESS");
			unsetenv("BPFTIME_UPROBE_OOP_WORKERS");
			unsetenv("BPFTIME_UPROBE_OOP_EXTRA_CHAIN");
		}
	} eg;

	unsetenv("BPFTIME_UPROBE_OOP_EXTRA_CHAIN");
	REQUIRE_FALSE(bpftime::uprobe_oop_ring::configured_extra_chain());

	setenv("BPFTIME_UPROBE_OUT_OF_PROCESS", "1", 1);
	setenv("BPFTIME_UPROBE_OOP_WORKERS", "0", 1);
	setenv("BPFTIME_UPROBE_OOP_EXTRA_CHAIN", "1", 1);
	REQUIRE(bpftime::uprobe_oop_ring::configured_extra_chain());

	scoped_perf_shm env("UprobeOopExtraChainShm");
	auto *ring =
		bpftime::shm_holder.global_shared_memory.get_uprobe_oop_ring();
	REQUIRE(ring != nullptr);
	REQUIRE(ring->extra_chain_enabled());
	bpftime::runtime_config cfg;
	cfg.set_vm_name(DEFAULT_VM_NAME);
	bpftime::shm_holder.global_shared_memory.set_runtime_config(
		std::move(cfg));

	auto mk = [](uint8_t c, uint8_t d, uint8_t s, int16_t o, int32_t i) {
		return ebpf_inst{ c, d, s, o, i };
	};
	// Place synthetic TLS, mid_node, and frame arena >= 16 KiB apart so
	// allocator locality never places mid_node inside [fsbase-4096, fsbase+4096].
	std::vector<uint64_t> backing(8192, 0);
	uint64_t *tls_block = &backing[0];
	struct mid_node {
		uint64_t pad0 = 0;
		uint64_t pad1 = 0;
		uint64_t frame_anchor = 0;
	};
	auto *mid = reinterpret_cast<mid_node *>(&backing[2048]);
	uint64_t *arena = &backing[4096];
	uint64_t *anchor = &arena[16];
	anchor[0] = 0x1111222233334444ULL;
	anchor[-8] = 0x5555666677778888ULL;
	mid->frame_anchor = reinterpret_cast<uint64_t>(anchor);
	tls_block[4] = reinterpret_cast<uint64_t>(mid);
	const uint64_t fake_fsbase = reinterpret_cast<uint64_t>(tls_block);
	uint64_t *mutable_word = &backing[6144];
	*mutable_word = 0xAAAABBBBCCCCDDDDULL;

	int out_map = bpftime_maps_create(
		-1, "oop_chain_map",
		{ .type = BPF_MAP_TYPE_ARRAY,
		  .key_size = 4,
		  .value_size = 8,
		  .max_ents = 3 });
	REQUIRE(out_map >= 0);

	const std::vector<ebpf_inst> chain_prog = {
		mk(0x79, 6, 1, 0, 0),
		mk(0x79, 7, 1, 8, 0),
		mk(0xbf, 1, 10, 0, 0), mk(0x07, 1, 0, 0, -8),
		mk(0xb7, 2, 0, 0, 8), mk(0xbf, 3, 6, 0, 0),
		mk(0x85, 0, 0, 0, 112),
		mk(0x79, 8, 10, -8, 0), mk(0x07, 8, 0, 0, 16),
		mk(0xbf, 1, 10, 0, 0), mk(0x07, 1, 0, 0, -16),
		mk(0xb7, 2, 0, 0, 8), mk(0xbf, 3, 8, 0, 0),
		mk(0x85, 0, 0, 0, 112),
		mk(0x79, 9, 10, -16, 0),
		mk(0xbf, 1, 10, 0, 0), mk(0x07, 1, 0, 0, -24),
		mk(0xb7, 2, 0, 0, 8), mk(0xbf, 3, 9, 0, 0),
		mk(0x85, 0, 0, 0, 112),
		mk(0xbf, 3, 9, 0, 0), mk(0x07, 3, 0, 0, -64),
		mk(0xbf, 1, 10, 0, 0), mk(0x07, 1, 0, 0, -32),
		mk(0xb7, 2, 0, 0, 8),
		mk(0x85, 0, 0, 0, 112),
		mk(0xbf, 1, 10, 0, 0), mk(0x07, 1, 0, 0, -40),
		mk(0xb7, 2, 0, 0, 8), mk(0xbf, 3, 7, 0, 0),
		mk(0x85, 0, 0, 0, 112),
		mk(0x62, 10, 0, -44, 0),
		mk(0x18, 1, 1, 0, out_map), mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -44),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 2, 0),
		mk(0x79, 2, 10, -24, 0), mk(0x7b, 0, 2, 0, 0),
		mk(0x62, 10, 0, -44, 1),
		mk(0x18, 1, 1, 0, out_map), mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -44),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 2, 0),
		mk(0x79, 2, 10, -32, 0), mk(0x7b, 0, 2, 0, 0),
		mk(0x62, 10, 0, -44, 2),
		mk(0x18, 1, 1, 0, out_map), mk(0x00, 0, 0, 0, 0),
		mk(0xbf, 2, 10, 0, 0), mk(0x07, 2, 0, 0, -44),
		mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 2, 0),
		mk(0x79, 2, 10, -40, 0), mk(0x7b, 0, 2, 0, 0),
		mk(0xb7, 0, 0, 0, 0), mk(0x95, 0, 0, 0, 0),
	};
	int chain_prog_fd = bpftime_progs_create(
		-1, chain_prog.data(), chain_prog.size(), "oop_chain_prog",
		BPF_PROG_TYPE_KPROBE);
	REQUIRE(chain_prog_fd >= 0);

	uint64_t ctx_regs[4]{ fake_fsbase + 32,
			      reinterpret_cast<uint64_t>(mutable_word), 0, 0 };
	const int my_pid = getpid();
	bpftime::software_perf_event_sampler sampler;

	// Event 1: collector runs via process_vm_readv and auto-learns
	// the 2-hop TLS chain (off[0]=32, off[1]=16) around anchor.
	REQUIRE(ring->try_push(chain_prog_fd, my_pid, my_pid, 77, fake_fsbase,
			       0, ctx_regs, sizeof(ctx_regs), nullptr, 0));
	sampler.poll();

	auto mval = [&](uint32_t k) {
		return *static_cast<const uint64_t *>(
			bpftime_map_lookup_elem(out_map, &k));
	};
	REQUIRE(mval(0) == 0x1111222233334444ULL);
	REQUIRE(mval(1) == 0x5555666677778888ULL);
	REQUIRE(mval(2) == 0xAAAABBBBCCCCDDDDULL);

	bpftime::uprobe_oop_ring::extra_chain_hint_data learned{};
	REQUIRE(ring->get_extra_chain_hint(chain_prog_fd, my_pid, learned));
	REQUIRE(learned.depth == 2);
	REQUIRE(learned.off[0] == 32);
	REQUIRE(learned.off[1] == 16);
	REQUIRE_FALSE(ring->record_extra_chain_hint(
		chain_prog_fd, my_pid, learned.depth, learned.off,
		learned.back_bytes, learned.fwd_bytes));

	// Event 2: push with frozen chain + extra slab, then clobber before drain.
	const uint64_t c_addr[2] = { fake_fsbase + 32,
				     reinterpret_cast<uint64_t>(mid) + 16 };
	const uint64_t c_val[2] = { reinterpret_cast<uint64_t>(mid),
				    reinterpret_cast<uint64_t>(anchor) };
	REQUIRE(ring->try_push(chain_prog_fd, my_pid, my_pid, 77, fake_fsbase,
			       0, ctx_regs, sizeof(ctx_regs), nullptr, 0,
			       reinterpret_cast<uint64_t>(arena),
			       reinterpret_cast<uint64_t>(anchor), arena,
			       32 * sizeof(uint64_t), 2, c_addr, c_val));
	tls_block[4] = 0;
	mid->frame_anchor = 0;
	anchor[0] = 0xDEADBEEFDEADBEEFULL;
	anchor[-8] = 0xDEADBEEFDEADBEEFULL;
	*mutable_word = 0x123456789ABCDEF0ULL;

	sampler.poll();
	REQUIRE(mval(0) == 0x1111222233334444ULL);
	REQUIRE(mval(1) == 0x5555666677778888ULL);
	REQUIRE(mval(2) == 0x123456789ABCDEF0ULL);

	// Event 3: safe_extra_copy must never fault when requested extra
	// window straddles PROT_NONE guard pages on both sides, and must
	// freeze the live anchor page before munmap.
	auto *guarded = static_cast<uint8_t *>(
		::mmap(nullptr, 3 * 4096, PROT_READ | PROT_WRITE,
		       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
	REQUIRE(guarded != MAP_FAILED);
	REQUIRE(::mprotect(guarded, 4096, PROT_NONE) == 0);
	REQUIRE(::mprotect(guarded + 2 * 4096, 4096, PROT_NONE) == 0);
	auto *anchor2 = reinterpret_cast<uint64_t *>(guarded + 4096 + 128);
	anchor2[0] = 0x2222333344445555ULL;
	anchor2[-8] = 0x6666777788889999ULL;
	const uint64_t c_val2[2] = { reinterpret_cast<uint64_t>(mid),
				     reinterpret_cast<uint64_t>(anchor2) };
	const uint64_t bad_lo = reinterpret_cast<uint64_t>(anchor2) - 2048;
	bool denied = false;
	REQUIRE(ring->try_push(chain_prog_fd, my_pid, my_pid, 77, fake_fsbase,
			       0, ctx_regs, sizeof(ctx_regs), nullptr, 0,
			       bad_lo, reinterpret_cast<uint64_t>(anchor2),
			       nullptr, 2048 + 4096, 2, c_addr, c_val2,
			       /*safe_extra_copy=*/true, &denied));
	REQUIRE_FALSE(denied);
	REQUIRE(::munmap(guarded, 3 * 4096) == 0);
	*mutable_word = 0xFEDCBA9876543210ULL;

	sampler.poll();
	REQUIRE(mval(0) == 0x2222333344445555ULL);
	REQUIRE(mval(1) == 0x6666777788889999ULL);
	REQUIRE(mval(2) == 0xFEDCBA9876543210ULL);
}
#endif
