#include "catch2/catch_test_macros.hpp"

#include "handler/perf_event_handler.hpp"
#include "bpftime_shm.hpp"
#include "bpf_attach_ctx.hpp"
#include "common_def.hpp"
#if defined(__linux__)
#include <csignal>
#include <sys/wait.h>
#endif
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include "perf_event_sampler.hpp"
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
#if BPFTIME_BUILD_WITH_LIBBPF
#include <bpf/bpf.h>
#include <bpf/btf.h>
#endif
#include "syscall_context.hpp"
#include "bpf_iter_task.hpp"
#include <sys/mman.h>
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
	}

	uint32_t payload = 42;
	const auto ret =
		bpf_perf_event_output(0, map_fd, 0,
				      reinterpret_cast<uint64_t>(&payload),
				      sizeof(payload));
	cpu_set_t after;
	REQUIRE(sched_getaffinity(0, sizeof(after), &after) == 0);
	CHECK(ret == expected_ret);
	// The helper must not touch scheduler state at all: the mask set by the
	// test itself stays identical on every success and error path.
	CHECK(CPU_EQUAL(&before, &after));
}

#if BPFTIME_BUILD_WITH_LIBBPF
TEST_CASE("Shared perf output reports a failed output as -1 with its errno",
	  "[perf_event][kernel_user]")
{
	// With BPF privileges the map is backed by a real kernel perf event
	// array; without them it is created without a user ringbuf. The size
	// check fails before either is used.
	LIBBPF_OPTS(bpf_map_create_opts, opts);
	const int kernel_fd = bpf_map_create(BPF_MAP_TYPE_PERF_EVENT_ARRAY,
					     "errno_perf", 4, 4, 1, &opts);
	bpf_map_info info{};
	uint32_t info_len = sizeof(info);
	if (kernel_fd >= 0)
		REQUIRE(bpf_obj_get_info_by_fd(kernel_fd, &info, &info_len) ==
			0);
	const char *old_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	struct cleanup {
		bool had_name;
		std::string old_name;
		int kernel_fd;
		int map_fd = -1;
		~cleanup()
		{
			if (map_fd >= 0)
				bpftime_close(map_fd);
			if (kernel_fd >= 0)
				close(kernel_fd);
			bpftime_destroy_global_shm();
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
			if (had_name)
				setenv("BPFTIME_GLOBAL_SHM_NAME",
				       old_name.c_str(), 1);
			else
				unsetenv("BPFTIME_GLOBAL_SHM_NAME");
		}
	} cleanup{ old_name != nullptr, old_name ? old_name : "", kernel_fd };
	const std::string name =
		"SharedPerfErrnoTestShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1) == 0);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	bpftime::bpf_map_attr attr;
	attr.type = (int)bpftime::bpf_map_type::
		BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY;
	attr.key_size = 4;
	attr.value_size = 4;
	attr.max_ents = 1;
	attr.kernel_bpf_map_id = info.id;
	cleanup.map_fd = bpftime_maps_create(-1, "errno_perf", attr);
	REQUIRE(cleanup.map_fd >= 0);

	// A record is limited to 448 bytes.
	std::array<uint8_t, 449> payload{};
	errno = 0;
	CHECK(bpftime_shared_perf_event_output(cleanup.map_fd, payload.data(),
					       payload.size()) == -1);
	CHECK(errno == E2BIG);
	// A map whose kernel side cannot be resolved (map id 0 never exists)
	// reports -1/EPERM on output instead of throwing, with or without
	// privileges.
	attr.kernel_bpf_map_id = 0;
	const int broken_fd = bpftime_maps_create(-1, "errno_perf_bad", attr);
	REQUIRE(broken_fd >= 0);
	errno = 0;
	CHECK(bpftime_shared_perf_event_output(broken_fd, payload.data(), 16) ==
	      -1);
	CHECK(errno == EPERM);
	bpftime_close(broken_fd);
	close(broken_fd);
}
#endif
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

TEST_CASE("Software perf event direct buffer serializes concurrent producers non-blockingly",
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
	const uint64_t skips_before = bpftime::get_shm_trylock_skip_count();
	std::atomic<bool> start{ false };
	std::atomic<int> accepted_count{ 0 };
	std::atomic<int> busy_count{ 0 };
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
				errno = 0;
				const int ret = perf->output_data(
					&payload, sizeof(payload));
				if (ret == 0) {
					accepted_count.fetch_add(
						1, std::memory_order_relaxed);
				} else if (ret == -1 && errno == EBUSY) {
					busy_count.fetch_add(
						1, std::memory_order_relaxed);
				} else {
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
	const int accepted = accepted_count.load(std::memory_order_acquire);
	const int busy = busy_count.load(std::memory_order_acquire);
	REQUIRE(accepted > 0);
	REQUIRE(accepted + busy == producer_count * events_per_producer);
	REQUIRE(bpftime::get_shm_trylock_skip_count() - skips_before ==
		static_cast<uint64_t>(busy));

	REQUIRE(perf->has_data());

	auto *header = (perf_event_mmap_page *)raw_buffer;
	auto *base = (uint8_t *)raw_buffer + getpagesize();
	uint64_t tail = header->data_tail;
	uint64_t head = header->data_head;
	REQUIRE(head > tail);

	std::vector<int> seen(producer_count * events_per_producer, 0);
	int record_count = 0;
	uint64_t lost_reported = 0;
	while (tail < head) {
		perf_event_header record_header;
		copy_from_perf_ring(base, ring_size, tail, &record_header,
				    sizeof(record_header));
		if (record_header.type == PERF_RECORD_LOST) {
			bpftime::perf_sample_lost lost_rec;
			REQUIRE(record_header.size == sizeof(lost_rec));
			copy_from_perf_ring(base, ring_size, tail, &lost_rec,
					    sizeof(lost_rec));
			REQUIRE(lost_rec.lost > 0);
			lost_reported += lost_rec.lost;
			tail += record_header.size;
			continue;
		}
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

	REQUIRE(record_count == accepted);
	REQUIRE(lost_reported + perf->pending_lost_records() ==
		static_cast<uint64_t>(busy));
	for (int count : seen) {
		REQUIRE(count <= 1);
	}

	constexpr size_t max_payload_size =
		std::numeric_limits<uint16_t>::max() -
		sizeof(bpftime::perf_sample_raw) - (sizeof(uint64_t) - 1);
	std::vector<uint8_t> boundary_payload(max_payload_size + 1);
	const uint64_t head_before_boundary = header->data_head;
	const uint64_t pending_before_boundary = perf->pending_lost_records();
	REQUIRE(perf->output_data(boundary_payload.data(), max_payload_size) ==
		0);
	REQUIRE(perf->has_data());
	REQUIRE(perf->pending_lost_records() == 0);
	const size_t lost_bytes =
		pending_before_boundary > 0 ? sizeof(bpftime::perf_sample_lost) :
					      0;
	REQUIRE(header->data_head - head_before_boundary ==
		lost_bytes + aligned_perf_record_size(max_payload_size));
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
	int err = 0;
	errno = EDOM;
	REQUIRE(perf->ensure_mmap_buffer(getpagesize() + ring_size, &err) ==
		nullptr);
	REQUIRE(err == -ENOMEM);
	REQUIRE(errno == EDOM);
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
		  .max_ents = 4 });
	REQUIRE(map_fd >= 0);
	auto mk = [](uint8_t c, uint8_t d, uint8_t s, int16_t o, int32_t i) {
		return ebpf_inst{ c, d, s, o, i };
	};
	const std::vector<ebpf_inst> prog = {
		mk(0x85, 0, 0, 0, 14),  mk(0xbf, 6, 0, 0, 0),
		mk(0x85, 0, 0, 0, 5),   mk(0xbf, 7, 0, 0, 0),
		mk(0x62, 10, 0, -4, 0), mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),   mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),  mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 3, 0),   mk(0x79, 3, 0, 0, 0),
		mk(0x07, 3, 0, 0, 1),   mk(0x7b, 0, 3, 0, 0),
		mk(0x62, 10, 0, -4, 1), mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),   mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),  mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 1, 0),   mk(0x7b, 0, 6, 0, 0),
		mk(0x62, 10, 0, -4, 2), mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),   mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),  mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 3, 0),   mk(0x79, 3, 0, 0, 0),
		mk(0x55, 3, 0, 1, 0),   mk(0x7b, 0, 7, 0, 0),
		mk(0x62, 10, 0, -4, 3), mk(0x18, 1, 1, 0, map_fd),
		mk(0x00, 0, 0, 0, 0),   mk(0xbf, 2, 10, 0, 0),
		mk(0x07, 2, 0, 0, -4),  mk(0x85, 0, 0, 0, 1),
		mk(0x15, 0, 0, 1, 0),   mk(0x7b, 0, 7, 0, 0),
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

TEST_CASE("Software perf_event sampler propagates kernel PERF_SAMPLE_TIME to bpf_ktime_get_ns",
	  "[perf_event][software_perf_event]")
{
	if (int64_t r = probe_unprivileged_perf_open(); r < 0)
		SKIP("Kernel denied unprivileged perf_event_open (errno=" +
		     std::to_string(-r) + ")");

	scoped_perf_shm env("SoftwarePerfSampleTimeShm");
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		volatile uint64_t acc = 0;
		for (;;)
			acc = acc * 1664525ULL + 1013904223ULL;
		_exit(0);
	}
	env.child = child;

	auto [map_fd, prog_fd] = create_counting_perf_prog("test_sw_perf_ts");
	int pfd = bpftime_add_software_perf_event(0, 0, PERF_COUNT_SW_CPU_CLOCK);
	REQUIRE(pfd >= 0);
	REQUIRE(bpftime_configure_software_perf_event(pfd, 200, true, child,
						      true) == 0);
	REQUIRE(bpftime_attach_perf_to_bpf(pfd, prog_fd) >= 0);

	bpftime::software_perf_event_sampler sampler;
	sampler.poll(); // attach perf_event fd for child
	std::this_thread::sleep_for(std::chrono::milliseconds(150));

	struct timespec ts {};
	REQUIRE(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
	const uint64_t before_poll_ns =
		static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
		static_cast<uint64_t>(ts.tv_nsec);
	sampler.poll(); // drain accumulated batch in one poll

	uint32_t k0 = 0, k2 = 2, k3 = 3;
	auto *cnt = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k0));
	auto *first_ts = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k2));
	auto *last_ts = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(map_fd, &k3));
	REQUIRE(cnt != nullptr);
	REQUIRE(first_ts != nullptr);
	REQUIRE(last_ts != nullptr);
	REQUIRE(*cnt >= 4);
	REQUIRE(*first_ts > 0);
	REQUIRE(*first_ts < before_poll_ns);
	REQUIRE(*last_ts > *first_ts);
	REQUIRE(*last_ts - *first_ts >= 5000000ULL);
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
	// On 64 KiB page-size hosts (e.g., ARM64 64K kernels), keep the default
	// ring to 1 data page (64 KiB data, 128 KiB total mmap) so it stays below
	// Linux's default 516 KiB kernel.perf_event_mlock_kb limit.
	REQUIRE(S::configured_ring_data_pages(8192, 65536) == 1);
	REQUIRE(S::configured_ring_data_pages(65528, 65536) == 4);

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
	// Verify poll() drains ready samples inside the 5ms spec-scan throttle window.
	bool drained_within_window = false;
	for (int attempt = 0; attempt < 20 && !drained_within_window; ++attempt) {
		std::this_thread::sleep_for(std::chrono::milliseconds(6));
		sampler.poll();
		const uint64_t before = *cnt;
		// Wait 2ms (< 5ms spec-scan throttle) and verify poll() still drains.
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
		sampler.poll();
		if (*cnt > before) {
			drained_within_window = true;
		}
	}
	REQUIRE(drained_within_window);
	REQUIRE(bpftime_perf_event_disable(pfd) == 0);
}
#endif

#if defined(__linux__)
TEST_CASE("Software perf buffers support native shared-memory mmap",
			"[perf_event][mmap]")
{
	using namespace boost::interprocess;
	const std::string name = "PerfNativeMapping-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	managed_shared_memory memory(create_only, name.c_str(), 256 * 1024);
	const size_t page = getpagesize();
	bpftime::software_perf_event_buffer buffer(page, memory.get_segment_manager());
	REQUIRE(buffer.mmap_size() == 0);
	auto *data = static_cast<uint8_t *>(buffer.ensure_mmap_buffer(3 * page));
	REQUIRE(data != nullptr);
	REQUIRE(reinterpret_cast<uintptr_t>(data) % page == 0);
	const auto offset = data - static_cast<uint8_t *>(memory.get_address());
	shared_memory_object object(open_only, name.c_str(), read_write);
	mapped_region alias(object, read_write, offset, 3 * page);
	auto &header = *static_cast<perf_event_mmap_page *>(alias.get_address());
	buffer.get_header_ref().data_head = 99;
	REQUIRE(header.data_head == 99);
	header.data_tail = 77;
	REQUIRE(buffer.get_header_ref().data_tail == 77);
	data[page] = 0x35;
	// Once mapped, refusing to grow preserves the live consumer mapping.
	int err = 0;
	errno = EDOM;
	REQUIRE(buffer.ensure_mmap_buffer(5 * page, &err) == nullptr);
	REQUIRE(err == -EINVAL);
	REQUIRE(errno == EDOM);
	REQUIRE(buffer.ensure_mmap_buffer(3 * page) == data);
	REQUIRE(buffer.mmap_size() == 2 * page);
	REQUIRE(buffer.get_header_ref().data_head == 99);
	REQUIRE(buffer.get_header_ref().data_tail == 77);
	REQUIRE(data[page] == 0x35);
}

TEST_CASE("Software perf event skips held lock, writes across fork, and recovers EOWNERDEAD",
	  "[perf_event][software_perf_event]")
{
	const std::string name =
		"PerfDirectLockTestShm-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(),
		4 * 1024 * 1024);
	auto *perf = shm.construct<bpftime::software_perf_event_data>("perf")(
		0, 0, 0, shm);
	REQUIRE(perf != nullptr);
	const size_t ring_size = 64 * 1024;
	void *raw = perf->ensure_mmap_buffer(getpagesize() + ring_size);
	REQUIRE(raw != nullptr);

	// 1. Contended write_lock must return -1/EBUSY, count skip + lost_records.
	REQUIRE(perf->write_lock.lock("test-hold"));
	const uint64_t skips_before = bpftime::get_shm_trylock_skip_count();
	event_payload skipped{ 0, 0 };
	errno = 0;
	REQUIRE(perf->output_data(&skipped, sizeof(skipped)) == -1);
	REQUIRE(errno == EBUSY);
	REQUIRE(bpftime::get_shm_trylock_skip_count() == skips_before + 1);
	REQUIRE(perf->pending_lost_records() == 1);
	perf->write_lock.unlock();

	// 2. Parent and forked child write directly; first write emits PERF_RECORD_LOST.
	event_payload p1{ 1, 10 };
	REQUIRE(perf->output_data(&p1, sizeof(p1)) == 0);
	REQUIRE(perf->pending_lost_records() == 0);
	pid_t writer = fork();
	REQUIRE(writer >= 0);
	if (writer == 0) {
		event_payload p2{ 2, 20 };
		_exit(perf->output_data(&p2, sizeof(p2)) == 0 ? 0 : 1);
	}
	int status = 0;
	REQUIRE(waitpid(writer, &status, 0) == writer);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);

	// 3. SIGKILLed owner holding write_lock triggers EOWNERDEAD recovery.
	auto kill_child_holding = [&](auto hold_fn) {
		int ready[2];
		REQUIRE(pipe(ready) == 0);
		pid_t victim = fork();
		REQUIRE(victim >= 0);
		if (victim == 0) {
			close(ready[0]);
			if (!hold_fn())
				_exit(2);
			char ok = 1;
			if (write(ready[1], &ok, 1) != 1)
				_exit(3);
			close(ready[1]);
			for (;;)
				pause();
		}
		close(ready[1]);
		char ok = 0;
		REQUIRE(read(ready[0], &ok, 1) == 1);
		close(ready[0]);
		REQUIRE(kill(victim, SIGKILL) == 0);
		REQUIRE(waitpid(victim, &status, 0) == victim);
		REQUIRE(WIFSIGNALED(status));
	};
	kill_child_holding([&]() { return perf->write_lock.lock("victim"); });

	event_payload p3{ 3, 30 };
	REQUIRE(perf->output_data(&p3, sizeof(p3)) == 0);
	REQUIRE(perf->has_data());
	REQUIRE(perf->ensure_mmap_buffer(getpagesize() + ring_size) == raw);

	auto *hdr = static_cast<perf_event_mmap_page *>(raw);
	auto *base = static_cast<uint8_t *>(raw) + getpagesize();
	const size_t rec_sz = aligned_perf_record_size(sizeof(event_payload));
	REQUIRE(hdr->data_head - hdr->data_tail ==
		sizeof(bpftime::perf_sample_lost) + 3 * rec_sz);
	bpftime::perf_sample_lost lost_rec{};
	copy_from_perf_ring(base, ring_size, hdr->data_tail, &lost_rec,
			    sizeof(lost_rec));
	REQUIRE(lost_rec.header.type == PERF_RECORD_LOST);
	REQUIRE(lost_rec.header.size == sizeof(lost_rec));
	REQUIRE(lost_rec.lost == 1);
	for (int i = 0; i < 3; ++i) {
		event_payload got{};
		copy_from_perf_ring(
			base, ring_size,
			hdr->data_tail + sizeof(lost_rec) + i * rec_sz +
				sizeof(bpftime::perf_sample_raw),
			&got, sizeof(got));
		REQUIRE(got.producer == i + 1);
		REQUIRE(got.sequence == (i + 1) * 10);
	}

	// 4. Consumer reads (has_data/mmap_size) and post-init ensure_mmap_buffer
	// are lock-free even while write_lock is held; growing a live ring fails
	// with -EINVAL instead of relocating mapped memory.
	REQUIRE(perf->write_lock.lock("test-read-lockfree"));
	REQUIRE(perf->has_data());
	REQUIRE(perf->mmap_size() == ring_size);
	REQUIRE(perf->ensure_mmap_buffer(getpagesize() + ring_size) == raw);
	int err = 0;
	errno = EDOM;
	REQUIRE(perf->ensure_mmap_buffer(getpagesize() + 2 * ring_size, &err) ==
		nullptr);
	REQUIRE(err == -EINVAL);
	REQUIRE(errno == EDOM);
	perf->write_lock.unlock();
}

// SEC("iter/task"): BPF_LINK_CREATE then BPF_ITER_CREATE sweeps a real child.
namespace
{
#ifndef BPF_ITER_CREATE
#define BPF_ITER_CREATE 33
#endif
#ifndef BPF_FUNC_copy_from_user_task
#define BPF_FUNC_copy_from_user_task 191
#endif
constexpr uint64_t ITER_EOF_MARKER = 0x454f4600ULL;
constexpr uint64_t ITER_MAGIC = 0xdeadbeefcafebabeULL;

struct iter_shm_fixture {
	iter_shm_fixture()
	{
		setenv("BPFTIME_GLOBAL_SHM_NAME",
		       ("bpftime_iter_task_" + std::to_string(getpid()))
			       .c_str(),
		       1);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	}
	~iter_shm_fixture()
	{
		bpftime_destroy_global_shm();
		bpftime_remove_global_shm();
		unsetenv("BPFTIME_GLOBAL_SHM_NAME");
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
	}
};

// Sleeping child publishing one magic word in an anonymous page.
struct iter_child {
	pid_t pid = -1;
	uint64_t magic_addr = 0;
	explicit iter_child(uint64_t magic)
	{
		int pipefd[2];
		REQUIRE(pipe(pipefd) == 0);
		pid = fork();
		REQUIRE(pid >= 0);
		if (pid == 0) {
			close(pipefd[0]);
			auto *page = static_cast<volatile uint64_t *>(mmap(
				nullptr, 4096, PROT_READ | PROT_WRITE,
				MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
			if (page == MAP_FAILED)
				_exit(2);
			page[0] = magic;
			magic_addr = reinterpret_cast<uint64_t>(
				const_cast<uint64_t *>(page));
			(void)write(pipefd[1], &magic_addr,
				    sizeof(magic_addr));
			close(pipefd[1]);
			for (;;)
				pause();
		}
		close(pipefd[1]);
		REQUIRE(read(pipefd[0], &magic_addr, sizeof(magic_addr)) ==
			sizeof(magic_addr));
		close(pipefd[0]);
		usleep(20000);
	}
	~iter_child()
	{
		if (pid > 0) {
			kill(pid, SIGKILL);
			waitpid(pid, nullptr, 0);
		}
	}
};

auto iter_mk = [](uint8_t code, uint8_t dst, uint8_t src, int16_t off,
		  int32_t imm) {
	return ebpf_inst{ code, dst, src, off, imm };
};

// bpf_seq_write(seq_reg, r10 + stack_off, len): five instructions.
std::vector<ebpf_inst> iter_seq_write(uint8_t seq_reg, int16_t stack_off,
				      uint32_t len)
{
	return { iter_mk(BPF_ALU64 | BPF_MOV | BPF_X, 1, seq_reg, 0, 0),
		 iter_mk(BPF_ALU64 | BPF_MOV | BPF_X, 2, 10, 0, 0),
		 iter_mk(BPF_ALU64 | BPF_ADD | BPF_K, 2, 0, 0, stack_off),
		 iter_mk(BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0,
				 static_cast<int32_t>(len)),
		 iter_mk(BPF_JMP | BPF_CALL, 0, 0, 0,
				 BPF_FUNC_seq_write) };
}

struct iter_session {
	int prog_fd, link_fd, iter_fd;
};
// Load, link and BPF_ITER_CREATE an iter program; iter_fd is its raw result.
iter_session iter_run(syscall_context &ctx,
		      const std::vector<ebpf_inst> &insns, pid_t pid,
		      uint32_t attach_btf_id =
			      bpftime::iter_task::layout().iter_task_func_id)
{
	char license[] = "GPL";
	union bpf_attr load {};
	load.prog_type = BPF_PROG_TYPE_TRACING;
	load.expected_attach_type = BPFTIME_BPF_TRACE_ITER_ATTACH_TYPE;
	load.attach_btf_id = attach_btf_id;
	load.insn_cnt = static_cast<uint32_t>(insns.size());
	load.insns = reinterpret_cast<uint64_t>(insns.data());
	load.license = reinterpret_cast<uint64_t>(license);
	iter_session s{};
	s.prog_fd = static_cast<int>(
		ctx.handle_sysbpf(BPF_PROG_LOAD, &load, sizeof(load)));
	REQUIRE(s.prog_fd >= 0);
	uint32_t task_info[3] = { 0, static_cast<uint32_t>(pid), 0 };
	union bpf_attr attr {};
	attr.link_create.prog_fd = static_cast<uint32_t>(s.prog_fd);
	attr.link_create.attach_type = BPFTIME_BPF_TRACE_ITER_ATTACH_TYPE;
	attr.link_create.iter_info = reinterpret_cast<uint64_t>(task_info);
	attr.link_create.iter_info_len = sizeof(task_info);
	s.link_fd = static_cast<int>(
		ctx.handle_sysbpf(BPF_LINK_CREATE, &attr, sizeof(attr)));
	REQUIRE(s.link_fd >= 0);
	attr.iter_create.link_fd = static_cast<uint32_t>(s.link_fd);
	s.iter_fd = static_cast<int>(
		ctx.handle_sysbpf(BPF_ITER_CREATE, &attr, sizeof(attr)));
	return s;
}
void iter_close(syscall_context &ctx, const iter_session &s)
{
	if (s.iter_fd >= 0)
		REQUIRE(ctx.handle_close(s.iter_fd) == 0);
	REQUIRE(ctx.handle_close(s.link_fd) == 0);
	REQUIRE(ctx.handle_close(s.prog_fd) == 0);
}
} // namespace

TEST_CASE("iter/task link create, sweep, task fields and EOF pass",
	  "[syscall-server][iter-task]")
{
	iter_shm_fixture fixture;
	syscall_context ctx;
	iter_child child(ITER_MAGIC);
	const auto &layout = bpftime::iter_task::layout();
	// r6 = ctx->task, r7 = ctx->meta->seq; task == NULL jumps to EOF.
	std::vector<ebpf_inst> insns = {
		iter_mk(BPF_LDX | BPF_MEM | BPF_DW, 6, 1, 8, 0),
		iter_mk(BPF_LDX | BPF_MEM | BPF_DW, 7, 1, 0, 0),
		iter_mk(BPF_LDX | BPF_MEM | BPF_DW, 7, 7, 0, 0),
		iter_mk(BPF_JMP | BPF_JEQ | BPF_K, 6, 0, 0, 0),
		iter_mk(BPF_LDX | BPF_MEM | BPF_W, 8, 6,
			static_cast<int16_t>(layout.pid), 0),
		iter_mk(BPF_STX | BPF_MEM | BPF_W, 10, 8, -8, 0),
		iter_mk(BPF_LDX | BPF_MEM | BPF_W, 9, 6,
			static_cast<int16_t>(layout.tgid), 0),
		iter_mk(BPF_STX | BPF_MEM | BPF_W, 10, 9, -4, 0),
	};
	auto seq8 = iter_seq_write(7, -8, 8);
	insns.insert(insns.end(), seq8.begin(), seq8.end());
	insns.push_back(iter_mk(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0));
	insns.push_back(iter_mk(BPF_JMP | BPF_EXIT, 0, 0, 0, 0));
	// EOF pass: emit the 8-byte marker with ctx->task == NULL.
	insns[3].off = static_cast<int16_t>(insns.size() - 4);
	insns.push_back(iter_mk(BPF_ALU64 | BPF_MOV | BPF_K, 8, 0, 0,
				static_cast<int32_t>(ITER_EOF_MARKER)));
	insns.push_back(iter_mk(BPF_STX | BPF_MEM | BPF_DW, 10, 8, -8, 0));
	insns.insert(insns.end(), seq8.begin(), seq8.end());
	insns.push_back(iter_mk(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0));
	insns.push_back(iter_mk(BPF_JMP | BPF_EXIT, 0, 0, 0, 0));
	auto s = iter_run(ctx, insns, child.pid);
	REQUIRE(s.iter_fd >= 0);
	uint32_t ids[2] = {};
	uint64_t eof_marker = 0;
	REQUIRE(read(s.iter_fd, ids, sizeof(ids)) == sizeof(ids));
	REQUIRE(read(s.iter_fd, &eof_marker, sizeof(eof_marker)) ==
		sizeof(eof_marker));
	REQUIRE(read(s.iter_fd, &eof_marker, 1) == 0);
	CHECK(ids[0] == static_cast<uint32_t>(child.pid));
	CHECK(ids[1] == static_cast<uint32_t>(child.pid));
	CHECK(eof_marker == ITER_EOF_MARKER);
	iter_close(ctx, s);
}

TEST_CASE("iter/task bpf_copy_from_user_task reads child memory",
	  "[syscall-server][iter-task]")
{
	iter_shm_fixture fixture;
	syscall_context ctx;
	iter_child child(ITER_MAGIC);
	// r9 = ctx, r6 = ctx->task; task == NULL jumps to the EOF exit.
	std::vector<ebpf_inst> insns = {
		iter_mk(BPF_ALU64 | BPF_MOV | BPF_X, 9, 1, 0, 0),
		iter_mk(BPF_LDX | BPF_MEM | BPF_DW, 6, 1, 8, 0),
		iter_mk(BPF_JMP | BPF_JEQ | BPF_K, 6, 0, 0, 0),
		// copy_from_user_task(r10-8, 8, magic, task, 0)
		iter_mk(BPF_ALU64 | BPF_MOV | BPF_X, 1, 10, 0, 0),
		iter_mk(BPF_ALU64 | BPF_ADD | BPF_K, 1, 0, 0, -8),
		iter_mk(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 8),
		iter_mk(BPF_LD | BPF_IMM | BPF_DW, 3, 0, 0,
			static_cast<int32_t>(child.magic_addr)),
		iter_mk(0, 0, 0, 0,
			static_cast<int32_t>(child.magic_addr >> 32)),
		iter_mk(BPF_ALU64 | BPF_MOV | BPF_X, 4, 6, 0, 0),
		iter_mk(BPF_ALU64 | BPF_MOV | BPF_K, 5, 0, 0, 0),
		iter_mk(BPF_JMP | BPF_CALL, 0, 0, 0,
			BPF_FUNC_copy_from_user_task),
		// seq_write(meta->seq, r10-16, 16): {status, magic}
		iter_mk(BPF_STX | BPF_MEM | BPF_DW, 10, 0, -16, 0),
		iter_mk(BPF_LDX | BPF_MEM | BPF_DW, 7, 9, 0, 0),
		iter_mk(BPF_LDX | BPF_MEM | BPF_DW, 7, 7, 0, 0),
	};
	auto seq16 = iter_seq_write(7, -16, 16);
	insns.insert(insns.end(), seq16.begin(), seq16.end());
	insns.push_back(iter_mk(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0));
	insns.push_back(iter_mk(BPF_JMP | BPF_EXIT, 0, 0, 0, 0));
	// EOF pass: nothing to copy, return 0.
	insns[2].off = static_cast<int16_t>(insns.size() - 3);
	insns.push_back(iter_mk(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0));
	insns.push_back(iter_mk(BPF_JMP | BPF_EXIT, 0, 0, 0, 0));
	auto s = iter_run(ctx, insns, child.pid);
	REQUIRE(s.iter_fd >= 0);
	uint64_t out[2] = {};
	REQUIRE(read(s.iter_fd, out, sizeof(out)) == sizeof(out));
	CHECK(out[0] == 0); // helper status
	CHECK(out[1] == ITER_MAGIC); // value read from the child
	iter_close(ctx, s);
}

#if BPFTIME_BUILD_WITH_LIBBPF
TEST_CASE("iter/task emulation skips other iterator targets",
	  "[syscall-server][iter-task]")
{
	iter_shm_fixture fixture;
	syscall_context ctx;
	// BTF via $BPFTIME_BTF_PATH when set, else the host vmlinux BTF.
	const char *btf_path = getenv("BPFTIME_BTF_PATH");
	struct btf *btf = (btf_path && *btf_path) ?
				      btf__parse(btf_path, nullptr) :
				      btf__load_vmlinux_btf();
	REQUIRE(btf != nullptr);
	const int map_iter_id =
		btf__find_by_name_kind(btf, "bpf_iter_bpf_map", BTF_KIND_FUNC);
	btf__free(btf);
	REQUIRE(map_iter_id > 0);
	// Non-task iterators fall through to the kernel, which rejects the link.
	const std::vector<ebpf_inst> insns = {
		iter_mk(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0),
		iter_mk(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
	};
	auto s = iter_run(ctx, insns, getpid(), (uint32_t)map_iter_id);
	CHECK(s.iter_fd < 0);
	iter_close(ctx, s);
}
#endif

TEST_CASE("iter/task procfs parsing", "[syscall-server][iter-task]")
{
	using bpftime::iter_task::read_status_field;
	using bpftime::iter_task::state_from_char;
	// task_struct::__state values, not the /proc report indexes.
	CHECK(state_from_char('S') == 0x1);
	CHECK(state_from_char('T') == 0x104);
	CHECK(state_from_char('P') == 0x40);
	CHECK(state_from_char('I') == 0x402);
	CHECK(state_from_char('?') == 0);
	char path[] = "/tmp/bpftime_iter_status_XXXXXX";
	const int fd = mkstemp(path);
	REQUIRE(fd >= 0);
	const auto put = [&](const std::string &text) {
		REQUIRE(ftruncate(fd, 0) == 0);
		REQUIRE(pwrite(fd, text.data(), text.size(), 0) ==
			(ssize_t)text.size());
	};
	// A final line without a newline must not crash the scan.
	put("Name:\tx\nTgid:\t7");
	CHECK(read_status_field(path, "Uid:") == 0);
	// A key past the first 4 KiB is read whole, never truncated.
	put(std::string(4070, 'x') +
	    "\nvoluntary_ctxt_switches:\t123456789\n");
	CHECK(read_status_field(path, "voluntary_ctxt_switches:") ==
	      123456789);
	close(fd);
	unlink(path);
}
#endif
