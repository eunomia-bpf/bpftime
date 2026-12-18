/* SPDX-License-Identifier: MIT */
#include "catch2/catch_test_macros.hpp"

#if defined(__linux__)
#include "bpftime_shm.hpp"
#include "syscall_context.hpp"
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <linux/bpf.h>
#include <linux/memfd.h>
#include <cerrno>
#include <atomic>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace
{
struct shm_fixture {
	shm_fixture()
	{
		setenv("BPFTIME_GLOBAL_SHM_NAME",
		       ("bpftime-memfd-test-" +
			std::to_string(getpid()))
			       .c_str(),
		       1);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	}
	~shm_fixture()
	{
		bpftime_destroy_global_shm();
		bpftime_remove_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	}
};
} // namespace

TEST_CASE("mocked memfd_create is backed by a writable kernel memfd",
	  "[syscall-server][memfd]")
{
	shm_fixture fixture;
	syscall_context ctx;

	int fd = ctx.handle_memfd_create("bpftime-memfd-unit-test", 0);
	REQUIRE(fd >= 0);

	// The descriptor must resolve to a real kernel memfd, not the
	// /dev/null fake fd used by the previous implementation.
	char link_path[64];
	char link_target[128] = {};
	snprintf(link_path, sizeof(link_path), "/proc/self/fd/%d", fd);
	ssize_t n = readlink(link_path, link_target,
			     sizeof(link_target) - 1);
	REQUIRE(n > 0);
	link_target[n] = '\0';
	// Kernels render the link as "memfd:<name>" or, on older backports,
	// "/memfd:<name> (deleted)"; either way it must not be /dev/null.
	REQUIRE(std::strstr(link_target, "memfd:") != nullptr);
	constexpr size_t region_size = 4096;
	// ftruncate fails with EINVAL on a /dev/null backing fd.
	REQUIRE(ftruncate(fd, region_size) == 0);

	const std::string payload = "bpftime memfd payload";
	REQUIRE(write(fd, payload.data(), payload.size()) ==
		(ssize_t)payload.size());
	REQUIRE(lseek(fd, 0, SEEK_SET) == 0);
	char read_back[64] = {};
	REQUIRE(read(fd, read_back, payload.size()) ==
		(ssize_t)payload.size());
	REQUIRE(std::string(read_back, payload.size()) == payload);

	// A writable MAP_SHARED mapping requires a regular, seekable file;
	// /dev/null rejects it with ENODEV.
	void *mapping = mmap(nullptr, region_size,
			     PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	REQUIRE(mapping != MAP_FAILED);
	auto *bytes = static_cast<unsigned char *>(mapping);
	REQUIRE(bytes[0] == static_cast<unsigned char>(payload[0]));
	bytes[1] = static_cast<unsigned char>(payload[1]) ^ 0x5a;
	REQUIRE(munmap(mapping, region_size) == 0);

	// #445 compatibility: dup3 of a BPF map fd onto the memfd slot
	// replaces the recorded handler while keeping the shared map usable.
	bpftime::bpf_map_attr attr{
		.type = BPF_MAP_TYPE_ARRAY, .key_size = sizeof(uint32_t),
		.value_size = sizeof(uint64_t), .max_ents = 1
	};
	int map_fd = bpftime_maps_create(-1, "memfd_dup_map", attr);
	REQUIRE(map_fd >= 0);
	REQUIRE_FALSE(bpftime_is_map_fd(fd));
	REQUIRE(ctx.handle_dup3(map_fd, fd, 0) == fd);
	REQUIRE(bpftime_is_map_fd(fd));
	uint32_t key = 0;
	uint64_t value = 0x1122334455667788ULL;
	REQUIRE(bpftime_map_update_elem(fd, &key, &value, 0) == 0);
	const void *observed = bpftime_map_lookup_elem(fd, &key);
	REQUIRE(observed != nullptr);
	REQUIRE(*static_cast<const uint64_t *>(observed) == value);

	REQUIRE(ctx.handle_close(map_fd) == 0);
	REQUIRE(ctx.handle_close(fd) == 0);
	// close returns the replaced slot to the unused state.
	REQUIRE_FALSE(bpftime_is_map_fd(fd));
}

TEST_CASE("mocked memfd_create relocates a standard descriptor above 2",
	  "[syscall-server][memfd]")
{
	shm_fixture fixture;
	// Run in a child so closing descriptor 0 cannot disturb the test
	// runner itself. The child inherits the initialized SHM mapping.
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(0);
		syscall_context ctx;
		int fd = ctx.handle_memfd_create("bpftime-memfd-relocate", 0);
		if (fd < 3)
			_exit(10);
		char link_path[64];
		char link_target[128] = {};
		snprintf(link_path, sizeof(link_path), "/proc/self/fd/%d",
			 fd);
		ssize_t n = readlink(link_path, link_target,
				     sizeof(link_target) - 1);
		if (n <= 0 || std::strstr(link_target, "memfd:") == nullptr)
			_exit(11);
		if (fcntl(fd, F_GETFD) < 0)
			_exit(12);
		ctx.handle_close(fd);
		_exit(0);
	}
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("mocked memfd_create passes sealing flags to the kernel",
	  "[syscall-server][memfd]")
{
	shm_fixture fixture;
	syscall_context ctx;

	int sealed = ctx.handle_memfd_create("bpftime-memfd-sealed",
					     MFD_ALLOW_SEALING);
	REQUIRE(sealed >= 0);
	REQUIRE(ftruncate(sealed, 4096) == 0);
	REQUIRE(fcntl(sealed, F_ADD_SEALS, F_SEAL_SHRINK) == 0);
	int seals = fcntl(sealed, F_GET_SEALS);
	REQUIRE(seals >= 0);
	REQUIRE((seals & F_SEAL_SHRINK) != 0);

	// Without MFD_ALLOW_SEALING the kernel rejects sealing with EPERM,
	// proving the flag bits reach the real memfd unchanged.
	int plain = ctx.handle_memfd_create("bpftime-memfd-plain", 0);
	REQUIRE(plain >= 0);
	REQUIRE(ftruncate(plain, 4096) == 0);
	errno = 0;
	REQUIRE(fcntl(plain, F_ADD_SEALS, F_SEAL_SHRINK) == -1);
	REQUIRE(errno == EPERM);

	REQUIRE(ctx.handle_close(sealed) == 0);
	REQUIRE(ctx.handle_close(plain) == 0);
}

TEST_CASE("mocked memfd_create preserves MFD_CLOEXEC",
	  "[syscall-server][memfd]")
{
	shm_fixture fixture;
	syscall_context ctx;

	int fd = ctx.handle_memfd_create("bpftime-memfd-cloexec",
					 MFD_CLOEXEC);
	REQUIRE(fd >= 0);
	int flags = fcntl(fd, F_GETFD);
	REQUIRE(flags >= 0);
	REQUIRE((flags & FD_CLOEXEC) != 0);
	REQUIRE(ctx.handle_close(fd) == 0);
}

// Every mocked mmap (array map, ringbuf pages, software perf event buffer)
// returns an interior address inside the shared-memory segment. Unmapping it
// repeatedly or across >256 distinct objects stays emulated, while real OS
// mappings and invalid zero-length munmaps still pass through to the kernel.
TEST_CASE("mocked munmap stays emulated across repeated and >256 mappings",
	  "[syscall-server][mmap]")
{
	shm_fixture fixture;
	syscall_context ctx;
	ctx.try_startup();

	const bpftime::bpf_map_attr array_attr{
		.type = BPF_MAP_TYPE_ARRAY, .key_size = sizeof(uint32_t),
		.value_size = sizeof(uint64_t), .max_ents = 4
	};
	int fd = bpftime_maps_create(-1, "mmap_twice_map", array_attr);
	REQUIRE(fd >= 0);
	void *raw = bpftime_get_array_map_raw_data(fd);
	REQUIRE(raw != nullptr);
	const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
	REQUIRE(ctx.handle_mmap64(nullptr, page, PROT_READ | PROT_WRITE,
				  MAP_SHARED, fd, 0) == raw);
	REQUIRE(ctx.handle_mmap64(nullptr, page, PROT_READ | PROT_WRITE,
				  MAP_SHARED, fd, 0) == raw);
	REQUIRE(ctx.handle_munmap(raw, page) == 0);
	REQUIRE(ctx.handle_munmap(raw, page) == 0);
	// Invalid zero-length munmap still passes through to the kernel.
	errno = 0;
	REQUIRE(ctx.handle_munmap(raw, 0) == -1);
	REQUIRE(errno == EINVAL);
	// The shared map data is still mapped and usable.
	uint32_t key = 1;
	uint64_t value = 0x55aa55aa55aa55aaULL;
	REQUIRE(bpftime_map_update_elem(fd, &key, &value, 0) == 0);
	REQUIRE(static_cast<const uint64_t *>(raw)[1] == value);
	REQUIRE(ctx.handle_close(fd) == 0);

	// Ringbuf consumer/producer pages and software perf event buffers also
	// reside inside the shared-memory segment and stay emulated on munmap.
	const bpftime::bpf_map_attr rb_attr{
		.type = BPF_MAP_TYPE_RINGBUF, .key_size = 0,
		.value_size = 0, .max_ents = static_cast<uint32_t>(page)
	};
	int rb_fd = bpftime_maps_create(-1, "mmap_ringbuf_map", rb_attr);
	REQUIRE(rb_fd >= 0);
	void *cons = ctx.handle_mmap64(nullptr, page, PROT_READ | PROT_WRITE,
				       MAP_SHARED, rb_fd, 0);
	void *prod = ctx.handle_mmap64(nullptr, page * 3, PROT_READ, MAP_SHARED,
				       rb_fd, static_cast<off64_t>(page));
	REQUIRE(cons == bpftime_get_ringbuf_consumer_page(rb_fd));
	REQUIRE(prod == bpftime_get_ringbuf_producer_page(rb_fd));
	REQUIRE(ctx.handle_munmap(cons, page) == 0);
	REQUIRE(ctx.handle_munmap(prod, page * 3) == 0);
	REQUIRE(ctx.handle_close(rb_fd) == 0);

	int swpe_fd = bpftime_add_software_perf_event(0, 0, 0);
	REQUIRE(swpe_fd >= 0);
	void *swpe_buf = ctx.handle_mmap64(nullptr, page * 2,
					   PROT_READ | PROT_WRITE, MAP_SHARED,
					   swpe_fd, 0);
	REQUIRE(swpe_buf != nullptr);
	REQUIRE(swpe_buf != MAP_FAILED);
	REQUIRE(ctx.handle_munmap(swpe_buf, page * 2) == 0);
	REQUIRE(ctx.handle_close(swpe_fd) == 0);

	// Exceed any fixed small-table cap (>256 distinct simultaneously live
	// mocked addresses).
	constexpr int kMany = 300;
	std::vector<int> many_fds(kMany);
	std::vector<void *> many_addrs(kMany);
	for (int i = 0; i < kMany; ++i) {
		const std::string name =
			"mmap_many_map_" + std::to_string(i);
		many_fds[i] = bpftime_maps_create(-1, name.c_str(), array_attr);
		REQUIRE(many_fds[i] >= 0);
		many_addrs[i] = ctx.handle_mmap64(nullptr, page,
						  PROT_READ | PROT_WRITE,
						  MAP_SHARED, many_fds[i], 0);
		REQUIRE(many_addrs[i] ==
			bpftime_get_array_map_raw_data(many_fds[i]));
	}
	for (int i = 0; i < kMany; ++i)
		REQUIRE(ctx.handle_munmap(many_addrs[i], page) == 0);
	// All 300 backing pages remain mapped inside SHM after munmap.
	REQUIRE(static_cast<const uint64_t *>(many_addrs[kMany - 1])[0] == 0);
	for (int mfd : many_fds)
		REQUIRE(ctx.handle_close(mfd) == 0);

	// Ordinary anonymous mappings outside SHM still pass through to kernel
	// munmap.
	void *anon = mmap(nullptr, page, PROT_READ | PROT_WRITE,
			  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	REQUIRE(anon != MAP_FAILED);
	REQUIRE(ctx.handle_munmap(anon, page) == 0);
	errno = 0;
	REQUIRE(msync(anon, page, MS_ASYNC) == -1);
	REQUIRE(errno == ENOMEM);
}

TEST_CASE("stateless mocked munmap stays safe under concurrency",
	  "[syscall-server][mmap]")
{
	shm_fixture fixture;
	syscall_context ctx;
	ctx.try_startup();

	constexpr int kThreads = 8;
	constexpr int kMaps = 32;
	constexpr int kRounds = 200;
	constexpr size_t kSize = sizeof(uint64_t) * 4;
	const bpftime::bpf_map_attr attr{
		.type = BPF_MAP_TYPE_ARRAY, .key_size = sizeof(uint32_t),
		.value_size = sizeof(uint64_t), .max_ents = 4
	};
	int fds[kMaps];
	void *addrs[kMaps];
	for (int i = 0; i < kMaps; ++i) {
		const std::string name =
			"mmap_concurrency_map_" + std::to_string(i);
		fds[i] = bpftime_maps_create(-1, name.c_str(), attr);
		REQUIRE(fds[i] >= 0);
		addrs[i] = bpftime_get_array_map_raw_data(fds[i]);
		REQUIRE(addrs[i] != nullptr);
	}

	std::atomic<bool> go{ false };
	std::atomic<int> errors{ 0 };
	std::vector<std::thread> workers;
	for (int t = 0; t < kThreads; ++t) {
		workers.emplace_back([&] {
			while (!go.load(std::memory_order_acquire))
				;
			for (int r = 0; r < kRounds; ++r) {
				for (int i = 0; i < kMaps; ++i)
					if (ctx.handle_mmap64(nullptr, kSize,
							      PROT_READ,
							      MAP_SHARED,
							      fds[i], 0) !=
					    addrs[i])
						errors.fetch_add(
							1,
							std::memory_order_relaxed);
				for (int i = 0; i < kMaps; ++i)
					if (ctx.handle_munmap(addrs[i], kSize) !=
					    0)
						errors.fetch_add(
							1,
							std::memory_order_relaxed);
			}
		});
	}
	go.store(true, std::memory_order_release);
	for (auto &worker : workers)
		worker.join();
	REQUIRE(errors.load(std::memory_order_acquire) == 0);
	for (int fd : fds)
		REQUIRE(ctx.handle_close(fd) == 0);
}

// A global shm opened with SHM_NO_CREATE has no segment, which is the state
// every shm_fixture leaves behind. munmap must still reach the kernel.
TEST_CASE("munmap passes through when the global shm has no segment",
	  "[syscall-server][mmap]")
{
	{
		shm_fixture fixture;
	}
	REQUIRE(bpftime_global_shm_is_initialized());
	syscall_context ctx;
	const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
	void *anon = mmap(nullptr, page, PROT_READ | PROT_WRITE,
			  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	REQUIRE(anon != MAP_FAILED);
	REQUIRE(ctx.handle_munmap(anon, page) == 0);
	errno = 0;
	REQUIRE(msync(anon, page, MS_ASYNC) == -1);
	REQUIRE(errno == ENOMEM);
}
#endif
