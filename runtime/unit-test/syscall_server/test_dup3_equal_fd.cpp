// Regression for emulated dup3() on mocked BPF map file descriptors.
//
// The kernel's dup3(oldfd, newfd, flags) fails with EINVAL when
// oldfd == newfd (man 2 dup3). The emulated table path had no equal-fd
// guard: dup_bpf_map() treated the source slot as the slot to replace,
// ran map_free() on it (dropping the only refcount and destroying the map
// implementation), and then dereferenced the just-cleared handler to build
// the "duplicate". A map fd dup3()'d onto itself therefore corrupted or
// destroyed the live map instead of returning EINVAL.

#include "catch2/catch_test_macros.hpp"
#if defined(__linux__)
#include "bpftime_shm.hpp"
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <linux/bpf.h>
#include <string>
#include <unistd.h>

namespace
{
struct shm_fixture {
	bool initialized = false;
	shm_fixture()
	{
		const std::string name =
			"bpftime_dup3_equal_fd_" + std::to_string(getpid());
		setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
		initialized = true;
	}
	~shm_fixture()
	{
		if (initialized) {
			bpftime_destroy_global_shm();
			bpftime_remove_global_shm();
			unsetenv("BPFTIME_GLOBAL_SHM_NAME");
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
		}
	}
};
} // namespace

TEST_CASE("dup3 of a map fd onto itself returns EINVAL and keeps the map",
	  "[syscall][fd-lifecycle]")
{
	shm_fixture fixture;

	bpftime::bpf_map_attr attr{};
	attr.type = BPF_MAP_TYPE_ARRAY;
	attr.key_size = sizeof(uint32_t);
	attr.value_size = sizeof(uint64_t);
	attr.max_ents = 4;
	const int fd = bpftime_maps_create(-1, "dup3_self_map", attr);
	REQUIRE(fd >= 0);

	// Seed a value so post-call liveness can be observed.
	uint32_t key = 1;
	uint64_t value = 0x1122334455667788ULL;
	REQUIRE(bpftime_map_update_elem(fd, &key, &value, 0) == 0);

	errno = 0;
	REQUIRE(bpftime_maps_dup(fd, fd) == -1);
	REQUIRE(errno == EINVAL);

	// The original map must still be fully functional after the rejected
	// call: same fd, same stored value, writable again.
	REQUIRE(bpftime_is_map_fd(fd));
	uint64_t seen = 0;
	const void *ptr = bpftime_map_lookup_elem(fd, &key);
	REQUIRE(ptr != nullptr);
	std::memcpy(&seen, ptr, sizeof(seen));
	REQUIRE(seen == value);

	uint64_t value2 = 0x8877665544332211ULL;
	REQUIRE(bpftime_map_update_elem(fd, &key, &value2, 0) == 0);
	ptr = bpftime_map_lookup_elem(fd, &key);
	REQUIRE(ptr != nullptr);
	std::memcpy(&seen, ptr, sizeof(seen));
	REQUIRE(seen == value2);
}

TEST_CASE("dup3 onto a different fd still shares the map implementation",
	  "[syscall][fd-lifecycle]")
{
	shm_fixture fixture;

	bpftime::bpf_map_attr attr{};
	attr.type = BPF_MAP_TYPE_ARRAY;
	attr.key_size = sizeof(uint32_t);
	attr.value_size = sizeof(uint64_t);
	attr.max_ents = 4;
	const int fd = bpftime_maps_create(-1, "dup3_other_map", attr);
	REQUIRE(fd >= 0);
	// Standalone slots are allocated from the high end downward, so the
	// next free slot is the lower neighbour.
	const int other = fd - 1;

	uint32_t key = 0;
	uint64_t value = 42;
	REQUIRE(bpftime_map_update_elem(fd, &key, &value, 0) == 0);

	REQUIRE(bpftime_maps_dup(fd, other) == other);
	REQUIRE(bpftime_is_map_fd(other));
	const void *ptr = bpftime_map_lookup_elem(other, &key);
	REQUIRE(ptr != nullptr);
	uint64_t seen = 0;
	std::memcpy(&seen, ptr, sizeof(seen));
	REQUIRE(seen == 42);

	// Closing one alias must not destroy the shared implementation.
	bpftime_close(other);
	REQUIRE(bpftime_is_map_fd(fd));
	ptr = bpftime_map_lookup_elem(fd, &key);
	REQUIRE(ptr != nullptr);
	std::memcpy(&seen, ptr, sizeof(seen));
	REQUIRE(seen == 42);
}
#endif
