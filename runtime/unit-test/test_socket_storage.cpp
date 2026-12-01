/* SPDX-License-Identifier: MIT */
#include <catch2/catch_test_macros.hpp>
#if defined(__linux__)
#include "bpftime_shm.hpp"
#include "syscall_context.hpp"
#include <linux/bpf.h>
#include <sys/socket.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>
#include <array>
#include <string>
#include <vector>

namespace
{
struct storage_fixture {
	syscall_context server;
	std::string name = "bpftime-sk-storage-" + std::to_string(getpid());
	std::vector<int> descriptors;
	int map;
	storage_fixture()
	{
		setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
		server.try_startup();
		// The existing low-level map API exercises the storage backend
		// separately from the syscall server's BTF admission (which
		// depends on BTF metadata).
		bpftime::bpf_map_attr attr{};
		attr.type = 24;
		attr.key_size = 4;
		attr.value_size = 24;
		attr.flags = BPF_F_NO_PREALLOC;
		map = bpftime_maps_create(-1, "socket_storage", attr);
		REQUIRE(map >= 0);
		descriptors.push_back(map);
	}
	~storage_fixture()
	{
		for (int fd : descriptors)
			server.handle_close(fd);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		shm_unlink(name.c_str());
	}
	long operation(int command, int socket_fd, void *value = nullptr,
		       uint64_t flags = 0)
	{
		union bpf_attr a{};
		a.map_fd = map;
		a.key = reinterpret_cast<uint64_t>(&socket_fd);
		a.value = reinterpret_cast<uint64_t>(value);
		a.flags = flags;
		return server.handle_sysbpf(command, &a, sizeof(a));
	}
};
void require_native_socket_cookie()
{
	int pair[2];
	REQUIRE(socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, pair) == 0);
	uint64_t cookie = 0;
	socklen_t length = sizeof(cookie);
	long result = syscall(SYS_getsockopt, pair[0], SOL_SOCKET, SO_COOKIE,
			      &cookie, &length);
	const int error = errno;
	close(pair[0]);
	close(pair[1]);
	if (result < 0 && error == ENOPROTOOPT)
		SKIP("Native socket backend reports ENOPROTOOPT for SO_COOKIE");
	REQUIRE(result == 0);
	REQUIRE(length == sizeof(cookie));
	REQUIRE(cookie != 0);
}
} // namespace

TEST_CASE("Socket storage FD operations follow socket identity",
	  "[syscall-server][sk-storage]")
{
	require_native_socket_cookie();
	storage_fixture f;
	int pair[2];
	REQUIRE(socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, pair) == 0);
	f.descriptors.insert(f.descriptors.end(), { pair[0], pair[1] });
	int alias = fcntl(pair[0], F_DUPFD_CLOEXEC, 3);
	REQUIRE(alias >= 0);
	f.descriptors.push_back(alias);
	std::array<uint64_t, 3> input{ 11, 22, 33 }, output{};
	REQUIRE(f.operation(BPF_MAP_LOOKUP_ELEM, pair[0], output.data()) == -1);
	REQUIRE(errno == ENOENT);
	REQUIRE(f.operation(BPF_MAP_UPDATE_ELEM, pair[0], input.data(),
			    BPF_EXIST) == -1);
	REQUIRE(errno == ENOENT);
	REQUIRE(f.operation(BPF_MAP_UPDATE_ELEM, pair[0], input.data(),
			    BPF_NOEXIST) == 0);
	REQUIRE(f.operation(BPF_MAP_UPDATE_ELEM, alias, input.data(),
			    BPF_NOEXIST) == -1);
	REQUIRE(errno == EEXIST);
	REQUIRE(close(pair[0]) == 0);
	int ordinary = open("/dev/null", O_RDONLY | O_CLOEXEC);
	REQUIRE(ordinary == pair[0]);
	f.descriptors.push_back(ordinary);
	REQUIRE(f.operation(BPF_MAP_LOOKUP_ELEM, ordinary, output.data()) ==
		-1);
	REQUIRE(errno == ENOTSOCK);
	REQUIRE(f.operation(BPF_MAP_LOOKUP_ELEM, alias, output.data()) == 0);
	REQUIRE(output == input);
	REQUIRE(f.operation(BPF_MAP_UPDATE_ELEM, alias, input.data(),
			    BPF_F_LOCK) == -1);
	REQUIRE(errno == EINVAL);
	REQUIRE(f.operation(BPF_MAP_DELETE_ELEM, alias) == 0);
	REQUIRE(f.operation(BPF_MAP_DELETE_ELEM, alias) == -1);
	REQUIRE(errno == ENOENT);
	REQUIRE(f.operation(BPF_MAP_LOOKUP_ELEM, -1, output.data()) == -1);
	REQUIRE(errno == EBADF);
	REQUIRE(f.operation(BPF_MAP_GET_NEXT_KEY, alias) == -1);
	REQUIRE(errno == 524);
	union bpf_attr a{};
	a.map_fd = f.map;
	a.key = 1;
	a.value = reinterpret_cast<uint64_t>(output.data());
	REQUIRE(f.server.handle_sysbpf(BPF_MAP_LOOKUP_ELEM, &a, sizeof(a)) ==
		-1);
	REQUIRE(errno == EFAULT);
	REQUIRE(f.server.handle_sysbpf(BPF_MAP_GET_NEXT_KEY, &a, sizeof(a)) ==
		-1);
	REQUIRE(errno == EFAULT);
	a.key = reinterpret_cast<uint64_t>(&alias);
	a.value = 1;
	REQUIRE(f.server.handle_sysbpf(BPF_MAP_UPDATE_ELEM, &a, sizeof(a)) ==
		-1);
	REQUIRE(errno == EFAULT);
	REQUIRE(f.operation(BPF_MAP_UPDATE_ELEM, alias, input.data()) == 0);
	REQUIRE(f.server.handle_sysbpf(BPF_MAP_LOOKUP_ELEM, &a, sizeof(a)) ==
		-1);
	REQUIRE(errno == EFAULT);
	int map_alias = f.server.handle_fcntl(f.map, F_DUPFD_CLOEXEC, 3);
	REQUIRE(map_alias >= 0);
	f.descriptors.push_back(map_alias);
	REQUIRE(f.server.handle_close(f.map) == 0);
	f.map = map_alias;
	REQUIRE(f.operation(BPF_MAP_LOOKUP_ELEM, alias, output.data()) == 0);
	REQUIRE(output == input);
}

TEST_CASE("Socket storage reclaims closed owners before pool exhaustion",
	  "[syscall-server][sk-storage]")
{
	require_native_socket_cookie();
	storage_fixture f;
	std::array<uint64_t, 3> value{ 1, 2, 3 };
	int completed = 0;
	for (; completed < 1030; ++completed) {
		int pair[2];
		if (socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, pair))
			break;
		int rc = f.operation(BPF_MAP_UPDATE_ELEM, pair[0], value.data(),
				     BPF_NOEXIST);
		close(pair[0]);
		close(pair[1]);
		if (rc)
			break;
	}
	REQUIRE(completed == 1030);
}
TEST_CASE("Socket storage keeps inherited control state inert until exec",
	  "[syscall-server][sk-storage]")
{
	require_native_socket_cookie();
	storage_fixture f;
	int pair[2];
	REQUIRE(socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, pair) == 0);
	f.descriptors.insert(f.descriptors.end(), { pair[0], pair[1] });
	std::array<uint64_t, 3> value{ 4, 5, 6 }, output{};
	REQUIRE(f.operation(BPF_MAP_UPDATE_ELEM, pair[0], value.data()) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (!child) {
		union bpf_attr a{};
		a.map_fd = f.map;
		a.key = reinterpret_cast<uint64_t>(&pair[0]);
		a.value = reinterpret_cast<uint64_t>(output.data());
		long native =
			syscall(SYS_bpf, BPF_MAP_LOOKUP_ELEM, &a, sizeof(a));
		int native_error = errno;
		long actual = f.server.handle_sysbpf(BPF_MAP_LOOKUP_ELEM, &a,
						     sizeof(a));
		bool same = actual == native && errno == native_error;
		int closed = f.server.handle_close(f.map);
		_exit(same && closed == 0 ? 0 : 1);
	}
	int status;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
	REQUIRE(f.operation(BPF_MAP_LOOKUP_ELEM, pair[0], output.data()) == 0);
	REQUIRE(output == value);
}
TEST_CASE("Socket storage preserves native closes after shared state teardown",
	  "[syscall-server][sk-storage]")
{
	storage_fixture f;
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(bpftime::shm_open_type::SHM_NO_CREATE);
	REQUIRE(f.server.handle_close(-1) == -1);
	REQUIRE(errno == EBADF);
}
#endif
