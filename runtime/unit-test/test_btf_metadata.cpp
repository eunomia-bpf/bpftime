/* SPDX-License-Identifier: MIT */
#include <catch2/catch_test_macros.hpp>
#if defined(__linux__)
#include "syscall_context.hpp"
#include "bpftime_shm.hpp"
#include "assets/btf_test_data.hpp"
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <linux/bpf.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <array>
#include <cstring>
#include <string>
#include <fstream>
#include <json.hpp>
#include <vector>

namespace
{
struct btf_fixture {
	syscall_context server;
	std::vector<int> descriptors;
	std::string name = "bpftime-btf-test-" + std::to_string(getpid());
	btf_fixture()
	{
		setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	}
	~btf_fixture()
	{
		for (int fd : descriptors)
			server.handle_close(fd);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		shm_unlink(name.c_str());
	}
	int load(const void *data, size_t size)
	{
		union bpf_attr attr{};
		attr.btf = reinterpret_cast<uint64_t>(data);
		attr.btf_size = size;
		int fd =
			server.handle_sysbpf(BPF_BTF_LOAD, &attr, sizeof(attr));
		REQUIRE(fd >= 0);
		descriptors.push_back(fd);
		return fd;
	}
	int by_id(uint32_t id)
	{
		union bpf_attr attr{};
		attr.btf_id = id;
		int fd = server.handle_sysbpf(BPF_BTF_GET_FD_BY_ID, &attr,
					      sizeof(attr));
		if (fd >= 0)
			descriptors.push_back(fd);
		return fd;
	}
	bpf_btf_info info(int fd)
	{
		bpf_btf_info result{};
		union bpf_attr attr{};
		attr.info.bpf_fd = fd;
		attr.info.info = reinterpret_cast<uint64_t>(&result);
		attr.info.info_len = sizeof(result);
		REQUIRE(server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == 0);
		return result;
	}
};
} // namespace

TEST_CASE("BTF metadata preserves bytes and partial query contracts",
	  "[syscall-server][btf]")
{
	btf_fixture fixture;
	int_btf_test_data bytes;
	int fd = fixture.load(&bytes, int_btf_test_size);
	auto info = fixture.info(fd);
	REQUIRE(info.id != 0);
	REQUIRE(info.btf_size == int_btf_test_size);
	REQUIRE((fcntl(fd, F_GETFD) & FD_CLOEXEC) != 0);
	std::array<uint8_t, 21> output;
	output.fill(0xa5);
	info.btf = reinterpret_cast<uint64_t>(output.data());
	info.btf_size = 17;
	union bpf_attr attr{};
	attr.info.bpf_fd = fd;
	attr.info.info = reinterpret_cast<uint64_t>(&info);
	attr.info.info_len = sizeof(info) + 16;
	REQUIRE(fixture.server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == 0);
	REQUIRE(attr.info.info_len == sizeof(info));
	REQUIRE(info.btf_size == int_btf_test_size);
	REQUIRE(memcmp(output.data(), &bytes, 17) == 0);
	REQUIRE(output[17] == 0xa5);
	info.btf = 1;
	info.btf_size = 1;
	REQUIRE(fixture.server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == -1);
	REQUIRE(errno == EFAULT);
	attr.info.info = 1;
	REQUIRE(fixture.server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == -1);
	REQUIRE(errno == EFAULT);
	attr = {};
	attr.btf = 1;
	attr.btf_size = int_btf_test_size;
	REQUIRE(fixture.server.handle_sysbpf(BPF_BTF_LOAD, &attr,
					     sizeof(attr)) == -1);
	REQUIRE(errno == EFAULT);
	attr.btf_size = 16 * 1024 * 1024 + 1;
	REQUIRE(fixture.server.handle_sysbpf(BPF_BTF_LOAD, &attr,
					     sizeof(attr)) == -1);
	REQUIRE(errno == E2BIG);
}

TEST_CASE("BTF identity follows aliases and typed map program references",
	  "[syscall-server][btf]")
{
	btf_fixture fixture;
	// The real BTF builder supplies an int, context pointer and entry
	// prototype.
	btf *types = btf__new_empty();
	REQUIRE(types != nullptr);
	int integer = btf__add_int(types, "int", 4, BTF_INT_SIGNED);
	int pointer = btf__add_ptr(types, 0);
	int proto = btf__add_func_proto(types, integer);
	REQUIRE(btf__add_func_param(types, "ctx", pointer) == 0);
	int function = btf__add_func(types, "entry", BTF_FUNC_GLOBAL, proto);
	uint32_t size = 0;
	const void *data = btf__raw_data(types, &size);
	int fd = fixture.load(data, size);
	btf__free(types);
	uint32_t id = fixture.info(fd).id;
	int alias = fixture.server.handle_fcntl(fd, F_DUPFD_CLOEXEC, 3);
	REQUIRE(alias >= 0);
	fixture.descriptors.push_back(alias);
	REQUIRE(fixture.info(alias).id == id);
	int target = open("/dev/null", O_RDONLY | O_CLOEXEC);
	REQUIRE(target >= 0);
	fixture.descriptors.push_back(target);
	REQUIRE(fixture.server.handle_dup3(fd, target, O_CLOEXEC) == target);
	REQUIRE(fixture.info(target).id == id);
	REQUIRE(fixture.server.handle_close(target) == 0);
	union bpf_attr attr{};
	attr.map_type = BPF_MAP_TYPE_ARRAY;
	attr.key_size = 4;
	attr.value_size = 4;
	attr.max_entries = 1;
	attr.btf_fd = alias;
	attr.btf_key_type_id = integer;
	attr.btf_value_type_id = integer;
	int map = fixture.server.handle_sysbpf(BPF_MAP_CREATE, &attr,
					       sizeof(attr));
	REQUIRE(map >= 0);
	fixture.descriptors.push_back(map);
	bpf_map_info map_info{};
	attr = {};
	attr.info.bpf_fd = map;
	attr.info.info = reinterpret_cast<uint64_t>(&map_info);
	attr.info.info_len = sizeof(map_info);
	REQUIRE(fixture.server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == 0);
	REQUIRE(map_info.btf_id == id);
	bpf_insn code[] = { { .code = BPF_ALU64 | BPF_MOV | BPF_K },
			    { .code = BPF_JMP | BPF_EXIT } };
	bpf_func_info func{ 0, static_cast<uint32_t>(function) };
	attr = {};
	attr.prog_type = BPF_PROG_TYPE_SOCKET_FILTER;
	attr.insns = reinterpret_cast<uint64_t>(code);
	attr.insn_cnt = 2;
	attr.license = reinterpret_cast<uint64_t>("GPL");
	attr.prog_btf_fd = fd;
	attr.func_info = reinterpret_cast<uint64_t>(&func);
	attr.func_info_cnt = 1;
	attr.func_info_rec_size = sizeof(func);
	int prog = fixture.server.handle_sysbpf(BPF_PROG_LOAD, &attr,
						sizeof(attr));
	REQUIRE(prog >= 0);
	fixture.descriptors.push_back(prog);
	bpf_prog_info prog_info{};
	attr = {};
	attr.info.bpf_fd = prog;
	attr.info.info = reinterpret_cast<uint64_t>(&prog_info);
	attr.info.info_len = sizeof(prog_info);
	REQUIRE(fixture.server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == 0);
	REQUIRE(prog_info.btf_id == id);
	REQUIRE(fixture.server.handle_close(fd) == 0);
	REQUIRE(fixture.server.handle_close(alias) == 0);
	// A snapshot retains metadata even after every BTF descriptor closes.
	std::string snapshot = "/tmp/bpftime-btf-snapshot-" +
			       std::to_string(getpid()) + ".json";
	REQUIRE(bpftime_export_global_shm_to_json(snapshot.c_str()) == 0);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(
		bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	REQUIRE(bpftime_import_global_shm_from_json(snapshot.c_str()) == 0);
	int snapshot_alias = fixture.by_id(id);
	REQUIRE(snapshot_alias >= 0);
	REQUIRE(fixture.info(snapshot_alias).btf_size == size);
	REQUIRE(fixture.server.handle_close(snapshot_alias) == 0);
	int_btf_test_data fresh;
	int reused = fixture.load(&fresh, int_btf_test_size);
	REQUIRE(reused == fd);
	REQUIRE(fixture.info(reused).id != id);
	int retained = fixture.by_id(id);
	REQUIRE(retained >= 0);
	REQUIRE(fixture.info(retained).id == id);
	REQUIRE(fixture.server.handle_close(retained) == 0);
	REQUIRE(fixture.server.handle_close(map) == 0);
	retained = fixture.by_id(id);
	REQUIRE(retained >= 0);
	REQUIRE(fixture.server.handle_close(retained) == 0);
	REQUIRE(fixture.server.handle_close(prog) == 0);
	REQUIRE(fixture.by_id(id) == -1);
	REQUIRE(errno == ENOENT);
}
TEST_CASE("Program BTF target binding survives queries and snapshots",
	  "[syscall-server][btf][btf_target]")
{
	btf *native = btf__load_vmlinux_btf();
	if (!native || libbpf_get_error(native))
		SKIP("Host BTF is unavailable");
	int target = btf__find_by_name_kind(
		native, "bpf_iter_task_file", BTF_KIND_FUNC);
	btf__free(native);
	if (target < 0)
		SKIP("Host BTF has no task-file iterator target");
	btf_fixture fixture;
	bpf_insn code[] = { { .code = BPF_ALU64 | BPF_MOV | BPF_K },
			    { .code = BPF_JMP | BPF_EXIT } };
	union bpf_attr attr{};
	attr.prog_type = BPF_PROG_TYPE_TRACING;
	attr.expected_attach_type = BPF_TRACE_ITER;
	attr.attach_btf_id = target;
	attr.insns = reinterpret_cast<uint64_t>(code);
	attr.insn_cnt = 2;
	attr.license = reinterpret_cast<uint64_t>("GPL");
	int fd = fixture.server.handle_sysbpf(BPF_PROG_LOAD, &attr, sizeof(attr));
	REQUIRE(fd >= 0);
	fixture.descriptors.push_back(fd);
	bpf_prog_info info{};
	attr = {};
	attr.info.bpf_fd = fd;
	attr.info.info = reinterpret_cast<uint64_t>(&info);
	attr.info.info_len = sizeof(info);
	REQUIRE(fixture.server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == 0);
	REQUIRE(info.attach_btf_id == static_cast<uint32_t>(target));
	std::string snapshot = "/tmp/bpftime-btf-target-" +
			       std::to_string(getpid()) + ".json";
	REQUIRE(bpftime_export_global_shm_to_json(snapshot.c_str()) == 0);
	std::ifstream input(snapshot);
	auto saved = nlohmann::json::parse(input);
	REQUIRE(saved[std::to_string(fd)]["attr"]["expected_attach_type"] ==
		BPF_TRACE_ITER);
	bpftime_destroy_global_shm();
	bpftime_initialize_global_shm(bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	REQUIRE(bpftime_import_global_shm_from_json(snapshot.c_str()) == 0);
	info = {};
	REQUIRE(fixture.server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == 0);
	REQUIRE(info.attach_btf_id == static_cast<uint32_t>(target));
	std::array<uint8_t, sizeof(info)> partial;
	partial.fill(0xa5);
	constexpr size_t offset = offsetof(bpf_prog_info, attach_btf_id);
	attr.info.info = reinterpret_cast<uint64_t>(partial.data());
	attr.info.info_len = offset + 2;
	REQUIRE(fixture.server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == 0);
	REQUIRE(memcmp(partial.data() + offset, &target, 2) == 0);
	REQUIRE(partial[offset + 2] == 0xa5);
	attr.info.info = 1;
	attr.info.info_len = 0;
	REQUIRE(fixture.server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == 0);
	attr.info.info_len = sizeof(info);
	REQUIRE(fixture.server.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &attr,
					     sizeof(attr)) == -1);
	REQUIRE(errno == EFAULT);
}

#endif
