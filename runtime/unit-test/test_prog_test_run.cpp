#include "catch2/catch_test_macros.hpp"
#if defined(__linux__)
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "syscall_context.hpp"
#include <linux/bpf.h>
#include <ebpf-vm.h>
#include <cstring>
#include <array>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

namespace
{
struct run_fixture {
	syscall_context server;
	std::vector<int> fds;
	std::string name;
	run_fixture()
	{
		name = getenv("BPFTIME_GLOBAL_SHM_NAME") ?
			       getenv("BPFTIME_GLOBAL_SHM_NAME") :
			       ("bpftime-test-run-" + std::to_string(getpid()));
		setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
		union bpf_attr a{};
		server.handle_sysbpf(BPF_MAP_CREATE, &a, sizeof(a));
	}
	~run_fixture()
	{
		for (auto it = fds.rbegin(); it != fds.rend(); ++it)
			server.handle_close(*it);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		shm_unlink(name.c_str());
	}
	int load(const std::vector<ebpf_inst> &code,
		 int type = BPF_PROG_TYPE_SOCKET_FILTER)
	{
		union bpf_attr a{};
		a.prog_type = type;
		a.insns = (uintptr_t)code.data();
		a.insn_cnt = static_cast<uint32_t>(code.size());
		a.license = (uintptr_t)"GPL";
		int fd = server.handle_sysbpf(BPF_PROG_LOAD, &a, sizeof(a));
		REQUIRE(fd >= 0);
		fds.push_back(fd);
		return fd;
	}
	long run(union bpf_attr &a)
	{
		return server.handle_sysbpf(BPF_PROG_TEST_RUN, &a, sizeof(a));
	}
};
} // namespace
TEST_CASE("Socket test run returns values and kernel packet copy counts",
	  "[prog-test-run]")
{
	run_fixture f;
	int prog = f.load({ { 0xb7, 0, 0, 0, 42 }, { 0x95, 0, 0, 0, 0 } });
	std::array<uint8_t, 18> input{}, output{};
	input.fill(0xaa);
	input[14] = 1;
	input[15] = 2;
	input[16] = 3;
	input[17] = 4;
	output.fill(0xcc);
	union bpf_attr a{};
	a.test.prog_fd = prog;
	a.test.data_in = (uintptr_t)input.data();
	a.test.data_size_in = input.size();
	a.test.data_out = (uintptr_t)output.data();
	a.test.data_size_out = output.size();
	a.test.repeat = 3;
	a.test.duration = UINT32_MAX;
	const long initial = f.run(a);
	INFO("test_run errno=" << errno);
	REQUIRE(initial == 0);
	REQUIRE(a.test.retval == 42);
	REQUIRE(a.test.data_size_out == 18);
	REQUIRE(a.test.duration != UINT32_MAX);
	a.test.data_size_out = 0;
	REQUIRE(f.run(a) == 0);
	REQUIRE(a.test.data_size_out == input.size());
	for (int i = 0; i < 14; i++)
		REQUIRE(output[i] == 0);
	for (int i = 14; i < 18; i++)
		REQUIRE(output[i] == input[i]);
	a.test.data_size_out = 4;
	output.fill(0xcc);
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == ENOSPC);
	REQUIRE(a.test.data_size_out == 18);
	REQUIRE(output[3] == 0);
	REQUIRE(output[4] == 0xcc);
	a.test.data_out = 1;
	a.test.data_size_out = 18;
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == EFAULT);
	a.test.data_out = 0;
	a.test.data_in = 1;
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == EFAULT);
	a.test.data_in = (uintptr_t)input.data();
	a.test.data_size_in = 13;
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == EINVAL);
	a.test.data_size_in = 18;
	a.test.flags = 1;
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == EINVAL);
	a.test.flags = 0;
	a.test.cpu = 1;
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == EINVAL);
	a.test.cpu = 0;
	a.test.ctx_size_in = 4;
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == EINVAL);
	a.test.ctx_in = (uintptr_t)input.data();
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == EOPNOTSUPP);
	a.test.ctx_size_in = 0;
	a.test.ctx_in = 0;
	a.test.prog_fd = UINT32_MAX;
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == EBADF);
	REQUIRE(f.server.handle_sysbpf(BPF_PROG_TEST_RUN,
				       reinterpret_cast<union bpf_attr *>(1),
				       sizeof(a)) == -1);
	REQUIRE(errno == EFAULT);
	a.test.prog_fd = prog;
	alignas(union bpf_attr) std::array<uint8_t, sizeof(a) + 8> extended{};
	memcpy(extended.data(), &a, sizeof(a));
	REQUIRE(f.server.handle_sysbpf(
			BPF_PROG_TEST_RUN,
			reinterpret_cast<union bpf_attr *>(extended.data()),
			extended.size()) == 0);
	extended.back() = 1;
	REQUIRE(f.server.handle_sysbpf(
			BPF_PROG_TEST_RUN,
			reinterpret_cast<union bpf_attr *>(extended.data()),
			extended.size()) == -1);
	REQUIRE(errno == E2BIG);
}
TEST_CASE("Socket test run rejects programs requiring packet context",
	  "[prog-test-run]")
{
	run_fixture f;
	std::array<uint8_t, 14> packet{};
	union bpf_attr a{};
	a.test.data_in = (uintptr_t)packet.data();
	a.test.data_size_in = packet.size();
	a.test.prog_fd = f.load({ { 0x61, 0, 1, 0, 0 }, { 0x95, 0, 0, 0, 0 } });
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == EOPNOTSUPP);
	a.test.prog_fd = f.load({ { 0xb7, 0, 0, 0, 42 }, { 0x95, 0, 0, 0, 0 } },
				BPF_PROG_TYPE_KPROBE);
	REQUIRE(f.run(a) == -1);
	REQUIRE(errno == 524);
}
TEST_CASE("Socket test run executes ring buffer flush programs",
	  "[prog-test-run]")
{
	run_fixture f;
	union bpf_attr map{};
	map.map_type = BPF_MAP_TYPE_RINGBUF;
	map.max_entries = 4096;
	int ring = f.server.handle_sysbpf(BPF_MAP_CREATE, &map, sizeof(map));
	REQUIRE(ring >= 0);
	f.fds.push_back(ring);
	// Discard context, publish a command word, return the sign bit of
	// errno.
	int prog = f.load({ { 0xb7, 1, 0, 0, 0 },
			    { 0x7b, 10, 1, -8, 0 },
			    { 0xb7, 1, 0, 0, 4 },
			    { 0x63, 10, 1, -8, 0 },
			    { 0x18, 1, 1, 0, ring },
			    { 0, 0, 0, 0, 0 },
			    { 0xbf, 2, 10, 0, 0 },
			    { 0x07, 2, 0, 0, -8 },
			    { 0xb7, 3, 0, 0, 8 },
			    { 0xb7, 4, 0, 0, 0 },
			    { 0x85, 0, 0, 0, 130 },
			    { 0x77, 0, 0, 0, 63 },
			    { 0x95, 0, 0, 0, 0 } });
	std::array<uint8_t, 14> packet{};
	union bpf_attr a{};
	a.test.prog_fd = prog;
	a.test.data_in = (uintptr_t)packet.data();
	a.test.data_size_in = packet.size();
	const long initial = f.run(a);
	INFO("test_run errno=" << errno);
	REQUIRE(initial == 0);
	REQUIRE(a.test.retval == 0);
	uint64_t observed = 0;
	auto read = [](void *ctx, void *data, size_t size) {
		if (size == 8)
			memcpy(ctx, data, 8);
		return 0;
	};
	{
		bpftime::shm_write_window_guard shm_window;
		REQUIRE(bpftime_poll_from_ringbuf(ring, &observed, read) == 1);
	}
	REQUIRE(observed == 4);
	std::array<std::thread, 4> workers;
	std::array<int, 4> results{};
	for (int i = 0; i < 4; i++)
		workers[i] = std::thread([&, i] {
			auto request = a;
			for (int j = 0; j < 7; j++)
				if (f.run(request) || request.test.retval)
					results[i]++;
		});
	for (auto &t : workers)
		t.join();
	for (int result : results)
		REQUIRE(result == 0);
	int count = 0;
	auto count_event = [](void *ctx, void *, size_t) {
		++*static_cast<int *>(ctx);
		return 0;
	};
	{
		bpftime::shm_write_window_guard shm_window;
		REQUIRE(bpftime_poll_from_ringbuf(ring, &count, count_event) == 28);
	}
	REQUIRE(count == 28);
}
#endif
