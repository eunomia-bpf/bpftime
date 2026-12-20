#include "platform_utils.hpp"
#include <fstream>
#include <sys/syscall.h>
#include "syscall_trace_attach_private_data.hpp"
#include <cerrno>
#include <catch2/catch_test_macros.hpp>
#include <syscall_trace_attach_impl.hpp>
#include <string>
using namespace bpftime::attach;

TEST_CASE("Test resolving private data")
{
	syscall_trace_attach_private_data data;
	auto resolve = [&](const char *name) {
		std::string path = std::string("/sys/kernel/tracing/events/") +
				   name + "/id";
		int id;
		if (!(std::ifstream(path) >> id))
			id = bpftime::rootless::synthetic_tracepoint_id(path);
		REQUIRE(data.initialize_from_string(std::to_string(id)) == 0);
	};
	resolve("raw_syscalls/sys_enter");
	REQUIRE(data.is_enter);
	REQUIRE(data.sys_nr == -1);
	resolve("raw_syscalls/sys_exit");
	REQUIRE_FALSE(data.is_enter);
	REQUIRE(data.sys_nr == -1);
	resolve("syscalls/sys_enter_read");
	REQUIRE(data.is_enter);
	REQUIRE(data.sys_nr == SYS_read);
	resolve("sched/sched_process_fork");
	REQUIRE(data.event == syscall_trace_event::sched_process_fork);
	resolve("sched/sched_process_exec");
	REQUIRE(data.event == syscall_trace_event::sched_process_exec);
	resolve("sched/sched_process_exit");
	REQUIRE(data.event == syscall_trace_event::sched_process_exit);
	REQUIRE(data.sys_nr == -1);
	SECTION("kernel do_mmap name")
	{
		REQUIRE(data.initialize_from_string("do_mmap") == 0);
		REQUIRE(data.sys_nr == SYS_mmap);
		REQUIRE(data.kprobe_abi == syscall_kprobe_abi::do_mmap);
	}
	SECTION("kernel do_munmap name")
	{
		REQUIRE(data.initialize_from_string("do_munmap") == 0);
		REQUIRE(data.sys_nr == SYS_munmap);
		REQUIRE(data.kprobe_abi == syscall_kprobe_abi::do_munmap);
	}
}

TEST_CASE("Invalid syscall trace private data returns an error")
{
	syscall_trace_attach_private_data data;
	REQUIRE(data.initialize_from_string("") == -EINVAL);
	REQUIRE(data.initialize_from_string("not-a-tracepoint") == -EINVAL);
	REQUIRE(data.initialize_from_string("123suffix") == -EINVAL);
}
