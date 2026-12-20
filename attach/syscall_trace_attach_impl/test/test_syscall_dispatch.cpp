#include <sys/syscall.h>
#include <thread>
#include "bpftime_pt_regs.h"
#include "syscall_trace_attach_private_data.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <syscall_trace_attach_impl.hpp>

#ifdef __linux__
#include <unistd.h>
#endif
using namespace bpftime::attach;

// The dispatcher the text segment transformer installs in the host.
extern "C" int64_t _bpftime__syscall_dispatcher(int64_t, int64_t, int64_t,
						int64_t, int64_t, int64_t,
						int64_t, int64_t, int64_t,
						int64_t);

extern "C" int64_t _bpftime_dummy_syscall(int64_t, int64_t, int64_t, int64_t,
					  int64_t, int64_t, int64_t, int64_t,
					  int64_t, int64_t)
{
	return 0;
}

static int syscall_call_count;
extern "C" int64_t _bpftime_counting_syscall(int64_t, int64_t, int64_t, int64_t,
					     int64_t, int64_t, int64_t, int64_t,
					     int64_t, int64_t)
{
	return ++syscall_call_count;
}

#if defined(__x86_64__)
struct test_pt_regs {
	uint64_t r15, r14, r13, r12, bp, bx, r11, r10, r9, r8, ax, cx, dx,
		si, di, orig_ax, ip, cs, flags, sp, ss;
};

TEST_CASE("do_mmap kprobe receives kernel function arguments")
{
	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_dummy_syscall);
	syscall_trace_attach_private_data data;
	REQUIRE(data.initialize_from_string("do_mmap") == 0);
	test_pt_regs observed = {};
	REQUIRE(attacher.create_attach_with_ebpf_callback(
			[&](const void *p, size_t size, uint64_t *) -> int {
				if (size == sizeof(observed))
					observed = *static_cast<const test_pt_regs *>(p);
				return 0;
			},
			data, ATTACH_SYSCALL_KPROBE) >= 0);
	attacher.dispatch_syscall(SYS_mmap, 0x1000, 0x2000, 3, 0x22, -1, 0,
				  0xabc, 0xdef, 0x123);
	REQUIRE(observed.di == 0);
	REQUIRE(observed.si == 0x1000);
	REQUIRE(observed.dx == 0x2000);
	REQUIRE(observed.cx == 3);
	REQUIRE(observed.r8 == 0x22);
	REQUIRE(observed.ip == 0xabc);
	REQUIRE(observed.sp == 0xdef);
	REQUIRE(observed.bp == 0x123);
}
#endif

#if defined(__x86_64__) || defined(__aarch64__)
TEST_CASE("__sys_connect probes receive direct function arguments")
{
	using bpftime::pt_regs;
	syscall_trace_attach_private_data data;
	REQUIRE(data.initialize_from_string("__sys_connect") == 0);
	REQUIRE(data.sys_nr == SYS_connect);
	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_counting_syscall);
	syscall_call_count = 0;
	pt_regs entry = {}, returned = {};
	int invoked = 0;
	for (auto type : { ATTACH_SYSCALL_KPROBE, ATTACH_SYSCALL_KRETPROBE }) {
		REQUIRE(attacher.create_attach_with_ebpf_callback(
				[&, type](const void *p, size_t size, uint64_t *) -> int {
					if (size == sizeof(pt_regs)) {
						(type == ATTACH_SYSCALL_KPROBE ? entry : returned) =
							*static_cast<const pt_regs *>(p);
						++invoked;
					}
					return 0;
				}, data, type) >= 0);
	}
	REQUIRE(attacher.dispatch_syscall(SYS_connect, 7, 0x2000, 16, 0, 0,
					  0) == 1);
	REQUIRE(invoked == 2);
	REQUIRE(PT_REGS_PARM1(&entry) == 7);
	REQUIRE(PT_REGS_PARM2(&entry) == 0x2000);
	REQUIRE(PT_REGS_PARM3(&entry) == 16);
	REQUIRE(PT_REGS_RC(&returned) == 1);
}
#endif

TEST_CASE("Test syscall dispatch - global")
{
	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_dummy_syscall);

	syscall_trace_attach_private_data data;
	auto id = data.synthetic_id_for_event("raw_syscalls/sys_enter");
	REQUIRE(data.initialize_from_string(std::to_string(id)) == 0);
	REQUIRE(data.is_enter == true);
	REQUIRE(data.sys_nr == -1);
	bool invoked = false;
	int id1 = attacher.create_attach_with_ebpf_callback(
		[&](const void *p, size_t, uint64_t *) -> int {
			invoked = true;
			auto &ctx = *(trace_event_raw_sys_enter *)p;
			REQUIRE(ctx.args[0] == 0xabcd);
			return 0;
		},
		data, ATTACH_SYSCALL_TRACE);
	REQUIRE(id1 >= 0);
	attacher.dispatch_syscall(11, 0xabcd, 0, 0, 0, 0, 0);
	REQUIRE(invoked == true);

	REQUIRE(attacher.detach_by_id(id1) == 0);
	invoked = false;
	attacher.dispatch_syscall(11, 0xabcd, 0, 0, 0, 0, 0);
	REQUIRE(invoked == false);
}

TEST_CASE("Test syscall dispatch - multiple")
{
	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_dummy_syscall);

	syscall_trace_attach_private_data data_global_enter, data_read_enter,
		data_write_enter, data_read_exit;
	auto init = [](auto &data, const char *event, int nr, bool enter) {
		int id = data.synthetic_id_for_event(event);
		REQUIRE(id > 0);
		REQUIRE(data.initialize_from_string(std::to_string(id)) == 0);
		REQUIRE(data.sys_nr == nr);
		REQUIRE(data.is_enter == enter);
	};
	init(data_global_enter, "raw_syscalls/sys_enter", -1, true);
	init(data_read_enter, "syscalls/sys_enter_read", SYS_read, true);
	init(data_write_enter, "syscalls/sys_enter_write", SYS_write, true);
	init(data_read_exit, "syscalls/sys_exit_read", SYS_read, false);
	int invoke_cnt = 0;
	int id_global_enter = attacher.create_attach_with_ebpf_callback(
		[&](const void *p, size_t, uint64_t *) -> int {
			invoke_cnt++;
			return 0;
		},
		data_global_enter, ATTACH_SYSCALL_TRACE);
	REQUIRE(id_global_enter >= 0);

	int id_read_enter = attacher.create_attach_with_ebpf_callback(
		[&](const void *p, size_t, uint64_t *) -> int {
			invoke_cnt++;
			return 0;
		},
		data_read_enter, ATTACH_SYSCALL_TRACE);
	REQUIRE(id_read_enter >= 0);

	int id_write_enter = attacher.create_attach_with_ebpf_callback(
		[&](const void *p, size_t, uint64_t *) -> int {
			invoke_cnt++;
			return 0;
		},
		data_write_enter, ATTACH_SYSCALL_TRACE);
	REQUIRE(id_write_enter >= 0);

	int id_read_exit = attacher.create_attach_with_ebpf_callback(
		[&](const void *p, size_t, uint64_t *) -> int {
			invoke_cnt++;
			return 0;
		},
		data_read_exit, ATTACH_SYSCALL_TRACE);
	REQUIRE(id_read_exit >= 0);

	SECTION("call to read")
	{
		// Dispatch a call to read
		attacher.dispatch_syscall(SYS_read, 0, 0, 0, 0, 0, 0);
		REQUIRE(invoke_cnt == 3);
	}
	SECTION("call to write")
	{
		// Dispatch a call to write
		attacher.dispatch_syscall(SYS_write, 0, 0, 0, 0, 0, 0);
		REQUIRE(invoke_cnt == 2);
	}
	SECTION("call to clone")
	{
		// Dispatch a call to clone
		attacher.dispatch_syscall(SYS_clone, 0, 0, 0, 0, 0, 0);
		REQUIRE(invoke_cnt == 1);
	}

	REQUIRE(attacher.detach_by_id(id_global_enter) == 0);
	invoke_cnt = 0;
	attacher.dispatch_syscall(SYS_read, 0, 0, 0, 0, 0, 0);
	REQUIRE(invoke_cnt == 2);

	REQUIRE(attacher.detach_by_id(id_read_enter) == 0);
	REQUIRE(attacher.detach_by_id(id_read_exit) == 0);
	invoke_cnt = 0;
	attacher.dispatch_syscall(SYS_read, 0, 0, 0, 0, 0, 0);
	REQUIRE(invoke_cnt == 0);

	invoke_cnt = 0;
	attacher.dispatch_syscall(SYS_write, 0, 0, 0, 0, 0, 0);
	REQUIRE(invoke_cnt == 1);

	REQUIRE(attacher.detach_by_id(id_write_enter) == 0);
	invoke_cnt = 0;
	attacher.dispatch_syscall(SYS_write, 0, 0, 0, 0, 0, 0);
	REQUIRE(invoke_cnt == 0);
}

TEST_CASE("A failing exit callback is contained")
{
	syscall_trace_attach_private_data data;
	data.sys_nr = 11;
	data.is_enter = false;
	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_counting_syscall);
	REQUIRE(attacher.create_attach_with_ebpf_callback(
			[&](const void *, size_t, uint64_t *) -> int {
				errno = EIO;
				return -EIO;
			},
			data, ATTACH_SYSCALL_TRACE) >= 0);
	int later_callback_count = 0;
	data.sys_nr = -1;
	REQUIRE(attacher.create_attach_with_ebpf_callback(
			[&](const void *, size_t, uint64_t *) -> int {
				return ++later_callback_count;
			},
			data, ATTACH_SYSCALL_TRACE) >= 0);
	syscall_call_count = 0;
	errno = EBUSY;
	auto result = attacher.dispatch_syscall(11, 0, 0, 0, 0, 0, 0);
	REQUIRE(errno == EBUSY);
	REQUIRE(result == 1);
	REQUIRE(syscall_call_count == 1);
	REQUIRE(later_callback_count == 1);
	REQUIRE(!curr_thread_override_return_callback.has_value());
}

TEST_CASE("Scheduler lifecycle tracepoints are dispatched")
{
	REQUIRE(offsetof(trace_event_raw_sched_process_fork, parent_pid) == 24);
	REQUIRE(offsetof(trace_event_raw_sched_process_fork, child_pid) == 44);
	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_counting_syscall);
	bool fork_invoked = false;
	bool exec_invoked = false;
	bool exit_invoked = false;
	size_t fork_ctx_size = 0;
	size_t exec_ctx_size = 0;
	size_t exit_ctx_size = 0;
	int parent_pid = 0;
	int child_pid = 0;
	syscall_trace_attach_private_data fork_data;
	fork_data.event = syscall_trace_event::sched_process_fork;
	int fork_id = attacher.create_attach_with_ebpf_callback(
		[&](const void *p, size_t size, uint64_t *) -> int {
			auto &ctx = *static_cast<
				const trace_event_raw_sched_process_fork *>(p);
			fork_ctx_size = size;
			parent_pid = ctx.parent_pid;
			child_pid = ctx.child_pid;
			fork_invoked = true;
			return 0;
		},
		fork_data, ATTACH_SYSCALL_TRACE);
	REQUIRE(fork_id >= 0);
	syscall_trace_attach_private_data exec_data;
	exec_data.event = syscall_trace_event::sched_process_exec;
	int exec_id = attacher.create_attach_with_ebpf_callback(
		[&](const void *, size_t size, uint64_t *) -> int {
			exec_ctx_size = size;
			exec_invoked = true;
			return 0;
		},
		exec_data, ATTACH_SYSCALL_TRACE);
	REQUIRE(exec_id >= 0);
	syscall_trace_attach_private_data exit_data;
	exit_data.event = syscall_trace_event::sched_process_exit;
	int exit_id = attacher.create_attach_with_ebpf_callback(
		[&](const void *, size_t size, uint64_t *) -> int {
			exit_ctx_size = size;
			exit_invoked = true;
			errno = EIO;
			return 0;
		},
		exit_data, ATTACH_SYSCALL_TRACE);
	REQUIRE(exit_id >= 0);

	syscall_call_count = 0;
	REQUIRE(attacher.dispatch_syscall(SYS_clone, 0, 0, 0, 0, 0, 0) == 1);
	attacher.dispatch_process_exec();
	attacher.dispatch_process_exit();
	REQUIRE(fork_invoked);
	REQUIRE(exec_invoked);
	REQUIRE(exit_invoked);
	REQUIRE(fork_ctx_size == sizeof(trace_event_raw_sched_process_fork));
	REQUIRE(exec_ctx_size == sizeof(trace_entry));
	REQUIRE(exit_ctx_size == sizeof(trace_entry));
	REQUIRE(parent_pid > 0);
	REQUIRE(child_pid == 1);

	for (int nr : { SYS_exit, SYS_exit_group }) {
		exit_invoked = false;
		errno = EBUSY;
		attacher.dispatch_syscall(nr, 0, 0, 0, 0, 0, 0);
		REQUIRE(errno == EBUSY);
		REQUIRE(exit_invoked);
	}

	REQUIRE(attacher.detach_by_id(fork_id) == 0);
	REQUIRE(attacher.detach_by_id(exec_id) == 0);
	REQUIRE(attacher.detach_by_id(exit_id) == 0);
}

TEST_CASE("Reentrant syscall dispatch skips nested callbacks")
{
	// Reproduces issue #165: a userspace program that attaches its own
	// tracepoint issues the attaching bpf() syscall while the agent is
	// already dispatching a syscall on the same thread. The nested dispatch
	// must not re-enter the callback machinery; it runs the original syscall
	// only, and the host process keeps running.
	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_counting_syscall);

	// Global enter callback (sys_nr -1). Construct the private data
	// directly so the test does not depend on the tracefs name table,
	// which is unavailable in rootless/container CI environments.
	syscall_trace_attach_private_data data;
	data.sys_nr = -1;
	data.is_enter = true;

	int outer_callbacks = 0;
	int nested_ret = 0;
	bool inside_callback = false;
	int id = attacher.create_attach_with_ebpf_callback(
		[&](const void *, size_t, uint64_t *) -> int {
			outer_callbacks++;
			if (!inside_callback) {
				inside_callback = true;
				nested_ret = (int)attacher.dispatch_syscall(
					12, 0, 0, 0, 0, 0, 0);
				inside_callback = false;
			}
			return 0;
		},
		data, ATTACH_SYSCALL_TRACE);
	REQUIRE(id >= 0);

	syscall_call_count = 0;
	int64_t ret = attacher.dispatch_syscall(11, 0, 0, 0, 0, 0, 0);
	REQUIRE(outer_callbacks == 1);
	REQUIRE(nested_ret == 1);
	REQUIRE(ret == 2);
	REQUIRE(syscall_call_count == 2);
	REQUIRE(attacher.detach_by_id(id) == 0);
}

TEST_CASE("Independent syscalls each run their callbacks after reentry")
{
	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_dummy_syscall);

	// Direct construction keeps the test independent of the tracefs
	// name table (see the reentrancy case above).
	syscall_trace_attach_private_data data;
	data.sys_nr = -1;
	data.is_enter = true;

	int callback_count = 0;
	int id = attacher.create_attach_with_ebpf_callback(
		[&](const void *, size_t, uint64_t *) -> int {
			callback_count++;
			return 0;
		},
		data, ATTACH_SYSCALL_TRACE);
	REQUIRE(id >= 0);

	attacher.dispatch_syscall(11, 0, 0, 0, 0, 0, 0);
	attacher.dispatch_syscall(11, 0, 0, 0, 0, 0, 0);
	REQUIRE(callback_count == 2);
	REQUIRE(attacher.detach_by_id(id) == 0);
}

TEST_CASE("The trampoline survives a teardown that clears the global")
{
	// Reproduces issue #773: the published instance is cleared at detach and
	// at process exit while the injected host keeps issuing syscalls through
	// the trampoline. That must run the original syscall rather than throw
	// std::bad_optional_access or call through a destroyed instance.
	REQUIRE(global_syscall_trace_attach_impl.load() == nullptr);

	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_counting_syscall);
	attacher.set_to_global();
	REQUIRE(global_syscall_trace_attach_impl.load() == &attacher);

	syscall_call_count = 0;
	REQUIRE(_bpftime__syscall_dispatcher(11, 0, 0, 0, 0, 0, 0, 0, 0,
					     0) == 1);
	REQUIRE(syscall_call_count == 1);

	// Teardown: the instance goes away, the original syscall stays
	// reachable, and the next dispatched call runs it.
	global_syscall_trace_attach_impl.store(nullptr);
	REQUIRE(_bpftime__syscall_dispatcher(11, 0, 0, 0, 0, 0, 0, 0, 0,
					     0) == 2);
	REQUIRE(syscall_call_count == 2);

	// With no published original either, the trampoline still returns
	// instead of throwing.
	global_orig_syscall.store(nullptr);
	REQUIRE(_bpftime__syscall_dispatcher(11, 0, 0, 0, 0, 0, 0, 0, 0,
					     0) == -ENOSYS);
}

#if defined(__x86_64__) || defined(__aarch64__)
TEST_CASE("__sys_accept4 probes cover accept and accept4 with direct arguments")
{
	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_counting_syscall);
	syscall_trace_attach_private_data data;
	REQUIRE(data.initialize_from_string("__sys_accept4") == 0);
	bpftime::pt_regs observed = {};
	int enters = 0, exits = 0;
	int64_t observed_ret = 0;
	int entry = attacher.create_attach_with_ebpf_callback(
		[&](const void *p, size_t, uint64_t *) {
			observed = *static_cast<const bpftime::pt_regs *>(p);
			++enters;
			return 0;
		},
		data, ATTACH_SYSCALL_KPROBE);
	int exit = attacher.create_attach_with_ebpf_callback(
		[&](const void *p, size_t, uint64_t *) {
			observed_ret = PT_REGS_RC(
				static_cast<const bpftime::pt_regs *>(p));
			++exits;
			return 0;
		},
		data, ATTACH_SYSCALL_KRETPROBE);
	REQUIRE(entry >= 0);
	REQUIRE(exit >= 0);
	syscall_call_count = 0;
	constexpr int numbers[] = {
		SYS_accept4,
#ifdef SYS_accept
		SYS_accept,
#endif
	};
	for (int nr : numbers) {
		INFO(nr);
		int64_t ret = attacher.dispatch_syscall(nr, 7, 0x2000, 0x3000,
							0x80000, 0, 0);
		REQUIRE(PT_REGS_PARM1(&observed) == 7);
		REQUIRE(PT_REGS_PARM2(&observed) == 0x2000);
		REQUIRE(PT_REGS_PARM3(&observed) == 0x3000);
		REQUIRE(PT_REGS_PARM4(&observed) ==
			(nr != SYS_accept4 ? 0 : 0x80000));
		REQUIRE(enters == syscall_call_count);
		REQUIRE(exits == syscall_call_count);
		REQUIRE(observed_ret == ret);
	}
	REQUIRE(attacher.detach_by_id(entry) == 0);
	REQUIRE(attacher.detach_by_id(exit) == 0);
	const int before = syscall_call_count;
	for (int nr : numbers)
		attacher.dispatch_syscall(nr, 7, 0, 0, 0, 0, 0);
	REQUIRE(enters == before);
	REQUIRE(exits == before);
}
#endif

TEST_CASE("An in-flight callback survives concurrent detach")
{
	syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(_bpftime_dummy_syscall);
	syscall_trace_attach_private_data data;
	int detached = -1, calls = 0;
	int id = attacher.create_attach_with_ebpf_callback(
		[&](void *, size_t, uint64_t *) {
			std::thread writer(
				[&] { detached = attacher.detach_by_id(id); });
			writer.join();
			return ++calls;
		},
		data, ATTACH_SYSCALL_TRACE);
	REQUIRE(id > 0);
	attacher.dispatch_syscall(SYS_read, 0, 0, 0, 0, 0, 0);
	REQUIRE(detached == 0);
	attacher.dispatch_syscall(SYS_read, 0, 0, 0, 0, 0, 0);
	REQUIRE(calls == 1);
}

TEST_CASE("Entry and exit overrides preserve host errno")
{
	for (bool enter : { true, false }) {
		syscall_trace_attach_impl attacher;
		attacher.set_original_syscall_function(
			_bpftime_counting_syscall);
		syscall_trace_attach_private_data data;
		data.is_enter = enter;
		REQUIRE(attacher.create_attach_with_ebpf_callback(
				[](void *, size_t, uint64_t *) {
					errno = EIO;
					return int(bpftime_set_retval(42));
				},
				data, ATTACH_SYSCALL_TRACE) > 0);
		syscall_call_count = 0;
		errno = EBUSY;
		auto ret =
			attacher.dispatch_syscall(SYS_read, 0, 0, 0, 0, 0, 0);
		REQUIRE(errno == EBUSY);
		REQUIRE(ret == 42);
		REQUIRE(syscall_call_count == (enter ? 0 : 1));
		REQUIRE_FALSE(curr_thread_override_return_callback.has_value());
	}
}
