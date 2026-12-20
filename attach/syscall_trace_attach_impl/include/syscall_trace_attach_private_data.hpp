#ifndef _BPFTIME_SYSCALL_TRACE_ATTACH_PRIVATE_DATA_HPP
#define _BPFTIME_SYSCALL_TRACE_ATTACH_PRIVATE_DATA_HPP
#include <attach_private_data.hpp>
#include <cstdint>
namespace bpftime
{
namespace attach
{
enum class syscall_kprobe_abi : uint8_t {
	syscall_wrapper,
	do_mmap,
	do_munmap,
	sys_connect,
	sys_accept4,
};

enum class syscall_trace_event : uint8_t {
	syscall,
	sched_process_fork,
	sched_process_exec,
	sched_process_exit,
};

struct syscall_probe {
	// Syscall id to be attached. -1 for all syscalls
	int sys_nr = -1;
	// True for syscall entry, false for syscall exit
	bool is_enter = true;
	syscall_trace_event event = syscall_trace_event::syscall;
	// Kernel functions such as do_mmap use the normal function-call ABI,
	// unlike __x64_sys_mmap which receives a nested pt_regs pointer.
	syscall_kprobe_abi kprobe_abi = syscall_kprobe_abi::syscall_wrapper;
};
extern "C" int bpftime_trace_parse(const char *, size_t, syscall_probe *);

struct syscall_trace_attach_private_data : attach_private_data, syscall_probe {
	static constexpr int32_t synthetic_id_base = 0x40000000;
	static int32_t synthetic_id_for_event(std::string_view event)
	{
		return bpftime_trace_parse(event.data(), event.size(), nullptr);
	}
	int initialize_from_string(const std::string_view &s) override
	{
		return bpftime_trace_parse(s.data(), s.size(), this);
	}
	std::string to_string() const override
	{
		if (event == syscall_trace_event::sched_process_fork)
			return "sched_process_fork";
		if (event == syscall_trace_event::sched_process_exec)
			return "sched_process_exec";
		if (event == syscall_trace_event::sched_process_exit)
			return "sched_process_exit";
		return std::to_string(sys_nr) + (is_enter ? ":enter" : ":exit");
	}
};
} // namespace attach
} // namespace bpftime
#endif
