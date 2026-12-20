#ifndef _BPFTIME_SYSCALL_TRACE_ATTACH_PRIVATE_DATA_HPP
#define _BPFTIME_SYSCALL_TRACE_ATTACH_PRIVATE_DATA_HPP
#include <attach_private_data.hpp>
#include <cstdint>
#include <bpftime_attach_rs.h>
namespace bpftime
{
namespace attach
{
namespace syscall_kprobe_abis { enum type : int32_t {
	syscall_wrapper,
	do_mmap,
	do_munmap,
	sys_connect,
	sys_accept4,
}; }
using syscall_kprobe_abi = syscall_kprobe_abis::type;

namespace syscall_trace_events { enum type : int32_t {
	syscall,
	sched_process_fork,
	sched_process_exec,
	sched_process_exit,
}; }
using syscall_trace_event = syscall_trace_events::type;

// Parsed fields live in the generated C descriptor; callers invoke the C parser.
struct syscall_trace_attach_private_data : public attach_private_data, public bpftime_attach_syscall_spec {
private:
    // The obsolete generic factory must fail at compile time after a merge.
    using attach_private_data::initialize_from_string;
public:
	syscall_trace_attach_private_data() : bpftime_attach_syscall_spec{-1, 1, 0, 0} {}
	// Kernel trace_entry IDs are 16-bit. Reserve a disjoint positive range
	// for rootless IDs, decoded before consulting tracefs or callback arrays.
	static constexpr int32_t synthetic_id_base = 0x40000000;
	// Syscall id to be attached. -1 for all syscalls
	// True for syscall entry, false for syscall exit
	// Kernel functions such as do_mmap use the normal function-call ABI,
	// unlike __x64_sys_mmap which receives a nested pt_regs pointer.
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
