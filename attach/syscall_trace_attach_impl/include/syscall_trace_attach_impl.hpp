#ifndef _BPFTIME_SYSCALL_TRACE_ATTACH_IMPL_HPP
#define _BPFTIME_SYSCALL_TRACE_ATTACH_IMPL_HPP
#include <base_attach_impl.hpp>
#include <syscall_trace_attach_private_data.hpp>
#include <atomic>
namespace bpftime
{
namespace attach
{
// Represent the syscall hooker function
using syscall_hooker_func_t = int64_t (*)(int64_t sys_nr, int64_t arg1,
					  int64_t arg2, int64_t arg3,
					  int64_t arg4, int64_t arg5,
					  int64_t arg6, int64_t user_ip,
					  int64_t user_sp, int64_t user_bp);

struct trace_entry {
	short unsigned int type;
	unsigned char flags;
	unsigned char preempt_count;
	int pid;
};
// Used for ebpf arguments
struct trace_event_raw_sys_enter {
	struct trace_entry ent;
	long int id;
	long unsigned int args[6];
	char __data[0];
};
// Used for ebpf arguments
struct trace_event_raw_sys_exit {
	struct trace_entry ent;
	long int id;
	long int ret;
	char __data[0];
};

struct trace_event_raw_sched_process_fork {
	struct trace_entry ent;
	char parent_comm[16];
	int parent_pid;
	char child_comm[16];
	int child_pid;
};

// Attach type id of syscall trace
constexpr size_t ATTACH_SYSCALL_TRACE = 2;
constexpr size_t ATTACH_SYSCALL_KPROBE = 8;
constexpr size_t ATTACH_SYSCALL_KRETPROBE = 9;

// The trampoline can outlive the published instance.
inline std::atomic<class syscall_trace_attach_impl *>
	global_syscall_trace_attach_impl{};
inline std::atomic<syscall_hooker_func_t> global_orig_syscall{};

// Zero-initialized backing storage for Rust Slots. Only Rust accesses it.
struct syscall_slots {
	static constexpr size_t capacity = 1024;
	alignas(8) uint64_t entries[capacity];
	uint32_t readers[8][capacity];
	uint32_t counts[1029], used, next;
};
static_assert(sizeof(syscall_slots) == 45088 && alignof(syscall_slots) == 8);

struct syscall_trace {
	syscall_slots *slots;
	ebpf_run_callback *callbacks;
};
extern "C" {
int bpftime_trace_attach(syscall_trace, int, const syscall_probe *,
			 ebpf_run_callback *);
int bpftime_trace_detach(syscall_trace, int);
void bpftime_trace_process(syscall_trace, bool);
int64_t bpftime_trace_dispatch(syscall_trace, syscall_hooker_func_t,
			       const int64_t *);
}

class syscall_trace_attach_impl final : public base_attach_impl {
	syscall_slots slots{};
	ebpf_run_callback callbacks[syscall_slots::capacity];
	std::atomic<syscall_hooker_func_t> orig{};

	syscall_trace view()
	{
		return { &slots, callbacks };
	}

    public:
	int64_t dispatch_syscall(int64_t nr, int64_t a, int64_t b, int64_t c,
				 int64_t d, int64_t e, int64_t f,
				 int64_t ip = 0, int64_t sp = 0, int64_t bp = 0)
	{
		const int64_t call[] = { nr, a, b, c, d, e, f, ip, sp, bp };
		return bpftime_trace_dispatch(view(), orig.load(), call);
	}
	void dispatch_process_exec()
	{
		bpftime_trace_process(view(), true);
	}
	void dispatch_process_exit()
	{
		bpftime_trace_process(view(), false);
	}
	void set_original_syscall_function(syscall_hooker_func_t fn)
	{
		orig = fn;
	}
	void set_to_global()
	{
		global_orig_syscall = orig.load();
		global_syscall_trace_attach_impl.store(
			this, std::memory_order_release);
	}
	void publish_original_syscall(syscall_hooker_func_t fn)
	{
		orig = fn;
		global_orig_syscall = fn;
	}
	int detach_by_id(int id) override
	{
		return bpftime_trace_detach(view(), id);
	}
	int create_attach_with_ebpf_callback(ebpf_run_callback &&cb,
					     const attach_private_data &p,
					     int type) override
	{
		auto *probe =
			dynamic_cast<const syscall_trace_attach_private_data *>(
				&p);
		return bpftime_trace_attach(view(), type, probe, &cb);
	}
};
} // namespace attach
} // namespace bpftime
#endif
