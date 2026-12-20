#pragma once
#include <base_attach_impl.hpp>
#include <syscall_trace_attach_private_data.hpp>
#include <atomic>
namespace bpftime::attach
{
using syscall_hooker_func_t = int64_t (*)(int64_t, int64_t, int64_t, int64_t,
					  int64_t, int64_t, int64_t, int64_t,
					  int64_t, int64_t);

struct trace_entry {
	short unsigned int type;
	unsigned char flags, preempt_count;
	int pid;
};
struct trace_event_raw_sys_enter {
	struct trace_entry ent;
	long int id;
	long unsigned int args[6];
	char __data[0];
};
struct trace_event_raw_sys_exit {
	struct trace_entry ent;
	long id, ret;
	char __data[0];
};

struct trace_event_raw_sched_process_fork {
	struct trace_entry ent;
	char parent_comm[16];
	int parent_pid;
	char child_comm[16];
	int child_pid;
};

constexpr size_t ATTACH_SYSCALL_TRACE = 2, ATTACH_SYSCALL_KPROBE = 8,
		 ATTACH_SYSCALL_KRETPROBE = 9;

struct syscall_trace;
extern "C" {
// Rust owns both atomics. Teardown clears only the active trace.
extern std::atomic<syscall_trace *> global_syscall_trace_attach_impl;
extern std::atomic<syscall_hooker_func_t> global_orig_syscall;
void bpftime_trace_set_global(syscall_trace *);
int bpftime_trace_attach(syscall_trace *, int, const syscall_probe *,
			 ebpf_run_callback *);
int bpftime_trace_detach(syscall_trace *, int);
void bpftime_trace_process(syscall_trace *, bool);
int64_t bpftime_trace_dispatch(syscall_trace *, const int64_t *);
}

// The published view matches Rust Trace. Only the owner touches std::function
// and the shared callback TLS. No knowledge of the polymorphic layout crosses
// the boundary.
struct syscall_trace {
	ebpf_run_callback *callbacks;
	std::atomic<syscall_hooker_func_t> orig{};
	void (*store)(ebpf_run_callback *, size_t, ebpf_run_callback *) =
		[](ebpf_run_callback *dst, size_t i, ebpf_run_callback *src) {
			dst[i] = src ? std::move(*src) : ebpf_run_callback{};
		};
	void (*run)(ebpf_run_callback *, size_t, void *, size_t) =
		[](ebpf_run_callback *cb, size_t i, void *ctx, size_t len) {
			uint64_t ret = 0;
			cb[i](ctx, len, &ret);
		};
	bool (*enter)() = bpftime_enter_callback;
	void (*leave)() = [] { --current_thread_attach_callback_depth; };
	void (*set_override)(decltype(override_return_set_callback::fn), void *) =
		[](decltype(override_return_set_callback::fn) fn, void *ctx) {
			curr_thread_override_return_callback = { fn, ctx };
		};
	alignas(8) unsigned char slots[45088]{}; // Rust Slots

	int64_t dispatch_syscall(int64_t nr, int64_t a, int64_t b, int64_t c,
				 int64_t d, int64_t e, int64_t f,
				 int64_t ip = 0, int64_t sp = 0, int64_t bp = 0)
	{
		const int64_t call[] = { nr, a, b, c, d, e, f, ip, sp, bp };
		return bpftime_trace_dispatch(this, call);
	}
	void dispatch_process_exec()
	{
		bpftime_trace_process(this, true);
	}
	void dispatch_process_exit()
	{
		bpftime_trace_process(this, false);
	}
	void set_original_syscall_function(syscall_hooker_func_t fn)
	{
		orig = fn;
	}
	void set_to_global()
	{
		bpftime_trace_set_global(this);
	}
};

static_assert(std::is_standard_layout_v<syscall_trace>);
static_assert(offsetof(syscall_trace, slots) == 7 * sizeof(void *));

class syscall_trace_attach_impl final : public base_attach_impl,
				       public syscall_trace {
	ebpf_run_callback storage[1024];

    public:
	syscall_trace_attach_impl() : syscall_trace{ storage } {}

	int detach_by_id(int id) override
	{
		return bpftime_trace_detach(this, id);
	}
	int create_attach_with_ebpf_callback(ebpf_run_callback &&cb,
					     const attach_private_data &p,
					     int type) override
	{
		using data = syscall_trace_attach_private_data;
		auto *probe = dynamic_cast<const data *>(&p);
		return bpftime_trace_attach(this, type, probe, &cb);
	}
};
} // namespace bpftime::attach
