#pragma once
#include <base_attach_impl.hpp>
#include <syscall_trace_attach_private_data.hpp>
#include <atomic>
#include <platform_utils.hpp>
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

// The trampoline can outlive the published instance.
inline std::atomic<class syscall_trace_attach_impl *>
	global_syscall_trace_attach_impl{};
inline std::atomic<syscall_hooker_func_t> global_orig_syscall{};

struct syscall_trace {
	void *slots;
	ebpf_run_callback *callbacks;
};
extern "C" {
// Rust is the only caller of these inline C++ adapters.
[[gnu::used]] inline void bpftime_trace_store(ebpf_run_callback *slots,
					      size_t i, ebpf_run_callback *src)
{
	slots[i] = src ? std::move(*src) : ebpf_run_callback{};
}
[[gnu::used]] inline void bpftime_trace_run(ebpf_run_callback *slots, size_t i,
					    void *ctx, size_t len)
{
	uint64_t ret = 0;
	slots[i](ctx, len, &ret);
}
[[gnu::used]] inline bool bpftime_trace_enter()
{
	return bpftime_enter_callback();
}
[[gnu::used]] inline void bpftime_trace_leave()
{
	--current_thread_attach_callback_depth;
}
[[gnu::used]] inline void
bpftime_trace_override(decltype(override_return_set_callback::fn) f, void *ctx)
{
	curr_thread_override_return_callback = { f, ctx };
}
[[gnu::used]] inline int bpftime_trace_hash(const char *path)
{
	return rootless::synthetic_tracepoint_id(path);
}

void *bpftime_trace_current(ebpf_run_callback **, syscall_hooker_func_t *);
int bpftime_trace_attach(syscall_trace, int, const syscall_probe *,
			 ebpf_run_callback *);
int bpftime_trace_detach(syscall_trace, int);
void bpftime_trace_process(syscall_trace, bool);
int64_t bpftime_trace_dispatch(syscall_trace, syscall_hooker_func_t,
			       const int64_t *);
}

class syscall_trace_attach_impl final : public base_attach_impl {
	friend void *bpftime_trace_current(ebpf_run_callback **,
					   syscall_hooker_func_t *);
	alignas(8) unsigned char slots[45088]{}; // Rust Slots
	ebpf_run_callback callbacks[1024];
	std::atomic<syscall_hooker_func_t> orig{};

	syscall_trace view()
	{
		return { slots, callbacks };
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

	int detach_by_id(int id) override
	{
		return bpftime_trace_detach(view(), id);
	}
	int create_attach_with_ebpf_callback(ebpf_run_callback &&cb,
					     const attach_private_data &p,
					     int type) override
	{
		using data = syscall_trace_attach_private_data;
		auto *probe = dynamic_cast<const data *>(&p);
		return bpftime_trace_attach(view(), type, probe, &cb);
	}
};
extern "C" {
[[gnu::used]] inline void *bpftime_trace_current(ebpf_run_callback **cb,
						 syscall_hooker_func_t *fn)
{
	if (auto *p = global_syscall_trace_attach_impl.load(
		    std::memory_order_acquire)) {
		*fn = p->orig;
		*cb = p->callbacks;
		return p->slots;
	}
	*fn = global_orig_syscall.load(std::memory_order_relaxed);
	return nullptr;
}
[[gnu::used]] inline bool bpftime_trace_publish(syscall_hooker_func_t fn)
{
	auto *p = global_syscall_trace_attach_impl.load(
		std::memory_order_acquire);
	if (p) {
		p->set_original_syscall_function(fn);
		global_orig_syscall = fn;
	}
	return p;
}
}
} // namespace bpftime::attach
