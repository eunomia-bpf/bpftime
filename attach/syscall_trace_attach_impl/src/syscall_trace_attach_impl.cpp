// SPDX-License-Identifier: MIT
#include "syscall_trace_attach_impl.hpp"
#include "platform_utils.hpp"
using namespace bpftime::attach;
extern "C" {
void bpftime_trace_store(ebpf_run_callback *slots, size_t i,
			 ebpf_run_callback *src)
{
	slots[i] = src ? std::move(*src) : ebpf_run_callback{};
}
void bpftime_trace_run(ebpf_run_callback *slots, size_t i, void *ctx,
		       size_t len)
{
	uint64_t ret = 0;
	slots[i](ctx, len, &ret);
}
bool bpftime_trace_enter()
{
	return bpftime_enter_callback();
}
void bpftime_trace_leave()
{
	--current_thread_attach_callback_depth;
}
void bpftime_trace_override(decltype(override_return_set_callback::fn) f,
			    void *ctx)
{
	curr_thread_override_return_callback = { f, ctx };
}
int bpftime_trace_hash(const char *path)
{
	return bpftime::rootless::synthetic_tracepoint_id(path);
}
int64_t _bpftime__syscall_dispatcher(int64_t nr, int64_t a, int64_t b,
				     int64_t c, int64_t d, int64_t e, int64_t f,
				     int64_t ip, int64_t sp, int64_t bp)
{
	if (auto *p = global_syscall_trace_attach_impl.load(
		    std::memory_order_acquire))
		return p->dispatch_syscall(nr, a, b, c, d, e, f, ip, sp, bp);
	auto orig = global_orig_syscall.load(std::memory_order_relaxed);
	return orig ? orig(nr, a, b, c, d, e, f, ip, sp, bp) : -ENOSYS;
}
void _bpftime__setup_syscall_hooker_callback(syscall_hooker_func_t *hook)
{
	auto *p = global_syscall_trace_attach_impl.load(
		std::memory_order_acquire);
	if (p && hook) {
		p->publish_original_syscall(*hook);
		*hook = _bpftime__syscall_dispatcher;
	}
}
}
