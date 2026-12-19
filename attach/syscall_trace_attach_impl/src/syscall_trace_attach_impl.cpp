#include "spdlog/spdlog.h"
#include "syscall_trace_attach_private_data.hpp"
#include <cerrno>
#include <array>
#include <iterator>
#include <optional>
#include <syscall_trace_attach_impl.hpp>
#include "bpftime_pt_regs.hpp"

#ifdef __linux__
#include <asm/unistd.h>  // For architecture-specific syscall numbers
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace bpftime
{
namespace attach
{
std::atomic<syscall_trace_attach_impl *> global_syscall_trace_attach_impl{
	nullptr
};
std::atomic<syscall_hooker_func_t> global_orig_syscall{ nullptr };

// pt_regs is provided by the shared base_attach_impl/bpftime_pt_regs.hpp
// (x86_64/aarch64/riscv/arm), a single ABI layout source of truth.

static bool is_process_creation_syscall(int64_t sys_nr)
{
	switch (sys_nr) {
#ifdef __NR_clone
	case __NR_clone:
#endif
#ifdef __NR_clone3
	case __NR_clone3:
#endif
#ifdef __NR_fork
	case __NR_fork:
#endif
#ifdef __NR_vfork
	case __NR_vfork:
#endif
		return true;
	default:
		return false;
	}
}

void syscall_trace_attach_impl::run_process_fork_callbacks(
	int parent_pid, int child_pid) noexcept
{
	trace_event_raw_sched_process_fork ctx = {};
	ctx.ent.pid = parent_pid;
	ctx.parent_pid = parent_pid;
	ctx.child_pid = child_pid;
	for (auto prog : process_fork_callbacks) {
		auto ctx_copy = ctx;
		uint64_t callback_ret = 0;
		prog->cb(&ctx_copy, sizeof(ctx_copy), &callback_ret);
	}
}

void syscall_trace_attach_impl::run_process_callbacks(
	const std::set<syscall_trace_attach_entry *> &callbacks) noexcept
{
	trace_entry ctx = {};
#ifdef __linux__
	ctx.pid = static_cast<int>(::syscall(SYS_gettid));
#else
	ctx.pid = static_cast<int>(getpid());
#endif
	for (auto prog : callbacks) {
		auto ctx_copy = ctx;
		uint64_t callback_ret = 0;
		prog->cb(&ctx_copy, sizeof(ctx_copy), &callback_ret);
	}
}

void syscall_trace_attach_impl::dispatch_process_exec()
{
	attach_callback_scope callback_scope;
	if (callback_scope.entered())
		run_process_callbacks(process_exec_callbacks);
}

void syscall_trace_attach_impl::dispatch_process_exit()
{
	attach_callback_scope callback_scope;
	if (callback_scope.entered())
		run_process_callbacks(process_exit_callbacks);
}

int64_t syscall_trace_attach_impl::dispatch_syscall(int64_t sys_nr,
						    int64_t arg1, int64_t arg2,
						    int64_t arg3, int64_t arg4,
						    int64_t arg5, int64_t arg6,
						    int64_t user_ip,
						    int64_t user_sp,
						    int64_t user_bp)
{
	if (sys_nr < 0 ||
	    sys_nr >= static_cast<int64_t>(std::size(sys_enter_callbacks))) {
		return orig_syscall(sys_nr, arg1, arg2, arg3, arg4, arg5, arg6,
				    user_ip, user_sp, user_bp);
	}
	const bool run_enter = !sys_enter_callbacks[sys_nr].empty() ||
			       !global_enter_callbacks.empty();
	const bool run_exit = !sys_exit_callbacks[sys_nr].empty() ||
			      !global_exit_callbacks.empty();
	const bool run_process_fork =
		!process_fork_callbacks.empty() &&
		is_process_creation_syscall(sys_nr);
#ifdef __linux__
	const bool run_process_exit = !process_exit_callbacks.empty() &&
		(sys_nr == __NR_exit_group || sys_nr == __NR_exit);
#else
	const bool run_process_exit = false;
#endif
	if (!run_enter && !run_exit && !run_process_fork && !run_process_exit) {
		return orig_syscall(sys_nr, arg1, arg2, arg3, arg4, arg5, arg6,
				    user_ip, user_sp, user_bp);
	}
	attach_callback_scope callback_scope;
	if (!callback_scope.entered())
		return orig_syscall(sys_nr, arg1, arg2, arg3, arg4, arg5, arg6,
				    user_ip, user_sp, user_bp);
	// Raw tracepoint callback: builds a stack-local pt_regs snapshot and
	// passes the raw ABI (pt_regs pointer, entry nr or exit value).
	auto run_raw = [&](syscall_trace_attach_entry *prog, int64_t value,
			   bool exiting) noexcept {
#if defined(__x86_64__) || defined(__aarch64__)
		pt_regs regs = {};
#if defined(__x86_64__)
		regs.di = arg1;
		regs.si = arg2;
		regs.dx = arg3;
		regs.r10 = arg4;
		regs.r8 = arg5;
		regs.r9 = arg6;
		regs.orig_ax = sys_nr;
		regs.ax = exiting ? value : -ENOSYS;
		regs.ip = user_ip;
		regs.sp = user_sp;
		regs.bp = user_bp;
		regs.cs = 0x33;
		regs.ss = 0x2b;
#else
		regs.regs[0] = exiting ? value : arg1;
		regs.regs[1] = arg2;
		regs.regs[2] = arg3;
		regs.regs[3] = arg4;
		regs.regs[4] = arg5;
		regs.regs[5] = arg6;
		regs.regs[29] = user_bp;
		regs.sp = user_sp;
		regs.pc = user_ip;
#endif
		std::array<uint64_t, 2> args{
			reinterpret_cast<uintptr_t>(&regs), (uint64_t)value
		};
		uint64_t result = 0;
		prog->cb(args.data(), sizeof(args), &result);
#endif
	};
// Exit syscall may cause bugs since it's not return to userspace
#ifdef __linux__
	if (sys_nr == __NR_exit_group || sys_nr == __NR_exit) {
		for (auto *prog : global_enter_callbacks)
			if (prog->attach_type ==
			    ATTACH_SYSCALL_RAW_TRACEPOINT)
				run_raw(prog, sys_nr, false);
		if (run_process_exit)
			run_process_callbacks(process_exit_callbacks);
		return orig_syscall(sys_nr, arg1, arg2, arg3, arg4, arg5, arg6,
				    user_ip, user_sp, user_bp);
	}
#endif
	SPDLOG_DEBUG("Syscall callback {} {} {} {} {} {} {}", sys_nr, arg1,
		     arg2, arg3, arg4, arg5, arg6);
	// The single host-errno edge (#1407): BPF helpers reach libc wrappers
	// such as syscall(SYS_process_vm_readv) that write errno, and a
	// successful host syscall never rewrites it. Restore it on every return
	// below; nothing inside the callbacks saves or restores errno.
	int *const host_errno_slot = &errno;
	const int host_errno = *host_errno_slot;
	// Store the override callback as a trivial (fn, ctx) pair: a syscall can
	// run while libc holds its malloc lock, so neither constructing the
	// callback nor touching the TLS slot may allocate or call __cxa_thread_atexit.
	struct syscall_override_state {
		bool is_overrided = false;
		uint64_t user_ret = 0;
		uint64_t user_ret_ctx = 0;
	} override_state;
	constexpr auto set_override_return = [](void *raw, uint64_t ctx,
						uint64_t v) noexcept {
		auto *state = static_cast<syscall_override_state *>(raw);
		state->is_overrided = true;
		state->user_ret = v;
		state->user_ret_ctx = ctx;
	};
	auto run_callback = [](syscall_trace_attach_entry *prog,
			       const auto &ctx) noexcept {
		auto ctx_copy = ctx;
		uint64_t callback_ret = 0;
		int err = prog->cb(&ctx_copy, sizeof(ctx_copy), &callback_ret);
		SPDLOG_DEBUG("ret {}, err {}", callback_ret, err);
	};
	auto run_enter_callbacks = [&](const auto &callbacks) noexcept {
		for (auto prog : callbacks) {
			if (prog->attach_type ==
			    ATTACH_SYSCALL_RAW_TRACEPOINT) {
				run_raw(prog, sys_nr, false);
			} else if (prog->attach_type == ATTACH_SYSCALL_TRACE) {
				trace_event_raw_sys_enter ctx = {};
				ctx.id = sys_nr;
				ctx.args[0] = arg1;
				ctx.args[1] = arg2;
				ctx.args[2] = arg3;
				ctx.args[3] = arg4;
				ctx.args[4] = arg5;
				ctx.args[5] = arg6;
				run_callback(prog, ctx);
			} else if (prog->kprobe_abi == syscall_kprobe_abi::do_mmap ||
				   prog->kprobe_abi == syscall_kprobe_abi::do_munmap) {
#if defined(__x86_64__)
				pt_regs ctx = {};
				ctx.si = arg1;
				ctx.dx = arg2;
				ctx.cx = arg3;
				ctx.r8 = arg4;
				ctx.r9 = arg5;
				ctx.ip = user_ip;
				ctx.sp = user_sp;
				ctx.bp = user_bp;
				ctx.cs = 0x33;
				ctx.ss = 0x2b;
#elif defined(__aarch64__)
				pt_regs ctx = {};
				ctx.regs[1] = arg1;
				ctx.regs[2] = arg2;
				ctx.regs[3] = arg3;
				ctx.regs[4] = arg4;
				ctx.regs[5] = arg5;
				ctx.regs[29] = user_bp;
				ctx.sp = user_sp;
				ctx.pc = user_ip;
#endif
#if defined(__x86_64__) || defined(__aarch64__)
				run_callback(prog, ctx);
#else
				continue;
#endif
			} else {
#if defined(__x86_64__)
				pt_regs inner = {};
				inner.di = arg1;
				inner.si = arg2;
				inner.dx = arg3;
				inner.r10 = arg4;
				inner.r8 = arg5;
				inner.r9 = arg6;
				pt_regs outer = {};
				outer.di = reinterpret_cast<uintptr_t>(&inner);
				outer.orig_ax = sys_nr;
				outer.ax = sys_nr;
				outer.ip = user_ip;
				outer.sp = user_sp;
				outer.bp = user_bp;
				outer.cs = 0x33;
				outer.ss = 0x2b;
#elif defined(__aarch64__)
				pt_regs inner = {};
				inner.regs[0] = arg1;
				inner.regs[1] = arg2;
				inner.regs[2] = arg3;
				inner.regs[3] = arg4;
				inner.regs[4] = arg5;
				inner.regs[5] = arg6;
				pt_regs outer = {};
				outer.regs[0] = reinterpret_cast<uintptr_t>(&inner);
				outer.regs[29] = user_bp;
				outer.sp = user_sp;
				outer.pc = user_ip;
#endif
#if defined(__x86_64__) || defined(__aarch64__)
				if (prog->kprobe_abi == syscall_kprobe_abi::sys_connect ||
				    prog->kprobe_abi == syscall_kprobe_abi::sys_accept4) {
					PT_REGS_PARM1(&outer) = arg1;
					PT_REGS_PARM2(&outer) = arg2;
					PT_REGS_PARM3(&outer) = arg3;
				}
				if (prog->kprobe_abi == syscall_kprobe_abi::sys_accept4) {
					PT_REGS_PARM4(&outer) = arg4;
#ifdef __NR_accept
					// accept() calls __sys_accept4 with flags = 0.
					if (sys_nr == __NR_accept)
						PT_REGS_PARM4(&outer) = 0;
#endif
				}
				run_callback(prog, outer);
#else
				continue;
#endif
			}
		}
	};
	auto run_exit_callbacks = [&](const auto &callbacks,
				      int64_t ret) noexcept {
		for (auto prog : callbacks) {
			if (prog->attach_type ==
			    ATTACH_SYSCALL_RAW_TRACEPOINT) {
				run_raw(prog, ret, true);
			} else if (prog->attach_type == ATTACH_SYSCALL_TRACE) {
				trace_event_raw_sys_exit ctx = {};
				ctx.id = sys_nr;
				ctx.ret = ret;
				run_callback(prog, ctx);
			} else {
#if defined(__x86_64__) || defined(__aarch64__)
				pt_regs ctx = {};
#if defined(__x86_64__)
				ctx.ax = ret;
				ctx.orig_ax = sys_nr;
				ctx.ip = user_ip;
				ctx.sp = user_sp;
				ctx.bp = user_bp;
				ctx.cs = 0x33;
				ctx.ss = 0x2b;
#elif defined(__aarch64__)
				ctx.regs[0] = ret;
				ctx.regs[29] = user_bp;
				ctx.sp = user_sp;
				ctx.pc = user_ip;
#endif
				run_callback(prog, ctx);
#else
				continue;
#endif
			}
		}
	};

	if (run_enter) {
		curr_thread_override_return_callback = { set_override_return,
							 &override_state };
		run_enter_callbacks(sys_enter_callbacks[sys_nr]);
		run_enter_callbacks(global_enter_callbacks);
		curr_thread_override_return_callback.reset();
		if (override_state.is_overrided) {
			*host_errno_slot = host_errno;
			return override_state.user_ret;
		}
	}
	SPDLOG_DEBUG("executing original syscall");
	int64_t ret = orig_syscall(sys_nr, arg1, arg2, arg3, arg4, arg5, arg6,
				   user_ip, user_sp, user_bp);
	if (run_process_fork && ret > 0) {
#ifdef __linux__
		int parent_pid = static_cast<int>(::syscall(SYS_gettid));
#else
		int parent_pid = static_cast<int>(getpid());
#endif
		run_process_fork_callbacks(parent_pid, static_cast<int>(ret));
	}
	if (run_exit) {
		curr_thread_override_return_callback = { set_override_return,
							 &override_state };
		run_exit_callbacks(sys_exit_callbacks[sys_nr], ret);
		run_exit_callbacks(global_exit_callbacks, ret);
		curr_thread_override_return_callback.reset();
		if (override_state.is_overrided) {
			*host_errno_slot = host_errno;
			return override_state.user_ret;
		}
	}
	*host_errno_slot = host_errno;
	return ret;
}

int syscall_trace_attach_impl::detach_by_id(int id)
{
	SPDLOG_DEBUG("Detaching syscall trace attach entry {}", id);
	if (auto itr = attach_entries.find(id); itr != attach_entries.end()) {
		const auto &ent = itr->second;
		if (ent->event == syscall_trace_event::sched_process_fork) {
			process_fork_callbacks.erase(ent.get());
		} else if (ent->event == syscall_trace_event::sched_process_exec) {
			process_exec_callbacks.erase(ent.get());
		} else if (ent->event == syscall_trace_event::sched_process_exit) {
			process_exit_callbacks.erase(ent.get());
		} else if (ent->is_enter && ent->sys_nr == -1) {
			global_enter_callbacks.erase(ent.get());
		} else if (!ent->is_enter && ent->sys_nr == -1) {
			global_exit_callbacks.erase(ent.get());
		} else if (ent->is_enter) {
			sys_enter_callbacks[ent->sys_nr].erase(ent.get());
		} else if (!ent->is_enter) {
			sys_exit_callbacks[ent->sys_nr].erase(ent.get());
		} else {
			SPDLOG_ERROR("Unreachable branch reached!");
			return -EINVAL;
		}
#ifdef __NR_accept
		if (ent->kprobe_abi == syscall_kprobe_abi::sys_accept4 &&
		    ent->attach_type != ATTACH_SYSCALL_TRACE)
			(ent->is_enter ? sys_enter_callbacks[__NR_accept] :
					 sys_exit_callbacks[__NR_accept]).erase(ent.get());
#endif
		attach_entries.erase(itr);
		return 0;
	} else {
		SPDLOG_ERROR("Invalid attach id {}", id);
		return -ENOENT;
	}
}
int syscall_trace_attach_impl::create_attach_with_ebpf_callback(
	ebpf_run_callback &&cb, const attach_private_data &private_data,
	int attach_type)
{
	if (attach_type != ATTACH_SYSCALL_TRACE &&
	    attach_type != ATTACH_SYSCALL_KPROBE &&
	    attach_type != ATTACH_SYSCALL_KRETPROBE &&
	    attach_type != ATTACH_SYSCALL_RAW_TRACEPOINT) {
		SPDLOG_ERROR(
			"Unsupported attach type {} by syscall trace attach impl",
			attach_type);
		return -ENOTSUP;
	}
	const auto *priv_data =
		dynamic_cast<const syscall_trace_attach_private_data *>(
			&private_data);
	if (!priv_data) {
		SPDLOG_ERROR(
			"Syscall trace attach manager expected a private data of type syscall_trace_attach_private_data");
		return -EINVAL;
	}
	if (priv_data->event == syscall_trace_event::syscall &&
	    (priv_data->sys_nr >= (int)std::size(sys_enter_callbacks) ||
	     priv_data->sys_nr < -1)) {
		SPDLOG_ERROR("Invalid sys nr {}", priv_data->sys_nr);
		return -EINVAL;
	}
	if (priv_data->event != syscall_trace_event::syscall &&
	    attach_type != ATTACH_SYSCALL_TRACE)
		return -ENOTSUP;
	bool is_enter = attach_type == ATTACH_SYSCALL_KPROBE ||
			(attach_type != ATTACH_SYSCALL_KRETPROBE &&
			 priv_data->is_enter);
	auto ent_ptr = std::make_unique<syscall_trace_attach_entry>(
		syscall_trace_attach_entry{
			.cb = cb,
			.sys_nr = priv_data->sys_nr,
			.is_enter = is_enter,
			.attach_type = attach_type,
			.kprobe_abi = priv_data->kprobe_abi,
			.event = priv_data->event });
	auto raw_ptr = ent_ptr.get();
	int id = allocate_id();
	attach_entries[id] = std::move(ent_ptr);
	if (priv_data->event == syscall_trace_event::sched_process_fork) {
		process_fork_callbacks.insert(raw_ptr);
	} else if (priv_data->event ==
		   syscall_trace_event::sched_process_exec) {
		process_exec_callbacks.insert(raw_ptr);
	} else if (priv_data->event ==
		   syscall_trace_event::sched_process_exit) {
		process_exit_callbacks.insert(raw_ptr);
	} else if (is_enter) {
		if (priv_data->sys_nr == -1)
			global_enter_callbacks.insert(raw_ptr);
		else
			sys_enter_callbacks[priv_data->sys_nr].insert(raw_ptr);
	} else {
		if (priv_data->sys_nr == -1)
			global_exit_callbacks.insert(raw_ptr);
		else
			sys_exit_callbacks[priv_data->sys_nr].insert(raw_ptr);
	}
#ifdef __NR_accept
	// Both syscall entry points call the same kernel function.
	if (priv_data->kprobe_abi == syscall_kprobe_abi::sys_accept4 &&
	    attach_type != ATTACH_SYSCALL_TRACE)
		(is_enter ? sys_enter_callbacks[__NR_accept] :
			    sys_exit_callbacks[__NR_accept]).insert(raw_ptr);
#endif
	return id;
}

extern "C" int64_t _bpftime__syscall_dispatcher(int64_t sys_nr, int64_t arg1,
						int64_t arg2, int64_t arg3,
						int64_t arg4, int64_t arg5,
						int64_t arg6, int64_t user_ip,
						int64_t user_sp,
						int64_t user_bp)
{
	SPDLOG_DEBUG("Call syscall dispatcher: {} {}, {}, {}, {}, {}, {}",
		     sys_nr, arg1, arg2, arg3, arg4, arg5, arg6);
	// The trampoline keeps calling this after a teardown has cleared the
	// instance, and it runs inside the host process with no exception
	// boundary above it: load the instance once and run the original
	// syscall when it is gone instead of throwing out of the trampoline.
	auto *impl = global_syscall_trace_attach_impl.load(
		std::memory_order_acquire);
	if (impl == nullptr) {
		auto orig = global_orig_syscall.load(std::memory_order_relaxed);
		if (orig == nullptr) {
			return -ENOSYS;
		}
		return orig(sys_nr, arg1, arg2, arg3, arg4, arg5, arg6,
			    user_ip, user_sp, user_bp);
	}
	return impl->dispatch_syscall(sys_nr, arg1, arg2, arg3, arg4, arg5,
				      arg6, user_ip, user_sp, user_bp);
}

extern "C" void
_bpftime__setup_syscall_hooker_callback(syscall_hooker_func_t *hooker)
{
	// This exported entry may run inside the injected host process, before
	// the bpftime logger/sink is initialized. Fail open instead of aborting
	// (assert in debug builds) or throwing std::bad_optional_access
	// (release builds), and return quietly: logging here would fall back to
	// spdlog's default stdout sink and pollute the host's stdio. Leave the
	// caller's hooker untouched so the host keeps running without syscall
	// tracing.
	if (hooker == nullptr) {
		return;
	}
	// One load, not has_value() followed by value(): a teardown between the
	// two would throw std::bad_optional_access inside the host process.
	auto *impl = global_syscall_trace_attach_impl.load(
		std::memory_order_acquire);
	if (impl == nullptr) {
		return;
	}
	impl->publish_original_syscall(*hooker);
	SPDLOG_DEBUG(
		"Saved original syscall hooker (original syscall function): {:x}",
		(uintptr_t)*hooker);
	*hooker = _bpftime__syscall_dispatcher;
	SPDLOG_DEBUG("Set syscall hooker to {:x}", (uintptr_t)*hooker);
}

} // namespace attach
} // namespace bpftime
