// Inject a library with ptrace without creating a thread in the target.
//
// Frida's injector calls pthread_create() on whatever the hijacked thread was
// doing. If that thread was inside malloc() holding a glibc arena lock,
// pthread_create() -> _dl_allocate_tls() -> calloc() waits on that lock
// forever (#860). Here the thread is only hijacked when it is outside libc and
// ld.so, or blocked in a syscall that glibc's allocator does not make while it
// holds a lock; dlopen() and the entry point then run on that thread, on a
// stack mapped for them, and its registers are restored afterwards.
#include "ptrace_inject.hpp"

#if defined(__linux__) && defined(__x86_64__)
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <elf.h>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <pthread.h>
#include <linux/futex.h>
#include <spdlog/spdlog.h>
#include <string>
#include <sys/mman.h>
#include <sys/ptrace.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace
{
// Every remote call returns here. The address is non-canonical, so the `ret`
// faults whatever the target maps (`bpftime attach -s` maps page 0).
constexpr uintptr_t return_trap = 1ULL << 63;
// The calls run on their own stack: the interrupted one may be a small
// coroutine or Go stack without a guard page.
constexpr size_t call_stack_size = 8 << 20;
// dlopen() and bpftime_agent_main() together; generous for a large agent.
constexpr int call_timeout_ms = 60000;
// A PTRACE_INTERRUPT stop comes at once unless the thread is in an
// uninterruptible sleep; that wait is not bounded, so that the CLI never
// detaches from a thread that is about to stop.
constexpr int no_timeout = -1;

struct code_range {
	uintptr_t start, end;
};

struct remote_libc {
	uintptr_t dlopen, dlsym, dlclose, dlerror, errno_location, mmap,
		munmap;
	std::vector<code_range> libc_code, ld_code;
};

bool in_ranges(uintptr_t ip, const std::vector<code_range> &ranges)
{
	for (auto &r : ranges)
		if (ip >= r.start && ip < r.end)
			return true;
	return false;
}

// Resolve functions of this process's libc in the target. Works only when
// the target maps the same libc file. The path is resolved in the target's
// root and compared by device and inode with stat(), because /proc/pid/maps
// shows a btrfs subvolume file with another device number than stat() does.
bool find_remote_libc(int pid, remote_libc &out)
{
	void *libc = dlopen("libc.so.6", RTLD_NOW | RTLD_NOLOAD);
	Dl_info info{};
	struct stat want {};
	void *local_dlopen = libc ? dlsym(libc, "dlopen") : nullptr;
	if (!local_dlopen || !dladdr(local_dlopen, &info) ||
	    stat(info.dli_fname, &want) != 0)
		return false;
	const std::string proc = "/proc/" + std::to_string(pid);
	uintptr_t base = 0;
	std::string checked_path;
	bool checked_same = false;
	std::ifstream maps(proc + "/maps");
	for (std::string line; std::getline(maps, line);) {
		unsigned long start, end, offset;
		unsigned int major, minor;
		unsigned long long inode;
		char perms[5] = {};
		int path_pos = 0;
		if (sscanf(line.c_str(), "%lx-%lx %4s %lx %x:%x %llu %n",
			   &start, &end, perms, &offset, &major, &minor,
			   &inode, &path_pos) < 7)
			continue;
		std::string path = path_pos ? line.substr(path_pos) : "";
		bool is_libc = false;
		if (inode == want.st_ino && !path.empty() && path[0] == '/') {
			if (path != checked_path) {
				struct stat st {};
				checked_path = path;
				checked_same =
					stat((proc + "/root" + path).c_str(),
					     &st) == 0 &&
					st.st_dev == want.st_dev &&
					st.st_ino == want.st_ino;
			}
			is_libc = checked_same;
		}
		auto slash = path.rfind('/');
		bool is_ld = path.compare(slash + 1, 3, "ld-") == 0;
		if (is_libc && offset == 0 && base == 0)
			base = start;
		if (perms[2] == 'x' && is_libc)
			out.libc_code.push_back({ start, end });
		else if (perms[2] == 'x' && is_ld)
			out.ld_code.push_back({ start, end });
	}
	if (base == 0)
		return false;
	auto remote = [&](const char *name) -> uintptr_t {
		void *local = dlsym(libc, name);
		return local ? base + ((uintptr_t)local -
				       (uintptr_t)info.dli_fbase) :
			       0;
	};
	out.dlopen = remote("dlopen");
	out.dlsym = remote("dlsym");
	out.dlclose = remote("dlclose");
	out.dlerror = remote("dlerror");
	out.errno_location = remote("__errno_location");
	out.mmap = remote("mmap");
	out.munmap = remote("munmap");
	return out.dlopen && out.dlsym && out.dlclose && out.dlerror &&
	       out.errno_location && out.mmap && out.munmap;
}

// A thread can hold a glibc arena lock only while it runs libc code. Inside
// libc it is safe only when blocked in a syscall that malloc(), free() and
// fork() never make with an arena lock held: not a heap-memory call, not
// clone(), and of futex() only waits other than glibc's internal lock wait
// (FUTEX_WAIT on the value 2), such as pthread_join() or a condition variable.
// ld.so is never safe: it holds its own locks while it loads a library.
bool at_safe_point(const user_regs_struct &regs, const remote_libc &libc)
{
	if (in_ranges(regs.rip, libc.ld_code))
		return false;
	if (!in_ranges(regs.rip, libc.libc_code))
		return true;
	auto futex_cmd = regs.rsi & FUTEX_CMD_MASK;
	switch ((long)regs.orig_rax) {
	case -1: // running libc code, possibly malloc() itself
	case SYS_brk:
	case SYS_mmap:
	case SYS_munmap:
	case SYS_mremap:
	case SYS_mprotect:
	case SYS_madvise:
	case SYS_clone:
	case SYS_clone3:
		return false;
	case SYS_futex:
		return futex_cmd == FUTEX_WAIT_BITSET ||
		       (futex_cmd == FUTEX_WAIT && (int)regs.rdx != 2);
	default:
		return true;
	}
}

// The value of a "Name:\t..." line of a /proc status file, or "".
std::string status_field(const std::string &file, const char *name)
{
	std::ifstream status(file);
	const std::string prefix = std::string(name) + ":";
	for (std::string line; std::getline(status, line);)
		if (line.compare(0, prefix.size(), prefix) == 0)
			return line.substr(prefix.size());
	return "";
}

bool signal_in_mask(const std::string &hex_mask, int sig)
{
	return (strtoull(hex_mask.c_str(), nullptr, 16) >> (sig - 1)) & 1;
}

constexpr int stop_exited = -1, stop_timed_out = -2;

// Wait at most `timeout_ms` (or forever for no_timeout) for the next
// ptrace-stop of `tid`. Returns the
// signal of a signal-delivery-stop, 0 for an interrupt or group stop,
// stop_exited if it is gone and stop_timed_out on timeout.
int wait_stop(int tid, int timeout_ms)
{
	auto deadline = std::chrono::steady_clock::now() +
			std::chrono::milliseconds(timeout_ms);
	useconds_t pause = 50;
	int status;
	for (;;) {
		pid_t r = waitpid(tid, &status,
				  __WALL | (timeout_ms < 0 ? 0 : WNOHANG));
		if (r == tid)
			break;
		if (r < 0 && errno != EINTR)
			return stop_exited;
		if (r == 0) {
			if (std::chrono::steady_clock::now() >= deadline)
				return stop_timed_out;
			usleep(pause);
			pause = pause < 10000 ? pause * 2 : pause;
		}
	}
	if (!WIFSTOPPED(status))
		return stop_exited;
	return (status >> 16) == PTRACE_EVENT_STOP ? 0 : WSTOPSIG(status);
}

// Stop `tid` with PTRACE_INTERRUPT; signals arriving meanwhile are delivered.
bool interrupt(int tid)
{
	if (ptrace(PTRACE_INTERRUPT, tid, 0, 0) != 0)
		return false;
	for (int sig; (sig = wait_stop(tid, no_timeout)) != 0;)
		if (sig < 0 || ptrace(PTRACE_CONT, tid, 0, sig) != 0)
			return false;
	return true;
}

// Whether a stop is the `ret` to return_trap with the stack at `slot`. Intel
// and AMD fault on the `ret` itself, before it changes rip or rsp.
bool at_return_trap(int tid, const user_regs_struct &regs, uintptr_t slot)
{
	if (regs.rip == return_trap)
		return true;
	if (regs.rsp != slot)
		return false;
	errno = 0;
	long code = ptrace(PTRACE_PEEKTEXT, tid, regs.rip, 0);
	auto byte0 = (uint8_t)code, byte1 = (uint8_t)(code >> 8);
	return errno == 0 && (byte0 == 0xc3 || (byte0 == 0xf2 && byte1 == 0xc3));
}

enum class call_result { returned, lost, timed_out };

// Call fn(args...) on the stopped thread with its stack pointer at `sp`.
// The call returns to return_trap; that SIGSEGV is the completion signal.
call_result remote_call(int tid, user_regs_struct regs, uintptr_t sp,
			uintptr_t fn, std::initializer_list<uintptr_t> args,
			uintptr_t &ret)
{
	unsigned long long *arg_regs[] = { &regs.rdi, &regs.rsi, &regs.rdx,
					   &regs.rcx, &regs.r8,	 &regs.r9 };
	size_t i = 0;
	for (uintptr_t arg : args)
		*arg_regs[i++] = arg;
	sp = (sp & ~(uintptr_t)15) - sizeof(uintptr_t);
	if (ptrace(PTRACE_POKEDATA, tid, sp, return_trap) != 0)
		return call_result::lost;
	regs.rsp = sp;
	regs.rip = fn;
	regs.rax = 0;
	regs.eflags &= ~0x400UL; // the ABI requires a clear direction flag
	regs.orig_rax = -1; // do not restart an interrupted syscall here
	if (ptrace(PTRACE_SETREGS, tid, 0, &regs) != 0 ||
	    ptrace(PTRACE_CONT, tid, 0, 0) != 0)
		return call_result::lost;
	// After the timeout, interrupt the thread: it either stops inside the
	// call (timed_out, left in that stop) or turns out to have just returned.
	bool expired = false;
	for (;;) {
		int sig = wait_stop(tid, expired ? no_timeout : call_timeout_ms);
		if (sig == stop_timed_out) {
			if (ptrace(PTRACE_INTERRUPT, tid, 0, 0) != 0)
				return call_result::lost;
			expired = true;
			continue;
		}
		if (sig < 0 || ptrace(PTRACE_GETREGS, tid, 0, &regs) != 0)
			return call_result::lost;
		if (sig == SIGSEGV && at_return_trap(tid, regs, sp)) {
			ret = regs.rax;
			return call_result::returned;
		}
		if (expired && sig == 0)
			return call_result::timed_out;
		if (ptrace(PTRACE_CONT, tid, 0, sig) != 0)
			return call_result::lost;
	}
}

bool copy_remote(int pid, uintptr_t addr, void *data, size_t len, bool write)
{
	iovec local{ data, len };
	iovec remote{ (void *)addr, len };
	return (write ? process_vm_writev : process_vm_readv)(
		       pid, &local, 1, &remote, 1, 0) == (ssize_t)len;
}

// Runs dlopen + bpftime_agent_main on the stopped thread. Returns an error
// message, or an empty string on success. `in_call` is set when the thread
// did not come back from a call and must not be resumed with `saved`.
std::string load_and_run(int tid, const user_regs_struct &saved,
			 const remote_libc &libc, const char *library,
			 const char *arg, bool &in_call)
{
	call_result last = call_result::returned;
	auto call = [&](uintptr_t sp, uintptr_t fn,
			std::initializer_list<uintptr_t> args,
			uintptr_t &ret) {
		last = remote_call(tid, saved, sp, fn, args, ret);
		in_call = last == call_result::timed_out;
		return last == call_result::returned;
	};
	// __errno_location() and mmap() need only a few bytes of stack: they run
	// below the x86-64 red zone of the interrupted code.
	const uintptr_t small_sp = saved.rsp - 128;
	uintptr_t errno_addr = 0, stack = 0, ignored = 0;
	int saved_errno = 0;
	if (!call(small_sp, libc.errno_location, {}, errno_addr) ||
	    !copy_remote(tid, errno_addr, &saved_errno, sizeof(int), false) ||
	    !call(small_sp, libc.mmap,
		  { 0, call_stack_size, PROT_READ | PROT_WRITE,
		    MAP_PRIVATE | MAP_ANONYMOUS | MAP_STACK | MAP_NORESERVE,
		    (uintptr_t)-1, 0 },
		  stack))
		return in_call ? "the target did not return from a call within " +
					 std::to_string(call_timeout_ms / 1000) +
					 " s" :
				 "cannot prepare the call in the target";
	if (stack >= (uintptr_t)-4095) {
		copy_remote(tid, errno_addr, &saved_errno, sizeof(int), true);
		return "cannot map a stack in the target";
	}
	char entry[] = "bpftime_agent_main";
	size_t lib_len = strlen(library) + 1, arg_len = strlen(arg) + 1;
	uintptr_t resident = stack + call_stack_size - 64;
	uintptr_t lib_addr = resident - lib_len;
	uintptr_t entry_addr = lib_addr - sizeof(entry);
	uintptr_t arg_addr = entry_addr - arg_len;
	uintptr_t sp = arg_addr - 64;
	int value = 0;
	auto run = [&]() -> std::string {
		uintptr_t handle = 0, fn = 0, err = 0;
		char message[256] = {};
		if (!copy_remote(tid, resident, &value, sizeof(value), true) ||
		    !copy_remote(tid, lib_addr, (void *)library, lib_len,
				 true) ||
		    !copy_remote(tid, entry_addr, entry, sizeof(entry), true) ||
		    !copy_remote(tid, arg_addr, (void *)arg, arg_len, true))
			return "cannot prepare the call in the target";
		if (!call(sp, libc.dlopen, { lib_addr, RTLD_NOW }, handle))
			return "remote dlopen() did not complete";
		if (handle == 0) {
			if (call(sp, libc.dlerror, {}, err) && err != 0)
				copy_remote(tid, err, message,
					    sizeof(message) - 1, false);
			return std::string("dlopen() failed: ") + message;
		}
		if (!call(sp, libc.dlsym, { handle, entry_addr }, fn) ||
		    fn == 0)
			return "bpftime_agent_main not found in the library";
		if (!call(sp, fn, { arg_addr, resident }, ignored))
			return "bpftime_agent_main() did not complete";
		// Unload like Frida does when the agent does not stay resident.
		if (copy_remote(tid, resident, &value, sizeof(value), false) &&
		    value == 0)
			call(sp, libc.dlclose, { handle }, ignored);
		return "";
	};
	std::string error = run();
	if (in_call)
		return error + " within " +
		       std::to_string(call_timeout_ms / 1000) + " s";
	if (last == call_result::returned &&
	    !call(small_sp, libc.munmap, { stack, call_stack_size }, ignored) &&
	    in_call)
		return "remote munmap() did not return within " +
		       std::to_string(call_timeout_ms / 1000) + " s";
	// The calls may have changed the interrupted code's errno.
	copy_remote(tid, errno_addr, &saved_errno, sizeof(int), true);
	return error;
}

// Holds back the signals that end the CLI. If the CLI died while the target
// runs a call, the kernel would resume the thread inside the call, and its
// return to the trap would kill the target.
struct cli_signals_held {
	sigset_t old_mask;
	cli_signals_held()
	{
		sigset_t held;
		sigemptyset(&held);
		for (int sig : { SIGINT, SIGTERM, SIGHUP, SIGQUIT })
			sigaddset(&held, sig);
		pthread_sigmask(SIG_BLOCK, &held, &old_mask);
	}
	~cli_signals_held()
	{
		pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
	}
};

// Mark the x87 component of an XSTATE buffer as present, so that Linux also
// takes MXCSR from the buffer when it is written back.
void take_legacy_area(std::vector<char> &xstate, size_t len)
{
	uint64_t xstate_bv;
	if (len < 520)
		return;
	memcpy(&xstate_bv, &xstate[512], sizeof(xstate_bv));
	xstate_bv |= 1;
	memcpy(&xstate[512], &xstate_bv, sizeof(xstate_bv));
}

// Give the calls the x87/SSE control state the ABI expects at a call (an
// empty x87 stack, default FCW and MXCSR). The saved XSTATE is restored after.
std::vector<char> default_fpu_state(std::vector<char> xstate, size_t len)
{
	if (len < 520)
		return xstate;
	uint16_t fcw = 0x37f, fsw = 0;
	uint8_t ftw = 0;
	uint32_t mxcsr = 0x1f80;
	memcpy(&xstate[0], &fcw, sizeof(fcw));
	memcpy(&xstate[2], &fsw, sizeof(fsw));
	memcpy(&xstate[4], &ftw, sizeof(ftw));
	memcpy(&xstate[24], &mxcsr, sizeof(mxcsr));
	take_legacy_area(xstate, len);
	return xstate;
}
} // namespace

namespace bpftime::cli
{
ptrace_inject_result inject_by_ptrace(int pid, const char *library,
				      const char *arg)
{
	remote_libc libc{};
	if (!find_remote_libc(pid, libc)) {
		SPDLOG_DEBUG("ptrace injection: target does not share our libc");
		return ptrace_inject_result::unsupported;
	}
	const int tid = pid; // the main thread
	const std::string status = "/proc/" + std::to_string(pid) + "/status";
	// The completion trap needs a SIGSEGV that reaches us without changing
	// the target's disposition, and a `ret` the shadow stack does not check.
	if (status_field(status, "x86_Thread_features").find("shstk") !=
		    std::string::npos ||
	    signal_in_mask(status_field(status, "SigIgn"), SIGSEGV)) {
		SPDLOG_DEBUG("ptrace injection: shadow stack or ignored SIGSEGV");
		return ptrace_inject_result::unsupported;
	}
	if (ptrace(PTRACE_SEIZE, tid, 0, 0) != 0) {
		SPDLOG_DEBUG("ptrace injection: PTRACE_SEIZE failed: {}",
			     strerror(errno));
		return ptrace_inject_result::unsupported;
	}
	spdlog::info("Injecting to {}", pid);
	user_regs_struct saved{};
	bool safe = false;
	// Let the thread run between attempts until it leaves the allocator.
	for (int attempt = 0; attempt < 5000 && !safe; attempt++) {
		if (attempt > 0) {
			if (ptrace(PTRACE_CONT, tid, 0, 0) != 0)
				break;
			usleep(200 + (attempt % 8) * 100);
		}
		if (!interrupt(tid) ||
		    ptrace(PTRACE_GETREGS, tid, 0, &saved) != 0)
			break;
		safe = at_safe_point(saved, libc);
	}
	// The calls clobber vector registers too; save the full xsave area.
	std::vector<char> xstate(16384);
	iovec xstate_iov{ xstate.data(), xstate.size() };
	if (safe &&
	    (signal_in_mask(status_field("/proc/" + std::to_string(pid) +
						 "/task/" + std::to_string(tid) +
						 "/status",
					 "SigBlk"),
			    SIGSEGV) ||
	     ptrace(PTRACE_GETREGSET, tid, NT_X86_XSTATE, &xstate_iov) != 0)) {
		ptrace(PTRACE_DETACH, tid, 0, 0);
		SPDLOG_DEBUG("ptrace injection: SIGSEGV blocked or no XSTATE");
		return ptrace_inject_result::unsupported;
	}
	bool in_call = false;
	std::string error;
	// Released when this function returns, after the detach.
	std::optional<cli_signals_held> blocked;
	if (!safe) {
		error = "the main thread did not stop outside glibc's "
			"allocator; the target was not changed";
	} else {
		auto call_state = default_fpu_state(xstate, xstate_iov.iov_len);
		iovec call_iov{ call_state.data(), xstate_iov.iov_len };
		ptrace(PTRACE_SETREGSET, tid, NT_X86_XSTATE, &call_iov);
		take_legacy_area(xstate, xstate_iov.iov_len);
		blocked.emplace();
		error = load_and_run(tid, saved, libc, library, arg, in_call);
	}
	if (in_call) {
		// The main thread is still inside dlopen() or the agent and cannot
		// be given back its registers. Leave the process stopped rather than
		// let that call return to the trap address and crash it. The
		// SIGSTOP stays pending and stops the process once it is detached.
		kill(pid, SIGSTOP);
		ptrace(PTRACE_DETACH, tid, 0, 0);
		spdlog::error("Failed to inject: {}; process {} is left stopped "
			      "(SIGSTOP) and cannot be resumed safely",
			      error, pid);
		return ptrace_inject_result::failed;
	}
	// Restoring the saved registers also restarts an interrupted syscall.
	if (safe) {
		ptrace(PTRACE_SETREGS, tid, 0, &saved);
		ptrace(PTRACE_SETREGSET, tid, NT_X86_XSTATE, &xstate_iov);
	}
	ptrace(PTRACE_DETACH, tid, 0, 0);
	if (!error.empty()) {
		spdlog::error("Failed to inject: {}", error);
		return ptrace_inject_result::failed;
	}
	spdlog::info("Successfully injected into {} with ptrace", pid);
	return ptrace_inject_result::injected;
}
} // namespace bpftime::cli
#else
namespace bpftime::cli
{
ptrace_inject_result inject_by_ptrace(int, const char *, const char *)
{
	return ptrace_inject_result::unsupported;
}
} // namespace bpftime::cli
#endif
