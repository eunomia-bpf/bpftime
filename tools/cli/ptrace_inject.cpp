// Inject a library with ptrace without creating a thread in the target.
//
// Frida's injector calls pthread_create() on whatever the hijacked thread was
// doing. If that thread was inside malloc() holding a glibc arena lock,
// pthread_create() -> _dl_allocate_tls() -> calloc() waits on that lock
// forever (#860). Here the thread is only hijacked when it is outside libc and
// ld.so, or blocked in a syscall that glibc's allocator does not make while it
// holds a lock; dlopen() and the entry point then run on that thread and its
// registers are restored afterwards.
#include "ptrace_inject.hpp"

#if defined(__linux__) && defined(__x86_64__)
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <elf.h>
#include <fstream>
#include <linux/futex.h>
#include <spdlog/spdlog.h>
#include <string>
#include <sys/ptrace.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace
{
struct code_range {
	uintptr_t start, end;
};

struct remote_libc {
	uintptr_t dlopen, dlsym, dlclose, dlerror, errno_location;
	std::vector<code_range> unsafe; // executable code of libc and ld.so
};

// Resolve libdl functions of this process's libc in the target. Works only
// when the target maps the same libc file (same device and inode).
bool find_remote_libc(int pid, remote_libc &out)
{
	void *libc = dlopen("libc.so.6", RTLD_NOW | RTLD_NOLOAD);
	Dl_info info{};
	struct stat st {};
	void *local_dlopen = libc ? dlsym(libc, "dlopen") : nullptr;
	if (!local_dlopen || !dladdr(local_dlopen, &info) ||
	    stat(info.dli_fname, &st) != 0)
		return false;
	uintptr_t base = 0;
	std::ifstream maps("/proc/" + std::to_string(pid) + "/maps");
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
		bool is_libc = makedev(major, minor) == st.st_dev &&
			       inode == st.st_ino;
		std::string path = path_pos ? line.substr(path_pos) : "";
		auto slash = path.rfind('/');
		bool is_ld = path.compare(slash + 1, 3, "ld-") == 0;
		if (is_libc && offset == 0 && base == 0)
			base = start;
		if ((is_libc || is_ld) && perms[2] == 'x')
			out.unsafe.push_back({ start, end });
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
	return out.dlopen && out.dlsym && out.dlclose && out.dlerror &&
	       out.errno_location;
}

// A thread can hold a glibc arena lock only while it runs libc code. Inside
// libc it is safe only when blocked in a syscall that malloc(), free() and
// fork() never make with an arena lock held: not a heap-memory call, not
// clone(), and of futex() only waits other than glibc's internal lock wait
// (FUTEX_WAIT on the value 2), such as pthread_join() or a condition variable.
bool at_safe_point(const user_regs_struct &regs, const remote_libc &libc)
{
	bool in_libc = false;
	for (auto &r : libc.unsafe)
		in_libc |= regs.rip >= r.start && regs.rip < r.end;
	if (!in_libc)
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

// Wait for the next ptrace-stop of `tid`. Returns the signal of a
// signal-delivery-stop, 0 for an interrupt or group stop, -1 if it exited.
int wait_stop(int tid)
{
	int status;
	while (waitpid(tid, &status, __WALL) < 0)
		if (errno != EINTR)
			return -1;
	if (!WIFSTOPPED(status))
		return -1;
	return (status >> 16) == PTRACE_EVENT_STOP ? 0 : WSTOPSIG(status);
}

// Stop `tid` with PTRACE_INTERRUPT; signals arriving meanwhile are delivered.
bool interrupt(int tid)
{
	if (ptrace(PTRACE_INTERRUPT, tid, 0, 0) != 0)
		return false;
	for (int sig; (sig = wait_stop(tid)) != 0;)
		if (sig < 0 || ptrace(PTRACE_CONT, tid, 0, sig) != 0)
			return false;
	return true;
}

// Call fn(a0, a1) on the stopped thread with its stack pointer at `sp`.
// The call returns to address 0; that SIGSEGV is the completion signal.
bool remote_call(int tid, user_regs_struct regs, uintptr_t sp, uintptr_t fn,
		 uintptr_t a0, uintptr_t a1, uintptr_t &ret)
{
	sp = (sp & ~(uintptr_t)15) - sizeof(uintptr_t);
	if (ptrace(PTRACE_POKEDATA, tid, sp, 0) != 0)
		return false;
	regs.rsp = sp;
	regs.rip = fn;
	regs.rdi = a0;
	regs.rsi = a1;
	regs.rax = 0;
	regs.eflags &= ~0x400UL; // the ABI requires a clear direction flag
	regs.orig_rax = -1; // do not restart an interrupted syscall here
	if (ptrace(PTRACE_SETREGS, tid, 0, &regs) != 0 ||
	    ptrace(PTRACE_CONT, tid, 0, 0) != 0)
		return false;
	for (;;) {
		int sig = wait_stop(tid);
		if (sig < 0 || ptrace(PTRACE_GETREGS, tid, 0, &regs) != 0)
			return false;
		if (sig == SIGSEGV && regs.rip == 0) {
			ret = regs.rax;
			return true;
		}
		if (ptrace(PTRACE_CONT, tid, 0, sig) != 0)
			return false;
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
// message, or an empty string on success.
std::string load_and_run(int tid, const user_regs_struct &saved,
			 const remote_libc &libc, const char *library,
			 const char *arg)
{
	char entry[] = "bpftime_agent_main";
	size_t lib_len = strlen(library) + 1, arg_len = strlen(arg) + 1;
	// Scratch data below the x86-64 red zone of the interrupted code.
	uintptr_t resident = (saved.rsp - 128 - sizeof(int)) & ~(uintptr_t)7;
	uintptr_t lib_addr = resident - lib_len;
	uintptr_t entry_addr = lib_addr - sizeof(entry);
	uintptr_t arg_addr = entry_addr - arg_len;
	uintptr_t sp = arg_addr, errno_addr = 0;
	int value = 0, saved_errno = 0;
	if (!copy_remote(tid, resident, &value, sizeof(value), true) ||
	    !copy_remote(tid, lib_addr, (void *)library, lib_len, true) ||
	    !copy_remote(tid, entry_addr, entry, sizeof(entry), true) ||
	    !copy_remote(tid, arg_addr, (void *)arg, arg_len, true) ||
	    !remote_call(tid, saved, sp, libc.errno_location, 0, 0,
			 errno_addr) ||
	    !copy_remote(tid, errno_addr, &saved_errno, sizeof(int), false))
		return "cannot prepare the call in the target";
	auto run = [&]() -> std::string {
		uintptr_t handle = 0, fn = 0, ignored = 0, err = 0;
		char message[256] = {};
		if (!remote_call(tid, saved, sp, libc.dlopen, lib_addr,
				 RTLD_NOW, handle))
			return "remote dlopen() did not complete";
		if (handle == 0) {
			if (remote_call(tid, saved, sp, libc.dlerror, 0, 0, err) &&
			    err != 0)
				copy_remote(tid, err, message,
					    sizeof(message) - 1, false);
			return std::string("dlopen() failed: ") + message;
		}
		if (!remote_call(tid, saved, sp, libc.dlsym, handle, entry_addr,
				 fn) ||
		    fn == 0)
			return "bpftime_agent_main not found in the library";
		if (!remote_call(tid, saved, sp, fn, arg_addr, resident,
				 ignored))
			return "bpftime_agent_main() did not complete";
		// Unload like Frida does when the agent does not stay resident.
		if (copy_remote(tid, resident, &value, sizeof(value), false) &&
		    value == 0)
			remote_call(tid, saved, sp, libc.dlclose, handle, 0,
				    ignored);
		return "";
	};
	std::string error = run();
	// The calls may have changed the interrupted code's errno.
	copy_remote(tid, errno_addr, &saved_errno, sizeof(int), true);
	return error;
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
	if (safe && ptrace(PTRACE_GETREGSET, tid, NT_X86_XSTATE,
			   &xstate_iov) != 0)
		safe = false;
	std::string error = safe ? load_and_run(tid, saved, libc, library, arg) :
				   "the main thread did not stop outside glibc's "
				   "allocator; the target was not changed";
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
