#pragma once

namespace bpftime::cli
{
enum class ptrace_inject_result {
	injected,
	failed,
	// Nothing was changed in the target; the caller may use another injector.
	unsupported,
};

// Load `library` into `pid` and call its `bpftime_agent_main(arg, &resident)`
// on the target's main thread, after ptrace has stopped that thread at a
// point where it cannot hold a glibc allocator lock.
ptrace_inject_result inject_by_ptrace(int pid, const char *library,
				      const char *arg);
} // namespace bpftime::cli
