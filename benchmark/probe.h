// SPDX-License-Identifier: MIT
#pragma once

#include <bpf/bpf.h>
#include <dlfcn.h>
#include <linux/perf_event.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

static bool run_bpftime(const char **argv, bool private_session)
{
	// Only the loader creates a session. Its target and detach inherit it.
	constexpr std::string_view key = "BPFTIME_GLOBAL_SHM_NAME=";
	char session[64];
	std::vector<char *> env;
	if (private_session) {
		std::snprintf(session, sizeof(session), "%s/bpftime-bench-%d",
			      key.data(), getpid());
		env.push_back(session);
	}
	for (char **p = environ; *p; ++p) {
		std::string_view var(*p);
		if (!var.starts_with("LD_PRELOAD=") &&
		    !(private_session && var.starts_with(key)))
			env.push_back(*p);
	}
	env.push_back(nullptr);
	pid_t pid;
	int rc = posix_spawn(&pid, BPFTIME, nullptr, nullptr,
			     const_cast<char **>(argv), env.data());
	if (rc) {
		std::fprintf(stderr, "Cannot launch %s (error %d)\n", BPFTIME,
			     rc);
		return false;
	}
	int status;
	pid_t waited;
	do {
		waited = waitpid(pid, &status, 0);
	} while (waited < 0 && errno == EINTR);
	if (private_session && shm_unlink(session + key.size()) &&
	    errno != ENOENT)
		return false;
	return waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

template <typename... Args> static bool launch(const char *cmd, Args... args)
{
	const char *argv[] = { BPFTIME, "-i", LIBDIR, cmd, args..., nullptr };
	return run_bpftime(argv, !std::strcmp(cmd, "load"));
}

// Closing a bpftime perf event detaches its links. Keep both descriptors
// through the target run and close them on every exit path.
struct probe {
	int event = -1, link = -1;

	probe() = default;
	probe(const probe &) = delete;
	probe &operator=(const probe &) = delete;
	~probe()
	{
		if (event >= 0)
			close(event);
		if (link >= 0)
			close(link);
	}

	bool attach(int prog, const void *target, unsigned type,
		    bool returning = false);
};

inline bool probe::attach(int prog, const void *target, unsigned type,
			  bool returning)
{
	Dl_info info{};
	if (event >= 0 || prog < 0 || !dladdr(target, &info))
		return false;
	perf_event_attr attr{};
	attr.size = sizeof(attr);
	attr.type = type;
	attr.config = returning;
	attr.config1 = reinterpret_cast<uintptr_t>(info.dli_fname);
	attr.config2 = reinterpret_cast<uintptr_t>(target) -
		       reinterpret_cast<uintptr_t>(info.dli_fbase);
	event = syscall(SYS_perf_event_open, &attr, -1, 0, -1,
			PERF_FLAG_FD_CLOEXEC);
	if (event < 0)
		return false;
	link = bpf_link_create(prog, event, BPF_PERF_EVENT, nullptr);
	return link >= 0;
}
