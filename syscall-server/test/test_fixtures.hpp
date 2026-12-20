/* SPDX-License-Identifier: MIT
 *
 * Local fixtures shared by the syscall-server tests. These are test-only
 * RAII helpers; production code keeps its own startup and teardown paths.
 */
#ifndef BPFTIME_SYSCALL_SERVER_TEST_FIXTURES_HPP
#define BPFTIME_SYSCALL_SERVER_TEST_FIXTURES_HPP

#include "bpftime_shm.hpp"

#include <linux/bpf.h>
#include <cerrno>
#include <cstdlib>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

template <typename F> struct scope_exit {
	F fn;
	explicit scope_exit(F f) : fn(f)
	{
	}
	scope_exit(const scope_exit &) = delete;
	~scope_exit()
	{
		fn();
	}
};

// Recreates the global test shared memory under a process-unique name and
// restores the default (no-create) state on teardown. An externally provided
// BPFTIME_GLOBAL_SHM_NAME (parallel test lanes isolate themselves this way)
// is honored and left in the environment; a derived name is unset again.
struct scoped_test_shm {
	bool owned_name = false;

	explicit scoped_test_shm(const char *base)
	{
		const char *existing = getenv("BPFTIME_GLOBAL_SHM_NAME");
		std::string name = existing != nullptr ?
			std::string(existing) :
			(std::string(base) + "-" +
			 std::to_string(getpid()));
		owned_name = existing == nullptr;
		setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	}

	~scoped_test_shm()
	{
		bpftime_destroy_global_shm();
		bpftime_remove_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		if (owned_name)
			unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	}
};

// The single-key u64 ARRAY map attribute reused by the fd/syscall tests.
inline bpftime::bpf_map_attr make_test_array_map_attr(uint32_t max_ents)
{
	return bpftime::bpf_map_attr{ .type = BPF_MAP_TYPE_ARRAY,
		.key_size = sizeof(uint32_t),
		.value_size = sizeof(uint64_t),
		.max_ents = max_ents };
}

// Drains a pipe end until the writer closes it, retrying on signal
// interruption, and returns everything the child printed.
inline std::string read_pipe_until_eof(int fd)
{
	std::string output;
	char buffer[4096];
	for (;;) {
		ssize_t count = read(fd, buffer, sizeof(buffer));
		if (count > 0) {
			output.append(buffer, static_cast<size_t>(count));
			continue;
		}
		if (count == -1 && errno == EINTR)
			continue;
		break;
	}
	return output;
}

// Waits for a forked child and requires a clean exit with status zero.
inline void require_child_exits_ok(pid_t pid)
{
	int status = 0;
	while (waitpid(pid, &status, 0) == -1)
		REQUIRE(errno == EINTR);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}

// Forks a child with stdout and stderr redirected into a pipe. The parent
// keeps only the read end (the write end is closed on both sides); the
// child continues after the fork to set up its environment and exec.
struct captured_child {
	pid_t pid;
	int read_end;
};

inline captured_child fork_with_captured_output()
{
	int pipefd[2];
	REQUIRE(pipe(pipefd) == 0);
	const pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		close(pipefd[0]);
		if (dup2(pipefd[1], STDOUT_FILENO) == -1 ||
		    dup2(pipefd[1], STDERR_FILENO) == -1)
			_exit(125);
		close(pipefd[1]);
	} else {
		close(pipefd[1]);
	}
	return { pid, pipefd[0] };
}

#endif // BPFTIME_SYSCALL_SERVER_TEST_FIXTURES_HPP
