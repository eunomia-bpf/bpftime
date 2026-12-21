#pragma once
#ifdef __linux__
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

// Only the CLI uses this blocking client. The preload library owns its
// nonblocking forwarding path and listener in Rust.
enum { AGENT_IPC_REPLY_SIZE = 64 };

static inline int agent_ipc_connect(pid_t pid, int ms)
{
	int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return -1;
	struct sockaddr_un addr = {};
	addr.sun_family = AF_UNIX;
	int n = snprintf(addr.sun_path + 1, sizeof(addr.sun_path) - 1,
			 "bpftime-agent-%d", pid);
	socklen_t len = offsetof(struct sockaddr_un, sun_path) + 1 + n;
	struct timeval tv = { ms / 1000, (ms % 1000) * 1000 };
	if (!setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) &&
	    !setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) &&
	    !connect(fd, (struct sockaddr *)&addr, len))
		return fd;
	close(fd);
	return -1;
}

static inline bool agent_ipc_send(int fd, const char *data, size_t len)
{
	while (len) {
		ssize_t n = send(fd, data, len, MSG_NOSIGNAL);
		if (n > 0) {
			data += n;
			len -= (size_t)n;
		} else if (!n || errno != EINTR) {
			return false;
		}
	}
	return true;
}

// A full buffer means the message is too large. Only EOF completes a request.
static inline ssize_t agent_ipc_recv(int fd, char *buf, size_t cap)
{
	size_t used = 0;
	while (used < cap) {
		ssize_t n = recv(fd, buf + used, cap - used, 0);
		if (n > 0)
			used += (size_t)n;
		else if (!n) {
			buf[used] = 0;
			break;
		} else if (errno != EINTR)
			return -1;
	}
	return (ssize_t)used;
}
#endif
