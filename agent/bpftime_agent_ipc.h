#pragma once
#ifdef __linux__
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

enum { AGENT_IPC_REPLY_SIZE = 64, IPC_TIMEOUT_MS = 1000 };
static const char refresh_prefix[] = "refresh ";
enum { REFRESH_LEN = sizeof(refresh_prefix) - 1 };

#ifdef __cplusplus
extern "C" {
#endif
bool forward_refresh(const char *data);
void start_agent_ipc(void);
const char *agent_ipc_reply(const char *req, size_t len, char *buf);
#ifdef __cplusplus
}
#endif

static inline socklen_t agent_ipc_addr(pid_t pid, struct sockaddr_un *addr)
{
	static const char prefix[] = "\0bpftime-agent-";
	char digits[10]; // Linux pid_t fits in ten decimal digits.
	char *end = digits + sizeof(digits), *p = end;
	unsigned int id = (unsigned int)pid;
	do {
		*--p = (char)('0' + id % 10);
		id /= 10;
	} while (id);
	addr->sun_family = AF_UNIX;
	memcpy(addr->sun_path, prefix, sizeof(prefix) - 1);
	size_t len = (size_t)(end - p);
	memcpy(addr->sun_path + sizeof(prefix) - 1, p, len);
	return (socklen_t)(offsetof(struct sockaddr_un, sun_path) +
			   sizeof(prefix) - 1 + len);
}

static inline bool agent_ipc_timeout(int fd, int ms)
{
	struct timeval tv = { ms / 1000, (ms % 1000) * 1000 };
	return setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0 &&
	       setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0;
}

// Only the CLI waits for a reply. Preload forwarding never waits for space.
static inline int agent_ipc_connect(pid_t pid, int timeout_ms)
{
	int flags = SOCK_STREAM | SOCK_CLOEXEC;
	int fd = socket(AF_UNIX, timeout_ms ? flags : flags | SOCK_NONBLOCK, 0);
	if (fd < 0)
		return -1;
	struct sockaddr_un addr;
	socklen_t len = agent_ipc_addr(pid, &addr);
	if ((!timeout_ms || agent_ipc_timeout(fd, timeout_ms)) &&
	    connect(fd, (struct sockaddr *)&addr, len) == 0)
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
