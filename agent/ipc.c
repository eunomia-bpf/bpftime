#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "bpftime_agent_ipc.h"
#include "session.h"
#include <stdio.h>
#include <pthread.h>
#include <stdlib.h>

static const char refresh_prefix[] = "refresh ";
enum { IPC_MAX_REQUEST = 16384, REFRESH_LEN = sizeof(refresh_prefix) - 1 };
static int listener;
static atomic_bool stopped;

bool forward_refresh(const char *data)
{
	size_t len = data ? strnlen(data, IPC_MAX_REQUEST) : 0;
	if (len > IPC_MAX_REQUEST - REFRESH_LEN)
		return false;
	int fd = agent_ipc_connect(getpid(), 0);
	if (fd < 0)
		return false;
	// EOF frames the request, so no 16 KiB startup copy is needed.
	bool ok = agent_ipc_send(fd, refresh_prefix, REFRESH_LEN) &&
		  agent_ipc_send(fd, data, len);
	shutdown(fd, SHUT_WR);
	close(fd);
	return ok;
}

atomic_bool ipc_pending;

static const char *agent_ipc_reply(const char *req, size_t len, char *buf)
{
	if (token_is(req, len, "status")) {
		uint64_t epoch;
		if (!read_agent_epoch(&epoch))
			return "epoch_seq=missing\n";
		snprintf(buf, AGENT_IPC_REPLY_SIZE, "epoch_seq=%llu\n",
			 (unsigned long long)epoch);
		return buf;
	}
	bool refresh = !strncmp(req, refresh_prefix, REFRESH_LEN);
	bool try_detach = token_is(req, len, "try_detach") ||
			  token_is(req, len, "try detach");
	if (!refresh && !try_detach && !token_is(req, len, "detach"))
		return "unknown\n";
	// Give the single IPC worker priority over repeated dlopen scans.
	// Detach waits for ownership. Only refresh has a retry deadline.
	ipc_pending = true;
	enum session_op op = refresh ? SESSION_REFRESH : SESSION_DETACH;
	const char *args = refresh ? req + REFRESH_LEN : NULL;
	int rc = update_session(op, args);
	int remaining = IPC_TIMEOUT_MS;
	while (rc == SESSION_BUSY && !try_detach &&
	       (!refresh || remaining > 0)) {
		if (refresh)
			remaining -= 10;
		usleep(10000);
		rc = update_session(op, args);
	}
	ipc_pending = false;
	if (!rc)
		return "ok\n";
	if (rc == SESSION_EXCEPTION)
		return "err exception\n";
	snprintf(buf, AGENT_IPC_REPLY_SIZE, "err %s %d\n",
		 refresh ? "refresh" : "detach",
		 rc == SESSION_BUSY ? -EBUSY : rc);
	return buf;
}

static void serve_request(int fd)
{
	// Only root or the same effective uid may issue commands.
	struct ucred cred;
	socklen_t len = sizeof(cred);
	if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) ||
	    (cred.uid && cred.uid != geteuid()) ||
	    !agent_ipc_timeout(fd, IPC_TIMEOUT_MS))
		return;

	char req[IPC_MAX_REQUEST + 1];
	ssize_t n = agent_ipc_recv(fd, req, sizeof(req));
	if (n < 0)
		return;
	if (n > IPC_MAX_REQUEST) {
		send(fd, "err too_large\n", 14, MSG_NOSIGNAL);
		shutdown(fd, SHUT_WR);
		for (int i = 0; i < 16; ++i)
			if (recv(fd, req, sizeof(req), MSG_DONTWAIT) <= 0)
				break;
		return;
	}
	while (n && (req[n - 1] == '\n' || req[n - 1] == '\r' || !req[n - 1]))
		--n;
	req[n] = '\0';
	char buf[AGENT_IPC_REPLY_SIZE] = { 0 };
	const char *reply = agent_ipc_reply(req, n, buf);
	agent_ipc_send(fd, reply, strlen(reply));
}

static void *ipc_worker(void *unused)
{
	while (!stopped) {
		int fd = accept4(listener, NULL, NULL, SOCK_CLOEXEC);
		if (fd >= 0) {
			serve_request(fd);
			close(fd);
		} else if (errno != EINTR && !stopped) {
			usleep(10000);
		}
	}
	return NULL;
}

static void stop_ipc(void)
{
	stopped = true;
	close(listener);
}

void start_agent_ipc(void)
{
	static atomic_bool started;
	if ((!injected_with_frida && !agent_config()->enable_agent_ipc) ||
	    atomic_exchange(&started, true))
		return;
	listener = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (listener < 0)
		return;
	struct sockaddr_un addr;
	socklen_t len = agent_ipc_addr(getpid(), &addr);
	pthread_t tid;
	if (bind(listener, (struct sockaddr *)&addr, len) ||
	    listen(listener, 8) ||
	    pthread_create(&tid, NULL, ipc_worker, NULL)) {
		close(listener);
		return;
	}
	pthread_detach(tid);
	atexit(stop_ipc);
}
