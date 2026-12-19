/* SPDX-License-Identifier: MIT
 * bpftime-remote-host entry point: authenticated attach-only TCP frame server.
 */
#include "remote_host.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spdlog/spdlog.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <thread>

using namespace bpftime::remote;

namespace
{

constexpr size_t kTokenHexLen = 64; // 256-bit secret as lowercase hex
constexpr int kMaxConcurrentConnections = 64;
constexpr int64_t kPreAuthRecvTimeoutSec = 5;
std::atomic<bool> g_stop{ false };
std::atomic<int> g_active_connections{ 0 };
volatile sig_atomic_t g_sig_wr_fd = -1;

void handle_signal(int)
{
	g_stop.store(true);
	if (g_sig_wr_fd >= 0) {
		int saved = errno;
		ssize_t written = write(g_sig_wr_fd, "x", 1);
		(void)written;
		errno = saved;
	}
}

bool constant_time_equals(const std::string &a, const std::string &b)
{
	if (a.size() != b.size())
		return false;
	volatile uint8_t diff = 0;
	for (size_t i = 0; i < a.size(); i++)
		diff = uint8_t(diff | uint8_t(a[i] ^ b[i]));
	return diff == 0;
}

std::string read_token_file(const std::string &path)
{
	FdGuard g{ open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW) };
	if (g.fd < 0) {
		if (errno == ENOENT)
			return {};
		throw std::runtime_error("token file " + path + ": " +
					 strerror(errno));
	}
	struct stat st {};
	if (fstat(g.fd, &st) != 0 || !S_ISREG(st.st_mode) ||
	    st.st_uid != geteuid() || (st.st_mode & 0077) != 0)
		throw std::runtime_error(
			"token file " + path +
			": must be a user-owned 0600 regular file");
	char buf[kTokenHexLen + 2];
	ssize_t got = read(g.fd, buf, sizeof(buf));
	if (got < 0)
		throw std::runtime_error("token file " + path +
					 ": read: " + strerror(errno));
	std::string tok(buf, size_t(got));
	while (!tok.empty() && (tok.back() == '\n' || tok.back() == '\r'))
		tok.pop_back();
	if (tok.size() != kTokenHexLen)
		throw std::runtime_error(
			"token file " + path +
			": must hold 64 hex characters (256 bits)");
	return tok;
}

std::string resolve_token(const std::string &token_file_arg)
{
	if (const char *env = getenv("BPFTIME_REMOTE_TOKEN"); env && *env) {
		if (strlen(env) != kTokenHexLen)
			throw std::runtime_error(
				"BPFTIME_REMOTE_TOKEN must hold 64 hex "
				"characters (256 bits)");
		return env;
	}
	const char *home = getenv("HOME");
	std::string path = token_file_arg.empty() ?
				   std::string(home ? home : ".") +
					   "/.bpftime/remote.token" :
				   token_file_arg;
	if (std::string tok = read_token_file(path); !tok.empty())
		return tok;
	if (size_t slash = path.find_last_of('/'); slash != std::string::npos)
		mkdir(path.substr(0, slash).c_str(), 0700);
	uint8_t raw[32];
	FdGuard urandom{ open("/dev/urandom", O_RDONLY | O_CLOEXEC) };
	if (urandom.fd < 0)
		throw std::runtime_error("open /dev/urandom failed");
	read_full(urandom.fd, raw, sizeof(raw));
	static constexpr char kHex[] = "0123456789abcdef";
	std::string hex(sizeof(raw) * 2, '\0');
	for (size_t i = 0; i < sizeof(raw); i++) {
		hex[2 * i] = kHex[raw[i] >> 4];
		hex[2 * i + 1] = kHex[raw[i] & 0xf];
	}
	mode_t old_mask = umask(077);
	FdGuard g{ open(path.c_str(),
			O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
			0600) };
	umask(old_mask);
	if (g.fd < 0) {
		if (errno == EEXIST)
			return read_token_file(path);
		throw std::runtime_error("create token file " + path + ": " +
					 strerror(errno));
	}
	write_full(g.fd, hex.data(), hex.size());
	SPDLOG_INFO("remote token at {} (0600)", path);
	return hex;
}

void send_unauthorized(int fd)
{
	try {
		send_frame(fd, R"({"error":"unauthorized","ok":false})");
	} catch (...) {
	}
}

void set_recv_timeout(int fd, int64_t seconds)
{
	timeval tv{ time_t(seconds), 0 };
	if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0)
		SPDLOG_WARN("setsockopt SO_RCVTIMEO: {}", strerror(errno));
}

void serve_connection(int fd, RemoteHost &host, const std::string &token)
{
	SessionResources session;
	struct Cleanup {
		int fd;
		RemoteHost &host;
		SessionResources &s;
		~Cleanup()
		{
			close(fd);
			g_active_connections.fetch_sub(
				1, std::memory_order_acq_rel);
			try {
				host.cleanup_session(s);
			} catch (const std::exception &ex) {
				SPDLOG_WARN("session cleanup: {}", ex.what());
			}
		}
	} cleanup{ fd, host, session };
	bool authed = false;
	set_recv_timeout(fd, kPreAuthRecvTimeoutSec);
	while (!g_stop.load()) {
		Frame frame;
		try {
			frame = authed ? recv_frame(fd) :
					 recv_frame(fd, kMaxPreAuthJsonBytes,
						    kMaxPreAuthBlobBytes);
		} catch (const std::exception &) {
			return; // truncated or oversized: fail closed
		}
		nlohmann::json req;
		try {
			req = nlohmann::json::parse(frame.json);
		} catch (const std::exception &) {
			if (!authed)
				send_unauthorized(fd);
			return;
		}
		std::string op = req.value("op", "");
		if (!authed) {
			std::string presented = req.value("token", "");
			if ((op != "hello" && op != "subscribe_events") ||
			    presented.empty() ||
			    !constant_time_equals(presented, token)) {
				send_unauthorized(fd);
				return;
			}
			authed = true;
			set_recv_timeout(fd, 0);
		}
		if (op == "subscribe_events") {
			host.run_event_stream(fd, g_stop);
			return;
		}
		std::vector<uint8_t> resp_blob;
		nlohmann::json resp =
			op == "close_obj" ?
				host.close_session_object(session, req) :
				host.dispatch(req, frame.blob, resp_blob);
		if (resp.value("ok", false)) {
			for (const char *k : { "host_link_id", "host_perf_id",
					       "host_prog_id", "host_map_id" })
				if (resp.contains(k))
					session.ids.push_back(
						resp[k].get<int>());
			if (op == "perf_event_enable")
				if (pid_t pid = req.value("pid", -1); pid > 0)
					session.attached_pids.push_back(pid);
		}
		try {
			send_frame(fd, resp.dump(),
				   resp_blob.empty() ? nullptr :
						       resp_blob.data(),
				   resp_blob.size());
		} catch (const std::exception &) {
			return; // partial write: close rather than
				// desync
		}
	}
}

} // namespace

int main(int argc, char **argv)
{
	int port = 49512;
	std::string bind_ip = "127.0.0.1", token_file;
	bool allow_any = false;
	for (int i = 1; i < argc; i++) {
		std::string a = argv[i];
		if ((a == "-p" || a == "--port") && i + 1 < argc)
			port = std::atoi(argv[++i]);
		else if (a == "--bind" && i + 1 < argc)
			bind_ip = argv[++i];
		else if (a == "--token-file" && i + 1 < argc)
			token_file = argv[++i];
		else if (a == "--allow-any")
			allow_any = true;
	}
	if (const char *env = getenv("BPFTIME_REMOTE_PORT"))
		port = std::atoi(env);
	if (bind_ip == "0.0.0.0" && !allow_any) {
		SPDLOG_ERROR("refusing to bind 0.0.0.0 without --allow-any");
		return 1;
	}
	std::string token;
	try {
		token = resolve_token(token_file);
	} catch (const std::exception &ex) {
		SPDLOG_ERROR("token setup failed: {}", ex.what());
		return 1;
	}
	int sig_pipe[2];
	if (pipe(sig_pipe) != 0) {
		SPDLOG_ERROR("pipe: {}", strerror(errno));
		return 1;
	}
	FdGuard sp0{ sig_pipe[0] }, sp1{ sig_pipe[1] };
	for (int p : sig_pipe)
		fcntl(p, F_SETFD, FD_CLOEXEC);
	fcntl(sig_pipe[1], F_SETFL, O_NONBLOCK);
	g_sig_wr_fd = sig_pipe[1];
	struct sigaction sa {};
	sa.sa_handler = handle_signal;
	sigemptyset(&sa.sa_mask);
	sigaction(SIGINT, &sa, nullptr);
	sigaction(SIGTERM, &sa, nullptr);
	signal(SIGPIPE, SIG_IGN);
	platform_init();
	RemoteHost host;
	host.initialize_shm();
	FdGuard listen_fd{ socket(AF_INET, SOCK_STREAM, 0) };
	int yes = 1;
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(uint16_t(port));
	if (listen_fd.fd < 0 ||
	    setsockopt(listen_fd.fd, SOL_SOCKET, SO_REUSEADDR, &yes,
		       sizeof(yes)) != 0 ||
#ifdef __APPLE__
	    setsockopt(listen_fd.fd, SOL_SOCKET, SO_NOSIGPIPE, &yes,
		       sizeof(yes)) != 0 ||
#endif
	    inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1 ||
	    bind(listen_fd.fd, reinterpret_cast<sockaddr *>(&addr),
		 sizeof(addr)) != 0 ||
	    listen(listen_fd.fd, 16) != 0) {
		SPDLOG_ERROR("listen {}:{}: {}", bind_ip, port,
			     strerror(errno));
		return 1;
	}
	SPDLOG_INFO("bpftime-remote-host listening on {}:{} (shm {})", bind_ip,
		    port, host.shm_name());
	pollfd watch[2] = { { listen_fd.fd, POLLIN, 0 },
			    { sig_pipe[0], POLLIN, 0 } };
	while (!g_stop.load()) {
		if (poll(watch, 2, -1) < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (watch[1].revents & (POLLIN | POLLHUP | POLLERR))
			break;
		if (!(watch[0].revents & POLLIN))
			continue;
		sockaddr_in cli{};
		socklen_t clen = sizeof(cli);
		int cfd = accept(listen_fd.fd,
				 reinterpret_cast<sockaddr *>(&cli), &clen);
		if (cfd < 0)
			continue;
		if (g_active_connections.fetch_add(1,
						   std::memory_order_acq_rel) >=
		    kMaxConcurrentConnections) {
			g_active_connections.fetch_sub(
				1, std::memory_order_acq_rel);
			close(cfd);
			SPDLOG_WARN("concurrent connection limit {} reached; "
				    "rejecting peer",
				    kMaxConcurrentConnections);
			continue;
		}
		try {
			std::thread(serve_connection, cfd, std::ref(host),
				    std::cref(token))
				.detach();
		} catch (const std::system_error &) {
			g_active_connections.fetch_sub(
				1, std::memory_order_acq_rel);
			close(cfd);
		}
	}
	g_stop.store(true);
	SPDLOG_INFO("bpftime-remote-host shutting down");
	return 0;
}
