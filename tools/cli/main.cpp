#include "bpftime_shm.hpp"
#include "bpftime_agent_ipc.hpp"
#include <bpftime_logger.hpp>
#include <bpftime_shm_internal.hpp>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <frida-core.h>
#include <argparse/argparse.hpp>
#include <filesystem>
#include <unistd.h>
#include <vector>
#include <string>
#include <utility>
#include <tuple>
#include <algorithm>
#include <sys/wait.h>
#include <spdlog/spdlog.h>
#include <spdlog/cfg/env.h>
#include <atomic>
#include <optional>
#include <array>
#include <cctype>
#include <fstream>
#include <sstream>
#include <boost/interprocess/exceptions.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#if __linux__
#include <grp.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#endif
#if defined(__linux__) && defined(__x86_64__)
#include "static_loader.hpp"
#endif
#ifdef __APPLE__
#include <crt_externs.h>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <unistd.h>
inline char **get_environ()
{
	return *_NSGetEnviron();
}
constexpr const char *AGENT_LIBRARY = "libbpftime-agent.dylib";
constexpr const char *SYSCALL_SERVER_LIBRARY =
	"libbpftime-syscall-server.dylib";
constexpr const char *AGENT_TRANSFORMER_LIBRARY =
	"libbpftime-agent-transformer.dylib";
const char *strchrnul(const char *s, int c)
{
	while (*s && *s != (char)c) {
		s++;
	}
	return s;
}
static int exec_command_env(const char *file, char *const argv[],
			    char *const envp[])
{
	if (strchr(file, '/') != nullptr) {
		execve(file, argv, envp);
		return errno;
	}
	for (const char *path = getenv("PATH"); path && *path;) {
		char buf[PATH_MAX];
		const char *end = strchrnul(path, ':');
		size_t len = end - path;
		memcpy(buf, path, len);
		buf[len] = '/';
		strcpy(buf + len + 1, file);
		execve(buf, argv, envp);
		if (errno != ENOENT)
			return errno;
		path = *end ? end + 1 : nullptr;
	}
	return ENOENT;
}
#elif __linux__
extern char **environ;
constexpr const char *AGENT_LIBRARY = "libbpftime-agent.so";
constexpr const char *SYSCALL_SERVER_LIBRARY = "libbpftime-syscall-server.so";
constexpr const char *AGENT_TRANSFORMER_LIBRARY =
	"libbpftime-agent-transformer.so";
static int exec_command_env(const char *file, char *const argv[],
			    char *const envp[])
{
	execvpe(file, argv, envp);
	return errno;
}
#else
#error "Unsupported Platform"
#endif

static std::atomic<int> subprocess_pid{ 0 };
static_assert(std::atomic<int>::is_always_lock_free);

static std::atomic<bool> g_trace_interrupted{ false };
static std::atomic<pid_t> g_trace_target_pid{ -1 };
static std::atomic<pid_t> g_trace_loader_pid{ -1 };

#if __linux__
static void trace_sigint_handler(int)
{
	g_trace_interrupted.store(true, std::memory_order_release);
}
#endif

static bool str_starts_with(const char *main, const char *pat)
{
	if (strstr(main, pat) == main)
		return true;
	return false;
}

static int run_command(const char *path, const std::vector<std::string> &argv,
		       const char *ld_preload, const char *agent_so,
		       const std::vector<std::string> &env_args,
		       bool enable_agent_ipc = false)
{
	int pid = fork();
	if (pid < 0) {
		spdlog::error("fork failed: {}", strerror(errno));
		return 1;
	}
	if (pid == 0) {
#ifdef __linux__
		if (enable_agent_ipc && setenv("BPFTIME_ENABLE_AGENT_IPC", "1", 0) != 0)
			_exit(1);
#endif
		std::string ld_preload_str("LD_PRELOAD=");
		std::string agent_so_str("AGENT_SO=");
		if (ld_preload)
			ld_preload_str += ld_preload;

		if (agent_so) {
			agent_so_str += agent_so;
		}
		std::vector<const char *> env_arr;
#if __APPLE__
		char **p = get_environ();
#else
		char **p = environ;
#endif
		while (*p) {
			env_arr.push_back(*p);
			p++;
		}
		bool ld_preload_set = false, agent_so_set = false;
		for (auto &s : env_arr) {
			if (ld_preload && str_starts_with(s, "LD_PRELOAD=")) {
				s = ld_preload_str.c_str();
				ld_preload_set = true;
			} else if (ld_preload && str_starts_with(s, "AGENT_SO=")) {
				s = agent_so_str.c_str();
				agent_so_set = true;
			}
		}
		if (ld_preload && !ld_preload_set)
			env_arr.push_back(ld_preload_str.c_str());
		if (ld_preload && !agent_so_set)
			env_arr.push_back(agent_so_str.c_str());
		for (const auto &env_arg : env_args) {
			auto key_end = env_arg.find('=');
			auto prefix = env_arg.substr(0, key_end + 1);
			bool replaced = false;
			for (auto &entry : env_arr) {
				if (str_starts_with(entry, prefix.c_str())) {
					entry = env_arg.c_str();
					replaced = true;
					break;
				}
			}
			if (!replaced) {
				env_arr.push_back(env_arg.c_str());
			}
		}
		env_arr.push_back(nullptr);
		std::vector<const char *> argv_arr;
		argv_arr.push_back(path);
		for (const auto &str : argv)
			argv_arr.push_back(str.c_str());
		argv_arr.push_back(nullptr);
		const int exec_error =
			exec_command_env(path, (char *const *)argv_arr.data(),
					 (char *const *)env_arr.data());
		spdlog::error("execvpe failed for {}: {}", path,
			      strerror(exec_error));
		_exit(exec_error == ENOENT ? 127 : 126);
	} else {
		subprocess_pid = pid;
		int status;
		pid_t cid;
		do {
			cid = waitpid(pid, &status, 0);
		} while (cid < 0 && errno == EINTR);
		subprocess_pid = 0;
		if (cid > 0) {
			if (WIFEXITED(status)) {
				int exit_code = WEXITSTATUS(status);
				if (exit_code != 0) {
					spdlog::error(
						"Program exited abnormally, code={}",
						exit_code);
					return exit_code;
				}
				return 0;
			}
			if (WIFSIGNALED(status)) {
				int signal_code = WTERMSIG(status);
				spdlog::error("Program exited by signal {}",
					      signal_code);
				return 128 + signal_code;
			}
		}
	}
	return 1;
}

static int spawn_command(const char *path, const std::vector<std::string> &argv,
			 const char *ld_preload, const char *agent_so,
			 std::optional<std::pair<uid_t, gid_t>> drop_to)
{
	int pid = fork();
	if (pid == 0) {
#if __linux__
		if (drop_to && geteuid() == 0) {
			auto [uid, gid] = *drop_to;
			if (setgroups(0, nullptr) != 0) {
				spdlog::error(
					"trace: setgroups() failed: {}",
					strerror(errno));
				_exit(1);
			}
			if (setgid(gid) != 0) {
				spdlog::error("trace: setgid({}) failed: {}",
					      (unsigned long)gid,
					      strerror(errno));
				_exit(1);
			}
			if (setuid(uid) != 0) {
				spdlog::error("trace: setuid({}) failed: {}",
					      (unsigned long)uid,
					      strerror(errno));
				_exit(1);
			}
		}
#else
		(void)drop_to;
#endif
		std::string ld_preload_str("LD_PRELOAD=");
		std::string agent_so_str("AGENT_SO=");
		ld_preload_str += ld_preload;

		if (agent_so) {
			agent_so_str += agent_so;
		}
		std::vector<const char *> env_arr;
#if __APPLE__
		char **p = get_environ();
#else
		char **p = environ;
#endif
		while (*p) {
			env_arr.push_back(*p);
			p++;
		}
		bool ld_preload_set = false, agent_so_set = false;
		for (auto &s : env_arr) {
			if (str_starts_with(s, "LD_PRELOAD=")) {
				s = ld_preload_str.c_str();
				ld_preload_set = true;
			} else if (str_starts_with(s, "AGENT_SO=")) {
				s = agent_so_str.c_str();
				agent_so_set = true;
			}
		}
		if (!ld_preload_set)
			env_arr.push_back(ld_preload_str.c_str());
		if (!agent_so_set)
			env_arr.push_back(agent_so_str.c_str());

		env_arr.push_back(nullptr);
		std::vector<const char *> argv_arr;
		argv_arr.push_back(path);
		for (const auto &str : argv)
			argv_arr.push_back(str.c_str());
		argv_arr.push_back(nullptr);
		exec_command_env(path, (char *const *)argv_arr.data(),
				 (char *const *)env_arr.data());
		_exit(127);
	}
	subprocess_pid = pid;
	return pid;
}

#ifdef __linux__
extern "C" const unsigned char bpftime_frida_bootstrap_start[],
	bpftime_frida_bootstrap_end[];
__asm__(".pushsection .rodata\n"
	".balign 16\n"
	".globl bpftime_frida_bootstrap_start\n"
	".hidden bpftime_frida_bootstrap_start\n"
	"bpftime_frida_bootstrap_start:\n"
	".incbin \"" BPFTIME_FRIDA_BOOTSTRAP "\"\n"
	".globl bpftime_frida_bootstrap_end\n"
	".hidden bpftime_frida_bootstrap_end\n"
	"bpftime_frida_bootstrap_end:\n"
	".popsection\n");

// Pick a thread parked in an external-wait syscall (#860); fallback to pid.
static pid_t find_safe_wait_tid(pid_t pid)
{
	static const long waits[] = {
		SYS_ppoll, SYS_pselect6, SYS_nanosleep, SYS_clock_nanosleep,
		SYS_epoll_pwait, SYS_accept4, SYS_wait4, SYS_rt_sigsuspend,
#ifdef SYS_epoll_pwait2
		SYS_epoll_pwait2,
#endif
#ifdef SYS_poll
		SYS_poll, SYS_select, SYS_pause, SYS_epoll_wait, SYS_accept,
#endif
	};
	std::error_code ec;
	for (const auto &e : std::filesystem::directory_iterator(
		     "/proc/" + std::to_string(pid) + "/task", ec)) {
		long nr = -1;
		std::ifstream(e.path() / "syscall") >> nr;
		if (std::find(std::begin(waits), std::end(waits), nr) !=
		    std::end(waits))
			if (int tid = std::atoi(e.path().filename().c_str());
			    tid > 0)
				return tid;
	}
	return pid;
}
#endif

static int inject_by_frida(int pid, const char *inject_path, const char *arg)
{
	spdlog::info("Injecting to {}", pid);
	frida_init();
	auto injector = frida_injector_new();
	GError *err = nullptr;
#ifdef __linux__
	// Frida 17 maps the injected library itself; frida_bootstrap.c loads
	// the agent with the target's dlopen instead.
	std::string request = std::to_string(strlen(inject_path)) + ":" +
			      inject_path + arg;
	GBytes *bootstrap = g_bytes_new_static(
		bpftime_frida_bootstrap_start,
		bpftime_frida_bootstrap_end - bpftime_frida_bootstrap_start);
	auto inject = [&](pid_t tid) {
		return frida_injector_inject_library_blob_sync(
			injector, tid, bootstrap, "bpftime_frida_bootstrap",
			request.c_str(), nullptr, &err);
	};
	pid_t tid = find_safe_wait_tid(pid);
	auto id = inject(tid);
	if (err && tid != pid && kill(pid, 0) == 0) {
		g_clear_error(&err);
		id = inject(pid);
	}
	g_bytes_unref(bootstrap);
#else
	auto id = frida_injector_inject_library_file_sync(injector, pid,
							  inject_path,
							  "bpftime_agent_main",
							  arg, nullptr, &err);
#endif
	if (err) {
		spdlog::error("Failed to inject: {}", err->message);
		g_error_free(err);
		frida_unref(injector);
		frida_deinit();
		return 1;
	}
	spdlog::info("Successfully injected. ID: {}", id);
	frida_injector_close_sync(injector, nullptr, nullptr);
	frida_unref(injector);
	frida_deinit();
	return 0;
}

#if __linux__
// Detach joins the auto-refresh worker and may wait up to 2 s for patched
// CUDA kernels, so it legitimately outlasts the 1 s default IPC timeout.
constexpr int agent_detach_timeout_ms = 10000;
static bool ipc_response_is_ok(const std::string &resp)
{
	return resp.rfind("ok", 0) == 0;
}
#endif

static bool is_all_digits(const std::string &s)
{
	return !s.empty() &&
	       std::all_of(s.begin(), s.end(),
			   [](unsigned char c) { return std::isdigit(c); });
}

static std::vector<int> find_pids_by_comm(const std::string &comm_name)
{
	std::vector<int> matches;
#if __linux__
	std::error_code ec;
	for (const auto &entry :
	     std::filesystem::directory_iterator("/proc", ec)) {
		if (ec)
			break;
		if (!entry.is_directory())
			continue;
		auto leaf = entry.path().filename().string();
		if (!is_all_digits(leaf))
			continue;
		int pid = 0;
		auto res = std::from_chars(
			leaf.data(), leaf.data() + leaf.size(), pid);
		if (res.ec != std::errc{} ||
		    res.ptr != leaf.data() + leaf.size())
			continue;
		std::ifstream ifs(entry.path() / "comm");
		if (!ifs.is_open())
			continue;
		std::string comm;
		if (!std::getline(ifs, comm))
			continue;
		if (comm == comm_name)
			matches.push_back(pid);
	}
#else
	(void)comm_name;
#endif
	return matches;
}

static std::optional<std::pair<uid_t, gid_t>> get_process_uid_gid(int pid)
{
#if __linux__
	std::ifstream ifs("/proc/" + std::to_string(pid) + "/status");
	if (!ifs.is_open())
		return std::nullopt;
	std::string line;
	uid_t uid = (uid_t)-1;
	gid_t gid = (gid_t)-1;
	while (std::getline(ifs, line)) {
		if (line.rfind("Uid:", 0) == 0) {
			std::istringstream iss(line.substr(4));
			unsigned long r = 0;
			if (iss >> r)
				uid = (uid_t)r;
		} else if (line.rfind("Gid:", 0) == 0) {
			std::istringstream iss(line.substr(4));
			unsigned long r = 0;
			if (iss >> r)
				gid = (gid_t)r;
		}
		if (uid != (uid_t)-1 && gid != (gid_t)-1)
			break;
	}
	if (uid == (uid_t)-1 || gid == (gid_t)-1)
		return std::nullopt;
	return std::make_pair(uid, gid);
#else
	(void)pid;
	return std::nullopt;
#endif
}

static const char *get_global_shm_name_for_cli()
{
	const char *name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	if (name == nullptr || name[0] == '\0')
		return "bpftime_maps_shm";
	return name;
}

#if __linux__
static void try_relax_global_shm_permissions_for_target(uid_t target_uid,
							gid_t target_gid)
{
	// When running `bpftime trace` under sudo, an existing shm segment may have
	// been created by root with restrictive permissions. The loader is usually
	// spawned as the target uid/gid, so avoid removing/recreating the shm (which
	// would break already-injected agents); instead, best-effort relax perms.
	// /dev/shm is the default backing store for POSIX shm on Linux.
	// Best-effort: do not fail trace if this can't be adjusted.
	std::string path = std::string("/dev/shm/") + get_global_shm_name_for_cli();
	struct stat st {};
	if (::stat(path.c_str(), &st) != 0) {
		if (errno != ENOENT) {
			spdlog::warn(
				"trace: unable to stat shared memory {}: {}",
				path, strerror(errno));
		}
		return;
	}
	bool ok = true;
	if (st.st_uid != target_uid || st.st_gid != target_gid) {
		if (::chown(path.c_str(), target_uid, target_gid) != 0) {
			spdlog::warn(
				"trace: unable to chown shared memory {} to uid={}, gid={}: {}",
				path, (unsigned long)target_uid,
				(unsigned long)target_gid, strerror(errno));
			ok = false;
		}
	}
	const mode_t desired_mode = (mode_t)(S_IRUSR | S_IWUSR);
	if (((mode_t)st.st_mode & 0777) != desired_mode) {
		if (::chmod(path.c_str(), desired_mode) != 0) {
			spdlog::warn(
				"trace: unable to chmod shared memory {} to {:o}: {}",
				path, (unsigned int)desired_mode,
				strerror(errno));
			ok = false;
		}
	}
	if (ok) {
		spdlog::info(
			"trace: adjusted shared memory ownership/permissions: {}",
			path);
	}
}
#endif

static std::optional<std::filesystem::path> current_exe_path()
{
#if __linux__
	std::array<char, 4096> buf {};
	ssize_t n = readlink("/proc/self/exe", buf.data(), buf.size() - 1);
	if (n <= 0)
		return std::nullopt;
	buf[(std::size_t)n] = '\0';
	return std::filesystem::path(buf.data());
#else
	return std::nullopt;
#endif
}

static std::optional<std::filesystem::path> find_build_root_from_exe()
{
	auto exe = current_exe_path();
	if (!exe)
		return std::nullopt;
	auto dir = exe->parent_path();
	for (int i = 0; i < 6; i++) {
		auto candidate = dir;
		for (int up = 0; up < i; up++)
			candidate = candidate.parent_path();
		if (candidate.empty())
			continue;
		auto agent = candidate / "runtime" / "agent" / AGENT_LIBRARY;
		auto server = candidate / "syscall-server" /
			      SYSCALL_SERVER_LIBRARY;
		std::error_code ec;
		if (std::filesystem::exists(agent, ec) &&
		    std::filesystem::exists(server, ec)) {
			return candidate;
		}
	}
	return std::nullopt;
}

static std::optional<std::filesystem::path> readlink_path(const std::string &p)
{
#if __linux__
	std::array<char, 4096> buf {};
	ssize_t n = readlink(p.c_str(), buf.data(), buf.size() - 1);
	if (n <= 0)
		return std::nullopt;
	buf[(std::size_t)n] = '\0';
	return std::filesystem::path(buf.data());
#else
	(void)p;
	return std::nullopt;
#endif
}

static std::string resolve_cuobjdump_path()
{
	const auto exists = [](const std::filesystem::path &p) -> bool {
		std::error_code ec;
		return std::filesystem::exists(p, ec);
	};

	// Allow overriding with either an absolute path or a PATH-resolved tool name.
	if (const char *p = getenv("BPFTIME_CUOBJDUMP"); p && p[0] != '\0') {
		std::string s(p);
		if (s.find('/') == std::string::npos)
			return s;
		if (exists(s))
			return s;
	}

	const auto try_root = [&](const char *env) -> std::optional<std::string> {
		if (const char *p = getenv(env); p && p[0] != '\0') {
			auto cand = std::filesystem::path(p) / "bin" / "cuobjdump";
			if (exists(cand))
				return cand.string();
		}
		return std::nullopt;
	};

	for (const char *env : {"BPFTIME_CUDA_ROOT", "CUDA_HOME", "CUDA_PATH",
				"LLVMBPF_CUDA_PATH", "CUDAToolkit_ROOT"}) {
		if (auto p = try_root(env))
			return *p;
	}

#if __linux__
	// If CUDA is installed under /usr/local/cuda-* (common on dev machines),
	// auto-detect it without hardcoding a specific version.
	{
		std::error_code ec;
		const std::filesystem::path usr_local("/usr/local");
		for (const auto &entry :
		     std::filesystem::directory_iterator(usr_local, ec)) {
			if (ec)
				break;
			if (!entry.is_directory())
				continue;
			auto name = entry.path().filename().string();
			if (name != "cuda" && !name.starts_with("cuda-"))
				continue;
			auto cand = entry.path() / "bin" / "cuobjdump";
			if (exists(cand))
				return cand.string();
		}
	}
#endif

	return "cuobjdump";
}

static std::optional<std::filesystem::path> prepare_cuda_late_ptx_dir(
	int pid, std::optional<std::pair<uid_t, gid_t>> target_uid_gid)
{
#if __linux__
	auto exe = readlink_path("/proc/" + std::to_string(pid) + "/exe");
	if (!exe)
		return std::nullopt;

	auto read_cmdline_candidates = [&](const std::filesystem::path &primary)
		-> std::vector<std::filesystem::path> {
		std::vector<std::filesystem::path> out;
		out.push_back(primary);
		std::ifstream ifs("/proc/" + std::to_string(pid) + "/cmdline",
				  std::ios::binary);
		if (!ifs.is_open())
			return out;
		std::ostringstream oss;
		oss << ifs.rdbuf();
		std::string buf = oss.str();
		size_t pos = 0;
		while (pos < buf.size()) {
			size_t end = buf.find('\0', pos);
			if (end == std::string::npos)
				end = buf.size();
			std::string tok = buf.substr(pos, end - pos);
			pos = end + 1;
			if (tok.empty())
				continue;
			if (tok[0] == '-')
				continue;
			std::filesystem::path p(tok);
			std::error_code ec;
			if (!std::filesystem::exists(p, ec))
				continue;
			if (!std::filesystem::is_regular_file(p, ec))
				continue;
			if (p == primary)
				continue;
			out.push_back(p);
		}
		return out;
	};

	char tmp_template[] = "/tmp/bpftime-late-ptx.XXXXXX";
	char *dir_c = mkdtemp(tmp_template);
	if (dir_c == nullptr)
		return std::nullopt;

	std::filesystem::path dir(dir_c);
	if (chmod(dir.c_str(), 0700) != 0) {
		std::error_code ec;
		std::filesystem::remove_all(dir, ec);
		return std::nullopt;
	}
	if (geteuid() == 0 && target_uid_gid) {
		if (chown(dir.c_str(), target_uid_gid->first,
			  target_uid_gid->second) != 0) {
			std::error_code ec;
			std::filesystem::remove_all(dir, ec);
			return std::nullopt;
		}
	}

	const auto cuobjdump = resolve_cuobjdump_path();
	auto run_extract = [&](const std::filesystem::path &target_exe) -> bool {
		std::vector<std::string> env_strs;
		for (char **p = ::environ; p && *p; ++p) {
			if (strncmp(*p, "LD_PRELOAD=", 11) == 0)
				continue;
			env_strs.emplace_back(*p);
		}
		env_strs.emplace_back("LD_PRELOAD=");
		std::vector<char *> envp;
		envp.reserve(env_strs.size() + 1);
		for (auto &s : env_strs)
			envp.push_back(s.data());
		envp.push_back(nullptr);

		std::vector<std::string> arg_strs;
		arg_strs.emplace_back(cuobjdump);
		arg_strs.emplace_back("--extract-ptx");
		arg_strs.emplace_back("all");
		arg_strs.emplace_back(target_exe.string());
		std::vector<char *> argv;
		argv.reserve(arg_strs.size() + 1);
		for (auto &s : arg_strs)
			argv.push_back(s.data());
		argv.push_back(nullptr);

		pid_t child_pid = fork();
		if (child_pid == 0) {
			(void)umask(077);
			if (chdir(dir.c_str()) != 0)
				_exit(127);
			execvpe(argv[0], argv.data(), envp.data());
			_exit(errno == ENOENT ? 127 : 126);
		}
		if (child_pid < 0)
			return false;
		int status = 0;
		if (waitpid(child_pid, &status, 0) < 0)
			return false;
		if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
			return false;
		return true;
	};

	bool ok = false;
	for (const auto &cand : read_cmdline_candidates(*exe)) {
		// Clear any leftover PTX from previous attempts.
		std::error_code ec;
		for (const auto &entry :
		     std::filesystem::directory_iterator(dir, ec)) {
			if (ec)
				break;
			if (entry.is_regular_file() &&
			    entry.path().string().ends_with(".ptx")) {
				std::filesystem::remove(entry.path(), ec);
			}
		}
		ok = run_extract(cand);
		if (!ok)
			continue;
		// Check if we got anything.
		size_t ptx_count = 0;
		for (const auto &entry :
		     std::filesystem::directory_iterator(dir, ec)) {
			if (ec)
				break;
			if (!entry.is_regular_file())
				continue;
			if (entry.path().string().ends_with(".ptx"))
				ptx_count++;
		}
		if (ptx_count > 0) {
			spdlog::info(
				"trace: extracted {} PTX file(s) to {}",
				ptx_count, dir.string());
			return dir;
		}
	}
	(void)ok;
	{
		std::error_code ec;
		std::filesystem::remove_all(dir, ec);
	}
	return std::nullopt;
#else
	(void)pid;
	(void)target_uid_gid;
	return std::nullopt;
#endif
}

static std::filesystem::path resolve_library_path_or_exit(
	const std::filesystem::path &install_path,
	const std::filesystem::path &install_relative,
	const std::filesystem::path &build_relative, const char *what)
{
	std::error_code ec;
	if (auto build_root = find_build_root_from_exe(); build_root) {
		auto b = *build_root / build_relative;
		if (std::filesystem::exists(b, ec)) {
			spdlog::info("Using {} from build tree: {}", what,
				     b.c_str());
			return b;
		}
	}
	auto p = install_path / install_relative;
	if (std::filesystem::exists(p, ec))
		return p;
	spdlog::error("Library not found for {}: {}", what, p.c_str());
	std::exit(1);
}

static std::tuple<std::string, std::vector<std::string>, std::vector<std::string>>
extract_path_and_args(const argparse::ArgumentParser &parser,
		      bool include_runtime_env_options,
		      bool include_kernel_loader_options)
{
	auto maybe_items = parser.present<std::vector<std::string>>("COMMAND");
	if (!maybe_items || maybe_items->empty()) {
		std::cerr << parser;
		exit(1);
	}
	std::vector<std::string> items = std::move(*maybe_items);
	std::vector<std::string> env_args;
	if (include_runtime_env_options) {
		if (parser.get<bool>("--no-jit")) {
			env_args.emplace_back("BPFTIME_DISABLE_JIT=true");
		}
		if (include_kernel_loader_options &&
		    parser.get<bool>("--run-with-kernel-verifier")) {
			env_args.emplace_back("BPFTIME_RUN_WITH_KERNEL=true");
		}
		if (include_kernel_loader_options) {
			if (auto pat = parser.present<std::string>(
				    "--bpftime-not-load-pattern")) {
				env_args.emplace_back(
					"BPFTIME_NOT_LOAD_PATTERN=" + *pat);
			}
		}
		if (auto level = parser.present<std::string>("--spdlog-level")) {
			env_args.emplace_back("SPDLOG_LEVEL=" + *level);
		}
		if (auto out = parser.present<std::string>(
			    "--bpftime-log-output")) {
			env_args.emplace_back("BPFTIME_LOG_OUTPUT=" + *out);
		}
		if (parser.get<bool>("--allow-external-maps")) {
			env_args.emplace_back(
				"BPFTIME_ALLOW_EXTERNAL_MAPS=true");
		}
		if (parser.get<bool>("--fuzzy-backtracer")) {
			env_args.emplace_back(
				"BPFTIME_FRIDA_FUZZY_BACKTRACER=true");
		}
		if (auto mem_mb = parser.present<int>("--memory-size")) {
			env_args.emplace_back("BPFTIME_SHM_MEMORY_MB=" +
					      std::to_string(*mem_mb));
		}
	}
	std::string executable = items[0];
	items.erase(items.begin());
	return { executable, items, env_args };
}

static void
add_common_runtime_env_cli_options(argparse::ArgumentParser &command)
{
	command.add_argument("--no-jit")
		.help("Same as BPFTIME_DISABLE_JIT, disable JIT and use interpreter")
		.flag();
	command.add_argument("--spdlog-level")
		.help("Same as SPDLOG_LEVEL, control the log level dynamically. Available levels: trace, debug, info, warn, err, critical, off.");
	command.add_argument("--bpftime-log-output")
		.help("Same as BPFTIME_LOG_OUTPUT, control the log output destination, for example 'console' or a file path.");
	command.add_argument("--allow-external-maps")
		.help("Same as BPFTIME_ALLOW_EXTERNAL_MAPS, allow loading unsupported external maps with the bpftime syscall-server library.")
		.flag();
	command.add_argument("--fuzzy-backtracer")
		.help("Use Frida's fuzzy backtracer for user stack collection; accurate unwinding remains the default.")
		.flag();
	command.add_argument("--memory-size")
		.help("Same as BPFTIME_SHM_MEMORY_MB, set the shared memory size for bpftime maps in MB.")
		.nargs(1)
		.scan<'i', int>();
}

static void add_kernel_loader_cli_options(argparse::ArgumentParser &command)
{
	command.add_argument("--run-with-kernel-verifier")
		.help("Same as BPFTIME_RUN_WITH_KERNEL, load the eBPF application with the kernel eBPF loader and kernel verifier.")
		.flag();
	command.add_argument("--bpftime-not-load-pattern")
		.help("Same as BPFTIME_NOT_LOAD_PATTERN, a regular expression used with BPFTIME_RUN_WITH_KERNEL to skip loading unsupported programs into the kernel.");
}

static void signal_handler(int sig)
{
	if (int pid = subprocess_pid.load(std::memory_order_relaxed)) {
		kill(pid, sig);
	} else if (sig == SIGTERM) {
		signal(SIGTERM, SIG_DFL);
		raise(SIGTERM);
	}
}

static volatile sig_atomic_t trace_pipe_stop = 0;

static void trace_pipe_signal_handler(int)
{
	trace_pipe_stop = 1;
}

// `bpftime trace` with no loader command: consume bpf_printk output from the
// lock-free shared-memory trace pipe and print it on this reader's own
// stdout. The traced processes never write to their host stdio themselves.
static int run_trace_pipe_reader()
{
	try {
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_OPEN_ONLY);
	} catch (const boost::interprocess::interprocess_exception &) {
		std::cerr << "trace: shared memory not found; start a bpftime "
			     "process first\n";
		return 1;
	}
	bpftime::bpftime_trace_pipe *pipe =
		bpftime::shm_holder.global_shared_memory.get_trace_pipe();
	if (pipe == nullptr) {
		std::cerr << "trace: trace pipe missing from the shared-memory "
			     "segment\n";
		return 1;
	}
	struct sigaction sa = {};
	sa.sa_handler = trace_pipe_signal_handler;
	sigemptyset(&sa.sa_mask);
	struct sigaction old_int, old_term;
	sigaction(SIGINT, &sa, &old_int);
	sigaction(SIGTERM, &sa, &old_term);
	uint64_t next_seq = 0;
	char buf[bpftime::bpftime_trace_pipe::TRACE_PIPE_MSG_MAX];
	while (!trace_pipe_stop) {
		size_t n = pipe->read(next_seq, buf);
		if (n != 0) {
			fwrite(buf, 1, n, stdout);
			fflush(stdout);
			continue;
		}
		usleep(20 * 1000);
	}
	sigaction(SIGINT, &old_int, nullptr);
	sigaction(SIGTERM, &old_term, nullptr);
	return 0;
}

int main(int argc, const char **argv)
{
	// Resolve the log destination before anything else logs: until this
	// runs, SPDLOG_* goes to spdlog's default logger, which writes to
	// stdout regardless of BPFTIME_LOG_OUTPUT.
	const char *logger_target = getenv("BPFTIME_LOG_OUTPUT");
	bpftime::bpftime_set_logger(logger_target == nullptr ?
					    DEFAULT_LOGGER_OUTPUT_PATH :
					    logger_target);
	spdlog::cfg::load_env_levels();
	signal(SIGINT, signal_handler);
	signal(SIGTERM, signal_handler);
	signal(SIGTSTP, signal_handler);
	argparse::ArgumentParser program(argv[0]);

	if (auto home_env = getenv("HOME"); home_env) {
		std::string default_location(home_env);
		default_location += "/.bpftime";
		program.add_argument("-i", "--install-location")
			.help("Installing location of bpftime")
			.default_value(default_location)
			.required()
			.nargs(1);
	} else {
		SPDLOG_WARN(
			"Unable to determine home directory. You must specify --install-location");
		program.add_argument("-i", "--install-location")
			.help("Installing location of bpftime")
			.required()
			.nargs(1);
	}

	argparse::ArgumentParser load_command("load");

	load_command
		.add_description(
			"Start an application with bpftime-server injected")
		.add_epilog(
			"For more information and options, please see https://eunomia.dev/bpftime");
	load_command.add_argument("COMMAND")
		.help("Command to run")
		.nargs(argparse::nargs_pattern::at_least_one)
		.remaining();
	add_common_runtime_env_cli_options(load_command);
	add_kernel_loader_cli_options(load_command);

	argparse::ArgumentParser start_command("start");

	start_command
		.add_description(
			"Start an application with bpftime-agent injected")
		.add_epilog(
			"For more information and options, please see https://eunomia.dev/bpftime");
	start_command.add_argument("-s", "--enable-syscall-trace")
		.help("Whether to enable syscall trace")
		.flag();
	start_command.add_argument("--rocm")
		.help("Load bpftime-agent as a ROCprofiler SDK tool for ROCm kernel interception")
		.flag();
	start_command.add_argument("COMMAND")
		.nargs(argparse::nargs_pattern::at_least_one)
		.remaining()
		.help("Command to run");

	argparse::ArgumentParser attach_command("attach");

	attach_command.add_description("Inject bpftime-agent to a certain pid")
		.add_epilog(
			"For more information and options, please see https://eunomia.dev/bpftime");
	attach_command.add_argument("-s", "--enable-syscall-trace")
		.help("Whether to enable syscall trace")
		.flag();
	attach_command.add_argument("PID").scan<'i', int>();

	argparse::ArgumentParser detach_command("detach");
	detach_command.add_description("Detach all attached agents")
		.add_epilog(
			"For more information and options, please see https://eunomia.dev/bpftime");

	argparse::ArgumentParser trace_command("trace");
	trace_command.add_description(
		"With no command, read bpf_printk output from the shared-memory trace pipe. With a target and command, run a loader with bpftime-server injected, then attach bpftime-agent to a running process");
	trace_command.add_argument("--pid")
		.help("Target PID to attach bpftime-agent")
		.default_value(-1)
		.scan<'i', int>();
	trace_command.add_argument("--pidof")
		.help("Resolve PID by /proc/<pid>/comm name (Linux only); must match exactly and be unique")
		.default_value(std::string());
	trace_command.add_argument("COMMAND")
		.nargs(argparse::nargs_pattern::any)
		.remaining()
		.help("Loader command to run (will be injected with bpftime-server); omit to read the trace pipe");

	program.add_subparser(load_command);
	program.add_subparser(start_command);
	program.add_subparser(attach_command);
	program.add_subparser(detach_command);
	program.add_subparser(trace_command);
	try {
		program.parse_args(argc, argv);
	} catch (const std::exception &err) {
		std::cerr << err.what() << std::endl;
		std::cerr << program;
		std::exit(1);
	}
	if (!program) {
		std::cerr << program;
		std::exit(1);
	}
	std::filesystem::path install_path(program.get("install-location"));
	if (program.is_subcommand_used("load")) {
		auto so_path = resolve_library_path_or_exit(
			install_path, SYSCALL_SERVER_LIBRARY,
			std::filesystem::path("syscall-server") /
				SYSCALL_SERVER_LIBRARY,
			"syscall-server");
		auto [executable_path, extra_args, env_args] =
			extract_path_and_args(load_command, true, true);
#if defined(__linux__) && defined(__x86_64__)
		if (auto status = run_static_loader(executable_path, extra_args,
						    so_path.string(), env_args,
						    subprocess_pid))
			return *status;
#endif
		return run_command(executable_path.c_str(), extra_args,
				   so_path.c_str(), nullptr, env_args);
	} else if (program.is_subcommand_used("start")) {
		const bool rocm = start_command.get<bool>("rocm");
		if (rocm && start_command.get<bool>("enable-syscall-trace")) {
			std::cerr << "--rocm and --enable-syscall-trace cannot be combined\n";
			return 1;
		}
#ifndef BPFTIME_ENABLE_ROCM_ATTACH
		if (rocm) {
			std::cerr << "--rocm requires a build with BPFTIME_ENABLE_ROCM_ATTACH=ON\n";
			return 1;
		}
#endif
		auto agent_path = resolve_library_path_or_exit(
			install_path, AGENT_LIBRARY,
			std::filesystem::path("runtime") / "agent" /
				AGENT_LIBRARY,
			"agent");
		auto [executable_path, extra_args, env_args] =
			extract_path_and_args(start_command, false, false);
		if (rocm) {
			// ROCprofiler-register loads the SDK and its tools on the
			// application's first ROCm call; no rocprofv3 subprocess is needed.
			std::string libraries;
			if (const char *existing = getenv("ROCP_TOOL_LIBRARIES"))
				libraries = existing;
			const auto agent = std::filesystem::absolute(agent_path).string();
			if (agent.find(':') != std::string::npos) {
				std::cerr << "ROCm agent path cannot contain ':'\n";
				return 1;
			}
			bool present = false;
			std::istringstream entries(libraries);
			for (std::string entry; std::getline(entries, entry, ':');)
				present = present || entry == agent;
			if (!libraries.empty() && libraries.back() != ':')
				libraries += ':';
			if (!present)
				libraries += agent + ':';
			// Retain a trailing separator for SDK versions whose parser
			// otherwise drops the last entry in a multi-tool list.
			env_args.emplace_back("ROCP_TOOL_LIBRARIES=" + libraries);
			env_args.emplace_back("BPFTIME_ROCM_ATTACH=1");
			return run_command(executable_path.c_str(), extra_args,
					   nullptr, nullptr, env_args);
		}
		if (start_command.get<bool>("enable-syscall-trace")) {
			auto transformer_path = resolve_library_path_or_exit(
				install_path, AGENT_TRANSFORMER_LIBRARY,
				std::filesystem::path("attach") /
					"text_segment_transformer" /
					AGENT_TRANSFORMER_LIBRARY,
				"agent-transformer");
			// transformer_path += ":/usr/lib/libclient.so";
			return run_command(executable_path.c_str(), extra_args,
					   transformer_path.c_str(),
					   agent_path.c_str(), env_args, true);
		} else {
			// agent_path += ":/usr/lib/libclient.so";
			return run_command(executable_path.c_str(), extra_args,
					   agent_path.c_str(), nullptr,
					   env_args, true);
		}
	} else if (program.is_subcommand_used("attach")) {
		auto agent_path = resolve_library_path_or_exit(
			install_path, AGENT_LIBRARY,
			std::filesystem::path("runtime") / "agent" /
				AGENT_LIBRARY,
			"agent");
		auto pid = attach_command.get<int>("PID");
		if (attach_command.get<bool>("enable-syscall-trace")) {
			auto transformer_path = resolve_library_path_or_exit(
				install_path, AGENT_TRANSFORMER_LIBRARY,
				std::filesystem::path("attach") /
					"text_segment_transformer" /
					AGENT_TRANSFORMER_LIBRARY,
				"agent-transformer");
			return inject_by_frida(pid, transformer_path.c_str(),
					       agent_path.c_str());
		} else {
			return inject_by_frida(pid, agent_path.c_str(), "");
		}
	} else if (program.is_subcommand_used("trace")) {
		if (!trace_command.is_used("COMMAND"))
			return run_trace_pipe_reader();
		auto pid = trace_command.get<int>("pid");
		auto pidof_name = trace_command.get<std::string>("pidof");
		if (pid > 0 && !pidof_name.empty()) {
			spdlog::error(
				"trace: --pid and --pidof are mutually exclusive");
			return 1;
		}
		if (!pidof_name.empty()) {
			auto matches = find_pids_by_comm(pidof_name);
			if (matches.empty()) {
				spdlog::error(
					"trace: no process matched --pidof {}",
					pidof_name);
				return 1;
			}
			if (matches.size() != 1) {
				spdlog::error(
					"trace: --pidof {} matched {} processes, please specify --pid instead",
					pidof_name, matches.size());
				for (auto p : matches) {
					spdlog::error("matched pid={}", p);
				}
				return 1;
			}
			pid = matches[0];
			spdlog::info("Resolved --pidof {} -> pid {}",
				     pidof_name, pid);
		}
		if (pid <= 0) {
			spdlog::error(
				"trace: you must specify either --pid <PID> or --pidof <COMM>");
			return 1;
		}
		std::optional<std::pair<uid_t, gid_t>> drop_to;
#if __linux__
		if (geteuid() == 0) {
			if (auto ug = get_process_uid_gid(pid); ug) {
				drop_to = ug;
				spdlog::info(
					"trace: will run loader as target uid={}, gid={}",
					(unsigned long)ug->first,
					(unsigned long)ug->second);
				try_relax_global_shm_permissions_for_target(
					ug->first, ug->second);
			} else {
				spdlog::warn(
					"trace: unable to resolve target uid/gid; loader will run as root (may break shm permissions)");
			}
		}
#endif

		auto late_ptx_dir = prepare_cuda_late_ptx_dir(pid, drop_to);
		struct late_ptx_dir_guard {
			std::optional<std::filesystem::path> dir;
			~late_ptx_dir_guard()
			{
				if (!dir)
					return;
				std::error_code ec;
				std::filesystem::remove_all(*dir, ec);
			}
		};
		late_ptx_dir_guard late_ptx_cleanup{ late_ptx_dir };
		auto agent_path = resolve_library_path_or_exit(
			install_path, AGENT_LIBRARY,
			std::filesystem::path("runtime") / "agent" /
				AGENT_LIBRARY,
			"agent");
		auto server_path = resolve_library_path_or_exit(
			install_path, SYSCALL_SERVER_LIBRARY,
			std::filesystem::path("syscall-server") /
				SYSCALL_SERVER_LIBRARY,
			"syscall-server");
		spdlog::info("trace: using syscall-server `{}`",
			     server_path.string());
		spdlog::info("trace: using agent `{}`", agent_path.string());

		auto [executable_path, extra_args, env_args] =
			extract_path_and_args(trace_command, false, false);
		(void)env_args;
		int child_pid = spawn_command(executable_path.c_str(), extra_args,
					      server_path.c_str(), nullptr,
					      drop_to);
		if (child_pid <= 0) {
			spdlog::error("Failed to spawn loader process");
			return 1;
		}
		spdlog::info("trace: loader pid={}", child_pid);

#if __linux__
		// Ensure Ctrl+C triggers an orderly shutdown: detach agent first, then
		// stop the loader to avoid CUDA IPC allocations being torn down while
		// the target still uses them.
		g_trace_target_pid.store(pid, std::memory_order_release);
		g_trace_loader_pid.store(child_pid, std::memory_order_release);
		g_trace_interrupted.store(false, std::memory_order_release);
		struct sigaction sa {};
		sa.sa_handler = trace_sigint_handler;
		sigemptyset(&sa.sa_mask);
		sa.sa_flags = 0;
		struct sigaction old_int {};
		struct sigaction old_term {};
		(void)sigaction(SIGINT, &sa, &old_int);
		(void)sigaction(SIGTERM, &sa, &old_term);
#endif

		std::string agent_arg = "force_reinit=1";
		if (late_ptx_dir) {
			agent_arg += ";cuda_late_ptx_dir=" + late_ptx_dir->string();
		} else {
			agent_arg += ";cuda_disable_cuobjdump=1";
		}

		int rc = 0;
		bool agent_attached = false;
#if __linux__
		// Wait for loader SHM; the preload agent itself never blocks.
		const auto shm_file =
			std::string("/dev/shm/") + bpftime::get_global_shm_name();
		for (int i = 0, ws = 0;
		     i < 60 && waitpid(child_pid, &ws, WNOHANG) == 0; i++) {
			if (access(shm_file.c_str(), F_OK) == 0 &&
			    bpftime::shm_lifecycle_lock(
				    bpftime::get_global_shm_name(), true)
				    .owns_lock())
				break;
			usleep(50000);
		}
		// Prefer IPC refresh if an agent is already present in the target
		// process; fall back to Frida injection otherwise.
		std::string req = "refresh " + agent_arg;
		std::string refresh_resp;
		if (bpftime::try_send_agent_ipc(pid, req, &refresh_resp,
						agent_detach_timeout_ms) &&
		    ipc_response_is_ok(refresh_resp)) {
			spdlog::info("trace: refreshed existing agent via IPC");
			agent_attached = true;
		} else
#endif
		{
			rc = inject_by_frida(pid, agent_path.c_str(),
					     agent_arg.c_str());
			agent_attached = (rc == 0);
		}

		int status = 0;
#if __linux__
		bool stop_requested = false;
		for (;;) {
			pid_t w = waitpid(child_pid, &status, 0);
			if (w == child_pid)
				break;
			if (w < 0 && errno == EINTR) {
				if (g_trace_interrupted.load(
					    std::memory_order_acquire)) {
					// Orderly Ctrl+C: detach the agent first so
					// the target stops using loader-owned CUDA
					// IPC buffers, then stop the loader.
					if (!stop_requested) {
						stop_requested = true;
						if (agent_attached) {
							std::string detach_resp;
							bool detached =
								bpftime::try_send_agent_ipc(
									pid,
									"detach",
									&detach_resp,
									agent_detach_timeout_ms) &&
								ipc_response_is_ok(
									detach_resp);
							if (!detached) {
								rc = 1;
								spdlog::warn(
									"trace: agent IPC detach failed: {}",
									detach_resp);
							}
						}
						(void)kill(child_pid, SIGINT);
					}
					continue;
				}
				continue;
			}
			break;
		}

		// Whether trace exited normally or via Ctrl+C, request agent detach
		// so the target stops using CUDA IPC resources.
		if (agent_attached) {
			std::string detach_resp;
			bool detached =
				bpftime::try_send_agent_ipc(pid, "detach",
							     &detach_resp,
							     agent_detach_timeout_ms) &&
				ipc_response_is_ok(detach_resp);
			if (!detached) {
				rc = 1;
				spdlog::warn(
					"trace: agent IPC detach failed: {}",
					detach_resp);
			}
		}
		(void)sigaction(SIGINT, &old_int, nullptr);
		(void)sigaction(SIGTERM, &old_term, nullptr);
#else
		(void)waitpid(child_pid, &status, 0);
#endif
		return rc;
	} else if (program.is_subcommand_used("detach")) {
		SPDLOG_DEBUG("Detaching..");
		try {
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_OPEN_ONLY);
		} catch (const boost::interprocess::interprocess_exception &) {
			SPDLOG_WARN(
				"Shared memory not created, seems syscall server is not running");
			return 0;
		}
#ifdef __linux__
		std::vector<int> pids;
		if (!bpftime::shm_holder.global_shared_memory
			     .iterate_all_pids_in_alive_agent_set(
				     [&](int pid) { pids.push_back(pid); }))
			return 1;
		bool failed = false;
		for (int pid : pids) {
			std::string response;
			if (!bpftime::try_send_agent_ipc(pid, "detach",
							 &response,
							 agent_detach_timeout_ms) ||
			    !ipc_response_is_ok(response)) {
				SPDLOG_WARN("Unable to detach process {} via IPC: {}",
					    pid, response);
				failed = true;
			}
		}
		if (pids.empty())
			SPDLOG_INFO("No attached process found.");
		return failed ? 1 : 0;
#else
		SPDLOG_WARN("Agent IPC detach is supported on Linux only.");
		return 1;
#endif
	}
	return 0;
}
