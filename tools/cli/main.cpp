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
#include <sys/stat.h>
#include <sys/syscall.h>
#endif
#if defined(__linux__) && defined(__x86_64__)
#include "static_loader.hpp"
#endif
#ifdef __APPLE__
#include <crt_externs.h>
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

#if __linux__
static std::atomic<bool> g_trace_interrupted{ false };

static void trace_sigint_handler(int)
{
	g_trace_interrupted.store(true, std::memory_order_release);
}
#endif

// Snapshot the current environment, replacing or appending LD_PRELOAD/AGENT_SO
// and every extra KEY=VALUE entry. `owned` keeps the built LD_PRELOAD/AGENT_SO
// strings alive until execve().
static std::vector<const char *>
build_envp(const char *ld_preload, const char *agent_so,
	   const std::vector<std::string> &extra,
	   std::vector<std::string> &owned)
{
	std::vector<const char *> envp;
#if __APPLE__
	char **p = get_environ();
#else
	char **p = environ;
#endif
	while (*p) {
		envp.push_back(*p);
		p++;
	}
	auto upsert = [&](const char *entry) {
		size_t key_len = strchr(entry, '=') - entry + 1;
		auto matches = [&](const char *slot) {
			return strncmp(slot, entry, key_len) == 0;
		};
		auto first = std::find_if(envp.begin(), envp.end(), matches);
		if (first == envp.end()) {
			envp.push_back(entry);
			return;
		}
		*first = entry;
		envp.erase(std::remove_if(first + 1, envp.end(), matches),
			   envp.end());
	};
	if (ld_preload) {
		owned.emplace_back("LD_PRELOAD=");
		owned.back() += ld_preload;
		owned.emplace_back("AGENT_SO=");
		if (agent_so)
			owned.back() += agent_so;
		upsert(owned[0].c_str());
		upsert(owned[1].c_str());
	}
	for (const auto &entry : extra)
		upsert(entry.c_str());
	envp.push_back(nullptr);
	return envp;
}

static std::vector<const char *>
build_argv(const char *path, const std::vector<std::string> &arguments)
{
	std::vector<const char *> argv;
	argv.push_back(path);
	for (const auto &arg : arguments)
		argv.push_back(arg.c_str());
	argv.push_back(nullptr);
	return argv;
}

// Single fork/exec path used by every subcommand: the child optionally drops
// privileges, prepares one shared environment and execs the target. The parent
// records the pid for signal forwarding and returns it.
static pid_t launch_child(const char *path,
			  const std::vector<std::string> &arguments,
			  const char *ld_preload, const char *agent_so,
			  const std::vector<std::string> &env_args,
			  std::optional<std::pair<uid_t, gid_t>> drop_to,
			  bool enable_agent_ipc,
			  bool exec_failure_always_127 = false)
{
	int pid = fork();
	if (pid != 0) {
		if (pid > 0)
			subprocess_pid = pid;
		return pid;
	}
#if __linux__
	if (drop_to && geteuid() == 0) {
		auto [uid, gid] = *drop_to;
		if (setgroups(0, nullptr) != 0 || setgid(gid) != 0 ||
		    setuid(uid) != 0) {
			spdlog::error("trace: privilege drop failed: {}",
				      strerror(errno));
			_exit(1);
		}
	}
	if (enable_agent_ipc && setenv("BPFTIME_ENABLE_AGENT_IPC", "1", 0) != 0)
		_exit(1);
#else
	(void)drop_to;
	(void)enable_agent_ipc;
#endif
	std::vector<std::string> owned;
	auto envp = build_envp(ld_preload, agent_so, env_args, owned);
	auto argv = build_argv(path, arguments);
	const int exec_error = exec_command_env(
		path, (char *const *)argv.data(), (char *const *)envp.data());
	spdlog::error("exec failed for {}: {}", path, strerror(exec_error));
	_exit(exec_failure_always_127 || exec_error == ENOENT ? 127 : 126);
}

// Launch the target and wait for it, translating its termination into the
// CLI's exit code.
static int run_command(const char *path, const std::vector<std::string> &argv,
		       const char *ld_preload, const char *agent_so,
		       const std::vector<std::string> &env_args,
		       bool enable_agent_ipc = false)
{
	const pid_t pid =
		launch_child(path, argv, ld_preload, agent_so, env_args,
			     std::nullopt, enable_agent_ipc);
	if (pid < 0) {
		spdlog::error("fork failed: {}", strerror(errno));
		return 1;
	}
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
	return 1;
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
		SYS_ppoll,	  SYS_pselect6,
		SYS_nanosleep,	  SYS_clock_nanosleep,
		SYS_epoll_pwait,  SYS_accept4,
		SYS_wait4,	  SYS_rt_sigsuspend,
#ifdef SYS_epoll_pwait2
		SYS_epoll_pwait2,
#endif
#ifdef SYS_poll
		SYS_poll,	  SYS_select,
		SYS_pause,	  SYS_epoll_wait,
		SYS_accept,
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
	std::string request =
		std::to_string(strlen(inject_path)) + ":" + inject_path + arg;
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
		auto res = std::from_chars(leaf.data(),
					   leaf.data() + leaf.size(), pid);
		if (res.ec != std::errc{} ||
		    res.ptr != leaf.data() + leaf.size())
			continue;
		std::ifstream ifs(entry.path() / "comm");
		std::string comm;
		if (ifs.is_open() && std::getline(ifs, comm) &&
		    comm == comm_name)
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
		if (line.rfind("Uid:", 0) != 0 && line.rfind("Gid:", 0) != 0)
			continue;
		std::istringstream iss(line.substr(4));
		unsigned long r = 0;
		if (iss >> r) {
			if (line[0] == 'U')
				uid = (uid_t)r;
			else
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

#if __linux__
static void try_relax_global_shm_permissions_for_target(uid_t target_uid,
							gid_t target_gid)
{
	// Best-effort relax of an shm segment created by root so the loader,
	// spawned as the target uid/gid, can reuse it instead of recreating it.
	const char *shm_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	std::string path =
		"/dev/shm/" + std::string((shm_name && *shm_name) ?
						  shm_name :
						  "bpftime_maps_shm");
	struct stat st {};
	if (::stat(path.c_str(), &st) != 0) {
		if (errno != ENOENT)
			spdlog::warn(
				"trace: unable to stat shared memory {}: {}",
				path, strerror(errno));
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
	if (((mode_t)st.st_mode & 0777) != desired_mode &&
	    ::chmod(path.c_str(), desired_mode) != 0) {
		spdlog::warn(
			"trace: unable to chmod shared memory {} to {:o}: {}",
			path, (unsigned int)desired_mode, strerror(errno));
		ok = false;
	}
	if (ok)
		spdlog::info("trace: adjusted shared memory permissions: {}",
			     path);
}
#endif

static std::optional<std::filesystem::path> readlink_path(const std::string &p)
{
#if __linux__
	std::array<char, 4096> buf{};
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

static std::optional<std::filesystem::path> find_build_root_from_exe()
{
	auto exe = readlink_path("/proc/self/exe");
	if (!exe)
		return std::nullopt;
	auto candidate = exe->parent_path();
	for (int i = 0; i < 6 && !candidate.empty(); i++) {
		auto agent = candidate / "runtime" / "agent" / AGENT_LIBRARY;
		auto server =
			candidate / "syscall-server" / SYSCALL_SERVER_LIBRARY;
		std::error_code ec;
		if (std::filesystem::exists(agent, ec) &&
		    std::filesystem::exists(server, ec))
			return candidate;
		candidate = candidate.parent_path();
	}
	return std::nullopt;
}

static std::string resolve_cuobjdump_path()
{
	const auto exists = [](const std::filesystem::path &p) -> bool {
		std::error_code ec;
		return std::filesystem::exists(p, ec);
	};

	// Allow overriding with either an absolute path or a PATH-resolved
	// name.
	if (const char *p = getenv("BPFTIME_CUOBJDUMP"); p && p[0] != '\0') {
		std::string s(p);
		if (s.find('/') == std::string::npos || exists(s))
			return s;
	}

	const auto try_root =
		[&](const char *env) -> std::optional<std::string> {
		if (const char *p = getenv(env); p && p[0] != '\0') {
			auto cand =
				std::filesystem::path(p) / "bin" / "cuobjdump";
			if (exists(cand))
				return cand.string();
		}
		return std::nullopt;
	};

	for (const char *env : { "BPFTIME_CUDA_ROOT", "CUDA_HOME", "CUDA_PATH",
				 "LLVMBPF_CUDA_PATH", "CUDAToolkit_ROOT" }) {
		if (auto p = try_root(env))
			return *p;
	}

#if __linux__
	// Auto-detect /usr/local/cuda[-*] without hardcoding a version.
	std::error_code ec;
	for (const auto &entry :
	     std::filesystem::directory_iterator("/usr/local", ec)) {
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
#endif

	return "cuobjdump";
}

#if __linux__
static std::optional<std::filesystem::path>
prepare_cuda_late_ptx_dir(int pid,
			  std::optional<std::pair<uid_t, gid_t>> target_uid_gid)
{
	auto exe = readlink_path("/proc/" + std::to_string(pid) + "/exe");
	if (!exe)
		return std::nullopt;

	auto read_cmdline_candidates =
		[&](const std::filesystem::path &primary) {
			std::vector<std::filesystem::path> out{ primary };
			std::ifstream ifs("/proc/" + std::to_string(pid) +
						  "/cmdline",
					  std::ios::binary);
			if (!ifs.is_open())
				return out;
			std::ostringstream oss;
			oss << ifs.rdbuf();
			std::string buf = oss.str();
			for (size_t pos = 0; pos < buf.size();) {
				size_t end = buf.find('\0', pos);
				if (end == std::string::npos)
					end = buf.size();
				std::string tok = buf.substr(pos, end - pos);
				pos = end + 1;
				std::filesystem::path p(tok);
				std::error_code ec;
				if (!tok.empty() && tok[0] != '-' &&
				    std::filesystem::is_regular_file(p, ec) &&
				    p != primary)
					out.push_back(p);
			}
			return out;
		};

	char tmp_template[] = "/tmp/bpftime-late-ptx.XXXXXX";
	char *dir_c = mkdtemp(tmp_template);
	if (dir_c == nullptr)
		return std::nullopt;
	std::filesystem::path dir(dir_c);
	auto abort_dir = [&]() -> std::optional<std::filesystem::path> {
		std::error_code ec;
		std::filesystem::remove_all(dir, ec);
		return std::nullopt;
	};
	if (chmod(dir.c_str(), 0700) != 0)
		return abort_dir();
	if (geteuid() == 0 && target_uid_gid &&
	    chown(dir.c_str(), target_uid_gid->first, target_uid_gid->second) !=
		    0)
		return abort_dir();

	const auto cuobjdump = resolve_cuobjdump_path();
	auto run_extract =
		[&](const std::filesystem::path &target_exe) -> bool {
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

		std::vector<std::string> arg_strs{ cuobjdump, "--extract-ptx",
						   "all", target_exe.string() };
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
		return waitpid(child_pid, &status, 0) >= 0 &&
		       WIFEXITED(status) && WEXITSTATUS(status) == 0;
	};

	auto each_ptx = [&](auto &&fn) {
		std::error_code ec;
		for (const auto &entry :
		     std::filesystem::directory_iterator(dir, ec)) {
			if (ec)
				break;
			if (entry.is_regular_file() &&
			    entry.path().string().ends_with(".ptx"))
				fn(entry.path());
		}
	};
	for (const auto &cand : read_cmdline_candidates(*exe)) {
		// Clear any leftover PTX from previous attempts.
		each_ptx([](const std::filesystem::path &p) {
			std::error_code ec;
			std::filesystem::remove(p, ec);
		});
		if (!run_extract(cand))
			continue;
		size_t ptx_count = 0;
		each_ptx([&](const std::filesystem::path &) { ptx_count++; });
		if (ptx_count > 0) {
			spdlog::info("trace: extracted {} PTX file(s) to {}",
				     ptx_count, dir.string());
			return dir;
		}
	}
	return abort_dir();
}
#else
static std::optional<std::filesystem::path>
prepare_cuda_late_ptx_dir(int, std::optional<std::pair<uid_t, gid_t>>)
{
	return std::nullopt;
}
#endif

static std::filesystem::path
resolve_library_path_or_exit(const std::filesystem::path &install_path,
			     const std::filesystem::path &install_relative,
			     const std::filesystem::path &build_relative,
			     const char *what)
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

struct CommandSpec {
	std::string executable;
	std::vector<std::string> arguments;
	std::vector<std::string> environment;
};

static CommandSpec extract_path_and_args(const argparse::ArgumentParser &parser,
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
		auto flag_env = [&](const char *option,
				    const char *assignment) {
			if (parser.get<bool>(option))
				env_args.emplace_back(assignment);
		};
		auto value_env = [&](const char *option,
				     const std::string &assignment) {
			if (auto value = parser.present<std::string>(option))
				env_args.emplace_back(assignment + *value);
		};
		flag_env("--no-jit", "BPFTIME_DISABLE_JIT=true");
		if (include_kernel_loader_options) {
			flag_env("--run-with-kernel-verifier",
				 "BPFTIME_RUN_WITH_KERNEL=true");
			value_env("--bpftime-not-load-pattern",
				  "BPFTIME_NOT_LOAD_PATTERN=");
		}
		value_env("--spdlog-level", "SPDLOG_LEVEL=");
		value_env("--bpftime-log-output", "BPFTIME_LOG_OUTPUT=");
		flag_env("--allow-external-maps",
			 "BPFTIME_ALLOW_EXTERNAL_MAPS=true");
		flag_env("--fuzzy-backtracer",
			 "BPFTIME_FRIDA_FUZZY_BACKTRACER=true");
		if (auto mem_mb = parser.present<int>("--memory-size"))
			env_args.emplace_back("BPFTIME_SHM_MEMORY_MB=" +
					      std::to_string(*mem_mb));
	}
	CommandSpec spec;
	spec.executable = items[0];
	items.erase(items.begin());
	spec.arguments = std::move(items);
	spec.environment = std::move(env_args);
	return spec;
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

static void add_subcommand_meta(argparse::ArgumentParser &command,
				const char *description)
{
	command.add_description(description)
		.add_epilog(
			"For more information and options, please see https://eunomia.dev/bpftime");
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

	auto &install_arg = program.add_argument("-i", "--install-location")
				    .help("Installing location of bpftime")
				    .required()
				    .nargs(1);
	if (auto home_env = getenv("HOME"); home_env)
		install_arg.default_value(std::string(home_env) + "/.bpftime");
	else
		SPDLOG_WARN(
			"Unable to determine home directory. You must specify --install-location");

	argparse::ArgumentParser load_command("load");
	add_subcommand_meta(
		load_command,
		"Start an application with bpftime-server injected");
	load_command.add_argument("COMMAND")
		.help("Command to run")
		.nargs(argparse::nargs_pattern::at_least_one)
		.remaining();
	add_common_runtime_env_cli_options(load_command);
	add_kernel_loader_cli_options(load_command);

	argparse::ArgumentParser start_command("start");
	add_subcommand_meta(start_command,
			    "Start an application with bpftime-agent injected");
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
	add_subcommand_meta(attach_command,
			    "Inject bpftime-agent to a certain pid");
	attach_command.add_argument("-s", "--enable-syscall-trace")
		.help("Whether to enable syscall trace")
		.flag();
	attach_command.add_argument("PID").scan<'i', int>();

	argparse::ArgumentParser detach_command("detach");
	add_subcommand_meta(detach_command, "Detach all attached agents");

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
	auto resolve_agent = [&]() {
		return resolve_library_path_or_exit(
			install_path, AGENT_LIBRARY,
			std::filesystem::path("runtime") / "agent" /
				AGENT_LIBRARY,
			"agent");
	};
	auto resolve_server = [&]() {
		return resolve_library_path_or_exit(
			install_path, SYSCALL_SERVER_LIBRARY,
			std::filesystem::path("syscall-server") /
				SYSCALL_SERVER_LIBRARY,
			"syscall-server");
	};
	auto resolve_transformer = [&]() {
		return resolve_library_path_or_exit(
			install_path, AGENT_TRANSFORMER_LIBRARY,
			std::filesystem::path("attach") /
				"text_segment_transformer" /
				AGENT_TRANSFORMER_LIBRARY,
			"agent-transformer");
	};
	if (program.is_subcommand_used("load")) {
		auto so_path = resolve_server();
		auto spec = extract_path_and_args(load_command, true, true);
#if defined(__linux__) && defined(__x86_64__)
		if (auto status = run_static_loader(
			    spec.executable, spec.arguments, so_path.string(),
			    spec.environment, subprocess_pid))
			return *status;
#endif
		return run_command(spec.executable.c_str(), spec.arguments,
				   so_path.c_str(), nullptr, spec.environment);
	} else if (program.is_subcommand_used("start")) {
		const bool rocm = start_command.get<bool>("rocm");
		if (rocm && start_command.get<bool>("enable-syscall-trace")) {
			std::cerr
				<< "--rocm and --enable-syscall-trace cannot be combined\n";
			return 1;
		}
#ifndef BPFTIME_ENABLE_ROCM_ATTACH
		if (rocm) {
			std::cerr
				<< "--rocm requires a build with BPFTIME_ENABLE_ROCM_ATTACH=ON\n";
			return 1;
		}
#endif
		auto agent_path = resolve_agent();
		auto spec = extract_path_and_args(start_command, false, false);
		if (rocm) {
			// ROCprofiler-register loads the SDK and its tools on
			// the application's first ROCm call; no rocprofv3
			// subprocess is needed.
			std::string libraries;
			if (const char *existing =
				    getenv("ROCP_TOOL_LIBRARIES"))
				libraries = existing;
			const auto agent =
				std::filesystem::absolute(agent_path).string();
			if (agent.find(':') != std::string::npos) {
				std::cerr
					<< "ROCm agent path cannot contain ':'\n";
				return 1;
			}
			bool present = false;
			std::istringstream entries(libraries);
			for (std::string entry;
			     std::getline(entries, entry, ':');)
				present = present || entry == agent;
			if (!libraries.empty() && libraries.back() != ':')
				libraries += ':';
			if (!present)
				libraries += agent + ':';
			// Retain a trailing separator for SDK versions whose
			// parser otherwise drops the last entry.
			spec.environment.emplace_back("ROCP_TOOL_LIBRARIES=" +
						      libraries);
			spec.environment.emplace_back("BPFTIME_ROCM_ATTACH=1");
			return run_command(spec.executable.c_str(),
					   spec.arguments, nullptr, nullptr,
					   spec.environment);
		}
		if (start_command.get<bool>("enable-syscall-trace")) {
			auto transformer_path = resolve_transformer();
			return run_command(spec.executable.c_str(),
					   spec.arguments,
					   transformer_path.c_str(),
					   agent_path.c_str(), spec.environment,
					   true);
		}
		return run_command(spec.executable.c_str(), spec.arguments,
				   agent_path.c_str(), nullptr,
				   spec.environment, true);
	} else if (program.is_subcommand_used("attach")) {
		auto agent_path = resolve_agent();
		auto pid = attach_command.get<int>("PID");
		if (attach_command.get<bool>("enable-syscall-trace")) {
			auto transformer_path = resolve_transformer();
			return inject_by_frida(pid, transformer_path.c_str(),
					       agent_path.c_str());
		}
		return inject_by_frida(pid, agent_path.c_str(), "");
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
				for (auto p : matches)
					spdlog::error("matched pid={}", p);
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
		auto agent_path = resolve_agent();
		auto server_path = resolve_server();
		spdlog::info("trace: using syscall-server `{}`",
			     server_path.string());
		spdlog::info("trace: using agent `{}`", agent_path.string());

		auto spec = extract_path_and_args(trace_command, false, false);
		int child_pid =
			launch_child(spec.executable.c_str(), spec.arguments,
				     server_path.c_str(), nullptr,
				     spec.environment, drop_to, false, true);
		if (child_pid <= 0) {
			spdlog::error("Failed to spawn loader process");
			return 1;
		}
		spdlog::info("trace: loader pid={}", child_pid);

#if __linux__
		// Ensure Ctrl+C triggers an orderly shutdown: detach agent
		// first, then stop the loader to avoid CUDA IPC allocations
		// being torn down while the target still uses them.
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
		if (late_ptx_dir)
			agent_arg +=
				";cuda_late_ptx_dir=" + late_ptx_dir->string();
		else
			agent_arg += ";cuda_disable_cuobjdump=1";

		int rc = 0;
		bool agent_attached = false;
#if __linux__
		// Wait for loader SHM; the preload agent itself never blocks.
		const auto shm_file = std::string("/dev/shm/") +
				      bpftime::get_global_shm_name();
		for (int i = 0, ws = 0;
		     i < 60 && waitpid(child_pid, &ws, WNOHANG) == 0; i++) {
			if (access(shm_file.c_str(), F_OK) == 0 &&
			    bpftime::shm_lifecycle_lock(
				    bpftime::get_global_shm_name(), true)
				    .owns_lock())
				break;
			usleep(50000);
		}
		// Prefer IPC refresh if an agent is already present in the
		// target process; fall back to Frida injection otherwise.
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
		auto detach_agent = [&]() {
			std::string detach_resp;
			bool detached = bpftime::try_send_agent_ipc(
						pid, "detach", &detach_resp,
						agent_detach_timeout_ms) &&
					ipc_response_is_ok(detach_resp);
			if (!detached) {
				rc = 1;
				spdlog::warn(
					"trace: agent IPC detach failed: {}",
					detach_resp);
			}
			return detached;
		};
		bool stop_requested = false;
		for (;;) {
			pid_t w = waitpid(child_pid, &status, 0);
			if (w == child_pid)
				break;
			if (w < 0 && errno == EINTR) {
				if (g_trace_interrupted.load(
					    std::memory_order_acquire)) {
					// Orderly Ctrl+C: detach the agent
					// first so the target stops using
					// loader-owned CUDA IPC buffers, then
					// stop the loader.
					if (!stop_requested) {
						stop_requested = true;
						if (agent_attached)
							detach_agent();
						(void)kill(child_pid, SIGINT);
					}
					continue;
				}
				continue;
			}
			break;
		}

		// Whether trace exited normally or via Ctrl+C, request agent
		// detach so the target stops using CUDA IPC resources.
		if (agent_attached)
			detach_agent();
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
			if (!bpftime::try_send_agent_ipc(
				    pid, "detach", &response,
				    agent_detach_timeout_ms) ||
			    !ipc_response_is_ok(response)) {
				SPDLOG_WARN(
					"Unable to detach process {} via IPC: {}",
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
