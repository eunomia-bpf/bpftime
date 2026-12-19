#include "attach_private_data.hpp"
#include "bpf_attach_ctx.hpp"
#include "bpftime_shm_internal.hpp"
#if BPFTIME_HAVE_FRIDA_ATTACH
#include "frida_attach_private_data.hpp"
#include "frida_uprobe_attach_impl.hpp"
#endif
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
#include "trap_attach_private_data.hpp"
#include "trap_uprobe_attach_impl.hpp"
#endif
#include "process_filter.hpp"

#include "spdlog/common.h"
#include "bpftime_config.hpp"
#include "bpftime_logger.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <string_view>
#include <unistd.h>
#if BPFTIME_HAVE_FRIDA_ATTACH
#include <frida-gum.h>
#else
typedef char gchar;
typedef int gboolean;
#define TRUE 1
#define FALSE 0
#endif
#include <cstdint>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#ifdef __linux__
#include <link.h>
#include <sys/socket.h>
#include <sys/un.h>
#include "bpftime_agent_ipc.hpp"
#endif
#include "bpftime_shm.hpp"
#include <spdlog/spdlog.h>
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include "nv_attach_private_data.hpp"
#include "nv_attach_impl.hpp"
#endif
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
#include "rocm_attach_impl.hpp"
#include "rocm_attach_private_data.hpp"
#include "rocm_profiler.hpp"
#endif

#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
#include "syscall_trace_attach_impl.hpp"
#include "syscall_trace_attach_private_data.hpp"
#endif

using namespace bpftime;
using namespace bpftime::attach;
using main_func_t = int (*)(int, char **, char **);

static main_func_t orig_main_func = nullptr;

enum agent_init_state {
	AGENT_UNINITIALIZED = 0,
	AGENT_INITIALIZING = 1,
	AGENT_READY = 2,
	AGENT_EXITING = 3,
};
static int initialized = AGENT_UNINITIALIZED;
static std::atomic<pid_t> agent_init_pid{ 0 };
static bool agent_session_attached = false;
__attribute__((tls_model("initial-exec"))) static thread_local int
	agent_loader_reentry_depth = 0;
struct agent_loader_scope {
	agent_loader_scope() noexcept { ++agent_loader_reentry_depth; }
	~agent_loader_scope() noexcept { --agent_loader_reentry_depth; }
};

using agent_control_fn_t = void (*)(const gchar *);

// Whether this injected process was operated through frida?
// Defaults to true. If __libc_start_main was called, it should be set to false;
// Besides, if agent was loaded by text-transformer, this variable will be set
// by text-transformer
bool injected_with_frida = true;

static std::atomic<bool> agent_ipc_started{ false };
static std::atomic<bool> agent_ipc_stop{ false };
#ifdef __linux__
static int agent_ipc_fd = -1;
#endif

static std::mutex detach_mutex;
static std::atomic<bool> global_ctx_constructed{ false };

union bpf_attach_ctx_holder {
	bpf_attach_ctx ctx;
	bpf_attach_ctx_holder()
	{
	}
	~bpf_attach_ctx_holder()
	{
	}
	void destroy()
	{
		ctx.~bpf_attach_ctx();
	}
	void init()
	{
		new (&ctx) bpf_attach_ctx;
	}
};
static bpf_attach_ctx_holder ctx_holder;

bpftime::bpf_attach_ctx *try_get_global_attach_ctx() noexcept
{
	return &ctx_holder.ctx;
}

static void apply_injected_kv_overrides(const gchar *data);
static int refresh_attach_session(const gchar *data);
static int perform_detach();

static void install_agent_bootstrap_logger() noexcept
{
	if (__atomic_load_n(&initialized, __ATOMIC_SEQ_CST) !=
	    AGENT_UNINITIALIZED)
		return;
	const char *logger_target =
		get_agent_bootstrap_config().has_log_output ?
			get_agent_bootstrap_config().log_output :
			nullptr;
	bpftime_set_logger(logger_target == nullptr ? DEFAULT_LOGGER_OUTPUT_PATH :
						     logger_target);
}

static void reset_syscall_trace_global() noexcept
{
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
	// Clear the instance first and keep the original syscall entry
	// published: the text-segment trampoline can still dispatch a
	// syscall after this, and must run the original one then
	// rather than throw or dereference the freed instance.
	bpftime::attach::global_syscall_trace_attach_impl.store(
		nullptr, std::memory_order_release);
#endif
}

extern "C" __attribute__((visibility("default"))) void
bpftime_agent_control(const gchar *data)
{
	injected_with_frida = true;
	// External control entrypoint used to avoid loading multiple agent copies
	// into the same target process (Frida typically loads via /proc/self/fd/*).
	install_agent_bootstrap_logger();
	// Temporary outer boundary until refresh_attach_session() callees stop throwing.
	try {
		(void)refresh_attach_session(data);
	} catch (...) {
	}
}

static void start_agent_ipc_server_once();

static agent_control_fn_t find_other_loaded_agent_control()
{
	if (auto sym = (agent_control_fn_t)dlsym(RTLD_NEXT, "bpftime_agent_control");
	    sym && sym != &bpftime_agent_control) {
		return sym;
	}

#ifdef __linux__
	Dl_info self_info {};
	const char *self_name = nullptr;
	if (dladdr((void *)&bpftime_agent_control, &self_info) != 0)
		self_name = self_info.dli_fname;
	struct FindCtx {
		const char *self_name;
		agent_control_fn_t found;
	} ctx{ self_name, nullptr };

	dl_iterate_phdr(
		[](struct dl_phdr_info *info, size_t, void *data) -> int {
			auto *ctx = static_cast<FindCtx *>(data);
			if (!info || !info->dlpi_name || info->dlpi_name[0] == '\0')
				return 0;
			if (ctx->self_name &&
			    strcmp(info->dlpi_name, ctx->self_name) == 0)
				return 0;
			void *h = dlopen(info->dlpi_name, RTLD_NOLOAD | RTLD_NOW);
			if (!h)
				return 0;
			auto sym = (agent_control_fn_t)dlsym(
				h, "bpftime_agent_control");
			if (sym && sym != &bpftime_agent_control) {
				ctx->found = sym;
				dlclose(h);
				return 1;
			}
			dlclose(h);
			return 0;
		},
		&ctx);

	return ctx.found;
#else
	// Darwin has no dl_iterate_phdr; the RTLD_NEXT dlsym probe above suffices.
	return nullptr;
#endif
}

#ifdef __linux__
static constexpr size_t kAgentIpcMaxRequestBytes = 16384;

static bool try_forward_to_existing_agent(const gchar *data)
{
	constexpr std::string_view prefix = "refresh ";
	const size_t data_len = data != nullptr ? std::strlen(data) : 0;
	if (data_len > kAgentIpcMaxRequestBytes - prefix.size()) {
		SPDLOG_WARN(
			"agent ipc: rejecting oversized refresh payload ({} bytes > {} byte limit)",
			prefix.size() + data_len, kAgentIpcMaxRequestBytes);
		return false;
	}
	std::array<char, kAgentIpcMaxRequestBytes> req_buf{};
	std::memcpy(req_buf.data(), prefix.data(), prefix.size());
	if (data_len > 0)
		std::memcpy(req_buf.data() + prefix.size(), data, data_len);
	return bpftime::try_send_agent_ipc(
		getpid(),
		std::string_view(req_buf.data(), prefix.size() + data_len));
}

static void *agent_ipc_worker(void *)
{
	for (;;) {
		if (agent_ipc_stop.load(std::memory_order_acquire))
			return nullptr;
		int cfd = ::accept4(agent_ipc_fd, nullptr, nullptr,
				    SOCK_CLOEXEC);
		if (cfd < 0) {
			if (errno == EINTR)
				continue;
			if (agent_ipc_stop.load(std::memory_order_acquire))
				return nullptr;
			usleep(10 * 1000);
			continue;
		}
		// Basic auth: allow same uid or root.
		struct ucred cred {};
		socklen_t clen = sizeof(cred);
		if (getsockopt(cfd, SOL_SOCKET, SO_PEERCRED, &cred, &clen) !=
			    0 ||
		    (cred.uid != 0 && (uid_t)cred.uid != geteuid())) {
			::close(cfd);
			continue;
		}
		bpftime::set_ipc_socket_timeout(cfd, 1000);
		std::array<char, kAgentIpcMaxRequestBytes + 2> req_buf{};
		size_t req_len = 0;
		while (req_len <= kAgentIpcMaxRequestBytes) {
			ssize_t n = ::recv(cfd, req_buf.data() + req_len,
					   kAgentIpcMaxRequestBytes + 1 -
						   req_len,
					   0);
			if (n > 0) {
				req_len += static_cast<size_t>(n);
				continue;
			}
			if (n < 0 && errno == EINTR)
				continue;
			break;
		}
		if (req_len > kAgentIpcMaxRequestBytes) {
			SPDLOG_WARN(
				"agent ipc: rejecting oversized request (> {} bytes)",
				kAgentIpcMaxRequestBytes);
			(void)::send(cfd, "err too_large\n", 14, MSG_NOSIGNAL);
			(void)::shutdown(cfd, SHUT_WR);
			for (int i = 0;
			     i < 16 &&
			     ::recv(cfd, req_buf.data(), req_buf.size(),
				    MSG_DONTWAIT) > 0;
			     ++i) {
			}
			::close(cfd);
			continue;
		}
		while (req_len > 0 &&
		       (req_buf[req_len - 1] == '\n' ||
			req_buf[req_len - 1] == '\r' ||
			req_buf[req_len - 1] == '\0'))
			--req_len;
		req_buf[req_len] = '\0';
		std::string_view req(req_buf.data(), req_len);
		// Parse: "refresh <k=v;...>" or "detach" or "status".
		std::array<char, 64> resp{};
		int resp_len = 0;
		auto format_rc = [&](const char *op, int rc) {
			return rc == 0 ?
				std::snprintf(resp.data(), resp.size(), "ok\n") :
				std::snprintf(resp.data(), resp.size(),
					      "err %s %d\n", op, rc);
		};
		try {
			if (req.starts_with("refresh ")) {
				resp_len = format_rc(
					"refresh",
					refresh_attach_session(
						req_buf.data() +
						std::strlen("refresh ")));
			} else if (req == "detach") {
				resp_len = format_rc("detach", perform_detach());
			} else if (req == "status") {
				uint64_t epoch = shm_holder.global_shared_memory
							 .read_epoch_seq();
				resp_len = epoch == BPFTIME_EPOCH_SEQ_MISSING ?
					std::snprintf(resp.data(), resp.size(),
						      "epoch_seq=missing\n") :
					std::snprintf(
						resp.data(), resp.size(),
						"epoch_seq=%llu\n",
						static_cast<unsigned long long>(
							epoch));
			} else {
				resp_len = std::snprintf(
					resp.data(), resp.size(), "unknown\n");
			}
		} catch (...) {
			// Temporary guard until detach/refresh callees stop throwing.
			resp_len = std::snprintf(resp.data(), resp.size(),
						 "err exception\n");
		}
		if (resp_len > 0) {
			const size_t send_len = std::min<size_t>(
				static_cast<size_t>(resp_len), resp.size() - 1);
			(void)::send(cfd, resp.data(), send_len, MSG_NOSIGNAL);
		}
		::close(cfd);
	}
}
#endif

static void start_agent_ipc_server_once()
{
#ifdef __linux__
	if (!injected_with_frida &&
	    !get_agent_bootstrap_config().enable_agent_ipc)
		return;
	if (agent_ipc_started.exchange(true, std::memory_order_acq_rel))
		return;
		sockaddr_un addr {};
		socklen_t len = 0;
		if (!bpftime::make_agent_ipc_addr(getpid(), addr, len)) {
			SPDLOG_WARN("agent ipc: unable to build socket address");
			return;
		}
		int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
		if (fd < 0) {
			SPDLOG_WARN("agent ipc: socket() failed: {}", strerror(errno));
			return;
		}
		if (::bind(fd, (sockaddr *)&addr, len) != 0) {
			SPDLOG_WARN("agent ipc: bind() failed: {}", strerror(errno));
			::close(fd);
			return;
		}
		if (::listen(fd, 8) != 0) {
			SPDLOG_WARN("agent ipc: listen() failed: {}", strerror(errno));
			::close(fd);
			return;
		}
		agent_ipc_fd = fd;
		agent_ipc_stop.store(false, std::memory_order_release);
		pthread_t tid{};
		if (pthread_create(&tid, nullptr, agent_ipc_worker, nullptr) !=
		    0) {
			agent_ipc_stop.store(true, std::memory_order_release);
			::close(fd);
			agent_ipc_fd = -1;
			return;
		}
		pthread_detach(tid);
		std::atexit([]() {
			agent_ipc_stop.store(true, std::memory_order_release);
			if (agent_ipc_fd >= 0) {
				::close(agent_ipc_fd);
				agent_ipc_fd = -1;
			}
		});
		SPDLOG_INFO("agent ipc: listening (abstract) for pid {}",
			    (int)getpid());
#else
	(void)0;
#endif
}

static int perform_detach()
{
	std::lock_guard<std::mutex> detach_guard(detach_mutex);
	agent_session_attached = false;
	agent_init_pid.store(0, std::memory_order_release);
	attach_callback_suppression_scope suppress_callbacks;
	if (!global_ctx_constructed.load(std::memory_order_acquire)) {
		__atomic_store_n(&initialized, AGENT_UNINITIALIZED,
				 __ATOMIC_SEQ_CST);
		return 0;
	}
	SPDLOG_INFO("Detaching..");

	// Detach all instantiated links so GPU code stops using loader-owned
	// resources (CUDA IPC buffers) before the loader exits.
	int detach_err = ctx_holder.ctx.destroy_all_attach_links();
	if (detach_err < 0) {
		SPDLOG_ERROR("Unable to detach cleanly: {}", detach_err);
	}
	// Allow re-instantiating handlers on the next session without requiring
	// destroying the whole attach context (which may block inside driver
	// teardown while kernels are still running).
	ctx_holder.ctx.reset_instantiated_state();
	if (detach_err >= 0) {
		shm_holder.global_shared_memory.remove_pid_from_alive_agent_set(
			getpid());
	}
	SPDLOG_DEBUG("Detaching done");
	bpftime_logger_flush();
	return detach_err < 0 ? detach_err : 0;
}

static void stop_syscall_dispatch_at_exit() noexcept
{
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
	// dispatch_process_exit() is noexcept (callbacks catch internally).
	auto *impl =
		bpftime::attach::global_syscall_trace_attach_impl.load(
			std::memory_order_acquire);
	if (impl != nullptr)
		impl->dispatch_process_exit();
#endif
	// libc and DSO teardown may issue mmap/munmap after the runtime shared
	// memory has been destroyed. Stop dispatching BPF programs before those
	// destructors run so their map helpers cannot access an unmapped manager.
	reset_syscall_trace_global();
}

static void quiesce_agent_for_process_exit() noexcept
{
	static std::atomic<bool> exit_quiesced{ false };
	if (exit_quiesced.exchange(true, std::memory_order_acq_rel))
		return;
	bpftime::attach::process_attach_callbacks_suppressed.store(
		true, std::memory_order_release);
	stop_syscall_dispatch_at_exit();
	if (global_ctx_constructed.load(std::memory_order_acquire) &&
	    bpftime_global_shm_is_initialized()) {
		shm_holder.global_shared_memory
			.remove_pid_from_alive_agent_set(getpid());
	}
	__atomic_store_n(&initialized, AGENT_EXITING, __ATOMIC_SEQ_CST);
}

syscall_hooker_func_t orig_hooker;

static void bpftime_agent_main_impl(const gchar *data,
				    gboolean *stay_resident);
extern "C" void bpftime_agent_main(const gchar *data, gboolean *stay_resident);

#ifdef __linux__
static void initialize_preloaded_agent()
{
	int stay_resident = 0;
	injected_with_frida = false;
	bpftime_agent_main_impl("", &stay_resident);
	if (std::atexit(quiesce_agent_for_process_exit) != 0)
		SPDLOG_WARN("Unable to register bpftime process-exit cleanup");
}

extern "C" int bpftime_hooked_main(int argc, char **argv, char **envp)
{
	initialize_preloaded_agent();
	int rc = orig_main_func(argc, argv, envp);
	quiesce_agent_for_process_exit();
	return rc;
}

extern "C" int __libc_start_main(int (*main)(int, char **, char **), int argc,
				 char **argv,
				 int (*init)(int, char **, char **),
				 void (*fini)(void), void (*rtld_fini)(void),
				 void *stack_end)
{
	orig_main_func = main;
	using this_func_t = decltype(&__libc_start_main);
	this_func_t orig = (this_func_t)dlsym(RTLD_NEXT, "__libc_start_main");
	// musl sets its program-name symbol only in the libc entry below; use argv[0].
	const char *argv0 = (argc > 0 && argv != nullptr) ? argv[0] : nullptr;
	if (argv0 != nullptr) {
		const char *slash = strrchr(argv0, '/');
		argv0 = slash != nullptr ? slash + 1 : argv0;
	}
	if (agent::should_skip_agent_process(argv0))
		return orig(main, argc, argv, init, fini, rtld_fini, stack_end);
	return orig(bpftime_hooked_main, argc, argv, init, fini, rtld_fini,
		    stack_end);
}
#endif
// Simple "k=v" pairs separated by ';', space or tab. Each pair is split at
// the first '=' and passed to the callback in original order; a callback
// returning false stops the iteration.
template <typename Fn>
static void for_each_kv(const gchar *data, Fn &&fn)
{
	if (data == nullptr || data[0] == '\0')
		return;
	std::string_view sv(data);
	for (size_t pos = 0; pos < sv.size();) {
		while (pos < sv.size() &&
		       (sv[pos] == ' ' || sv[pos] == '\t' || sv[pos] == ';'))
			pos++;
		if (pos >= sv.size())
			break;
		size_t end = pos;
		while (end < sv.size() && sv[end] != ';' && sv[end] != ' ' &&
		       sv[end] != '\t')
			end++;
		auto item = sv.substr(pos, end - pos);
		pos = end;
		auto eq = item.find('=');
		if (eq == std::string_view::npos)
			continue;
		if (!fn(item.substr(0, eq), item.substr(eq + 1)))
			return;
	}
}

static bool parse_force_reinit(const gchar *data)
{
	bool result = false;
	for_each_kv(data, [&](std::string_view key,
			      std::string_view val) -> bool {
		if (key != "force_reinit")
			return true;
		result = val == "1" || val == "true" || val == "yes";
		return false;
	});
	return result;
}

static int refresh_attach_session(const gchar *data)
{
	if (__atomic_load_n(&initialized, __ATOMIC_SEQ_CST) != AGENT_READY) {
		SPDLOG_WARN("agent_control: agent not initialized");
		return -EINVAL;
	}
	if (!global_ctx_constructed.load(std::memory_order_acquire)) {
		SPDLOG_WARN("agent_control: global ctx not constructed");
		return -EINVAL;
	}

	std::lock_guard<std::mutex> guard(detach_mutex);
	shm_lifecycle_lock shm_lock(get_global_shm_name(), true);
	if (!shm_lock.owns_lock()) {
		SPDLOG_WARN("agent_control: SHM lifecycle lock busy");
		return -EAGAIN;
	}
	agent_loader_scope loader_scope;
	agent_session_attached = false;
	agent_init_pid.store(0, std::memory_order_release);
	attach_callback_suppression_scope suppress_callbacks;
	apply_injected_kv_overrides(data);
	(void)ctx_holder.ctx.destroy_all_attach_links();
	ctx_holder.ctx.reset_instantiated_state();

	bpftime_set_probe_read_window_config(bpftime_get_runtime_config());
	int failed_handlers = 0;
	int res = ctx_holder.ctx.init_attach_ctx_from_handlers(
		bpftime_get_runtime_config(), &failed_handlers);
	if (res != 0) {
		SPDLOG_ERROR(
			"agent_control: init_attach_ctx_from_handlers failed: {}",
			res);
		return res < 0 ? res : -EINVAL;
	}
	if (!shm_holder.global_shared_memory.add_pid_into_alive_agent_set(
		    getpid())) {
		SPDLOG_ERROR("agent_control: unable to record alive agent pid");
		(void)ctx_holder.ctx.destroy_all_attach_links();
		ctx_holder.ctx.reset_instantiated_state();
		return -EAGAIN;
	}

	agent_session_attached = true;
	agent_init_pid.store(getpid(), std::memory_order_release);

	if (failed_handlers > 0) {
		SPDLOG_WARN(
			"Attach finished with {} handler(s) not instantiated",
			failed_handlers);
	} else {
		SPDLOG_INFO("Attach successfully");
	}
	start_agent_ipc_server_once();
	return 0;
}

static void apply_injected_kv_overrides(const gchar *data)
{
	for_each_kv(data, [](std::string_view key,
			     std::string_view val) -> bool {
		const char *env_name = nullptr;
		if (key == "cuda_late_ptx_dir")
			env_name = "BPFTIME_CUDA_LATE_PTX_DIR";
		else if (key == "cuda_disable_cuobjdump")
			env_name = "BPFTIME_CUDA_DISABLE_CUOBJDUMP";
		if (env_name == nullptr)
			return true;
		constexpr size_t kMaxOverrideValueBytes = 4096;
		if (val.size() >= kMaxOverrideValueBytes) {
			SPDLOG_WARN(
				"bpftime-agent: ignoring oversized override for {} ({} bytes >= {})",
				env_name, val.size(), kMaxOverrideValueBytes);
			return true;
		}
		std::array<char, kMaxOverrideValueBytes> buf{};
		std::memcpy(buf.data(), val.data(), val.size());
		setenv(env_name, buf.data(), 1);
		SPDLOG_INFO("bpftime-agent: {}={}", env_name, buf.data());
		return true;
	});
}

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
namespace bpftime::vm::compat
{
namespace llvm
{
void register_llvm_vm_factory();
} // namespace llvm
} // namespace bpftime::vm::compat
void **(*original___cudaRegisterFatBinary)(void *) = nullptr;

extern "C" void **__cudaRegisterFatBinary(void *fatbin)
{
	auto orig = try_get_original_func("__cudaRegisterFatBinary",
					  original___cudaRegisterFatBinary);
	if (orig == nullptr)
		return nullptr;
	// We have to register llvmbpf manually, since this function
	// (__cudaRegisterFatBinary) might be called before llvm is registered
	bpftime::vm::compat::llvm::register_llvm_vm_factory();
	return orig(fatbin);
}
#endif
template <typename PrivData>
static attach_private_data *
make_attach_private_data(const std::string_view &sv, int &err)
{
	auto *priv_data = new (std::nothrow) PrivData();
	if (priv_data == nullptr) {
		err = -ENOMEM;
		return nullptr;
	}
	if (int e = priv_data->initialize_from_string(sv); e < 0) {
		err = e;
		delete priv_data;
		return nullptr;
	}
	return priv_data;
}

#ifdef __APPLE__
static bool darwin_shm_ready() noexcept;
#endif

static void bpftime_agent_main_impl(const gchar *data,
				    gboolean *stay_resident)
{
	const pid_t current_init_pid =
		agent_init_pid.load(std::memory_order_acquire);
	if (current_init_pid != 0 && getpid() != current_init_pid) {
		*stay_resident = FALSE;
		return;
	}
	if (agent::should_skip_agent_process()) {
		*stay_resident = FALSE;
		return;
	}
	agent_init_pid.store(getpid(), std::memory_order_release);
	agent_loader_scope loader_scope;
	install_agent_bootstrap_logger();
	bool force_reinit = false;
	bool recorded_alive_pid = false;
	bool ctx_constructed = false;
	bool claimed_initialization = false;
	auto init_fail = [&]() noexcept {
		if (!claimed_initialization)
			return;
		reset_syscall_trace_global();
		if (ctx_constructed) {
			// ~bpf_attach_ctx() is noexcept (watcher handled internally).
			ctx_holder.destroy();
			ctx_constructed = false;
		}
		global_ctx_constructed.store(false, std::memory_order_release);
		agent_init_pid.store(0, std::memory_order_release);
		if (recorded_alive_pid) {
			shm_holder.global_shared_memory
				.remove_pid_from_alive_agent_set(getpid());
			recorded_alive_pid = false;
		}
		__atomic_store_n(&initialized, AGENT_UNINITIALIZED,
				 __ATOMIC_SEQ_CST);
	};
	// Temporary outer boundary until SHM open and attach backends stop throwing.
	try {
#ifdef __linux__
		// If an agent IPC server is already present in this process,
		// refresh it instead of initializing a new copy.
		if (try_forward_to_existing_agent(data)) {
			*stay_resident = FALSE;
			return;
		}
#endif
		// If another copy of the agent is already present in this
		// process (Frida commonly loads via anonymous fd paths), delegate
		// to it instead of initializing a new copy.
		if (auto existing = find_other_loaded_agent_control();
		    existing) {
			existing(data);
			*stay_resident = FALSE;
			return;
		}

		force_reinit = parse_force_reinit(data);
		{
			int expected = AGENT_UNINITIALIZED;
			if (!__atomic_compare_exchange_n(
				    &initialized, &expected, AGENT_INITIALIZING,
				    false, __ATOMIC_SEQ_CST,
				    __ATOMIC_SEQ_CST)) {
				if (expected != AGENT_READY) {
					*stay_resident = FALSE;
					return;
				}
				if (!force_reinit) {
					SPDLOG_INFO(
						"Agent already initialized, skipping re-initializing..");
					start_agent_ipc_server_once();
					return;
				}
				SPDLOG_INFO(
					"Agent already initialized; force_reinit=1, refreshing attach session..");
				(void)refresh_attach_session(data);
				*stay_resident = TRUE;
				return;
			}
			claimed_initialization = true;
		}

		SPDLOG_DEBUG("Entered bpftime_agent_main");

		// Never block in preload init: fail open on unavailable SHM.
		std::optional<shm_lifecycle_lock> shm_lock(
			std::in_place, get_global_shm_name(), true);
		if (!shm_lock->owns_lock())
			return init_fail();
		// Report a missing session instead of failing silently in the
		// open_only constructor.
#ifdef __APPLE__
		// Boost.Interprocess keeps the Darwin session under
		// /tmp/boost_interprocess, not in POSIX shared memory.
		if (!darwin_shm_ready()) {
			SPDLOG_ERROR("Unable to initialize shared memory {}",
				     get_global_shm_name());
			return init_fail();
		}
#else
		if (int probe_fd = shm_open(get_global_shm_name(), O_RDONLY, 0);
		    probe_fd >= 0) {
			close(probe_fd);
		} else {
			SPDLOG_ERROR("Unable to initialize shared memory {}: errno {}",
				     get_global_shm_name(), errno);
			return init_fail();
		}
#endif
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		auto &runtime_config = bpftime_get_runtime_config();
		bpftime_set_probe_read_window_config(runtime_config);
		const char *shm_logger =
			runtime_config.get_logger_output_path();
		const char *env_logger =
			get_agent_bootstrap_config().has_log_output ?
				get_agent_bootstrap_config().log_output :
				nullptr;
		if (strcmp(shm_logger, "console") != 0 || injected_with_frida ||
		    (env_logger != nullptr &&
		     strcmp(env_logger, "console") == 0)) {
			bpftime_set_logger(shm_logger);
		}
		apply_injected_kv_overrides(data);
		ctx_holder.init();
		ctx_constructed = true;
		global_ctx_constructed.store(true, std::memory_order_release);
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
		// Register syscall trace impl
		auto syscall_trace_impl =
			std::make_unique<syscall_trace_attach_impl>();
		syscall_trace_impl->set_original_syscall_function(orig_hooker);
		auto *syscall_trace_impl_ptr = syscall_trace_impl.get();
		static constexpr int syscall_attach_types[] = {
			ATTACH_SYSCALL_TRACE, ATTACH_SYSCALL_KPROBE,
			ATTACH_SYSCALL_KRETPROBE
		};
		ctx_holder.ctx.register_attach_impl(
			syscall_attach_types,
			std::size(syscall_attach_types),
			std::move(syscall_trace_impl),
			make_attach_private_data<
				syscall_trace_attach_private_data>);
#endif
		// Register uprobe attach impl
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
		SPDLOG_INFO("Using the trap (breakpoint) uprobe backend");
		static constexpr int trap_attach_types[] = {
			trap::ATTACH_UPROBE, trap::ATTACH_URETPROBE,
			trap::ATTACH_UPROBE_OVERRIDE, trap::ATTACH_UREPLACE
		};
		ctx_holder.ctx.register_attach_impl(
			trap_attach_types, std::size(trap_attach_types),
			std::make_unique<trap::trap_attach_impl>(),
			make_attach_private_data<
				trap::trap_attach_private_data>);

#elif BPFTIME_HAVE_FRIDA_ATTACH
		static constexpr int frida_attach_types[] = {
			ATTACH_UPROBE, ATTACH_URETPROBE,
			ATTACH_UPROBE_OVERRIDE, ATTACH_UREPLACE
		};
		ctx_holder.ctx.register_attach_impl(
			frida_attach_types, std::size(frida_attach_types),
			std::make_unique<attach::frida_attach_impl>(
				runtime_config.enable_frida_fuzzy_backtracer),
			make_attach_private_data<frida_attach_private_data>);
#else
		SPDLOG_WARN("No uprobe attach backend available");
#endif

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		// Register cuda attach impl
		static constexpr int cuda_attach_types[] = {
			ATTACH_CUDA_PROBE, ATTACH_CUDA_RETPROBE
		};
		ctx_holder.ctx.register_attach_impl(
			cuda_attach_types, std::size(cuda_attach_types),
			std::make_unique<attach::nv_attach_impl>(),
			make_attach_private_data<nv_attach_private_data>);
#endif
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
		static constexpr int rocm_attach_types[] = {
			ATTACH_ROCM_PROBE_AND_RETPROBE
		};
		ctx_holder.ctx.register_attach_impl(
			rocm_attach_types, std::size(rocm_attach_types),
			std::make_unique<attach::rocm_attach_impl>(),
			make_attach_private_data<rocm_attach_private_data>);
#endif
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
		syscall_trace_impl_ptr->set_to_global();
#endif
		SPDLOG_INFO("Initializing agent..");

		int failed_handlers = 0;
		{
			attach_callback_suppression_scope suppress_callbacks;
			int res = ctx_holder.ctx.init_attach_ctx_from_handlers(
				runtime_config, &failed_handlers);
			if (res != 0) {
				SPDLOG_INFO(
					"Failed to initialize attach context, exiting..");
				init_fail();
				return;
			}
		}
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
		syscall_trace_impl_ptr->dispatch_process_exec();
#endif

		if (!shm_holder.global_shared_memory
			     .add_pid_into_alive_agent_set(getpid())) {
			SPDLOG_ERROR("Unable to record alive agent pid");
			init_fail();
			return;
		}
		recorded_alive_pid = true;
		shm_lock.reset();
		start_agent_ipc_server_once();
		std::atexit(quiesce_agent_for_process_exit);
		/* We don't want our library to be unloaded after we return. */
		*stay_resident = TRUE;
		setenv("BPFTIME_USED", "1", 0);
		{
			std::lock_guard<std::mutex> guard(detach_mutex);
			agent_session_attached = true;
			agent_init_pid.store(getpid(),
					     std::memory_order_release);
		}
		__atomic_store_n(&initialized, AGENT_READY, __ATOMIC_SEQ_CST);
		SPDLOG_DEBUG("Set environment variable BPFTIME_USED");
		if (failed_handlers > 0) {
			SPDLOG_WARN(
				"Attach finished with {} handler(s) not instantiated",
				failed_handlers);
		} else {
			SPDLOG_INFO("Attach successfully");
		}
	} catch (...) {
		init_fail();
	}
}

extern "C" void bpftime_agent_main(const gchar *data, gboolean *stay_resident)
{
	injected_with_frida = true;
	bpftime_agent_main_impl(data, stay_resident);
}

#ifdef BPFTIME_ENABLE_ROCM_ATTACH
static bool initialize_rocm_agent() noexcept
{
	injected_with_frida = false;
	// This path shares normal agent initialization, but must not initialize
	// HIP/HSA or replace host signal handlers during SDK registration.
	if (__atomic_load_n(&initialized, __ATOMIC_SEQ_CST) == AGENT_UNINITIALIZED) {
		gboolean resident = FALSE;
		bpftime_agent_main_impl("", &resident);
	}
	return __atomic_load_n(&initialized, __ATOMIC_SEQ_CST) == AGENT_READY;
}

static void finalize_rocm_agent() noexcept
{
	// perform_detach() still allocates while collecting links; this finalizer
	// is noexcept, so swallow the failure instead of terminating the host.
	try {
		(void)perform_detach();
	} catch (...) {
	}
}

extern "C" __attribute__((visibility("default")))
rocprofiler_tool_configure_result_t *
rocprofiler_configure(uint32_t version, const char *, uint32_t,
		      rocprofiler_client_id_t *client)
{
	// Exporting the entry point must not turn ordinary LD_PRELOAD starts
	// into profiler sessions. The CLI sets this only for start --rocm.
	const char *enabled = getenv("BPFTIME_ROCM_ATTACH");
	if (!enabled || strcmp(enabled, "1") != 0)
		return nullptr;
	install_agent_bootstrap_logger();
	return configure_rocm_profiler(version, client, initialize_rocm_agent,
				       finalize_rocm_agent);
}
#endif

#ifdef __APPLE__
// Darwin has no __libc_start_main; dyld runs this constructor. It stays inert
// without a SHM session: one stack-only, access() of the
// Boost.Interprocess path, no heap, thread or lock.
static bool darwin_shm_ready() noexcept
{
	char path[320];
	const char *name = get_global_shm_name();
	bool ready = false;
	if (name != nullptr && name[0] != '\0') {
		int n = snprintf(path, sizeof(path),
				 "/tmp/boost_interprocess/%s", name);
		ready = n > 0 && static_cast<size_t>(n) < sizeof(path) &&
			access(path, F_OK) == 0;
	}
	return ready;
}

__attribute__((constructor)) static void
bpftime_darwin_agent_entry() noexcept
{
	if (agent::should_skip_agent_process() || !darwin_shm_ready())
		return;
	int stay_resident = 0;
	injected_with_frida = false;
	// On success bpftime_agent_main_impl() registers the single
	// quiesce_agent_for_process_exit() atexit callback.
	bpftime_agent_main_impl("", &stay_resident);
}
#endif

#ifdef __linux__
namespace
{
using dlopen_fn_t = void *(*)(const char *, int);

// glibc resolves a bare name via the caller's RUNPATH/RPATH ($ORIGIN expanded).
// From this wrapper glibc sees the agent instead, so search the caller's dirs
// first with stack buffers; leave ld.so.cache and system directories to glibc.
void *dlopen_as_caller(dlopen_fn_t real_dlopen, const char *filename,
		       int flags, const void *caller) noexcept
{
	if (!filename || strchr(filename, '/') || (flags & RTLD_NOLOAD))
		return real_dlopen(filename, flags);
	Dl_info info;
	struct link_map *map = nullptr;
	Dl_serinfo size;
	constexpr size_t kSerinfoCap = 4096;
	if (dladdr1(caller, &info, reinterpret_cast<void **>(&map),
		    RTLD_DL_LINKMAP) == 0 ||
	    !map || dlinfo(map, RTLD_DI_SERINFOSIZE, &size) != 0 ||
	    size.dls_size < sizeof(Dl_serinfo) || size.dls_size > kSerinfoCap)
		return real_dlopen(filename, flags);
	if (void *handle = real_dlopen(filename, flags | RTLD_NOLOAD))
		return handle;
	(void)dlerror();
	alignas(Dl_serinfo) std::array<char, kSerinfoCap> storage{};
	auto *paths = reinterpret_cast<Dl_serinfo *>(storage.data());
	if (dlinfo(map, RTLD_DI_SERINFOSIZE, paths) != 0 ||
	    paths->dls_size > storage.size() ||
	    dlinfo(map, RTLD_DI_SERINFO, paths) != 0)
		return real_dlopen(filename, flags);
	std::array<char, PATH_MAX> path_buf{};
	for (unsigned i = 0; i < paths->dls_cnt; i++) {
		const auto &entry = paths->dls_serpath[i];
		if ((entry.dls_flags & LA_SER_DEFAULT) || !entry.dls_name)
			continue;
		const int n = std::snprintf(path_buf.data(), path_buf.size(),
					    "%s/%s", entry.dls_name, filename);
		if (n > 0 && static_cast<size_t>(n) < path_buf.size() &&
		    access(path_buf.data(), F_OK) == 0)
			return real_dlopen(path_buf.data(), flags);
	}
	return real_dlopen(filename, flags);
}
} // namespace

extern "C" __attribute__((visibility("default"))) void *
dlopen(const char *filename, int flags)
{
	const void *caller = __builtin_return_address(0);
	static std::atomic<dlopen_fn_t> real_dlopen_cache{ nullptr };
	dlopen_fn_t real_dlopen =
		real_dlopen_cache.load(std::memory_order_acquire);
	if (!real_dlopen) {
		real_dlopen = reinterpret_cast<dlopen_fn_t>(
			dlsym(RTLD_NEXT, "dlopen"));
		if (!real_dlopen)
			return nullptr;
		real_dlopen_cache.store(real_dlopen, std::memory_order_release);
	}
	const pid_t init_pid = agent_init_pid.load(std::memory_order_acquire);
	if (init_pid == 0 || getpid() != init_pid)
		return dlopen_as_caller(real_dlopen, filename, flags, caller);
	const int depth_before = agent_loader_reentry_depth;
	agent_loader_scope loader_scope;
	void *handle = dlopen_as_caller(real_dlopen, filename, flags, caller);
	if (handle && filename && !(flags & RTLD_NOLOAD) && depth_before == 0 &&
	    getpid() == init_pid &&
	    __atomic_load_n(&initialized, __ATOMIC_ACQUIRE) == AGENT_READY &&
	    global_ctx_constructed.load(std::memory_order_acquire)) {
		try {
			std::unique_lock<std::mutex> lock(detach_mutex,
							  std::try_to_lock);
			if (lock.owns_lock() && agent_session_attached) {
				attach_callback_suppression_scope suppress;
				(void)ctx_holder.ctx
					.attach_uninstantiated_handlers(
						bpftime_get_runtime_config());
			}
		} catch (...) {
		}
	}
	return handle;
}
#endif

// using definition for libbpf for syscall issues
// maybe should separate libbpf and kernel features separately
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
extern "C" int64_t syscall_callback(int64_t sys_nr, int64_t arg1, int64_t arg2,
				    int64_t arg3, int64_t arg4, int64_t arg5,
				    int64_t arg6, int64_t user_ip,
				    int64_t user_sp, int64_t user_bp)
{
	// dispatch_syscall() is noexcept (per-callback internal catch, atomics only).
	auto *impl =
		bpftime::attach::global_syscall_trace_attach_impl.load(
			std::memory_order_acquire);
	if (impl != nullptr) {
		return impl->dispatch_syscall(
			sys_nr, arg1, arg2, arg3, arg4, arg5, arg6,
			user_ip, user_sp, user_bp);
	}
	if (orig_hooker != nullptr)
		return orig_hooker(sys_nr, arg1, arg2, arg3, arg4, arg5, arg6,
				   user_ip, user_sp, user_bp);
	return -ENOSYS;
}

extern "C" void
_bpftime__setup_syscall_trace_callback(syscall_hooker_func_t *hooker)
{
	if (hooker == nullptr)
		return;
	// Text-transformer entrypoint: a rejected process keeps its original
	// hook and must not log either, since the bootstrap logger never ran.
	if (agent::should_skip_agent_process())
		return;
	orig_hooker = *hooker;
	*hooker = &syscall_callback;
	gboolean val = FALSE;
	// bpftime_agent_main_impl() fails open internally and never throws.
	bpftime_agent_main_impl("", &val);
	SPDLOG_INFO("Agent syscall trace setup exiting..");
}
#endif
