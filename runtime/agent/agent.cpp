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
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <random>
#include <string_view>
#include <thread>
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
#ifdef __linux__
#include <link.h>
#endif
#if defined(__linux__) || defined(__APPLE__)
#include <sys/socket.h>
#include <sys/un.h>
#include "bpftime_agent_ipc.hpp"
#endif
#ifdef __APPLE__
#include <sys/ucred.h>
#include "darwin_agent.hpp"
#endif
#include "bpftime_shm.hpp"
#include <spdlog/spdlog.h>
#include <spdlog/cfg/env.h>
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

static std::once_flag agent_ipc_once;
static std::atomic<bool> agent_ipc_stop{ false };
// The IPC worker is a detached thread with no joinable std::thread object: a
// static std::thread destructor would race live threads at exit() (DECISIONS
// #977, no static thread/heap-owning destructors). The listening fd is closed
// from an atexit handler, which unblocks accept() and lets the thread exit.
static std::atomic<int> agent_ipc_fd{ -1 };
#if defined(__APPLE__) || defined(__linux__)
// Fixed .bss copy of the control-socket pathname so process-exit cleanup does
// no heap allocation: a std::string in an atexit callback could throw
// bad_alloc after the workload completed and abort the host. Empty until a
// socket is successfully bound. The owner pid prevents a forked child from
// unlinking the parent's still-live socket at its own exit.
#ifdef __APPLE__
static char agent_ipc_path_storage[104] = {};
#endif
static pid_t agent_ipc_owner_pid = 0;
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

bpf_attach_ctx &get_global_attach_ctx()
{
	return ctx_holder.ctx;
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
	try {
		// Clear the instance first and keep the original syscall entry
		// published: the text-segment trampoline can still dispatch a
		// syscall after this, and must run the original one then
		// rather than throw or dereference the freed instance.
		bpftime::attach::global_syscall_trace_attach_impl.store(
			nullptr, std::memory_order_release);
	} catch (...) {
	}
#endif
}

extern "C" __attribute__((visibility("default"))) void
bpftime_agent_control(const gchar *data)
{
	injected_with_frida = true;
	// External control entrypoint used to avoid loading multiple agent copies
	// into the same target process (Frida typically loads via /proc/self/fd/*).
	install_agent_bootstrap_logger();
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

	Dl_info self_info {};
	const char *self_name = nullptr;
	if (dladdr((void *)&bpftime_agent_control, &self_info) != 0) {
		self_name = self_info.dli_fname;
	}
#ifdef __linux__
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
	// Darwin's two-level namespace plus the RTLD_NEXT probe above is
	// sufficient; dl_iterate_phdr is not available on macOS.
	(void)self_name;
	return nullptr;
#endif
}

#ifdef __linux__
static bool try_forward_to_existing_agent(const gchar *data)
{
	std::string req("refresh ");
	if (data != nullptr)
		req += data;
	return bpftime::try_send_agent_ipc(getpid(), req);
}
#endif

static void start_agent_ipc_server_once()
{
#if defined(BPFTIME_ENABLE_AGENT_IPC_SERVER) && \
	(defined(__linux__) || defined(__APPLE__))
#ifdef __linux__
	// Linux keeps the runtime opt-in (BPFTIME_ENABLE_AGENT_IPC) for the bare
	// LD_PRELOAD path; a Frida-injected session always starts the server.
	if (!injected_with_frida &&
	    !get_agent_bootstrap_config().enable_agent_ipc)
		return;
#else
	// Darwin has no Frida-injected control path, so its DYLD_INSERT_LIBRARIES
	// preload constructor must opt in explicitly through the same
	// BPFTIME_ENABLE_AGENT_IPC runtime flag; the compile-time
	// BPFTIME_ENABLE_AGENT_IPC_SERVER switch alone no longer starts a
	// listener.
	if (!get_agent_bootstrap_config().enable_agent_ipc)
		return;
#endif
	std::call_once(agent_ipc_once, []() {
		sockaddr_un addr {};
		socklen_t len = 0;
		if (!bpftime::make_agent_ipc_addr(getpid(), addr, len)) {
			SPDLOG_WARN("agent ipc: unable to build socket address");
			return;
		}
#ifdef __APPLE__
		std::string sock_path =
			bpftime::agent_ipc_socket_path(getpid());
		(void)::unlink(sock_path.c_str());
		int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
#else
		int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
#endif
		if (fd < 0) {
			SPDLOG_WARN("agent ipc: socket() failed: {}",
				    strerror(errno));
			return;
		}
#ifdef __APPLE__
		// Darwin lacks MSG_NOSIGNAL; suppress SIGPIPE at the socket.
		int no_sigpipe = 1;
		(void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe,
				 sizeof(no_sigpipe));
		(void)fcntl(fd, F_SETFD, FD_CLOEXEC);
#endif
		if (::bind(fd, (sockaddr *)&addr, len) != 0) {
			SPDLOG_WARN("agent ipc: bind() failed: {}",
				    strerror(errno));
			::close(fd);
			return;
		}
		if (::listen(fd, 8) != 0) {
			SPDLOG_WARN("agent ipc: listen() failed: {}",
				    strerror(errno));
			::close(fd);
#ifdef __APPLE__
			::unlink(sock_path.c_str());
#endif
			return;
		}
#ifdef __APPLE__
		// Retain the pathname in fixed storage for allocation-free teardown.
		if (sock_path.size() + 1 <= sizeof(agent_ipc_path_storage))
			std::memcpy(agent_ipc_path_storage, sock_path.c_str(),
				    sock_path.size() + 1);
#endif
	// Publish the listening fd before the worker starts so its accept()
	// uses a valid descriptor and the atexit handler can close it.
	agent_ipc_owner_pid = getpid();
	agent_ipc_fd.store(fd, std::memory_order_release);
	agent_ipc_stop.store(false, std::memory_order_release);
		try {
			std::thread([]() {
#ifdef __APPLE__
			constexpr int send_flags = 0;
#else
			constexpr int send_flags = MSG_NOSIGNAL;
#endif
			for (;;) {
				if (agent_ipc_stop.load(
					    std::memory_order_acquire))
					return;
				const int listen_fd =
					agent_ipc_fd.load(
						std::memory_order_acquire);
#ifdef __APPLE__
				int cfd = ::accept(listen_fd, nullptr, nullptr);
				if (cfd >= 0) {
					int no_sigpipe = 1;
					(void)setsockopt(cfd, SOL_SOCKET,
							 SO_NOSIGPIPE,
							 &no_sigpipe,
							 sizeof(no_sigpipe));
					(void)fcntl(cfd, F_SETFD,
						    FD_CLOEXEC);
				}
#else
				int cfd = ::accept4(listen_fd, nullptr, nullptr,
						    SOCK_CLOEXEC);
#endif
				if (cfd < 0) {
					if (errno == EINTR)
						continue;
#ifdef __APPLE__
					// The listening fd was closed at exit.
					return;
#else
					usleep(10 * 1000);
					continue;
#endif
				}
				// Basic auth: allow same uid or root.
#ifdef __APPLE__
				struct xucred cred {};
				socklen_t clen = sizeof(cred);
				if (getsockopt(cfd, 0, LOCAL_PEERCRED,
					       &cred, &clen) != 0 ||
				    (cred.cr_uid != 0 &&
				     cred.cr_uid != geteuid())) {
					::close(cfd);
					continue;
				}
#else
				struct ucred cred {};
				socklen_t clen = sizeof(cred);
				if (getsockopt(cfd, SOL_SOCKET, SO_PEERCRED,
					       &cred, &clen) != 0) {
					::close(cfd);
					continue;
				}
				if (cred.uid != 0 &&
				    (uid_t)cred.uid != geteuid()) {
					::close(cfd);
					continue;
				}
#endif
				try {
					bpftime::set_ipc_socket_timeout(cfd,
									1000);
					std::string req;
					char buf[4096];
					// Clients half-close (shutdown SHUT_WR)
					// after the request, so recv returns 0
					// once the full token has arrived.
					for (;;) {
						ssize_t n = ::recv(
							cfd, buf, sizeof(buf),
							0);
						if (n <= 0)
							break;
						req.append(buf, buf + n);
						if (req.size() > (1 << 20))
							break;
					}
					// Parse: "refresh <k=v;...>", "detach"
					// or "status".
					auto trim = [](std::string &s) {
						while (!s.empty() &&
						       (s.back() == '\n' ||
							s.back() == '\r' ||
							s.back() == '\0'))
							s.pop_back();
					};
					trim(req);
					if (req.rfind("refresh ", 0) == 0) {
						std::string arg = req.substr(
							strlen("refresh "));
						int rc = refresh_attach_session(
							arg.c_str());
						if (rc == 0) {
							(void)::send(cfd, "ok\n",
								     3,
								     send_flags);
						} else {
							std::string out =
								"err refresh " +
								std::to_string(rc) +
								"\n";
							(void)::send(
								cfd, out.data(),
								out.size(),
								send_flags);
						}
					} else if (req == "detach") {
						int rc = perform_detach();
						if (rc == 0) {
							(void)::send(cfd, "ok\n",
								     3,
								     send_flags);
						} else {
							std::string out =
								"err detach " +
								std::to_string(rc) +
								"\n";
							(void)::send(
								cfd, out.data(),
								out.size(),
								send_flags);
						}
					} else if (req == "status") {
						uint64_t epoch =
							shm_holder
								.global_shared_memory
								.read_stable_epoch_seq();
						std::string out;
						if (epoch ==
						    BPFTIME_EPOCH_SEQ_MISSING) {
							out = "epoch_seq=missing\n";
						} else if (
							epoch ==
							BPFTIME_EPOCH_SEQ_UNSTABLE) {
							out = "epoch_seq=unstable\n";
						} else {
							out = "epoch_seq=" +
							      std::to_string(
								      epoch) +
							      "\n";
						}
						(void)::send(cfd, out.data(),
							     out.size(),
							     send_flags);
					} else {
						(void)::send(cfd, "unknown\n", 8,
							     send_flags);
					}
				} catch (...) {
					// Never let an attach/IPC exception
					// escape a worker thread in an injected
					// library and terminate the host.
					(void)::send(cfd, "err exception\n", 14,
						     send_flags);
				}
				::close(cfd);
			}
			}).detach();
		} catch (...) {
			agent_ipc_stop.store(true, std::memory_order_release);
			::close(fd);
			agent_ipc_fd.store(-1, std::memory_order_release);
#ifdef __APPLE__
			::unlink(sock_path.c_str());
#endif
			return;
		}
		std::atexit([]() noexcept {
			agent_ipc_stop.store(true,
					 std::memory_order_release);
			int lfd = agent_ipc_fd.exchange(
				-1, std::memory_order_acq_rel);
			if (lfd >= 0)
				::close(lfd);
#ifdef __APPLE__
			// Fixed-storage pathname: no allocation at exit. Only the
			// process that bound the socket may unlink it, so a forked
			// child never removes the parent's live control endpoint.
			if (agent_ipc_path_storage[0] != '\0' &&
			    agent_ipc_owner_pid == getpid())
				::unlink(agent_ipc_path_storage);
#endif
		});
		try {
			SPDLOG_INFO("agent ipc: listening for pid {}",
				    (int)getpid());
		} catch (...) {
		}
	});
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
	try {
		auto *impl =
			bpftime::attach::global_syscall_trace_attach_impl.load(
				std::memory_order_acquire);
		if (impl != nullptr)
			impl->dispatch_process_exit();
	} catch (...) {
	}
#endif
	// libc and DSO teardown may issue mmap/munmap after the runtime shared
	// memory has been destroyed. Stop dispatching BPF programs before those
	// destructors run so their map helpers cannot access an unmapped manager.
	reset_syscall_trace_global();
}

static void quiesce_agent_for_process_exit() noexcept
{
	const int saved_errno = errno;
	static std::atomic<bool> exit_quiesced{ false };
	if (exit_quiesced.exchange(true, std::memory_order_acq_rel)) {
		errno = saved_errno;
		return;
	}
	bpftime::attach::process_attach_callbacks_suppressed.store(
		true, std::memory_order_release);
	stop_syscall_dispatch_at_exit();
	if (global_ctx_constructed.load(std::memory_order_acquire) &&
	    bpftime_global_shm_is_initialized()) {
		try {
			shm_holder.global_shared_memory
				.remove_pid_from_alive_agent_set(getpid());
		} catch (...) {
		}
	}
	__atomic_store_n(&initialized, AGENT_EXITING, __ATOMIC_SEQ_CST);
	errno = saved_errno;
}

syscall_hooker_func_t orig_hooker;

static void bpftime_agent_main_impl(const gchar *data,
				    gboolean *stay_resident);
extern "C" void bpftime_agent_main(const gchar *data, gboolean *stay_resident);

#ifdef __linux__
// glibc/musl preload interposition. Darwin has no __libc_start_main to hook;
// its entry point is the dyld constructor bpftime_darwin_agent_entry() below.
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
		if (key == "cuda_late_ptx_dir") {
			std::string v(val);
			setenv("BPFTIME_CUDA_LATE_PTX_DIR", v.c_str(), 1);
			SPDLOG_INFO("bpftime-agent: BPFTIME_CUDA_LATE_PTX_DIR={}",
				    v);
		} else if (key == "cuda_disable_cuobjdump") {
			std::string v(val);
			setenv("BPFTIME_CUDA_DISABLE_CUOBJDUMP", v.c_str(), 1);
			SPDLOG_INFO(
				"bpftime-agent: BPFTIME_CUDA_DISABLE_CUOBJDUMP={}",
				v);
		}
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
	try {
		auto orig = try_get_original_func("__cudaRegisterFatBinary",
						 original___cudaRegisterFatBinary);
		if (orig == nullptr)
			return nullptr;
		// We have to register llvmbpf manually, since this function
		// (__cudaRegisterFatBinary) might be called before llvm is registered
		bpftime::vm::compat::llvm::register_llvm_vm_factory();
		return orig(fatbin);
	} catch (...) {
		if (original___cudaRegisterFatBinary != nullptr)
			return original___cudaRegisterFatBinary(fatbin);
	}
	return nullptr;
}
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
		try {
			reset_syscall_trace_global();
		} catch (...) {
		}
		if (ctx_constructed) {
			try {
				ctx_holder.destroy();
			} catch (...) {
			}
			ctx_constructed = false;
		}
		global_ctx_constructed.store(false, std::memory_order_release);
		agent_init_pid.store(0, std::memory_order_release);
		if (recorded_alive_pid) {
			try {
				shm_holder.global_shared_memory
					.remove_pid_from_alive_agent_set(
						getpid());
			} catch (...) {
			}
			recorded_alive_pid = false;
		}
		__atomic_store_n(&initialized, AGENT_UNINITIALIZED,
				 __ATOMIC_SEQ_CST);
	};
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
					    &initialized, &expected,
					    AGENT_INITIALIZING, false,
					    __ATOMIC_SEQ_CST,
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
			try {
				bpftime_initialize_global_shm(
					shm_open_type::SHM_OPEN_ONLY);
			} catch (const std::exception &ex) {
				SPDLOG_ERROR("Unable to initialize shared memory: {}",
					     ex.what());
				return init_fail();
			}
			auto &runtime_config = bpftime_get_runtime_config();
			bpftime_set_probe_read_window_config(runtime_config);
			std::string shm_logger(
				runtime_config.get_logger_output_path());
			const char *env_logger =
				get_agent_bootstrap_config().has_log_output ?
					get_agent_bootstrap_config().log_output :
					nullptr;
			if (shm_logger != "console" || injected_with_frida ||
			    (env_logger != nullptr &&
			     strcmp(env_logger, "console") == 0)) {
				bpftime_set_logger(shm_logger);
			}
			apply_injected_kv_overrides(data);
			ctx_holder.init();
			ctx_constructed = true;
			global_ctx_constructed.store(
				true, std::memory_order_release);
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
			// Register syscall trace impl
			auto syscall_trace_impl =
				std::make_unique<syscall_trace_attach_impl>();
			syscall_trace_impl->set_original_syscall_function(
				orig_hooker);
			auto *syscall_trace_impl_ptr = syscall_trace_impl.get();
			ctx_holder.ctx.register_attach_impl(
				{ ATTACH_SYSCALL_TRACE, ATTACH_SYSCALL_KPROBE,
				  ATTACH_SYSCALL_KRETPROBE },
				std::move(syscall_trace_impl),
				[](const std::string_view &sv, int &err) {
					std::unique_ptr<attach_private_data>
						priv_data =
							std::make_unique<
								syscall_trace_attach_private_data>();
					if (int e =
						    priv_data->initialize_from_string(
							    sv);
					    e < 0) {
						err = e;
						return std::unique_ptr<
							attach_private_data>();
					}
					return priv_data;
				});
#endif
			// Register uprobe attach impl
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
			SPDLOG_INFO("Using the trap (breakpoint) uprobe backend");
			ctx_holder.ctx.register_attach_impl(
				{ trap::ATTACH_UPROBE,
				  trap::ATTACH_URETPROBE,
				  trap::ATTACH_UPROBE_OVERRIDE,
				  trap::ATTACH_UREPLACE },
				std::make_unique<trap::trap_attach_impl>(),
				[](const std::string_view &sv, int &err)
					-> std::unique_ptr<attach_private_data> {
					auto priv_data = std::make_unique<
						trap::trap_attach_private_data>();
					if (int e =
						    priv_data->initialize_from_string(
							    sv);
					    e < 0) {
						err = e;
						return std::unique_ptr<
							attach_private_data>();
					}
					return priv_data;
				});
#elif BPFTIME_HAVE_FRIDA_ATTACH
			ctx_holder.ctx.register_attach_impl(
				{ ATTACH_UPROBE, ATTACH_URETPROBE,
				  ATTACH_UPROBE_OVERRIDE, ATTACH_UREPLACE },
				std::make_unique<attach::frida_attach_impl>(
					runtime_config.enable_frida_fuzzy_backtracer),
				[](const std::string_view &sv, int &err)
					-> std::unique_ptr<attach_private_data> {
					auto priv_data = std::make_unique<
						frida_attach_private_data>();
					if (int e =
						    priv_data->initialize_from_string(
							    sv);
					    e < 0) {
						err = e;
						return std::unique_ptr<
							attach_private_data>();
					}
					return priv_data;
				});
#else
			SPDLOG_WARN("No uprobe attach backend available");
#endif

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
			// Register cuda attach impl
			ctx_holder.ctx.register_attach_impl(
				{ ATTACH_CUDA_PROBE, ATTACH_CUDA_RETPROBE },
				std::make_unique<attach::nv_attach_impl>(),
				[](const std::string_view &sv, int &err) {
					std::unique_ptr<attach_private_data>
						priv_data =
							std::make_unique<
								nv_attach_private_data>();
					if (int e =
						    priv_data->initialize_from_string(
							    sv);
					    e < 0) {
						err = e;
						return std::unique_ptr<
							attach_private_data>();
					}
					return priv_data;
				});
#endif
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
			ctx_holder.ctx.register_attach_impl(
				{ ATTACH_ROCM_PROBE_AND_RETPROBE },
				std::make_unique<attach::rocm_attach_impl>(),
				[](const std::string_view &sv, int &err) {
					std::unique_ptr<attach_private_data>
						priv_data = std::make_unique<
							rocm_attach_private_data>();
					if (int e = priv_data->initialize_from_string(
						    sv);
					    e < 0) {
						err = e;
						return std::unique_ptr<
							attach_private_data>();
					}
					return priv_data;
				});
#endif
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
			syscall_trace_impl_ptr->set_to_global();
#endif
			SPDLOG_INFO("Initializing agent..");

			int failed_handlers = 0;
			try {
				attach_callback_suppression_scope suppress_callbacks;
				int res = ctx_holder.ctx
						  .init_attach_ctx_from_handlers(
							  runtime_config,
							  &failed_handlers);
				if (res != 0) {
					SPDLOG_INFO(
						"Failed to initialize attach context, exiting..");
					init_fail();
					return;
				}
			} catch (const std::exception &ex) {
				SPDLOG_ERROR(
					"Unable to instantiate handlers: {}",
					ex.what());
				init_fail();
				return;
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
			__atomic_store_n(&initialized, AGENT_READY,
					 __ATOMIC_SEQ_CST);
			try {
				SPDLOG_DEBUG("Set environment variable BPFTIME_USED");
			} catch (...) {
			}
			try {
				if (failed_handlers > 0) {
					SPDLOG_WARN(
						"Attach finished with {} handler(s) not instantiated",
						failed_handlers);
				} else {
					SPDLOG_INFO("Attach successfully");
				}
			} catch (...) {
			}
		} catch (const std::exception &) {
			init_fail();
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
// At process exit dyld may finalize the agent dylib's C++ statics (including
// std::mutex objects) around the atexit handlers. Never take a process-local
// lock or run Frida teardown here: a forked child can inherit a locked
// detach_mutex whose owning thread is gone, which would make a blocking
// perform_detach() hang forever. Use the lock-free quiesce path and skip
// teardown entirely in a child whose PID is not the initialized PID.
static void darwin_detach_at_process_exit_safe() noexcept
{
	try {
		const pid_t init_pid =
			agent_init_pid.load(std::memory_order_acquire);
		if (init_pid == 0 || getpid() != init_pid)
			return;
		quiesce_agent_for_process_exit();
	} catch (...) {
	}
}

// dyld runs this after all images are mapped; there is no __libc_start_main
// interposition on macOS. Probe shared memory first and stay fully inert when
// the host did not set this process up: no maps file, no dyld callback, no
// syscall beyond the single open_only SHM check. When SHM exists, publish the
// dyld module snapshot, run the standard attach path and optionally start the
// filesystem control socket. The whole entry is synchronous and never blocks.
__attribute__((constructor))
static void bpftime_darwin_agent_entry()
{
	try {
		// Allocation-free early admission (env-only). A denied utility
		// stays fully inert before the SHM probe, maps snapshot, or dyld
		// callback, so excluded children never publish agent state.
		if (agent::should_skip_agent_process())
			return;
		if (!agent_darwin::global_shm_ready_once())
			return;
		agent_darwin::write_process_maps_file();

		int stay_resident = 0;
		injected_with_frida = false;
		bpftime_agent_main_impl("", &stay_resident);
		if (std::atexit(darwin_detach_at_process_exit_safe) != 0)
			SPDLOG_WARN(
				"Unable to register bpftime process-exit cleanup");

		if (__atomic_load_n(&initialized, __ATOMIC_SEQ_CST) ==
		    AGENT_READY)
			start_agent_ipc_server_once();
	} catch (...) {
		// A constructor must never throw into the dynamic loader.
	}
}
#endif

#ifdef __linux__
extern "C" __attribute__((visibility("default"))) void *
dlopen(const char *filename, int flags)
{
	using dlopen_fn_t = void *(*)(const char *, int);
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
		return real_dlopen(filename, flags);
	const int depth_before = agent_loader_reentry_depth;
	agent_loader_scope loader_scope;
	void *handle = real_dlopen(filename, flags);
	const int saved_errno = errno;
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
	errno = saved_errno;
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
	try {
		auto *impl =
			bpftime::attach::global_syscall_trace_attach_impl.load(
				std::memory_order_acquire);
		if (impl != nullptr) {
			return impl->dispatch_syscall(
				sys_nr, arg1, arg2, arg3, arg4, arg5, arg6,
				user_ip, user_sp, user_bp);
		}
	} catch (...) {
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
	try {
		bpftime_agent_main_impl("", &val);
		SPDLOG_INFO("Agent syscall trace setup exiting..");
	} catch (...) {
	}
}
#endif
