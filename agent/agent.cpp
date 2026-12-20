#include "attach_private_data.hpp"
#include "bpf_attach_ctx.hpp"
#include "bpftime_shm_internal.hpp"
#if BPFTIME_HAVE_FRIDA_ATTACH
#include "uprobe_attach_private_data.hpp"
#include "frida_uprobe_attach_impl.hpp"
#endif
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
#include "uprobe_attach_private_data.hpp"
#include "trap_uprobe_attach_impl.hpp"
#endif
#include "process_filter.h"

#include "spdlog/common.h"
#include "bpftime_config.hpp"
#include "bpftime_logger.hpp"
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
#include "bpftime_agent_ipc.h"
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

// Read the startup snapshot without changing the environment for children.
static bool should_skip_agent_process(const char *argv0 = nullptr) noexcept
{
	const auto &cfg = get_agent_bootstrap_config();
	return cfg.invalid_process_filter ||
	       skip_current_process(cfg.deny_process, cfg.allow_process, argv0);
}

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

static int refresh_attach_session(const gchar *data);
static int perform_detach();

static void install_agent_bootstrap_logger() noexcept
{
	if (__atomic_load_n(&initialized, __ATOMIC_SEQ_CST) ==
	    AGENT_UNINITIALIZED) {
		const auto &config = get_agent_bootstrap_config();
		bpftime_set_logger(config.has_log_output ?
					   config.log_output :
					   DEFAULT_LOGGER_OUTPUT_PATH);
	}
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

static bool token_is(const char *start, size_t len, const char *word)
{
	return len == strlen(word) && !memcmp(start, word, len);
}

#ifdef __linux__
enum { IPC_MAX_REQUEST = 16384 };
static const char refresh_prefix[] = "refresh ";
static const size_t refresh_prefix_len = sizeof(refresh_prefix) - 1;
static int agent_ipc_fd;
static bool agent_ipc_stop;

static bool try_forward_to_existing_agent(const char *data)
{
	size_t len = data ? strnlen(data, IPC_MAX_REQUEST) : 0;
	if (len > IPC_MAX_REQUEST - refresh_prefix_len)
		return false;
	int fd = agent_ipc_connect(getpid(), 0);
	if (fd < 0)
		return false;
	// EOF frames the request, so no 16 KiB startup copy is needed.
	bool ok = agent_ipc_send(fd, refresh_prefix, refresh_prefix_len) &&
		  agent_ipc_send(fd, data, len);
	shutdown(fd, SHUT_WR);
	close(fd);
	return ok;
}

// Parse: "refresh <k=v;...>" or "detach" or "status".
static const char *agent_ipc_reply(const char *req, size_t len, char *buf)
{
	if (token_is(req, len, "status")) {
		uint64_t epoch =
			shm_holder.global_shared_memory.read_epoch_seq();
		if (epoch == BPFTIME_EPOCH_SEQ_MISSING)
			return "epoch_seq=missing\n";
		snprintf(buf, AGENT_IPC_REPLY_SIZE, "epoch_seq=%llu\n",
			 (unsigned long long)epoch);
		return buf;
	}
	bool refresh = !strncmp(req, refresh_prefix, refresh_prefix_len);
	if (!refresh && !token_is(req, len, "detach"))
		return "unknown\n";
	int rc = refresh ? refresh_attach_session(req + refresh_prefix_len) :
			   perform_detach();
	if (!rc)
		return "ok\n";
	snprintf(buf, AGENT_IPC_REPLY_SIZE, "err %s %d\n",
		 refresh ? "refresh" : "detach", rc);
	return buf;
}

static void serve_agent_ipc(int fd)
{
	// Basic auth: allow same uid or root.
	struct ucred cred;
	socklen_t clen = sizeof(cred);
	if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &clen) ||
	    (cred.uid != 0 && cred.uid != geteuid()) ||
	    !agent_ipc_timeout(fd, 1000))
		return;

	char req[IPC_MAX_REQUEST + 1];
	ssize_t n = agent_ipc_recv(fd, req, sizeof(req));
	if (n < 0)
		return;
	if (n > IPC_MAX_REQUEST) {
		send(fd, "err too_large\n", 14, MSG_NOSIGNAL);
		shutdown(fd, SHUT_WR);
		for (int i = 0;
		     i < 16 && recv(fd, req, sizeof(req), MSG_DONTWAIT) > 0;
		     ++i) {
		}
		return;
	}
	while (n && (req[n - 1] == '\n' || req[n - 1] == '\r' || !req[n - 1]))
		--n;
	req[n] = '\0';

	char buf[AGENT_IPC_REPLY_SIZE] = {};
	const char *reply;
	try {
		reply = agent_ipc_reply(req, n, buf);
	} catch (...) {
		// Temporary guard until detach/refresh callees stop throwing.
		reply = "err exception\n";
	}
	agent_ipc_send(fd, reply, strlen(reply));
}

static void *agent_ipc_worker(void *)
{
	while (!__atomic_load_n(&agent_ipc_stop, __ATOMIC_ACQUIRE)) {
		int fd = accept4(agent_ipc_fd, nullptr, nullptr, SOCK_CLOEXEC);
		if (fd >= 0) {
			serve_agent_ipc(fd);
			close(fd);
		} else if (errno != EINTR &&
			   !__atomic_load_n(&agent_ipc_stop,
					    __ATOMIC_ACQUIRE)) {
			usleep(10 * 1000);
		}
	}
	return nullptr;
}

static void stop_agent_ipc()
{
	__atomic_store_n(&agent_ipc_stop, true, __ATOMIC_RELEASE);
	close(agent_ipc_fd);
}
#endif

static void start_agent_ipc_server_once()
{
#ifdef __linux__
	static bool started;
	if ((!injected_with_frida &&
	     !get_agent_bootstrap_config().enable_agent_ipc) ||
	    __atomic_exchange_n(&started, true, __ATOMIC_ACQ_REL))
		return;
	int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return;
	struct sockaddr_un addr;
	socklen_t len = agent_ipc_addr(getpid(), &addr);
	pthread_t tid;
	agent_ipc_fd = fd;
	if (bind(fd, (struct sockaddr *)&addr, len) || listen(fd, 8) ||
	    pthread_create(&tid, nullptr, agent_ipc_worker, nullptr)) {
		close(fd);
		return;
	}
	pthread_detach(tid);
	atexit(stop_agent_ipc);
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

#ifdef __linux__
extern "C" int bpftime_hooked_main(int argc, char **argv, char **envp)
{
	int stay_resident = 0;
	injected_with_frida = false;
	bpftime_agent_main_impl("", &stay_resident);
	if (atexit(quiesce_agent_for_process_exit) != 0)
		SPDLOG_WARN("Unable to register bpftime process-exit cleanup");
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
	if (should_skip_agent_process(argc > 0 && argv ? argv[0] : nullptr))
		return orig(main, argc, argv, init, fini, rtld_fini, stack_end);
	return orig(bpftime_hooked_main, argc, argv, init, fini, rtld_fini,
		    stack_end);
}
#endif
// Visit k=v pairs in order without modifying the injected string. The first
// force_reinit wins. Only apply CUDA overrides after acquiring the session.
static bool parse_injected_args(const char *data, bool apply_overrides)
{
	const char *separators = "; \t";
	while (data && *data) {
		const char *key = data + strspn(data, separators);
		data = key + strcspn(key, separators);
		const char *value = (const char *)memchr(key, '=', data - key);
		if (!value)
			continue;
		size_t key_len = value - key;
		++value;
		size_t len = data - value;
		if (!apply_overrides) {
			if (token_is(key, key_len, "force_reinit"))
				return token_is(value, len, "1") ||
				       token_is(value, len, "true") ||
				       token_is(value, len, "yes");
			continue;
		}
		const char *env;
		if (token_is(key, key_len, "cuda_late_ptx_dir"))
			env = "BPFTIME_CUDA_LATE_PTX_DIR";
		else if (token_is(key, key_len, "cuda_disable_cuobjdump"))
			env = "BPFTIME_CUDA_DISABLE_CUOBJDUMP";
		else
			continue;
		char buf[4096];
		if (len < sizeof(buf)) {
			memcpy(buf, value, len);
			buf[len] = '\0';
			setenv(env, buf, 1);
		}
	}
	return false;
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
	parse_injected_args(data, true);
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
static std::unique_ptr<attach_private_data>
make_attach_private_data(const std::string_view &sv, int &err)
{
	std::unique_ptr<attach_private_data> priv_data =
		std::make_unique<PrivData>();
	if (int e = priv_data->initialize_from_string(sv); e < 0) {
		err = e;
		return {};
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
	if (should_skip_agent_process()) {
		*stay_resident = FALSE;
		return;
	}
	agent_init_pid.store(getpid(), std::memory_order_release);
	agent_loader_scope loader_scope;
#ifdef __linux__
	// Refresh a resident copy before setting up a logger or attach state.
	if (try_forward_to_existing_agent(data)) {
		*stay_resident = FALSE;
		return;
	}
#endif
	install_agent_bootstrap_logger();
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
		// If another copy of the agent is already present in this
		// process (Frida commonly loads via anonymous fd paths), delegate
		// to it instead of initializing a new copy.
		if (auto existing = find_other_loaded_agent_control()) {
			existing(data);
			*stay_resident = FALSE;
			return;
		}

		int expected = AGENT_UNINITIALIZED;
		if (!__atomic_compare_exchange_n(
			    &initialized, &expected, AGENT_INITIALIZING, false,
			    __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
			if (expected != AGENT_READY)
				*stay_resident = FALSE;
			else if (parse_injected_args(data, false)) {
				(void)refresh_attach_session(data);
				*stay_resident = TRUE;
			} else
				start_agent_ipc_server_once();
			return;
		}
		claimed_initialization = true;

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
		if (int probe_fd = shm_open(get_global_shm_name(),
					    O_RDONLY | O_CLOEXEC, 0);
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
		const auto &config = get_agent_bootstrap_config();
		if (strcmp(shm_logger, "console") || injected_with_frida ||
		    (config.has_log_output &&
		     !strcmp(config.log_output, "console")))
			bpftime_set_logger(shm_logger);
		parse_injected_args(data, true);
		ctx_holder.init();
		ctx_constructed = true;
		global_ctx_constructed.store(true, std::memory_order_release);
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
		// Register syscall trace impl
		auto syscall_trace_impl =
			std::make_unique<syscall_trace_attach_impl>();
		syscall_trace_impl->set_original_syscall_function(orig_hooker);
		auto *syscall_trace_impl_ptr = syscall_trace_impl.get();
		ctx_holder.ctx.register_attach_impl(
			{ ATTACH_SYSCALL_TRACE, ATTACH_SYSCALL_KPROBE,
			  ATTACH_SYSCALL_KRETPROBE },
			std::move(syscall_trace_impl),
			make_attach_private_data<
				syscall_trace_attach_private_data>);
#endif
		// Register uprobe attach impl
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
		SPDLOG_INFO("Using the trap (breakpoint) uprobe backend");
		ctx_holder.ctx.register_attach_impl(
			{ ATTACH_UPROBE, ATTACH_URETPROBE,
			  ATTACH_UPROBE_OVERRIDE, ATTACH_UREPLACE },
			std::make_unique<trap::trap_attach_impl>(),
			make_attach_private_data<
				uprobe_attach_private_data>);
#elif BPFTIME_HAVE_FRIDA_ATTACH
		ctx_holder.ctx.register_attach_impl(
			{ ATTACH_UPROBE, ATTACH_URETPROBE,
			  ATTACH_UPROBE_OVERRIDE, ATTACH_UREPLACE },
			std::make_unique<attach::frida_attach_impl>(
				runtime_config.enable_frida_fuzzy_backtracer),
			make_attach_private_data<uprobe_attach_private_data>);
#else
		SPDLOG_WARN("No uprobe attach backend available");
#endif

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		// Register cuda attach impl
		ctx_holder.ctx.register_attach_impl(
			{ ATTACH_CUDA_PROBE, ATTACH_CUDA_RETPROBE },
			std::make_unique<attach::nv_attach_impl>(),
			make_attach_private_data<nv_attach_private_data>);
#endif
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
		ctx_holder.ctx.register_attach_impl(
			{ ATTACH_ROCM_PROBE_AND_RETPROBE },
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
	if (should_skip_agent_process() || !darwin_shm_ready())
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
	if (should_skip_agent_process())
		return;
	orig_hooker = *hooker;
	*hooker = &syscall_callback;
	gboolean val = FALSE;
	// bpftime_agent_main_impl() fails open internally and never throws.
	bpftime_agent_main_impl("", &val);
	SPDLOG_INFO("Agent syscall trace setup exiting..");
}
#endif
