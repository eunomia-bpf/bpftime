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
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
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
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#ifdef __linux__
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
	AGENT_UNINITIALIZED,
	AGENT_INITIALIZING,
	AGENT_READY,
	AGENT_UPDATING,
	AGENT_EXITING,
};
static std::atomic<agent_init_state> initialized{ AGENT_UNINITIALIZED };
static std::atomic<pid_t> agent_init_pid{ 0 };
static thread_local unsigned loader_depth
	__attribute__((tls_model("initial-exec")));
struct agent_loader_scope {
	agent_loader_scope() noexcept
	{
		++loader_depth;
	}
	~agent_loader_scope() noexcept
	{
		--loader_depth;
	}
};

// Whether this injected process was operated through frida?
// Defaults to true. If __libc_start_main was called, it should be set to false;
// Besides, if agent was loaded by text-transformer, this variable will be set
// by text-transformer
bool injected_with_frida = true;

// A ready context lives until process exit. Only failed startup destroys it.
alignas(bpf_attach_ctx) static unsigned char ctx_storage[sizeof(bpf_attach_ctx)];
static std::atomic<bpf_attach_ctx *> global_ctx{ nullptr };

bpftime::bpf_attach_ctx *try_get_global_attach_ctx() noexcept
{
	return global_ctx.load(std::memory_order_acquire);
}

enum class session_op { refresh, detach, late_attach };
// Backend errors are negative. Only admission failures are safe to retry.
enum { session_busy = 1, session_exception };
static int update_session(session_op op, const char *data = nullptr) noexcept;

static void install_agent_bootstrap_logger() noexcept
{
	if (initialized.load() == AGENT_UNINITIALIZED) {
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

static void request_refresh(const char *data);

extern "C" __attribute__((visibility("default"))) void
bpftime_agent_control(const gchar *data)
{
	injected_with_frida = true;
	// External control entrypoint used to avoid loading multiple agent
	// copies into the same target process (Frida typically loads via
	// /proc/self/fd/*).
	install_agent_bootstrap_logger();
	request_refresh(data);
}

static bool token_is(const char *start, size_t len, const char *word)
{
	return len == strlen(word) && !memcmp(start, word, len);
}

#ifdef __linux__
extern "C" decltype(&bpftime_agent_control) find_local_control();
static std::atomic<bool> ipc_pending{ false };

// Parse: "refresh <k=v;...>" or "detach" or "status".
extern "C" const char *agent_ipc_reply(const char *req, size_t len, char *buf)
{
	if (token_is(req, len, "status")) {
		auto epoch = shm_holder.global_shared_memory.read_epoch_seq();
		if (epoch == BPFTIME_EPOCH_SEQ_MISSING)
			return "epoch_seq=missing\n";
		snprintf(buf, AGENT_IPC_REPLY_SIZE, "epoch_seq=%llu\n",
			 (unsigned long long)epoch);
		return buf;
	}
	bool refresh = !strncmp(req, refresh_prefix, REFRESH_LEN);
	if (!refresh && !token_is(req, len, "detach"))
		return "unknown\n";
	// Give the single IPC worker priority over repeated dlopen scans.
	// Only this worker retries, within the existing socket timeout.
	ipc_pending.store(true);
	auto op = refresh ? session_op::refresh : session_op::detach;
	const char *args = refresh ? req + REFRESH_LEN : nullptr;
	int rc = update_session(op, args);
	for (int ms = 0; rc == session_busy && ms < IPC_TIMEOUT_MS; ms += 10) {
		usleep(10000);
		rc = update_session(op, args);
	}
	ipc_pending.store(false);
	if (!rc)
		return "ok\n";
	if (rc == session_exception)
		return "err exception\n";
	snprintf(buf, AGENT_IPC_REPLY_SIZE, "err %s %d\n",
		 refresh ? "refresh" : "detach",
		 rc == session_busy ? -EBUSY : rc);
	return buf;
}
#endif

static void start_agent_ipc_server_once()
{
#ifdef __linux__
	if (injected_with_frida ||
	    get_agent_bootstrap_config().enable_agent_ipc)
		start_agent_ipc();
#endif
}

static void request_refresh(const char *data)
{
	if (update_session(session_op::refresh, data) != session_busy)
		return;
#ifdef __linux__
	// Injection can race a host load before the IPC worker has started.
	start_agent_ipc_server_once();
	(void)forward_refresh(data);
#endif
}

static int perform_detach(bpf_attach_ctx &ctx)
{
	agent_init_pid.store(0, std::memory_order_release);
	SPDLOG_INFO("Detaching..");

	// Detach all instantiated links so GPU code stops using loader-owned
	// resources (CUDA IPC buffers) before the loader exits.
	int detach_err = ctx.destroy_all_attach_links();
	if (detach_err < 0) {
		SPDLOG_ERROR("Unable to detach cleanly: {}", detach_err);
	}
	// Allow re-instantiating handlers on the next session without requiring
	// destroying the whole attach context (which may block inside driver
	// teardown while kernels are still running).
	ctx.reset_instantiated_state();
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
	auto *impl = bpftime::attach::global_syscall_trace_attach_impl.load(
		std::memory_order_acquire);
	if (impl != nullptr)
		impl->dispatch_process_exit();
#endif
	// libc and DSO teardown may issue mmap/munmap after the runtime shared
	// memory has been destroyed. Stop dispatching BPF programs before those
	// destructors run so their map helpers cannot access an unmapped
	// manager.
	reset_syscall_trace_global();
}

static void quiesce_agent_for_process_exit() noexcept
{
	if (initialized.exchange(AGENT_EXITING) == AGENT_EXITING)
		return;
	bpftime::attach::process_attach_callbacks_suppressed.store(
		true, std::memory_order_release);
	stop_syscall_dispatch_at_exit();
	if (try_get_global_attach_ctx() &&
	    bpftime_global_shm_is_initialized()) {
		shm_holder.global_shared_memory.remove_pid_from_alive_agent_set(
			getpid());
	}
}

syscall_hooker_func_t orig_hooker;

static void bpftime_agent_main_impl(const gchar *data, gboolean *stay_resident);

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

static void report_attach(int failed_handlers)
{
	if (failed_handlers > 0)
		SPDLOG_WARN(
			"Attach finished with {} handler(s) not instantiated",
			failed_handlers);
	else
		SPDLOG_INFO("Attach successfully");
}

static int refresh_attach_session(bpf_attach_ctx &ctx, const char *data)
{
	shm_lifecycle_lock shm_lock(get_global_shm_name(), true);
	if (!shm_lock.owns_lock()) {
		SPDLOG_WARN("agent_control: SHM lifecycle lock busy");
		return -EAGAIN;
	}
	agent_init_pid.store(0, std::memory_order_release);
	parse_injected_args(data, true);
	(void)ctx.destroy_all_attach_links();
	ctx.reset_instantiated_state();

	bpftime_set_probe_read_window_config(bpftime_get_runtime_config());
	int failed_handlers = 0;
	int res = ctx.init_attach_ctx_from_handlers(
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
		(void)ctx.destroy_all_attach_links();
		ctx.reset_instantiated_state();
		return -EAGAIN;
	}

	agent_init_pid.store(getpid(), std::memory_order_release);
	report_attach(failed_handlers);
	start_agent_ipc_server_once();
	return 0;
}

// Serialize control and late attachment without waiting on the host loader.
// Only READY publishes a fully constructed context. Exit takes precedence.
static int update_session(session_op op, const char *data) noexcept
{
	auto expected = AGENT_READY;
	if (!initialized.compare_exchange_strong(expected, AGENT_UPDATING))
		return expected == AGENT_UPDATING ? session_busy : -EINVAL;

	auto &ctx = *try_get_global_attach_ctx();
	agent_loader_scope loader_scope;
	attach_callback_suppression_scope suppress;
	int rc = 0;
	try {
		if (op == session_op::refresh)
			rc = refresh_attach_session(ctx, data);
		else if (op == session_op::detach)
			rc = perform_detach(ctx);
		// Recheck after dlopen in case of detach or fork.
		else if (agent_init_pid.load(std::memory_order_acquire) ==
			 getpid())
			rc = ctx.attach_uninstantiated_handlers(
				bpftime_get_runtime_config());
	} catch (...) {
		rc = session_exception;
	}
	expected = AGENT_UPDATING;
	initialized.compare_exchange_strong(expected, AGENT_READY);
	return rc;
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

static void bpftime_agent_main_impl(const gchar *data, gboolean *stay_resident)
{
	const pid_t current_init_pid =
		agent_init_pid.load(std::memory_order_acquire);
	if ((current_init_pid && getpid() != current_init_pid) ||
	    should_skip_agent_process()) {
		*stay_resident = FALSE;
		return;
	}
	agent_loader_scope loader_scope;
#ifdef __linux__
	// Refresh a resident copy before setting up a logger or attach state.
	if (forward_refresh(data)) {
		*stay_resident = FALSE;
		return;
	}
#endif
	install_agent_bootstrap_logger();
	bool recorded_alive_pid = false;
	bool claimed_initialization = false;
	auto init_fail = [&]() noexcept {
		if (!claimed_initialization)
			return;
		reset_syscall_trace_global();
		if (auto *ctx = global_ctx.exchange(nullptr))
			ctx->~bpf_attach_ctx();
		agent_init_pid.store(0, std::memory_order_release);
		if (recorded_alive_pid) {
			shm_holder.global_shared_memory
				.remove_pid_from_alive_agent_set(getpid());
		}
		initialized.store(AGENT_UNINITIALIZED);
	};
	// Temporary outer boundary until SHM open and attach backends stop
	// throwing.
	try {
		// If another copy of the agent is already present in this
		// process (Frida commonly loads via anonymous fd paths),
		// delegate to it instead of initializing a new copy.
		auto existing = (decltype(&bpftime_agent_control))dlsym(
			RTLD_NEXT, "bpftime_agent_control");
#ifdef __linux__
		if (!existing || existing == bpftime_agent_control)
			existing = find_local_control();
#endif
		if (existing && existing != bpftime_agent_control) {
			existing(data);
			*stay_resident = FALSE;
			return;
		}

		auto expected = AGENT_UNINITIALIZED;
		if (!initialized.compare_exchange_strong(expected,
							 AGENT_INITIALIZING)) {
			if (expected != AGENT_READY &&
			    expected != AGENT_UPDATING)
				*stay_resident = FALSE;
			else if (parse_injected_args(data, false)) {
				request_refresh(data);
				*stay_resident = TRUE;
			} else
				start_agent_ipc_server_once();
			return;
		}
		claimed_initialization = true;
		agent_init_pid.store(getpid(), std::memory_order_release);

		SPDLOG_DEBUG("Entered bpftime_agent_main");

		// Fail open on busy or missing SHM. Release before IPC starts.
		shm_lifecycle_lock shm_lock(get_global_shm_name(), true);
		if (!shm_lock.owns_lock())
			return init_fail();

		if (!managed_shared_memory::exists(get_global_shm_name())) {
			SPDLOG_ERROR(
				"Unable to initialize shared memory {}: errno {}",
				get_global_shm_name(), errno);
			return init_fail();
		}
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
		auto &ctx = *new (ctx_storage) bpf_attach_ctx;
		global_ctx.store(&ctx, std::memory_order_release);
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
		// Register syscall trace impl
		auto syscall_trace_impl =
			std::make_unique<syscall_trace_attach_impl>();
		syscall_trace_impl->set_original_syscall_function(orig_hooker);
		auto *syscall_trace_impl_ptr = syscall_trace_impl.get();
		ctx.register_attach_impl(
			{ ATTACH_SYSCALL_TRACE, ATTACH_SYSCALL_KPROBE,
			  ATTACH_SYSCALL_KRETPROBE },
			std::move(syscall_trace_impl),
			make_attach_private_data<
				syscall_trace_attach_private_data>);
#endif
		// Register uprobe attach impl
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
		SPDLOG_INFO("Using the trap (breakpoint) uprobe backend");
		ctx.register_attach_impl(
			{ ATTACH_UPROBE, ATTACH_URETPROBE,
			  ATTACH_UPROBE_OVERRIDE, ATTACH_UREPLACE },
			std::make_unique<trap::trap_attach_impl>(),
			make_attach_private_data<uprobe_attach_private_data>);
#elif BPFTIME_HAVE_FRIDA_ATTACH
		ctx.register_attach_impl(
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
		ctx.register_attach_impl(
			{ ATTACH_CUDA_PROBE, ATTACH_CUDA_RETPROBE },
			std::make_unique<attach::nv_attach_impl>(),
			make_attach_private_data<nv_attach_private_data>);
#endif
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
		ctx.register_attach_impl(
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
			int res = ctx.init_attach_ctx_from_handlers(
				runtime_config, &failed_handlers);
			if (res != 0) {
				SPDLOG_INFO(
					"Failed to initialize attach context, exiting..");
				return init_fail();
			}
		}
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
		syscall_trace_impl_ptr->dispatch_process_exec();
#endif

		if (!shm_holder.global_shared_memory
			     .add_pid_into_alive_agent_set(getpid())) {
			SPDLOG_ERROR("Unable to record alive agent pid");
			return init_fail();
		}
		recorded_alive_pid = true;
		report_attach(failed_handlers);
	} catch (...) {
		return init_fail();
	}

	// Keep the library resident once its callbacks are published.
	start_agent_ipc_server_once();
	atexit(quiesce_agent_for_process_exit);
	*stay_resident = TRUE;
	setenv("BPFTIME_USED", "1", 0);
	initialized.store(AGENT_READY);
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
	if (initialized.load() == AGENT_UNINITIALIZED) {
		gboolean resident = FALSE;
		bpftime_agent_main_impl("", &resident);
	}
	auto state = initialized.load();
	return state == AGENT_READY || state == AGENT_UPDATING;
}

static void finalize_rocm_agent() noexcept
{
	(void)update_session(session_op::detach);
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
// Darwin has no __libc_start_main. Keep dyld startup inert without a session.
__attribute__((constructor)) static void bpftime_darwin_agent_entry() noexcept
{
	if (should_skip_agent_process() ||
	    !managed_shared_memory::exists(get_global_shm_name()))
		return;
	int stay_resident = 0;
	injected_with_frida = false;
	// On success bpftime_agent_main_impl() registers the single
	// quiesce_agent_for_process_exit() atexit callback.
	bpftime_agent_main_impl("", &stay_resident);
}
#endif

#ifdef __linux__
extern "C" void *dlopen_as_caller(const char *, int, const void *);

extern "C" __attribute__((visibility("default"))) void *
dlopen(const char *filename, int flags)
{
	const void *caller = __builtin_return_address(0);
	const pid_t pid = agent_init_pid.load(std::memory_order_acquire);
	if (!pid || pid != getpid() || loader_depth)
		return dlopen_as_caller(filename, flags, caller);

	agent_loader_scope loader_scope;
	void *handle = dlopen_as_caller(filename, flags, caller);
	if (handle && filename && !(flags & RTLD_NOLOAD) && !ipc_pending.load())
		(void)update_session(session_op::late_attach);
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
	// dispatch_syscall() is noexcept (per-callback internal catch, atomics
	// only).
	auto *impl = bpftime::attach::global_syscall_trace_attach_impl.load(
		std::memory_order_acquire);
	if (impl != nullptr) {
		return impl->dispatch_syscall(sys_nr, arg1, arg2, arg3, arg4,
					      arg5, arg6, user_ip, user_sp,
					      user_bp);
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
