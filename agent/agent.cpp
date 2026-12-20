#include "attach_private_data.hpp"
#include "bpf_attach_ctx.hpp"
#include "bpftime_shm_internal.hpp"
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
#include "uprobe_attach_private_data.hpp"
#include "trap_uprobe_attach_impl.hpp"
#elif BPFTIME_HAVE_FRIDA_ATTACH
#include "uprobe_attach_private_data.hpp"
#include "frida_uprobe_attach_impl.hpp"
#endif
#include "process_filter.h"
#include "session.h"

#include "bpftime_agent_ipc.h"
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
#include <cstdint>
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

extern "C" bool injected_with_frida;

// Read the startup snapshot without changing the environment for children.
bool should_skip_agent_process(const char *argv0)
{
	const auto &cfg = get_agent_bootstrap_config();
	return cfg.invalid_process_filter ||
	       skip_current_process(cfg.deny_process, cfg.allow_process, argv0);
}

// A ready context lives until process exit. Only failed startup destroys it.
alignas(bpf_attach_ctx) static unsigned char ctx_storage[sizeof(bpf_attach_ctx)];
static std::atomic<bpf_attach_ctx *> global_ctx{ nullptr };

bpftime::bpf_attach_ctx *try_get_global_attach_ctx() noexcept
{
	return global_ctx.load(std::memory_order_acquire);
}

void configure_agent_logger(const char *sink)
{
	const auto &cfg = get_agent_bootstrap_config();
	if (!sink)
		sink = cfg.has_log_output ? cfg.log_output :
					    DEFAULT_LOGGER_OUTPUT_PATH;
	else if (!strcmp(sink, "console") && !injected_with_frida &&
		 (!cfg.has_log_output || strcmp(cfg.log_output, "console")))
		return;
	bpftime_set_logger(sink);
}

static void reset_syscall_trace_global() noexcept
{
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
	// Clear the instance first and keep the original syscall entry
	// published: the text-segment trampoline can still dispatch a
	// syscall after this, and must run the original one then
	// rather than throw or dereference the freed instance.
	global_syscall_trace_attach_impl.store(nullptr,
					       std::memory_order_release);
#endif
}

void start_agent_ipc_server_once()
{
#ifdef __linux__
	if (injected_with_frida ||
	    get_agent_bootstrap_config().enable_agent_ipc)
		start_agent_ipc();
#endif
}

#ifdef __linux__
const char *agent_status(char *buf)
{
	auto epoch = shm_holder.global_shared_memory.read_epoch_seq();
	if (epoch == BPFTIME_EPOCH_SEQ_MISSING)
		return "epoch_seq=missing\n";
	snprintf(buf, AGENT_IPC_REPLY_SIZE, "epoch_seq=%llu\n",
		 (unsigned long long)epoch);
	return buf;
}
#endif

static int perform_detach(bpf_attach_ctx &ctx)
{
	set_agent_pid(0);
	SPDLOG_INFO("Detaching..");

	// Detach all instantiated links so GPU code stops using loader-owned
	// resources (CUDA IPC buffers) before the loader exits.
	int detach_err = ctx.destroy_all_attach_links();
	if (detach_err < 0)
		SPDLOG_ERROR("Unable to detach cleanly: {}", detach_err);
	// Allow re-instantiating handlers on the next session without requiring
	// destroying the whole attach context (which may block inside driver
	// teardown while kernels are still running).
	ctx.reset_instantiated_state();
	if (detach_err >= 0)
		shm_holder.global_shared_memory.remove_pid_from_alive_agent_set(
			getpid());
	SPDLOG_DEBUG("Detaching done");
	bpftime_logger_flush();
	return detach_err < 0 ? detach_err : 0;
}

void quiesce_callbacks()
{
	process_attach_callbacks_suppressed.store(true,
						  std::memory_order_release);
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
	// dispatch_process_exit() is noexcept (callbacks catch internally).
	if (auto *impl = global_syscall_trace_attach_impl.load(
		    std::memory_order_acquire))
		impl->dispatch_process_exit();
#endif
	// libc and DSO teardown may issue mmap/munmap after the runtime shared
	// memory has been destroyed. Stop dispatching BPF programs before those
	// destructors run so their map helpers cannot access an unmapped
	// manager.
	reset_syscall_trace_global();
	if (try_get_global_attach_ctx() && bpftime_global_shm_is_initialized())
		shm_holder.global_shared_memory.remove_pid_from_alive_agent_set(
			getpid());
}

syscall_hooker_func_t orig_hooker;

static void report_attach(int failed_handlers)
{
	if (failed_handlers > 0)
		SPDLOG_WARN(
			"Attach finished with {} handler(s) not instantiated",
			failed_handlers);
	else
		SPDLOG_INFO("Attach successfully");
}

int apply_session_update(session_op op, const char *data)
try {
	auto &ctx = *try_get_global_attach_ctx();
	attach_callback_suppression_scope suppress;
	if (op == SESSION_DETACH)
		return perform_detach(ctx);
	if (op == SESSION_LATE_ATTACH)
		return ctx.attach_uninstantiated_handlers(
			bpftime_get_runtime_config());

	shm_lifecycle_lock shm_lock(get_global_shm_name(), true);
	if (!shm_lock.owns_lock()) {
		SPDLOG_WARN("agent_control: SHM lifecycle lock busy");
		return -EAGAIN;
	}
	set_agent_pid(0);
	parse_injected_args(data, true);
	(void)ctx.destroy_all_attach_links();
	ctx.reset_instantiated_state();

	const auto &config = bpftime_get_runtime_config();
	bpftime_set_probe_read_window_config(config);
	int failed_handlers = 0;
	int res = ctx.init_attach_ctx_from_handlers(config, &failed_handlers);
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

	set_agent_pid(getpid());
	report_attach(failed_handlers);
	start_agent_ipc_server_once();
	return 0;
} catch (...) {
	return SESSION_EXCEPTION;
}

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
namespace bpftime::vm::compat::llvm
{
void register_llvm_vm_factory();
}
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
	auto priv_data = std::make_unique<PrivData>();
	if (int e = priv_data->initialize_from_string(sv); e < 0) {
		err = e;
		return {};
	}
	return priv_data;
}

bool init_attach_session(const char *data)
{
	bool recorded_alive_pid = false;
	auto init_fail = [&]() noexcept {
		reset_syscall_trace_global();
		if (auto *ctx = global_ctx.exchange(nullptr))
			ctx->~bpf_attach_ctx();
		set_agent_pid(0);
		if (recorded_alive_pid)
			shm_holder.global_shared_memory
				.remove_pid_from_alive_agent_set(getpid());
		return false;
	};
	// Temporary outer boundary until SHM open and attach backends stop
	// throwing.
	try {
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
		configure_agent_logger(runtime_config.get_logger_output_path());
		parse_injected_args(data, true);
		auto &ctx = *new (ctx_storage) bpf_attach_ctx;
		global_ctx.store(&ctx, std::memory_order_release);
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
		// Register syscall trace impl
		auto syscalls = std::make_unique<syscall_trace_attach_impl>();
		syscalls->set_original_syscall_function(orig_hooker);
		auto *trace = syscalls.get();
		ctx.register_attach_impl(
			{ ATTACH_SYSCALL_TRACE, ATTACH_SYSCALL_KPROBE,
			  ATTACH_SYSCALL_KRETPROBE },
			std::move(syscalls),
			make_attach_private_data<
				syscall_trace_attach_private_data>);
#endif
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH || BPFTIME_HAVE_FRIDA_ATTACH
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
		SPDLOG_INFO("Using the trap (breakpoint) uprobe backend");
		auto uprobes = std::make_unique<trap::trap_attach_impl>();
#else
		auto uprobes = std::make_unique<frida_attach_impl>(
			runtime_config.enable_frida_fuzzy_backtracer);
#endif
		ctx.register_attach_impl(
			{ ATTACH_UPROBE, ATTACH_URETPROBE,
			  ATTACH_UPROBE_OVERRIDE, ATTACH_UREPLACE },
			std::move(uprobes),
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
		trace->set_to_global();
#endif
		SPDLOG_INFO("Initializing agent..");

		int failed_handlers = 0;
		{
			attach_callback_suppression_scope suppress;
			if (ctx.init_attach_ctx_from_handlers(
				    runtime_config, &failed_handlers)) {
				SPDLOG_INFO(
					"Failed to initialize attach context, exiting..");
				return init_fail();
			}
		}
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
		trace->dispatch_process_exec();
#endif

		if (!shm_holder.global_shared_memory
			     .add_pid_into_alive_agent_set(getpid())) {
			SPDLOG_ERROR("Unable to record alive agent pid");
			return init_fail();
		}
		recorded_alive_pid = true;
		report_attach(failed_handlers);
		return true;
	} catch (...) {
		return init_fail();
	}
}

#ifdef BPFTIME_ENABLE_ROCM_ATTACH
extern "C" bool initialize_rocm_agent() noexcept;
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
	return configure_rocm_profiler(
		version, client, initialize_rocm_agent, []() noexcept {
			(void)update_session(SESSION_DETACH, nullptr);
		});
}
#endif

#ifdef __APPLE__
// Darwin has no __libc_start_main. Keep dyld startup inert without a session.
__attribute__((constructor))
#endif
void start_preload()
{
#ifdef __APPLE__
	if (should_skip_agent_process(nullptr) ||
	    !managed_shared_memory::exists(get_global_shm_name()))
		return;
#endif
	injected_with_frida = false;
	int resident = 0;
	start_agent("", &resident);
#ifdef __linux__
	if (atexit(quiesce_agent_for_process_exit) != 0)
		SPDLOG_WARN("Unable to register bpftime process-exit cleanup");
#endif
}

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
	if (auto *impl = global_syscall_trace_attach_impl.load(
		    std::memory_order_acquire))
		return impl->dispatch_syscall(sys_nr, arg1, arg2, arg3, arg4,
					      arg5, arg6, user_ip, user_sp,
					      user_bp);
	if (orig_hooker != nullptr)
		return orig_hooker(sys_nr, arg1, arg2, arg3, arg4, arg5, arg6,
				   user_ip, user_sp, user_bp);
	return -ENOSYS;
}

extern "C" void
_bpftime__setup_syscall_trace_callback(syscall_hooker_func_t *hooker)
{
	// Text-transformer entrypoint: a rejected process keeps its original
	// hook and must not log either, since the bootstrap logger never ran.
	if (!hooker || should_skip_agent_process(nullptr))
		return;
	orig_hooker = *hooker;
	*hooker = &syscall_callback;
	int val = 0;
	// start_agent() fails open internally and never throws.
	start_agent("", &val);
	SPDLOG_INFO("Agent syscall trace setup exiting..");
}
#endif
