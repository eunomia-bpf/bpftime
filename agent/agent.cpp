#include "attach_private_data.hpp"
#include "bpf_attach_ctx.hpp"
#include "bpftime_shm_internal.hpp"
#include "bpftime_agent_rs.h"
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
#include <optional>
#include <string_view>
#include <unistd.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#ifdef __linux__
#include <link.h>
#endif
#if BPFTIME_HAVE_FRIDA_ATTACH
#include "uprobe_attach_private_data.hpp"
#include "frida_uprobe_attach_impl.hpp"
#include <frida-gum.h>
#else
#endif
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
#include "uprobe_attach_private_data.hpp"
#include "trap_uprobe_attach_impl.hpp"
#endif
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
#include <spdlog/spdlog.h>

using namespace bpftime;
using namespace bpftime::attach;

extern "C" bool injected_with_frida;
syscall_hooker_func_t orig_hooker;
__attribute__((tls_model("initial-exec"))) static thread_local int agent_loader_reentry_depth;
struct agent_loader_scope {
	agent_loader_scope() noexcept { ++agent_loader_reentry_depth; }
	~agent_loader_scope() noexcept { --agent_loader_reentry_depth; }
};
extern "C" void bpftime_agent_backend_loader_enter() { ++agent_loader_reentry_depth; }
extern "C" void bpftime_agent_backend_loader_exit() { --agent_loader_reentry_depth; }

union bpf_attach_ctx_holder {
	bpf_attach_ctx ctx;
	bpf_attach_ctx_holder() {}
	~bpf_attach_ctx_holder() {}
	void destroy() { ctx.~bpf_attach_ctx(); }
	void init() { new (&ctx) bpf_attach_ctx; }
};
static bpf_attach_ctx_holder ctx_holder;
static std::optional<shm_lifecycle_lock> agent_shm_lock;

bpftime::bpf_attach_ctx *try_get_global_attach_ctx() noexcept { return &ctx_holder.ctx; }

template <typename PrivData>
static std::unique_ptr<attach_private_data> make_private_data(const std::string_view &sv, int &err)
{
	auto data = std::make_unique<PrivData>();
	if (int e = data->initialize_from_string(sv); e < 0) { err = e; return {}; }
	return data;
}

static void reset_syscall_global() noexcept
{
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
	// Keep the original entry published while clearing the instance: a
	// the original syscall instead of touching a freed implementation.
	global_syscall_trace_attach_impl.store(nullptr, std::memory_order_release);
#endif
}

extern "C" bool bpftime_agent_backend_should_skip(const char *argv0)
{
    const auto &c = get_agent_bootstrap_config();
    return bpftime_agent_should_skip_process(c.invalid_process_filter, c.deny_process, c.allow_process, argv0);
}
// Runs before the runtime's priority-101 SHM teardown, without exit registration.
__attribute__((destructor)) static void quiesce_before_unload() { bpftime_agent_quiesce(); }
extern "C" bool bpftime_agent_backend_ipc_enabled() { return get_agent_bootstrap_config().enable_agent_ipc; }
extern "C" void bpftime_agent_backend_install_logger()
{
	if (bpftime_agent_state() != 0) return;
	const auto &bootstrap = get_agent_bootstrap_config();
	// No logger construction on the silent admission path.
	if (bootstrap.has_log_output && bootstrap.log_output[0])
		bpftime_set_logger(bootstrap.log_output);
}
extern "C" const char *bpftime_agent_backend_shm_name() { return get_global_shm_name(); }
extern "C" void bpftime_agent_backend_log(int level, const void *message)
{
	auto text = static_cast<const char *>(message);
	if (level == 0) SPDLOG_WARN("{}", text);
	else if (level == 1) SPDLOG_INFO("{}", text);
	else SPDLOG_ERROR("{}", text);
}
#if __linux__
extern "C" void bpftime_agent_backend_ipc_error(int step, int error)
{
	if (step == 0) SPDLOG_WARN("agent ipc: socket() failed: {}", strerror(error));
	else if (step == 1) SPDLOG_WARN("agent ipc: bind() failed: {}", strerror(error));
	else SPDLOG_WARN("agent ipc: listen() failed: {}", strerror(error));
}
#endif
extern "C" int bpftime_agent_backend_shm_lock()
{
	try {
		agent_shm_lock.emplace(get_global_shm_name(), true);
		return agent_shm_lock->owns_lock() ? 0 : -EAGAIN;
	} catch (...) { return -EIO; }
}
extern "C" void bpftime_agent_backend_shm_unlock() { agent_shm_lock.reset(); }

// Check before loader discovery or Boost mapping, and again under the SHM lock.
extern "C" int bpftime_agent_backend_shm_available()
{
#ifdef __APPLE__
	return bpftime_agent_darwin_shm_ready() ? 0 : -ENOENT;
#else
	int fd = shm_open(get_global_shm_name(), O_RDONLY | O_CLOEXEC, 0);
	if (fd < 0) return -errno;
	struct stat st {};
	int rc = fstat(fd, &st);
	int error = rc < 0 ? errno : 0;
	close(fd);
	// Boost reads its segment header immediately when opening a mapping.
	if (rc < 0) return -error;
	if (st.st_size < static_cast<off_t>(
		    boost::interprocess::managed_shared_memory::segment_manager::get_min_size()))
		return -EINVAL;
	return 0;
#endif
}

extern "C" int bpftime_agent_backend_shm_open(bool frida_injected)
{
	try {
		int rc = bpftime_agent_backend_shm_available();
		if (rc != 0) return rc;
		bpftime_initialize_global_shm(shm_open_type::SHM_OPEN_ONLY);
		auto &config = bpftime_get_runtime_config();
		bpftime_set_probe_read_window_config(config);
		const char *shm_logger = config.get_logger_output_path();
		const auto &bootstrap = get_agent_bootstrap_config();
		const char *env_logger = bootstrap.has_log_output ? bootstrap.log_output : nullptr;
		if (strcmp(shm_logger, "console") != 0 || frida_injected ||
		    (env_logger && strcmp(env_logger, "console") == 0))
			bpftime_set_logger(shm_logger);
		return 0;
	} catch (...) { return -EIO; }
}

// Environment updates belong to the legacy backend, which already allocates.
static void apply_kv_overrides(const char *data)
{
    std::string_view rest(data ? data : "");
    while (!rest.empty()) {
        auto end = rest.find_first_of("; \t");
        auto item = rest.substr(0, end);
        rest = end == rest.npos ? std::string_view{} : rest.substr(end + 1);
        auto eq = item.find('=');
        if (eq == item.npos) continue;
        auto key = item.substr(0, eq), value = item.substr(eq + 1);
        const char *name = key == "cuda_late_ptx_dir" ? "BPFTIME_CUDA_LATE_PTX_DIR" :
            key == "cuda_disable_cuobjdump" ? "BPFTIME_CUDA_DISABLE_CUOBJDUMP" : nullptr;
        if (!name) continue;
        if (value.size() >= 4096) { SPDLOG_WARN("Ignoring oversized CUDA override"); continue; }
        std::array<char, 4096> buf{};
        memcpy(buf.data(), value.data(), value.size());
        setenv(name, buf.data(), 1);
    }
}
extern "C" int bpftime_agent_backend_construct(const char *data)
{
    apply_kv_overrides(data);
	bool constructed = false;
	try {
		ctx_holder.init();
		constructed = true;
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
		auto syscall_impl = std::make_unique<syscall_trace_attach_impl>();
		syscall_impl->set_original_syscall_function(orig_hooker);
		auto *syscall_ptr = syscall_impl.get();
		ctx_holder.ctx.register_attach_impl(
			{ ATTACH_SYSCALL_TRACE, ATTACH_SYSCALL_KPROBE, ATTACH_SYSCALL_KRETPROBE },
			std::move(syscall_impl), make_private_data<syscall_trace_attach_private_data>);
#endif
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
		SPDLOG_INFO("Using the trap (breakpoint) uprobe backend");
		ctx_holder.ctx.register_attach_impl(
			{ ATTACH_UPROBE, ATTACH_URETPROBE, ATTACH_UPROBE_OVERRIDE, ATTACH_UREPLACE },
			std::make_unique<trap::trap_attach_impl>(), make_private_data<uprobe_attach_private_data>);
#elif BPFTIME_HAVE_FRIDA_ATTACH
		ctx_holder.ctx.register_attach_impl(
			{ ATTACH_UPROBE, ATTACH_URETPROBE, ATTACH_UPROBE_OVERRIDE, ATTACH_UREPLACE },
			std::make_unique<frida_attach_impl>(bpftime_get_runtime_config().enable_frida_fuzzy_backtracer),
			make_private_data<uprobe_attach_private_data>);
#else
		SPDLOG_WARN("No uprobe attach backend available");
#endif
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		ctx_holder.ctx.register_attach_impl({ ATTACH_CUDA_PROBE, ATTACH_CUDA_RETPROBE },
			std::make_unique<nv_attach_impl>(), make_private_data<nv_attach_private_data>);
#endif
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
		ctx_holder.ctx.register_attach_impl({ ATTACH_ROCM_PROBE_AND_RETPROBE },
			std::make_unique<rocm_attach_impl>(), make_private_data<rocm_attach_private_data>);
#endif
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
		syscall_ptr->set_to_global();
#endif
		SPDLOG_INFO("Initializing agent..");
		return 0;
	} catch (...) {
		reset_syscall_global();
		if (constructed) ctx_holder.destroy();
		return -EIO;
	}
}
extern "C" void bpftime_agent_backend_destroy() { reset_syscall_global(); ctx_holder.destroy(); }
extern "C" int bpftime_agent_backend_init_handlers(int *failed)
{
	attach_callback_suppression_scope suppression;
	try { return ctx_holder.ctx.init_attach_ctx_from_handlers(bpftime_get_runtime_config(), failed); }
	catch (...) { return -EIO; }
}
extern "C" int bpftime_agent_backend_refresh_handlers(const char *data, int *failed)
{
    apply_kv_overrides(data);
	attach_callback_suppression_scope suppression;
	try {
		(void)ctx_holder.ctx.destroy_all_attach_links();
		ctx_holder.ctx.reset_instantiated_state();
		bpftime_set_probe_read_window_config(bpftime_get_runtime_config());
		int res = ctx_holder.ctx.init_attach_ctx_from_handlers(bpftime_get_runtime_config(), failed);
		if (res != 0) SPDLOG_ERROR("agent_control: init_attach_ctx_from_handlers failed: {}", res);
		return res < 0 ? res : (res != 0 ? -EINVAL : 0);
	} catch (...) { return -EIO; }
}
extern "C" int bpftime_agent_backend_attach_new()
{
	attach_callback_suppression_scope suppression;
	try { return ctx_holder.ctx.attach_uninstantiated_handlers(bpftime_get_runtime_config()); }
	catch (...) { return -EIO; }
}
extern "C" int bpftime_agent_backend_detach()
{
	attach_callback_suppression_scope suppression;
	try {
		SPDLOG_INFO("Detaching..");
		int err = ctx_holder.ctx.destroy_all_attach_links();
		if (err < 0) SPDLOG_ERROR("Unable to detach cleanly: {}", err);
		// Keep the context for a later session: destroying it can block in
		// driver teardown while kernels are still running.
		ctx_holder.ctx.reset_instantiated_state();
		SPDLOG_DEBUG("Detaching done");
		bpftime_logger_flush();
		return err < 0 ? err : 0;
	} catch (...) { return -EIO; }
}
extern "C" void bpftime_agent_backend_attach_result(int failed)
{
    setenv("BPFTIME_USED", "1", 0);
	if (failed > 0) SPDLOG_WARN("Attach finished with {} handler(s) not instantiated", failed);
	else SPDLOG_INFO("Attach successfully");
}
extern "C" void bpftime_agent_backend_reset_syscall() { reset_syscall_global(); }
extern "C" void bpftime_agent_backend_stop_syscall()
{
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
	if (auto *impl = global_syscall_trace_attach_impl.load(std::memory_order_acquire)) impl->dispatch_process_exit();
#endif
	reset_syscall_global();
}
extern "C" void bpftime_agent_backend_syscall_exec()
{
#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
	if (auto *impl = global_syscall_trace_attach_impl.load(std::memory_order_acquire)) impl->dispatch_process_exec();
#endif
}
extern "C" void bpftime_agent_backend_set_suppressed(bool value) { process_attach_callbacks_suppressed.store(value, std::memory_order_release); }
extern "C" bool bpftime_agent_backend_alive_add()
{
	try { return shm_holder.global_shared_memory.add_pid_into_alive_agent_set(getpid()); }
	catch (...) { return false; }
}
extern "C" void bpftime_agent_backend_alive_remove() { shm_holder.global_shared_memory.remove_pid_from_alive_agent_set(getpid()); }
extern "C" bool bpftime_agent_backend_shm_initialized() { return bpftime_global_shm_is_initialized(); }
extern "C" uint64_t bpftime_agent_backend_epoch() { return shm_holder.global_shared_memory.read_epoch_seq(); }

#ifdef __linux__
using dlopen_fn_t = void *(*)(const char *, int);
// glibc resolves bare names through this wrapper's RUNPATH. Search the original
// caller's non-default loader directories first, then leave the rest to glibc.
static void *dlopen_as_caller(dlopen_fn_t real, const char *filename, int flags, const void *caller)
{
	if (!filename || strchr(filename, '/') || (flags & RTLD_NOLOAD)) return real(filename, flags);
	Dl_info info;
	link_map *map = nullptr;
	Dl_serinfo size;
	constexpr size_t cap = 4096;
	if (dladdr1(caller, &info, reinterpret_cast<void **>(&map), RTLD_DL_LINKMAP) == 0 ||
	    !map || dlinfo(map, RTLD_DI_SERINFOSIZE, &size) != 0 ||
	    size.dls_size < sizeof(Dl_serinfo) || size.dls_size > cap)
		return real(filename, flags);
	if (void *handle = real(filename, flags | RTLD_NOLOAD)) return handle;
	(void)dlerror();
	alignas(Dl_serinfo) std::array<char, cap> storage{};
	auto *paths = reinterpret_cast<Dl_serinfo *>(storage.data());
	if (dlinfo(map, RTLD_DI_SERINFOSIZE, paths) != 0 || paths->dls_size > storage.size() ||
	    dlinfo(map, RTLD_DI_SERINFO, paths) != 0)
		return real(filename, flags);
	std::array<char, PATH_MAX> path{};
	for (unsigned i = 0; i < paths->dls_cnt; i++) {
		const auto &entry = paths->dls_serpath[i];
		if ((entry.dls_flags & LA_SER_DEFAULT) || !entry.dls_name) continue;
		int n = snprintf(path.data(), path.size(), "%s/%s", entry.dls_name, filename);
		if (n > 0 && static_cast<size_t>(n) < path.size() && access(path.data(), F_OK) == 0)
			return real(path.data(), flags);
	}
	return real(filename, flags);
}
extern "C" __attribute__((visibility("default"))) void *dlopen(const char *filename, int flags)
{
	const void *caller = __builtin_return_address(0);
	static std::atomic<dlopen_fn_t> real_cache{nullptr};
	dlopen_fn_t real = real_cache.load(std::memory_order_acquire);
	if (!real) {
		real = reinterpret_cast<dlopen_fn_t>(dlsym(RTLD_NEXT, "dlopen"));
		if (!real) return nullptr;
		real_cache.store(real, std::memory_order_release);
	}
	pid_t init_pid = bpftime_agent_init_pid();
	if (init_pid == 0 || getpid() != init_pid)
		return dlopen_as_caller(real, filename, flags, caller);
	int depth_before = agent_loader_reentry_depth;
	agent_loader_scope loader;
	void *handle = dlopen_as_caller(real, filename, flags, caller);
	if (handle && filename && !(flags & RTLD_NOLOAD) && depth_before == 0 &&
	    getpid() == init_pid && bpftime_agent_state() == 2 && bpftime_agent_ctx_ready())
		bpftime_agent_dlopen_attach();
	return handle;
}
#endif

#if __linux__ && BPFTIME_BUILD_WITH_LIBBPF
extern "C" int64_t syscall_callback(int64_t nr, int64_t a1, int64_t a2, int64_t a3,
				    int64_t a4, int64_t a5, int64_t a6,
				    int64_t ip, int64_t sp, int64_t bp)
{
	if (auto *impl = global_syscall_trace_attach_impl.load(std::memory_order_acquire))
		return impl->dispatch_syscall(nr, a1, a2, a3, a4, a5, a6, ip, sp, bp);
	if (orig_hooker) return orig_hooker(nr, a1, a2, a3, a4, a5, a6, ip, sp, bp);
	return -ENOSYS;
}
extern "C" void _bpftime__setup_syscall_trace_callback(syscall_hooker_func_t *hooker)
{
	if (!hooker) return;
	// A rejected transformer process keeps its original hook and logger.
	if (bpftime_agent_backend_should_skip(nullptr)) return;
	orig_hooker = *hooker;
	*hooker = &syscall_callback;
	int resident = 0;
	bpftime_agent_main_with_current_injection("", &resident);
	SPDLOG_INFO("Agent syscall trace setup exiting..");
}
#endif

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
namespace bpftime::vm::compat::llvm { void register_llvm_vm_factory(); }
void **(*original___cudaRegisterFatBinary)(void *) = nullptr;
extern "C" void **__cudaRegisterFatBinary(void *fatbin)
{
	auto orig = try_get_original_func("__cudaRegisterFatBinary", original___cudaRegisterFatBinary);
	if (!orig) return nullptr;
	// Registration can precede the normal LLVM compat constructor.
	bpftime::vm::compat::llvm::register_llvm_vm_factory();
	return orig(fatbin);
}
#endif

#ifdef BPFTIME_ENABLE_ROCM_ATTACH
static bool initialize_rocm_agent() noexcept
{
	injected_with_frida = false;
	if (bpftime_agent_state() == 0) {
		int resident = 0;
		bpftime_agent_main_with_current_injection("", &resident);
	}
	return bpftime_agent_state() == 2;
}
static void finalize_rocm_agent() noexcept { (void)bpftime_agent_perform_detach(); }
extern "C" __attribute__((visibility("default"))) rocprofiler_tool_configure_result_t *
rocprofiler_configure(uint32_t version, const char *, uint32_t, rocprofiler_client_id_t *client)
{
	// Exporting this entry must not start a session for ordinary preloads.
	const char *enabled = getenv("BPFTIME_ROCM_ATTACH");
	if (!enabled || strcmp(enabled, "1") != 0) return nullptr;
	bpftime_agent_backend_install_logger();
	return configure_rocm_profiler(version, client, initialize_rocm_agent, finalize_rocm_agent);
}
#endif
