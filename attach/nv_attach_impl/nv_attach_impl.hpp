#ifndef _BPFTIME_NV_ATTACH_IMPL_HPP
#define _BPFTIME_NV_ATTACH_IMPL_HPP
#include "ebpf_inst.h"
#include "nv_attach_utils.hpp"
#include "ptx_compiler/ptx_compiler.hpp"
#include "ptxpass/core.hpp"
#include <base_attach_impl.hpp>
#include <chrono>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <nvml.h>
#include <cuda.h>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include "nv_attach_fatbin_record.hpp"
#include "nv_elf_introspect.hpp"
#include <tuple>
#include <variant>
#include <vector>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <thread>

namespace bpftime
{
namespace attach
{

using print_config_fn = void (*)(int length, char *out);
using process_input_fn = int (*)(const char *input, int length, char *output);

// dlmopen'd PTX pass plugins (LLVM NVPTX JIT) must be entered from one
// stable OS thread; this worker owns every entry. Callers serialize
// submit(), so a single task slot is enough.
class ptx_worker_thread {
    public:
	ptx_worker_thread() : worker_([this] { run(); })
	{
	}

	void submit(std::function<void()> task)
	{
		std::unique_lock<std::mutex> lock(mutex_);
		cv_.wait(lock, [this] { return stopping_ || !task_; });
		if (stopping_)
			return;
		task_ = std::move(task);
		cv_.notify_all();
		cv_.wait(lock, [this] { return stopping_ || !task_; });
	}

	~ptx_worker_thread()
	{
		{
			std::lock_guard<std::mutex> lock(mutex_);
			stopping_ = true;
			cv_.notify_all();
		}
		worker_.join();
	}

    private:
	void run()
	{
		for (;;) {
			std::function<void()> task;
			{
				std::unique_lock<std::mutex> lock(mutex_);
				cv_.wait(lock,
					 [this] { return stopping_ || task_; });
				if (stopping_)
					return;
				task = std::move(task_);
			}
			task();
			std::lock_guard<std::mutex> done(mutex_);
			task_ = nullptr;
			cv_.notify_all();
		}
	}

	std::thread worker_;
	std::mutex mutex_;
	std::condition_variable cv_;
	std::function<void()> task_;
	bool stopping_ = false;
};

std::string filter_compiled_ptx_for_ebpf_program(std::string input,
						 std::string);

constexpr int ATTACH_CUDA_PROBE = 8;
constexpr int ATTACH_CUDA_RETPROBE = 9;

enum class AttachedToFunction {
	RegisterFatbin,
	RegisterFunction,
	RegisterVariable,
	RegisterFatbinEnd,
	CudaMemcpyToSymbol,
	CudaMemcpyToSymbolAsync
};
struct CUDARuntimeFunctionHookerContext {
	class nv_attach_impl *impl;
	AttachedToFunction to_function;
};

struct nv_attach_entry {
	std::vector<ebpf_inst> instuctions;
	// Kernels to be patched for this attach entry
	std::vector<std::string> kernels;
	// program name for this attach entry
	std::string program_name;
	// pass-based execution fields
	std::map<std::string, std::string> parameters; // arbitrary parameters
						       // for pass
	struct pass_cfg_with_exec_path *config;
};

struct pass_cfg_with_exec_path {
	std::filesystem::path executable_path;
	ptxpass::pass_config::PassConfig pass_config;
	print_config_fn print_config;
	process_input_fn process_input;

	void *handle;

	pass_cfg_with_exec_path(std::filesystem::path path,
				ptxpass::pass_config::PassConfig config,
				print_config_fn print_config,
				process_input_fn process_input, void *handle)
		: executable_path(path), pass_config(config),
		  print_config(print_config), process_input(process_input),
		  handle(handle)
	{
	}

	pass_cfg_with_exec_path(const pass_cfg_with_exec_path &) = delete;
	pass_cfg_with_exec_path &
	operator=(const pass_cfg_with_exec_path &) = delete;
	pass_cfg_with_exec_path(pass_cfg_with_exec_path &&) = default;
	pass_cfg_with_exec_path &
	operator=(pass_cfg_with_exec_path &&) = default;

	~pass_cfg_with_exec_path()
	{
		dlclose(handle);
	}
};

struct nv_attach_hook_state {
	// Active impl instance used by global Frida replace hooks.
	std::atomic<class nv_attach_impl *> active_impl{ nullptr };
	// Original function pointers captured by gum_interceptor_replace.
	std::atomic<void *> orig_cuda_launch_kernel{ nullptr };
	std::atomic<void *> orig_cuda_launch_kernel_ptsz{ nullptr };
	std::atomic<void *> orig_cu_launch_kernel{ nullptr };
	std::atomic<void *> orig_cu_graph_add_kernel_node_v1{ nullptr };
	std::atomic<void *> orig_cu_graph_add_kernel_node_v2{ nullptr };
	std::atomic<void *> orig_cu_graph_exec_kernel_node_set_params_v1{ nullptr };
	std::atomic<void *> orig_cu_graph_exec_kernel_node_set_params_v2{ nullptr };
	std::atomic<void *> orig_cu_graph_kernel_node_set_params_v1{ nullptr };
	std::atomic<void *> orig_cu_graph_kernel_node_set_params_v2{ nullptr };
	std::atomic<void *> orig_cuda_memcpy_from_symbol{ nullptr };
	std::atomic<void *> orig_cuda_memcpy_from_symbol_async{ nullptr };

	// Whether Frida replace hooks have been installed in this process.
	std::atomic<bool> replacements_installed{ false };
};

nv_attach_hook_state &nv_attach_get_hook_state();
void nv_attach_set_active_impl(class nv_attach_impl *impl);
class nv_attach_impl *nv_attach_get_active_impl();

// Attach implementation of syscall trace
// It provides a callback to receive original syscall calls, and dispatch the
// concrete stuff to individual callbacks
class nv_attach_impl final : public base_attach_impl {
    public:
	int detach_by_id(int id) override;
	int create_attach_with_ebpf_callback(
		ebpf_run_callback &&cb, const attach_private_data &private_data,
		int attach_type) override;
	nv_attach_impl(const nv_attach_impl &) = delete;
	nv_attach_impl &operator=(const nv_attach_impl &) = delete;
	nv_attach_impl();
	virtual ~nv_attach_impl();
	std::optional<std::map<std::string, std::tuple<std::string, bool>>>
		hack_fatbin(std::map<std::string, std::string>);
	std::map<std::string, std::string>
	extract_ptxs(std::vector<uint8_t> &&);
	void mirror_cuda_memcpy_to_symbol(const void *symbol, const void *src,
					  size_t count, size_t offset,
					  cudaMemcpyKind kind,
					  cudaStream_t stream, bool async);

	int find_attach_entry_by_program_name(const char *name) const;
	int run_attach_entry_on_gpu(int attach_id, int run_count = 1,
				    int grid_dim_x = 1, int grid_dim_y = 1,
				    int grid_dim_z = 1, int block_dim_x = 1,
				    int block_dim_y = 1, int block_dim_z = 1);
	void record_patched_kernel_function(const std::string &kernel_name,
					    CUfunction function);
	std::optional<CUfunction>
	find_patched_kernel_function(const std::string &kernel_name);
	std::optional<variable_info>
	resolve_patched_global_symbol(const void *symbol);
	void record_patched_launch(cudaStream_t stream);
	void record_original_cufunction_name(CUfunction function,
					     const std::string &kernel_name);
	std::optional<std::string>
	find_original_kernel_name(CUfunction function) const;
	void bootstrap_existing_fatbins_once();
	void start_late_bootstrap_async();
	bool is_late_bootstrap_done() const noexcept
	{
		return late_bootstrap_done.load(std::memory_order_acquire);
	}
	std::optional<std::string> resolve_host_function_symbol(void *addr);
	// Whether nv_attach is currently enabled (can be disabled by detach).
	bool is_enabled() const noexcept;
	std::shared_lock<std::shared_mutex> try_lock_patched_state() const
	{
		return std::shared_lock(patched_state_mutex, std::try_to_lock);
	}
	std::vector<std::unique_ptr<fatbin_record>> fatbin_records;
	std::size_t late_bootstrap_generation = 0;
	fatbin_record *current_fatbin = nullptr;
	std::map<void *, fatbin_record *> symbol_address_to_fatbin;
	uintptr_t shared_mem_ptr;
	std::optional<std::vector<MapBasicInfo>> map_basic_info;
	void *ptx_compiler_dl_handle = nullptr;
	nv_attach_impl_ptx_compiler_handler ptx_compiler;
	/// SHA256 of PTX -> ELF
	std::shared_ptr<std::map<std::string, std::vector<uint8_t>>> ptx_pool;
	std::mutex ptx_cache_mutex;

    private:
	struct exclusive_patched_state_lock final {
		std::unique_lock<std::shared_mutex> state_guard;
		explicit exclusive_patched_state_lock(nv_attach_impl &impl)
			: state_guard(impl.patched_state_mutex, std::defer_lock)
		{
			const bool was_enabled = impl.is_enabled();
			impl.enabled.store(false, std::memory_order_release);
			state_guard.lock();
			impl.enabled.store(was_enabled,
					   std::memory_order_release);
		}
	};
	std::optional<variable_info>
	find_patched_global(const std::string &symbol_name);
	template <typename T, typename LookupFn>
	std::optional<T> resolve_unique_active_symbol(const std::string &name,
						      const char *desc,
						      LookupFn &&lookup);
	void wait_for_patched_launch_events(std::chrono::milliseconds timeout);
	void clear_patched_state_for_next_session();

	bool bootstrap_existing_fatbins();
	std::vector<fatbin_record *> active_fatbin_records();
	void reset_late_bootstrap_state_for_next_attach();
	void build_host_symbol_cache_once();

	void *frida_interceptor;
	void *frida_listener;
	std::vector<std::unique_ptr<CUDARuntimeFunctionHookerContext>>
		hooker_contexts;
	mutable std::shared_mutex patched_state_mutex;
	mutable std::mutex hook_entries_mutex;
	std::map<int, nv_attach_entry> hook_entries;
	// discovered pass definitions
	std::vector<std::unique_ptr<pass_cfg_with_exec_path>>
		pass_configurations;
	std::unique_ptr<ptx_worker_thread> ptx_pass_worker;
	std::mutex worker_lifecycle_mutex;
	std::map<std::string, ptxpass::runtime_response::RuntimeResponse>
		patch_cache;
	std::mutex patch_cache_mutex;
	mutable std::mutex cuda_symbol_map_mutex;
	std::unordered_map<CUcontext,
			   std::unordered_map<std::string, CUfunction>>
		patched_kernel_by_context;
	std::unordered_map<CUfunction, std::string> kernel_name_by_cufunction;

	std::atomic<bool> enabled{ true };
	std::atomic<bool> late_bootstrap_started{ false };
	std::atomic<bool> late_bootstrap_done{ false };
	std::mutex late_bootstrap_mutex;
	std::once_flag host_symbol_cache_once;
	std::vector<elf_introspect::symbol_range> host_symbol_ranges;

		mutable std::mutex patched_global_cache_mutex;
		std::unordered_map<
			CUcontext,
			std::unordered_map<std::string,
					   std::pair<CUdeviceptr, size_t>>>
			patched_global_by_context;

		mutable std::mutex launch_event_mutex;
		std::map<std::pair<CUcontext, CUstream>, CUevent>
			pending_launch_events;
	};

// Returns (program name, kernel) for every kernel named by an attach entry
// that is not in `patched_kernels`, i.e. no PTX pass instrumented it.
std::vector<std::pair<std::string, std::string>>
find_unpatched_probe_kernels(const std::map<int, nv_attach_entry> &entries,
			     const std::set<std::string> &patched_kernels);

} // namespace attach
} // namespace bpftime
#endif /* _BPFTIME_NV_ATTACH_IMPL_HPP */
