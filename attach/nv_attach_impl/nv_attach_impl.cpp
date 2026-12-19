#include "nv_attach_impl.hpp"
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "ebpf_inst.h"
#include "frida-gum.h"

#include "nvPTXCompiler.h"
#include "nv_attach_private_data.hpp"
#include "nv_attach_utils.hpp"
#include "ptx_compiler/ptx_compiler.hpp"
#include "nv_elf_introspect.hpp"
// #include "spdlog/common.h"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <asm/unistd.h> // For architecture-specific syscall numbers
#include <chrono>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <cstdint>
#include <cerrno>
#include <cuda.h>
#include <cuda_runtime.h>
#include <fatbinary_section.h>
#include <dlfcn.h>
#include <filesystem>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <fcntl.h>
#include <sys/ptrace.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/user.h>
#include <sys/uio.h>
#include <spawn.h>
#include <link.h>
#include <tuple>
#include <unistd.h>
#include <variant>
#include <vector>
#include <atomic>
#include <optional>
#include <regex>
#include <thread>
#include "ptxpass/core.hpp"
#include "ptx_pass_config.h"

extern "C" char **environ;

using namespace bpftime;
using namespace attach;

namespace bpftime::attach
{
namespace
{
struct nv_attach_hook_state_holder {
	std::once_flag init_once;
	std::optional<nv_attach_hook_state> state;
};

static nv_attach_hook_state_holder g_nv_attach_hook_state_holder{};
} // namespace

nv_attach_hook_state &nv_attach_get_hook_state()
{
	std::call_once(g_nv_attach_hook_state_holder.init_once, []() {
		g_nv_attach_hook_state_holder.state.emplace();
	});
	return *g_nv_attach_hook_state_holder.state;
}

void nv_attach_set_active_impl(nv_attach_impl *impl)
{
	auto &state = nv_attach_get_hook_state();
	state.active_impl.store(impl, std::memory_order_release);
}

nv_attach_impl *nv_attach_get_active_impl()
{
	auto &state = nv_attach_get_hook_state();
	return state.active_impl.load(std::memory_order_acquire);
}
} // namespace bpftime::attach

static std::vector<std::filesystem::path> split_by_colon(const std::string &str)
{
	std::vector<std::filesystem::path> result;
	std::string_view sv(str);
	size_t pos = 0;
	while (pos <= sv.size()) {
		size_t end = sv.find(':', pos);
		if (end == std::string_view::npos)
			end = sv.size();
		auto item = sv.substr(pos, end - pos);
		if (!item.empty())
			result.emplace_back(std::string(item));
		pos = end + 1;
	}
	return result;
}

static std::vector<std::string>
collect_ptx_entry_functions(const std::map<std::string, std::string> &all_ptx)
{
	static const std::regex kernel_entry(
		R"((?:\.visible\s+)?\.entry\s+([A-Za-z_.$][A-Za-z0-9_.$]*)\s*\()");
	std::set<std::string> entries;
	for (const auto &[_, ptx] : all_ptx) {
		for (std::sregex_iterator
			     it(ptx.begin(), ptx.end(), kernel_entry),
		     end;
		     it != end; ++it) {
			entries.insert((*it)[1].str());
		}
	}
	return std::vector<std::string>(entries.begin(), entries.end());
}

#define CUDA_DRIVER_CHECK_NO_EXCEPTION(expr, message)                          \
	do {                                                                   \
		if (auto err = expr; err != CUDA_SUCCESS) {                    \
			SPDLOG_ERROR("{}: {}", message, (int)err);             \
		}                                                              \
	} while (false)

extern GType cuda_runtime_function_hooker_get_type();

int nv_attach_impl::detach_by_id(int id)
{
	exclusive_patched_state_lock state_guard(*this);
	bool last_entry = false;
	{
		std::lock_guard<std::mutex> guard(hook_entries_mutex);
		auto itr = hook_entries.find(id);
		if (itr == hook_entries.end()) {
			SPDLOG_WARN("nv_attach_impl: detach unknown id {}", id);
			return -ENOENT;
		}
		hook_entries.erase(itr);
		last_entry = hook_entries.empty();
	}
	if (last_entry) {
		enabled.store(false, std::memory_order_release);
		SPDLOG_INFO(
			"nv_attach_impl: last entry detached; disabling CUDA launch replacement");
		// Wait for in-flight patched kernels to complete before the
		// loader exits and tears down CUDA IPC buffers.
		wait_for_patched_launch_events(std::chrono::seconds(2));
		clear_patched_state_for_next_session();
		reset_late_bootstrap_state_for_next_attach();
	} else {
		SPDLOG_INFO("nv_attach_impl: detached id {}", id);
	}
	return 0;
}

int nv_attach_impl::create_attach_with_ebpf_callback(
	ebpf_run_callback &&cb, const attach_private_data &private_data,
	int attach_type)
{
	(void)cb;
	if (!frida_interceptor || !frida_listener || !ptx_compiler.create) {
		SPDLOG_ERROR("nv_attach_impl is not initialized");
		return -ENODEV;
	}
	const auto *data =
		dynamic_cast<const nv_attach_private_data *>(&private_data);
	if (data == nullptr || !data->comm_shared_mem ||
	    data->instructions.empty()) {
		SPDLOG_ERROR(
			"Incomplete CUDA attach data");
		return -EINVAL;
	}

	const auto *func_name_ptr =
		std::get_if<std::string>(&data->code_addr_or_func_name);
	if (func_name_ptr == nullptr) {
		SPDLOG_ERROR(
			"code_addr_or_func_name does not hold a string value");
		return -EINVAL;
	}
	const auto &func_name = *func_name_ptr;
	std::string attach_point_name;
	if (attach_type == ATTACH_CUDA_PROBE) {
		attach_point_name = "kprobe/" + func_name;
	} else if (attach_type == ATTACH_CUDA_RETPROBE) {
		attach_point_name = "kretprobe/" + func_name;
	} else {
		attach_point_name = func_name;
	}
	struct pass_cfg_with_exec_path *matched = nullptr;
	for (const auto &pd : this->pass_configurations) {
		if (pd->pass_config.attach_type != attach_type)
			continue;
		ptxpass::AttachPointMatcher matcher(
			pd->pass_config.attach_points);

		if (matcher.matches(attach_point_name)) {
			matched = pd.get();
			break; // pass_definitions is sorted deterministically
			       // by executable
		}
	}
	if (matched) {
		exclusive_patched_state_lock state_guard(*this);
		auto id = this->allocate_id();
		nv_attach_entry entry;
		entry.instuctions = data->instructions;
		entry.kernels = data->func_names;
		entry.program_name = data->program_name;
		entry.config = matched;

		{
			std::lock_guard<std::mutex> guard(hook_entries_mutex);
			hook_entries[id] = std::move(entry);
			enabled.store(true, std::memory_order_release);
		}
		// Late bootstrap may have already patched/loaded modules for earlier
		// hooks (e.g. kprobe). If a new hook is added afterwards (e.g.
		// kretprobe), we must rerun bootstrap so the new pass is applied to
		// existing fatbins as well.
		if (late_bootstrap_done.load(std::memory_order_acquire)) {
			SPDLOG_INFO(
				"nv_attach_impl: new hook added after bootstrap; rerunning late bootstrap");
			// Drop the previous bootstrap's module set so the rerun doesn't
			// leave two sets with split device-global addresses.
			clear_patched_state_for_next_session();
			reset_late_bootstrap_state_for_next_attach();
		}
		this->map_basic_info = data->map_basic_info;
		if (this->shared_mem_ptr != data->comm_shared_mem) {
			this->shared_mem_ptr = data->comm_shared_mem;
			SPDLOG_INFO("Cached shared_mem_ptr at {:x}",
				    (uintptr_t)this->shared_mem_ptr);
		}
		SPDLOG_INFO("Recorded pass {} for func {}",
			    matched->executable_path.c_str(), func_name);
		start_late_bootstrap_async();
		return id;
	}
	// No matched definition: do not create generic entry; require explicit
	// pass definition to avoid ambiguous instrumentation.
	SPDLOG_WARN(
		"No pass definition matched for function {}, attach_type {}. Skipping.",
		attach_point_name, attach_type);
	return -1;
}

extern "C" {
cudaError_t cuda_runtime_function__cudaLaunchKernel(const void *func,
						    dim3 gridDim, dim3 blockDim,
						    void **args,
						    size_t sharedMem,
						    cudaStream_t stream);
cudaError_t cuda_runtime_function__cudaLaunchKernel_ptsz(
	const void *func, dim3 gridDim, dim3 blockDim, void **args,
	size_t sharedMem, cudaStream_t stream);
CUresult cuda_driver_function__cuLaunchKernel(
	CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
	unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
	unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream,
	void **kernelParams, void **extra);
CUresult cuda_driver_function__cuGraphAddKernelNode_v1(
	CUgraphNode *phGraphNode, CUgraph hGraph,
	const CUgraphNode *dependencies, size_t numDependencies,
	const CUDA_KERNEL_NODE_PARAMS_v1 *nodeParams);
CUresult cuda_driver_function__cuGraphAddKernelNode_v2(
	CUgraphNode *phGraphNode, CUgraph hGraph,
	const CUgraphNode *dependencies, size_t numDependencies,
	const CUDA_KERNEL_NODE_PARAMS_v2 *nodeParams);
CUresult cuda_driver_function__cuGraphExecKernelNodeSetParams_v1(
	CUgraphExec hGraphExec, CUgraphNode hNode,
	const CUDA_KERNEL_NODE_PARAMS_v1 *nodeParams);
CUresult cuda_driver_function__cuGraphExecKernelNodeSetParams_v2(
	CUgraphExec hGraphExec, CUgraphNode hNode,
	const CUDA_KERNEL_NODE_PARAMS_v2 *nodeParams);
CUresult cuda_driver_function__cuGraphKernelNodeSetParams_v1(
	CUgraphNode hNode, const CUDA_KERNEL_NODE_PARAMS_v1 *nodeParams);
CUresult cuda_driver_function__cuGraphKernelNodeSetParams_v2(
	CUgraphNode hNode, const CUDA_KERNEL_NODE_PARAMS_v2 *nodeParams);
cudaError_t cuda_runtime_function__cudaMemcpyFromSymbol(
	void *dst, const void *symbol, size_t count, size_t offset = 0,
	cudaMemcpyKind kind = cudaMemcpyDeviceToHost);
cudaError_t cuda_runtime_function__cudaMemcpyFromSymbolAsync(
	void *dst, const void *symbol, size_t count, size_t offset,
	cudaMemcpyKind kind, cudaStream_t stream = 0);
}

nv_attach_impl::nv_attach_impl()
{
	SPDLOG_INFO("Starting nv_attach_impl");
	// Ensure CUDA driver library is loaded before we attempt to hook driver
	// APIs such as cuGraph*.
	{
		void *handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
		if (handle == nullptr) {
			SPDLOG_DEBUG("dlopen(libcuda.so.1) failed: {}",
				     dlerror());
		}
	}
	this->ptx_pool =
		std::make_shared<std::map<std::string, std::vector<uint8_t>>>();

	this->shared_mem_ptr = 0;
	this->frida_interceptor = nullptr;
	this->frida_listener = nullptr;
	this->ptx_compiler = {};
	gum_init_embedded();
	auto interceptor = gum_interceptor_obtain();
	if (interceptor == nullptr) {
		SPDLOG_ERROR("Failed to obtain Frida interceptor");
		enabled.store(false, std::memory_order_release);
		return;
	}
	auto listener =
		g_object_new(cuda_runtime_function_hooker_get_type(), nullptr);
	if (listener == nullptr) {
		SPDLOG_ERROR("Failed to create Frida listener");
		enabled.store(false, std::memory_order_release);
		return;
	}
	this->frida_interceptor = interceptor;
	this->frida_listener = listener;

	auto &hook_state = nv_attach_get_hook_state();
	hook_state.replacements_installed.store(false,
						std::memory_order_release);

	bool transaction_open = false;
	auto cleanup_on_failure = [&]() {
		enabled.store(false, std::memory_order_release);
		if (ptx_pass_worker) {
			ptx_pass_worker.reset();
		}
		if (nv_attach_get_active_impl() == this)
			nv_attach_set_active_impl(nullptr);
		if (transaction_open) {
			gum_interceptor_end_transaction(interceptor);
			transaction_open = false;
		}
		gum_interceptor_begin_transaction(interceptor);
		gum_interceptor_detach(interceptor,
				       (GumInvocationListener *)listener);
		gum_interceptor_end_transaction(interceptor);
		g_object_unref(listener);
		frida_listener = nullptr;
		frida_interceptor = nullptr;
	};
	gum_interceptor_begin_transaction(interceptor);
	transaction_open = true;

	auto register_hook = [&](AttachedToFunction func, void *addr) -> bool {
		if (addr == nullptr) {
			SPDLOG_WARN(
				"Skipping hook registration for function {} - symbol not found",
				(int)func);
			return true;
		}
		auto ctx = std::make_unique<CUDARuntimeFunctionHookerContext>();
		ctx->to_function = func;
		ctx->impl = this;
		auto ctx_ptr = ctx.get();
		this->hooker_contexts.push_back(std::move(ctx));
		GumAttachOptions options = {};
		options.listener_function_data = ctx_ptr;
		if (auto result = gum_interceptor_attach(
			    interceptor, (gpointer)addr,
			    (GumInvocationListener *)listener, &options);
		    result != GUM_ATTACH_OK) {
			SPDLOG_ERROR(
				"Unable to attach to CUDA functions: func={}, err={}",
				(int)func, (int)result);
			return false;
		}
		return true;
	};
	auto replace_hook_once = [&](const char *symbol_name,
				     gpointer replacement,
				     std::atomic<void *> &original_slot) {
		void *addr = GSIZE_TO_POINTER(
			gum_module_find_global_export_by_name(symbol_name));
		if (addr == nullptr) {
			SPDLOG_DEBUG(
				"Skipping replace hook for {} - symbol not found",
				symbol_name);
			return;
		}
		if (original_slot.load(std::memory_order_acquire) != nullptr) {
			return;
		}
		gpointer original_tmp = nullptr;
		GumReplaceOptions options = {};
		options.replacement_data = &hook_state;
		auto err = gum_interceptor_replace(interceptor, addr,
						   replacement,
						   (gpointer *)&original_tmp,
						   &options);
		if (err == GUM_REPLACE_OK) {
			original_slot.store(original_tmp,
					    std::memory_order_release);
			return;
		}
		SPDLOG_ERROR("Unable to replace {}: {}", symbol_name, (int)err);
	};

	if (!register_hook(AttachedToFunction::RegisterFatbin,
			   dlsym(RTLD_NEXT, "__cudaRegisterFatBinary")) ||
	    !register_hook(AttachedToFunction::RegisterFunction,
			   GSIZE_TO_POINTER(
				   gum_module_find_global_export_by_name(
					   "__cudaRegisterFunction"))) ||
	    !register_hook(AttachedToFunction::RegisterVariable,
			   GSIZE_TO_POINTER(
				   gum_module_find_global_export_by_name(
					   "__cudaRegisterVar"))) ||
	    !register_hook(AttachedToFunction::RegisterFatbinEnd,
			   GSIZE_TO_POINTER(
				   gum_module_find_global_export_by_name(
					   "__cudaRegisterFatBinaryEnd"))) ||
	    !register_hook(AttachedToFunction::CudaMemcpyToSymbol,
			   GSIZE_TO_POINTER(
				   gum_module_find_global_export_by_name(
					   "cudaMemcpyToSymbol"))) ||
	    !register_hook(AttachedToFunction::CudaMemcpyToSymbolAsync,
			   GSIZE_TO_POINTER(
				   gum_module_find_global_export_by_name(
					   "cudaMemcpyToSymbolAsync")))) {
		cleanup_on_failure();
		return;
	}
	replace_hook_once("cudaLaunchKernel",
			  (gpointer)&cuda_runtime_function__cudaLaunchKernel,
			  hook_state.orig_cuda_launch_kernel);
	replace_hook_once(
		"cudaLaunchKernel_ptsz",
		(gpointer)&cuda_runtime_function__cudaLaunchKernel_ptsz,
		hook_state.orig_cuda_launch_kernel_ptsz);
	replace_hook_once("cuLaunchKernel",
			  (gpointer)&cuda_driver_function__cuLaunchKernel,
			  hook_state.orig_cu_launch_kernel);
	replace_hook_once(
		"cuGraphAddKernelNode",
		(gpointer)&cuda_driver_function__cuGraphAddKernelNode_v1,
		hook_state.orig_cu_graph_add_kernel_node_v1);
	replace_hook_once(
		"cuGraphAddKernelNode_v2",
		(gpointer)&cuda_driver_function__cuGraphAddKernelNode_v2,
		hook_state.orig_cu_graph_add_kernel_node_v2);
	replace_hook_once(
		"cuGraphExecKernelNodeSetParams",
		(gpointer)&cuda_driver_function__cuGraphExecKernelNodeSetParams_v1,
		hook_state.orig_cu_graph_exec_kernel_node_set_params_v1);
	replace_hook_once(
		"cuGraphExecKernelNodeSetParams_v2",
		(gpointer)&cuda_driver_function__cuGraphExecKernelNodeSetParams_v2,
		hook_state.orig_cu_graph_exec_kernel_node_set_params_v2);
	replace_hook_once(
		"cuGraphKernelNodeSetParams",
		(gpointer)&cuda_driver_function__cuGraphKernelNodeSetParams_v1,
		hook_state.orig_cu_graph_kernel_node_set_params_v1);
	replace_hook_once(
		"cuGraphKernelNodeSetParams_v2",
		(gpointer)&cuda_driver_function__cuGraphKernelNodeSetParams_v2,
		hook_state.orig_cu_graph_kernel_node_set_params_v2);
	replace_hook_once(
		"cudaMemcpyFromSymbol",
		(gpointer)&cuda_runtime_function__cudaMemcpyFromSymbol,
		hook_state.orig_cuda_memcpy_from_symbol);
	replace_hook_once(
		"cudaMemcpyFromSymbolAsync",
		(gpointer)&cuda_runtime_function__cudaMemcpyFromSymbolAsync,
		hook_state.orig_cuda_memcpy_from_symbol_async);
	gum_interceptor_end_transaction(interceptor);
	transaction_open = false;

	hook_state.replacements_installed.store(true,
						std::memory_order_release);

	static const char *ptx_pass_libraries = DEFAULT_PTX_PASS_EXECUTABLE;
	std::vector<std::filesystem::path> pass_libraries;
	{
		const char *provided_libraries =
			getenv("BPFTIME_PTXPASS_LIBRARIES");
		if (provided_libraries && strlen(provided_libraries) > 0) {
			ptx_pass_libraries = provided_libraries;
			SPDLOG_INFO(
				"Parsing user provided (by BPFTIME_PTXPASS_LIBRARIES) libraries: {}",
				provided_libraries);
		} else {
			SPDLOG_INFO("Parsing bundled libraries: {}",
				    ptx_pass_libraries);
		}
	}
	// Create the worker before any dlmopen so every plugin entry runs on
	// this one stable thread for the namespace's whole lifetime.
	ptx_pass_worker = std::make_unique<ptx_worker_thread>();
	auto paths = split_by_colon(ptx_pass_libraries);
	ptx_pass_worker->submit([this, paths]() {
		for (const auto &path : paths) {
			SPDLOG_INFO("Found path: {}, executing..",
				    path.c_str());
			void *handle = dlmopen(LM_ID_NEWLM, path.c_str(),
					       RTLD_NOW | RTLD_LOCAL);
			if (!handle) {
				SPDLOG_ERROR(
					"Unable to load dynamic library of pass {}: {}",
					path.c_str(), dlerror());
				continue;
			}
			auto print_config =
				(print_config_fn)dlsym(handle, "print_config");
			if (!print_config) {
				SPDLOG_ERROR(
					"Symbol print_config not found in {}",
					path.c_str());
				dlclose(handle);
				continue;
			}
			auto process_input = (process_input_fn)dlsym(
				handle, "process_input");
			if (!process_input) {
				SPDLOG_ERROR(
					"Symbol process_input not found in {}",
					path.c_str());
				dlclose(handle);
				continue;
			}
			std::vector<char> buf(10 << 20);
			buf[0] = '\0';
			print_config(buf.size(), buf.data());

			nlohmann::json json;
			auto parsed_cfg =
				ptxpass::parse_pass_config_from_string(
					buf.data(), &json);
			if (!parsed_cfg) {
				SPDLOG_ERROR("Invalid pass config JSON from {}",
					     path.c_str());
				dlclose(handle);
				continue;
			}
			SPDLOG_INFO("Retrived config of {}", path.c_str());
			SPDLOG_DEBUG("Config {}", json.dump(4));
			this->pass_configurations.emplace_back(
				std::make_unique<pass_cfg_with_exec_path>(
					path, *parsed_cfg, print_config,
					process_input, handle));
		}
	});
	{
		const char *provided_compiler_lib =
			getenv("BPFTIME_PTX_COMPILER_LIB");
		const char *compiler_lib =
			(provided_compiler_lib &&
			 strlen(provided_compiler_lib) > 0)
				? provided_compiler_lib
				: DEFAULT_PTX_COMPILER_SHARED_LIB;
		if (provided_compiler_lib &&
		    strlen(provided_compiler_lib) > 0) {
			SPDLOG_INFO(
				"Using user provided (by BPFTIME_PTX_COMPILER_LIB) PTX compiler library: {}",
				compiler_lib);
		}
		auto compiler = load_nv_attach_impl_ptx_compiler(
			compiler_lib, this->ptx_compiler_dl_handle);
		if (!compiler) {
			SPDLOG_ERROR("Unable to load PTX compiler: {}",
				     compiler_lib);
			cleanup_on_failure();
			return;
		}
		this->ptx_compiler = *compiler;
	}
	nv_attach_set_active_impl(this);
}

nv_attach_impl::~nv_attach_impl()
{
	// Join the worker before pass_configurations dlcloses the plugin
	// handles; the lifecycle lock blocks hack_fatbin during teardown.
	std::lock_guard<std::mutex> lifecycle_lock(worker_lifecycle_mutex);
	ptx_pass_worker.reset();
	if (nv_attach_get_active_impl() == this)
		nv_attach_set_active_impl(nullptr);

	if (frida_interceptor != nullptr) {
		auto interceptor = (GumInterceptor *)frida_interceptor;
		gum_interceptor_begin_transaction(interceptor);

		if (frida_listener != nullptr) {
			gum_interceptor_detach(
				interceptor,
				(GumInvocationListener *)frida_listener);
		}

		gum_interceptor_end_transaction(interceptor);
	}

	if (frida_listener) {
		g_object_unref(frida_listener);
		frida_listener = nullptr;
	}
	if (ptx_compiler_dl_handle) {
		dlclose(ptx_compiler_dl_handle);
	}
}

void nv_attach_impl::record_patched_kernel_function(
	const std::string &kernel_name, CUfunction function)
{
	if (kernel_name.empty() || function == nullptr)
		return;
	CUcontext context = nullptr;
	if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
		return;
	std::lock_guard<std::mutex> guard(cuda_symbol_map_mutex);
	patched_kernel_by_context[context][kernel_name] = function;
}

template <typename T, typename LookupFn>
std::optional<T> nv_attach_impl::resolve_unique_active_symbol(
	const std::string &name, const char *desc, LookupFn &&lookup)
{
	std::lock_guard<std::mutex> records_guard(late_bootstrap_mutex);
	std::optional<T> resolved;
	for (auto *record : active_fatbin_records()) {
		auto info = lookup(*record);
		if (!info)
			continue;
		if (resolved) {
			SPDLOG_WARN("Ambiguous late-attach {} {}", desc, name);
			return std::nullopt;
		}
		resolved = std::move(info);
	}
	return resolved;
}

std::optional<CUfunction>
nv_attach_impl::find_patched_kernel_function(const std::string &kernel_name)
{
	if (kernel_name.empty())
		return std::nullopt;
	CUcontext context = nullptr;
	if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
		return std::nullopt;
	{
		std::lock_guard<std::mutex> guard(cuda_symbol_map_mutex);
		auto cit = patched_kernel_by_context.find(context);
		if (cit != patched_kernel_by_context.end()) {
			auto fit = cit->second.find(kernel_name);
			if (fit != cit->second.end())
				return fit->second;
		}
	}
	auto resolved = resolve_unique_active_symbol<CUfunction>(
		kernel_name, "kernel", [&](fatbin_record &rec) {
			return rec.find_function_info(*this, kernel_name);
		});
	if (!resolved)
		return std::nullopt;
	record_patched_kernel_function(kernel_name, *resolved);
	record_original_cufunction_name(*resolved, kernel_name);
	return resolved;
}

std::optional<variable_info>
nv_attach_impl::find_patched_global(const std::string &symbol_name)
{
	CUcontext context = nullptr;
	if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
		return std::nullopt;
	{
		std::lock_guard<std::mutex> guard(patched_global_cache_mutex);
		auto cit = patched_global_by_context.find(context);
		if (cit != patched_global_by_context.end()) {
			if (auto it = cit->second.find(symbol_name);
			    it != cit->second.end()) {
				return variable_info{ symbol_name,
						      it->second.first,
						      it->second.second };
			}
		}
	}
	auto resolved = resolve_unique_active_symbol<variable_info>(
		symbol_name, "global", [&](fatbin_record &rec) {
			return rec.find_variable_info(*this, symbol_name);
		});
	if (resolved) {
		std::lock_guard<std::mutex> guard(patched_global_cache_mutex);
		patched_global_by_context[context][symbol_name] = {
			resolved->ptr, resolved->size
		};
	}
	return resolved;
}

std::optional<variable_info>
nv_attach_impl::resolve_patched_global_symbol(const void *symbol)
{
	bootstrap_existing_fatbins_once();
	if (auto record_itr = symbol_address_to_fatbin.find((void *)symbol);
	    record_itr != symbol_address_to_fatbin.end()) {
		if (auto info = record_itr->second->find_variable_info(
			    *this, (void *)symbol);
		    info)
			return info;
	}
	auto name = resolve_host_function_symbol((void *)symbol);
	if (!name)
		return std::nullopt;
	if (auto info = find_patched_global(*name); info)
		return info;
	std::string demangled = demangle_symbol(name->c_str());
	if (!demangled.empty() && demangled != *name)
		return find_patched_global(demangled);
	return std::nullopt;
}

void nv_attach_impl::record_original_cufunction_name(
	CUfunction function, const std::string &kernel_name)
{
	if (function == nullptr || kernel_name.empty())
		return;
	std::lock_guard<std::mutex> guard(cuda_symbol_map_mutex);
	auto itr = kernel_name_by_cufunction.find(function);
	if (itr == kernel_name_by_cufunction.end()) {
		kernel_name_by_cufunction.emplace(function, kernel_name);
		return;
	}
	if (itr->second != kernel_name)
		itr->second = kernel_name;
}

std::optional<std::string>
nv_attach_impl::find_original_kernel_name(CUfunction function) const
{
	if (function == nullptr)
		return std::nullopt;
	std::lock_guard<std::mutex> guard(cuda_symbol_map_mutex);
	auto itr = kernel_name_by_cufunction.find(function);
	if (itr == kernel_name_by_cufunction.end())
		return std::nullopt;
	return itr->second;
}

std::map<std::string, std::string>
nv_attach_impl::extract_ptxs(std::vector<uint8_t> &&data_vec)
{
	std::map<std::string, std::string> all_ptx;

	// Dynamic attach path: prefer externally extracted PTX files to avoid
	// spawning processes (cuobjdump) inside an already-CUDA-initialized
	// target, which is fragile and can crash.
	if (const char *dir = getenv("BPFTIME_CUDA_LATE_PTX_DIR");
	    dir && dir[0] != '\0') {
		std::error_code ec;
		std::filesystem::path p(dir);
		if (std::filesystem::exists(p, ec) &&
		    std::filesystem::is_directory(p, ec)) {
			for (const auto &entry :
			     std::filesystem::directory_iterator(p, ec)) {
				if (ec)
					break;
				std::error_code f_ec;
				if (!entry.is_regular_file(f_ec) || f_ec)
					continue;
				if (!entry.path().string().ends_with(".ptx"))
					continue;
				std::ifstream ifs(entry.path());
				if (!ifs.is_open())
					continue;
				std::stringstream buffer;
				buffer << ifs.rdbuf();
				all_ptx[entry.path().filename()] = buffer.str();
			}
			SPDLOG_INFO(
				"Using externally extracted PTX dir {} ({} file(s))",
				p.c_str(), all_ptx.size());
			return all_ptx;
		}
		SPDLOG_WARN(
			"BPFTIME_CUDA_LATE_PTX_DIR={} is not a directory; falling back to cuobjdump",
			dir);
	}

	if (const char *dis = getenv("BPFTIME_CUDA_DISABLE_CUOBJDUMP");
	    dis && dis[0] == '1') {
		SPDLOG_WARN(
			"Skipping cuobjdump-based PTX extraction because BPFTIME_CUDA_DISABLE_CUOBJDUMP=1");
		return all_ptx;
	}

	char tmp_dir[] = "/tmp/bpftime-fatbin-work.XXXXXX";
	if (mkdtemp(tmp_dir) == nullptr) {
		SPDLOG_ERROR("mkdtemp failed for {}: {}", tmp_dir,
			     strerror(errno));
		return all_ptx;
	}
	auto working_dir = std::filesystem::path(tmp_dir);
	auto fatbin_path = working_dir / "temp.fatbin";
	{
		std::ofstream ofs(fatbin_path, std::ios::binary);
		ofs.write((const char *)data_vec.data(), data_vec.size());
		SPDLOG_INFO("Temporary fatbin written to {}",
			    fatbin_path.c_str());
	}
	SPDLOG_INFO("Extracting PTX in the fatbin...");

	const auto find_cuobjdump = []() -> std::string {
		const auto exists = [](const std::filesystem::path &p) -> bool {
			std::error_code ec;
			return std::filesystem::exists(p, ec);
		};

		// Allow overriding with either an absolute path or a
		// PATH-resolved tool name.
		if (const char *p = getenv("BPFTIME_CUOBJDUMP");
		    p && p[0] != '\0') {
			std::string s(p);
			if (s.find('/') == std::string::npos)
				return s;
			if (exists(s))
				return s;
		}

		const auto try_root =
			[&](const char *env) -> std::optional<std::string> {
			if (const char *p = getenv(env); p && p[0] != '\0') {
				auto cand = std::filesystem::path(p) / "bin" /
					    "cuobjdump";
				if (exists(cand))
					return cand.string();
			}
			return std::nullopt;
		};
		for (const char *env :
		     { "BPFTIME_CUDA_ROOT", "CUDA_HOME", "CUDA_PATH",
		       "LLVMBPF_CUDA_PATH", "CUDAToolkit_ROOT" }) {
			if (auto p = try_root(env))
				return *p;
		}

#if __linux__
		// If CUDA is installed under /usr/local/cuda-* (common on dev
		// machines), auto-detect it without hardcoding a specific
		// version.
		{
			std::error_code ec;
			const std::filesystem::path usr_local("/usr/local");
			for (const auto &entry :
			     std::filesystem::directory_iterator(usr_local,
								 ec)) {
				if (ec)
					break;
				std::error_code d_ec;
				if (!entry.is_directory(d_ec) || d_ec)
					continue;
				auto name = entry.path().filename().string();
				if (name != "cuda" &&
				    !name.starts_with("cuda-"))
					continue;
				auto cand = entry.path() / "bin" / "cuobjdump";
				if (exists(cand))
					return cand.string();
			}
		}
#endif

		return "cuobjdump";
	};

	const auto cuobjdump = find_cuobjdump();
	SPDLOG_INFO("Calling cuobjdump: {} --extract-ptx all {}",
		    cuobjdump.c_str(), fatbin_path.c_str());

	// Avoid fork() after CUDA initialization: use posix_spawnp directly.
	{
		const auto sh_quote = [](const std::string &s) -> std::string {
			// Wrap in single quotes and escape embedded single
			// quotes: abc'd -> 'abc'"'"'d'
			std::string out;
			out.reserve(s.size() + 8);
			out.push_back('\'');
			for (char c : s) {
				if (c == '\'')
					out += "'\"'\"'";
				else
					out.push_back(c);
			}
			out.push_back('\'');
			return out;
		};

		// Run via /bin/sh -c "cd <tmp_dir> && <cuobjdump> --extract-ptx
		// all temp.fatbin" This avoids
		// posix_spawn_file_actions_addchdir_np (non-portable).
		std::string cmd;
		cmd.reserve(256);
		cmd += "cd -- ";
		cmd += sh_quote(std::string(tmp_dir));
		cmd += " && ";
		cmd += sh_quote(cuobjdump);
		cmd += " --extract-ptx all temp.fatbin";

		std::vector<std::string> arg_strs;
		arg_strs.emplace_back("sh");
		arg_strs.emplace_back("-c");
		arg_strs.emplace_back(std::move(cmd));
		std::vector<char *> argv;
		argv.reserve(arg_strs.size() + 1);
		for (auto &s : arg_strs)
			argv.push_back(s.data());
		argv.push_back(nullptr);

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

		pid_t child_pid = -1;
		int rc = posix_spawnp(&child_pid, "/bin/sh", nullptr, nullptr,
				      argv.data(), envp.data());
		if (rc != 0) {
			SPDLOG_ERROR("posix_spawnp(/bin/sh) failed: rc={}", rc);
			return all_ptx;
		}
		int status = 0;
		if (waitpid(child_pid, &status, 0) < 0) {
			SPDLOG_ERROR("waitpid(cuobjdump) failed: {}",
				     strerror(errno));
			return all_ptx;
		}
		if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
			SPDLOG_ERROR("cuobjdump failed: status={}", status);
			return all_ptx;
		}
	}

	std::error_code dir_ec;
	for (const auto &entry :
	     std::filesystem::directory_iterator(working_dir, dir_ec)) {
		if (dir_ec)
			break;
		std::error_code f_ec;
		if (entry.is_regular_file(f_ec) && !f_ec &&
		    entry.path().string().ends_with(".ptx")) {
			// Read the PTX into memory
			std::ifstream ifs(entry.path());
			std::stringstream buffer;
			buffer << ifs.rdbuf();
			all_ptx[entry.path().filename()] = buffer.str();
		}
	}
	if (!spdlog::should_log(spdlog::level::debug)) {
		SPDLOG_INFO("Remove extracted files..");
		std::error_code rm_ec;
		std::filesystem::remove_all(working_dir, rm_ec);
	}
	SPDLOG_INFO("Got {} PTX files", all_ptx.size());
	return all_ptx;
}
std::optional<std::map<std::string, std::tuple<std::string, bool>>>
nv_attach_impl::hack_fatbin(std::map<std::string, std::string> all_ptx)
{
	/**
	Here we can patch the PTX.
	*/
	std::lock_guard<std::mutex> lifecycle_lock(worker_lifecycle_mutex);
	if (!ptx_pass_worker) {
		SPDLOG_ERROR("PTX pass worker is not available");
		return std::nullopt;
	}
	std::map<std::string, std::tuple<std::string, bool>> ptx_out;
	std::vector<nv_attach_entry> entries;
	{
		std::lock_guard<std::mutex> guard(hook_entries_mutex);
		for (const auto &[_, entry] : hook_entries)
			entries.push_back(entry);
	}
	int status = -EIO;
	ptx_pass_worker->submit([&]() {
		for (const auto &[file_name, original_ptx] : all_ptx) {
			auto current_ptx = original_ptx;
			SPDLOG_INFO("Patching PTX: {}", file_name);
			bool should_add_trampoline = false;
			bool file_failed = false;
			for (const auto &hook_entry : entries) {
				for (const auto &kernel : hook_entry.kernels) {
					std::vector<uint64_t> ebpf_inst_words(
						(uint64_t *)(uintptr_t)hook_entry
							.instuctions.data(),
						(uint64_t *)(uintptr_t)hook_entry
								.instuctions
								.data() +
							hook_entry.instuctions
								.size());
					ptxpass::runtime_request::RuntimeRequest
						req;
					auto &ri = req.input;
					ri.full_ptx = current_ptx;
					ri.to_patch_kernel = kernel;
					ri.global_ebpf_map_info_symbol =
						"map_info";
					ri.ebpf_communication_data_symbol =
						"constData";
					req.set_ebpf_instructions(
						ebpf_inst_words);
					nlohmann::json in;
					ptxpass::runtime_request::to_json(in,
									  req);
					auto input_json = in.dump(
						-1, ' ', false,
						nlohmann::json::error_handler_t::
							replace);
					SPDLOG_DEBUG("Input: {}", input_json);
					auto sha256_string =
						sha256(input_json.data(),
						       input_json.size());

					ptxpass::runtime_response::RuntimeResponse
						resp;
					bool cache_hit = false;
					{
						std::lock_guard<std::mutex>
							guard(patch_cache_mutex);
						if (auto itr = patch_cache.find(
							    sha256_string);
						    itr != patch_cache.end()) {
							resp = itr->second;
							cache_hit = true;
						}
					}
					if (cache_hit) {
						SPDLOG_INFO(
							"Patching request {} found in cache",
							sha256_string);
					} else {
						SPDLOG_INFO(
							"Patching request {} not found in cache, patching..",
							sha256_string);
						bool parsed = false;
						std::string last_parse_error;
						constexpr size_t kMinBufBytes =
							1U << 20;
						constexpr size_t kMaxBufBytes =
							64U << 20;
						for (size_t buf_bytes =
							     kMinBufBytes;
						     buf_bytes <= kMaxBufBytes;
						     buf_bytes <<= 1) {
							std::vector<char> buf(
								buf_bytes);
							buf[0] = '\0';
							buf.back() = '\0';
							const int len =
								(int)buf_bytes;
							int err =
								hook_entry
									.config
									->process_input(
										input_json
											.c_str(),
										len,
										buf.data());
							if (err !=
							    ptxpass::ExitCode::
								    Success) {
								SPDLOG_ERROR(
									"Unable to run pass on kernel {}: {}",
									kernel,
									(int)err);
								file_failed =
									true;
								break;
							}

							auto json = nlohmann::json::parse(
								buf.data(), nullptr, false, true);
							auto ptx_it = json.is_object() ?
									      json.find("output_ptx") :
									      json.end();
							auto mod_it = json.is_object() ?
									      json.find("modified") :
									      json.end();
							if (!json.is_discarded() &&
							    ptx_it != json.end() && ptx_it->is_string() &&
							    mod_it != json.end() && mod_it->is_boolean()) {
								resp.output_ptx =
									ptx_it->get_ref<const std::string &>();
								resp.modified = mod_it->get<bool>();
								parsed = true;
								break;
							}
							last_parse_error = json.is_discarded() ?
										   "invalid or truncated JSON" :
										   "missing output_ptx/modified fields";
						}
						if (!parsed) {
							SPDLOG_ERROR(
								"Unable to parse PTX pass output for kernel {} (max {} MiB), last error: {}",
								kernel,
								(kMaxBufBytes >>
								 20),
								last_parse_error);
							file_failed = true;
							break;
						}
						std::lock_guard<std::mutex>
							guard(patch_cache_mutex);
						patch_cache[sha256_string] =
							resp;
					}
					current_ptx = resp.output_ptx;
					should_add_trampoline =
						should_add_trampoline ||
						resp.modified;
				}
				if (file_failed)
					break;
			}
			if (file_failed)
				continue;
			if (!should_add_trampoline)
				continue;
			current_ptx = ptxpass::filter_out_version_headers_ptx(
				wrap_ptx_with_trampoline(current_ptx));
			ptx_out["patched." + file_name] = std::make_tuple(
				current_ptx, should_add_trampoline);
		}
		status = 0;
	});
	if (status != 0) {
		SPDLOG_ERROR("PTX pass task failed: {}", status);
		return std::nullopt;
	}
	if (spdlog::should_log(spdlog::level::debug)) {
		char tmp_dir[] = "/tmp/bpftime-fatbin-work.XXXXXX";
		if (mkdtemp(tmp_dir) == nullptr) {
			SPDLOG_ERROR("mkdtemp failed for {}: {}", tmp_dir,
				     strerror(errno));
			return std::nullopt;
		}
		auto working_dir = std::filesystem::path(tmp_dir);

		SPDLOG_DEBUG("Writing patched PTX to {}", working_dir.c_str());
		for (const auto &[file_name, ptx] : ptx_out) {
			const auto &[ptx_text, unused_flag] = ptx;
			(void)unused_flag;
			auto path = working_dir / (file_name);
			std::ofstream ofs(path);
			ofs << ptx_text;
		}
	}
	return ptx_out;
}

namespace bpftime::attach
{

int nv_attach_impl::find_attach_entry_by_program_name(const char *name) const
{
	std::lock_guard<std::mutex> guard(hook_entries_mutex);
	for (const auto &entry : this->hook_entries) {
		if (entry.second.program_name == name)
			return entry.first;
	}
	return -1;
}
#define NVPTXCOMPILER_SAFE_CALL(x)                                             \
	do {                                                                   \
		nvPTXCompileResult result = x;                                 \
		if (result != NVPTXCOMPILE_SUCCESS) {                          \
			SPDLOG_ERROR("{} failed with error code {}", #x,       \
				     (int)result);                             \
			return -1;                                             \
		}                                                              \
	} while (0)
#define CUDA_SAFE_CALL(x)                                                      \
	do {                                                                   \
		CUresult result = x;                                           \
		if (result != CUDA_SUCCESS) {                                  \
			const char *msg;                                       \
			cuGetErrorName(result, &msg);                          \
			SPDLOG_ERROR("{} failed with error {}", #x, msg);      \
			return -1;                                             \
		}                                                              \
	} while (0)

int nv_attach_impl::run_attach_entry_on_gpu(int attach_id, int run_count,
					    int grid_dim_x, int grid_dim_y,
					    int grid_dim_z, int block_dim_x,
					    int block_dim_y, int block_dim_z)
{
	if (this->shared_mem_ptr == 0) {
		SPDLOG_ERROR(
			"shared_mem_ptr is not initialized; cannot run attach {} on GPU",
			attach_id);
		return -1;
	}
	if (run_count < 1) {
		SPDLOG_ERROR("run_count must be greater than 0");
		return -1;
	}
	std::vector<ebpf_inst> insts;
	{
		std::lock_guard<std::mutex> guard(hook_entries_mutex);
		auto itr = hook_entries.find(attach_id);
		if (itr == hook_entries.end()) {
			SPDLOG_ERROR("Invalid attach id {}", attach_id);
			return -1;
		}
		// In new flow, directly_run is not supported and should be
		// represented by a dedicated pass
		insts = itr->second.instuctions;
	}
	SPDLOG_INFO("Running program on GPU");

	// Get SM architecture (auto-detect or from BPFTIME_SM_ARCH env)
	std::string sm_arch = get_gpu_sm_arch();
	SPDLOG_INFO("Using SM architecture: {}", sm_arch);

	std::vector<uint64_t> ebpf_words;
	for (const auto &insts : insts) {
		ebpf_words.push_back(*(uint64_t *)(uintptr_t)&insts);
	}
	auto raw_ebpf_ptx = ptxpass::compile_ebpf_to_ptx_from_words(
		ebpf_words, sm_arch.c_str(), "bpf_main", false, false);
	if (raw_ebpf_ptx.empty()) {
		SPDLOG_ERROR("Unable to compile eBPF program to PTX");
		return -1;
	}
	auto ptx = ptxpass::filter_out_version_headers_ptx(
		wrap_ptx_with_trampoline_for_sm(
			filter_compiled_ptx_for_ebpf_program(
				std::move(raw_ebpf_ptx), "bpf_main"),
			sm_arch));
	{
		const std::string to_replace = ".func bpf_main";

		// Replace ".func bpf_main" to ".visible .entry bpf_main" so it
		// can be executed
		auto bpf_main_pos = ptx.find(to_replace);
		if (bpf_main_pos == ptx.npos) {
			SPDLOG_ERROR("Cannot find '{}' in generated PTX code",
				     to_replace);
			return -1;
		}
		ptx = ptx.replace(bpf_main_pos, to_replace.size(),
				  ".visible .entry bpf_main");
	}
	if (spdlog::get_level() <= SPDLOG_LEVEL_DEBUG) {
		auto path = "/tmp/directly-run.ptx";

		std::ofstream ofs(path);
		ofs << ptx << std::endl;
		SPDLOG_DEBUG("Dumped directly run ptx to {}", path);
	}
	// Compile to ELF
	std::vector<char> output_elf;
	{
		unsigned int major_ver, minor_ver;
		NVPTXCOMPILER_SAFE_CALL(
			nvPTXCompilerGetVersion(&major_ver, &minor_ver));
		SPDLOG_INFO("PTX compiler version {}.{}", major_ver, minor_ver);
		nvPTXCompilerHandle compiler = nullptr;
		NVPTXCOMPILER_SAFE_CALL(nvPTXCompilerCreate(
			&compiler, (size_t)ptx.size(), ptx.c_str()));
		std::string gpu_name_opt = "--gpu-name=" + sm_arch;
		const char *compile_options[] = { gpu_name_opt.c_str(),
						  "--verbose" };
		auto status = nvPTXCompilerCompile(
			compiler, std::size(compile_options), compile_options);
		if (status != NVPTXCOMPILE_SUCCESS) {
			size_t error_size;

			NVPTXCOMPILER_SAFE_CALL(nvPTXCompilerGetErrorLogSize(
				compiler, &error_size));

			if (error_size != 0) {
				std::string error_log(error_size + 1, '\0');
				NVPTXCOMPILER_SAFE_CALL(
					nvPTXCompilerGetErrorLog(
						compiler, error_log.data()));
				SPDLOG_ERROR("Unable to compile: {}",
					     error_log);
			}
			return -1;
		}
		size_t compiled_size;
		NVPTXCOMPILER_SAFE_CALL(nvPTXCompilerGetCompiledProgramSize(
			compiler, &compiled_size));
		output_elf.resize(compiled_size);
		NVPTXCOMPILER_SAFE_CALL(nvPTXCompilerGetCompiledProgram(
			compiler, (void *)output_elf.data()));
		size_t info_size;
		NVPTXCOMPILER_SAFE_CALL(
			nvPTXCompilerGetInfoLogSize(compiler, &info_size));
		std::string info_log(info_size + 1, '\0');
		NVPTXCOMPILER_SAFE_CALL(
			nvPTXCompilerGetInfoLog(compiler, info_log.data()));
		SPDLOG_INFO("{}", info_log);
	}
	SPDLOG_INFO("Compiled program size: {}", output_elf.size());
	// Load and run the program
	{
		CUdevice cuDevice;
		CUcontext context;
		CUmodule module;
		CUfunction kernel;
		CUDA_SAFE_CALL(cuInit(0));
		CUDA_SAFE_CALL(cuDeviceGet(&cuDevice, 0));

#if CUDA_VERSION >= 13000
		CUDA_SAFE_CALL(cuCtxCreate(&context, NULL, 0, cuDevice));
#else
		CUDA_SAFE_CALL(cuCtxCreate(&context, 0, cuDevice));
#endif
		CUDA_SAFE_CALL(cuModuleLoadDataEx(&module, output_elf.data(), 0,
						  0, 0));
		// fill data into it
		{
			CUdeviceptr ptr;
			size_t bytes;
			CUDA_SAFE_CALL(cuModuleGetGlobal(&ptr, &bytes, module,
							 "constData"));
			CUDA_SAFE_CALL(
				cuMemcpyHtoD(ptr, &this->shared_mem_ptr,
					     sizeof(this->shared_mem_ptr)));
			SPDLOG_INFO(
				"shared_mem_ptr copied: device ptr {:x}, device size {}",
				(uintptr_t)ptr, bytes);
		}
		{
			CUdeviceptr ptr;
			size_t bytes;
			CUDA_SAFE_CALL(cuModuleGetGlobal(&ptr, &bytes, module,
							 "map_info"));
			if (!this->map_basic_info.has_value()) {
				SPDLOG_ERROR(
					"map_basic_info is not set, cannot copy to device");
				return -1;
			}
			CUDA_SAFE_CALL(cuMemcpyHtoD(
				ptr, this->map_basic_info->data(),
				sizeof(MapBasicInfo) *
					this->map_basic_info->size()));
			SPDLOG_INFO(
				"map_info copied: device ptr {:x}, device size {}",
				(uintptr_t)ptr, bytes);
		}
		CUDA_SAFE_CALL(
			cuModuleGetFunction(&kernel, module, "bpf_main"));
		for (int i = 1; i <= run_count; i++) {
			SPDLOG_INFO("Run {}", i);
			CUDA_SAFE_CALL(cuLaunchKernel(
				kernel, grid_dim_x, grid_dim_y, grid_dim_z,
				block_dim_x, block_dim_y, block_dim_z, 0,
				nullptr, nullptr, 0));
			CUDA_SAFE_CALL(cuCtxSynchronize());
		}
	}
	return 0;
}

void nv_attach_impl::mirror_cuda_memcpy_to_symbol(
	const void *symbol, const void *src, size_t count, size_t offset,
	cudaMemcpyKind kind, cudaStream_t stream, bool async)
{
	if (!is_enabled())
		return;
	// Blocking lock: skipping on contention drops a host-to-symbol write.
	std::shared_lock<std::shared_mutex> state_guard(patched_state_mutex);
	if (!is_enabled())
		return;
	auto resolved_var = resolve_patched_global_symbol(symbol);
	if (!resolved_var)
		return;

	auto &var_info = *resolved_var;
	if (offset >= var_info.size) {
		SPDLOG_WARN(
			"mirror_cuda_memcpy_to_symbol: offset {} exceeds size {} for symbol {}",
			offset, var_info.size, var_info.symbol_name);
		return;
	}
	size_t writable = var_info.size - offset;
	size_t bytes_to_copy = std::min(count, writable);
	if (bytes_to_copy == 0)
		return;
	if (bytes_to_copy != count) {
		SPDLOG_WARN(
			"mirror_cuda_memcpy_to_symbol: truncating copy for symbol {} (requested={}, allowed={})",
			var_info.symbol_name, count, bytes_to_copy);
	}
	CUdeviceptr dst = var_info.ptr + offset;
	CUstream cu_stream = reinterpret_cast<CUstream>(stream);
	CUresult status = CUDA_SUCCESS;

	auto copy_device_ptr = [](const void *ptr) -> CUdeviceptr {
		return static_cast<CUdeviceptr>(
			reinterpret_cast<uintptr_t>(ptr));
	};

	switch (kind) {
	case cudaMemcpyHostToDevice:
	case cudaMemcpyDefault:
		status = async ? cuMemcpyHtoDAsync(dst, src, bytes_to_copy,
						   cu_stream) :
				 cuMemcpyHtoD(dst, src, bytes_to_copy);
		break;
	case cudaMemcpyDeviceToDevice:
		status = async ? cuMemcpyDtoDAsync(dst, copy_device_ptr(src),
						   bytes_to_copy, cu_stream) :
				 cuMemcpyDtoD(dst, copy_device_ptr(src),
					      bytes_to_copy);
		break;
	default:
		SPDLOG_DEBUG(
			"mirror_cuda_memcpy_to_symbol: unsupported memcpy kind {} for symbol {}",
			(int)kind, var_info.symbol_name);
		return;
	}
	if (status != CUDA_SUCCESS) {
		SPDLOG_WARN(
			"mirror_cuda_memcpy_to_symbol: failed to copy symbol {} (err={})",
			var_info.symbol_name, (int)status);
	}
}

namespace
{
void destroy_cuda_event(CUcontext context, CUevent event)
{
	if (event == nullptr)
		return;
	scoped_cuda_context guard(context);
	if (guard)
		cuEventDestroy(event);
}
} // namespace

void nv_attach_impl::record_patched_launch(cudaStream_t stream)
{
	CUcontext context = nullptr;
	if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
		return;
	CUevent ev = nullptr;
	if (cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
	    ev == nullptr) {
		return;
	}
	if (cuEventRecord(ev, stream) != CUDA_SUCCESS) {
		cuEventDestroy(ev);
		return;
	}
	{
		std::lock_guard<std::mutex> guard(launch_event_mutex);
		auto key = std::make_pair(context, stream);
		auto it = pending_launch_events.find(key);
		if (it != pending_launch_events.end()) {
			if (it->second)
				cuEventDestroy(it->second);
			it->second = ev;
		} else {
			pending_launch_events.emplace(key, ev);
		}
	}
}

void nv_attach_impl::wait_for_patched_launch_events(
	std::chrono::milliseconds timeout)
{
	using event_entry = std::pair<std::pair<CUcontext, CUstream>, CUevent>;
	auto requeue = [this](const std::vector<event_entry> &events) {
		std::vector<event_entry> superseded;
		{
			std::lock_guard<std::mutex> guard(launch_event_mutex);
			for (const auto &entry : events) {
				if (!pending_launch_events.emplace(entry).second)
					superseded.push_back(entry);
			}
		}
		for (const auto &entry : superseded)
			destroy_cuda_event(entry.first.first, entry.second);
	};
	auto deadline = std::chrono::steady_clock::now() + timeout;
	for (;;) {
		std::vector<event_entry> batch;
		{
			std::lock_guard<std::mutex> guard(launch_event_mutex);
			batch.reserve(pending_launch_events.size());
			for (auto &entry : pending_launch_events)
				batch.emplace_back(entry.first, entry.second);
			pending_launch_events.clear();
		}
		if (batch.empty())
			return;
		std::vector<event_entry> not_ready;
		not_ready.reserve(batch.size());
		for (const auto &entry : batch) {
			CUcontext context = entry.first.first;
			CUevent ev = entry.second;
			if (ev == nullptr)
				continue;
			scoped_cuda_context guard(context);
			if (!guard) {
				not_ready.push_back(entry);
				continue;
			}
			CUresult st = cuEventQuery(ev);
			if (st == CUDA_SUCCESS) {
				cuEventDestroy(ev);
			} else if (st == CUDA_ERROR_NOT_READY) {
				not_ready.push_back(entry);
			} else {
				cuEventDestroy(ev);
			}
		}
		if (not_ready.empty())
			return;
		if (std::chrono::steady_clock::now() >= deadline) {
			requeue(not_ready);
			SPDLOG_WARN(
				"nv_attach_impl: detach timeout waiting for {} patched kernel event(s)",
				not_ready.size());
			return;
		}
		requeue(not_ready);
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
}

void nv_attach_impl::clear_patched_state_for_next_session()
{
	std::vector<std::unique_ptr<fatbin_record>> old_records;
	std::vector<std::pair<std::pair<CUcontext, CUstream>, CUevent>>
		old_launch_events;
	{
		std::lock_guard<std::mutex> guard(late_bootstrap_mutex);
		old_records.swap(fatbin_records);
		late_bootstrap_generation = 0;
		current_fatbin = nullptr;
		symbol_address_to_fatbin.clear();
		{
			std::lock_guard<std::mutex> g(patch_cache_mutex);
			patch_cache.clear();
		}
		{
			std::lock_guard<std::mutex> g(cuda_symbol_map_mutex);
			patched_kernel_by_context.clear();
			kernel_name_by_cufunction.clear();
		}
		{
			std::lock_guard<std::mutex> g(
				patched_global_cache_mutex);
			patched_global_by_context.clear();
		}
		{
			std::lock_guard<std::mutex> g(ptx_cache_mutex);
			if (ptx_pool)
				ptx_pool->clear();
		}
		{
			std::lock_guard<std::mutex> g(launch_event_mutex);
			for (const auto &entry : pending_launch_events)
				old_launch_events.emplace_back(entry.first,
							       entry.second);
			pending_launch_events.clear();
		}
	}
	for (const auto &entry : old_launch_events)
		destroy_cuda_event(entry.first.first, entry.second);
	// Let old_records destruct (cuModuleUnload) outside locks.
	old_records.clear();
}

bool nv_attach_impl::is_enabled() const noexcept
{
	return enabled.load(std::memory_order_acquire);
}

void nv_attach_impl::build_host_symbol_cache_once()
{
	std::call_once(host_symbol_cache_once, [&]() {
		host_symbol_ranges.clear();

		auto modules = elf_introspect::list_loaded_modules();
		for (const auto &mod : modules) {
			auto syms = elf_introspect::read_function_symbols(mod);
			for (auto &sym : syms) {
				if (sym.name.empty() || sym.start == 0)
					continue;
				host_symbol_ranges.push_back(std::move(sym));
			}
		}
		std::sort(host_symbol_ranges.begin(), host_symbol_ranges.end(),
			  [](const auto &a, const auto &b) {
				  return a.start < b.start;
			  });
		if (!host_symbol_ranges.empty()) {
			SPDLOG_INFO("nv_attach_impl: cached {} host symbols",
				    host_symbol_ranges.size());
		}
	});
}

std::optional<std::string>
nv_attach_impl::resolve_host_function_symbol(void *addr)
{
	if (addr == nullptr)
		return std::nullopt;
	const auto normalize_cuda_stub = [](std::string s) -> std::string {
		// cudaLaunchKernel receives a host-side stub function pointer,
		// whose exported symbol is often `__device_stub__Z...`. Our
		// patch map keys are device entry names like `_Z...`.
		constexpr const char *kStubPrefix = "__device_stub__";
		if (s.rfind(kStubPrefix, 0) == 0) {
			s.erase(0, strlen(kStubPrefix));
			if (!s.empty() && s[0] != '_')
				s.insert(s.begin(), '_');
		}
		// nvcc registers file-local device variables by their source
		// name, while ELF exposes the host placeholder as
		// `_ZL<len><name>`.
		if (s.rfind("_ZL", 0) == 0) {
			size_t pos = 3;
			size_t name_length = 0;
			while (pos < s.size() && s[pos] >= '0' &&
			       s[pos] <= '9') {
				name_length = name_length * 10 + (s[pos] - '0');
				pos++;
			}
			if (name_length != 0 && pos + name_length == s.size())
				return s.substr(pos, name_length);
		}
		return s;
	};

	// dladdr() only sees dynamic symbols and returns the nearest preceding
	// one, including zero-sized symbols such as `_fini`. Kernel host stubs
	// and CUDA globals are usually not exported, so accept dladdr only on
	// an exact start match and otherwise consult the full symbol tables.
	Dl_info info{};
	if (dladdr(addr, &info) != 0 && info.dli_saddr == addr &&
	    info.dli_sname != nullptr && info.dli_sname[0] != '\0') {
		return normalize_cuda_stub(std::string(info.dli_sname));
	}

	build_host_symbol_cache_once();
	if (host_symbol_ranges.empty())
		return std::nullopt;

	if (const auto *sym = elf_introspect::find_symbol(
		    host_symbol_ranges, (std::uintptr_t)addr))
		return normalize_cuda_stub(sym->name);
	return std::nullopt;
}

namespace
{
struct __attribute__((__packed__)) fat_elf_header_t {
	uint32_t magic;
	uint16_t version;
	uint16_t header_size;
	uint64_t size;
};

static void ensure_cuda_context_for_current_thread()
{
	CUcontext current = nullptr;
	CUresult err = cuCtxGetCurrent(&current);
	if (err == CUDA_SUCCESS && current != nullptr)
		return;

	err = cuInit(0);
	if (err != CUDA_SUCCESS)
		return;
	int dev_index = 0;
	if (const char *p = getenv("BPFTIME_CUDA_DEVICE"); p && p[0] != '\0') {
		int parsed = 0;
		const auto [end, ec] =
			std::from_chars(p, p + std::strlen(p), parsed);
		if (ec == std::errc{} && parsed >= 0)
			dev_index = parsed;
	}
	CUdevice dev = 0;
	err = cuDeviceGet(&dev, dev_index);
	if (err != CUDA_SUCCESS)
		return;
	CUcontext ctx = nullptr;
	err = cuDevicePrimaryCtxRetain(&ctx, dev);
	if (err != CUDA_SUCCESS || ctx == nullptr)
		return;
	cuCtxSetCurrent(ctx);
}

static bool is_mapped_address(const void *p)
{
#if __linux__
	if (p == nullptr)
		return false;
	long page_size = sysconf(_SC_PAGESIZE);
	if (page_size <= 0)
		return true;
	auto addr = (uintptr_t)p & ~(uintptr_t)(page_size - 1);
	unsigned char vec = 0;
	if (mincore((void *)addr, (size_t)page_size, &vec) == 0)
		return true;
	if (errno == ENOMEM)
		return false;
	return true;
#else
	(void)p;
	return true;
#endif
}

static std::optional<std::vector<uint8_t>>
read_fatbin_bytes_from_ptr(const void *ptr)
{
	if (ptr == nullptr)
		return std::nullopt;
	if (!is_mapped_address(ptr))
		return std::nullopt;
	const auto *data = reinterpret_cast<const char *>(ptr);
	auto *curr_header = (fat_elf_header_t *)data;
	const char *tail = reinterpret_cast<const char *>(curr_header);

	while (true) {
		if (!is_mapped_address(curr_header))
			break;
		if (curr_header->magic == 0xBA55ED50) {
			const char *next = ((const char *)curr_header) +
					   curr_header->header_size +
					   (std::size_t)curr_header->size;
			if (next <= tail)
				break;
			tail = next;
			curr_header = (fat_elf_header_t *)tail;
		} else {
			break;
		}
	}
	if (tail <= data)
		return std::nullopt;
	const std::size_t size = (std::size_t)(tail - data);
	constexpr std::size_t kMaxFatbinBytes = 512ull * 1024ull * 1024ull;
	if (size == 0 || size > kMaxFatbinBytes)
		return std::nullopt;
	return std::vector<uint8_t>((const uint8_t *)data,
				    (const uint8_t *)tail);
}

static std::optional<std::vector<uint8_t>>
read_fatbin_bytes_from_wrapper(const __fatBinC_Wrapper_t &wrapper)
{
	return read_fatbin_bytes_from_ptr(wrapper.data);
}

static std::string
fingerprint_ptx_set(const std::map<std::string, std::string> &ptxs)
{
	std::vector<std::string> digests;
	digests.reserve(ptxs.size());
	for (const auto &[file_name, ptx] : ptxs) {
		(void)file_name;
		digests.emplace_back(sha256(ptx.data(), ptx.size()));
	}
	std::sort(digests.begin(), digests.end());
	std::string combined;
	combined.reserve(digests.size() * 64);
	for (const auto &digest : digests)
		combined += digest;
	return sha256(combined.data(), combined.size());
}
} // namespace

std::vector<fatbin_record *> nv_attach_impl::active_fatbin_records()
{
	std::map<std::string, std::size_t> bootstrap_fingerprints;
	if (late_bootstrap_generation != 0) {
		for (const auto &record : fatbin_records) {
			if (record->late_bootstrap_generation ==
			    late_bootstrap_generation) {
				bootstrap_fingerprints[fingerprint_ptx_set(
					record->original_ptx)]++;
			}
		}
	}

	std::vector<fatbin_record *> active;
	active.reserve(fatbin_records.size());
	for (const auto &record : fatbin_records) {
		if (record->late_bootstrap_generation != 0 &&
		    record->late_bootstrap_generation !=
			    late_bootstrap_generation) {
			continue;
		}
		if (record->late_bootstrap_generation == 0) {
			auto fingerprint =
				fingerprint_ptx_set(record->original_ptx);
			if (auto it = bootstrap_fingerprints.find(fingerprint);
			    it != bootstrap_fingerprints.end() &&
			    it->second != 0) {
				it->second--;
				continue;
			}
		}
		active.emplace_back(record.get());
	}
	return active;
}

bool nv_attach_impl::bootstrap_existing_fatbins()
{
	SPDLOG_INFO("nv_attach_impl: late attach bootstrap scanning fatbins..");
	auto modules = elf_introspect::list_loaded_modules();
	const std::size_t generation = late_bootstrap_generation + 1;
	std::vector<std::unique_ptr<fatbin_record>> new_records;
	std::set<std::string> staged_entry_kernels;
	auto stage_record = [&](std::map<std::string, std::string> &&ptxs) {
		if (ptxs.empty())
			return false;
		for (const auto &name : collect_ptx_entry_functions(ptxs))
			staged_entry_kernels.insert(name);
		auto rec = std::make_unique<fatbin_record>();
		rec->late_bootstrap_generation = generation;
		rec->original_ptx = std::move(ptxs);
		rec->ptx_pool = ptx_pool;
		new_records.emplace_back(std::move(rec));
		return true;
	};

	for (const auto &mod : modules) {
		std::vector<const __fatBinC_Wrapper_t *> wrappers;
		if (auto sec = elf_introspect::find_section_in_memory(
			    mod, ".nvFatBinSegment");
		    sec) {
			wrappers = elf_introspect::scan_fatbin_wrappers(
				sec->first, sec->second);
			if (!wrappers.empty()) {
				SPDLOG_INFO(
					"nv_attach_impl: found {} fatbin wrapper(s) in {}",
					wrappers.size(), mod.path.c_str());
			}
		}
		bool has_regular_wrapper = false;
		for (const auto *w : wrappers) {
			if (w == nullptr || w->version != FATBINC_VERSION)
				continue;
			has_regular_wrapper = true;
			if (auto bytes = read_fatbin_bytes_from_wrapper(*w);
			    bytes)
				stage_record(extract_ptxs(std::move(*bytes)));
		}
		if (!has_regular_wrapper) {
			if (auto sec = elf_introspect::find_section_in_memory(
				    mod, ".nv_fatbin");
			    sec) {
				if (auto bytes = read_fatbin_bytes_from_ptr(
					    sec->first);
				    bytes && stage_record(extract_ptxs(
						     std::move(*bytes)))) {
					SPDLOG_INFO(
						"nv_attach_impl: ingested fatbin from .nv_fatbin in {}",
						mod.path.c_str());
				}
			}
		}
	}

	if (new_records.empty() && stage_record(extract_ptxs({}))) {
		SPDLOG_INFO(
			"nv_attach_impl: ingested fatbin via external PTX directory fallback");
	}
	if (!new_records.empty()) {
		fatbin_records.reserve(fatbin_records.size() +
				       new_records.size());
		for (auto &record : new_records)
			fatbin_records.emplace_back(std::move(record));
		{
			std::lock_guard<std::mutex> guard(
				cuda_symbol_map_mutex);
			patched_kernel_by_context.clear();
		}
		{
			std::lock_guard<std::mutex> guard(
				patched_global_cache_mutex);
			patched_global_by_context.clear();
		}
		late_bootstrap_generation = generation;
		std::map<int, nv_attach_entry> entries_snapshot;
		{
			std::lock_guard<std::mutex> guard(hook_entries_mutex);
			entries_snapshot = hook_entries;
		}
		for (const auto &[program, kernel] :
		     find_unpatched_probe_kernels(entries_snapshot,
						  staged_entry_kernels)) {
			SPDLOG_WARN(
				"nv_attach_impl: no PTX pass instrumented kernel {} (program {}) in the CUDA modules loaded so far (kernel not present, or the pass failed; see errors above); kernels loaded with cuModuleLoadData/cuModuleLoadDataEx/cuLibraryLoadData are not instrumented",
				kernel, program);
		}
	}

	SPDLOG_INFO(
		"nv_attach_impl: late attach bootstrap ingested {} fatbin(s)",
		new_records.size());
	return true;
}

void nv_attach_impl::bootstrap_existing_fatbins_once()
{
	if (!is_enabled())
		return;
	if (shared_mem_ptr == 0)
		return;
	if (!map_basic_info.has_value() || map_basic_info->empty())
		return;
	{
		std::lock_guard<std::mutex> guard(hook_entries_mutex);
		if (hook_entries.empty())
			return;
	}
	std::lock_guard<std::mutex> guard(late_bootstrap_mutex);
	if (late_bootstrap_done.load(std::memory_order_acquire))
		return;
	ensure_cuda_context_for_current_thread();
	build_host_symbol_cache_once();
	// bootstrap_existing_fatbins() stages every discoverable fatbin and
	// returns true once the scan completes; per-context module loading
	// happens lazily in hack_fatbin(), so mark bootstrap done after the
	// scan finishes.
	if (bootstrap_existing_fatbins())
		late_bootstrap_done.store(true, std::memory_order_release);
}

void nv_attach_impl::reset_late_bootstrap_state_for_next_attach()
{
	std::lock_guard<std::mutex> guard(late_bootstrap_mutex);
	late_bootstrap_done.store(false, std::memory_order_release);
	late_bootstrap_started.store(false, std::memory_order_release);
}

void nv_attach_impl::start_late_bootstrap_async()
{
	bool expected = false;
	if (!late_bootstrap_started.compare_exchange_strong(
		    expected, true, std::memory_order_acq_rel,
		    std::memory_order_acquire)) {
		return;
	}
	// Run bootstrap in the caller thread (typically agent init/refresh),
	// not inside cudaLaunchKernel. This avoids detached background threads
	// that can outlive the trace session and crash during teardown.
	ensure_cuda_context_for_current_thread();
	this->bootstrap_existing_fatbins_once();
	if (!this->late_bootstrap_done.load(std::memory_order_acquire)) {
		this->late_bootstrap_started.store(false,
						   std::memory_order_release);
	}
}

std::vector<std::pair<std::string, std::string>>
find_unpatched_probe_kernels(const std::map<int, nv_attach_entry> &entries,
			     const std::set<std::string> &patched_kernels)
{
	std::vector<std::pair<std::string, std::string>> result;
	for (const auto &[_, entry] : entries) {
		for (const auto &kernel : entry.kernels) {
			if (!patched_kernels.contains(kernel))
				result.emplace_back(entry.program_name, kernel);
		}
	}
	return result;
}

} // namespace bpftime::attach

extern "C" const auto bpftime_cuda_factory =
	backend<nv_attach_impl, nv_attach_private_data, ATTACH_CUDA_PROBE,
		ATTACH_CUDA_RETPROBE>;

extern "C" int bpftime_cuda_run(const char *name, const int *dims) noexcept
{
	std::unique_ptr<bpftime_attach_ctx, decltype(&bpftime_ctx_destroy)> ctx(
		bpftime_attach_ctx_create(), bpftime_ctx_destroy);
	if (!ctx)
		return 1;
	auto *impl = static_cast<nv_attach_impl *>(bpftime_cuda_factory(ctx.get()));
	if (!impl || bpftime_attach_ctx_init_from_handlers(ctx.get(), nullptr) != 0) {
		SPDLOG_ERROR("CUDA attach initialization failed");
		return 1;
	}
	const int id = impl->find_attach_entry_by_program_name(name);
	if (id < 0) {
		SPDLOG_ERROR("Unable to find program: {}", name);
		return 1;
	}
	const int err = impl->run_attach_entry_on_gpu(
		id, dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], dims[6]);
	if (err)
		SPDLOG_ERROR("Unable to run program: {}", err);
	return err != 0;
}
