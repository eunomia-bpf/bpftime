#include "nv_attach_fatbin_record.hpp"
#include "cuda.h"
#include "nvPTXCompiler.h"
#include "nv_attach_utils.hpp"
#include "spdlog/spdlog.h"
#include "nv_attach_impl.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <dlfcn.h>
#include <iterator>
#include <set>
#include <cerrno>
#include <ptx_pass_config.h>
#include "ptx_compiler/ptx_compiler.hpp"
#include <utility>
#define CUDA_DRIVER_CHECK_NO_EXCEPTION(expr, message)                          \
	do {                                                                   \
		if (auto err = expr; err != CUDA_SUCCESS) {                    \
			SPDLOG_ERROR("{}: {}", message, (int)err);             \
		}                                                              \
	} while (false)
namespace bpftime::attach
{
using bpftime::attach::rewrite_ptx_target;

fatbin_record::~fatbin_record()
{
}
ptx_in_module::~ptx_in_module()
{
	scoped_cuda_context guard(context);
	if (context != nullptr && !guard) {
		SPDLOG_ERROR(
			"Unable to switch context before unloading module");
		return;
	}
	CUDA_DRIVER_CHECK_NO_EXCEPTION(cuModuleUnload(this->module_ptr),
				       "Unable to unload module");
}

template <typename T, typename LookupFn>
std::optional<T> fatbin_record::find_in_current_context(nv_attach_impl &impl,
							const std::string &name,
							const char *kind,
							LookupFn &&lookup)
{
	if (int rc = try_loading_ptxs(impl); rc != 0) {
		SPDLOG_ERROR("Unable to load PTX while resolving {}: {}", name,
			     rc);
		return std::nullopt;
	}
	CUcontext context = nullptr;
	if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
		return std::nullopt;
	std::lock_guard<std::mutex> guard(load_mutex);
	auto ptxs_itr = ptxs_by_context.find(context);
	if (ptxs_itr == ptxs_by_context.end())
		return std::nullopt;
	for (const auto &ptx : ptxs_itr->second) {
		CUresult err = CUDA_SUCCESS;
		if (auto res = lookup(ptx->module_ptr, err); res)
			return res;
		if (err != CUDA_ERROR_NOT_FOUND) {
			SPDLOG_ERROR("Unable to lookup {} {}: {}", kind, name,
				     (int)err);
			return std::nullopt;
		}
	}
	return std::nullopt;
}

std::optional<variable_info>
fatbin_record::find_variable_info(nv_attach_impl &impl, void *ptr)
{
	auto itr = variable_addr_to_symbol.find(ptr);
	return itr == variable_addr_to_symbol.end() ?
		       std::nullopt :
		       find_variable_info(impl, itr->second);
}

std::optional<variable_info>
fatbin_record::find_variable_info(nv_attach_impl &impl, const std::string &name)
{
	return find_in_current_context<variable_info>(
		impl, name, "symbol",
		[&](CUmodule mod,
		    CUresult &err) -> std::optional<variable_info> {
			CUdeviceptr dptr = 0;
			size_t size = 0;
			err = cuModuleGetGlobal(&dptr, &size, mod,
						name.c_str());
			if (err == CUDA_SUCCESS)
				return variable_info{ name, dptr, size };
			return std::nullopt;
		});
}

std::optional<CUfunction>
fatbin_record::find_function_info(nv_attach_impl &impl, void *ptr)
{
	auto itr = function_addr_to_symbol.find(ptr);
	return itr == function_addr_to_symbol.end() ?
		       std::nullopt :
		       find_function_info(impl, itr->second);
}

std::optional<CUfunction>
fatbin_record::find_function_info(nv_attach_impl &impl, const std::string &name)
{
	return find_in_current_context<CUfunction>(
		impl, name, "function",
		[&](CUmodule mod, CUresult &err) -> std::optional<CUfunction> {
			CUfunction func = nullptr;
			err = cuModuleGetFunction(&func, mod, name.c_str());
			if (err == CUDA_SUCCESS)
				return func;
			return std::nullopt;
		});
}

int fatbin_record::compile_ptxs(
	class nv_attach_impl &impl,
	std::map<std::string, std::tuple<std::string, bool>> patched_ptx,
	std::map<std::string, std::vector<uint8_t>> &compiled_ptx)
{
	std::string sm_arch = get_gpu_sm_arch();
	SPDLOG_INFO("Compiling PTXs with sm_arch {}", sm_arch);

	unsigned major, minor;
	if (nvPTXCompileResult ver_err = nvPTXCompilerGetVersion(&major, &minor);
	    ver_err != NVPTXCOMPILE_SUCCESS) {
		SPDLOG_ERROR(
			"Unable to get nvPTXCompiler version: error code {}",
			(int)ver_err);
		return -EIO;
	}
	SPDLOG_INFO("Compiler version: {}.{}", major, minor);

	const auto &handler = impl.ptx_compiler;
	std::mutex map_lock;
	std::vector<int> task_status(patched_ptx.size(), 0);
	std::vector<const std::pair<const std::string,
				    std::tuple<std::string, bool>> *>
		items;
	items.reserve(patched_ptx.size());
	for (const auto &kv : patched_ptx)
		items.push_back(&kv);
	run_parallel_indexed(items.size(), [&](size_t idx) {
		const auto &[name, ptx_and_trampoline_flag] = *items[idx];
		const auto &ptx = std::get<0>(ptx_and_trampoline_flag);
		int &status = task_status[idx];
		const auto ptx_fixed = rewrite_ptx_target(ptx, sm_arch);
		auto sha256_string =
			sha256(ptx_fixed.data(), ptx_fixed.size());
		std::vector<uint8_t> compiled_program;
		{
			std::lock_guard<std::mutex> guard(impl.ptx_cache_mutex);
			if (auto itr = this->ptx_pool->find(sha256_string);
			    itr != this->ptx_pool->end())
				compiled_program = itr->second;
		}
		if (compiled_program.empty()) {
			SPDLOG_INFO("Start compiling {}, not found in cache",
				    name);
			auto compiler = handler.create();
			if (!compiler) {
				SPDLOG_ERROR(
					"Unable to create nv_attach_impl_ptx_compiler for {}",
					name);
				status = -ENOMEM;
				return;
			}
			std::string gpu_name = "--gpu-name=" + sm_arch;
			const char *compile_options[] = { gpu_name.c_str(),
							  "--verbose", "-O3" };
			if (auto err =
				    handler.compile(compiler, ptx_fixed.c_str(),
						    compile_options,
						    std::size(compile_options));
			    err != 0) {
				SPDLOG_ERROR(
					"Unable to compile {}: {}, error = {}",
					name, err,
					handler.get_error_log(compiler));
				handler.destroy(compiler);
				status = -EIO;
				return;
			}
			SPDLOG_DEBUG("Info: {}",
				     handler.get_info_log(compiler));
			uint8_t *data;
			size_t size;
			handler.get_compiled_program(compiler, &data, &size);
			compiled_program.assign(data, data + size);
			handler.destroy(compiler);
			std::lock_guard<std::mutex> guard(impl.ptx_cache_mutex);
			const auto [itr, inserted] = this->ptx_pool->emplace(
				sha256_string, compiled_program);
			if (!inserted)
				compiled_program = itr->second;
		} else {
			SPDLOG_INFO("PTX {} ({}) found in cache", name,
				    sha256_string);
		}
		std::lock_guard<std::mutex> guard(map_lock);
		compiled_ptx[name] = std::move(compiled_program);
	});
	for (int rc : task_status)
		if (rc)
			return rc;
	return 0;
}
int fatbin_record::try_loading_ptxs(class nv_attach_impl &impl)
{
	CUcontext context = nullptr;
	if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
		SPDLOG_ERROR("No current CUDA context");
		return -EINVAL;
	}
	std::lock_guard<std::mutex> load_guard(load_mutex);
	if (ptxs_by_context.contains(context))
		return 0;
	if (impl.shared_mem_ptr == 0) {
		SPDLOG_ERROR(
			"shared_mem_ptr is not initialized before loading PTX");
		return -EINVAL;
	}
	SPDLOG_INFO("Loading & patching current fatbin..");

	auto patched_opt = impl.hack_fatbin(original_ptx);
	if (!patched_opt) {
		SPDLOG_ERROR("Failed to patch fatbin PTXs");
		return -EIO;
	}
	auto patched_ptx = std::move(*patched_opt);

	std::map<std::string, std::vector<uint8_t>> compiled_ptx;
	if (int rc = compile_ptxs(impl, patched_ptx, compiled_ptx); rc != 0)
		return rc;

	std::vector<std::shared_ptr<ptx_in_module>> context_ptxs;
	std::set<std::string> loaded_modules;
	for (const auto &[name, ptx_and_trampoline_flag] : patched_ptx) {
		const auto &[ptx, added_trampoline] = ptx_and_trampoline_flag;
		(void)ptx;
		auto compiled_itr = compiled_ptx.find(name);
		if (compiled_itr == compiled_ptx.end()) {
			SPDLOG_ERROR("Missing compiled PTX for {}", name);
			return -EIO;
		}
		const auto &compiled_elf = compiled_itr->second;
		const auto key =
			sha256(compiled_elf.data(), compiled_elf.size());
		if (loaded_modules.contains(key)) {
			SPDLOG_INFO("Module {} found in cache", name);
			continue;
		} else {
			CUmodule module;
			SPDLOG_INFO("Loading module: {}, not found in cache",
				    name);
			char error_buf[8192] = { 0 }, info_buf[8192] = { 0 };
			CUjit_option options[] = {
				CU_JIT_INFO_LOG_BUFFER,
				CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
				CU_JIT_ERROR_LOG_BUFFER,
				CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
			};
			void *option_values[] = {
				(void *)info_buf, (void *)std::size(info_buf),
				(void *)error_buf, (void *)std::size(error_buf)
			};
			if (auto err = cuModuleLoadDataEx(
				    &module, compiled_elf.data(),
				    std::size(options), options, option_values);
			    err != CUDA_SUCCESS) {
				SPDLOG_ERROR("Unable to compile module {}: {}",
					     name, (int)err);
				SPDLOG_ERROR("Info: {}", info_buf);
				SPDLOG_ERROR("Error: {}", error_buf);
				return -EIO;
			}
			auto ptr = std::make_shared<ptx_in_module>(module,
								   context);
			if (added_trampoline) {
				if (!impl.map_basic_info.has_value()) {
					SPDLOG_ERROR(
						"map_basic_info is not initialized before loading trampoline for {}",
						name);
					return -EINVAL;
				}
				CUdeviceptr const_data_ptr, map_basic_info_ptr;
				size_t const_data_size, map_basic_info_size;
				SPDLOG_INFO("Copying trampoline data to device");
				auto cuda_ok = [&](CUresult err, const char *msg) {
					if (err == CUDA_SUCCESS)
						return true;
					SPDLOG_ERROR("{}: {}", msg, (int)err);
					return false;
				};
				if (!cuda_ok(cuModuleGetGlobal(&const_data_ptr,
							       &const_data_size,
							       module, "constData"),
					     "Unable to get pointer of constData") ||
				    !cuda_ok(cuModuleGetGlobal(&map_basic_info_ptr,
							       &map_basic_info_size,
							       module, "map_info"),
					     "Unable to get pointer of map_info") ||
				    !cuda_ok(cuMemcpyHtoD(const_data_ptr,
							  &impl.shared_mem_ptr,
							  const_data_size),
					     "Unable to copy constData pointer to device") ||
				    !cuda_ok(cuMemcpyHtoD(map_basic_info_ptr,
							  impl.map_basic_info->data(),
							  map_basic_info_size),
					     "Unable to copy map_info to device")) {
					return -EIO;
				}
				SPDLOG_INFO(
					"Trampoline data copied: constData={:x} ({}B) map_info={:x} ({}B) shared_mem_ptr={:x}",
					(uintptr_t)const_data_ptr, const_data_size,
					(uintptr_t)map_basic_info_ptr, map_basic_info_size,
					(uintptr_t)impl.shared_mem_ptr);
			}
			loaded_modules.emplace(key);
			context_ptxs.push_back(std::move(ptr));
			SPDLOG_INFO("Loaded module: {}", name);
		}
	}
	ptxs_by_context.emplace(context, std::move(context_ptxs));
	return 0;
}

} // namespace bpftime::attach
