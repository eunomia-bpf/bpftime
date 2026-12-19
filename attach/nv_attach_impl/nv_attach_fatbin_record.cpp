#include "nv_attach_fatbin_record.hpp"
#include "cuda.h"
#include "nvPTXCompiler.h"
#include "nv_attach_utils.hpp"
#include "spdlog/spdlog.h"
#include "cuda_module_image.hpp"
#include "nv_attach_impl.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <dlfcn.h>
#include <iterator>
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
	CUDA_DRIVER_CHECK_NO_EXCEPTION(cuModuleUnload(this->module_ptr),
				       "Unable to unload module");
}

bool fatbin_record::find_and_fill_variable_info(void *ptr,
						const char *symbol_name)
{
	for (const auto &ptx : ptxs) {
		CUdeviceptr dptr;
		size_t size;
		auto err = cuModuleGetGlobal(&dptr, &size, ptx->module_ptr,
					     symbol_name);
		if (err == CUDA_SUCCESS) {
			variable_addr_to_symbol[ptr] =
				variable_info{ .symbol_name =
						       std::string(symbol_name),
					       .ptr = dptr,
					       .size = size,
					       .ptx = ptx.get() };
			return true;
		} else if (err == CUDA_ERROR_NOT_FOUND) {
			continue;
		} else {
			SPDLOG_ERROR("Unable to lookup symbol: {}", (int)err);
			return false;
		}
	}
	return false;
}
bool fatbin_record::find_and_fill_function_info(void *ptr,
						const char *symbol_name)
{
	for (const auto &ptx : ptxs) {
		CUfunction func;
		auto err = cuModuleGetFunction(&func, ptx->module_ptr,
					       symbol_name);
		if (err == CUDA_SUCCESS) {
			function_addr_to_symbol[ptr] =
				kernel_info{ .symbol_name =
						     std::string(symbol_name),
					     .func = func,
					     .ptx = ptx.get() };
			return true;
		} else if (err == CUDA_ERROR_NOT_FOUND) {
			continue;
		} else {
			SPDLOG_ERROR("Unable to lookup function: {}", (int)err);
			return false;
		}
	}
	return false;
}

std::optional<std::map<std::string, std::vector<uint8_t>>>
fatbin_record::compile_ptxs(
	class nv_attach_impl &impl,
	std::map<std::string, std::tuple<std::string, bool>> patched_ptx,
	bool synchronous)
{
	std::string sm_arch = get_gpu_sm_arch();
	SPDLOG_INFO("Compiling PTXs with sm_arch {}", sm_arch);

	unsigned major, minor;
	if (nvPTXCompileResult ver_err = nvPTXCompilerGetVersion(&major, &minor);
	    ver_err != NVPTXCOMPILE_SUCCESS) {
		SPDLOG_ERROR(
			"Unable to get nvPTXCompiler version: error code {}",
			(int)ver_err);
		return std::nullopt;
	}
	SPDLOG_INFO("Compiler version: {}.{}", major, minor);

	std::map<std::string, std::vector<uint8_t>> compiled_ptx;
	const auto &handler = impl.ptx_compiler;
	std::mutex map_lock;
	std::atomic<bool> failed{ false };
	std::vector<
		const std::pair<const std::string, std::tuple<std::string, bool>> *>
		items;
	items.reserve(patched_ptx.size());
	for (const auto &kv : patched_ptx)
		items.push_back(&kv);
	auto compile_one = [&](size_t idx) {
		if (failed.load(std::memory_order_relaxed))
			return;
		const auto &[name, ptx_and_trampoline_flag] = *items[idx];
		const auto &ptx = std::get<0>(ptx_and_trampoline_flag);
		const auto ptx_fixed = rewrite_ptx_target(ptx, sm_arch);
		auto sha256_string =
			sha256(ptx_fixed.data(), ptx_fixed.size());
		bool cache_hit = false;
		{
			std::lock_guard<std::mutex> _guard(map_lock);
			if (auto itr = this->ptx_pool->find(sha256_string);
			    itr != this->ptx_pool->end()) {
				compiled_ptx[name] = itr->second;
				cache_hit = true;
			}
		}
		if (cache_hit) {
			SPDLOG_INFO("PTX {} ({}) found in cache", name,
				    sha256_string);
			return;
		}
		SPDLOG_INFO("Start compiling {}, not found in cache", name);
		auto compiler = handler.create();
		if (!compiler) {
			SPDLOG_ERROR(
				"Unable to create nv_attach_impl_ptx_compiler for {}",
				name);
			failed.store(true, std::memory_order_relaxed);
			return;
		}
		std::string gpu_name = "--gpu-name=" + sm_arch;
		const char *compile_options[] = { gpu_name.c_str(),
						  "--verbose", "-O3" };
		if (auto err = handler.compile(compiler, ptx_fixed.c_str(),
					       compile_options,
					       std::size(compile_options));
		    err != 0) {
			SPDLOG_ERROR("Unable to compile {}: {}, error = {}",
				     name, err,
				     handler.get_error_log(compiler));
			handler.destroy(compiler);
			failed.store(true, std::memory_order_relaxed);
			return;
		}
		SPDLOG_DEBUG("Info: {}", handler.get_info_log(compiler));
		uint8_t *data;
		size_t size;
		handler.get_compiled_program(compiler, &data, &size);
		std::vector<uint8_t> compiled_program(data, data + size);
		handler.destroy(compiler);
		std::lock_guard<std::mutex> _guard(map_lock);
		compiled_ptx[name] = compiled_program;
		this->ptx_pool->insert(
			std::make_pair(sha256_string, compiled_program));
		SPDLOG_INFO("Compile of {} done", name);
	};
	if (synchronous) {
		for (size_t idx = 0; idx < items.size(); ++idx)
			compile_one(idx);
	} else {
		run_parallel_indexed(items.size(), compile_one);
	}
	if (failed.load(std::memory_order_relaxed))
		return std::nullopt;
	return compiled_ptx;
}
int fatbin_record::try_loading_ptxs(class nv_attach_impl &impl,
				    bool synchronous)
{
	if (ptx_loaded)
		return 0;
	if (impl.shared_mem_ptr == 0) {
		SPDLOG_ERROR(
			"shared_mem_ptr is not initialized before loading PTX");
		return -1;
	}
	SPDLOG_INFO("Loading & patching current fatbin..");

	auto patched_opt = impl.hack_fatbin(original_ptx, synchronous);
	if (!patched_opt) {
		SPDLOG_ERROR("Failed to patch fatbin PTXs");
		return -1;
	}
	auto patched_ptx = std::move(*patched_opt);

	auto compiled_opt = compile_ptxs(impl, patched_ptx, synchronous);
	if (!compiled_opt) {
		SPDLOG_ERROR("Failed to compile patched PTXs");
		return -1;
	}
	const auto &compiled_ptx = *compiled_opt;

	for (const auto &[name, ptx_and_trampoline_flag] : patched_ptx) {
		const auto &[ptx, added_trampoline] = ptx_and_trampoline_flag;
		(void)ptx;
		auto compiled_itr = compiled_ptx.find(name);
		if (compiled_itr == compiled_ptx.end()) {
			SPDLOG_ERROR("Missing compiled PTX for {}", name);
			return -1;
		}
		const auto &compiled_elf = compiled_itr->second;
		auto sha256_string =
			sha256(compiled_elf.data(), compiled_elf.size());
		if (auto itr = module_pool->find(sha256_string);
		    itr != module_pool->end()) {
			SPDLOG_INFO("Module {} found in cache", name);
			ptxs.push_back(itr->second);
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
			ScopedDriverLoadGuard load_guard;
			if (auto err = cuModuleLoadDataEx(
				    &module, compiled_elf.data(),
				    std::size(options), options, option_values);
			    err != CUDA_SUCCESS) {
				SPDLOG_ERROR("Unable to compile module {}: {}",
					     name, (int)err);
				SPDLOG_ERROR("Info: {}", info_buf);
				SPDLOG_ERROR("Error: {}", error_buf);
				return -1;
			}
			if (added_trampoline) {
				if (!impl.map_basic_info.has_value()) {
					SPDLOG_ERROR(
						"map_basic_info is not initialized before loading trampoline for {}",
						name);
					CUDA_DRIVER_CHECK_NO_EXCEPTION(
						cuModuleUnload(module),
						"Unable to unload module");
					return -1;
				}
				CUdeviceptr const_data_ptr, map_basic_info_ptr;
				size_t const_data_size, map_basic_info_size;
				SPDLOG_INFO("Copying trampoline data to device");
				auto cuda_ok = [&](CUresult err, const char *msg) {
					if (err == CUDA_SUCCESS)
						return true;
					SPDLOG_ERROR("{}: {}", msg, (int)err);
					CUDA_DRIVER_CHECK_NO_EXCEPTION(
						cuModuleUnload(module),
						"Unable to unload module");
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
					return -1;
				}
				SPDLOG_INFO(
					"Trampoline data copied: constData={:x} ({}B) map_info={:x} ({}B) shared_mem_ptr={:x}",
					(uintptr_t)const_data_ptr, const_data_size,
					(uintptr_t)map_basic_info_ptr, map_basic_info_size,
					(uintptr_t)impl.shared_mem_ptr);
			}
			auto ptr = std::make_shared<ptx_in_module>(module);
			module_pool->insert(std::make_pair(sha256_string, ptr));
			ptxs.push_back(ptr);
			SPDLOG_INFO("Loaded module: {}", name);
		}
	}
	ptx_loaded = true;
	return 0;
}

} // namespace bpftime::attach
