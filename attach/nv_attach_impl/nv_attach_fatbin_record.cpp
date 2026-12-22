#include "nv_attach_impl.hpp"
#include <spdlog/spdlog.h>

namespace bpftime::attach
{
bool fatbin_record::find_and_fill_variable_info(void *ptr, const char *name)
{
	for (const auto &mod : ptxs) {
		variable_info info{ name, 0, 0 };
		auto rc = cuModuleGetGlobal(&info.ptr, &info.size, mod.get(), name);
		if (rc == CUDA_ERROR_NOT_FOUND)
			continue;
		if (rc == CUDA_SUCCESS)
			variable_addr_to_symbol[ptr] = std::move(info);
		return rc == CUDA_SUCCESS;
	}
	return false;
}

bool fatbin_record::find_and_fill_function_info(void *ptr, const char *name)
{
	for (const auto &mod : ptxs) {
		CUfunction func;
		auto rc = cuModuleGetFunction(&func, mod.get(), name);
		if (rc == CUDA_ERROR_NOT_FOUND)
			continue;
		if (rc == CUDA_SUCCESS)
			function_addr_to_symbol[ptr] = func;
		return rc == CUDA_SUCCESS;
	}
	return false;
}

void fatbin_record::try_loading_ptxs(nv_attach_impl &impl)
{
	if (ptx_loaded || !impl.shared_mem_ptr)
		return;
	auto patched = impl.hack_fatbin(original_ptx);
	if (!patched)
		return;

	// Patch and compile in parallel, then load on the calling CUDA context.
	struct job {
		const std::string &ptx;
		bool trampoline;
		const std::vector<uint8_t> *elf;
	};
	std::vector<job> jobs;
	for (const auto &item : *patched) {
		const auto &[ptx, trampoline] = item.second;
		jobs.push_back({ ptx, trampoline, nullptr });
	}
	auto sm = get_gpu_sm_arch();
	std::string gpu = "--gpu-name=" + sm;
	auto &api = impl.ptx_compiler;
	std::mutex mutex;
	run_parallel_indexed(jobs.size(), [&](size_t i) {
		auto &j = jobs[i];
		auto input = rewrite_ptx_target(j.ptx, sm);
		auto key = sha256(input.data(), input.size());
		{
			std::lock_guard guard(mutex);
			auto it = impl.ptx_pool.find(key);
			if (it != impl.ptx_pool.end()) {
				j.elf = &it->second;
				return;
			}
		}
		std::unique_ptr<nv_attach_impl_ptx_compiler, decltype(api.destroy)>
			compiler(api.create(), api.destroy);
		const char *args[] = { gpu.c_str(), "--verbose", "-O3" };
		if (!compiler)
			return;
		if (api.compile(compiler.get(), input.c_str(), args, std::size(args))) {
			SPDLOG_ERROR("PTX compilation failed: {}",
				     api.get_error_log(compiler.get()));
			return;
		}
		uint8_t *data = nullptr;
		size_t size = 0;
		if (api.get_compiled_program(compiler.get(), &data, &size) ||
		    !data || !size)
			return;
		std::lock_guard guard(mutex);
		j.elf = &impl.ptx_pool.try_emplace(key, data, data + size).first->second;
	});

	std::vector<module_ptr> loaded;
	const auto &maps = impl.map_basic_info;
	for (const auto &j : jobs) {
		if (!j.elf)
			return;
		auto key = sha256(j.elf->data(), j.elf->size());
		auto &module = impl.module_pool[key];
		if (!module) {
			auto raw = nv_load_module(j.elf->data(),
				j.trampoline ? impl.shared_mem_ptr : 0,
				maps ? maps->data() : nullptr,
				maps ? maps->size() * sizeof(MapBasicInfo) : 0);
			if (!raw) {
				SPDLOG_ERROR("Failed to load patched CUDA module");
				return;
			}
			module.reset(static_cast<CUmodule>(raw), cuModuleUnload);
		}
		loaded.push_back(module);
	}
	ptxs = std::move(loaded);
	ptx_loaded = true;
}
} // namespace bpftime::attach
