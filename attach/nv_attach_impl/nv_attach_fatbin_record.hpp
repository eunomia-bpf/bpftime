#pragma once
#include <cuda.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace bpftime::attach
{
// Wave 2 callers still index the CUDA registration records by host address.
struct variable_info {
	std::string symbol_name;
	CUdeviceptr ptr;
	size_t size;
};
using module_ptr = std::shared_ptr<CUmod_st>;
struct fatbin_record {
	std::vector<module_ptr> ptxs;
	std::map<void *, variable_info> variable_addr_to_symbol;
	std::map<void *, CUfunction> function_addr_to_symbol;
	std::map<std::string, std::string> original_ptx;
	bool ptx_loaded = false;
	void try_loading_ptxs(class nv_attach_impl &);
	bool find_and_fill_variable_info(void *ptr, const char *name);
	bool find_and_fill_function_info(void *ptr, const char *name);
};
} // namespace bpftime::attach
