// SPDX-License-Identifier: MIT
#pragma once
#include "rocm_probe.hpp"
#include <mutex>
#include <set>

namespace bpftime::attach
{
struct rocm_attach_data {
	std::string func_name;
	std::vector<ebpf_inst> instructions;
	std::vector<rocm_map_binding> maps;
	bool is_ret_probe = false;
};

class rocm_attach_impl {
	std::mutex mutex;
	std::set<int> ids;

    public:
	~rocm_attach_impl();
	int detach_by_id(int id);
	int attach(const rocm_attach_data &data);
};
} // namespace bpftime::attach
