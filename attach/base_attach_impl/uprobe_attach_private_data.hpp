/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once
#include "attach_private_data.hpp"
#include "uprobe_attach_utils.hpp"

namespace bpftime::attach
{
extern "C" int bpftime_uprobe_target(const char *, char *, void **);
struct uprobe_attach_private_data final : public attach_private_data {
	uint64_t addr = 0;
	std::string module_name;

	int initialize_from_string(const std::string_view &spec) override
	{
		// Keep the input and output disjoint in the same temporary.
		char small[512] = {};
		std::string large;
		char *module = small;
		size_t capacity = sizeof(small) / 2;
		if (spec.size() >= capacity ||
		    (spec.starts_with("/proc/") && spec.find("/map_files/") != spec.npos)) {
			capacity = 4096;
			if (spec.size() >= large.max_size() - capacity)
				return -EINVAL;
			large.resize(capacity + spec.size() + 1);
			module = large.data();
		}
		char *input = module + capacity;
		spec.copy(input, spec.size());
		void *pc = nullptr;
		int rc = bpftime_uprobe_target(input, module, &pc);
		if (!rc) {
			addr = reinterpret_cast<uintptr_t>(pc);
			module_name = module;
		}
		return rc;
	}

	inline std::string to_string() const override
	{
		if (module_name.empty())
			return std::to_string(addr);
		return module_name + ":" + std::to_string(addr);
	}
};

inline const uprobe_attach_private_data *
check_uprobe_private_data(const attach_private_data &data, int *err)
{
	auto *p = dynamic_cast<const uprobe_attach_private_data *>(&data);
	if (p && is_module_mapped(p->module_name.c_str()))
		return p;
	*err = -EINVAL;
	return nullptr;
}
} // namespace bpftime::attach
