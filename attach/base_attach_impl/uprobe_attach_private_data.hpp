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
		char module[4096] = {};
		void *pc = nullptr;
		int rc = bpftime_uprobe_target(std::string(spec).c_str(), module, &pc);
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
