/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once

#include "frida_entry.h"
#include <uprobe_attach_types.hpp>
#include <uprobe_attach_private_data.hpp>
namespace bpftime::attach
{
class frida_attach_impl final : public base_attach_impl {
	frida_manager manager{};

	template <class F>
	int attach_at(void *addr, int type, F &&cb, bool unified = false)
	{
		auto *fn = new (std::nothrow) F(std::move(cb));
		if (!fn)
			return -ENOMEM;
		auto run = [](void *p, void *mem, size_t n, uint64_t *out) noexcept {
			if constexpr (std::is_same_v<F, uprobe_callback>) {
				(*static_cast<F *>(p))(*static_cast<pt_regs *>(mem));
				return 0;
			} else
				return (*static_cast<F *>(p))(mem, n, out);
		};
		int rc = frida_attach(&manager, addr, type, unified, allocate_id(),
				      run, fn, [](void *p) { delete static_cast<F *>(p); });
		if (rc < 0)
			delete fn;
		return rc;
	}

    public:
	explicit frida_attach_impl(bool fuzzy = false)
	{
		frida_init(&manager, fuzzy);
	}
	~frida_attach_impl() override
	{
		frida_destroy(&manager);
	}
	frida_attach_impl(const frida_attach_impl &) = delete;
	frida_attach_impl &operator=(const frida_attach_impl &) = delete;
	int create_uprobe_at(void *addr, uprobe_callback &&cb)
	{
		return attach_at(addr, ATTACH_UPROBE, std::move(cb));
	}
	int create_uretprobe_at(void *addr, uretprobe_callback &&cb)
	{
		return attach_at(addr, ATTACH_URETPROBE, std::move(cb));
	}
	int create_uprobe_override_at(void *addr, uprobe_override_callback &&cb)
	{
		return attach_at(addr, ATTACH_UPROBE_OVERRIDE, std::move(cb));
	}
	int attach_at_with_ebpf_callback(void *addr, ebpf_callback_args &&cb)
	{
		return attach_at(addr, cb.attach_type, std::move(cb.ebpf_cb));
	}
	int detach_by_func_addr(const void *addr)
	{
		return frida_detach_address(&manager, addr);
	}
	int detach_by_id(int id) override
	{
		return frida_detach_id(&manager, id);
	}
	int create_attach_with_ebpf_callback(ebpf_run_callback &&cb,
					     const attach_private_data &data,
					     int type) override
	{
		int err = 0;
		auto *sub = check_uprobe_private_data(data, &err);
		return sub ? attach_at((void *)(uintptr_t)sub->addr, type,
				       std::move(cb), true) :
			     err;
	}
	void register_custom_helpers(ebpf_helper_register_callback reg) override
	{
		frida_helpers(nullptr, [](void *p, unsigned id, const char *name,
					 bpftime_attach_helper_fn fn) noexcept {
			return (*static_cast<ebpf_helper_register_callback *>(p))(id, name, fn);
		}, &reg);
	}
	void *call_attach_specific_function(const std::string &name,
					    void *data) override
	{
		auto *walk = static_cast<stack_walk_data *>(data);
		if (!walk || name != "generate_stack")
			return nullptr;
		walk->count = frida_stack(&manager, walk->frames, walk->max_frames);
		return walk->count ? data : nullptr;
	}
	bool is_module_mapped(const char *name) const override
	{
		return bpftime::attach::is_module_mapped(name);
	}
};
} // namespace bpftime::attach
