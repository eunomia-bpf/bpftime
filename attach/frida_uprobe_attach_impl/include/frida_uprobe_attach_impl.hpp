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
static_assert(sizeof(stack_walk_data) == sizeof(frida_stack_walk_data));
static_assert(offsetof(stack_walk_data, count) ==
	      offsetof(frida_stack_walk_data, count));
static_assert(offsetof(stack_walk_data, frames) ==
	      offsetof(frida_stack_walk_data, frames));

class frida_attach_impl final : public base_attach_impl {
	frida_manager manager{};

	template <class F>
	int attach_at(void *addr, int type, F &&cb, bool unified = false)
	{
		struct link : frida_link {
			F fn;
		};
		auto *node = new (std::nothrow) link{ {}, std::move(cb) };
		if (!node)
			return -ENOMEM;
		node->destroy = [](frida_link *p) {
			delete static_cast<link *>(p);
		};
		node->invoke = [](frida_link *p, bpftime_pt_regs *regs) {
			auto &fn = static_cast<link *>(p)->fn;
			if constexpr (std::is_same_v<F, uprobe_callback>)
				fn(*regs);
			else {
				uint64_t ret = 0;
				bool replace = p->kind == FRIDA_REPLACE;
				if (fn(regs, sizeof(*regs), &ret) >= 0 &&
				    replace)
					bpftime_set_retval(ret);
			}
		};
		int err = frida_prepare(&manager, addr, type, unified, node);
		if (err) {
			delete node;
			return err;
		}
		return frida_bind(&manager, node, allocate_id());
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
		frida_helpers(&reg, [](void *p, unsigned id, const char *name,
				       frida_helper fn) {
			(*static_cast<ebpf_helper_register_callback *>(p))(
				id, name, fn);
		});
	}
	void *call_attach_specific_function(const std::string &name,
					    void *data) override
	{
		return frida_stack(manager.tracer, name.data(), name.size(),
				   data, stack_walk_data::max_frames);
	}
	bool is_module_mapped(const char *name) const override
	{
		return bpftime::attach::is_module_mapped(name);
	}
};
} // namespace bpftime::attach
