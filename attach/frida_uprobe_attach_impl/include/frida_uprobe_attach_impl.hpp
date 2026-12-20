/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once

#include "frida_entry.h"
#include <uprobe_attach_types.hpp>
namespace bpftime::attach
{
// The frida uprobe attach implementation
class frida_attach_impl final : public base_attach_impl {
    public:
	explicit frida_attach_impl(bool fuzzy = false)
	{
		SPDLOG_DEBUG("Initializing frida attach manager");
		frida_init(&manager, fuzzy);
	}
	~frida_attach_impl() override
	{
		frida_destroy(&manager);
	}
	// Create a uprobe attach entry at the specified address
	int create_uprobe_at(void *addr, uprobe_callback &&cb);
	// Create a uretprobe attach entry at the specified address
	int create_uretprobe_at(void *addr, uretprobe_callback &&cb);
	// Create a uprobe override attach entry at the specified address
	int create_uprobe_override_at(void *addr,
				      uprobe_override_callback &&cb);
	// Attach at a certain function, with a ebpf function as callback
	int attach_at_with_ebpf_callback(void *addr, ebpf_callback_args &&cb);
	// Detach all attach entry at a specified function address
	int detach_by_func_addr(const void *func)
	{
		return frida_detach_address(&manager, func);
	}

	// Virtual functions
	int detach_by_id(int id) override
	{
		int err = frida_detach_id(&manager, id);
		if (err)
			SPDLOG_ERROR("Unable to find attach id {}", id);
		return err;
	}
	// Create an attach entry with ebpf callback. Frida runtime attach
	// failures return a negative errno so other runtime links stay active.
	int create_attach_with_ebpf_callback(
		ebpf_run_callback &&cb, const attach_private_data &private_data,
		int attach_type) override;
	frida_attach_impl(const frida_attach_impl &) = delete;
	frida_attach_impl &operator=(const frida_attach_impl &) = delete;
	void register_custom_helpers(ebpf_helper_register_callback) override;
	void *call_attach_specific_function(const std::string &name,
					    void *data) override;
	bool is_module_mapped(const char *module_name) const override;

    private:
	frida_manager manager{};
	template <class F> int attach_at(void *addr, int type, F &&cb);
};
} // namespace bpftime::attach
