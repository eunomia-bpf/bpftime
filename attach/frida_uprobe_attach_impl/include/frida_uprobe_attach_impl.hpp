/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_FRIDA_ATTACH_MANAGER_HPP
#define _BPFTIME_FRIDA_ATTACH_MANAGER_HPP

#include <variant>
#include <optional>
#include <memory>
#include <unordered_map>
#include <uprobe_attach_types.hpp>
namespace bpftime
{
namespace attach
{
#if defined(__linux__) && !defined(__CUDACC__)
__attribute__((tls_model("initial-exec")))
#endif
extern thread_local std::optional<void *>
	current_thread_gum_cpu_context;

// The frida uprobe attach implementation
class frida_attach_impl final : public base_attach_impl {
    public:
	explicit frida_attach_impl(bool use_fuzzy_backtracer = false);
	~frida_attach_impl();
	// Create a uprobe attach entry at the specified address
	int create_uprobe_at(void *func_addr, uprobe_callback &&cb);
	// Create a uretprobe attach entry at the specified address
	int create_uretprobe_at(void *func_addr, uretprobe_callback &&cb);
	// Create a uprobe override attach entry at the specified address
	int create_uprobe_override_at(void *func_addr,
				      uprobe_override_callback &&cb);
	// Attach at a certain function, with a ebpf function as callback
	int attach_at_with_ebpf_callback(void *func_addr,
					 ebpf_callback_args &&cb);
	// Detach all attach entry at a specified function address
	int detach_by_func_addr(const void *func);

	// Virtual functions
	int detach_by_id(int id) override;
	// Create an attach entry with ebpf callback. Frida runtime attach
	// failures return a negative errno so other runtime links stay active.
	int create_attach_with_ebpf_callback(
		ebpf_run_callback &&cb, const attach_private_data &private_data,
		int attach_type) override;
	frida_attach_impl(const frida_attach_impl &) = delete;
	frida_attach_impl &operator=(const frida_attach_impl &) = delete;
	void register_custom_helpers(
		ebpf_helper_register_callback register_callback) override;
	void *call_attach_specific_function(const std::string &name,
					    void *data) override;
	bool is_module_mapped(const char *module_name) const override;

    private:
	struct target;
	using callback = std::variant<uprobe_callback, ebpf_run_callback>;
	struct attachment {
		int id, type;
		target *owner;
		callback fn;
	};

	void *interceptor;
	void *backtracer;
	std::unordered_map<int, attachment> attaches;
	std::unordered_map<void *, std::unique_ptr<target>> targets;

	int attach_at(void *func_addr, int type, callback &&cb);
};
} // namespace attach
} // namespace bpftime

#endif
