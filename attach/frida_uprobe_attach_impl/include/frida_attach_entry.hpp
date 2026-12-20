#ifndef _BPFTIME_FRIDA_ATTACH_ENTRY_HPP
#define _BPFTIME_FRIDA_ATTACH_ENTRY_HPP

#include "frida_uprobe_attach_impl.hpp"
#include <utility>
namespace bpftime
{
namespace attach
{
// Used to represent an attach entry faced to users. It's related with a unique
// id, and holds a callback provided by the user
class frida_attach_entry {
	int self_id;
	uprobe_attach_entry_callback callback;

	void *function;

	class frida_internal_attach_entry *internal_attach;
	friend class frida_attach_impl;
	friend class frida_internal_attach_entry;

	template <int callback_index>
	void run_callback(const pt_regs &regs) const
	{
		struct func_ip_scope {
			uintptr_t previous;
			~func_ip_scope()
			{
				current_thread_attach_func_ip = previous;
			}
		} scope{ current_thread_attach_func_ip };
		if constexpr (callback_index == ATTACH_UPROBE_INDEX ||
			      callback_index == ATTACH_URETPROBE_INDEX)
			current_thread_attach_func_ip =
				reinterpret_cast<uintptr_t>(function);
		else
			current_thread_attach_func_ip = 0;

		if (const auto *direct =
			    std::get_if<callback_variant>(&callback)) {
			if (const auto *fn =
				    std::get_if<callback_index>(direct))
				(*fn)(regs);
		} else if (const auto *args =
				   std::get_if<ebpf_callback_args>(&callback)) {
			uint64_t ret = 0;
			int err = args->ebpf_cb((void *)&regs, sizeof(regs),
						&ret);
			if (err < 0)
				SPDLOG_ERROR("Unable to run ebpf callback: {}",
					     err);
		}
	}

    public:
	// Get the specific attach type of this attach entry
	// Could be ATTACH_UPROBE, ATTACH_URETPROBE, ATTACH_UPROBE_OVERRIDE
	int get_type() const
	{
		if (const auto *direct =
			    std::get_if<callback_variant>(&callback))
			return from_cb_idx_to_attach_type(direct->index());
		if (const auto *args =
			    std::get_if<ebpf_callback_args>(&callback))
			return args->attach_type;
		return -EINVAL;
	}
	frida_attach_entry(const frida_attach_entry &) = delete;
	frida_attach_entry &operator=(const frida_attach_entry &) = delete;
	// Create this attach entry with its id, callback function, and function
	// address to hook
	frida_attach_entry(int id, uprobe_attach_entry_callback &&cb,
			   void *function)
		: self_id(id), callback(std::move(cb)), function(function)
	{
	}
	frida_attach_entry(frida_attach_entry &&) = default;
};
} // namespace attach
} // namespace bpftime

#endif
