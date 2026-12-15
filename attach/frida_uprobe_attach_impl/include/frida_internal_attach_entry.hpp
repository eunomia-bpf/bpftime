#ifndef _BPFTIME_FRIDA_INTERNAL_ATTACH_ENTRY_HPP
#define _BPFTIME_FRIDA_INTERNAL_ATTACH_ENTRY_HPP
#include "frida_attach_entry.hpp"
#include <frida-gum.h>
#include <vector>
#include "frida_uprobe_attach_impl.hpp"
namespace bpftime
{
namespace attach
{
// Used to represent an attach entry faced to frida. On a certain function, we
// can have either one replace attach, or one filter attach, or many uprobe
// attaches or uretprobe attaches. This entry was related with a function
// address
class frida_internal_attach_entry {
	void *function;
	GumInterceptor *interceptor = nullptr;
	std::vector<frida_attach_entry *> user_attaches;
	GumInvocationListener *uprobe_listener = nullptr;
	GumInvocationListener *uretprobe_listener = nullptr;
	// Set only after gum_interceptor_replace succeeds, so the destructor
	// reverts exactly the entries it replaced.
	bool is_replaced = false;

	friend class frida_attach_impl;

    public:
	// Whether the function `bpftime_set_retval` is invoked. If this is set
	// to true, the return value should be overrided by `user_ret`
	bool is_overrided = false;
	uint64_t user_ret = 0;
	override_return_set_callback override_return_callback;

	bool has_override() const;
	// Resolved entry address of the probed function. On ARM64 this is the
	// canonical PC handed to uprobe callbacks instead of Frida's
	// inline-hook trampoline address.
	void *get_function() const
	{
		return function;
	}
	int ensure_listener(int attach_type);
	// Runs the failable Frida listener/replace setup after construction.
	int init(int basic_attach_type);
	void run_filter_callback(const pt_regs &regs) const;
	void iterate_uprobe_callbacks(const pt_regs &regs) const;
	void iterate_uretprobe_callbacks(const pt_regs &regs) const;
	frida_internal_attach_entry(const frida_internal_attach_entry &) =
		delete;
	frida_internal_attach_entry &
	operator=(const frida_internal_attach_entry &) = delete;
	~frida_internal_attach_entry();
	frida_internal_attach_entry(void *function,
				    GumInterceptor *interceptor);
	frida_internal_attach_entry(frida_internal_attach_entry &&) = delete;
};
} // namespace attach
} // namespace bpftime
#endif
