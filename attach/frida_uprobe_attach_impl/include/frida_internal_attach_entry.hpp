#ifndef _BPFTIME_FRIDA_INTERNAL_ATTACH_ENTRY_HPP
#define _BPFTIME_FRIDA_INTERNAL_ATTACH_ENTRY_HPP
#include "frida_attach_entry.hpp"
#include <frida-gum.h>
#include "frida_flat_tables.hpp"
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
	frida_attach_entry
		*user_attaches[FRIDA_MAX_USER_ATTACHES_PER_FUNC] = {};
	std::size_t user_attach_count = 0;
	GumInvocationListener *uprobe_listener = nullptr;
	GumInvocationListener *uretprobe_listener = nullptr;
	// Set only after gum_interceptor_replace succeeds, so the destructor
	// reverts exactly the entries it replaced.
	bool is_replaced = false;

	friend class frida_attach_impl;

    public:
	bool has_override() const;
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
