#ifndef _BPFTIME_FRIDA_INTERNAL_ATTACH_ENTRY_HPP
#define _BPFTIME_FRIDA_INTERNAL_ATTACH_ENTRY_HPP
#include "frida_attach_entry.hpp"
#include <atomic>
#include <frida-gum.h>
#include <memory>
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
	struct fast_uprobe_slot {
		void *original_fn = nullptr;
		void *target_fn = nullptr;
		std::atomic<frida_internal_attach_entry *> entry{ nullptr };
	};

	void *function;
	GumInterceptor *interceptor;
	std::vector<frida_attach_entry *> user_attaches;
	GumInvocationListener *uprobe_listener = nullptr;
	GumInvocationListener *uretprobe_listener = nullptr;
	std::unique_ptr<fast_uprobe_slot> fast_slot;
	void *fast_thunk = nullptr;
	bool fast_uprobe_active = false;

	bool try_attach_fast_uprobe();
	void detach_fast_uprobe();

	friend class frida_attach_impl;

    public:
	static void *dispatch_fast_uprobe(void *slot_ptr,
					  const bpftime::pt_regs *regs);
	// Whether the function `bpftime_set_retval` is invoked. If this is set
	// to true, the return value should be overrided by `user_ret`
	bool is_overrided = false;
	uint64_t user_ret = 0;
	// Extra context when overriding the return value
	uint64_t user_ret_ctx = 0;
	override_return_set_callback override_return_callback;

	bool has_override() const;
	void ensure_listener(int attach_type);
	void run_filter_callback(const pt_regs &regs) const;
	void iterate_uprobe_callbacks(const pt_regs &regs) const;
	void iterate_uretprobe_callbacks(const pt_regs &regs) const;
	frida_internal_attach_entry(const frida_internal_attach_entry &) =
		delete;
	frida_internal_attach_entry &
	operator=(const frida_internal_attach_entry &) = delete;
	~frida_internal_attach_entry();
	frida_internal_attach_entry(void *function, int basic_attach_type,
				    GumInterceptor *interceptor);
	frida_internal_attach_entry(frida_internal_attach_entry &&) = default;
};
} // namespace attach
} // namespace bpftime
#endif
