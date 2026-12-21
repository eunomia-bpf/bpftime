/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once
#include "uprobe_attach_types.hpp"
#include "uprobe_attach_private_data.hpp"
#include <memory>
#include <unordered_map>

namespace bpftime::attach::trap
{
using attach_iterate_callback = std::function<void(int, const void *, int)>;
extern "C" {
int bpftime_trap_attach(uintptr_t, int, uintptr_t, int, void *);
int bpftime_trap_detach(uintptr_t, uintptr_t, int, bool *);
void bpftime_trap_retire(uintptr_t, uintptr_t, const void *);
void bpftime_trap_prepare();
bool bpftime_trap_valid(uintptr_t);
uint64_t bpftime_trap_count(int);
}
// Helper implementations registered through register_custom_helpers
extern "C" uint64_t bpftime_trap_get_func_arg(uint64_t ctx, uint32_t n,
					      uint64_t *value, uint64_t,
					      uint64_t) noexcept;
extern "C" uint64_t bpftime_trap_get_func_ret(uint64_t ctx, uint64_t *value,
					      uint64_t, uint64_t,
					      uint64_t) noexcept;
extern "C" uint64_t bpftime_trap_get_retval(uint64_t, uint64_t, uint64_t,
					    uint64_t, uint64_t) noexcept;
inline uint64_t split_write_count()
{
	return bpftime_trap_count(0);
}
inline uint64_t thread_slot_exhaustion_count()
{
	return bpftime_trap_count(1);
}
inline uint64_t trap_callback_exception_count()
{
	return bpftime_trap_count(2);
}
inline std::optional<std::string> check_probe_target(const void *addr)
{
	if (!bpftime_trap_valid((uintptr_t)addr))
		return addr ? "unsupported entry instruction" :
			      "address is null";
	return std::nullopt;
}

// Only the C++ callback objects and existing runtime TLS cross this boundary.
extern "C" __attribute__((used)) inline void **bpftime_trap_tls(int delta)
{
	static thread_local void *slot
		__attribute__((tls_model("initial-exec")));
	signal_handler_depth += delta;
	return &slot;
}

using callback = std::variant<uprobe_callback, ebpf_run_callback>;
struct trap_entry {
	const void *addr;
	int type;
	callback cb;
};

struct trap_invocation;
inline thread_local trap_invocation *current_trap_callback
	__attribute__((tls_model("initial-exec"))) = nullptr;

struct trap_invocation {
	const void *data;
	trap_invocation *previous = current_trap_callback;
	signal_callback_context *previous_context = current_signal_callback;
	// Self-teardown keeps the callable in place until this invocation exits.
	std::unique_ptr<trap_entry> deferred;

	trap_invocation(const void *cb, signal_callback_context &context)
		: data(cb)
	{
		current_signal_callback = &context;
		current_trap_callback = this;
	}
	~trap_invocation()
	{
		current_trap_callback = previous;
		current_signal_callback = previous_context;
	}
};

extern "C" __attribute__((used)) inline int
bpftime_trap_invoke(void *data, const pt_regs *regs, uintptr_t ip,
		    void (*replace)(uint64_t, uint64_t) noexcept)
{
	if (process_attach_callbacks_suppressed.load(std::memory_order_acquire))
		return 0;
	signal_callback_context context{ ip, std::nullopt, replace };
	trap_invocation invocation(data, context);
	auto &cb = *static_cast<callback *>(data);
	int rc = 0;
	if (auto *fn = std::get_if<uprobe_callback>(&cb))
		(*fn)(*regs);
	else {
		uint64_t ret = 0;
		rc = std::get_if<ebpf_run_callback>(&cb)->operator()(
			const_cast<pt_regs *>(regs), sizeof(*regs), &ret);
	}
	return rc;
}

class trap_attach_impl final : public base_attach_impl {
	std::unordered_map<int, std::unique_ptr<trap_entry>> attaches;

	template <class F> int attach(void *addr, int type, F &&fn)
	{
		if (current_signal_callback)
			return -EOPNOTSUPP;
		if (!addr || !fn)
			return -EINVAL;
		int id = allocate_id();
		auto e = std::make_unique<trap_entry>(addr, type, std::move(fn));
		auto *cb = &e->cb;
		attaches.emplace(id, std::move(e));
		int rc = bpftime_trap_attach((uintptr_t)this, id,
					     (uintptr_t)addr, type, cb);
		if (rc < 0)
			attaches.erase(id);
		return rc;
	}

    public:
	trap_attach_impl() = default;
	trap_attach_impl(const trap_attach_impl &) = delete;
	trap_attach_impl &operator=(const trap_attach_impl &) = delete;
	~trap_attach_impl() override
	{
		// Visit each record once, even if its site is already gone.
		auto *active = current_trap_callback;
		const void *self = active ? active->data : nullptr;
		for (auto &[id, e] : attaches) {
			auto addr = (uintptr_t)e->addr;
			bool removed = false;
			if (!current_signal_callback)
				bpftime_trap_detach((uintptr_t)this, addr, 0,
						    &removed);
			if (!removed)
				bpftime_trap_retire((uintptr_t)this, addr, self);
			if (&e->cb == self)
				active->deferred = std::move(e);
		}
	}
	static void prepare_thread()
	{
		bpftime_trap_prepare();
	}
	bool runs_in_signal_context() const override
	{
		return true;
	}
	int create_uprobe_at(void *addr, uprobe_callback &&cb)
	{
		return attach(addr, ATTACH_UPROBE, std::move(cb));
	}
	int create_uretprobe_at(void *addr, uretprobe_callback &&cb)
	{
		return attach(addr, ATTACH_URETPROBE, std::move(cb));
	}
	int create_uprobe_override_at(void *addr, uprobe_override_callback &&cb)
	{
		return attach(addr, ATTACH_UPROBE_OVERRIDE, std::move(cb));
	}
	int attach_at_with_ebpf_callback(void *addr, ebpf_callback_args &&cb)
	{
		return attach(addr, cb.attach_type, std::move(cb.ebpf_cb));
	}
	int create_attach_with_ebpf_callback(ebpf_run_callback &&cb,
					     const attach_private_data &data,
					     int type) override
	{
		if (current_signal_callback)
			return -EOPNOTSUPP;
		if (!cb)
			return -EINVAL;
		int err = 0;
		auto *sub = check_uprobe_private_data(data, &err);
		if (!sub)
			return err;
		return dispatch_uprobe_attach(
			[this](void *addr, ebpf_callback_args &&args) {
				return attach_at_with_ebpf_callback(
					addr, std::move(args));
			},
			(void *)sub->addr, std::move(cb), type);
	}
	void iterate_attaches(attach_iterate_callback cb)
	{
		for (const auto &[id, e] : attaches)
			cb(id, e->addr, e->type);
	}
	int detach_by_func_addr(const void *addr)
	{
		if (current_signal_callback)
			return -EOPNOTSUPP;
		bool removed = false;
		int rc = bpftime_trap_detach((uintptr_t)this, (uintptr_t)addr,
					     0, &removed);
		if (removed)
			std::erase_if(attaches, [addr](auto &it) {
				return it.second->addr == addr;
			});
		return rc;
	}
	int detach_by_id(int id) override
	{
		if (current_signal_callback)
			return -EOPNOTSUPP;
		auto it = attaches.find(id);
		if (it == attaches.end())
			return -ENOENT;
		bool removed = false;
		int rc = bpftime_trap_detach((uintptr_t)this,
					     (uintptr_t)it->second->addr, id,
					     &removed);
		if (removed)
			attaches.erase(it);
		return rc;
	}
	void register_custom_helpers(ebpf_helper_register_callback add) override
	{
		add(BPF_FUNC_get_func_arg, "bpf_get_func_arg",
		    bpftime_trap_get_func_arg);
		add(BPF_FUNC_get_func_ret, "bpf_get_func_ret_id",
		    bpftime_trap_get_func_ret);
		add(BPF_FUNC_get_retval, "bpf_get_retval",
		    bpftime_trap_get_retval);
	}
};
} // namespace bpftime::attach::trap
