/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once

#include "bpftime_config.hpp"
#include <ebpf-vm.h>
#include <optional>
#include <vector>
#include <string>
namespace bpftime
{

inline thread_local std::optional<uint64_t> current_thread_bpf_cookie;
inline thread_local std::optional<uint64_t> current_thread_tail_call_ret;
// Innermost bpftime_prog_exec context, absent outside execution. Tail calls
// distinguish host memory from BPF stack replacements and restore it on return.
struct exec_context_info {
	const void *ptr;
	size_t size;
};
inline thread_local std::optional<exec_context_info> current_thread_exec_ctx;
class bpftime_prog {
    public:
	const char *prog_name() const
	{
		return name.c_str();
	}
	void set_prog_fd(int fd) noexcept
	{
		state.fd = fd;
	}
	int get_prog_fd() const noexcept
	{
		return state.fd;
	}
	uint8_t get_async_audit_bits() const noexcept
	{
		return state.async_bits;
	}
	// Low four ASYNC_FLAG bits keyed by prog_array_gen.
	uint8_t get_async_flags(uint64_t gen) const noexcept
	{
		auto s = __atomic_load_n(&state.async_cache, __ATOMIC_ACQUIRE);
		return (s >> 4) == gen ? s & 15 : compute_async_flags_slow(gen);
	}
	bpftime_prog(const ebpf_inst *, size_t, const char *);
	bpftime_prog(const ebpf_inst *, size_t, const char *, runtime_config);
	bpftime_prog(const bpftime_prog &) = delete;
	bpftime_prog &operator=(const bpftime_prog &) = delete;
	~bpftime_prog();

	int bpftime_prog_load(bool jit);
	int bpftime_prog_unload();
	// Validate external calls and JIT before arming a signal probe.
	// Return -ENOTSUP for unaudited helpers or unavailable native code.
	int prepare_for_signal_execution();

	int bpftime_prog_exec(void *ctx, size_t len, uint64_t *result) const;
	int bpftime_prog_register_raw_helper(struct bpftime_helper_info info);
	const std::vector<ebpf_inst> &get_insns() const
	{
		return insns;
	}
	const ebpf_vm *get_vm() const
	{
		return vm;
	}
	int load_aot_object(const std::vector<uint8_t> &buf);
	bool is_cuda() const
	{
		return state.cuda;
	}
	bool is_rocm() const
	{
		return state.rocm;
	}

    private:
	int prepare(bool signal, const char *backend);
	std::string name;
	ebpf_vm *vm;
	mutable ProgState state{};
	uint8_t compute_async_flags_slow(uint64_t gen) const noexcept;
	ebpf_jit_fn fn = nullptr;
	std::vector<ebpf_inst> insns;
};

constexpr uint8_t ASYNC_AUDIT_ELIGIBLE = 1u, ASYNC_AUDIT_TAIL_CALL = 2u,
		  ASYNC_AUDIT_NEEDS_STACK = 4u;

constexpr uint8_t ASYNC_FLAG_TAIL_CALL = 1u, ASYNC_FLAG_ENTRY = 2u,
		  ASYNC_FLAG_CHAIN_OK = 4u, ASYNC_FLAG_STACK_SNAP = 8u;

using ::bpftime_audit_async_insns;
bool bpftime_try_offload_async_exec(const bpftime_prog *, const void *, size_t,
				    uint8_t depth, uint8_t flags) noexcept;

} // namespace bpftime
