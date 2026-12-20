/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once

#include "bpftime_config.hpp"
#include <ebpf-vm.h>
#include <cstddef>
#include <optional>
#include <vector>
#include <string>
namespace bpftime
{

extern thread_local std::optional<uint64_t> current_thread_bpf_cookie;
extern thread_local std::optional<uint64_t> current_thread_tail_call_ret;
// Pointer and size of the context memory passed to the innermost
// bpftime_prog::bpftime_prog_exec call running on this thread. Helpers
// (e.g. tail calls) use it to distinguish the host-owned entry context from
// a replacement context a program builds on its own BPF stack. Unset while
// no program is executing; nested exec calls restore the outer value on
// return.
struct exec_context_info {
	const void *ptr;
	size_t size;
};
extern thread_local std::optional<exec_context_info> current_thread_exec_ctx;
// executable program for bpf function
class bpftime_prog {
    public:
	const char *prog_name() const { return name.c_str(); }
	void set_prog_fd(int fd) noexcept { state.fd = fd; }
	int get_prog_fd() const noexcept { return state.fd; }
	uint8_t get_async_audit_bits() const noexcept { return state.async_bits; }
	// 4-bit async exec flags keyed on prog_array_gen (bit0=tail_call, bit1=entry,
	// bit2=chain_ok, bit3=stack_snap).
	uint8_t get_async_flags(uint64_t gen) const noexcept
	{
		const auto s = __atomic_load_n(&state.async_cache, __ATOMIC_ACQUIRE);
		return (s >> 4) == gen ? s & 15 : compute_async_flags_slow(gen);
	}
	bpftime_prog(const ebpf_inst *insn, size_t insn_cnt, const char *name);
	bpftime_prog(const ebpf_inst *insn, size_t insn_cnt, const char *name,
		     runtime_config config);
	bpftime_prog(const bpftime_prog &) = delete;
	bpftime_prog &operator=(const bpftime_prog &) = delete;
	~bpftime_prog();

	int bpftime_prog_load(bool jit);
	int bpftime_prog_unload();
	// Validate all external calls and compile before installing a signal probe.
	// Returns -ENOTSUP for unaudited helpers or an unavailable eager JIT.
	int prepare_for_signal_execution();

	// exec in user space
	int bpftime_prog_exec(void *memory, size_t memory_size,
			      uint64_t *return_val) const;

	int bpftime_prog_register_raw_helper(struct bpftime_helper_info info);
	const std::vector<ebpf_inst> &get_insns() const { return insns; }
	const ebpf_vm *get_vm() const { return vm; }
	int load_aot_object(const std::vector<uint8_t> &buf);
	bool is_cuda() const
	{
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		return name.starts_with("cuda__");
#else
		return false;
#endif
	}
	bool is_rocm() const
	{
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
		return name.ends_with("__rocm");
#else
		return false;
#endif
	}

    private:
	std::string name;
	struct ebpf_vm *vm;

	mutable ProgState state{};
	uint8_t compute_async_flags_slow(uint64_t gen) const noexcept;
	ebpf_jit_fn fn = nullptr;
	std::vector<ebpf_inst> insns;
};

constexpr uint8_t ASYNC_AUDIT_ELIGIBLE = 1u, ASYNC_AUDIT_TAIL_CALL = 2u,
		  ASYNC_AUDIT_NEEDS_STACK = 4u;

constexpr uint8_t ASYNC_FLAG_TAIL_CALL = 1u, ASYNC_FLAG_ENTRY = 2u,
		  ASYNC_FLAG_CHAIN_OK = 4u, ASYNC_FLAG_STACK_SNAP = 8u;

uint8_t bpftime_audit_async_insns(const struct ebpf_inst *insns,
				  size_t insn_cnt) noexcept;
bool bpftime_try_offload_async_exec(const bpftime_prog *prog, const void *ctx,
				    size_t ctx_size, uint8_t tail_call_depth,
				    uint8_t async_flags) noexcept;

} // namespace bpftime
