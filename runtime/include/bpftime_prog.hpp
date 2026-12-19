/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_PROG_HPP
#define _BPFTIME_PROG_HPP

#include "bpftime_config.hpp"
#include <ebpf-vm.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
namespace bpftime
{

// Fixed bounds for the per-program flat tables. The instruction cap matches
// the VM ceiling, so every program the VM can accept fits without resize.
constexpr std::size_t BPFTIME_PROG_NAME_MAX = 256;
constexpr std::size_t BPFTIME_MAX_PROG_INSNS = EBPF_MAX_INSTS;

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
extern thread_local std::optional<exec_context_info>
	current_thread_exec_ctx;
// executable program for bpf function
class bpftime_prog {
    public:
	const char *prog_name() const
	{
		return name;
	}
	void set_prog_fd(int fd) noexcept { prog_fd = fd; }
	int get_prog_fd() const noexcept { return prog_fd; }
	uint8_t get_async_audit_bits() const noexcept { return async_audit_bits; }
	// 4-bit async exec flags keyed on prog_array_gen (bit0=tail_call, bit1=entry,
	// bit2=chain_ok, bit3=stack_snap).
	uint8_t get_async_flags(uint64_t gen) const noexcept
	{
		const uint64_t s = async_flags_cache.load(std::memory_order_acquire);
		return (s >> 4) == gen ? static_cast<uint8_t>(s & 0xFULL) :
					 compute_async_flags_slow(gen);
	}
	bpftime_prog(const ebpf_inst *insn, size_t insn_cnt, const char *name);
	bpftime_prog(const ebpf_inst *insn, size_t insn_cnt, const char *name,
		     runtime_config config);
	~bpftime_prog();

	// load the programs to userspace vm or compile the jit program
	// if program_name is NULL, will load the first program in the object
	int bpftime_prog_load(bool jit);
	int bpftime_prog_unload();
	// Validate all external calls and compile before installing a signal probe.
	// Returns -ENOTSUP for unaudited helpers or an unavailable eager JIT.
	int prepare_for_signal_execution();

	// exec in user space
	int bpftime_prog_exec(void *memory, size_t memory_size,
			      uint64_t *return_val) const;

	int bpftime_prog_register_raw_helper(struct bpftime_helper_info info);
	std::span<const struct ebpf_inst> get_insns() const
	{
		return { insns.data(), insn_cnt };
	}
	const struct ebpf_vm *get_vm() const
	{
		return vm;
	}
	int load_aot_object(const uint8_t *buf, std::size_t size);
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	bool is_cuda() const
	{
		return std::string_view(name).starts_with("cuda__");
	}
#else
	bool is_cuda() const
	{
		return false;
	}
#endif
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
	bool is_rocm() const
	{
		return std::string_view(name).ends_with("__rocm");
	}
#else
	bool is_rocm() const
	{
		return false;
	}
#endif
    private:
	int bpftime_prog_set_insn(struct ebpf_inst *insn, size_t insn_cnt);
	char name[BPFTIME_PROG_NAME_MAX] = {};
	// vm at the first element
	struct ebpf_vm *vm;

	bool jitted = false;
	bool program_loaded = false;
	bool signal_ready = false;
	bool loaded_from_aot = false;
	int prog_fd = -1;
	uint8_t async_audit_bits = 0;
	mutable std::atomic<uint64_t> async_flags_cache{ 0 };
	uint8_t compute_async_flags_slow(uint64_t gen) const noexcept;
	static constexpr uint8_t HELPER_REGISTERED = 1u, HELPER_SIGNAL_SAFE = 2u;
	std::array<uint8_t, 1024> helper_flags{};

	// used in jit
	ebpf_jit_fn fn = nullptr;
	std::array<struct ebpf_inst, BPFTIME_MAX_PROG_INSNS> insns{};
	std::size_t insn_cnt = 0;

	char *errmsg = nullptr;

	// ufunc ctx
	struct bpftime_ufunc_ctx *ufunc_ctx;
};

constexpr uint8_t ASYNC_AUDIT_ELIGIBLE = 1u;
constexpr uint8_t ASYNC_AUDIT_TAIL_CALL = 2u;
constexpr uint8_t ASYNC_AUDIT_NEEDS_STACK = 4u;

constexpr uint8_t ASYNC_FLAG_TAIL_CALL = 1u;
constexpr uint8_t ASYNC_FLAG_ENTRY = 2u;
constexpr uint8_t ASYNC_FLAG_CHAIN_OK = 4u;
constexpr uint8_t ASYNC_FLAG_STACK_SNAP = 8u;

uint8_t bpftime_audit_async_insns(const struct ebpf_inst *insns,
				  size_t insn_cnt) noexcept;
bool bpftime_try_offload_async_exec(const bpftime_prog *prog, const void *ctx,
				    size_t ctx_size, uint8_t tail_call_depth,
				    uint8_t async_flags) noexcept;

} // namespace bpftime
#endif
