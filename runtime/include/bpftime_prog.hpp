/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_PROG_HPP
#define _BPFTIME_PROG_HPP

#include "bpftime_config.hpp"
#include <ebpf-vm.h>
#include <atomic>
#include <cstddef>
#include <optional>
#include <vector>
#include <string>
#include <map>
#include <set>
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
extern thread_local std::optional<exec_context_info>
	current_thread_exec_ctx;
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
std::optional<std::vector<char>> compile_ptx_to_elf(const std::string &ptx_code,
						    const char *cpu_target);
#endif
// executable program for bpf function
class bpftime_prog {
    public:
	const char *prog_name() const
	{
		return name.c_str();
	}
	bool is_async_tail_call_eligible() const noexcept
	{
		return async_tail_call_eligible;
	}
	bool does_call_tail_call() const noexcept
	{
		return calls_tail_call_helper;
	}
	bool cached_async_chain_eligible(uint64_t gen,
					 bool (*compute)()) const noexcept
	{
		if (cached_chain_gen.load(std::memory_order_acquire) != gen) {
			const bool ok = compute();
			cached_chain_eligible.store(ok,
						    std::memory_order_relaxed);
			cached_chain_gen.store(gen, std::memory_order_release);
			return ok;
		}
		return cached_chain_eligible.load(std::memory_order_relaxed);
	}
	uint16_t cached_async_rule_mask(const void *ring_id,
					uint16_t (*compute)(const void *,
							    const char *)) const noexcept
	{
		if (cached_async_ring.load(std::memory_order_acquire) != ring_id) {
			const uint16_t m = compute(ring_id, name.c_str());
			cached_async_mask.store(m, std::memory_order_relaxed);
			cached_async_ring.store(ring_id, std::memory_order_release);
			return m;
		}
		return cached_async_mask.load(std::memory_order_relaxed);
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
	const std::vector<ebpf_inst> &get_insns() const
	{
		return insns;
	}
	const struct ebpf_vm *get_vm() const
	{
		return vm;
	}
	int load_aot_object(const std::vector<uint8_t> &buf);
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	bool is_cuda() const
	{
		return name.starts_with("cuda__");
	}
	const void *get_cuda_elf_binary() const
	{
		return cuda_elf_binary->data();
	}

	const std::string &get_ptx_code() const
	{
		return *ptx_code;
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
		return name.ends_with("__rocm");
	}
#else
	bool is_rocm() const
	{
		return false;
	}

#endif
    private:
	int bpftime_prog_set_insn(struct ebpf_inst *insn, size_t insn_cnt);
	std::string name;
	// vm at the first element
	struct ebpf_vm *vm;

	bool jitted = false;
	bool program_loaded = false;
	bool signal_ready = false;
	bool loaded_from_aot = false;
	bool async_tail_call_eligible = false;
	bool calls_tail_call_helper = false;
	mutable std::atomic<const void *> cached_async_ring{ nullptr };
	mutable std::atomic<uint16_t> cached_async_mask{ 0 };
	mutable std::atomic<uint64_t> cached_chain_gen{ 0 };
	mutable std::atomic<bool> cached_chain_eligible{ false };
	std::map<unsigned, bool> signal_safe_helpers;
	// Indices of all helpers registered into the VM (via
	// bpftime_prog_register_raw_helper). Used to reject programs calling
	// helpers that were never registered instead of failing at exec time.
	std::set<unsigned> registered_helper_ids;

	// used in jit
	ebpf_jit_fn fn = nullptr;
	std::vector<struct ebpf_inst> insns;

	char *errmsg = nullptr;

	// ufunc ctx
	struct bpftime_ufunc_ctx *ufunc_ctx;

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	// ptx code
	std::optional<std::string> ptx_code;
	// cuda binary
	std::optional<std::vector<char>> cuda_elf_binary;
#endif
};

// Audit BPF bytecode for safe out-of-process async bpf_tail_call execution.
bool bpftime_audit_async_tail_call_insns(const struct ebpf_inst *insns,
					 size_t insn_cnt,
					 bool &calls_tail_call) noexcept;

} // namespace bpftime
#endif
