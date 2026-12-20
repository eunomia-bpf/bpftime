/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once

#include "bpftime_config.hpp"
#include "bpftime_shm.hpp"
#include <ebpf-vm.h>
#include <optional>
#include <vector>
#include <string>
namespace bpftime
{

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
	uint8_t get_async_flags(uint64_t gen) const noexcept
	{
		return bpftime_rs_async_flags(&state, gen);
	}
	bpftime_prog(const ebpf_inst *code, size_t n, const char *label)
		: name(label), insns(code, code + n)
	{
		static_assert(sizeof(ebpf_inst) == 8 &&
			      offsetof(ebpf_inst, code) == 0 &&
			      offsetof(ebpf_inst, off) == 2 &&
			      offsetof(ebpf_inst, imm) == 4);
		state.owner = this;
		state.name = name.c_str();
		state.data = insns.data();
		state.count = n;
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		state.cuda = true;
#elif defined(BPFTIME_ENABLE_ROCM_ATTACH)
		state.rocm = true;
#endif
		bpftime_rs_prog_init(
			&state, bpftime_get_runtime_config().get_vm_name());
	}
	bpftime_prog(const ebpf_inst *code, size_t n, const char *label,
		     runtime_config config)
		: bpftime_prog(code, n,
			       (bpftime_set_runtime_config(std::move(config)),
				label))
	{
	}
	bpftime_prog(const bpftime_prog &) = delete;
	bpftime_prog &operator=(const bpftime_prog &) = delete;
	~bpftime_prog()
	{
		bpftime_rs_prog_unload(&state, true);
	}
	int bpftime_prog_load(bool jit)
	{
		return bpftime_rs_load(
			&state, false,
			jit ? bpftime_get_runtime_config().get_vm_name() :
			      nullptr);
	}
	int bpftime_prog_unload()
	{
		return bpftime_rs_prog_unload(&state, false);
	}
	int prepare_for_signal_execution()
	{
		return bpftime_rs_load(&state, true, nullptr);
	}
	int bpftime_prog_exec(void *ctx, size_t len, uint64_t *result) const;
	int bpftime_prog_register_raw_helper(struct bpftime_helper_info info);
	const std::vector<ebpf_inst> &get_insns() const
	{
		return insns;
	}
	const ebpf_vm *get_vm() const
	{
		return static_cast<const ebpf_vm *>(state.vm);
	}
	int load_aot_object(const std::vector<uint8_t> &buf)
	{
		return bpftime_rs_prog_aot(&state, buf.data(), buf.size());
	}
	bool is_cuda() const
	{
		return state.cuda;
	}
	bool is_rocm() const
	{
		return state.rocm;
	}

    private:
	friend class bpf_attach_ctx;
	int exec_with_link(void *ctx, size_t len, uint64_t *result,
			   const void *link) const noexcept;
	std::string name;
	std::vector<ebpf_inst> insns;
	mutable ProgState state{};
};

constexpr uint8_t ASYNC_AUDIT_ELIGIBLE = 1u, ASYNC_AUDIT_TAIL_CALL = 2u,
		  ASYNC_AUDIT_NEEDS_STACK = 4u;

constexpr uint8_t ASYNC_FLAG_TAIL_CALL = 1u, ASYNC_FLAG_ENTRY = 2u,
		  ASYNC_FLAG_CHAIN_OK = 4u, ASYNC_FLAG_STACK_SNAP = 8u;

using ::bpftime_audit_async_insns;
extern "C" bool bpftime_host_offload(const bpftime_prog *, const void *, size_t,
				     uint8_t depth, uint8_t flags) noexcept;
} // namespace bpftime
