/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once

#include "base_attach_impl.hpp"
#include <ebpf-vm.h>
#include <vector>
#include <string>
#include <span>
#include <algorithm>
#include <cstring>

#ifndef DEFAULT_VM_NAME
#define DEFAULT_VM_NAME "ubpf"
#endif
#ifndef DEFAULT_LOGGER_OUTPUT_PATH
#define DEFAULT_LOGGER_OUTPUT_PATH ""
#endif

namespace bpftime
{
inline RuntimeConfig test_config(const char *vm = DEFAULT_VM_NAME)
{
	return bpftime_rs_config_defaults(vm, DEFAULT_LOGGER_OUTPUT_PATH);
}

class bpftime_prog {
    public:
	const char *prog_name() const { return name.c_str(); }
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
		bpftime_rs_prog_init(&state, bpftime_config()->vm_name);
	}
	bpftime_prog(const ebpf_inst *code, size_t n, const char *label,
		     RuntimeConfig config)
		: bpftime_prog(code, n,
			       (*bpftime_config() = config,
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
			jit ? bpftime_config()->vm_name :
			      nullptr);
	}
	int load_aot_object(std::span<const uint8_t> object)
	{
		return bpftime_rs_prog_aot(&state, object.data(), object.size());
	}
	int bpftime_prog_unload()
	{
		return bpftime_rs_prog_unload(&state, false);
	}
	int prepare_for_signal_execution()
	{
		return bpftime_rs_load(&state, true, nullptr);
	}
	int bpftime_prog_exec(void *ctx, size_t len, uint64_t *out) const
	{
		const auto *callbacks = attach::bpftime_callback_state();
		return bpftime_rs_exec(&state, ctx, len, out,
				       callbacks->signal != nullptr,
				       nullptr);
	}
	int bpftime_prog_register_raw_helper(struct bpftime_helper_info h);
	const std::vector<ebpf_inst> &get_insns() const
	{
		return insns;
	}
	bool is_rocm() const
	{
		return state.rocm;
	}

    private:
	std::string name;
	std::vector<ebpf_inst> insns;
	mutable ProgState state{};
};

struct bpftime_helper_info {
	unsigned int index = 0;
	// Non-owning pointer; must outlive the helper group or attach context.
	const char *name = nullptr;
	bpftime_helper_fn fn{};
};

inline int bpftime_prog::bpftime_prog_register_raw_helper(bpftime_helper_info h)
{
	return bpftime_rs_register(&state, h.index, h.name, h.fn);
}

class bpftime_helper_group {
    public:
	static constexpr bpftime_helper_group get_ufunc_helper_group()
	{
		return bpftime_helper_group(3);
	}
	static constexpr bpftime_helper_group get_kernel_utils_helper_group()
	{
		return bpftime_helper_group(1);
	}

	int add_helper_group_to_prog(bpftime_prog *prog) const
	{
		for (const auto &h : entries())
			prog->bpftime_prog_register_raw_helper({ h.id, h.name, h.func });
		return 0;
	}

	std::span<const HelperEntry> entries() const
	{
		size_t count;
		auto *data = bpftime_rs_helpers(group, &count);
		return { data, count };
	}

    private:
	unsigned group;
	explicit constexpr bpftime_helper_group(unsigned id) : group(id)
	{
	}
};
} // namespace bpftime
