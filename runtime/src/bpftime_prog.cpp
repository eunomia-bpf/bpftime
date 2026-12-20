/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_prog.hpp"
#include "bpftime_internal.h"
#include "bpftime_shm_internal.hpp"
#include <spdlog/spdlog.h>
#include <cstring>
#include <utility>

namespace bpftime
{
// Admit map values in the SHM segment in addition to the VM's entry context.
static bool bpftime_ubpf_shm_bounds_check(void *, uint64_t addr, uint64_t size)
{
	return shm_holder.global_shared_memory.is_within_shm_segment(addr, size);
}

alignas(16) static thread_local unsigned char bpftime_platform_tls[64];
extern "C" {
void *bpftime_host_tls() noexcept { return bpftime_platform_tls; }
int bpftime_host_has_vcpu_locks() noexcept { return bpftime_global_shm_is_initialized() && bpftime::shm_holder.global_shared_memory.has_vcpu_locks(); }
int bpftime_host_vcpu_slot_count() noexcept { return bpftime::shm_holder.global_shared_memory.vcpu_slot_count(); }
int bpftime_host_try_lease_vcpu(int cpu) noexcept { return bpftime::shm_holder.global_shared_memory.try_lease_vcpu(cpu); }
void bpftime_host_release_vcpu(int vcpu) noexcept { bpftime::shm_holder.global_shared_memory.release_vcpu(vcpu); }
void *bpftime_host_async_ring() noexcept { return bpftime::shm_holder.global_shared_memory.get_async_tail_call_ring(); }
int bpftime_host_ring_try_claim(void *r, uint32_t *h) noexcept { return reinterpret_cast<bpftime::bpftime_async_tail_call_ring *>(r)->try_claim_slot(*h); }
void bpftime_host_ring_unlock(void *r, int s) noexcept { reinterpret_cast<bpftime::bpftime_async_tail_call_ring *>(r)->unlock_slot(s); }
uint32_t bpftime_host_ring_real_ncpu(const void *r) noexcept { return static_cast<const bpftime::bpftime_async_tail_call_ring *>(r)->real_ncpu; }
} // extern "C"

thread_local std::optional<uint64_t> current_thread_bpf_cookie;
thread_local std::optional<uint64_t> current_thread_tail_call_ret;
thread_local std::optional<exec_context_info> current_thread_exec_ctx;

bpftime_prog::bpftime_prog(const struct ebpf_inst *insn, size_t insn_cnt,
			   const char *name)
	: name(name), insns(insn, insn + insn_cnt)
{
	state.fd = -1;
	// A failed CO-RE relocation can leave a poison call in a dead branch.
	// Rewrite it before any backend or audit sees it, warning even if dead.
	static_assert(sizeof(ebpf_inst) == 8 && offsetof(ebpf_inst, code) == 0 &&
		      offsetof(ebpf_inst, off) == 2 && offsetof(ebpf_inst, imm) == 4);
	bpftime_rs_neutralize_core_poison(
		insns.data(), insns.size(), name,
		[](size_t pc, const void *context) noexcept {
			SPDLOG_WARN(
				"Program {} rewrites a CO-RE poison call to exit at PC {}; a reachable poison means a failed relocation and the program returns early with an unspecified r0",
				static_cast<const char *>(context), pc);
		});
	vm = ebpf_create(bpftime_get_runtime_config().get_vm_name());
	ebpf_register_data_bounds_check(vm, bpftime_ubpf_shm_bounds_check,
					nullptr);
	ebpf_set_lddw_helpers(vm, map_ptr_by_fd, nullptr, map_val, nullptr,
			      nullptr);
}

bpftime_prog::bpftime_prog(const struct ebpf_inst *insn, size_t insn_cnt,
			   const char *name, runtime_config config)
	: bpftime_prog(insn, insn_cnt,
		       (bpftime::bpftime_set_runtime_config(std::move(config)),
			name))
{
}

bpftime_prog::~bpftime_prog()
{
	ebpf_unload_code(vm);
	ebpf_destroy(vm);
}

uint8_t bpftime_audit_async_insns(const struct ebpf_inst *insns,
				  size_t insn_cnt) noexcept
{
	return bpftime_rs_audit_async(insns, insn_cnt);
}

uint8_t bpftime_prog::compute_async_flags_slow(uint64_t gen) const noexcept
{
	const auto &shm = shm_holder.global_shared_memory;
	const uint8_t flags = shm.compute_prog_async_flags(*this) & 15;
	__atomic_store_n(&state.async_cache, (gen << 4) | flags, __ATOMIC_RELEASE);
	return flags;
}

int bpftime_prog::bpftime_prog_load(bool jit)
{
	state.loaded = state.signal_ready = state.aot = false;
	state.async_bits = 0;
	__atomic_store_n(&state.async_cache, 0, __ATOMIC_RELAXED);
	int res = ebpf_load(vm, insns.data(), insns.size() * sizeof(ebpf_inst), nullptr);
	if (res < 0)
		return res;

	// Device compilers resolve their own helpers. Host calls must be
	// registered before compilation or interpreter fallback (#704).
	if (is_cuda() || is_rocm()) {
		fn = nullptr;
		state.loaded = true;
		return 0;
	}
	const auto pc = bpftime_rs_audit_program(&state, insns.data(),
						 insns.size(), false, false);
	if (pc < insns.size()) {
		SPDLOG_ERROR("Program {} calls unregistered helper {}", name, insns[pc].imm);
		return -EINVAL;
	}
	fn = nullptr;
	if (jit && std::strcmp(bpftime_get_runtime_config().get_vm_name(), "ubpf") == 0 &&
	    !bpftime_rs_ubpf_jit_safe(insns.data(), insns.size())) {
		SPDLOG_WARN("Unsafe uBPF JIT instruction, using the bounded interpreter");
	} else if (jit && !(fn = ebpf_compile(vm, nullptr)))
		SPDLOG_WARN("JIT compilation failed, falling back to interpreter");
	return 0;
}

int bpftime_prog::bpftime_prog_unload()
{
	state.signal_ready = state.loaded = false;
	if (!fn)
		ebpf_unload_code(vm);
	return 0;
}

int bpftime_prog::bpftime_prog_exec(void *ctx, size_t len,
				    uint64_t *return_val) const
{
	if (attach::current_signal_callback) {
		if (!state.signal_ready || !fn || !return_val)
			return -ENOTSUP;
		// No VM dispatcher, lazy compilation, logging, dynamic TLS or
		// shared-memory protection helpers may run from SIGTRAP.
		*return_val = fn(ctx, len);
		return 0;
	}
	if (is_cuda() || is_rocm())
		return -EINVAL;
	uint8_t af = 0;
	if (!current_perf_sample_override && bpftime_global_shm_is_initialized()) {
		if (auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring())
			af = get_async_flags(ring->prog_array_gen.load(std::memory_order_acquire));
	}
	// Tail calls inherit the CPU lease and restore the outer context on return.
	const bool entry = af & ASYNC_FLAG_ENTRY;
	const bool prefer_async = !entry && (af & ASYNC_FLAG_TAIL_CALL);
	struct exec_guard {
		bool outer;
		std::optional<exec_context_info> saved;
		~exec_guard()
		{
			if (outer)
				bpftime_leave_bpf_exec();
			current_thread_exec_ctx = saved;
		}
	} guard{ bpftime_enter_bpf_exec(prefer_async), current_thread_exec_ctx };
	current_thread_exec_ctx = exec_context_info{ ctx, len };
	uint64_t val = 0;
	int res = 0;
	if (guard.outer && entry &&
	    bpftime_try_offload_async_exec(this, ctx, len, 0, af)) {
		*return_val = 0;
		return 0;
	}
	if (fn)
		val = fn(ctx, len);
	else
		res = ebpf_exec(vm, ctx, len, &val);
	*return_val = current_thread_tail_call_ret.value_or(val);
	current_thread_tail_call_ret.reset();
	return res;
}

int bpftime_prog::bpftime_prog_register_raw_helper(
	struct bpftime_helper_info info)
{
	if (info.index >= std::size(state.helpers))
		return -EINVAL;
	int result = ebpf_register(vm, info.index, info.name ? info.name : "",
				   info.fn);
	if (!result) {
		const bool safe = helper_is_async_signal_safe(info.index, info.fn);
		bpftime_rs_register_helper(&state, info.index, safe);
	}
	return result;
}

int bpftime_prog::prepare_for_signal_execution()
{
	// A program can be linked to several live sites. Once prepared, adding
	// another link must not mutate state read by an existing signal callback.
	if (state.signal_ready)
		return 0;
	if (!state.loaded)
		return -EINVAL;
	if (is_cuda() || is_rocm() || state.aot)
		return -ENOTSUP;
	const char *backend = ebpf_get_vm_name(vm);
	const bool llvm = std::strcmp(backend, "llvm") == 0;
	if (!llvm && std::strcmp(backend, "ubpf") != 0)
		return -ENOTSUP;
	// Only LLVM distinguishes local calls from helpers at load time.
	const auto pc = bpftime_rs_audit_program(&state, insns.data(),
						 insns.size(), true, llvm);
	if (pc < insns.size()) {
		SPDLOG_ERROR("Trap attach rejected for {} at PC {} (imm {})",
			     name, pc, insns[pc].imm);
		return -ENOTSUP;
	}
	// A signal callback must run native code, with no interpreter fallback.
	if (!llvm && !bpftime_rs_ubpf_jit_safe(insns.data(), insns.size()))
		return -ENOTSUP;
	if (!fn && !(fn = ebpf_compile(vm, nullptr)))
		return -ENOTSUP;
	state.signal_ready = true;
	return 0;
}

int bpftime_prog::load_aot_object(const std::vector<uint8_t> &buf)
{
	state.signal_ready = false;
	state.aot = true;
	state.async_bits = 0;
	__atomic_store_n(&state.async_cache, 0, __ATOMIC_RELAXED);
	ebpf_jit_fn res = ebpf_load_aot_object(vm, buf.data(), buf.size());
	if (!res)
		return -1;
	fn = res;
	return 0;
}

} // namespace bpftime
