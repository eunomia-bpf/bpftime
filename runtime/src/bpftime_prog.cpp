/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_prog.hpp"
#include "bpftime_internal.h"
#include "bpftime_shm_internal.hpp"
#include <spdlog/spdlog.h>
#include <utility>

namespace bpftime
{
// Admit map values in the SHM segment in addition to the VM's entry context.
static bool shm_bounds(void *, uint64_t p, uint64_t n)
{
	return shm_holder.global_shared_memory.is_within_shm_segment(p, n);
}

alignas(16) static thread_local unsigned char bpftime_platform_tls[64];
extern "C" {
void *bpftime_host_tls() noexcept
{
	return bpftime_platform_tls;
}
int bpftime_host_vcpu_slot_count() noexcept
{
	return bpftime_global_shm_is_initialized() ?
		       shm_holder.global_shared_memory.vcpu_slot_count() :
		       0;
}
int bpftime_host_try_lease_vcpu(int cpu) noexcept
{
	return shm_holder.global_shared_memory.try_lease_vcpu(cpu);
}
void bpftime_host_release_vcpu(int vcpu) noexcept
{
	shm_holder.global_shared_memory.release_vcpu(vcpu);
}
int bpftime_host_ring_try_claim(uint32_t *hint, int *cpu) noexcept
{
	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	if (!ring || !hint || !cpu)
		return -1;
	const int slot = ring->try_claim_slot(*hint);
	if (slot >= 0)
		*cpu = ring->real_ncpu + slot;
	return slot;
}
void bpftime_host_ring_unlock(int slot) noexcept
{
	auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
	if (ring)
		ring->unlock_slot(slot);
}
} // extern "C"

bpftime_prog::bpftime_prog(const ebpf_inst *code, size_t n, const char *name)
	: name(name), insns(code, code + n)
{
	state.fd = -1;
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	state.cuda = this->name.starts_with("cuda__");
#elif defined(BPFTIME_ENABLE_ROCM_ATTACH)
	state.rocm = this->name.ends_with("__rocm");
#endif
	// Rewrite failed CO-RE relocations before audit, even in dead code.
	static_assert(
		sizeof(ebpf_inst) == 8 && offsetof(ebpf_inst, code) == 0 &&
		offsetof(ebpf_inst, off) == 2 && offsetof(ebpf_inst, imm) == 4);
	bpftime_rs_neutralize_core_poison(
		insns.data(), n, name,
		[](size_t pc, const void *context) noexcept {
			SPDLOG_WARN("Program {} rewrites a CO-RE poison call "
				    "to exit at PC {}. r0 may be unspecified",
				    static_cast<const char *>(context), pc);
		});
	vm = ebpf_create(bpftime_get_runtime_config().get_vm_name());
	ebpf_register_data_bounds_check(vm, shm_bounds, nullptr);
	ebpf_set_lddw_helpers(vm, map_ptr_by_fd, nullptr, map_val, nullptr,
			      nullptr);
}

bpftime_prog::bpftime_prog(const ebpf_inst *code, size_t n, const char *name,
			   runtime_config config)
	: bpftime_prog(code, n,
		       (bpftime_set_runtime_config(std::move(config)), name))
{
}

bpftime_prog::~bpftime_prog()
{
	ebpf_unload_code(vm);
	ebpf_destroy(vm);
}

uint8_t bpftime_prog::compute_async_flags_slow(uint64_t gen) const noexcept
{
	const auto &shm = shm_holder.global_shared_memory;
	const uint8_t flags = shm.compute_prog_async_flags(*this) & 15;
	__atomic_store_n(&state.async_cache, (gen << 4) | flags,
			 __ATOMIC_RELEASE);
	return flags;
}

int bpftime_prog::bpftime_prog_load(bool jit)
{
	state.loaded = state.signal_ready = state.aot = false;
	state.async_bits = 0;
	__atomic_store_n(&state.async_cache, 0, __ATOMIC_RELAXED);
	int rc = ebpf_load(vm, insns.data(), insns.size() * sizeof(ebpf_inst),
			   nullptr);
	if (rc < 0)
		return rc;
	return prepare(false, jit ? bpftime_get_runtime_config().get_vm_name() :
				    nullptr);
}

int bpftime_prog::prepare_for_signal_execution()
{
	// Additional links must not write state read by live signal callbacks.
	if (state.signal_ready)
		return 0;
	if (!state.loaded)
		return -EINVAL;
	return prepare(true, ebpf_get_vm_name(vm));
}

int bpftime_prog::prepare(bool signal, const char *backend)
{
	const auto pc = bpftime_rs_audit_program(&state, insns.data(),
						 insns.size(), signal, backend);
	if (pc >= 0 && static_cast<size_t>(pc) < insns.size()) {
		SPDLOG_ERROR("Program {} rejected at PC {} (imm {})", name, pc,
			     insns[pc].imm);
		return signal ? -ENOTSUP : -EINVAL;
	}
	if (!signal)
		fn = nullptr;
	if (pc >= 0 && backend && !fn)
		fn = ebpf_compile(vm, nullptr);
	// Signal callbacks require eager native code.
	if (signal) {
		state.signal_ready = pc >= 0 && fn;
		return state.signal_ready ? 0 : -ENOTSUP;
	}
	if (backend && !fn && !is_cuda() && !is_rocm())
		SPDLOG_WARN("JIT failed or unsafe, using interpreter");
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
	if (attach::current_signal_callback) [[unlikely]] {
		if (!state.signal_ready || !fn || !return_val)
			return -ENOTSUP;
		// No VM dispatcher, lazy compilation, logging, dynamic TLS or
		// shared-memory protection helpers may run from SIGTRAP.
		*return_val = fn(ctx, len);
		return 0;
	}
	if (!return_val) [[unlikely]]
		return -EINVAL;
#if defined(BPFTIME_ENABLE_CUDA_ATTACH) || defined(BPFTIME_ENABLE_ROCM_ATTACH)
	if (is_cuda() || is_rocm())
		return -EINVAL;
#endif
	uint8_t af = 0;
	if (!current_perf_sample_override &&
	    bpftime_global_shm_is_initialized()) {
		if (auto *ring = shm_holder.global_shared_memory
					 .get_async_tail_call_ring())
			af = get_async_flags(ring->prog_array_gen.load(
				std::memory_order_acquire));
	}
	// Nested calls inherit the lease and restore the outer context.
	const bool entry = af & ASYNC_FLAG_ENTRY;
	const bool outer =
		bpftime_enter_bpf_exec(!entry && (af & ASYNC_FLAG_TAIL_CALL));
	auto saved = current_thread_exec_ctx;
	current_thread_exec_ctx.emplace(exec_context_info{ ctx, len });
	int res = 0;
	uint64_t val = 0;
	if (!(outer && entry &&
	      bpftime_try_offload_async_exec(this, ctx, len, 0, af))) {
		if (fn)
			val = fn(ctx, len);
		else
			res = ebpf_exec(vm, ctx, len, &val);
		val = current_thread_tail_call_ret.value_or(val);
		current_thread_tail_call_ret.reset();
	}
	*return_val = val;
	if (outer)
		bpftime_leave_bpf_exec();
	current_thread_exec_ctx = saved;
	return res;
}

int bpftime_prog::bpftime_prog_register_raw_helper(bpftime_helper_info h)
{
	const auto &[id, label, func] = h;
	if (id >= std::size(state.helpers))
		return -EINVAL;
	int rc = ebpf_register(vm, id, label ? label : "", func);
	if (!rc)
		bpftime_rs_register_helper(
			&state, id, helper_is_async_signal_safe(id, func));
	return rc;
}

int bpftime_prog::load_aot_object(const std::vector<uint8_t> &buf)
{
	state.signal_ready = false;
	state.aot = true;
	state.async_bits = 0;
	__atomic_store_n(&state.async_cache, 0, __ATOMIC_RELAXED);
	auto compiled = ebpf_load_aot_object(vm, buf.data(), buf.size());
	if (compiled)
		fn = compiled;
	return compiled ? 0 : -1;
}

} // namespace bpftime
