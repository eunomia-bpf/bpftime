/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime.hpp"
#include "base_attach_impl.hpp"
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_internal.h"
#include "bpftime_shm_internal.hpp"
#include "bpftime_vm_compat.hpp"
#include "platform_utils.hpp"
#include "ebpf-vm.h"
#include <cstring>
#include "bpftime_runtime_rs.h"
#include <cstdint>
#include <bit>
#include <cstddef>
#include <optional>

#include <spdlog/spdlog.h>

namespace bpftime
{
namespace
{
// uBPF admits map values through its memory-bounds hook; LLVM ignores it.
static bool
bpftime_ubpf_shm_bounds_check(void *context, uint64_t addr, uint64_t size)
{
	(void)context;
	return shm_holder.global_shared_memory.is_within_shm_segment(
		addr, size);
}
} // namespace

constexpr uint8_t UBPF_R0_FETCH_CHECK =
#if defined(__x86_64__)
	1;
#else
	0;
#endif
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
	: name(name)
{
	const char *vm_name =
		bpftime::bpftime_get_runtime_config().get_vm_name();
	SPDLOG_DEBUG("Creating bpftime_prog {} with vm {}", name, vm_name);
	insns.assign(insn, insn + insn_cnt);
	// Turn unreachable failed-CO-RE poison calls into exit before any audit.
	static_assert(sizeof(ebpf_inst) == 8 && offsetof(ebpf_inst, code) == 0 &&
		      offsetof(ebpf_inst, off) == 2 && offsetof(ebpf_inst, imm) == 4);
	// The Rust audit decodes little-endian bytes; Clang cannot constexpr
	// bit_cast ebpf_inst because it contains register bit-fields.
	static_assert(std::endian::native == std::endian::little);
	static_assert(HELPER_REGISTERED == 1 && HELPER_SIGNAL_SAFE == 2);
	static_assert(ASYNC_AUDIT_ELIGIBLE == 1 && ASYNC_AUDIT_TAIL_CALL == 2 && ASYNC_AUDIT_NEEDS_STACK == 4);
	static_assert(EBPF_OP_LDDW == 0x18 && EBPF_OP_CALL == 0x85 &&
		      EBPF_OP_EXIT == 0x95 && EBPF_OP_JA32 == 0x06 &&
		      EBPF_ATOMIC_OPCODE_32 == 0xc3 && EBPF_ATOMIC_OPCODE_64 == 0xdb &&
		      EBPF_FETCH == 0x01 && EBPF_XCHG == 0xe1 && EBPF_CMPXCHG == 0xf1);
	bpftime_rs_neutralize_core_poison(
		insns.data(), insns.size(), name,
		[](size_t pc, const void *context) noexcept {
			SPDLOG_WARN(
				"Program {} rewrites a CO-RE poison call to exit at PC {}; a reachable poison means a failed relocation and the program returns early with an unspecified r0",
				static_cast<const char *>(context), pc);
		});

	vm = ebpf_create(vm_name);
	// Whitelist the SHM segment backing BPF maps.
	ebpf_register_data_bounds_check(vm,
				       bpftime_ubpf_shm_bounds_check, nullptr);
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
	return bpftime_rs_audit_async_insns(insns, insn_cnt);
}

uint8_t bpftime_prog::compute_async_flags_slow(uint64_t gen) const noexcept
{
	const uint8_t flags = static_cast<uint8_t>(
		bpftime::shm_holder.global_shared_memory
			.compute_prog_async_flags(*this) &
		0xFu);
	async_flags_cache.store((gen << 4) | flags, std::memory_order_release);
	return flags;
}

int bpftime_prog::bpftime_prog_load(bool jit)
{
	signal_ready = false;
	loaded_from_aot = false;
	program_loaded = false;
	async_audit_bits = 0;
	async_flags_cache.store(0, std::memory_order_relaxed);
	int res = -1;

	SPDLOG_DEBUG("Load insn cnt {}", insns.size());
	res = ebpf_load(vm, insns.data(),
			insns.size() * sizeof(struct ebpf_inst), &errmsg);
	if (res < 0) {
		SPDLOG_ERROR("Failed to load insn: {}", errmsg);
		return res;
	}

	// Host helpers require registration (#704); device compilers validate CUDA/ROCm helpers.
	if (!is_cuda() && !is_rocm()) {
		async_audit_bits =
			bpftime_audit_async_insns(insns.data(), insns.size());
		int bad_helper = 0;
		const int audit = bpftime_rs_audit_prog_helpers(
			insns.data(), insns.size(), helper_flags.data(),
			helper_flags.size(), 0, &bad_helper);
		if (audit != 0) {
			SPDLOG_ERROR(
				"Program {} calls helper {} which is not registered in the VM. Register the helper (e.g. bpftime_helper_group::add_helper_group_to_prog) or check the bytecode before loading.",
				name, bad_helper);
			return -EINVAL;
		}
	}
	// GPU programs never reach the jitted fn (execute returns -EINVAL,
	// signal exec returns -ENOTSUP); keep the guard to avoid compiling them.
	if (jit && !is_cuda() && !is_rocm()) {
		const char *cur_vm_name =
			bpftime::bpftime_get_runtime_config().get_vm_name();
		const uint32_t reject_reason =
			strcmp(cur_vm_name, "ubpf") == 0 ?
				bpftime_rs_ubpf_jit_reject_reason(
					insns.data(), insns.size(),
					UBPF_R0_FETCH_CHECK) :
				0;
		if (reject_reason != 0) {
			// The interpreter is bounded; native uBPF jumps and r0 fetch atomics are not safe here.
			SPDLOG_WARN("uBPF JIT rejected program {} ({}); using the interpreter", name, reject_reason == 1 ? "backward jump has no JIT instruction limit (#704)" : "r0 fetch atomic reuses its address register");
			jitted = false;
		} else {
			ebpf_jit_fn jit_fn = ebpf_compile(vm, &errmsg);
			if (jit_fn == NULL) {
				SPDLOG_WARN("JIT compilation failed ({}), falling back to interpreter", errmsg);
				jitted = false;
			} else {
				jitted = true;
				fn = jit_fn;
			}
		}
	} else {
		jitted = false;
	}

	program_loaded = true;
	return 0;
}

int bpftime_prog::bpftime_prog_unload()
{
	signal_ready = false;
	program_loaded = false;
	if (jitted) {
		// ignore for jit
		return 0;
	}
	ebpf_unload_code(vm);
	return 0;
}

int bpftime_prog::bpftime_prog_exec(void *memory, size_t memory_size,
				    uint64_t *return_val) const
{
	if (attach::current_signal_callback) {
		if (!signal_ready || !jitted || !return_val)
			return -ENOTSUP;
		// No VM dispatcher, lazy compilation, logging, dynamic TLS or
		// shared-memory protection helpers may run from SIGTRAP.
		*return_val = fn(memory, memory_size);
		return 0;
	}
	// Publish the caller-provided context pointer and size so helpers
	// that copy the context (e.g. bpftime_tail_call) can tell the
	// host-owned entry context from a program-built replacement context.
	// Tail calls run nested exec calls, so save and restore the outer
	// value to keep the depth correct.
	struct exec_ctx_guard {
		std::optional<exec_context_info> saved_ctx;
		explicit exec_ctx_guard(const void *ptr, size_t size)
			: saved_ctx(current_thread_exec_ctx)
		{
			current_thread_exec_ctx = exec_context_info{
				ptr, size
			};
		}
		~exec_ctx_guard()
		{
			current_thread_exec_ctx = saved_ctx;
		}
	} exec_ctx_guard(memory, memory_size);
	if (is_cuda() || is_rocm()) {
		SPDLOG_ERROR("Unable to execute CUDA/ROCm program");
		return -EINVAL;
	}
	uint64_t val = 0;
	int res = 0;
	uint8_t af = 0;
	if (!bpftime::current_perf_sample_override &&
	    bpftime_global_shm_is_initialized()) {
		if (auto *ring = bpftime::shm_holder.global_shared_memory
					 .get_async_tail_call_ring()) {
			af = get_async_flags(ring->prog_array_gen.load(
				std::memory_order_acquire));
		}
	}
	const bool entry_async = (af & ASYNC_FLAG_ENTRY) != 0;
	struct bpf_cpu_pin_guard {
		bool outermost;
		explicit bpf_cpu_pin_guard(bool prefer_async) noexcept
			: outermost(bpftime_enter_bpf_exec(prefer_async))
		{
		}
		~bpf_cpu_pin_guard() noexcept
		{
			if (outermost)
				bpftime_leave_bpf_exec();
		}
	} cpu_pin(!entry_async && (af & ASYNC_FLAG_TAIL_CALL) != 0);
	if (cpu_pin.outermost && entry_async &&
	    bpftime_try_offload_async_exec(this, memory, memory_size, 0, af)) {
		*return_val = 0;
		return 0;
	}
	SPDLOG_DEBUG(
		"Calling bpftime_prog::bpftime_prog_exec, memory={:x}, memory_size={}, return_val={:x}, prog_name={}",
		(uintptr_t)memory, memory_size, (uintptr_t)return_val,
		this->name);
	if (jitted) {
		SPDLOG_DEBUG("Directly call jitted function at {:x}",
			     (uintptr_t)fn);
		val = fn(memory, memory_size);
	} else {
		SPDLOG_DEBUG("Running using ebpf_exec");
		res = ebpf_exec(vm, memory, memory_size, &val);
		if (res < 0) {
			SPDLOG_ERROR("ebpf_exec returned error: {}", res);
		}
	}
	*return_val = current_thread_tail_call_ret.value_or(val);
	current_thread_tail_call_ret.reset();
	return res;
}

int bpftime_prog::bpftime_prog_register_raw_helper(
	struct bpftime_helper_info info)
{
	if (info.index >= helper_flags.size())
		return -EINVAL;
	int result = ebpf_register(vm, info.index, info.name ? info.name : "",
				   info.fn);
	if (result == 0) {
		signal_ready = false;
		helper_flags[info.index] = HELPER_REGISTERED |
			(helper_is_async_signal_safe(info.index, info.fn) ? HELPER_SIGNAL_SAFE : 0);
	}
	return result;
}

int bpftime_prog::prepare_for_signal_execution()
{
	// Prepared state is immutable while existing signal callbacks use it.
	if (signal_ready)
		return 0;
	if (!program_loaded)
		return -EINVAL;
	if (is_cuda() || is_rocm() || loaded_from_aot)
		return -ENOTSUP;
	const char *backend = ebpf_get_vm_name(vm);
	if (strcmp(backend, "llvm") != 0 && strcmp(backend, "ubpf") != 0)
		return -ENOTSUP;
	int bad_helper = 0;
	const uint32_t helper_mode =
		1 | (strcmp(backend, "llvm") == 0 ? 2 : 0);
	const int audit = bpftime_rs_audit_prog_helpers(
		insns.data(), insns.size(), helper_flags.data(),
		helper_flags.size(), helper_mode, &bad_helper);
	if (audit == -3)
		SPDLOG_ERROR("Trap attach rejected for {}: helper {} is not async-signal-safe",
			     name, bad_helper);
	if (audit != 0)
		return -ENOTSUP;
	if (strcmp(backend, "ubpf") == 0) {
		const uint32_t reason = bpftime_rs_ubpf_jit_reject_reason(
			insns.data(), insns.size(), UBPF_R0_FETCH_CHECK);
		if (reason != 0) {
			SPDLOG_WARN("Rejecting trap attach for {}: uBPF JIT rejects {}", name, reason == 1 ? "backward jump without an instruction limit" : "r0 fetch atomic address reuse");
			return -ENOTSUP;
		}
	}
	if (!jitted) {
		auto compiled = ebpf_compile(vm, &errmsg);
		if (!compiled)
			return -ENOTSUP;
		fn = compiled;
		jitted = true;
	}
	signal_ready = true;
	return 0;
}

int bpftime_prog::load_aot_object(const std::vector<uint8_t> &buf)
{
	signal_ready = false;
	loaded_from_aot = true;
	async_audit_bits = 0;
	async_flags_cache.store(0, std::memory_order_relaxed);
	ebpf_jit_fn res = ebpf_load_aot_object(vm, buf.data(), buf.size());
	if (res == nullptr) {
		SPDLOG_ERROR("Failed to load aot object");
		return -1;
	}
	fn = res;
	jitted = true;
	return 0;
}

} // namespace bpftime
