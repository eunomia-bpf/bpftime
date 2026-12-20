/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_prog.hpp"
#include "bpftime_internal.h"
#include "bpftime_runtime_rs.h"
#include "bpftime_shm_internal.hpp"
#include "platform_utils.hpp"
#include <spdlog/spdlog.h>
#include <cstdlib>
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
	const char *vm_name = bpftime_get_runtime_config().get_vm_name();
	SPDLOG_DEBUG("Creating vm with name {}", vm_name);
	vm = ebpf_create(vm_name);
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
	const uint8_t flags = static_cast<uint8_t>(
		bpftime::shm_holder.global_shared_memory
			.compute_prog_async_flags(*this) &
		0xFu);
	async_flags_cache.store((gen << 4) | flags, std::memory_order_release);
	return flags;
}

void bpftime_prog::reset_audit(bool aot)
{
	signal_ready = false;
	loaded_from_aot = aot;
	async_audit_bits = 0;
	async_flags_cache.store(0, std::memory_order_relaxed);
}

int bpftime_prog::bpftime_prog_load(bool jit)
{
	reset_audit(false);
	program_loaded = false;
	char *errmsg = nullptr;
	int res = ebpf_load(vm, insns.data(), insns.size() * sizeof(ebpf_inst),
			    &errmsg);
	if (res < 0) {
		SPDLOG_ERROR("Failed to load insn: {}", errmsg ? errmsg : "");
		std::free(errmsg);
		return res;
	}

	// Device compilers resolve their own helpers. Host calls must be
	// registered before compilation or interpreter fallback (#704).
	const bool host = !is_cuda() && !is_rocm();
	if (host) {
		async_audit_bits =
			bpftime_audit_async_insns(insns.data(), insns.size());
		auto pc = bpftime_rs_rejected_call(insns.data(), insns.size(),
						  helper_flags.data(),
						  helper_flags.size(), false, false);
		if (pc < insns.size()) {
			SPDLOG_ERROR(
				"Program {} calls helper {} which is not registered in the VM. Register the helper (e.g. bpftime_helper_group::add_helper_group_to_prog) or check the bytecode before loading.",
				name, insns[pc].imm);
			return -EINVAL;
		}
	}
	fn = nullptr;
	if (jit && host) {
		if (std::strcmp(bpftime_get_runtime_config().get_vm_name(),
				"ubpf") == 0 &&
		    !bpftime_rs_ubpf_jit_safe(insns.data(), insns.size())) {
			SPDLOG_WARN("Unsafe uBPF JIT instruction, using the bounded interpreter");
		} else if (!(fn = ebpf_compile(vm, &errmsg))) {
			SPDLOG_WARN("JIT compilation failed ({}), falling back to interpreter", errmsg ? errmsg : "");
			std::free(errmsg);
		}
	}
	program_loaded = true;
	return 0;
}

int bpftime_prog::bpftime_prog_unload()
{
	signal_ready = false;
	program_loaded = false;
	if (!fn)
		ebpf_unload_code(vm);
	return 0;
}

int bpftime_prog::bpftime_prog_exec(void *memory, size_t memory_size,
				    uint64_t *return_val) const
{
	if (attach::current_signal_callback) {
		if (!signal_ready || !fn || !return_val)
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
	if (fn) {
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
	// A program can be linked to several live sites. Once prepared, adding
	// another link must not mutate state read by an existing signal callback.
	if (signal_ready)
		return 0;
	if (!program_loaded)
		return -EINVAL;
	if (is_cuda() || is_rocm() || loaded_from_aot)
		return -ENOTSUP;
	const char *backend = ebpf_get_vm_name(vm);
	const bool llvm = std::strcmp(backend, "llvm") == 0;
	if (!llvm && std::strcmp(backend, "ubpf") != 0)
		return -ENOTSUP;
	// Only LLVM distinguishes local calls from helpers at load time.
	auto pc = bpftime_rs_rejected_call(insns.data(), insns.size(),
					  helper_flags.data(), helper_flags.size(),
					  true, llvm);
	if (pc < insns.size()) {
		const auto &call = insns[pc];
		if (call.code == 0x85 && call.src_reg != 1)
			SPDLOG_ERROR("Trap attach rejected for {}: helper {} is not async-signal-safe",
				     name, call.imm);
		return -ENOTSUP;
	}
	// A signal callback must run native code, with no interpreter fallback.
	if (!llvm && !bpftime_rs_ubpf_jit_safe(insns.data(), insns.size())) {
		SPDLOG_WARN("Rejecting trap attach: unsafe uBPF JIT instruction");
		return -ENOTSUP;
	}
	if (!fn && !(fn = ebpf_compile(vm, nullptr)))
		return -ENOTSUP;
	signal_ready = true;
	return 0;
}

int bpftime_prog::load_aot_object(const std::vector<uint8_t> &buf)
{
	reset_audit(true);
	ebpf_jit_fn res = ebpf_load_aot_object(vm, buf.data(), buf.size());
	if (res == nullptr) {
		SPDLOG_ERROR("Failed to load aot object");
		return -1;
	}
	fn = res;
	return 0;
}

} // namespace bpftime
