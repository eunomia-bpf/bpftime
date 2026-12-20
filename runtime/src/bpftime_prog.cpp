/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime.hpp"
#include "bpf_attach_ctx.hpp"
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
#include <cstdlib>
#include <cstdint>
#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>

#if defined(__x86_64__)
// The pinned uBPF x86_64 JIT emulates fetch-ALU atomics (add/or/and/xor with
// BPF_FETCH) with a cmpxchg retry loop. When the destination register is r0
// (mapped to native RAX), the initial load overwrites RAX with the old memory
// value and the retried cmpxchg dereferences that value as the address,
// crashing the host process. The interpreter and the aarch64 JIT are correct.
// Until the defect is fixed upstream, keep the historical fail-closed
// contract for this single encoding by steering it to the interpreter.
static bool
ubpf_x86_jit_unsafe_fetch_into_r0(const struct ebpf_inst *insn, size_t cnt)
{
	for (size_t i = 0; i < cnt; i++) {
		const struct ebpf_inst &in = insn[i];
		if (in.code != EBPF_ATOMIC_OPCODE_32 &&
		    in.code != EBPF_ATOMIC_OPCODE_64)
			continue;
		if (in.dst_reg != 0)
			continue;
		// Only fetch-ALU is affected; non-fetch, XCHG and CMPXCHG use
		// safe single-instruction sequences.
		if (!(in.imm & EBPF_FETCH))
			continue;
		if (in.imm == EBPF_XCHG || in.imm == EBPF_CMPXCHG)
			continue;
		return true;
	}
	return false;
}
#endif

// ubpf_set_instruction_limit() only bounds ubpf_exec(); both pinned uBPF
// JIT backends emit each jump without any limit check, so a backward jump
// runs forever in native code. The interpreter is always bounded, so such
// programs must be steered away from the JIT. CALL, EXIT and the indirect
// CALLX do not use the jump offset. JA32 (gotol) takes its target from imm;
// every other jump takes it from off.
static bool
ebpf_program_has_backward_jump(const struct ebpf_inst *insn, size_t cnt)
{
	for (size_t i = 0; i < cnt; i++) {
		const struct ebpf_inst &in = insn[i];
		const uint8_t cls = in.code & EBPF_CLS_MASK;
		if (cls != EBPF_CLS_JMP && cls != EBPF_CLS_JMP32)
			continue;
		const uint8_t op = in.code & EBPF_JMP_OP_MASK;
		if (op == EBPF_MODE_CALL || op == EBPF_MODE_EXIT)
			continue;
		if (in.code == EBPF_OP_JA32 ? in.imm < 0 : in.off < 0)
			return true;
	}
	return false;
}

#include <spdlog/spdlog.h>
#include <cstdio>

using namespace std;
namespace bpftime
{
namespace
{
// Runtime bounds predicate for backends that verify every BPF load/store
// (uBPF). The kernel verifier admits direct access to BPF map values and the
// entry context; in userspace those live in the global SHM segment. The entry
// pt_regs context is additionally admitted by uBPF itself as the exec mem
// region, so here we only need to whitelist the SHM mapping. LLVM emits native
// code without runtime checks and ignores this registration.
static bool
bpftime_ubpf_shm_bounds_check(void *context, uint64_t addr, uint64_t size)
{
	(void)context;
	return shm_holder.global_shared_memory.is_within_shm_segment(
		addr, size);
}
} // namespace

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
	SPDLOG_DEBUG("Creating bpftime_prog with name {}", name);
	insns.assign(insn, insn + insn_cnt);
	// libbpf and cilium/ebpf emit a poisoned helper call (0xbad2310) at
	// every instruction whose CO-RE relocation failed. In a guarded
	// bpf_core_field_exists() branch the poison is unreachable and the
	// kernel verifier never validates it; when it is reachable, the
	// kernel rejects the program instead. Neither loader here does
	// reachability analysis, so rewrite the poison to an exit once at
	// construction, before any VM backend or audit sees the stream. A
	// reachable poison then returns early with an unspecified r0, and
	// the warning below keeps that failed relocation visible.
	static_assert(sizeof(ebpf_inst) == 8 && offsetof(ebpf_inst, code) == 0 &&
		      offsetof(ebpf_inst, off) == 2 && offsetof(ebpf_inst, imm) == 4);
	bpftime_rs_neutralize_core_poison(
		insns.data(), insns.size(), name,
		[](size_t pc, const void *context) noexcept {
			SPDLOG_WARN(
				"Program {} rewrites a CO-RE poison call to exit at PC {}; a reachable poison means a failed relocation and the program returns early with an unspecified r0",
				static_cast<const char *>(context), pc);
		});
	const char *vm_name = bpftime::bpftime_get_runtime_config().get_vm_name();
	std::string vm_name_str = (std::string)vm_name;

	if (vm_name_str == "llvm") {
		SPDLOG_DEBUG("Creating vm with name {}", vm_name_str);
	} else if (vm_name_str == "ubpf") {
		SPDLOG_DEBUG("Creating vm with name {}", vm_name_str);
	} else {
		SPDLOG_DEBUG("Trying enabling non-builtin vm {}", vm_name_str);
	}

	vm = ebpf_create(vm_name);
	// uBPF runs with runtime bounds checking enabled; whitelist the SHM
	// segment that backs BPF maps. No-op (-1) on backends without the hook.
	ebpf_register_data_bounds_check(vm,
				       bpftime_ubpf_shm_bounds_check, nullptr);
	// Disable bounds check because we have no implementation yet
	// ebpf_toggle_bounds_check(vm, false);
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
	if (!insns || insn_cnt == 0)
		return 0;
	uint8_t bits = ASYNC_AUDIT_ELIGIBLE;
	for (size_t i = 0; i < insn_cnt; ++i) {
		const struct ebpf_inst &inst = insns[i];
		if (inst.code == 0x18) {
			++i;
			continue;
		}
		if (inst.code == 0x8d) // Indirect CALLX cannot be audited.
			return 0;
		if (inst.code != 0x85 || inst.src_reg != 0)
			continue;
		switch (inst.imm) {
		case 12: // bpf_tail_call
			bits |= ASYNC_AUDIT_TAIL_CALL | ASYNC_AUDIT_NEEDS_STACK;
			break;
		case 4: case 112: case 113: case 114: case 115: // probe_read*
			bits |= ASYNC_AUDIT_NEEDS_STACK;
			break;
		// Target-mutating, signal, target-stack-walk, and unforwarded
		// identity/attach-TLS helpers stay synchronous.
		case 15: case 27: case 36: case 58: case 67: case 80: case 109:
		case 117: case 125: case 183: case 184: case 186: case 187:
			bits &= ~ASYNC_AUDIT_ELIGIBLE;
			break;
		default:
			break;
		}
	}
	return bits;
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

	// Reject programs that call helpers which were never registered into
	// this VM. The LLVM JIT used to fail late and ambiguously: compilation
	// returned "Ext func not found: _bpf_helper_ext_XXXX", the failure was
	// demoted to a warning, jitted was set to false and the load still
	// succeeded, so every invocation died at runtime with "Unable to run
	// ebpf callback" instead of a load-time error (see #704). Local calls
	// (call) are handled by the VM itself and are not audited here,
	// mirroring prepare_for_signal_execution().
	//
	// CUDA and ROCm helpers are resolved by their device compilers, not
	// registered into this host VM. The CUDA trampoline and ROCm helper
	// bitcode provide their implementations; each backend validates its
	// supported helpers, so the host-side audit does not apply.
	if (!is_cuda() && !is_rocm()) {
		async_audit_bits =
			bpftime_audit_async_insns(insns.data(), insns.size());
		for (size_t i = 0; i < insns.size(); ++i) {
			const struct ebpf_inst &inst = insns[i];
			if (inst.code == 0x18) {
				// Second instruction of a LDDW is data, not code.
				++i;
				continue;
			}
			if (inst.code == 0x8d) // Indirect CALLX cannot be audited here.
				break;
			if (inst.code != 0x85 || inst.src_reg != 0)
				continue;
			if (auto id = (unsigned)inst.imm;
			    id >= helper_flags.size() || !(helper_flags[id] & HELPER_REGISTERED)) {
				SPDLOG_ERROR(
					"Program {} calls helper {} which is not registered in the VM. Register the helper (e.g. bpftime_helper_group::add_helper_group_to_prog) or check the bytecode before loading.",
					name, inst.imm);
				return -EINVAL;
			}
		}
	}
	// GPU programs never reach the jitted fn (execute returns -EINVAL,
	// signal exec returns -ENOTSUP); keep the guard to avoid compiling them.
	if (jit && !is_cuda() && !is_rocm()) {
		const char *cur_vm_name =
			bpftime::bpftime_get_runtime_config()
				.get_vm_name();
		if (std::string(cur_vm_name) == "ubpf" &&
		    ebpf_program_has_backward_jump(insns.data(),
						    insns.size())) {
			// The uBPF JIT ignores ubpf_set_instruction_limit(),
			// so native code containing a backward jump never
			// terminates. Keep the bounded interpreter instead.
			SPDLOG_WARN("uBPF JIT has no instruction limit; running backward-jump program in the bounded interpreter instead");
			jitted = false;
		} else
#if defined(__x86_64__)
		// The defect is in the uBPF x86_64 JIT only; the LLVM backend
		// handles r0 atomics correctly, so do not change its path.
		if (std::string(cur_vm_name) == "ubpf" &&
		    ubpf_x86_jit_unsafe_fetch_into_r0(insns.data(),
							      insns.size())) {
			SPDLOG_WARN("uBPF x86_64 JIT cannot safely compile a fetch-atomic targeting r0; using the interpreter instead");
			jitted = false;
		} else
#endif
		{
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
	// A program can be linked to several live sites. Once prepared, adding
	// another link must not mutate state read by an existing signal callback.
	if (signal_ready)
		return 0;
	if (!program_loaded)
		return -EINVAL;
	if (is_cuda() || is_rocm() || loaded_from_aot)
		return -ENOTSUP;
	const char *backend = ebpf_get_vm_name(vm);
	if (strcmp(backend, "llvm") != 0 && strcmp(backend, "ubpf") != 0)
		return -ENOTSUP;
	for (size_t i = 0; i < insns.size(); ++i) {
		const auto &inst = insns[i];
		if (inst.code == 0x18) { // LDDW's second word is data.
			++i;
			continue;
		}
		if (inst.code == 0x8d) // Indirect CALLX cannot be audited here.
			return -ENOTSUP;
		if (inst.code != 0x85)
			continue;
		if (inst.src_reg == 1) {
			// Only LLVM's compatibility layer distinguishes local calls
			// from helper calls when loading bytecode.
			if (strcmp(backend, "llvm") == 0)
				continue;
			return -ENOTSUP;
		}
		if (auto id = (unsigned)inst.imm; inst.src_reg != 0 ||
		    id >= helper_flags.size() || !(helper_flags[id] & HELPER_SIGNAL_SAFE)) {
			SPDLOG_ERROR("Trap attach rejected for {}: helper {} is not async-signal-safe",
				     name, inst.imm);
			return -ENOTSUP;
		}
	}
	// A trap callback must run as native code through the uBPF JIT, which
	// has no instruction limit. Reject programs containing a backward
	// jump rather than emitting an endless native loop in the signal
	// admission path. Applies to both uBPF JIT architectures.
	if (strcmp(backend, "ubpf") == 0 &&
	    ebpf_program_has_backward_jump(insns.data(), insns.size())) {
		SPDLOG_WARN("Rejecting trap attach: uBPF JIT has no instruction limit for a backward jump");
		return -ENOTSUP;
	}
#if defined(__x86_64__)
	// The uBPF x86 JIT corrupts RAX when a fetch-ALU atomic uses r0 as
	// its memory base. The ordinary load path falls back to the interpreter,
	// but a trap callback must be JIT-compiled. Reject this attach rather
	// than compiling host-crashing code in the signal-admission path.
	if (strcmp(backend, "ubpf") == 0 &&
	    ubpf_x86_jit_unsafe_fetch_into_r0(insns.data(), insns.size())) {
		SPDLOG_WARN("Rejecting trap attach: uBPF x86 JIT cannot safely compile a fetch-atomic targeting r0");
		return -ENOTSUP;
	}
#endif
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
