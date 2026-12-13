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
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include "nvPTXCompiler.h"
#endif
#include <cstring>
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

#include <spdlog/spdlog.h>
#include <stdexcept>
#include <cstdio>

#define NVPTXCOMPILER_SAFE_CALL(x)                                             \
	do {                                                                   \
		nvPTXCompileResult result = x;                                 \
		if (result != NVPTXCOMPILE_SUCCESS) {                          \
			SPDLOG_ERROR("error: {} failed with error code {}",    \
				     #x, (int)result);                         \
			return {};                                             \
		}                                                              \
	} while (0)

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

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
std::optional<std::vector<char>> compile_ptx_to_elf(const std::string &ptx_code,
						    const char *cpu_target)
{
	unsigned int minor_version, major_version;
	NVPTXCOMPILER_SAFE_CALL(
		nvPTXCompilerGetVersion(&major_version, &minor_version));
	SPDLOG_INFO("ptx compiler version: {}.{}", major_version,
		    minor_version);
	SPDLOG_DEBUG("Starting compiling with ptx code: \n{}", ptx_code);
	nvPTXCompilerHandle handle = nullptr;
	NVPTXCOMPILER_SAFE_CALL(nvPTXCompilerCreate(
		&handle, (size_t)ptx_code.size(), ptx_code.c_str()));
	const auto deleter = [](struct nvPTXCompiler *ptr) {
		if (auto err = nvPTXCompilerDestroy(&ptr);
		    err != NVPTXCOMPILE_SUCCESS) {
			SPDLOG_ERROR("Unable to destroy compiler: {}",
				     (int)err);
		}
	};
	std::unique_ptr<struct nvPTXCompiler, decltype(deleter)> compiler(
		handle, deleter);
	std::string opt1 = "--gpu-name=";
	opt1 += cpu_target;
	const char *compile_options[] = { opt1.c_str(), "--verbose" };

	if (auto result = nvPTXCompilerCompile(compiler.get(),
					       std::size(compile_options),
					       compile_options);
	    result != NVPTXCOMPILE_SUCCESS) {
		size_t sz;
		NVPTXCOMPILER_SAFE_CALL(
			nvPTXCompilerGetErrorLogSize(compiler.get(), &sz));
		std::string error(sz, 0);
		if (sz != 0) {
			NVPTXCOMPILER_SAFE_CALL(nvPTXCompilerGetErrorLog(
				compiler.get(), (char *)error.c_str()));
			SPDLOG_ERROR("Unable to compile ptx: {}", error);
			return {};
		}
	}
	size_t elf_size;
	NVPTXCOMPILER_SAFE_CALL(
		nvPTXCompilerGetCompiledProgramSize(compiler.get(), &elf_size));
	std::vector<char> elf_binary(elf_size, 0);
	NVPTXCOMPILER_SAFE_CALL(nvPTXCompilerGetCompiledProgram(
		compiler.get(), (void *)elf_binary.data()));

	{
		size_t info_size;

		NVPTXCOMPILER_SAFE_CALL(nvPTXCompilerGetInfoLogSize(
			compiler.get(), &info_size));
		std::string info(info_size, 0);
		if (info_size != 0) {
			NVPTXCOMPILER_SAFE_CALL(nvPTXCompilerGetInfoLog(
				compiler.get(), (char *)info.c_str()));
			SPDLOG_INFO("Compiler log: {}", info);
		}
	}

	return elf_binary;
}
#endif
thread_local std::optional<uint64_t> current_thread_bpf_cookie;
thread_local std::optional<uint64_t> current_thread_tail_call_ret;
thread_local std::optional<exec_context_info> current_thread_exec_ctx;

bpftime_prog::bpftime_prog(const struct ebpf_inst *insn, size_t insn_cnt,
			   const char *name)
	: name(name)
{
	SPDLOG_DEBUG("Creating bpftime_prog with name {}", name);
	insns.assign(insn, insn + insn_cnt);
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

bool bpftime_audit_async_tail_call_insns(const struct ebpf_inst *insns,
					 size_t insn_cnt,
					 bool &calls_tail_call,
					 bool *needs_stack_snapshot) noexcept
{
	calls_tail_call = false;
	if (needs_stack_snapshot)
		*needs_stack_snapshot = false;
	if (!insns || insn_cnt == 0)
		return false;
	bool eligible = true;
	for (size_t i = 0; i < insn_cnt; ++i) {
		const struct ebpf_inst &inst = insns[i];
		if (inst.code == 0x18) {
			++i;
			continue;
		}
		if (inst.code == 0x8d) { // Indirect CALLX cannot be audited.
			return false;
		}
		if (inst.code != 0x85 || inst.src_reg != 0)
			continue;
		if (inst.imm == 12) { // bpf_tail_call
			calls_tail_call = true;
			if (needs_stack_snapshot)
				*needs_stack_snapshot = true;
			continue;
		}
		// Programs reading arbitrary target memory need a stack snapshot.
		switch (inst.imm) {
		case 4:   // probe_read
		case 112: // probe_read_user
		case 113: // probe_read_kernel
		case 114: // probe_read_user_str
		case 115: // probe_read_kernel_str
			if (needs_stack_snapshot)
				*needs_stack_snapshot = true;
			break;
		// Reject target-mutating, signal, target-stack-walk, and
		// unforwarded identity/attach-TLS helpers so they always
		// execute synchronously in the target process:
		// 15=get_current_uid_gid, 27=get_stackid, 36=probe_write_user,
		// 58=override_return, 67=get_stack, 80=get_current_cgroup_id,
		// 109=send_signal, 117=send_signal_thread,
		// 125=ktime_get_boot_ns, 183=get_func_arg,
		// 184=get_func_ret_id, 186=get_retval, 187=set_retval.
		case 15:
		case 27:
		case 36:
		case 58:
		case 67:
		case 80:
		case 109:
		case 117:
		case 125:
		case 183:
		case 184:
		case 186:
		case 187:
			eligible = false;
			break;
		default:
			break;
		}
	}
	return eligible;
}

int bpftime_prog::bpftime_prog_load(bool jit)
{
	signal_ready = false;
	loaded_from_aot = false;
	program_loaded = false;
	async_tail_call_eligible = false;
	calls_tail_call_helper = false;
	async_needs_stack_snapshot = false;
	cached_chain_state.store(0, std::memory_order_relaxed);
	cached_may_trigger_state.store(0, std::memory_order_relaxed);
	referenced_map_fds.clear();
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
		async_tail_call_eligible = bpftime_audit_async_tail_call_insns(
			insns.data(), insns.size(), calls_tail_call_helper,
			&async_needs_stack_snapshot);
		for (size_t i = 0; i < insns.size(); ++i) {
			const struct ebpf_inst &inst = insns[i];
			if (inst.code == 0x18) {
				if (calls_tail_call_helper &&
				    inst.src_reg == 1 && inst.imm >= 0) {
					bool seen = false;
					for (int fd : referenced_map_fds)
						if (fd == inst.imm)
							seen = true;
					if (!seen)
						referenced_map_fds.push_back(
							inst.imm);
				}
				// Second instruction of a LDDW is data, not code.
				++i;
				continue;
			}
			if (inst.code == 0x8d) // Indirect CALLX cannot be audited here.
				break;
			if (inst.code != 0x85 || inst.src_reg != 0)
				continue;
			if (registered_helper_ids.count(
				    static_cast<unsigned>(inst.imm)) == 0) {
				SPDLOG_ERROR(
					"Program {} calls helper {} which is not registered in the VM. Register the helper (e.g. bpftime_helper_group::add_helper_group_to_prog) or check the bytecode before loading.",
					name, inst.imm);
				return -EINVAL;
			}
		}
	}
	// GPU programs never reach the jitted fn (execute throws, signal exec
	// returns ENOTSUP); keep the pre-cleanup guard to avoid compiling them.
	if (jit && !is_cuda() && !is_rocm()) {
#if defined(__x86_64__)
		// The defect is in the uBPF x86_64 JIT only; the LLVM backend
		// handles r0 atomics correctly, so do not change its path.
		const char *cur_vm_name =
			bpftime::bpftime_get_runtime_config()
				.get_vm_name();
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
		throw std::runtime_error("Unable to execute CUDA/ROCm program");
	}
	uint64_t val = 0;
	int res = 0;
	shm_write_window_guard shm_window;
	uint8_t async_flags = 0;
	if (bpftime::current_perf_sample_override == nullptr &&
	    bpftime_global_shm_is_initialized()) {
		if (auto *ring = bpftime::shm_holder.global_shared_memory
					 .get_async_tail_call_ring()) {
			async_flags = cached_async_exec_flags(
				ring->prog_array_gen.load(
					std::memory_order_acquire),
				[](const bpftime_prog &p) noexcept -> uint8_t {
					auto &shm = bpftime::shm_holder
							    .global_shared_memory;
					auto *r = shm.get_async_tail_call_ring();
					if (!r)
						return 0;
					if (r->is_excluded(p.prog_name(), -1))
						return 4u; // excluded
					uint8_t f = 0;
					if (p.get_prog_fd() >= 0 &&
					    p.is_async_tail_call_eligible() &&
					    r->matches_entry(p.prog_name()))
						f |= 2u; // entry :0
					if (p.does_call_tail_call() &&
					    shm.prog_may_trigger_async_tail_call(
						    p.get_referenced_map_fds()))
						f |= 1u; // tail_call :N
					return f;
				});
		}
	}
	const bool async_excluded = (async_flags & 4u) != 0;
	const bool entry_async = (async_flags & 2u) != 0;
	const bool prefer_async = !entry_async && (async_flags & 1u) != 0;
	struct bpf_cpu_pin_guard {
		bool outermost;
		explicit bpf_cpu_pin_guard(bool prefer_async,
					   bool excluded) noexcept
			: outermost(bpftime_enter_bpf_exec(prefer_async,
							   excluded))
		{
		}
		~bpf_cpu_pin_guard() noexcept
		{
			if (outermost)
				bpftime_leave_bpf_exec();
		}
	} cpu_pin(prefer_async, async_excluded);
	if (cpu_pin.outermost && entry_async &&
	    bpftime_try_offload_async_exec(this, prog_fd, memory, memory_size,
					   0)) {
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
	int result = ebpf_register(vm, info.index, info.name.c_str(), info.fn);
	if (result == 0) {
		signal_ready = false;
		signal_safe_helpers[info.index] = helper_is_async_signal_safe(info.index, info.fn);
		registered_helper_ids.insert(info.index);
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
#if BPFTIME_ENABLE_MPK
	// The MPK access transition has not been audited for signal callbacks.
	return -ENOTSUP;
#endif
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
		auto helper = signal_safe_helpers.find((unsigned)inst.imm);
		if (inst.src_reg != 0 || helper == signal_safe_helpers.end() ||
		    !helper->second) {
			SPDLOG_ERROR("Trap attach rejected for {}: helper {} is not async-signal-safe",
				     name, inst.imm);
			return -ENOTSUP;
		}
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
	async_tail_call_eligible = false;
	calls_tail_call_helper = false;
	async_needs_stack_snapshot = false;
	cached_chain_state.store(0, std::memory_order_relaxed);
	cached_may_trigger_state.store(0, std::memory_order_relaxed);
	referenced_map_fds.clear();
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
