#include "ebpf_inst.h"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <cerrno>
#include <memory>
#include <string>
#include <ubpf.h>
#include "jit_elf.hpp"
#include <array>
#include <cstring>
#if defined(__linux__) && defined(__x86_64__)
extern "C" size_t ubpf_get_jit_size(const struct ubpf_vm *vm);
#endif
#include <bpftime_vm_compat.hpp>
#include <compat_ubpf.hpp>
#include <vector>

namespace bpftime::vm::compat
{

std::unique_ptr<bpftime_vm_impl> create_ubpf_vm_instance()
{
	auto vm = std::make_unique<ubpf::bpftime_ubpf_vm>();
	if (!vm->is_valid()) {
		return nullptr;
	}
	return vm;
}

} // namespace bpftime::vm::compat

using namespace bpftime::vm::ubpf;

// uBPF defaults its fault sink to fprintf(stderr, ...). Inside an
// LD_PRELOADed agent that would leak runtime faults into the host
// process's stderr, so swallow them by default. Callers can still
// override the sink through register_error_print_callback().
static int silent_ubpf_error_print(FILE *, const char *, ...) noexcept
{
	return 0;
}

bpftime_ubpf_vm::bpftime_ubpf_vm()
{
	ubpf_vm = ubpf_create();
	if (!ubpf_vm) {
		error_string = "Unable to create ubpf virtual machine";
		SPDLOG_ERROR("{}", error_string);
		return;
	}
	// Keep every uBPF fault site away from the host's stderr.
	ubpf_set_error_print(ubpf_vm, silent_ubpf_error_print);
	// uBPF's loader only rejects the exact offset == -1 self-jump, so
	// any other backward jump would loop forever in the interpreter.
	// Bound the executed instruction count; 1,000,000 matches the
	// Linux kernel's BPF_COMPLEXITY_LIMIT_INSNS complexity limit.
	ubpf_set_instruction_limit(ubpf_vm, 1000000, nullptr);
}

bpftime_ubpf_vm::~bpftime_ubpf_vm()
{
	if (ubpf_vm) {
		ubpf_destroy(ubpf_vm);
	}
}

std::string bpftime_ubpf_vm::get_error_message()
{
	return error_string;
}

bool bpftime_ubpf_vm::toggle_bounds_check(bool enable)
{
	return ubpf_vm ? ubpf_toggle_bounds_check(ubpf_vm, enable) : false;
}

void bpftime_ubpf_vm::register_error_print_callback(int (*fn)(FILE *,
							      const char *,
							      ...))
{
	if (ubpf_vm) {
		ubpf_set_error_print(ubpf_vm, fn);
	}
}

int bpftime_ubpf_vm::register_external_function(size_t index,
						const std::string &name,
						void *fn)
{
	if (!ubpf_vm) {
		return -1;
	}
	// Allocate one more id
	size_t next_id = next_helper_id++;
	helper_id_map[index] = next_id;
	int err = ubpf_register(ubpf_vm, next_id, name.c_str(),
				(external_function_t)fn);
	if (!err && name == "bpf_tail_call")
		err = ubpf_set_unwind_function_index(ubpf_vm, next_id);
	return err;
}

int bpftime_ubpf_vm::register_data_bounds_check(
	bool (*fn)(void *context, uint64_t addr, uint64_t size), void *context)
{
	if (!ubpf_vm) {
		return -1;
	}
	return ubpf_register_data_bounds_check(ubpf_vm, context,
					       reinterpret_cast<ubpf_bounds_check>(fn));
}

int bpftime_ubpf_vm::load_code(const void *code, size_t code_len)
{
	if (!ubpf_vm) {
		return -1;
	}
	SPDLOG_DEBUG("Loading instructions of ubpf vm with length {}",
		     code_len);
	if (code_len % 8 != 0) {
		error_string = "Length of code must be a multiple of 8";
		return -1;
	}
	auto insn_count = code_len / 8;
	std::vector<ebpf_inst> insns((ebpf_inst *)code,
				     (ebpf_inst *)code + insn_count);
	for (size_t i = 0; i < insn_count; i++) {
		auto &curr_insn = insns[i];
		// Only static helper calls carry IDs. Local calls carry relative
		// offsets; leave those and unsupported call kinds to uBPF.
		if (curr_insn.code == EBPF_OP_CALL && curr_insn.src_reg == 0) {
			if (auto itr = helper_id_map.find(curr_insn.imm);
			    itr != helper_id_map.end()) {
				curr_insn.imm = itr->second;
				SPDLOG_DEBUG(
					"Patched call at pc {}, helper {} to {}",
					i, curr_insn.imm, itr->second);
			} else {
				if (curr_insn.imm >= 64) {
					error_string =
						"invalid call immediate at PC " +
						std::to_string(i);
					return -EINVAL;
				} else {
					error_string =
						"call to nonexistent function " +
						std::to_string(curr_insn.imm) +
						" at PC " + std::to_string(i);
					return -EINVAL;
				}
			}
		} else
			// Patch LDDW
			if (curr_insn.code == EBPF_OP_LDDW) {
				if (i + 1 == insn_count) {
					error_string =
						"Unable to patch lddw instructions at " +
						std::to_string(i) +
						", it's the last instruction";
					return -EINVAL;
				}
				SPDLOG_DEBUG("Checking lddw at pc {}", i);
				auto &next_insn = insns[i + 1];
				uint64_t imm;
				// Patch lddw instructions..
				if (curr_insn.src_reg == 0) {
					imm = ((uint64_t)(uint32_t)
						       curr_insn.imm) |
					      ((uint64_t)(uint32_t)next_insn.imm
					       << 32);
				} else if (curr_insn.src_reg == 1) {
					if (!map_by_fd) {
						error_string =
							"Unable to patch lddw instruction at " +
							std::to_string(i) +
							", map_by_fd not defined";
						return -EINVAL;
					}
					imm = map_by_fd(curr_insn.imm);
				} else if (curr_insn.src_reg == 2) {
					if (!map_by_fd || !map_val) {
						error_string =
							"Unable to patch lddw instruction at " +
							std::to_string(i) +
							", map_by_fd or map_val not defined";
						return -EINVAL;
					}
					imm = map_val(map_by_fd(
						      curr_insn.imm)) +
					      next_insn.imm;
				} else if (curr_insn.src_reg == 3) {
					if (!var_addr) {
						error_string =
							"Unable to patch lddw instruction at " +
							std::to_string(i) +
							", var_addr not defined";
						return -EINVAL;
					}
					imm = var_addr(curr_insn.imm);
				} else if (curr_insn.src_reg == 4) {
					if (!code_addr) {
						error_string =
							"Unable to patch lddw instruction at " +
							std::to_string(i) +
							", code_addr not defined";
						return -EINVAL;
					}
					imm = code_addr(curr_insn.imm);
				} else if (curr_insn.src_reg == 5) {
					if (!map_by_idx) {
						error_string =
							"Unable to patch lddw instruction at " +
							std::to_string(i) +
							", map_by_idx not defined";
						return -EINVAL;
					}
					imm = map_by_idx(curr_insn.imm);
				} else if (curr_insn.src_reg == 6) {
					if (!map_by_idx || !map_val) {
						error_string =
							"Unable to patch lddw instruction at " +
							std::to_string(i) +
							", map_by_idx or map_val not defined";
						return -EINVAL;
					}
					imm = map_val(map_by_idx(
						      curr_insn.imm)) +
					      next_insn.imm;
				} else {
					error_string =
						"Unable to patch lddw instruction at " +
						std::to_string(i) +
						", unsupported src_reg " +
						std::to_string(
							curr_insn.src_reg);

					return -EINVAL;
				}
				SPDLOG_DEBUG(
					"Patched lddw instruction at pc {}, imm={:x}",
					i, imm);
				curr_insn.imm = imm & 0xffffffff;
				next_insn.imm = imm >> 32;
				curr_insn.src_reg = 0;
				i++;
			}
	}
	char *errmsg = nullptr;
	int err;
	if (err = ubpf_load(ubpf_vm, insns.data(), insns.size() * 8, &errmsg);
	    err < 0) {
		error_string = errmsg;
		free(errmsg);
	}
	return err;
}

void bpftime_ubpf_vm::unload_code()
{
	if (ubpf_vm) {
		ubpf_unload_code(ubpf_vm);
	}
}

int bpftime_ubpf_vm::exec(void *mem, size_t mem_len, uint64_t &bpf_return_value)
{
	return ubpf_vm ? ubpf_exec(ubpf_vm, mem, mem_len, &bpf_return_value) :
			 -1;
}

std::optional<bpftime::vm::compat::precompiled_ebpf_function>
bpftime_ubpf_vm::compile()
{
	if (!ubpf_vm) {
		return {};
	}
	// uBPF emits native code into a fixed-size scratch buffer (64 KiB by
	// default). Large programs can overflow it; double the buffer and
	// retry instead of failing the whole program load. A failed compile
	// only frees its scratch buffer, the loaded bytecode stays valid for
	// the next attempt.
	size_t jit_code_size = 64 * 1024;
	constexpr size_t max_jit_code_size = 4 * 1024 * 1024;
	for (;;) {
		ubpf_set_jit_code_size(ubpf_vm, jit_code_size);
		char *errmsg = nullptr;
		auto result = ubpf_compile(ubpf_vm, &errmsg);
		if (result) {
#if defined(__linux__) && defined(__x86_64__)
            const size_t size = ubpf_get_jit_size(ubpf_vm);
            uint32_t count = 0, magic = 0;
            const auto *bytes = reinterpret_cast<const unsigned char *>(result);
            if (size < 8) return {};
            std::memcpy(&count, bytes + size - 8, 4);
            std::memcpy(&magic, bytes + size - 4, 4);
            std::array<jit_cfi_row, 64> rows{};
            if (magic != 0x43464942 || !count || count > rows.size() ||
                count * sizeof(jit_cfi_row) > size - 8) return {};
            std::memcpy(rows.data(), bytes + size - 8 - count * sizeof(jit_cfi_row),
                        count * sizeof(jit_cfi_row));
            if (publish_jit_elf(reinterpret_cast<void *>(result), size,
                                rows.data(), count) < 0) {
                error_string = "Unable to publish uBPF ELF unwind image";
                return {};
            }
#endif
			return result;
		}
		std::string reason(errmsg);
		free(errmsg);
		if (reason == "Target buffer too small" &&
		    jit_code_size < max_jit_code_size) {
			jit_code_size = std::min(jit_code_size * 2,
						 max_jit_code_size);
			SPDLOG_DEBUG(
				"uBPF JIT buffer overflowed; retrying with {} bytes",
				jit_code_size);
			continue;
		}
		error_string = reason;
		SPDLOG_ERROR("Failed to compile using ubpf: {}",
			     error_string);
		return {};
	}
}

void bpftime_ubpf_vm::set_lddw_helpers(uint64_t (*map_by_fd)(uint32_t),
				       uint64_t (*map_by_idx)(uint32_t),
				       uint64_t (*map_val)(uint64_t),
				       uint64_t (*var_addr)(uint32_t),
				       uint64_t (*code_addr)(uint32_t))
{
	this->map_by_fd = map_by_fd;
	this->map_by_idx = map_by_idx;
	this->map_val = map_val;
	this->var_addr = var_addr;
	this->code_addr = code_addr;
}

int bpftime_ubpf_vm::set_unwind_function_index(size_t idx)
{
	return ubpf_vm ? ubpf_set_unwind_function_index(ubpf_vm, idx) : -1;
}

int bpftime_ubpf_vm::set_pointer_secret(uint64_t secret)
{
	return ubpf_vm ? ubpf_set_pointer_secret(ubpf_vm, secret) : -1;
}

namespace bpftime::vm::compat
{
namespace ubpf
{
__attribute__((constructor)) static inline void register_ubpf_vm_factory()
{
	register_vm_factory("ubpf", create_ubpf_vm_instance);
	SPDLOG_DEBUG("ubpf register vm factory\n");
}
} // namespace ubpf
} // namespace bpftime::vm::compat
