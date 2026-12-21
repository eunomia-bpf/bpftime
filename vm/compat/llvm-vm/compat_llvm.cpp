// SPDX-License-Identifier: MIT
#include "ebpf-vm.h"
#include "llvmbpf.hpp"
#include <cstddef>
#include <cstring>
#include <new>
#include "ring_logger.hpp"

using VM = bpftime::llvmbpf_vm;
using resolver = uint64_t (*)(uint32_t);

// Mirrors the repr(C) tables in vm-core. The opaque handle owns the VM.
struct lddw_helpers {
	resolver fd, idx;
	uint64_t (*val)(uint64_t);
	resolver var, code;
};

struct llvm_ops {
	VM *(*create)();
	void (*destroy)(VM *);
	int (*register_helper)(VM *, unsigned, const char *, void *);
	int (*load)(VM *, const uint8_t *, uint32_t, char **);
	void (*unload)(VM *);
	int (*exec)(VM *, void *, size_t, uint64_t *);
	ebpf_jit_fn (*compile)(VM *, char **);
	void (*set_lddw)(VM *, lddw_helpers);
	ebpf_jit_fn (*load_aot)(VM *, const uint8_t *, size_t);
};

static_assert(sizeof(lddw_helpers) == 5 * sizeof(resolver));
static_assert(offsetof(lddw_helpers, fd) == 0);
static_assert(offsetof(lddw_helpers, idx) == 1 * sizeof(resolver));
static_assert(offsetof(lddw_helpers, val) == 2 * sizeof(resolver));
static_assert(offsetof(lddw_helpers, var) == 3 * sizeof(resolver));
static_assert(offsetof(lddw_helpers, code) == 4 * sizeof(resolver));

static_assert(sizeof(llvm_ops) == 9 * sizeof(resolver));
static_assert(offsetof(llvm_ops, create) == 0);
static_assert(offsetof(llvm_ops, destroy) == 1 * sizeof(resolver));
static_assert(offsetof(llvm_ops, register_helper) == 2 * sizeof(resolver));
static_assert(offsetof(llvm_ops, load) == 3 * sizeof(resolver));
static_assert(offsetof(llvm_ops, unload) == 4 * sizeof(resolver));
static_assert(offsetof(llvm_ops, exec) == 5 * sizeof(resolver));
static_assert(offsetof(llvm_ops, compile) == 6 * sizeof(resolver));
static_assert(offsetof(llvm_ops, set_lddw) == 7 * sizeof(resolver));
static_assert(offsetof(llvm_ops, load_aot) == 8 * sizeof(resolver));

extern "C" __attribute__((visibility("default"))) const llvm_ops *
register_llvm_vm_factory()
{
	static constexpr llvm_ops ops = {
		[]() { return new (std::nothrow) VM; },
		[](VM *vm) { delete vm; },
		[](VM *vm, unsigned id, const char *name, void *fn) {
			return vm->register_external_function(id, name, fn);
		},
		[](VM *vm, const uint8_t *code, uint32_t size, char **err) {
			int rc = vm->load_code(code, size);
			if (rc < 0)
				*err = strdup(vm->get_error_message().c_str());
			return rc;
		},
		[](VM *vm) { vm->unload_code(); },
		[](VM *vm, void *mem, size_t len, uint64_t *out) {
			return vm->exec(mem, len, *out);
		},
		[](VM *vm, char **err) {
			auto jit = vm->compile();
			if (!jit)
				*err = strdup(vm->get_error_message().c_str());
			return jit.value_or(nullptr);
		},
		[](VM *vm, lddw_helpers h) {
			vm->set_lddw_helpers(h.fd, h.idx, h.val, h.var, h.code);
		},
		[](VM *vm, const uint8_t *buf, size_t size) {
			return vm->load_aot_object({ buf, buf + size })
				.value_or(nullptr);
		},
	};
	return &ops;
}

// The preload supplies its ring writer. Standalone clients need no runtime.
extern "C" void bpftime_llvm_set_logger(const char *target,
					void (*emit)(int, const char *,
						     size_t)) noexcept
{
#ifdef DEFAULT_LOGGER_OUTPUT_PATH
	if (!target)
		target = DEFAULT_LOGGER_OUTPUT_PATH;
#endif
	bpftime::bpftime_set_logger<spdlog::sinks::callback_sink_st>(
		target ? target : "", [emit](const auto &msg) {
			emit(msg.level, msg.payload.data(), msg.payload.size());
		});
}

// Standalone clients can reserve stdout for results and emitted IR.
extern "C" void bpftime_llvm_silence_logs() noexcept
{
	spdlog::set_level(spdlog::level::off);
}

// Keep the optional and its vector inside the C++ ABI. The byte span is
// valid only for the duration of the synchronous callback.
extern "C" void bpftime_llvm_compile_aot(
	VM *vm, bool print_ir, void (*emit)(void *, const uint8_t *, size_t),
	void *ctx) noexcept
{
	if (vm && emit) {
		auto object = vm->do_aot_compile(print_ir);
		if (object && !object->empty())
			emit(ctx, object->data(), object->size());
	}
}
