// SPDX-License-Identifier: MIT
#include "rocm_ebpf_compiler.hpp"
#include "rocm_device_helpers.inc"
#include "rocm_channel_abi.hpp"
extern "C" {
#include <llvmbpf_compiler.h>
}
#include <llvm/ADT/StringExtras.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Support/SourceMgr.h>
#include <algorithm>
#include <spdlog/spdlog.h>

namespace bpftime::attach
{
std::optional<std::string>
compile_rocm_ebpf(const std::vector<ebpf_inst> &code, const std::string &entry,
		  const std::vector<rocm_map_binding> &maps)
{
	auto reject = [](const char *reason) {
		SPDLOG_WARN("ROCm eBPF compilation failed: {}", reason);
		return std::nullopt;
	};
	if (code.empty() || code.size() >= UINT16_MAX)
		return reject("Invalid program length");

	// The compiler validates registers, wide instructions and branches.
	// Check the subset that the device helpers can service here. A wide
	// instruction's second word has opcode zero, so needs no special skip.
	for (size_t pc = 0; pc < code.size(); ++pc) {
		const auto &i = code[pc];
		const auto cls = i.code & EBPF_CLS_MASK;
		if ((cls == EBPF_CLS_LDX && i.src_reg == 10) ||
		    ((cls == EBPF_CLS_ST || cls == EBPF_CLS_STX) &&
		     i.dst_reg == 10)) {
			// Size bits 3:4 encode W, H, B, DW, including atomics.
			constexpr int widths[] = { 4, 2, 1, 8 };
			if (i.off < -512 ||
			    i.off + widths[(i.code >> 3) & 3] > 0)
				return reject("Stack access out of bounds");
		} else if (i.code == EBPF_OP_LDDW && i.src_reg) {
			if (i.src_reg != 1 || pc + 1 == code.size() ||
			    code[pc + 1].imm)
				return reject("Invalid or unsupported "
					      "map relocation");
			auto map = std::ranges::find(maps, i.imm,
						     &rocm_map_binding::fd);
			if (map == maps.end() || !map->invoke)
				return reject("Map is not retained");
			const auto &m = map->info;
			if (!m.enabled ||
			    (m.map_type != 1 && m.map_type != 2) ||
			    m.key_size != 4 || m.max_entries <= 0 ||
			    m.value_size <= 0 ||
			    m.value_size > int(rocm_max_value_size))
				return reject("Expected Hash or Array with "
					      "value size <= 4096");
		} else if (i.code == EBPF_OP_CALL &&
			   (i.src_reg || (i.imm != rocm_test_println_id &&
					  (i.imm < 1 || i.imm > 3)))) {
			return reject(
				"Supported helpers are map operations 1/2/3 "
				"and bpf_test_println (506)");
		}
	}

	llvmbpf_options options{};
	options.entry = entry.c_str();
	options.context_only = true;
	llvmbpf_buffer ir{};
	auto bytes = reinterpret_cast<const uint8_t *>(code.data());
	if (llvmbpf_emit_with_options(bytes, code.size() * sizeof(ebpf_inst), 0,
				      &options, &ir))
		return reject("Cannot emit eBPF IR");
	std::string result(reinterpret_cast<const char *>(ir.data), ir.len);
	llvmbpf_compiler_free(ir);
	return result;
}

llvm::Expected<std::unique_ptr<llvm::Module>>
create_rocm_module(const rocm_probe_snapshot &probes, llvm::LLVMContext &ctx,
		   uint64_t channel, const std::map<int, uint64_t> &maps)
{
	using namespace llvm;
	auto bytes = toStringRef(ArrayRef(rocm_device_helpers));
	auto parsed = parseBitcodeFile({ bytes, "bpftime.rocm.helpers" }, ctx);
	if (!parsed)
		return parsed.takeError();
	auto module = std::move(*parsed);
	for (auto &helper : *module) {
		if (helper.getName().starts_with("_bpf_helper_ext_")) {
			helper.setLinkage(GlobalValue::ExternalLinkage);
			helper.addFnAttr(Attribute::AlwaysInline);
		}
	}
	auto *address = module->getFunction("bpftime_rocm_channel_address");
	IRBuilder<> builder(BasicBlock::Create(ctx, "entry", address));
	builder.CreateRet(builder.getInt64(channel));
	address->addFnAttr(Attribute::AlwaysInline);
	for (auto name : { "llvm.compiler.used", "llvm.used" })
		if (auto *used = module->getGlobalVariable(name))
			used->eraseFromParent();

	for (const auto &probe : probes.probes) {
		SMDiagnostic diagnostic;
		auto bpf = parseAssemblyString(probe->ir, diagnostic, ctx);
		if (!bpf)
			return createStringError("Cannot parse eBPF IR");
		bpf->setTargetTriple(module->getTargetTriple());
		bpf->setDataLayout(module->getDataLayout());

		for (auto &global : make_early_inc_range(bpf->globals())) {
			auto name = global.getName();
			if (!name.consume_front("__llvmbpf_pseudo_map_fd_"))
				continue;
			uint32_t fd = 0;
			auto slot = channel && !name.getAsInteger(16, fd) ?
					    maps.find(fd) :
					    maps.end();
			if (slot == maps.end())
				return createStringError(
					"Unbound ROCm map relocation");
			auto *id = builder.getInt64(slot->second);
			global.replaceAllUsesWith(ConstantExpr::getIntToPtr(
				id, global.getType()));
			global.eraseFromParent();
		}

		// AMDGPU allocas use AS5. Convert private pointers to flat
		// before representing their values in the eBPF ABI's 64-bit
		// registers.
		for (auto &f : *bpf) {
			for (auto &inst :
			     make_early_inc_range(instructions(f))) {
				auto *a = dyn_cast<AllocaInst>(&inst);
				if (!a || a->getAddressSpace() != 0)
					continue;
				builder.SetInsertPoint(a);
				auto *local = builder.CreateAlloca(
					a->getAllocatedType(), 5,
					a->getArraySize());
				local->setAlignment(a->getAlign());
				a->replaceAllUsesWith(
					builder.CreateAddrSpaceCast(
						local, a->getType()));
				a->eraseFromParent();
			}
		}
		if (Linker::linkModules(*module, std::move(bpf)))
			return createStringError("Cannot link eBPF IR");
	}

	std::string diagnostics;
	raw_string_ostream out(diagnostics);
	if (verifyModule(*module, &out))
		return createStringError(diagnostics);
	return module;
}
} // namespace bpftime::attach
