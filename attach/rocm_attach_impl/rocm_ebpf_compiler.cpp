// SPDX-License-Identifier: MIT
#include "rocm_ebpf_compiler.hpp"
#include "rocm_device_helpers.inc"
#include "rocm_channel_abi.hpp"
extern "C" {
#include <llvmbpf_compiler.h>
}
#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Support/SourceMgr.h>
#include <optional>
#include <spdlog/spdlog.h>

namespace bpftime::attach
{
namespace
{
std::nullopt_t compile_failed(const char *reason)
{
	SPDLOG_WARN("ROCm eBPF compilation failed: {}", reason);
	return std::nullopt;
}
} // namespace
std::optional<std::string>
compile_rocm_ebpf(const std::vector<ebpf_inst> &instructions,
		  const std::string &entry,
		  const std::vector<rocm_map_binding> &maps)
{
	if (instructions.empty() || instructions.size() >= UINT16_MAX)
		return compile_failed("Invalid ROCm eBPF program length");
	// The compiler validates registers, wide instructions and branches.
	// Check the subset that the device helpers can service here.
	for (size_t pc = 0; pc < instructions.size(); ++pc) {
		const auto &i = instructions[pc];

		const auto cls = i.code & EBPF_CLS_MASK;
		if ((cls == EBPF_CLS_LDX && i.src_reg == 10) ||
		    ((cls == EBPF_CLS_ST || cls == EBPF_CLS_STX) &&
		     i.dst_reg == 10)) {
			// Size bits 3:4 encode W, H, B, DW, including atomics.
			constexpr int widths[] = { 4, 2, 1, 8 };
			const int width = widths[(i.code >> 3) & 3];
			if (i.off < -512 || i.off + width > 0)
				return compile_failed("ROCm stack access out of bounds");
		} else if (i.code == EBPF_OP_LDDW) {
			if (++pc >= instructions.size())
				return compile_failed("Incomplete LDDW");
			if (i.src_reg == 1) {
				auto map =
					std::find_if(maps.begin(), maps.end(),
						     [&](const auto &m) {
							     return m.fd ==
								    i.imm;
						     });
				if (map == maps.end() || !map->invoke ||
				    (map->info.map_type != 1 &&
				     map->info.map_type != 2) ||
				    !map->info.enabled ||
				    map->info.key_size != 4 ||
				    map->info.max_entries <= 0 ||
				    map->info.value_size <= 0 ||
				    map->info.value_size >
					    int(rocm_max_value_size) ||
				    instructions[pc].imm != 0)
					return compile_failed(
						"ROCm requires a retained Hash or Array map with value size <= 4096");
			} else if (i.src_reg != 0)
				return compile_failed(
					"ROCm global-data relocations are not supported yet");
		} else if ((i.code & 0xf7) == EBPF_OP_CALL) {
			if (i.code != EBPF_OP_CALL || i.src_reg != 0 ||
			    (i.imm != rocm_test_println_id &&
			     (i.imm < 1 || i.imm > 3)))
				return compile_failed(
					"ROCm supports map helpers 1/2/3 and bpf_test_println (506)");
		}
	}
	llvmbpf_options options{};
	options.entry = entry.c_str();
	options.context_only = true;
	llvmbpf_buffer ir{};
	if (llvmbpf_emit_with_options(
		    reinterpret_cast<const uint8_t *>(instructions.data()),
		    instructions.size() * sizeof(ebpf_inst), 0, &options, &ir))
		return compile_failed("Cannot emit eBPF IR");
	std::string result(reinterpret_cast<const char *>(ir.data), ir.len);
	llvmbpf_compiler_free(ir);
	return result;
}

llvm::Expected<std::unique_ptr<llvm::Module>>
create_rocm_module(const rocm_probe_snapshot &probes,
		   llvm::LLVMContext &context, uint64_t channel,
		   const std::map<int, uint64_t> &maps)
{
	auto buffer = llvm::MemoryBufferRef(
		llvm::StringRef(
			reinterpret_cast<const char *>(rocm_device_helpers),
			sizeof(rocm_device_helpers)),
		"bpftime.rocm.helpers");
	auto parsed = llvm::parseBitcodeFile(buffer, context);
	if (!parsed)
		return parsed.takeError();
	auto module = std::move(*parsed);
	for (const auto *name :
	     { "_bpf_helper_ext_0506", "_bpf_helper_ext_0001",
	       "_bpf_helper_ext_0002", "_bpf_helper_ext_0003" }) {
		module->getFunction(name)->setLinkage(
			llvm::GlobalValue::ExternalLinkage);
		module->getFunction(name)->addFnAttr(
			llvm::Attribute::AlwaysInline);
	}
	auto *address = module->getFunction("bpftime_rocm_channel_address");
	auto *body = llvm::BasicBlock::Create(context, "entry", address);
	llvm::IRBuilder<> address_builder(body);
	address_builder.CreateRet(address_builder.getInt64(channel));
	address->addFnAttr(llvm::Attribute::AlwaysInline);
	for (const char *name : { "llvm.compiler.used", "llvm.used" })
		if (auto *used = module->getGlobalVariable(name))
			used->eraseFromParent();
	for (const auto &probe : probes.probes) {
		llvm::SMDiagnostic diagnostic;
		auto bpf = llvm::parseAssemblyString(probe->ir, diagnostic,
						     context);
		if (!bpf)
			return llvm::make_error<llvm::StringError>(
				"Cannot parse eBPF IR",
				llvm::inconvertibleErrorCode());
		bpf->setTargetTriple(module->getTargetTriple());
		bpf->setDataLayout(module->getDataLayout());
		for (auto it = bpf->global_begin(); it != bpf->global_end();) {
			auto &global = *it++;
			auto name = global.getName();
			if (!name.consume_front("__llvmbpf_pseudo_map_fd_"))
				continue;
			uint32_t fd;
			const bool bad_name = name.getAsInteger(16, fd);
			auto map_it = maps.find(fd);
			if (bad_name || map_it == maps.end() || !channel)
				return llvm::make_error<llvm::StringError>(
					"Unbound ROCm map relocation",
					llvm::inconvertibleErrorCode());
			global.replaceAllUsesWith(
				llvm::ConstantExpr::getIntToPtr(
					llvm::ConstantInt::get(
						llvm::Type::getInt64Ty(context),
						map_it->second),
					global.getType()));
			global.eraseFromParent();
		}
		// AMDGPU allocas use AS5. Convert private pointers to flat
		// before representing their values in the eBPF ABI's 64-bit
		// registers.
		for (auto &f : *bpf)
			for (auto &bb : f)
				for (auto it = bb.begin(); it != bb.end();) {
					auto *a =
						llvm::dyn_cast<llvm::AllocaInst>(
							&*it++);
					if (!a || a->getAddressSpace() != 0)
						continue;
					llvm::IRBuilder<> builder(a);
					auto *local = builder.CreateAlloca(
						a->getAllocatedType(), 5,
						a->getArraySize(),
						a->getName() + ".private");
					local->setAlignment(a->getAlign());
					a->replaceAllUsesWith(
						builder.CreateAddrSpaceCast(
							local, a->getType()));
					a->eraseFromParent();
				}
		if (llvm::Linker::linkModules(*module, std::move(bpf)))
			return llvm::make_error<llvm::StringError>(
				"Cannot link eBPF IR",
				llvm::inconvertibleErrorCode());
	}
	std::string diagnostics;
	llvm::raw_string_ostream out(diagnostics);
	if (llvm::verifyModule(*module, &out))
		return llvm::make_error<llvm::StringError>(
			diagnostics, llvm::inconvertibleErrorCode());
	return module;
}
} // namespace bpftime::attach
