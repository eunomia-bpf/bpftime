#ifdef PASS_ID
#include <stddef.h>
extern "C" {
extern void ptx_config(int, int, char *);
extern int ptx_process(int, const char *, int, char *);
extern int ptx_process_v2(int, const char *, size_t, const char *, size_t, char *, size_t,
			  size_t *);

void print_config(int length, char *out)
{
	ptx_config(PASS_ID, length, out);
}

int process_input(const char *input, int length, char *out)
{
	return ptx_process(PASS_ID, input, length, out);
}

int process_input_v2(const char *meta, size_t meta_len, const char *ptx, size_t ptx_len,
		     char *out, size_t out_cap, size_t *out_len)
{
	return ptx_process_v2(PASS_ID, meta, meta_len, ptx, ptx_len, out, out_cap,
			      out_len);
}
}
#else
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <locale.h>
#include <regex>

extern "C" bool ptx_regex(const char *pattern, const char *point) noexcept
try {
	return std::regex_search(point, std::regex(pattern));
} catch (...) {
	return false;
}

static bool make_probe(llvm::Module &module, const std::string &name,
		       std::string_view text)
{
	using namespace llvm;
	auto *body = module.getFunction("bpf_main");
	if (!body)
		return false;
	body->setLinkage(GlobalValue::InternalLinkage);
	body->setName("");
	IRBuilder<> b(module.getContext());
	auto *type = FunctionType::get(b.getVoidTy(), false);
	auto *probe = Function::Create(type, GlobalValue::ExternalLinkage, name,
				       module);
	b.SetInsertPoint(BasicBlock::Create(module.getContext(), "", probe));
	Value *ctx = ConstantPointerNull::get(b.getPtrTy());
	if (!text.empty()) {
		// Keep the captured line outside the program's 512-byte frame.
		ctx = b.CreateAlloca(b.getInt64Ty(),
				     b.getInt64(text.size() / 8 + 1));
		for (size_t i = 0; i <= text.size(); i += 8) {
			uint64_t word = 0;
			auto chunk = text.substr(i, 8);
			memcpy(&word, chunk.data(), chunk.size());
			b.CreateStore(b.getInt64(word),
				      b.CreateConstGEP1_64(b.getInt64Ty(), ctx,
							   i / 8));
		}
	}
	auto *call = b.CreateCall(body, { ctx, b.getInt64(0) });
	b.CreateRetVoid();
	InlineFunctionInfo info;
	if (!InlineFunction(*call, info).isSuccess())
		return false;
	body->eraseFromParent();
	return true;
}

extern "C" void ptx_emit(const char *source, const char *sm, const char *name,
                         const char *line, size_t length, void *result,
                         void (*write)(void *, const char *, size_t)) noexcept
try {
	// dlmopen gives the pass its own libc. Threads created by the host
	// can enter it without the ctype tables needed by the IR lexer.
	uselocale(uselocale(nullptr));
	llvm::LLVMContext context;
	llvm::SMDiagnostic diagnostic;
	auto module = llvm::parseAssemblyString(source, diagnostic, context);
	if (!module)
		return;

	// Registration mutates the global target registry.
	static const auto init = [] {
		LLVMInitializeNVPTXTargetInfo();
		LLVMInitializeNVPTXTarget();
		LLVMInitializeNVPTXTargetMC();
		LLVMInitializeNVPTXAsmPrinter();
		return true;
	}();
	(void)init;
	llvm::Triple triple("nvptx64-nvidia-cuda");
	std::string error;
	auto *target =
		llvm::TargetRegistry::lookupTarget("nvptx64", triple, error);
	if (!target)
		return;
#if LLVM_VERSION_MAJOR >= 21
	const auto &target_triple = triple;
#else
	const auto &target_triple = triple.str();
#endif
	std::unique_ptr<llvm::TargetMachine> machine(
		target->createTargetMachine(target_triple, sm, "", {},
					    llvm::Reloc::Static));
	if (!machine)
		return;
	module->setTargetTriple(target_triple);
	module->setDataLayout(machine->createDataLayout());
	llvm::PassBuilder builder(machine.get());
	llvm::LoopAnalysisManager loops;
	llvm::FunctionAnalysisManager functions;
	llvm::CGSCCAnalysisManager sccs;
	llvm::ModuleAnalysisManager modules;
	builder.registerLoopAnalyses(loops);
	builder.registerFunctionAnalyses(functions);
	builder.registerCGSCCAnalyses(sccs);
	builder.registerModuleAnalyses(modules);
	builder.crossRegisterProxies(loops, functions, sccs, modules);
	builder.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2)
		.run(*module, modules);
	if (!make_probe(*module, name, { line, length }))
		return;

	llvm::legacy::PassManager passes;
	llvm::SmallString<0> ptx;
	llvm::raw_svector_ostream out(ptx);
#if LLVM_VERSION_MAJOR >= 18
	constexpr auto assembly = llvm::CodeGenFileType::AssemblyFile;
#else
	constexpr auto assembly = llvm::CGFT_AssemblyFile;
#endif
	if (machine->addPassesToEmitFile(passes, out, nullptr, assembly))
		return;
	passes.run(*module);
	write(result, ptx.data(), ptx.size());
} catch (...) {
	// An empty result reports a failed compilation across the C boundary.
}
#endif
