#ifdef PASS_ID
extern "C" {
extern void ptx_config(int, int, char *);
extern int ptx_process(int, const char *, int, char *);

void print_config(int length, char *out)
{
	ptx_config(PASS_ID, length, out);
}

int process_input(const char *input, int length, char *out)
{
	return ptx_process(PASS_ID, input, length, out);
}
}
#else
#include <llvm/ADT/ScopeExit.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm-c/Core.h>
#include <llvm-c/TargetMachine.h>
#include <llvm-c/Transforms/PassBuilder.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <locale.h>
#include <regex>

extern "C" bool ptx_regex(const char *pattern, const char *point) noexcept
try {
	return std::regex_search(point, std::regex(pattern));
} catch (...) {
	return false;
}

extern "C" void ptx_emit(const char *source, const char *sm, const char *name,
                         const char *lines, size_t length, void *result,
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
	static auto *target = [] {
		LLVMInitializeNVPTXTargetInfo();
		LLVMInitializeNVPTXTarget();
		LLVMInitializeNVPTXTargetMC();
		LLVMInitializeNVPTXAsmPrinter();
		return LLVMGetTargetFromName("nvptx64");
	}();
	if (!target)
		return;

	// The C API accepts the same triple and assembly file type across LLVM
	// versions. Give each compilation its own machine for the requested SM.
	const char *triple = "nvptx64-nvidia-cuda";
	auto machine = LLVMCreateTargetMachine(target, triple, sm, "",
		LLVMCodeGenLevelDefault, LLVMRelocStatic, LLVMCodeModelDefault);
	if (!machine)
		return;
	auto cleanup = llvm::make_scope_exit([&] { LLVMDisposeTargetMachine(machine); });

	// The module copies the layout. Release the temporary before running passes.
	auto ir = wrap(module.get());
	LLVMSetTarget(ir, triple);
	auto layout = LLVMCreateTargetDataLayout(machine);
	LLVMSetModuleDataLayout(ir, layout);
	LLVMDisposeTargetData(layout);

	// Let LLVM register and connect the analysis managers for its O2 pipeline.
	auto options = LLVMCreatePassBuilderOptions();
	auto err = LLVMRunPasses(ir, "default<O2>", machine, options);
	LLVMDisposePassBuilderOptions(options);
	if (err) {
		LLVMConsumeError(err);
		return;
	}
	// Optimize the program once. Each capture site gets its own context
	// and function, but all sites share the same module and target machine.
	using namespace llvm;
	auto *body = module->getFunction("bpf_main");
	if (!body)
		return;
	body->setName("");
	IRBuilder<> b(context);
	auto *type = FunctionType::get(b.getVoidTy(), false);
	StringRef sites(lines, length);
	unsigned index = 0;
	do {
		auto [text, rest] = sites.split('\n');
		auto symbol = length ? name + std::to_string(++index) : std::string(name);
		auto *probe = Function::Create(type, GlobalValue::ExternalLinkage,
					       symbol, *module);
		if (symbol == "bpf_main")
			probe->setCallingConv(CallingConv::PTX_Kernel);
		b.SetInsertPoint(BasicBlock::Create(context, "", probe));
		Value *ctx = ConstantPointerNull::get(b.getPtrTy());
		if (!text.empty()) {
			// Keep the captured line outside the program's 512-byte frame.
			// Use individual word stores to preserve st.u64 in the emitted PTX.
			auto *word = b.getInt64Ty();
			ctx = b.CreateAlloca(word, b.getInt64(text.size() / 8 + 1));
			for (size_t i = 0; i <= text.size(); i += 8) {
				uint64_t bits = 0;
				auto chunk = text.substr(i, 8);
				memcpy(&bits, chunk.data(), chunk.size());
				b.CreateStore(b.getInt64(bits), b.CreateConstGEP1_64(word, ctx, i / 8));
			}
		}
		auto *call = b.CreateCall(body, { ctx });
		b.CreateRetVoid();
		InlineFunctionInfo info;
		if (!InlineFunction(*call, info).isSuccess())
			return;
		sites = rest;
	} while (!sites.empty());
	body->eraseFromParent();

	LLVMMemoryBufferRef ptx = nullptr;
	char *error = nullptr;
	if (LLVMTargetMachineEmitToMemoryBuffer(machine, ir, LLVMAssemblyFile,
					       &error, &ptx)) {
		LLVMDisposeMessage(error);
		return;
	}
	// The receiver copies the bytes synchronously while the buffer is live.
	write(result, LLVMGetBufferStart(ptx), LLVMGetBufferSize(ptx));
	LLVMDisposeMemoryBuffer(ptx);
} catch (...) {
	// An empty result reports a failed compilation across the C boundary.
}
#endif
