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

extern "C" void ptx_emit(const char *source, const char *sm, const char *name,
                         const char *lines, size_t length, void *result,
                         void (*write)(void *, const char *, size_t)) noexcept
try {
	// Worker threads may enter LLVM before initializing locale ctype tables.
	uselocale(uselocale(nullptr));
	llvm::LLVMContext context;
	llvm::SMDiagnostic diag;
	auto module = llvm::parseAssemblyString(source, diag, context);
	// Registration mutates the global target registry.
	static auto *target = [] {
		LLVMInitializeNVPTXTargetInfo();
		LLVMInitializeNVPTXTarget();
		LLVMInitializeNVPTXTargetMC();
		LLVMInitializeNVPTXAsmPrinter();
		return LLVMGetTargetFromName("nvptx64");
	}();
	constexpr const char *triple = "nvptx64-nvidia-cuda";
	auto machine = module && target
		? LLVMCreateTargetMachine(target, triple, sm, "", LLVMCodeGenLevelDefault, LLVMRelocStatic, LLVMCodeModelDefault)
		: nullptr;
	if (!machine)
		return;
	auto cleanup = llvm::make_scope_exit([&] { LLVMDisposeTargetMachine(machine); });

	// The module copies the layout; run the O2 pass pipeline once before cloning sites.
	auto ir = wrap(module.get());
	LLVMSetTarget(ir, triple);
	auto layout = LLVMCreateTargetDataLayout(machine);
	LLVMSetModuleDataLayout(ir, layout);
	LLVMDisposeTargetData(layout);

	auto options = LLVMCreatePassBuilderOptions();
	auto err = LLVMRunPasses(ir, "default<O2>", machine, options);
	LLVMDisposePassBuilderOptions(options);
	if (err)
		return LLVMConsumeError(err);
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
		auto sym = length ? name + std::to_string(++index) : std::string(name);
		auto *probe = Function::Create(type, GlobalValue::ExternalLinkage, sym, *module);
		if (sym == "bpf_main")
			probe->setCallingConv(CallingConv::PTX_Kernel);
		b.SetInsertPoint(BasicBlock::Create(context, "", probe));
		Value *ctx = ConstantPointerNull::get(b.getPtrTy());
		if (!text.empty()) {
			// Keep the captured line outside the 512-byte frame using word stores for st.u64.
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
	if (LLVMTargetMachineEmitToMemoryBuffer(machine, ir, LLVMAssemblyFile, &error, &ptx))
		return LLVMDisposeMessage(error);
	// The receiver copies the bytes synchronously while the buffer is live.
	write(result, LLVMGetBufferStart(ptx), LLVMGetBufferSize(ptx));
	LLVMDisposeMemoryBuffer(ptx);
} catch (...) {
}
