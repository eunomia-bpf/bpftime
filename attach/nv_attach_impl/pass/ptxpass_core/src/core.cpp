#include "ptxpass/core.hpp"
#include "spdlog/spdlog.h"
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <set>
#include <string_view>
#include <cstring>
extern "C" {
#include <llvmbpf_compiler.h>
}
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include "json.hpp"

using nlohmann::json;

namespace ptxpass
{

template <typename Fn>
static void for_each_line(std::string_view input, Fn &&fn)
{
	size_t start = 0;
	while (start < input.size()) {
		const auto end = input.find('\n', start);
		if (end == std::string_view::npos) {
			fn(input.substr(start));
			break;
		}
		fn(input.substr(start, end - start));
		start = end + 1;
	}
}

static std::vector<std::regex>
compile_regex_list(const std::vector<std::string> &patterns)
{
	std::vector<std::regex> out;
	out.reserve(patterns.size());
	for (const auto &p : patterns) {
		out.emplace_back(p, std::regex::ECMAScript);
	}
	return out;
}

AttachPointMatcher::AttachPointMatcher(const attach_points::AttachPoints &points)
	: includeRegexes(compile_regex_list(points.includes)),
	  excludeRegexes(compile_regex_list(points.excludes))
{
}

bool AttachPointMatcher::matches(const std::string &attachPoint) const
{
	bool included = false;
	for (const auto &r : includeRegexes) {
		if (std::regex_search(attachPoint, r)) {
			included = true;
			break;
		}
	}
	if (!included)
		return false;
	for (const auto &r : excludeRegexes) {
		if (std::regex_search(attachPoint, r)) {
			return false;
		}
	}
	return true;
}

std::string read_all_from_stdin()
{
	std::string input(std::istreambuf_iterator<char>(std::cin), {});
	if (!std::cin.good() && !std::cin.eof()) {
		SPDLOG_ERROR("Failed to read from stdin");
		return {};
	}
	return input;
}

bool is_whitespace_only(const std::string &s)
{
	for (char c : s) {
		if (!(c == ' ' || c == '\n' || c == '\r' || c == '\t' ||
		      c == '\v' || c == '\f')) {
			return false;
		}
	}
	return true;
}

std::string get_env(const char *key)
{
	const char *v = std::getenv(key);
	return v ? std::string(v) : std::string();
}

static bool parse_ptx_version_number(std::string_view sv, double &out)
{
	while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
			       sv.front() == '\r' || sv.front() == '\n'))
		sv.remove_prefix(1);
	const char *end = sv.data() + sv.size();
	unsigned long major = 0, minor = 0;
	auto [p, ec] = std::from_chars(sv.data(), end, major);
	if (ec != std::errc{})
		return false;
	out = static_cast<double>(major);
	if (p < end && *p == '.') {
		auto [q, fec] = std::from_chars(p + 1, end, minor);
		if (fec == std::errc{} && q > p + 1) {
			double scale = 1.0;
			for (const char *c = p + 1; c < q; ++c)
				scale *= 10.0;
			out += static_cast<double>(minor) / scale;
		}
	}
	return true;
}

// Validation: basic checks as placeholders
bool validate_input(const std::string &input, const json &validation)
{
	if (validation.is_null() || !validation.is_object())
		return true;
	if (auto it = validation.find("require_entry");
	    it != validation.end() && it->is_boolean() && it->get<bool>()) {
		if (!contains_entry_function(input))
			return false;
	}
	if (auto it = validation.find("require_ret");
	    it != validation.end() && it->is_boolean() && it->get<bool>()) {
		if (!contains_ret_instruction(input))
			return false;
	}
	if (auto it = validation.find("ptx_version_min");
	    it != validation.end() && it->is_string()) {
		if (!validate_ptx_version(
			    input, it->get_ref<const std::string &>()))
			return false;
	}
	return true;
}

bool contains_entry_function(const std::string &input)
{
	return input.find(".visible .entry") != std::string::npos;
}

bool contains_ret_instruction(const std::string &input)
{
	return input.find("\n    ret;") != std::string::npos ||
	       input.find("\n\tret;") != std::string::npos;
}

bool validate_ptx_version(const std::string &input,
			  const std::string &minVersion)
{
	// Expect line like: .version 7.0
	double want = 0.0;
	if (!parse_ptx_version_number(minVersion, want))
		return true;
	std::optional<bool> version_ok;
	for_each_line(input, [&](std::string_view line) {
		if (version_ok.has_value())
			return;
		if (line.rfind(".version", 0) == 0) {
			double have = 0.0;
			version_ok = parse_ptx_version_number(line.substr(8),
							      have) ?
					     (have >= want) :
					     true;
		}
	});
	return version_ok.value_or(true);
}

} // namespace ptxpass

namespace ptxpass
{
std::string filter_out_version_headers_ptx(const std::string &input)
{
	static const std::string FILTERED_OUT_PREFIXES[] = {
		".version", ".target", ".address_size", "//"
	};

	std::set<std::string> seen;
	std::string filtered;
	filtered.reserve(input.size());
	for_each_line(input, [&](std::string_view line) {
		bool skip = false;
		for (const auto &p : FILTERED_OUT_PREFIXES) {
			if (line.rfind(p, 0) == 0) {
				if (seen.contains(p)) {
					skip = true;
				} else {
					seen.insert(p);
				}
				break;
			}
		}
		if (!skip)
			filtered.append(line).push_back('\n');
	});
	return filtered;
}

// The device trampoline calls a void function. The compiler's standalone
// entry returns r0 and accepts a context and length.
static bool make_probe(llvm::Module &module, const std::string &name,
		       bool with_arguments, std::string_view text)
{
	using namespace llvm;
	auto *body = module.getFunction("bpf_main");
	if (!body)
		return false;
	body->setLinkage(GlobalValue::InternalLinkage);
	body->setName("");
	IRBuilder<> b(module.getContext());
	SmallVector<Type *, 2> params;
	if (with_arguments)
		params = { b.getPtrTy(1), b.getInt64Ty() };
	auto *type = FunctionType::get(b.getVoidTy(), params, false);
	auto *probe = Function::Create(type, GlobalValue::ExternalLinkage, name,
				       module);
	b.SetInsertPoint(BasicBlock::Create(module.getContext(), "", probe));
	Value *ctx = ConstantPointerNull::get(b.getPtrTy());
	Value *len = b.getInt64(0);
	if (with_arguments) {
		ctx = b.CreateAddrSpaceCast(probe->getArg(0), b.getPtrTy());
		len = probe->getArg(1);
	} else if (!text.empty()) {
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
	auto *call = b.CreateCall(body, { ctx, len });
	b.CreateRetVoid();
	InlineFunctionInfo info;
	if (!InlineFunction(*call, info).isSuccess())
		return false;
	body->eraseFromParent();
	return true;
}

std::string compile_ebpf_to_ptx_from_words(
	const std::vector<uint64_t> &words, const std::string &target_sm,
	const std::string &func_name,
	bool add_register_guard_and_filter_version_headers, bool with_arguments,
	std::string_view text)
{
	// CUDA helpers consume map fds. Other pseudo loads need a resolver
	// for device addresses and cannot use the fd as a pointer.
	for (auto word : words)
		if ((word & 0xff) == 0x18 && ((word >> 12) & 15) > 1)
			return {};
	llvmbpf_options options{};
	options.resolve_lddw = [](uint8_t, uint32_t id) -> uint64_t {
		return id;
	};
	llvmbpf_buffer ir{};
	if (llvmbpf_emit_with_options(
		    reinterpret_cast<const uint8_t *>(words.data()),
		    words.size() * sizeof(uint64_t), 0, &options, &ir))
		return {};
	llvm::LLVMContext context;
	llvm::SMDiagnostic diagnostic;
	// The assembly lexer requires a trailing NUL beyond the input span.
	std::string source(reinterpret_cast<const char *>(ir.data), ir.len);
	llvmbpf_compiler_free(ir);
	auto module = llvm::parseAssemblyString(source, diagnostic, context);
	if (!module)
		return {};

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
		return {};
#if LLVM_VERSION_MAJOR >= 21
	const auto &target_triple = triple;
#else
	const auto &target_triple = triple.str();
#endif
	std::unique_ptr<llvm::TargetMachine> machine(
		target->createTargetMachine(target_triple, target_sm, "", {},
					    llvm::Reloc::Static));
	if (!machine)
		return {};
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
	if (!make_probe(*module, func_name, with_arguments, text))
		return {};

	llvm::legacy::PassManager passes;
	llvm::SmallString<0> ptx;
	llvm::raw_svector_ostream out(ptx);
#if LLVM_VERSION_MAJOR >= 18
	constexpr auto assembly = llvm::CodeGenFileType::AssemblyFile;
#else
	constexpr auto assembly = llvm::CGFT_AssemblyFile;
#endif
	if (machine->addPassesToEmitFile(passes, out, nullptr, assembly))
		return {};
	passes.run(*module);
	auto filtered_ptx =
		filter_compiled_ptx_for_ebpf_program(ptx.str().str());
	if (add_register_guard_and_filter_version_headers) {
		filtered_ptx =
			bpftime::attach::add_register_guard_for_ebpf_ptx_func(
				filtered_ptx);
	}
	return filtered_ptx;
}

std::string filter_compiled_ptx_for_ebpf_program(std::string input)
{
	static const std::string FILTERED_OUT_PREFIXES[] = {
		".version", ".target", ".address_size", "//"
	};
	static const std::regex FILTERED_OUT_REGEXS[] = {
		std::regex(
			R"(\.extern\s+\.func\s+\(\s*\.param\s+\.b64\s+func_retval0\s*\)\s+_bpf_helper_ext_\d{4}\s*\(\s*(?:\.param\s+\.b64\s+_bpf_helper_ext_\d{4}_param_\d+\s*,\s*)*\.param\s+\.b64\s+_bpf_helper_ext_\d{4}_param_\d+\s*\)\s*;)"),

	};
	static const std::string FILTERED_OUT_SECTION[] = {
		R"(.visible .func bpf_main(
	.param .b64 bpf_main_param_0,
	.param .b64 bpf_main_param_1
))",
		R"(.visible .func bpf_main())"
	};
	std::string filtered;
	filtered.reserve(input.size());
	for_each_line(input, [&](std::string_view line) {
		bool skip = false;
		for (const auto &prefix : FILTERED_OUT_PREFIXES) {
			if (line.starts_with(prefix)) {
				skip = true;
				break;
			}
		}
		if (!skip)
			filtered.append(line).push_back('\n');
	});
	auto result = std::move(filtered);
	for (const auto &sec : FILTERED_OUT_SECTION) {
		if (auto pos = result.find(sec); pos != result.npos) {
			result = result.replace(pos, sec.size(), "");
		}
	}
	for (const auto &regex : FILTERED_OUT_REGEXS) {
		result = std::regex_replace(result, regex, "");
	}

	return result;
}
bool ebpf_reads_register_before_write(const std::vector<uint64_t> &words,
				      int reg)
{
	// Depth-first walk over the program's control flow; a path stops when
	// it writes reg or exits. Instruction fields follow the eBPF ISA:
	// opcode in bits 0-7, dst in bits 8-11, src in bits 12-15, offset in
	// bits 16-31, imm in bits 32-63.
	const size_t n = words.size();
	std::vector<bool> seen(n, false);
	std::vector<size_t> todo{ 0 };
	while (!todo.empty()) {
		size_t pc = todo.back();
		todo.pop_back();
		while (pc < n && !seen[pc]) {
			seen[pc] = true;
			const uint64_t w = words[pc];
			const uint8_t op = w & 0xff;
			const int dst = (w >> 8) & 0xf;
			const int src = (w >> 12) & 0xf;
			const int16_t off = (int16_t)((w >> 16) & 0xffff);
			const int32_t imm = (int32_t)(w >> 32);
			const uint8_t cls = op & 0x07;
			const bool x = op & 0x08;
			bool reads = false, writes = false, stop = false;
			size_t next = pc + 1;
			switch (cls) {
			case 0x04: // ALU
			case 0x07: // ALU64
				if ((op & 0xf0) == 0xb0) { // mov
					reads = x && src == reg;
				} else {
					reads = dst == reg || (x && src == reg);
				}
				writes = dst == reg;
				break;
			case 0x00: // LD: lddw writes dst; legacy abs/ind read
				   // r6
				if (op == 0x18) {
					writes = dst == reg;
					next = pc + 2;
				} else {
					reads = reg == 6 || src == reg;
					writes = reg == 0;
				}
				break;
			case 0x01: // LDX
				reads = src == reg;
				writes = dst == reg;
				break;
			case 0x02: // ST
				reads = dst == reg;
				break;
			case 0x03: // STX, atomics included
				// cmpxchg (0xdb, 32-bit 0xc3) also reads r0
				reads = dst == reg || src == reg ||
					(reg == 0 &&
					 (op == 0xdb || op == 0xc3));
				break;
			case 0x05: // JMP
			case 0x06: // JMP32
				switch (op & 0xf0) {
				case 0x00: // ja; gotol (JMP32 ja) jumps by imm
					next = pc + 1 +
					       (cls == 0x06 ? imm : off);
					break;
				case 0x80: // call: reads r1-r5, clobbers r0-r5
					reads = reg >= 1 && reg <= 5;
					writes = reg <= 5;
					break;
				case 0x90: // exit
					reads = reg == 0;
					stop = true;
					break;
				default: // conditional jump: both successors
					reads = dst == reg || (x && src == reg);
					todo.push_back(pc + 1 + off);
					break;
				}
				break;
			}
			if (reads)
				return true;
			if (writes || stop)
				break;
			pc = next;
		}
	}
	return false;
}
std::pair<size_t, size_t> find_kernel_body(const std::string &ptx,
					   const std::string &kernel)
{
	// Most PTX blobs in a fatbin do not contain the target kernel. A plain
	// substring search rules them out without the regex scan below.
	if (ptx.find(kernel) == std::string::npos)
		return { std::string::npos, std::string::npos };
	static std::regex kernel_entry(
		R"((\.visible\s+)?\.entry\s+(\w+)\s*\(([^)]*)\))");
	std::smatch m;
	std::string::const_iterator search_start(ptx.cbegin());
	while (std::regex_search(search_start, ptx.cend(), m, kernel_entry)) {
		if (m[2] == kernel) {
			size_t begin = (size_t)(m[0].first - ptx.cbegin());
			size_t end = begin;
			std::vector<char> st;
			do {
				while (end < ptx.size() && ptx[end] != '{' &&
				       ptx[end] != '}')
					end++;
				if (end >= ptx.size())
					break;
				if (ptx[end] == '{')
					st.push_back('{');
				else
					st.pop_back();
				end++;
			} while (!st.empty());
			return { begin, end };
		}
		search_start = m.suffix().first;
	}
	return { std::string::npos, std::string::npos };
}

void log_transform_stats(const char *pass_name, int matched, size_t bytes_in,
			 size_t bytes_out)
{
	SPDLOG_INFO("[ptxpass] {}: matched={}, in={}, out={}", pass_name,
		    matched, bytes_in, bytes_out);
}
} // namespace ptxpass
