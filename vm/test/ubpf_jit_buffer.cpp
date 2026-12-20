#include <ebpf-vm.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Keep checks active in Release builds as well.
static void check(bool condition, const char *message)
{
	if (!condition) {
		std::fprintf(stderr, "%s\n", message);
		std::exit(EXIT_FAILURE);
	}
}

// A straight-line program whose native image overflows uBPF's default
// 64 KiB JIT scratch buffer. Each MOV64_IMM expands to several native
// instructions; 16000 of them empirically need a 128 KiB image (the x86-64
// overflow threshold lies between 9000 and 10000 MOV64_IMM instructions).
static std::vector<ebpf_inst> make_large_program(size_t mov_count)
{
	std::vector<ebpf_inst> insns;
	insns.reserve(mov_count + 1);
	for (size_t i = 0; i < mov_count; ++i) {
		insns.push_back(
			{ EBPF_OP_MOV64_IMM, 0, 0, 0, static_cast<int>(i) });
	}
	insns.push_back({ EBPF_OP_EXIT, 0, 0, 0, 0 });
	return insns;
}

int main()
{
#if defined(__x86_64__) || defined(__aarch64__)
	// Small programs keep using the default buffer: no behavior change.
	{
		auto *vm = ebpf_create("ubpf");
		const ebpf_inst small[] = {
			{ EBPF_OP_MOV64_IMM, 0, 0, 0, 7 },
			{ EBPF_OP_EXIT, 0, 0, 0, 0 },
		};
		check(ebpf_load(vm, small, sizeof(small), nullptr) == 0,
		      "small program failed to load");
		auto jit = ebpf_compile(vm, nullptr);
		check(jit != nullptr, "small program failed to JIT compile");
		check(jit(nullptr, 0) == 7,
		      "small program returned an unexpected JIT result");
		ebpf_destroy(vm);
	}

	// Large programs: without buffer growth uBPF reports
	// "Target buffer too small"; the compat layer must grow and succeed.
	{
		auto *vm = ebpf_create("ubpf");
		auto insns = make_large_program(16000);
		check(ebpf_load(vm, insns.data(),
				insns.size() * sizeof(ebpf_inst), nullptr) == 0,
		      "large program failed to load");
		char *error = nullptr;
		auto jit = ebpf_compile(vm, &error);
		check(jit != nullptr,
		      error ? error :
			      "large program JIT should grow past 64 KiB");
		check(jit(nullptr, 0) == insns.size() - 2,
		      "large program returned an unexpected JIT result");
		ebpf_destroy(vm);
	}
#else
	std::printf("uBPF JIT is only supported on x86_64/aarch64; skipped\n");
#endif
	return 0;
}
