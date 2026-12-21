#include <ebpf-vm.h>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check(bool condition, const char *message)
{
	if (!condition) {
		std::fprintf(stderr, "%s\n", message);
		std::exit(EXIT_FAILURE);
	}
}

static uint64_t helper(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	return 99;
}

int main()
{
	// Call forward to PC 4, then backward to PC 2. The forward offset
	// deliberately overlaps a registered helper ID in the second pass.
	const ebpf_inst local[] = {
		{ EBPF_OP_CALL, 0, 1, 0, 3 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
		{ EBPF_OP_MOV64_IMM, 0, 0, 0, 40 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
		{ EBPF_OP_CALL, 0, 1, 0, -3 },
		{ EBPF_OP_ADD64_IMM, 0, 0, 0, 2 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
	};
	for (bool register_helper : { false, true }) {
		auto *vm = ebpf_create("ubpf");
		check(vm, "VM creation failed");
		if (register_helper)
			check(ebpf_register(vm, 3, "helper", (void *)helper) ==
				      0,
			      "helper registration failed");
		check(ebpf_load(vm, local, sizeof(local), nullptr) == 0,
		      "local calls must retain their relative offsets");
		uint64_t result = 0;
		check(ebpf_exec(vm, nullptr, 0, &result) == 0 && result == 42,
		      "local calls returned an unexpected interpreter result");
#if defined(__x86_64__) || defined(__aarch64__)
		auto jit = ebpf_compile(vm, nullptr);
		check(jit && jit(nullptr, 0) == 42,
		      "local calls returned an unexpected JIT result");
#endif
		ebpf_destroy(vm);
	}
	auto *vm = ebpf_create("ubpf");
	check(vm, "VM creation failed");
	ebpf_inst call[] = {
		{ EBPF_OP_CALL, 0, 0, 0, 64 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
	};
	char *error = nullptr;
	check(ebpf_load(vm, call, sizeof(call), &error) < 0 && error,
	      "missing helper must return a diagnostic");
	char *second = nullptr;
	check(ebpf_load(vm, nullptr, 0, &second) < 0 && second,
	      "null bytecode must return a diagnostic");
	check(ebpf_register(vm, 64, "helper", (void *)helper) == 0 &&
		      ebpf_load(vm, call, sizeof(call), nullptr) == 0 &&
		      call[0].imm == 64,
	      "retry must patch only the private copy");
	ebpf_destroy(vm);
	check(std::strcmp(error, "call to nonexistent function 64 at PC 0") ==
			      0 &&
		      std::strcmp(second, "Null bytecode") == 0,
	      "diagnostics must survive retries and VM destruction");
	std::free(error);
	std::free(second);
	for (int src : { 1, 2 }) {
		auto *vm = ebpf_create("ubpf");
		check(vm, "VM creation failed");
		const ebpf_inst invalid[] = {
			{ EBPF_OP_CALL, 0, static_cast<uint8_t>(src), 0, 99 },
			{ EBPF_OP_EXIT, 0, 0, 0, 0 },
		};
		check(ebpf_load(vm, invalid, sizeof(invalid), nullptr) < 0,
		      "invalid local targets and BTF calls must fail");
		ebpf_destroy(vm);
	}
}
