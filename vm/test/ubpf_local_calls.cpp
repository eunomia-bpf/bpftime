#include <compat_ubpf.hpp>
#include <ebpf_inst.h>
#include <cstdio>
#include <cstdlib>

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
	using bpftime::vm::ubpf::bpftime_ubpf_vm;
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
		bpftime_ubpf_vm vm;
		if (register_helper)
			check(vm.register_external_function(3, "helper", (void *)helper) == 0,
			      "helper registration failed");
		check(vm.load_code(local, sizeof(local)) == 0,
		      "local calls must retain their relative offsets");
		uint64_t result = 0;
		check(vm.exec(nullptr, 0, result) == 0 && result == 42,
		      "local calls returned an unexpected interpreter result");
#if defined(__x86_64__) || defined(__aarch64__)
		auto jit = vm.compile();
		check(jit.has_value() && (*jit)(nullptr, 0) == 42,
		      "local calls returned an unexpected JIT result");
#endif
	}
	for (int src : { 0, 1, 2 }) {
		bpftime_ubpf_vm vm;
		const ebpf_inst invalid[] = {
			{ EBPF_OP_CALL, 0, static_cast<uint8_t>(src), 0, 99 },
			{ EBPF_OP_EXIT, 0, 0, 0, 0 },
		};
		check(vm.load_code(invalid, sizeof(invalid)) < 0,
		      "unregistered helpers, invalid local targets and BTF calls must fail");
	}
}
