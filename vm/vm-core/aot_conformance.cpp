// SPDX-License-Identifier: MIT
#include <ebpf-vm.h>
#include <iostream>
#include <sstream>
#include <vector>

using publish_fn = int (*)(int, const uint8_t *, size_t, const char *, int,
			   const uint8_t *, size_t);
extern "C" int bpftime_compile_prog(int, const uint8_t *, size_t, const char *,
				    int, publish_fn);

static std::vector<uint8_t> read_bytes(std::istream &input)
{
	std::vector<uint8_t> bytes;
	unsigned value;
	while (input >> std::hex >> value)
		bytes.push_back(value);
	return bytes;
}

static uint64_t noop(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	return 0;
}

static std::vector<uint8_t> memory;

static int execute(int, const uint8_t *, size_t, const char *, int,
		   const uint8_t *object, size_t size)
{
	auto *vm = ebpf_create("ubpf");
	if (!vm)
		return 1;
	ebpf_jit_fn entry = nullptr;
	if (size && ebpf_register(vm, 5, "ktime_get_ns", (void *)noop) == 0)
		entry = ebpf_load_aot_object(vm, object, size);
	if (entry)
		std::cout << std::hex << entry(memory.data(), memory.size()) << '\n';
	ebpf_destroy(vm);
	return entry ? 0 : 1;
}

int main(int argc, char **argv)
{
	std::istringstream input(argc > 1 ? argv[1] : "");
	memory = read_bytes(input);
	auto code = read_bytes(std::cin);
	if (code.empty() || code.size() % sizeof(ebpf_inst))
		return 1;
	return bpftime_compile_prog(0, code.data(), code.size() / sizeof(ebpf_inst),
				    "conformance", 0, execute);
}
