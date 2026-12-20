#include <compat_ubpf.hpp>
#include <ebpf_inst.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <cstring>
#include <elf.h>

static void check(bool condition, const char *message)
{
	if (!condition) {
		std::fprintf(stderr, "%s\n", message);
		std::exit(EXIT_FAILURE);
	}
}

#if defined(__linux__) && defined(__x86_64__)
// The consumer opens the actual file backing the executing PC, then reads
// its ELF sections; a symbol sidecar cannot satisfy this boundary.
static void check_elf_backing(uintptr_t pc)
{
    std::ifstream maps("/proc/self/maps");
    std::string line, path;
    uint64_t first = 0, last = 0, offset = 0;
    while (std::getline(maps, line)) {
        unsigned long long a, b, off;
        char permissions[5] = {};
        int position = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx %4s %llx %*s %*s %n",
                        &a, &b, permissions, &off, &position) == 4 &&
            a <= pc && pc < b) {
            first=a; last=b; offset=off;
            path=line.substr(position);
            check(std::strcmp(permissions,"r-xp")==0,"JIT mapping must be RX");
            break;
        }
    }
    check(first && last>first && !path.empty(),"JIT must have a file-backed image");
    std::ifstream image(path, std::ios::binary);
    Elf64_Ehdr header{};
    image.read(reinterpret_cast<char *>(&header), sizeof(header));
    check(image.good() && std::memcmp(header.e_ident,ELFMAG,SELFMAG)==0,
          "mapped JIT file must be ELF");
    Elf64_Phdr load{}; image.seekg(header.e_phoff);
    image.read(reinterpret_cast<char *>(&load),sizeof(load));
    check(load.p_type==PT_LOAD && load.p_offset==offset && load.p_flags==(PF_R|PF_X),
          "executed mapping must match ELF load offsets");
    Elf64_Shdr frame{};
    image.seekg(header.e_shoff+2*sizeof(Elf64_Shdr));
    image.read(reinterpret_cast<char *>(&frame),sizeof(frame));
    check(image.good() && frame.sh_type==SHT_PROGBITS && frame.sh_size>=32,
          "mapped ELF must carry unwind records");
    uint32_t cie_size=0;image.seekg(frame.sh_offset);
    image.read(reinterpret_cast<char *>(&cie_size),4);
    check(cie_size+16<frame.sh_size,"unwind CIE must fit the section");
    int32_t relative=0;uint32_t range=0;
    image.seekg(frame.sh_offset+cie_size+12);
    image.read(reinterpret_cast<char *>(&relative),4);
    image.read(reinterpret_cast<char *>(&range),4);
    check(int64_t(frame.sh_addr+cie_size+12)+relative==int64_t(load.p_vaddr) &&
          range==load.p_filesz,"FDE must cover the actual executed image");
}

#endif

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
#if defined(__linux__) && defined(__x86_64__)
        check_elf_backing(reinterpret_cast<uintptr_t>(*jit));
#endif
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
