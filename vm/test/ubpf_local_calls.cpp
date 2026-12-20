#include <compat_ubpf.hpp>
#include <ebpf_inst.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <cstring>
#include <elf.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <thread>
#include <vector>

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
    std::printf("image path=%s pc=%zx bytes=%zu\n",path.c_str(),pc-first+offset,static_cast<size_t>(load.p_filesz));
}

#endif

#if defined(__linux__) && defined(__x86_64__)
struct caller_snapshot { uintptr_t fp, pc, jit_fp, jit_pc, saved_fp, saved_pc; };
__attribute__((noinline)) static uint64_t capture(uint64_t context, uint64_t, uint64_t, uint64_t, uint64_t)
{
    auto &s = *reinterpret_cast<caller_snapshot *>(context);
    s.jit_fp = *reinterpret_cast<uintptr_t *>(__builtin_frame_address(0));
    s.jit_pc = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
    // The producer's root CFA is rbp+64 throughout nested BPF/helper calls.
    s.saved_pc = *reinterpret_cast<uintptr_t *>(s.jit_fp+56);
    s.saved_fp = *reinterpret_cast<uintptr_t *>(s.jit_fp+48);
    return 99;
}
__attribute__((noinline)) static uint64_t native_caller(
    bpftime::vm::compat::precompiled_ebpf_function fn, caller_snapshot &s)
{
    s.fp = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
    auto result = fn(&s, sizeof(s));
    asm volatile("" : "+r"(result) :: "memory");
    return result;
}
#endif

static uint64_t helper(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	return 99;
}

int main(int argc, char **argv)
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
#if defined(__linux__) && defined(__x86_64__)
    if(argc==3 && std::strcmp(argv[1],"--benchmark")==0) {
        char bench_directory[]="/tmp/bpftime-elf-bench-XXXXXX";
        check(mkdtemp(bench_directory)!=nullptr,"benchmark directory creation failed");
        check(setenv("BPFTIME_JIT_ELF_DIR",bench_directory,1)==0,"benchmark session selection failed");
    }
#endif
    if(argc==3 && (std::strcmp(argv[1],"--benchmark")==0 || std::strcmp(argv[1],"--benchmark-default")==0)) {
        unsigned threads=std::strtoul(argv[2],nullptr,10);
        check(threads==1 || threads==4,"benchmark uses one or four threads");
        using clock=std::chrono::steady_clock;
        auto start=clock::now();
        std::vector<std::thread> workers;
        for(unsigned t=0;t<threads;t++) workers.emplace_back([&] {
            for(unsigned i=0;i<8;i++) {
                bpftime_ubpf_vm vm;
                check(vm.load_code(local,sizeof(local))==0,"benchmark load failed");
                auto fn=vm.compile();check(fn && (*fn)(nullptr,0)==42,"benchmark compile failed");
            }
        });
        for(auto &worker:workers) worker.join();
        auto cold=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
        workers.clear();start=clock::now();
        for(unsigned t=0;t<threads;t++) workers.emplace_back([&] {
            bpftime_ubpf_vm vm;check(vm.load_code(local,sizeof(local))==0,"warm load failed");
            auto fn=vm.compile();check(fn.has_value(),"warm compile failed");
            for(unsigned i=0;i<1000000;i++) check((*fn)(nullptr,0)==42,"warm result failed");
        });
        for(auto &worker:workers) worker.join();
        auto warm=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
        std::printf("threads=%u cold_ns=%lld cold_ops=%u warm_ns=%lld warm_ops=%u\n",
                    threads,(long long)cold,8*threads,(long long)warm,1000000*threads);
        return 0;
    }
#if defined(__linux__) && defined(__x86_64__)
    char directory[]="/tmp/bpftime-elf-test-XXXXXX";
    check(mkdtemp(directory)!=nullptr,"session directory creation failed");
    check(setenv("BPFTIME_JIT_ELF_DIR",directory,1)==0,"session selection failed");
#endif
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
        check(vm.compile()==jit && (*jit)(nullptr,0)==42,"cached compilation must preserve the executable pointer");
#endif
#endif
	}
#if defined(__linux__) && defined(__x86_64__)
    {
        std::fflush(stdout);
        auto child=fork();check(child>=0,"failure-path fork failed");
        if(child==0) {
            rlimit limit{0,0};check(setrlimit(RLIMIT_FSIZE,&limit)==0,"file limit setup failed");
            bpftime_ubpf_vm vm;check(vm.load_code(local,sizeof(local))==0,"failure-path load failed");
            auto fn=vm.compile();
            _exit(fn && (*fn)(nullptr,0)==42 ? 0 : 1);
        }
        int status=0;check(waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==0,
                            "ELF publication failure must retain ordinary JIT execution");
    }
    {
        bpftime_ubpf_vm vm;
        const ebpf_inst nested[] = {
            { EBPF_OP_CALL, 0, 1, 0, 1 },
            { EBPF_OP_EXIT, 0, 0, 0, 0 },
            { EBPF_OP_CALL, 0, 0, 0, 3 },
            { EBPF_OP_EXIT, 0, 0, 0, 0 },
        };
        check(vm.register_external_function(3, "capture", (void *)capture)==0,
              "capture helper registration failed");
        check(vm.load_code(nested,sizeof(nested))==0,"nested helper load failed");
        auto jit=vm.compile(); check(jit.has_value(),"nested helper compilation failed");
        caller_snapshot s{};
        check(native_caller(*jit,s)==99,"nested helper returned an unexpected value");
        check_elf_backing(s.jit_pc);
        auto caller=reinterpret_cast<uintptr_t>(native_caller);
        check(s.saved_fp==s.fp && s.saved_pc>=caller && s.saved_pc<caller+256,
              "producer CFA must recover the real native caller across local/helper calls");
        std::printf("caller-chain jit_pc=%zx jit_fp=%zx caller_pc=%zx caller_fp=%zx\n",
                    s.jit_pc,s.jit_fp,s.saved_pc,s.saved_fp);
    }
#endif
#if defined(__linux__) && defined(__x86_64__)
    for(unsigned i=0;i<65;i++) {
        bpftime_ubpf_vm vm;check(vm.load_code(local,sizeof(local))==0,"capacity load failed");
        auto fn=vm.compile();check(fn && (*fn)(nullptr,0)==42,"full session must retain JIT execution");
    }
    for(unsigned i=0;i<64;i++) {
        char file[128];std::snprintf(file,sizeof(file),"%s/jit-%02u.elf",directory,i);
        std::ifstream image(file,std::ios::binary);char magic[4]{};image.read(magic,4);
        check(image.good() && std::memcmp(magic,ELFMAG,4)==0,"bounded session image must survive VM teardown");
    }
    char excess[128];std::snprintf(excess,sizeof(excess),"%s/jit-64.elf",directory);
    check(access(excess,F_OK)!=0,"session must retain at most 64 artifacts");
#endif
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
