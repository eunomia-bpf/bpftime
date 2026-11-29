#include <linux/bpf.h>
#include <elf.h>
#include <stdint.h>
#include <sys/syscall.h>

static long call(long nr, long a, long b, long c)
{
	long result;
	__asm__ volatile("syscall"
			 : "=a"(result)
			 : "a"(nr), "D"(a), "S"(b), "d"(c)
			 : "rcx", "r11", "memory");
	return result;
}

__attribute__((noreturn)) void run(uintptr_t *stack)
{
	unsigned int mxcsr;
	__asm__ volatile("stmxcsr %0" : "=m"(mxcsr));
	if (mxcsr != 0x1f80)
		call(SYS_exit_group, 2, 0, 0);
	uintptr_t *environment = stack + stack[0] + 2;
	while (*environment)
		++environment;
	Elf64_auxv_t *aux = (Elf64_auxv_t *)(environment + 1);
	int random = 0;
	for (unsigned i = 0; i < 64 && aux[i].a_type != AT_NULL; ++i)
		if (aux[i].a_type == AT_RANDOM)
			random = aux[i].a_un.a_val != 0;
	if (!random)
		call(SYS_exit_group, 3, 0, 0);
	const char *mode = stack[0] > 1 ? (const char *)stack[2] : "map";
	if (*mode == 'm') {
		union bpf_attr attr;
		for (unsigned i = 0; i < sizeof(attr); ++i)
			((volatile char *)&attr)[i] = 0;
		attr.map_type = BPF_MAP_TYPE_ARRAY;
		attr.key_size = 4;
		attr.value_size = 8;
		attr.max_entries = 1;
		long fd = call(SYS_bpf, BPF_MAP_CREATE, (long)&attr,
			       sizeof(attr));
		if (fd < 0 || call(SYS_close, fd, 0, 0))
			call(SYS_exit_group, 1, 0, 0);
	}
	call(SYS_write, 1, (long)"STATIC_CLIENT_PASS\n", 19);
	if (*mode == 'w')
		for (;;)
			call(SYS_pause, 0, 0, 0);
	if (*mode == 't')
		call(SYS_kill, call(SYS_getpid, 0, 0, 0), 15, 0);
	call(SYS_exit_group, 37, 0, 0);
	__builtin_unreachable();
}

__asm__(".global _start\n_start:\nmov %rsp,%rdi\nand $-16,%rsp\ncall run\n");
