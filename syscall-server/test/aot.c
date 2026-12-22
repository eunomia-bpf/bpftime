// SPDX-License-Identifier: MIT
#include "bpftime_test.h"
#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void permissions(uintptr_t addr, const char *expected)
{
	FILE *maps = fopen("/proc/self/maps", "r");
	assert(maps);
	char line[512], mode[5];
	unsigned long lo, hi;
	while (fgets(line, sizeof(line), maps)) {
		if (sscanf(line, "%lx-%lx %4s", &lo, &hi, mode) == 3 &&
		    lo <= addr && addr < hi) {
			assert(expected && !strcmp(mode, expected));
			fclose(maps);
			return;
		}
	}
	fclose(maps);
	assert(!expected);
}

static void device_program(void)
{
	// The block index helper has no host implementation.
	uint64_t code[] = { (503ULL << 32) | 0x85, 0x95 };
	ProgState p = { .name = "cuda__probe", .data = code, .count = 2,
			.cuda = true };
	bpftime_rs_prog_init(&p, bpftime_config()->vm_name);
	assert(bpftime_load_program(&p) == 0);
	assert(p.loaded && !p.native && !p.aot && code[0] >> 32 == 503);
	assert(bpftime_rs_load(&p, true, NULL) == -ENOTSUP);
	uint64_t result;
	assert(bpftime_rs_exec(&p, NULL, 0, &result, false, NULL) == -EINVAL);
	bpftime_rs_prog_unload(&p, true);

	// A name alone must not bypass host helper resolution.
	ProgState host = { .name = "cuda__probe", .data = code, .count = 2 };
	bpftime_rs_prog_init(&host, bpftime_config()->vm_name);
	assert(bpftime_load_program(&host) == -EINVAL);
	bpftime_rs_prog_unload(&host, true);
}

int main(int argc, char **argv)
{
	assert(argc == 2);
	bpftime_initialize_global_shm(SHM_OPEN_ONLY);
	assert(bpftime_global_shm_is_initialized());
	device_program();
	int fd = atoi(argv[1]);
	Handler *h = (Handler *)bpftime_handler(fd, 3);
	size_t size;
	unsigned char *base = bpftime_state_mapping(&size);
	assert(h && base && h->value < size && h->aot_len <= size - h->value);
	unsigned char *elf = base + h->value;
	assert(h->aot_len > 64 && !memcmp(elf, "\177ELF", 4));
	permissions((uintptr_t)elf, "rw-s");

	uint64_t code[2], result;
	assert(h->len == sizeof(code) && h->offset < size && h->len <= size - h->offset);
	memcpy(code, base + h->offset, sizeof(code));
	ProgState p = { .name = "test", .data = code, .count = 2 };
	bpftime_rs_prog_init(&p, bpftime_config()->vm_name);
	p.fd = fd;
	assert(bpftime_load_program(&p) == 0 && p.aot && p.native);
	// The PID helper is not approved for signal callbacks.
	assert(bpftime_rs_load(&p, true, NULL) < 0 && !p.signal_ready);
	uintptr_t entry = (uintptr_t)p.native;
	permissions(entry, "r-xp");
	uint64_t len = h->aot_len;
	elf[0] = 0;
	assert(bpftime_rs_exec(&p, NULL, 0, &result, false, NULL) == 0);
	assert(result >> 32 == (uint32_t)getpid());
	assert(bpftime_load_program(&p) < 0 && !p.native);
	permissions(entry, NULL);
	elf[0] = 0x7f;
	h->aot_len = UINT64_MAX;
	assert(bpftime_load_program(&p) < 0 && !p.native);
	h->aot_len = len - 1;
	assert(bpftime_load_program(&p) < 0 && !p.native);
	h->aot_len = len;
	bpftime_rs_prog_unload(&p, true);
	bpftime_destroy_global_shm();
	return 0;
}
