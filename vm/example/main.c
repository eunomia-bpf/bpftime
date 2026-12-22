#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include "bpf_progs.h"
#include "ebpf-vm.h"

int main(void)
{
	uint32_t input[] = { 19, 23 };
	uint64_t res = 0;
	char *errmsg = NULL;
	int status = EXIT_FAILURE;
	struct ebpf_vm *vm = ebpf_create("ubpf");
	if (!vm) {
		fprintf(stderr, "Failed to create VM\n");
		return EXIT_FAILURE;
	}

	ebpf_toggle_bounds_check(vm, true);
	if (ebpf_load(vm, bpf_add_mem_64_bit, sizeof(bpf_add_mem_64_bit),
		      &errmsg) != 0) {
		fprintf(stderr, "Failed to load: %s\n", errmsg ? errmsg : "unknown error");
		free(errmsg);
	} else if (ebpf_exec(vm, input, sizeof(input), &res) != 0) {
		fprintf(stderr, "Failed to execute program\n");
	} else {
		printf("res = %" PRIu64 "\n", res);
		if (res == 42)
			status = EXIT_SUCCESS;
	}
	ebpf_destroy(vm);
	return status;
}
