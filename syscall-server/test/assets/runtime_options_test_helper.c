#include "preload_test.h"

int main(void)
{
	struct bpf_insn insns[1] = {};
	int fd = LOAD(SOCKET_FILTER, insns, .prog_name = "bypass_me");

	if (fd >= 0)
		close(fd);
	return fd < 0;
}
