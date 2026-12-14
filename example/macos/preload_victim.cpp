// SPDX-License-Identifier: MIT
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

extern "C" uint64_t bpftime_macos_demo_compute(uint64_t a, uint64_t b);

int main(int argc, char **argv)
{
	uint32_t calls = argc > 1 ? static_cast<uint32_t>(std::stoul(argv[1]))
				  : 50u;
	uint64_t acc = 0;
	for (uint32_t i = 0; i < calls; ++i)
		acc += bpftime_macos_demo_compute(i, 1);
	printf("preload_victim pid=%d calls=%u acc=%llu\n", getpid(), calls,
	       static_cast<unsigned long long>(acc));
	return 0;
}
