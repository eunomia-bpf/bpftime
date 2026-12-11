// The injection thread returns normally. Main-thread activation faults, so the
// launcher must restore the original startup state and let the host run.
void bpftime_syscall_server_main(const char *data, int *resident)
{
	if (resident)
		*resident = 1;
	else {
		unsigned int mxcsr = 0x3f80;
		__asm__ volatile("ldmxcsr %0" : : "m"(mxcsr));
		__builtin_trap();
	}
}
