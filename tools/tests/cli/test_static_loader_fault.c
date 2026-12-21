// Entry returns normally; main-thread activation corrupts MXCSR and traps.
void bpftime_syscall_server_main(const char *data __attribute__((unused)), int *resident)
{
	if (resident)
		*resident = 1;
	else {
		unsigned int mxcsr = 0x3f80;
		__asm__ volatile("ldmxcsr %0" : : "m"(mxcsr));
		__builtin_trap();
	}
}
