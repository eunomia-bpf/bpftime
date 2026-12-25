/* SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause) */
#ifndef BPFTIME_EXAMPLE_H
#define BPFTIME_EXAMPLE_H

#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef BPFTIME_EXAMPLE_GPU_RINGBUF
#include <dlfcn.h>
#endif

static volatile sig_atomic_t bpftime_example_exiting = 0;
static bool bpftime_example_verbose = true;

static inline int bpftime_example_libbpf_print_fn(enum libbpf_print_level level,
						  const char *format,
						  va_list args)
{
	if (level == LIBBPF_DEBUG && !bpftime_example_verbose)
		return 0;
	return vfprintf(stderr, format, args);
}

static inline void bpftime_example_sig_handler(int sig)
{
	(void)sig;
	bpftime_example_exiting = 1;
}

static inline void bpftime_example_setup_signals(bool install_sigterm)
{
	signal(SIGINT, bpftime_example_sig_handler);
	if (install_sigterm)
		signal(SIGTERM, bpftime_example_sig_handler);
}

static inline int bpftime_example_setup_signals_checked(bool install_sigterm)
{
	if (signal(SIGINT, bpftime_example_sig_handler) == SIG_ERR) {
		int err = errno;
		fprintf(stderr, "can't set signal handler: %s\n", strerror(err));
		return err;
	}
	if (install_sigterm &&
	    signal(SIGTERM, bpftime_example_sig_handler) == SIG_ERR) {
		int err = errno;
		fprintf(stderr, "can't set signal handler: %s\n", strerror(err));
		return err;
	}
	return 0;
}

static inline void bpftime_example_setup(bool verbose, bool install_sigterm)
{
	bpftime_example_verbose = verbose;
	libbpf_set_print(bpftime_example_libbpf_print_fn);
	bpftime_example_setup_signals(install_sigterm);
}

static inline void bpftime_example_wait_exit(unsigned int sleep_secs)
{
	while (!bpftime_example_exiting) {
		if (sleep_secs)
			sleep(sleep_secs);
	}
}

static inline void bpftime_example_format_timestamp(char *buf, size_t len)
{
	time_t t = time(NULL);
	struct tm *tm = localtime(&t);
	strftime(buf, len, "%H:%M:%S", tm);
}

#ifdef BPFTIME_EXAMPLE_GPU_RINGBUF
typedef int (*bpftime_example_gpu_ringbuf_poll_fn)(
	int, void *, void (*)(const void *, uint64_t, void *));

static inline bpftime_example_gpu_ringbuf_poll_fn
bpftime_example_resolve_gpu_ringbuf_poll(void)
{
	return (bpftime_example_gpu_ringbuf_poll_fn)dlsym(
		RTLD_DEFAULT, "bpftime_syscall_server__poll_gpu_ringbuf_map");
}
#endif

#define BPFTIME_EXAMPLE_OPEN_LOAD(prefix, skel, err, cleanup_label)            \
	do {                                                                   \
		(skel) = prefix##__open();                                     \
		if (!(skel)) {                                                 \
			fprintf(stderr,                                        \
				"Failed to open and load BPF skeleton\n");     \
			return 1;                                              \
		}                                                              \
		(err) = prefix##__load(skel);                                  \
		if (err) {                                                     \
			fprintf(stderr,                                        \
				"Failed to load and verify BPF skeleton\n");   \
			goto cleanup_label;                                    \
		}                                                              \
	} while (0)

#define BPFTIME_EXAMPLE_ATTACH(prefix, skel, err, cleanup_label)               \
	do {                                                                   \
		(err) = prefix##__attach(skel);                                \
		if (err) {                                                     \
			fprintf(stderr,                                        \
				"Failed to attach BPF skeleton\n");            \
			goto cleanup_label;                                    \
		}                                                              \
	} while (0)

#define BPFTIME_EXAMPLE_OPEN_LOAD_ATTACH(prefix, skel, err, cleanup_label)     \
	do {                                                                   \
		BPFTIME_EXAMPLE_OPEN_LOAD(prefix, skel, err, cleanup_label);   \
		BPFTIME_EXAMPLE_ATTACH(prefix, skel, err, cleanup_label);      \
	} while (0)

#define BPFTIME_EXAMPLE_RUN_SKEL(prefix)                                       \
	int main(int argc, char **argv)                                        \
	{                                                                      \
		struct prefix *skel;                                           \
		int err;                                                       \
		(void)argc;                                                    \
		(void)argv;                                                    \
		bpftime_example_setup(true, true);                             \
		BPFTIME_EXAMPLE_OPEN_LOAD_ATTACH(prefix, skel, err, cleanup);  \
		bpftime_example_wait_exit(1);                                  \
	cleanup:                                                               \
		prefix##__destroy(skel);                                       \
		return err < 0 ? -err : 0;                                     \
	}

#endif /* BPFTIME_EXAMPLE_H */
