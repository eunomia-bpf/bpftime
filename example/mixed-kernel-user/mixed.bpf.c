// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* A kernel kprobe and a userspace uprobe count into one map.
 * Under bpftime_daemon the kprobe stays in the kernel, the uprobe runs in
 * bpftime inside the traced process, and both update the same kernel map. */
#define BPF_NO_GLOBAL_DATA
#include <vmlinux.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

/* Key: pid in the low 32 bits, probe kind in the high 32 bits. */
#define KIND_KERNEL_UNLINK 0ULL
#define KIND_USER_MALLOC 1ULL

struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 1024);
	__type(key, u64);
	__type(value, u64);
} counts SEC(".maps");

static void count(u64 kind)
{
	u64 key = (kind << 32) | (bpf_get_current_pid_tgid() >> 32);
	u64 one = 1, *value = bpf_map_lookup_elem(&counts, &key);

	if (value)
		__sync_fetch_and_add(value, 1);
	else
		bpf_map_update_elem(&counts, &key, &one, BPF_NOEXIST);
}

SEC("kprobe/do_unlinkat")
int BPF_KPROBE(count_unlink)
{
	count(KIND_KERNEL_UNLINK);
	return 0;
}

SEC("uprobe/libc.so.6:malloc")
int BPF_UPROBE(count_malloc)
{
	count(KIND_USER_MALLOC);
	return 0;
}

char LICENSE[] SEC("license") = "GPL";
