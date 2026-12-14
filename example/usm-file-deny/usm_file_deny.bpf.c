/* SPDX-License-Identifier: MIT
 *
 * A file-open policy in the style of an LSM hook, run by bpftime in the
 * traced process: openat() of a path listed in denied_paths fails with
 * EPERM before the syscall runs.
 */
#define BPF_NO_GLOBAL_DATA
#include <vmlinux.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "usm_file_deny.h"

#define EPERM 1

struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 64);
	__type(key, struct path_key);
	__type(value, u8);
} denied_paths SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, u64);
} denied_count SEC(".maps");

SEC("tracepoint/syscalls/sys_enter_openat")
int usm_file_open(struct trace_event_raw_sys_enter *ctx)
{
	struct path_key key = {};
	u32 zero = 0;
	u64 *count;

	if (bpf_probe_read_user_str(key.path, sizeof(key.path),
				    (const char *)ctx->args[1]) < 0)
		return 0;
	if (!bpf_map_lookup_elem(&denied_paths, &key))
		return 0;
	count = bpf_map_lookup_elem(&denied_count, &zero);
	if (count)
		__sync_fetch_and_add(count, 1);
	bpf_override_return((struct pt_regs *)ctx, -EPERM);
	return 0;
}

char LICENSE[] SEC("license") = "GPL";
