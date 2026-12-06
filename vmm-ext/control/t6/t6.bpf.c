// T6: can a bpftime uprobe rewrite a function argument?
// Target: void virtio_blk_rw_complete(void *opaque, int ret)  -- ret is arg2 (rsi)
#define BPF_NO_GLOBAL_DATA
#include <vmlinux.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

#define EIO 5

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, u64);
} hits SEC(".maps");

static __always_inline void count_hit(void)
{
	u32 k = 0;
	u64 *v = bpf_map_lookup_elem(&hits, &k);
	if (v)
		__sync_fetch_and_add(v, 1);
}

// Attached as a plain uprobe (Frida listener path).
SEC("uprobe")
int set_ret_uprobe(struct pt_regs *ctx)
{
	count_hit();
	ctx->si = (u64)(s64)-EIO;
	return 0;
}

// Attached as a bpftime uprobe_override (Frida replace path), without
// calling bpf_override_return, so the original function still runs.
SEC("uprobe")
int set_ret_override(struct pt_regs *ctx)
{
	count_hit();
	ctx->si = (u64)(s64)-EIO;
	return 0;
}

char LICENSE[] SEC("license") = "GPL";
