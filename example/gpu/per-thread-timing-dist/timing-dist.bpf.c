#include <vmlinux.h>
#include <bpf/bpf_helpers.h>

struct summary_t { u64 min, max, sum, count; };

struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 4096);
	__type(key, u32);
	__type(value, u64);
} start_ts SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 64);
	__type(key, u32);
	__type(value, u64);
} timing_dist SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, struct summary_t);
} summary_map SEC(".maps");

static u64 (*const bpf_get_globaltimer)(void) = (void *)502;
static u64 (*const bpf_get_block_idx)(u64 *x, u64 *y, u64 *z) = (void *)503;
static u64 (*const bpf_get_block_dim)(u64 *x, u64 *y, u64 *z) = (void *)504;
static u64 (*const bpf_get_thread_idx)(u64 *x, u64 *y, u64 *z) = (void *)505;

static __always_inline u32 log2_u64(u64 v)
{
	u32 r = 0;
	if (v >> 32) { v >>= 32; r |= 32; }
	if (v >> 16) { v >>= 16; r |= 16; }
	if (v >> 8)  { v >>= 8;  r |= 8; }
	if (v >> 4)  { v >>= 4;  r |= 4; }
	if (v >> 2)  { v >>= 2;  r |= 2; }
	return r | (u32)(v >> 1);
}

static __always_inline u32 global_tid(void)
{
	u64 bx, bd, tx, y, z;
	bpf_get_block_idx(&bx, &y, &z);
	bpf_get_block_dim(&bd, &y, &z);
	bpf_get_thread_idx(&tx, &y, &z);
	return (u32)(bx * bd + tx);
}

static __always_inline void update_extremum(u64 *dst, u64 val, int want_min)
{
	u64 cur = *dst;
	for (int i = 0; i < 256 && (want_min ? val < cur : val > cur); i++) {
		u64 prev = __sync_val_compare_and_swap(dst, cur, val);
		if (prev == cur)
			break;
		cur = prev;
	}
}

SEC("kprobe/timed_work_kernel")
int cuda__work_enter(void)
{
	u32 tid = global_tid();
	u64 ts = bpf_get_globaltimer();
	bpf_map_update_elem(&start_ts, &tid, &ts, BPF_ANY);
	return 0;
}

SEC("kretprobe/timed_work_kernel")
int cuda__work_exit(void)
{
	u32 tid = global_tid(), key = 0;
	u64 *tsp = bpf_map_lookup_elem(&start_ts, &tid);
	if (!tsp)
		return 0;
	u64 delta = bpf_get_globaltimer() - *tsp;
	bpf_map_delete_elem(&start_ts, &tid);

	u32 slot = log2_u64(delta);
	u64 *cnt = bpf_map_lookup_elem(&timing_dist, &slot);
	if (cnt)
		__atomic_add_fetch(cnt, 1, __ATOMIC_RELAXED);

	struct summary_t *s = bpf_map_lookup_elem(&summary_map, &key);
	if (s) {
		__atomic_add_fetch(&s->sum, delta, __ATOMIC_RELAXED);
		__atomic_add_fetch(&s->count, 1, __ATOMIC_RELAXED);
		update_extremum(&s->min, delta, 1);
		update_extremum(&s->max, delta, 0);
	}
	return 0;
}

char LICENSE[] SEC("license") = "GPL";
