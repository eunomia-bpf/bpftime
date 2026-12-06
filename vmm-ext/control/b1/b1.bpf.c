// B1: virtio-blk fault injection for QEMU, driven entirely by BPF maps.
//
// Hook:  void virtio_blk_rw_complete(void *opaque, int ret)   (hw/block/virtio-blk.c)
//        opaque is a VirtIOBlockReq *. Attached as a bpftime uprobe_override
//        WITHOUT bpf_override_return, so the original completion still runs,
//        but with ret rewritten to -errno (needs t6-test/override-args.patch).
//
// No condition is hard-coded: rules live in `rules` (ARRAY), struct offsets of
// the QEMU build live in `cfg` (filled by the loader from QEMU debug info).
#define BPF_NO_GLOBAL_DATA
#include <vmlinux.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "b1.h"

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, struct b1_cfg);
} cfg SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, B1_MAX_RULES);
	__type(key, u32);
	__type(value, struct b1_rule);
} rules SEC(".maps");

// index 0..B1_MAX_RULES-1: per-rule stats; index B1_MAX_RULES: global
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, B1_MAX_RULES + 1);
	__type(key, u32);
	__type(value, struct b1_stat);
} stats SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, struct b1_debug);
} debug SEC(".maps");

static __always_inline bool name_eq(const char *a, const char *b)
{
#pragma unroll
	for (int i = 0; i < B1_DEV_NAME_LEN; i++) {
		if (a[i] != b[i])
			return false;
		if (a[i] == 0)
			return true;
	}
	return true;
}

SEC("uprobe")
int b1_rw_complete(struct pt_regs *ctx)
{
	u32 zero = 0, gk = B1_MAX_RULES;
	struct b1_cfg *c = bpf_map_lookup_elem(&cfg, &zero);
	struct b1_stat *g = bpf_map_lookup_elem(&stats, &gk);
	if (!c || !g || !c->valid)
		return 0;
	__sync_fetch_and_add(&g->seen, 1);
#ifdef B1_COUNT_ONLY
	// C2 / N3: same work as the bpftrace probe (`@hits = count()`), so the
	// comparison is about the runtime, not about the program.
	return 0;
#endif

	int ret = (int)PT_REGS_PARM2(ctx);
	if (ret != 0) // already failing: leave it alone
		return 0;

	u32 dk = 0;
	struct b1_debug *d = bpf_map_lookup_elem(&debug, &dk);
	if (!d)
		return 0;
	void *req = (void *)PT_REGS_PARM1(ctx);
	void *dev = 0, *bus = 0, *proxy = 0, *id = 0;
	u64 sector = 0;
	u32 type = 0;
	d->req = (u64)req;
	d->step = 0;
	if (bpf_probe_read_user(&dev, sizeof(dev), req + c->off_req_dev) ||
	    bpf_probe_read_user(&sector, sizeof(sector), req + c->off_req_sector) ||
	    bpf_probe_read_user(&type, sizeof(type), req + c->off_req_type))
		return 0;
	d->step = 1;
	d->dev = (u64)dev;
	d->sector = sector;
	d->type = type;
	if (bpf_probe_read_user(&bus, sizeof(bus), dev + c->off_dev_parent_bus) || !bus)
		return 0;
	d->step = 2;
	if (bpf_probe_read_user(&proxy, sizeof(proxy), bus + c->off_bus_parent) || !proxy)
		return 0;
	d->step = 3;
	d->proxy = (u64)proxy;
	if (bpf_probe_read_user(&id, sizeof(id), proxy + c->off_dev_id) || !id)
		return 0;
	d->step = 4;
	char name[B1_DEV_NAME_LEN] = {};
	bpf_probe_read_str(name, sizeof(name), id); // bpftime has no *_user_str
	__builtin_memcpy(d->name, name, sizeof(name));
	d->step = 5;
	u32 op = (type & 1) ? B1_OP_WRITE : B1_OP_READ; // VIRTIO_BLK_T_OUT = 1

#ifdef B1_FIXED_ENABLED
	// R2 variant: ONE rule compiled into the program (no rules map lookup).
	// Changing the rule = build another program, detach old, attach new.
	{
		u32 k = 0;
		char fdev[B1_DEV_NAME_LEN] = B1_FIXED_DEV;
		if (!B1_FIXED_ENABLED || !name_eq(name, fdev))
			return 0;
		if (B1_FIXED_OP != B1_OP_ANY && B1_FIXED_OP != op)
			return 0;
		if (sector < B1_FIXED_LO || sector > B1_FIXED_HI)
			return 0;
		struct b1_stat *s = bpf_map_lookup_elem(&stats, &k);
		if (s)
			__sync_fetch_and_add(&s->seen, 1);
		ctx->si = (u64)(s64)(-(s64)B1_FIXED_ERR);
		if (s) {
			__sync_fetch_and_add(&s->injected, 1);
			if (!s->first_inject_ns)
				s->first_inject_ns = bpf_ktime_get_ns();
		}
		__sync_fetch_and_add(&g->injected, 1);
		return 0;
	}
#else
#pragma unroll
	for (u32 i = 0; i < B1_MAX_RULES; i++) {
		u32 k = i;
		struct b1_rule *r = bpf_map_lookup_elem(&rules, &k);
		if (!r || !r->enabled)
			continue;
		if (!name_eq(name, r->dev))
			continue;
		if (r->op != B1_OP_ANY && r->op != op)
			continue;
		if (sector < r->sector_lo || sector > r->sector_hi)
			continue;
		struct b1_stat *s = bpf_map_lookup_elem(&stats, &k);
		if (s)
			__sync_fetch_and_add(&s->seen, 1);
		if (r->permille < 1000 &&
		    bpf_get_prandom_u32() % 1000 >= r->permille)
			continue;
		ctx->si = (u64)(s64)(-(s64)r->err); // rewrite `ret`
		if (s) {
			__sync_fetch_and_add(&s->injected, 1);
			if (!s->first_inject_ns)
				s->first_inject_ns = bpf_ktime_get_ns();
		}
		__sync_fetch_and_add(&g->injected, 1);
		return 0;
	}
	return 0;
#endif
}

char LICENSE[] SEC("license") = "GPL";
