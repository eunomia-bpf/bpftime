// Shared between b1.bpf.c and the loader.
#ifndef B1_H
#define B1_H

#define B1_MAX_RULES 8
#define B1_DEV_NAME_LEN 16

#define B1_OP_ANY 0
#define B1_OP_READ 1
#define B1_OP_WRITE 2

struct b1_cfg {
	__u32 valid;
	__u32 off_req_dev; // offsetof(VirtIOBlockReq, dev)
	__u32 off_req_sector; // offsetof(VirtIOBlockReq, sector_num)
	__u32 off_req_type; // offsetof(VirtIOBlockReq, out.type)
	__u32 off_dev_id; // offsetof(DeviceState, id); VirtIOBlock starts with DeviceState
	// The -device id=... lives on the virtio-blk-pci proxy, not on the inner
	// VirtIOBlock, so walk VirtIOBlock -> parent_bus -> parent (proxy) -> id.
	__u32 off_dev_parent_bus; // offsetof(DeviceState, parent_bus)
	__u32 off_bus_parent; // offsetof(BusState, parent)
	__u32 pad;
};

// Last event seen by the hook, for debugging (stats command prints it).
struct b1_debug {
	__u64 req, dev, proxy, sector;
	__u32 type, step; // step = how far the pointer walk got (5 = complete)
	char name[B1_DEV_NAME_LEN];
};

struct b1_rule {
	__u32 enabled;
	__u32 op; // B1_OP_*
	__u32 permille; // inject probability, 0..1000
	__s32 err; // positive errno, e.g. 5 = EIO
	__u64 sector_lo; // inclusive, 512-byte sectors
	__u64 sector_hi; // inclusive
	char dev[B1_DEV_NAME_LEN]; // QEMU -device id=..., e.g. "vdc"
};

struct b1_stat {
	__u64 seen;
	__u64 injected;
	__u64 first_inject_ns; // bpf_ktime_get_ns() of first injection after rule set
};

#endif
